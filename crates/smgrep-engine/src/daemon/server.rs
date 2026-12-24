//! Multi-repository `axum` HTTP daemon server, file watchers, and idle shutdown loop.

use super::client::percent_decode_header_value;
use super::discovery::{
    constant_time_eq, current_binary_fingerprint, generate_auth_token, remove_discovery_if_pid,
    unix_now_secs, write_discovery_atomic, DaemonConfig, DEFAULT_EMBEDDER_IDLE_SECS,
};
use super::pool::ModelPool;
use super::protocol::{
    FilesRequest, GitDiffRequest, GitRecentRequest, IndexRequest, LspDefRequest, LspDiagRequest,
    LspEditRequest, LspHoverRequest, LspHoverResponse, LspRefsRequest, LspRenameRequest,
    OutlineRequest, PatchRequest, ReadRequest, ReadResponse, ReadSymbolRequest, RegexRequest,
    RepoMapRequest, SearchPairRequest, SearchPairResponse, SearchRequest, ShutdownResponse,
    StatusRequest, VerifyRequest,
};
use crate::embedder::LexOnlyEmbedder;
use crate::files::list_files;
use crate::git::{git_diff, git_recent};
use crate::lsp::LspManager;
use crate::outline::extract_outline;
use crate::patch::{edit_symbol_native, patch_file};
use crate::read::{read_lines_with_allow_ignored, read_symbol_with_options};
use crate::regex_search::regex_search_with_allow_ignored;
use crate::repo_config::{RepoConfig, CONFIG_FILENAME};
use crate::repo_map::{build_repo_map, RepoMapResult};
use crate::reranker::Reranker;
use crate::search::{hybrid_search, hybrid_search_pair_with_backends};
use crate::store::{
    clean_workspace_index, count_stale_files, index_status, index_workspace,
    index_workspace_with_overrides, resolve_index_model_id, IndexManifest, IndexOptions,
    IndexReport, INDEX_DIR_NAME,
};
use crate::verify::{run_verify_with_overrides, VerifyResult};
use crate::watch::FileWatcher;
use anyhow::{anyhow, Context, Result};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use smgrep_core::{
    CleanReport, DaemonDiscoveryInfo, DaemonHealthResponse, DiagnosticItem, FileEntry,
    GitCommitEntry, GitDiffResult, IndexStatus, LspEditResult, LspRenameResult, PatchResult,
    ReadSymbolResult, RegexMatch, SearchHit, SearchMode, SymbolOutline,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::{oneshot, RwLock};

struct WorkspaceEntry {
    root: PathBuf,
    index_lock: Arc<RwLock<()>>,
    last_activity: StdMutex<Instant>,
    watcher_stop: StdMutex<Option<oneshot::Sender<()>>>,
    catching_up: Arc<AtomicBool>,
    lsp_prewarm_started: Arc<AtomicBool>,
    last_stale_check: Arc<StdMutex<Option<Instant>>>,
}

impl WorkspaceEntry {
    fn touch(&self) {
        if let Ok(mut ts) = self.last_activity.lock() {
            *ts = Instant::now();
        }
    }

    fn elapsed(&self) -> Duration {
        self.last_activity
            .lock()
            .map(|ts| ts.elapsed())
            .unwrap_or_default()
    }

    fn has_watcher(&self) -> bool {
        self.watcher_stop
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false)
    }

    fn stop_watcher(&self) {
        if let Ok(mut guard) = self.watcher_stop.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(());
            }
        }
    }

    fn should_check_stale(&self, min_interval: Duration) -> bool {
        let Ok(mut guard) = self.last_stale_check.lock() else {
            return false;
        };
        if let Some(prev) = *guard {
            if prev.elapsed() < min_interval {
                return false;
            }
        }
        *guard = Some(Instant::now());
        true
    }

    fn reset_stale_check_timer(&self) {
        if let Ok(mut guard) = self.last_stale_check.lock() {
            *guard = Some(Instant::now());
        }
    }
}

impl Drop for WorkspaceEntry {
    fn drop(&mut self) {
        self.stop_watcher();
    }
}

pub struct DaemonState {
    config: DaemonConfig,
    actual_port: u16,
    auth_token: String,
    started_instant: Instant,
    boot_binary_fingerprint: Option<String>,
    last_activity: StdMutex<Instant>,
    active_requests: AtomicUsize,
    models: Arc<ModelPool>,
    lsp: Arc<LspManager>,
    workspaces: RwLock<HashMap<PathBuf, Arc<WorkspaceEntry>>>,
    shutdown_tx: StdMutex<Option<oneshot::Sender<()>>>,
}

impl DaemonState {
    pub fn lsp_manager(&self) -> &Arc<LspManager> {
        &self.lsp
    }

    fn touch_global(&self) {
        if let Ok(mut ts) = self.last_activity.lock() {
            *ts = Instant::now();
        }
    }

    fn global_idle_elapsed(&self) -> Duration {
        self.last_activity
            .lock()
            .map(|ts| ts.elapsed())
            .unwrap_or_default()
    }

    fn trigger_shutdown(&self) {
        if let Ok(mut guard) = self.shutdown_tx.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(());
            }
        }
    }

    async fn stop_all_watchers(&self) {
        let mut map = self.workspaces.write().await;
        for (_, ws) in map.drain() {
            ws.stop_watcher();
        }
    }

    async fn get_or_register_workspace(
        self: &Arc<Self>,
        raw_root: &Path,
        start_watcher_if_indexed: bool,
    ) -> Result<Arc<WorkspaceEntry>> {
        let canonical = raw_root
            .canonicalize()
            .with_context(|| format!("Invalid workspace: {}", raw_root.display()))?;
        if !canonical.is_dir() {
            anyhow::bail!("Workspace path is not a directory: {}", canonical.display());
        }

        let entry = {
            let guard = self.workspaces.read().await;
            guard.get(&canonical).cloned()
        };

        let entry = match entry {
            Some(e) => {
                e.touch();
                e
            }
            None => {
                let mut guard = self.workspaces.write().await;
                let e = guard
                    .entry(canonical.clone())
                    .or_insert_with(|| {
                        Arc::new(WorkspaceEntry {
                            root: canonical.clone(),
                            index_lock: Arc::new(RwLock::new(())),
                            last_activity: StdMutex::new(Instant::now()),
                            watcher_stop: StdMutex::new(None),
                            catching_up: Arc::new(AtomicBool::new(false)),
                            lsp_prewarm_started: Arc::new(AtomicBool::new(false)),
                            last_stale_check: Arc::new(StdMutex::new(None)),
                        })
                    })
                    .clone();
                e.touch();
                e
            }
        };

        if start_watcher_if_indexed && !entry.has_watcher() {
            let index_dir = entry.root.join(INDEX_DIR_NAME);
            if IndexManifest::load(&index_dir)?.is_some() {
                self.spawn_workspace_watcher(&entry)?;
                self.maybe_spawn_background_catchup(&entry);
            }
        }

        self.maybe_spawn_lsp_prewarm(&entry);

        Ok(entry)
    }

    fn maybe_spawn_lsp_prewarm(self: &Arc<Self>, entry: &Arc<WorkspaceEntry>) {
        if entry.lsp_prewarm_started.load(Ordering::Relaxed) || !self.lsp.is_native_mode() {
            return;
        }
        let env_enabled = std::env::var("SMGREP_LSP_PREWARM").ok().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
        });
        let config_enabled =
            entry.root.join(CONFIG_FILENAME).is_file() && RepoConfig::load(&entry.root).lsp_prewarm;
        if !env_enabled && !config_enabled {
            return;
        }
        if entry
            .lsp_prewarm_started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let lsp = Arc::clone(&self.lsp);
        let root = entry.root.clone();
        tokio::spawn(async move {
            let _ = lsp.prewarm_workspace(&root).await;
        });
    }

    fn maybe_spawn_background_catchup(self: &Arc<Self>, entry: &Arc<WorkspaceEntry>) {
        if entry
            .catching_up
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }

        let root = entry.root.clone();
        let index_lock = Arc::clone(&entry.index_lock);
        let models = Arc::clone(&self.models);
        let catching_up = Arc::clone(&entry.catching_up);
        let last_check = Arc::clone(&entry.last_stale_check);

        tokio::spawn(async move {
            struct CatchupReset(Arc<AtomicBool>);
            impl Drop for CatchupReset {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _reset = CatchupReset(catching_up);
            let index_dir = root.join(INDEX_DIR_NAME);
            let manifest = match IndexManifest::load(&index_dir) {
                Ok(Some(m)) => m,
                _ => return,
            };
            let stale = count_stale_files(&root, &manifest).unwrap_or(0);
            if stale == 0 {
                if let Ok(mut g) = last_check.lock() {
                    *g = Some(Instant::now());
                }
                return;
            }
            tracing::info!(
                "Detected {} stale file(s) in {}; starting background incremental catch-up",
                stale,
                root.display()
            );
            let Ok(emb_arc) = models.get_or_load_embedder(&manifest.model_id).await else {
                return;
            };
            let _write_guard = index_lock.write().await;
            let mut emb_guard = emb_arc.lock().await;
            let index_res = tokio::task::block_in_place(|| {
                index_workspace(&root, emb_guard.as_mut(), &IndexOptions::default())
            });
            if let Err(err) = index_res {
                tracing::warn!(
                    "Background catch-up reindex failed in {}: {err}",
                    root.display()
                );
            } else if let Ok(mut g) = last_check.lock() {
                *g = Some(Instant::now());
            }
        });
    }

    fn spawn_workspace_watcher(self: &Arc<Self>, entry: &Arc<WorkspaceEntry>) -> Result<()> {
        let mut guard = entry
            .watcher_stop
            .lock()
            .map_err(|_| anyhow!("Corrupted watcher lock"))?;
        if guard.is_some() {
            return Ok(());
        }

        let mut watcher = FileWatcher::new(entry.root.clone());
        watcher.start(self.config.debounce_ms)?;

        let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
        *guard = Some(stop_tx);
        drop(guard);

        let root = entry.root.clone();
        let index_lock = Arc::clone(&entry.index_lock);
        let models = Arc::clone(&self.models);
        let poll_ms = (self.config.debounce_ms / 2).clamp(25, 150);

        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(poll_ms));
            loop {
                tokio::select! {
                    _ = &mut stop_rx => {
                        watcher.stop();
                        tracing::debug!("Watcher stopped for {}", root.display());
                        break;
                    }
                    _ = interval.tick() => {
                        let events = watcher.poll_events();
                        if events.is_empty() {
                            continue;
                        }
                        tracing::debug!(
                            "Watch detected {} event(s) in {}; starting incremental reindex",
                            events.len(),
                            root.display()
                        );
                        let index_dir = root.join(INDEX_DIR_NAME);
                        let model_id = match IndexManifest::load(&index_dir) {
                            Ok(Some(m)) => m.model_id,
                            _ => continue,
                        };
                        let emb_arc = match models.get_or_load_embedder(&model_id).await {
                            Ok(e) => e,
                            Err(err) => {
                                tracing::warn!("Watcher failed to acquire embedder: {err}");
                                continue;
                            }
                        };
                        let _write_guard = index_lock.write().await;
                        let mut emb_guard = emb_arc.lock().await;
                        if let Err(err) = index_workspace(&root, emb_guard.as_mut(), &IndexOptions::default()) {
                            tracing::warn!("Watch incremental reindex failed in {}: {err}", root.display());
                        }
                    }
                }
            }
        });

        Ok(())
    }

    async fn evict_idle_workspaces(&self, idle_limit: Duration) -> usize {
        let mut map = self.workspaces.write().await;
        let stale: Vec<PathBuf> = map
            .iter()
            .filter(|(_, ws)| ws.elapsed() >= idle_limit)
            .map(|(k, _)| k.clone())
            .collect();
        let count = stale.len();
        for key in stale {
            if let Some(ws) = map.remove(&key) {
                ws.stop_watcher();
                tracing::info!("Workspace {} evicted due to inactivity", key.display());
            }
        }
        count
    }

    async fn health_snapshot(&self) -> DaemonHealthResponse {
        let mut active_workspaces: Vec<String> = self
            .workspaces
            .try_read()
            .map(|map| map.keys().map(|p| p.display().to_string()).collect())
            .unwrap_or_default();
        active_workspaces.sort();

        DaemonHealthResponse {
            ok: true,
            pid: std::process::id(),
            host: self.config.host.clone(),
            port: self.actual_port,
            version: env!("CARGO_PKG_VERSION").to_string(),
            uptime_secs: self.started_instant.elapsed().as_secs(),
            active_workspaces,
            loaded_embedders: self.models.try_loaded_embedder_ids(),
            reranker_loaded: self.models.try_is_reranker_loaded(),
            embedder_loads_total: self.models.embedder_loads_total(),
            daemon_idle_secs: self.config.daemon_idle_secs,
            reranker_idle_secs: self.config.reranker_idle_secs,
            workspace_idle_secs: self.config.workspace_idle_secs,
            lsp_idle_secs: self.lsp.idle_secs(),
            active_lsp_sessions: self.lsp.try_active_session_roots(),
            binary_fingerprint: self.boot_binary_fingerprint.clone(),
        }
    }
}

// ---------- Per-Request Client Env Overrides ----------

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct ClientEnvOverrides {
    verify_timeout_secs: Option<u64>,
    trust_file: Option<PathBuf>,
    allow_ignored_read: Option<bool>,
    max_output_bytes: Option<usize>,
    lmdb_map_mb: Option<usize>,
    chunk_mode: Option<String>,
}

impl ClientEnvOverrides {
    fn from_headers(headers: &HeaderMap) -> Self {
        let header_str = |name: &str| -> Option<&str> {
            headers
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        };

        let verify_timeout_secs = header_str("x-smgrep-verify-timeout-secs")
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&secs| secs >= 1);

        let trust_file = header_str("x-smgrep-trust-file")
            .and_then(percent_decode_header_value)
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);

        let allow_ignored_read = header_str("x-smgrep-allow-ignored-read")
            .map(|s| matches!(s.to_ascii_lowercase().as_str(), "1" | "true" | "yes"));

        let max_output_bytes = header_str("x-smgrep-max-output-bytes")
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0);

        let lmdb_map_mb = header_str("x-smgrep-lmdb-map-mb")
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1);

        let chunk_mode = header_str("x-smgrep-chunk-mode")
            .map(|s| s.to_ascii_lowercase())
            .filter(|s| matches!(s.as_str(), "ast" | "lines65" | "lines"));

        Self {
            verify_timeout_secs,
            trust_file,
            allow_ignored_read,
            max_output_bytes,
            lmdb_map_mb,
            chunk_mode,
        }
    }
}

// ---------- Standardized HTTP Error ----------

struct ApiError(StatusCode, String);

impl ApiError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, msg.into())
    }
    fn internal(err: anyhow::Error) -> Self {
        Self(StatusCode::INTERNAL_SERVER_ERROR, format!("{err:#}"))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({ "error": self.1 });
        (self.0, Json(body)).into_response()
    }
}

// ---------- HTTP Handlers (/v1/*) ----------

async fn handle_health(State(state): State<Arc<DaemonState>>) -> Json<DaemonHealthResponse> {
    // Health check does not reset idle timers so monitoring never blocks idle expiration.
    Json(state.health_snapshot().await)
}

async fn handle_shutdown(State(state): State<Arc<DaemonState>>) -> Json<ShutdownResponse> {
    state.trigger_shutdown();
    Json(ShutdownResponse {
        ok: true,
        message: "Shutting down smgrep daemon gracefully".into(),
    })
}

async fn handle_index(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(req): Json<IndexRequest>,
) -> std::result::Result<Json<IndexReport>, ApiError> {
    state.touch_global();
    let env_ov = ClientEnvOverrides::from_headers(&headers);
    let chunk_mode = env_ov.chunk_mode.as_deref().map(|m| match m {
        "lines65" | "lines" => crate::chunker::ChunkMode::Lines65,
        _ => crate::chunker::ChunkMode::Ast,
    });
    let lmdb_map_mb = env_ov.lmdb_map_mb;
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let model_id = resolve_index_model_id(&ws.root, req.model.as_deref(), req.switch_model)
        .map_err(ApiError::internal)?;

    if !req.force && !req.switch_model {
        let index_dir = ws.root.join(INDEX_DIR_NAME);
        if let Some(manifest) = IndexManifest::load(&index_dir).map_err(ApiError::internal)? {
            if manifest.model_id != model_id {
                return Err(ApiError::bad_request(format!(
                    "Index model mismatch: workspace is indexed with '{}', requested '{}'. Use --switch-model or --force.",
                    manifest.model_id, model_id
                )));
            }
        }
    }

    let emb_arc = state
        .models
        .get_or_load_embedder(&model_id)
        .await
        .map_err(ApiError::internal)?;

    let opts = IndexOptions {
        force: req.force,
        switch_model: req.switch_model,
    };
    let root = ws.root.clone();
    let _write_guard = ws.index_lock.write().await;
    let mut emb_guard = Arc::clone(&emb_arc).lock_owned().await;
    let report = tokio::task::spawn_blocking(move || {
        index_workspace_with_overrides(&root, emb_guard.as_mut(), &opts, lmdb_map_mb, chunk_mode)
    })
    .await
    .map_err(|e| ApiError::internal(anyhow!("{e}")))?
    .map_err(ApiError::internal)?;
    drop(_write_guard);

    state
        .spawn_workspace_watcher(&ws)
        .map_err(ApiError::internal)?;
    ws.reset_stale_check_timer();
    ws.touch();
    Ok(Json(report))
}

async fn handle_status(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<StatusRequest>,
) -> std::result::Result<Json<IndexStatus>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, true)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let _read_guard = ws.index_lock.read().await;
    let st = index_status(&ws.root).map_err(ApiError::internal)?;
    drop(_read_guard);
    if st.stale_files > 0 {
        state.maybe_spawn_background_catchup(&ws);
    }
    Ok(Json(st))
}

async fn handle_clean(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<StatusRequest>,
) -> std::result::Result<Json<CleanReport>, ApiError> {
    state.touch_global();
    let canonical = req
        .root
        .canonicalize()
        .map_err(|e| ApiError::bad_request(format!("Invalid workspace: {e}")))?;
    let existing_ws = {
        let guard = state.workspaces.read().await;
        guard.get(&canonical).cloned()
    };
    if let Some(ws) = existing_ws {
        let _write_guard = ws.index_lock.write().await;
        ws.stop_watcher();
        {
            let mut guard = state.workspaces.write().await;
            if guard.get(&canonical).is_some_and(|e| Arc::ptr_eq(e, &ws)) {
                guard.remove(&canonical);
            }
        }
        let target = canonical.clone();
        let report = tokio::task::spawn_blocking(move || clean_workspace_index(&target))
            .await
            .map_err(|e| ApiError::internal(anyhow!("{e}")))?
            .map_err(ApiError::internal)?;
        return Ok(Json(report));
    }
    let target = canonical.clone();
    let report = tokio::task::spawn_blocking(move || clean_workspace_index(&target))
        .await
        .map_err(|e| ApiError::internal(anyhow!("{e}")))?
        .map_err(ApiError::internal)?;
    Ok(Json(report))
}

async fn handle_regex(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(req): Json<RegexRequest>,
) -> std::result::Result<Json<Vec<RegexMatch>>, ApiError> {
    state.touch_global();
    let env_ov = ClientEnvOverrides::from_headers(&headers);
    let allow_ignored = env_ov
        .allow_ignored_read
        .unwrap_or_else(crate::ignore_rules::allow_ignored_read_from_env);
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let root = ws.root.clone();
    let matches = tokio::task::spawn_blocking(move || {
        regex_search_with_allow_ignored(&root, &req.pattern, &req.opts, allow_ignored)
    })
    .await
    .map_err(|e| ApiError::internal(anyhow!("{e}")))?
    .map_err(ApiError::internal)?;
    Ok(Json(matches))
}

async fn handle_files(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<FilesRequest>,
) -> std::result::Result<Json<Vec<FileEntry>>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let root = ws.root.clone();
    let entries = tokio::task::spawn_blocking(move || list_files(&root, &req.opts))
        .await
        .map_err(|e| ApiError::internal(anyhow!("{e}")))?
        .map_err(ApiError::internal)?;
    Ok(Json(entries))
}

async fn handle_outline(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<OutlineRequest>,
) -> std::result::Result<Json<Vec<SymbolOutline>>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let root = ws.root.clone();
    let syms = tokio::task::spawn_blocking(move || extract_outline(&root, &req.path))
        .await
        .map_err(|e| ApiError::internal(anyhow!("{e}")))?
        .map_err(ApiError::internal)?;
    Ok(Json(syms))
}

async fn handle_read(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(req): Json<ReadRequest>,
) -> std::result::Result<Json<ReadResponse>, ApiError> {
    state.touch_global();
    let env_ov = ClientEnvOverrides::from_headers(&headers);
    let allow_ignored = env_ov
        .allow_ignored_read
        .unwrap_or_else(crate::ignore_rules::allow_ignored_read_from_env);
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let root = ws.root.clone();
    let content = tokio::task::spawn_blocking(move || {
        read_lines_with_allow_ignored(
            &root,
            &req.path,
            req.start_line,
            req.end_line,
            allow_ignored,
        )
    })
    .await
    .map_err(|e| ApiError::internal(anyhow!("{e}")))?
    .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(Json(ReadResponse { content }))
}

async fn handle_read_symbol(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(req): Json<ReadSymbolRequest>,
) -> std::result::Result<Json<ReadSymbolResult>, ApiError> {
    state.touch_global();
    let env_ov = ClientEnvOverrides::from_headers(&headers);
    let allow_ignored = env_ov
        .allow_ignored_read
        .unwrap_or_else(crate::ignore_rules::allow_ignored_read_from_env);
    let max_bytes = env_ov
        .max_output_bytes
        .unwrap_or_else(smgrep_core::max_output_bytes_from_env);
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let root = ws.root.clone();
    let res = tokio::task::spawn_blocking(move || {
        read_symbol_with_options(
            &root,
            &req.path,
            &req.symbol,
            req.start_line,
            req.max_lines,
            max_bytes,
            allow_ignored,
        )
    })
    .await
    .map_err(|e| ApiError::internal(anyhow!("{e}")))?
    .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(Json(res))
}

struct PoolRerankerAdapter {
    pool: Arc<ModelPool>,
    handle: tokio::runtime::Handle,
}

impl Reranker for PoolRerankerAdapter {
    fn rerank(&mut self, query: &str, documents: &[String]) -> Result<Vec<(usize, f32)>> {
        self.handle
            .block_on(self.pool.rerank_docs(query, documents))
    }
}

async fn handle_search(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<SearchRequest>,
) -> std::result::Result<(HeaderMap, Json<Vec<SearchHit>>), ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, true)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let _read_guard = ws.index_lock.read().await;
    let index_dir = ws.root.join(INDEX_DIR_NAME);
    let manifest = IndexManifest::load(&index_dir).map_err(ApiError::internal)?;
    let mut headers = HeaderMap::new();
    let Some(m) = manifest else {
        // Avoid cold-loading embedding models on unindexed workspaces,
        // while preserving parity with `--no-daemon` and `is_unindexed_error()` fallback.
        return Err(ApiError::bad_request(format!(
            "Workspace not yet indexed at {}. Run `smgrep index` first.",
            index_dir.display()
        )));
    };
    if ws.should_check_stale(Duration::from_secs(30)) {
        let stale = count_stale_files(&ws.root, &m).unwrap_or(0);
        if stale > 0 {
            if let Ok(val) = HeaderValue::from_str(&stale.to_string()) {
                headers.insert("x-smgrep-stale-files", val);
            }
            state.maybe_spawn_background_catchup(&ws);
        }
    }
    let (model_id, dimensions) = (m.model_id.clone(), m.dimensions);

    let root = ws.root.clone();
    let query = req.query.clone();
    let opts = req.opts.clone();
    let pool = Arc::clone(&state.models);
    let handle = tokio::runtime::Handle::current();

    let hits = if opts.mode == SearchMode::Lex {
        tokio::task::spawn_blocking(move || {
            let mut adapter = PoolRerankerAdapter { pool, handle };
            let rr_opt: Option<&mut dyn Reranker> = if opts.rerank {
                Some(&mut adapter)
            } else {
                None
            };
            let mut lex_emb = LexOnlyEmbedder::new(model_id, dimensions);
            hybrid_search(&root, &query, &opts, &mut lex_emb, rr_opt)
        })
        .await
        .map_err(|e| ApiError::internal(anyhow!("{e}")))?
        .map_err(ApiError::internal)?
    } else {
        let emb_arc = state
            .models
            .get_or_load_embedder(&model_id)
            .await
            .map_err(ApiError::internal)?;
        let mut emb_guard = Arc::clone(&emb_arc).lock_owned().await;
        tokio::task::spawn_blocking(move || {
            let mut adapter = PoolRerankerAdapter { pool, handle };
            let rr_opt: Option<&mut dyn Reranker> = if opts.rerank {
                Some(&mut adapter)
            } else {
                None
            };
            hybrid_search(&root, &query, &opts, emb_guard.as_mut(), rr_opt)
        })
        .await
        .map_err(|e| ApiError::internal(anyhow!("{e}")))?
        .map_err(ApiError::internal)?
    };

    Ok((headers, Json(hits)))
}

async fn handle_search_pair(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<SearchPairRequest>,
) -> std::result::Result<(HeaderMap, Json<SearchPairResponse>), ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, true)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let _read_guard = ws.index_lock.read().await;
    let index_dir = ws.root.join(INDEX_DIR_NAME);
    let manifest = IndexManifest::load(&index_dir).map_err(ApiError::internal)?;
    let mut headers = HeaderMap::new();
    let Some(m) = manifest else {
        // Avoid cold-loading embedding models on unindexed workspaces,
        // while preserving parity with `--no-daemon` and `is_unindexed_error()` fallback.
        return Err(ApiError::bad_request(format!(
            "Workspace not yet indexed at {}. Run `smgrep index` first.",
            index_dir.display()
        )));
    };
    if ws.should_check_stale(Duration::from_secs(30)) {
        let stale = count_stale_files(&ws.root, &m).unwrap_or(0);
        if stale > 0 {
            if let Ok(val) = HeaderValue::from_str(&stale.to_string()) {
                headers.insert("x-smgrep-stale-files", val);
            }
            state.maybe_spawn_background_catchup(&ws);
        }
    }
    let model_id = m.model_id.clone();

    let emb_arc = state
        .models
        .get_or_load_embedder(&model_id)
        .await
        .map_err(ApiError::internal)?;
    let mut emb_guard = Arc::clone(&emb_arc).lock_owned().await;
    let root = ws.root.clone();
    let query = req.query.clone();
    let sem_opts = req.sem_opts.clone();
    let hybrid_opts = req.hybrid_opts.clone();
    let pool = Arc::clone(&state.models);
    let handle = tokio::runtime::Handle::current();
    let (sem_hits, hybrid_hits) = tokio::task::spawn_blocking(move || {
        let mut adapter = PoolRerankerAdapter { pool, handle };
        let rr_opt: Option<&mut dyn Reranker> = if sem_opts.rerank {
            Some(&mut adapter)
        } else {
            None
        };
        hybrid_search_pair_with_backends(
            &root,
            &query,
            &sem_opts,
            &hybrid_opts,
            emb_guard.as_mut(),
            rr_opt,
        )
    })
    .await
    .map_err(|e| ApiError::internal(anyhow!("{e}")))?
    .map_err(ApiError::internal)?;

    Ok((
        headers,
        Json(SearchPairResponse {
            sem_hits,
            hybrid_hits,
        }),
    ))
}

async fn handle_lsp_refs(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<LspRefsRequest>,
) -> std::result::Result<Json<Vec<RegexMatch>>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let matches = state
        .lsp
        .refs(&ws.root, &req.path, &req.symbol, req.limit)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(Json(matches))
}

async fn handle_lsp_def(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<LspDefRequest>,
) -> std::result::Result<Json<Vec<SearchHit>>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let hits = state
        .lsp
        .def(&ws.root, &req.path, &req.symbol)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(Json(hits))
}

async fn reindex_workspace_if_indexed(state: &DaemonState, ws: &Arc<WorkspaceEntry>) {
    let index_dir = ws.root.join(INDEX_DIR_NAME);
    if let Ok(Some(manifest)) = IndexManifest::load(&index_dir) {
        if let Ok(emb_arc) = state.models.get_or_load_embedder(&manifest.model_id).await {
            let write_guard = Arc::clone(&ws.index_lock).write_owned().await;
            let emb_guard = emb_arc.lock_owned().await;
            let root = ws.root.clone();
            let _ = tokio::task::spawn_blocking(move || {
                let _write_guard = write_guard;
                let mut emb_guard = emb_guard;
                index_workspace(
                    &root,
                    emb_guard.as_mut(),
                    &IndexOptions {
                        force: false,
                        switch_model: false,
                    },
                )
            })
            .await;
        }
    }
    ws.reset_stale_check_timer();
    ws.touch();
}

async fn handle_edit_symbol(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<LspEditRequest>,
) -> std::result::Result<Json<LspEditResult>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let root = ws.root.clone();
    let res = tokio::task::spawn_blocking(move || {
        edit_symbol_native(&root, &req.path, &req.symbol, &req.new_body, req.start_line)
    })
    .await
    .map_err(|e| ApiError::internal(anyhow!("{e}")))?
    .map_err(|e| ApiError::bad_request(e.to_string()))?;

    reindex_workspace_if_indexed(&state, &ws).await;
    Ok(Json(res))
}

async fn handle_lsp_diag(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<LspDiagRequest>,
) -> std::result::Result<Json<Vec<DiagnosticItem>>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let diags = state
        .lsp
        .diag(&ws.root, &req.paths, &req.opts)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(Json(diags))
}

async fn handle_lsp_hover(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<LspHoverRequest>,
) -> std::result::Result<Json<LspHoverResponse>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let hover = state
        .lsp
        .hover(&ws.root, &req.path, &req.symbol)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(Json(LspHoverResponse { hover }))
}

async fn handle_repo_map(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<RepoMapRequest>,
) -> std::result::Result<Json<RepoMapResult>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let root = ws.root.clone();
    let res = tokio::task::spawn_blocking(move || build_repo_map(&root, &req.opts))
        .await
        .map_err(|e| ApiError::internal(anyhow!("{e}")))?
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(Json(res))
}

async fn handle_verify(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(req): Json<VerifyRequest>,
) -> std::result::Result<Json<VerifyResult>, ApiError> {
    state.touch_global();
    let env_ov = ClientEnvOverrides::from_headers(&headers);
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let root = ws.root.clone();
    let res = tokio::task::spawn_blocking(move || {
        run_verify_with_overrides(
            &root,
            &req.opts,
            env_ov.trust_file.as_deref(),
            env_ov.verify_timeout_secs,
        )
    })
    .await
    .map_err(|e| ApiError::internal(anyhow!("{e}")))?
    .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(Json(res))
}

async fn handle_lsp_rename(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<LspRenameRequest>,
) -> std::result::Result<Json<LspRenameResult>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let res = state
        .lsp
        .rename(&ws.root, &req.path, &req.symbol, &req.new_name, req.line)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    reindex_workspace_if_indexed(&state, &ws).await;
    Ok(Json(res))
}

async fn handle_patch(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<PatchRequest>,
) -> std::result::Result<Json<PatchResult>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let root = ws.root.clone();
    let path = req.path.clone();
    let old_text = req.old_text.clone();
    let new_text = req.new_text.clone();
    let opts = req.opts.clone();

    let res =
        tokio::task::spawn_blocking(move || patch_file(&root, &path, &old_text, &new_text, &opts))
            .await
            .map_err(|e| ApiError::internal(anyhow!("{e}")))?
            .map_err(|e| ApiError::bad_request(e.to_string()))?;

    reindex_workspace_if_indexed(&state, &ws).await;
    Ok(Json(res))
}

async fn handle_git_diff(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<GitDiffRequest>,
) -> std::result::Result<Json<GitDiffResult>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let res = git_diff(&ws.root, &req.opts)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    ws.touch();
    Ok(Json(res))
}

async fn handle_git_recent(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<GitRecentRequest>,
) -> std::result::Result<Json<Vec<GitCommitEntry>>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let res = git_recent(&ws.root, &req.opts)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    ws.touch();
    Ok(Json(res))
}

struct InFlightRequestGuard {
    state: Arc<DaemonState>,
}

impl InFlightRequestGuard {
    fn enter(state: Arc<DaemonState>) -> Self {
        state.active_requests.fetch_add(1, Ordering::AcqRel);
        state.touch_global();
        Self { state }
    }
}

impl Drop for InFlightRequestGuard {
    fn drop(&mut self) {
        // Refresh last_activity BEFORE decrementing so idle_task observing 0 never sees a stale timestamp.
        self.state.touch_global();
        self.state.active_requests.fetch_sub(1, Ordering::Release);
    }
}

/// Security middleware applied to all `/v1/*` endpoints:
/// 1. Validates the `Host` header against a strict loopback allowlist (blocks DNS rebinding with `403`);
/// 2. Requires constant-time `Authorization: Bearer <token>` (blocks unauthenticated requests with `401`).
async fn auth_and_host_middleware(
    State(state): State<Arc<DaemonState>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let port = state.actual_port;
    let host_ok = req
        .headers()
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(|raw| {
            let h = raw.trim().to_ascii_lowercase();
            let allowed = [
                format!("127.0.0.1:{port}"),
                format!("localhost:{port}"),
                format!("[::1]:{port}"),
                format!("{}:{port}", state.config.host.to_ascii_lowercase()),
            ];
            allowed.iter().any(|a| a == &h)
        })
        .unwrap_or(false);

    if !host_ok {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "error": "Unauthorized Host header (DNS rebinding protection)" })),
        )
            .into_response();
    }

    let auth_ok = req
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(|tok| constant_time_eq(tok.as_bytes(), state.auth_token.as_bytes()))
        .unwrap_or(false);

    if !auth_ok {
        return (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({ "error": "Missing or invalid Bearer auth token" })),
        )
            .into_response();
    }

    let _in_flight = if matches!(req.uri().path(), "/v1/health" | "/v1/shutdown") {
        None
    } else {
        Some(InFlightRequestGuard::enter(Arc::clone(&state)))
    };
    next.run(req).await
}

// ---------- Daemon Boot & Lifecycle ----------

pub struct RunningDaemon {
    pub info: DaemonDiscoveryInfo,
    pub state: Arc<DaemonState>,
    pub join_handle: tokio::task::JoinHandle<Result<()>>,
}

impl RunningDaemon {
    pub fn trigger_shutdown(&self) {
        self.state.trigger_shutdown();
    }
}

fn allow_non_loopback_from_env() -> bool {
    std::env::var("SMGREP_ALLOW_NON_LOOPBACK")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
}

/// Validates that the daemon bind host is loopback (`localhost` or `IpAddr::is_loopback()`),
/// unless explicitly overridden via `SMGREP_ALLOW_NON_LOOPBACK=1`.
pub fn validate_daemon_bind_host(host: &str, allow_non_loopback: bool) -> Result<()> {
    let trimmed = host.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Invalid daemon bind host: host cannot be empty.");
    }
    if allow_non_loopback {
        return Ok(());
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    if unbracketed.eq_ignore_ascii_case("localhost") {
        return Ok(());
    }
    if let Ok(ip) = unbracketed.parse::<std::net::IpAddr>() {
        if ip.is_loopback() {
            return Ok(());
        }
    }
    anyhow::bail!(
        "Refusing to bind smgrep daemon to non-loopback host '{trimmed}'. Use '127.0.0.1'/'localhost'/'::1', or set SMGREP_ALLOW_NON_LOOPBACK=1 to override."
    );
}

fn format_bind_addr(host: &str, port: u16) -> String {
    let trimmed = host.trim();
    if trimmed.contains(':') && !trimmed.starts_with('[') {
        format!("[{trimmed}]:{port}")
    } else {
        format!("{trimmed}:{port}")
    }
}

/// Starts the multi-repository HTTP daemon in the background (returning a handle for tests or awaiting).
pub async fn start_daemon(config: DaemonConfig, models: Arc<ModelPool>) -> Result<RunningDaemon> {
    validate_daemon_bind_host(&config.host, allow_non_loopback_from_env())?;
    let bind_addr = format_bind_addr(&config.host, config.port);
    let listener = match TcpListener::bind(&bind_addr).await {
        Ok(l) => l,
        Err(err) if config.auto_port_fallback => {
            tracing::warn!(
                "Port {} unavailable ({err}); falling back to free ephemeral port",
                bind_addr
            );
            TcpListener::bind(format_bind_addr(&config.host, 0)).await?
        }
        Err(err) => return Err(err.into()),
    };

    let actual_port = listener.local_addr()?.port();
    let started_epoch = unix_now_secs();
    let auth_token = generate_auth_token();
    let info = DaemonDiscoveryInfo {
        pid: std::process::id(),
        host: config.host.clone(),
        port: actual_port,
        started_at: started_epoch,
        version: env!("CARGO_PKG_VERSION").to_string(),
        token: auth_token.clone(),
        binary_fingerprint: current_binary_fingerprint(),
    };

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let state = Arc::new(DaemonState {
        config: config.clone(),
        actual_port,
        auth_token,
        started_instant: Instant::now(),
        boot_binary_fingerprint: info.binary_fingerprint.clone(),
        last_activity: StdMutex::new(Instant::now()),
        active_requests: AtomicUsize::new(0),
        models,
        lsp: Arc::new(LspManager::new(config.lsp.clone())),
        workspaces: RwLock::new(HashMap::new()),
        shutdown_tx: StdMutex::new(Some(shutdown_tx)),
    });

    // Background Idle Shutdown & Resource Unload Manager
    let idle_state = Arc::clone(&state);
    let (idle_stop_tx, mut idle_stop_rx) = oneshot::channel::<()>();
    let idle_task = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_millis(
            idle_state.config.idle_check_interval_ms.max(50),
        ));
        loop {
            tokio::select! {
                _ = &mut idle_stop_rx => break,
                _ = ticker.tick() => {
                    if idle_state.config.reranker_idle_secs > 0 {
                        idle_state
                            .models
                            .unload_reranker_if_idle(Duration::from_secs(idle_state.config.reranker_idle_secs))
                            .await;
                    }
                    let emb_idle = std::env::var("SMGREP_EMBEDDER_IDLE_SECS")
                        .ok()
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(DEFAULT_EMBEDDER_IDLE_SECS);
                    if emb_idle > 0 {
                        idle_state
                            .models
                            .unload_embedders_if_idle(Duration::from_secs(emb_idle))
                            .await;
                    }
                    if idle_state.config.workspace_idle_secs > 0 {
                        idle_state
                            .evict_idle_workspaces(Duration::from_secs(idle_state.config.workspace_idle_secs))
                            .await;
                    }
                    if idle_state.lsp.idle_secs() > 0 {
                        idle_state
                            .lsp
                            .evict_idle_sessions(Duration::from_secs(idle_state.lsp.idle_secs()))
                            .await;
                    }
                    if idle_state.config.daemon_idle_secs > 0
                        && idle_state.active_requests.load(Ordering::Acquire) == 0
                        && idle_state.global_idle_elapsed()
                            >= Duration::from_secs(idle_state.config.daemon_idle_secs)
                    {
                        tracing::info!(
                            "Daemon reached daemon_idle_secs ({}s); initiating graceful shutdown",
                            idle_state.config.daemon_idle_secs
                        );
                        idle_state.trigger_shutdown();
                        break;
                    }
                }
            }
        }
    });

    let app = Router::new()
        .route("/v1/health", get(handle_health))
        .route("/v1/shutdown", post(handle_shutdown))
        .route("/v1/index", post(handle_index))
        .route("/v1/status", post(handle_status))
        .route("/v1/clean", post(handle_clean))
        .route("/v1/regex", post(handle_regex))
        .route("/v1/files", post(handle_files))
        .route("/v1/search", post(handle_search))
        .route("/v1/search-pair", post(handle_search_pair))
        .route("/v1/outline", post(handle_outline))
        .route("/v1/read", post(handle_read))
        .route("/v1/read-symbol", post(handle_read_symbol))
        .route("/v1/lsp/refs", post(handle_lsp_refs))
        .route("/v1/lsp/def", post(handle_lsp_def))
        .route("/v1/edit-symbol", post(handle_edit_symbol))
        .route("/v1/lsp/diag", post(handle_lsp_diag))
        .route("/v1/lsp/rename", post(handle_lsp_rename))
        .route("/v1/lsp/hover", post(handle_lsp_hover))
        .route("/v1/repo-map", post(handle_repo_map))
        .route("/v1/verify", post(handle_verify))
        .route("/v1/patch", post(handle_patch))
        .route("/v1/git/diff", post(handle_git_diff))
        .route("/v1/git/recent", post(handle_git_recent))
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&state),
            auth_and_host_middleware,
        ))
        .with_state(Arc::clone(&state));

    let cleanup_state = Arc::clone(&state);
    let cleanup_dir = config.runtime_dir.clone();
    let cleanup_pid = info.pid;

    let join_handle = tokio::spawn(async move {
        let server_res = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
            })
            .await;

        let _ = idle_stop_tx.send(());
        let _ = idle_task.await;
        cleanup_state.stop_all_watchers().await;
        cleanup_state.lsp.shutdown_all().await;
        cleanup_state.models.shutdown_all().await;
        remove_discovery_if_pid(&cleanup_dir, cleanup_pid);
        server_res.map_err(|e| anyhow!("Daemon HTTP server error: {e}"))
    });

    if let Err(err) = write_discovery_atomic(&config.runtime_dir, &info) {
        state.trigger_shutdown();
        return Err(err);
    }

    Ok(RunningDaemon {
        info,
        state,
        join_handle,
    })
}

/// Runs the daemon in the foreground until Ctrl+C, `/v1/shutdown`, or `daemon_idle_secs`.
pub async fn run_daemon_foreground(config: DaemonConfig) -> Result<()> {
    let running = start_daemon(config, Arc::new(ModelPool::new_default())).await?;
    let state_for_sig = Arc::clone(&running.state);
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            let mut sigterm = signal(SignalKind::terminate()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = async {
                    if let Some(ref mut s) = sigterm {
                        s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {}
            }
            state_for_sig.trigger_shutdown();
        }
        #[cfg(not(unix))]
        {
            if tokio::signal::ctrl_c().await.is_ok() {
                state_for_sig.trigger_shutdown();
            }
        }
    });
    running.join_handle.await??;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::client::percent_encode_header_value;
    use super::*;

    #[test]
    fn client_env_overrides_parses_valid_headers_and_ignores_invalid() {
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-smgrep-verify-timeout-secs",
            HeaderValue::from_static("12"),
        );
        headers.insert(
            "x-smgrep-trust-file",
            HeaderValue::from_str(&percent_encode_header_value("café/trusted.json")).unwrap(),
        );
        headers.insert(
            "x-smgrep-allow-ignored-read",
            HeaderValue::from_static("YES"),
        );
        headers.insert("x-smgrep-max-output-bytes", HeaderValue::from_static("256"));
        headers.insert("x-smgrep-lmdb-map-mb", HeaderValue::from_static("1024"));
        headers.insert("x-smgrep-chunk-mode", HeaderValue::from_static("LINES65"));

        let ov = ClientEnvOverrides::from_headers(&headers);
        assert_eq!(ov.verify_timeout_secs, Some(12));
        assert_eq!(ov.trust_file, Some(PathBuf::from("café/trusted.json")));
        assert_eq!(ov.allow_ignored_read, Some(true));
        assert_eq!(ov.max_output_bytes, Some(256));
        assert_eq!(ov.lmdb_map_mb, Some(1024));
        assert_eq!(ov.chunk_mode.as_deref(), Some("lines65"));

        let mut bad = HeaderMap::new();
        bad.insert(
            "x-smgrep-verify-timeout-secs",
            HeaderValue::from_static("0"),
        );
        bad.insert("x-smgrep-trust-file", HeaderValue::from_static("%ZZ"));
        bad.insert("x-smgrep-allow-ignored-read", HeaderValue::from_static("0"));
        bad.insert("x-smgrep-max-output-bytes", HeaderValue::from_static("0"));
        bad.insert("x-smgrep-lmdb-map-mb", HeaderValue::from_static("0"));
        bad.insert("x-smgrep-chunk-mode", HeaderValue::from_static("invalid"));

        let bad_ov = ClientEnvOverrides::from_headers(&bad);
        assert_eq!(bad_ov.verify_timeout_secs, None);
        assert_eq!(bad_ov.trust_file, None);
        assert_eq!(bad_ov.allow_ignored_read, Some(false));
        assert_eq!(bad_ov.max_output_bytes, None);
        assert_eq!(bad_ov.lmdb_map_mb, None);
        assert_eq!(bad_ov.chunk_mode, None);
    }
}
