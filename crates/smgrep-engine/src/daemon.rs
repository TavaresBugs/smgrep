//! Daemon HTTP multi-repositório (`axum`), pool compartilhado de modelos ONNX,
//! watch incremental por workspace e política global de Idle Shutdown (Etapa 1C).

use crate::embedder::{create_embedder, Embedder};
use crate::files::list_files;
use crate::git::{git_diff, git_recent};
use crate::lsp::{LspBridgeConfig, LspManager};
use crate::models::{resolve_model_spec, DEFAULT_MODEL_ID};
use crate::outline::extract_outline;
use crate::patch::{edit_symbol_native, patch_file};
use crate::read::read_lines;
use crate::regex_search::regex_search;
use crate::reranker::{NeuralReranker, Reranker};
use crate::search::hybrid_search;
use crate::store::{
    index_status, index_workspace, IndexManifest, IndexOptions, IndexReport, INDEX_DIR_NAME,
};
use crate::watch::FileWatcher;
use anyhow::{anyhow, Context, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use smgrep_core::{
    DaemonDiscoveryInfo, DaemonHealthResponse, DiagOptions, DiagnosticItem, FileEntry,
    FilesOptions, GitCommitEntry, GitDiffOptions, GitDiffResult, GitRecentOptions, IndexStatus,
    LspEditResult, LspRenameResult, PatchOptions, PatchResult, RegexMatch, RegexOptions, SearchHit,
    SearchOptions, SymbolOutline,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio::sync::{oneshot, Mutex, RwLock};

pub const DEFAULT_DAEMON_HOST: &str = "127.0.0.1";
pub const DEFAULT_DAEMON_PORT: u16 = 4444;
pub const DEFAULT_DAEMON_IDLE_SECS: u64 = 1800;
pub const DEFAULT_RERANKER_IDLE_SECS: u64 = 300;
pub const DEFAULT_EMBEDDER_IDLE_SECS: u64 = 600;
pub const DEFAULT_WORKSPACE_IDLE_SECS: u64 = 600;
pub const DEFAULT_DEBOUNCE_MS: u64 = 250;

pub type EmbedderFactory = Arc<dyn Fn(&str) -> Result<Box<dyn Embedder>> + Send + Sync>;
pub type RerankerFactory = Arc<dyn Fn() -> Result<Box<dyn Reranker>> + Send + Sync>;

/// Configuração de runtime do daemon multi-repositório.
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub host: String,
    pub port: u16,
    pub auto_port_fallback: bool,
    pub runtime_dir: PathBuf,
    pub debounce_ms: u64,
    pub daemon_idle_secs: u64,
    pub reranker_idle_secs: u64,
    pub workspace_idle_secs: u64,
    pub idle_check_interval_ms: u64,
    pub lsp: LspBridgeConfig,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        let host = std::env::var("SMGREP_HOST").unwrap_or_else(|_| DEFAULT_DAEMON_HOST.into());
        let port = std::env::var("SMGREP_PORT")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(DEFAULT_DAEMON_PORT);
        Self {
            host,
            port,
            auto_port_fallback: true,
            runtime_dir: default_runtime_dir(),
            debounce_ms: DEFAULT_DEBOUNCE_MS,
            daemon_idle_secs: DEFAULT_DAEMON_IDLE_SECS,
            reranker_idle_secs: DEFAULT_RERANKER_IDLE_SECS,
            workspace_idle_secs: DEFAULT_WORKSPACE_IDLE_SECS,
            idle_check_interval_ms: 1000,
            lsp: LspBridgeConfig::default(),
        }
    }
}

/// Diretório padrão cross-platform para `daemon.json`.
pub fn default_runtime_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("SMGREP_RUNTIME_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local).join("smgrep");
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Caches")
                .join("smgrep");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("smgrep");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".cache").join("smgrep");
    }
    std::env::temp_dir().join("smgrep")
}

pub fn discovery_file_path(runtime_dir: &Path) -> PathBuf {
    runtime_dir.join("daemon.json")
}

/// Gera um token criptográfico aleatório de 32 bytes (64 caracteres hex) via `OsRng`.
pub fn generate_auth_token() -> String {
    use rand::RngCore;
    let mut bytes = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Comparação em tempo constante para tokens Bearer.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Grava `daemon.json` atomicamente com permissão `0600` no Unix (somente leitura/escrita pelo dono).
pub fn write_discovery_atomic(runtime_dir: &Path, info: &DaemonDiscoveryInfo) -> Result<PathBuf> {
    std::fs::create_dir_all(runtime_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(runtime_dir, std::fs::Permissions::from_mode(0o700));
    }

    let target = discovery_file_path(runtime_dir);
    let tmp = runtime_dir.join(format!("daemon.json.tmp.{}", info.pid));
    let payload = serde_json::to_vec(info)?;

    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(&payload)?;
        f.sync_all()?;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(&tmp, payload)?;
    }

    std::fs::rename(&tmp, &target)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(target)
}

pub fn read_discovery(runtime_dir: &Path) -> Option<DaemonDiscoveryInfo> {
    let path = discovery_file_path(runtime_dir);
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

pub fn remove_discovery_if_pid(runtime_dir: &Path, pid: u32) {
    let path = discovery_file_path(runtime_dir);
    if let Some(info) = read_discovery(runtime_dir) {
        if info.pid == pid {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub fn remove_discovery_force(runtime_dir: &Path) {
    let _ = std::fs::remove_file(discovery_file_path(runtime_dir));
}

/// Verifica de forma leve se um PID ainda existe no SO.
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
    #[cfg(windows)]
    {
        let filter = format!("PID eq {pid}");
        let pid_token = format!("\"{pid}\"");
        std::process::Command::new("tasklist")
            .args(["/FI", &filter, "/FO", "CSV", "/NH"])
            .output()
            .map(|out| {
                out.status.success() && String::from_utf8_lossy(&out.stdout).contains(&pid_token)
            })
            .unwrap_or(false)
    }
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------- Contratos HTTP dos endpoints /v1/* ----------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexRequest {
    pub root: PathBuf,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub force: bool,
    #[serde(default)]
    pub switch_model: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatusRequest {
    pub root: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegexRequest {
    pub root: PathBuf,
    pub pattern: String,
    #[serde(flatten)]
    pub opts: RegexOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilesRequest {
    pub root: PathBuf,
    #[serde(flatten)]
    pub opts: FilesOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRequest {
    pub root: PathBuf,
    pub query: String,
    #[serde(flatten)]
    pub opts: SearchOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlineRequest {
    pub root: PathBuf,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadRequest {
    pub root: PathBuf,
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadResponse {
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShutdownResponse {
    pub ok: bool,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspRefsRequest {
    pub root: PathBuf,
    pub path: String,
    pub symbol: String,
    #[serde(default = "default_lsp_refs_limit")]
    pub limit: usize,
}

fn default_lsp_refs_limit() -> usize {
    50
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspDefRequest {
    pub root: PathBuf,
    pub path: String,
    pub symbol: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspEditRequest {
    pub root: PathBuf,
    pub path: String,
    pub symbol: String,
    pub new_body: String,
    #[serde(default)]
    pub start_line: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspDiagRequest {
    pub root: PathBuf,
    pub paths: Vec<String>,
    #[serde(default)]
    pub opts: DiagOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspRenameRequest {
    pub root: PathBuf,
    pub path: String,
    pub symbol: String,
    pub new_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitDiffRequest {
    pub root: PathBuf,
    #[serde(flatten)]
    pub opts: GitDiffOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitRecentRequest {
    pub root: PathBuf,
    #[serde(flatten)]
    pub opts: GitRecentOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchRequest {
    pub root: PathBuf,
    pub path: String,
    pub old_text: String,
    pub new_text: String,
    #[serde(default)]
    pub opts: PatchOptions,
}

// ---------- Pool compartilhado de modelos + Workspaces ----------

struct LoadedReranker {
    instance: Box<dyn Reranker>,
    last_used: Instant,
}

struct LoadedEmbedder {
    instance: Arc<Mutex<Box<dyn Embedder>>>,
    last_used: StdMutex<Instant>,
}

pub struct ModelPool {
    embedder_factory: EmbedderFactory,
    reranker_factory: RerankerFactory,
    embedders: RwLock<HashMap<String, LoadedEmbedder>>,
    reranker: Mutex<Option<LoadedReranker>>,
    embedder_loads_total: AtomicU64,
}

impl ModelPool {
    pub fn new_default() -> Self {
        let embedder_factory: EmbedderFactory =
            Arc::new(|model_id: &str| create_embedder(model_id));
        let reranker_factory: RerankerFactory = Arc::new(|| {
            let r = NeuralReranker::new()?;
            Ok(Box::new(r) as Box<dyn Reranker>)
        });
        Self::with_factories(embedder_factory, reranker_factory)
    }

    pub fn with_factories(
        embedder_factory: EmbedderFactory,
        reranker_factory: RerankerFactory,
    ) -> Self {
        Self {
            embedder_factory,
            reranker_factory,
            embedders: RwLock::new(HashMap::new()),
            reranker: Mutex::new(None),
            embedder_loads_total: AtomicU64::new(0),
        }
    }

    /// Retorna o embedder compartilhado para `model_id`, carregando-o no máximo 1 vez.
    pub async fn get_or_load_embedder(
        &self,
        model_id: &str,
    ) -> Result<Arc<Mutex<Box<dyn Embedder>>>> {
        let canonical_id = resolve_model_spec(model_id)
            .map(|s| s.id.to_string())
            .unwrap_or_else(|_| model_id.to_string());

        {
            let guard = self.embedders.read().await;
            if let Some(existing) = guard.get(&canonical_id) {
                if let Ok(mut ts) = existing.last_used.lock() {
                    *ts = Instant::now();
                }
                return Ok(Arc::clone(&existing.instance));
            }
        }

        let mut guard = self.embedders.write().await;
        if let Some(existing) = guard.get(&canonical_id) {
            if let Ok(mut ts) = existing.last_used.lock() {
                *ts = Instant::now();
            }
            return Ok(Arc::clone(&existing.instance));
        }

        let factory = Arc::clone(&self.embedder_factory);
        let id_clone = canonical_id.clone();
        let created = tokio::task::spawn_blocking(move || factory(&id_clone))
            .await
            .map_err(|e| anyhow!("Falha na thread de carregamento do embedder: {e}"))??;

        let arc = Arc::new(Mutex::new(created));
        guard.insert(
            canonical_id,
            LoadedEmbedder {
                instance: Arc::clone(&arc),
                last_used: StdMutex::new(Instant::now()),
            },
        );
        self.embedder_loads_total.fetch_add(1, Ordering::SeqCst);
        Ok(arc)
    }

    pub async fn loaded_embedder_ids(&self) -> Vec<String> {
        let guard = self.embedders.read().await;
        let mut ids: Vec<String> = guard.keys().cloned().collect();
        ids.sort();
        ids
    }

    pub fn embedder_loads_total(&self) -> u64 {
        self.embedder_loads_total.load(Ordering::SeqCst)
    }

    pub async fn is_reranker_loaded(&self) -> bool {
        self.reranker.lock().await.is_some()
    }

    /// Executa rerank carregando o `NeuralReranker` sob demanda e atualizando `last_used`.
    pub async fn rerank_docs(&self, query: &str, docs: &[String]) -> Result<Vec<(usize, f32)>> {
        let mut guard = self.reranker.lock().await;
        if guard.is_none() {
            let factory = Arc::clone(&self.reranker_factory);
            let loaded = tokio::task::spawn_blocking(move || factory())
                .await
                .map_err(|e| anyhow!("Falha ao inicializar reranker: {e}"))??;
            *guard = Some(LoadedReranker {
                instance: loaded,
                last_used: Instant::now(),
            });
        }
        let entry = guard.as_mut().expect("reranker acabou de ser carregado");
        entry.last_used = Instant::now();
        entry.instance.rerank(query, docs)
    }

    /// Descarrega o reranker se ocioso há pelo menos `idle_limit`.
    pub async fn unload_reranker_if_idle(&self, idle_limit: Duration) -> bool {
        let mut guard = self.reranker.lock().await;
        if let Some(ref entry) = *guard {
            if entry.last_used.elapsed() >= idle_limit {
                *guard = None;
                tracing::info!("NeuralReranker descarregado por inatividade");
                return true;
            }
        }
        false
    }

    /// Descarrega embedders ociosos há pelo menos `idle_limit` (encerrando eventual llama-server filho).
    pub async fn unload_embedders_if_idle(&self, idle_limit: Duration) -> usize {
        let mut guard = self.embedders.write().await;
        let stale: Vec<String> = guard
            .iter()
            .filter(|(_, entry)| {
                let expired = entry
                    .last_used
                    .lock()
                    .map(|ts| ts.elapsed() >= idle_limit)
                    .unwrap_or(false);
                expired && entry.instance.try_lock().is_ok()
            })
            .map(|(k, _)| k.clone())
            .collect();
        let count = stale.len();
        for key in stale {
            if guard.remove(&key).is_some() {
                tracing::info!("Embedder '{key}' descarregado por inatividade");
            }
        }
        count
    }

    /// Descarrega imediatamente todos os embedders e o reranker no encerramento do daemon.
    pub async fn shutdown_all(&self) {
        {
            let mut guard = self.embedders.write().await;
            guard.clear();
        }
        {
            let mut rr = self.reranker.lock().await;
            *rr = None;
        }
    }
}

struct WorkspaceEntry {
    root: PathBuf,
    index_lock: Arc<RwLock<()>>,
    last_activity: StdMutex<Instant>,
    watcher_stop: StdMutex<Option<oneshot::Sender<()>>>,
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
    last_activity: StdMutex<Instant>,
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
            .with_context(|| format!("Workspace inválido: {}", raw_root.display()))?;
        if !canonical.is_dir() {
            anyhow::bail!(
                "Caminho de workspace não é um diretório: {}",
                canonical.display()
            );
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
            }
        }

        Ok(entry)
    }

    fn spawn_workspace_watcher(self: &Arc<Self>, entry: &Arc<WorkspaceEntry>) -> Result<()> {
        let mut guard = entry
            .watcher_stop
            .lock()
            .map_err(|_| anyhow!("Lock do watcher corrompido"))?;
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
                        tracing::debug!("Watcher encerrado para {}", root.display());
                        break;
                    }
                    _ = interval.tick() => {
                        let events = watcher.poll_events();
                        if events.is_empty() {
                            continue;
                        }
                        tracing::debug!(
                            "Watch detectou {} evento(s) em {}; iniciando reindexação incremental",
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
                                tracing::warn!("Falha ao obter embedder no watcher: {err}");
                                continue;
                            }
                        };
                        let _write_guard = index_lock.write().await;
                        let mut emb_guard = emb_arc.lock().await;
                        if let Err(err) = index_workspace(&root, emb_guard.as_mut(), &IndexOptions::default()) {
                            tracing::warn!("Falha na reindexação incremental via watch em {}: {err}", root.display());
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
                tracing::info!("Workspace {} desativado por inatividade", key.display());
            }
        }
        count
    }

    async fn health_snapshot(&self) -> DaemonHealthResponse {
        let mut active_workspaces: Vec<String> = {
            let map = self.workspaces.read().await;
            map.keys().map(|p| p.display().to_string()).collect()
        };
        active_workspaces.sort();

        DaemonHealthResponse {
            ok: true,
            pid: std::process::id(),
            host: self.config.host.clone(),
            port: self.actual_port,
            version: env!("CARGO_PKG_VERSION").to_string(),
            uptime_secs: self.started_instant.elapsed().as_secs(),
            active_workspaces,
            loaded_embedders: self.models.loaded_embedder_ids().await,
            reranker_loaded: self.models.is_reranker_loaded().await,
            embedder_loads_total: self.models.embedder_loads_total(),
            daemon_idle_secs: self.config.daemon_idle_secs,
            reranker_idle_secs: self.config.reranker_idle_secs,
            workspace_idle_secs: self.config.workspace_idle_secs,
            lsp_idle_secs: self.lsp.idle_secs(),
            active_lsp_sessions: self.lsp.active_session_roots().await,
        }
    }
}

// ---------- Erro HTTP padronizado ----------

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

// ---------- Handlers HTTP (/v1/*) ----------

async fn handle_health(State(state): State<Arc<DaemonState>>) -> Json<DaemonHealthResponse> {
    // Health check não reseta idle timers para permitir testes/expiração limpa enquanto monitora.
    Json(state.health_snapshot().await)
}

async fn handle_shutdown(State(state): State<Arc<DaemonState>>) -> Json<ShutdownResponse> {
    state.trigger_shutdown();
    Json(ShutdownResponse {
        ok: true,
        message: "Encerrando smgrep daemon de forma limpa".into(),
    })
}

async fn handle_index(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<IndexRequest>,
) -> std::result::Result<Json<IndexReport>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let requested = req.model.as_deref().unwrap_or(DEFAULT_MODEL_ID);
    let model_id = resolve_model_spec(requested)
        .map(|s| s.id.to_string())
        .unwrap_or_else(|_| requested.to_string());

    if !req.force && !req.switch_model {
        let index_dir = ws.root.join(INDEX_DIR_NAME);
        if let Some(manifest) = IndexManifest::load(&index_dir).map_err(ApiError::internal)? {
            if manifest.model_id != model_id {
                return Err(ApiError::bad_request(format!(
                    "Mismatch de modelo no índice: workspace indexado com '{}', solicitado '{}'. Use --switch-model ou --force.",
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
    let mut emb_guard = emb_arc.lock().await;
    let report = index_workspace(&root, emb_guard.as_mut(), &opts).map_err(ApiError::internal)?;
    drop(emb_guard);
    drop(_write_guard);

    state
        .spawn_workspace_watcher(&ws)
        .map_err(ApiError::internal)?;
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
    Ok(Json(st))
}

async fn handle_regex(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<RegexRequest>,
) -> std::result::Result<Json<Vec<RegexMatch>>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let root = ws.root.clone();
    let matches = tokio::task::spawn_blocking(move || regex_search(&root, &req.pattern, &req.opts))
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
    Json(req): Json<ReadRequest>,
) -> std::result::Result<Json<ReadResponse>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, false)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let root = ws.root.clone();
    let content = tokio::task::spawn_blocking(move || {
        read_lines(&root, &req.path, req.start_line, req.end_line)
    })
    .await
    .map_err(|e| ApiError::internal(anyhow!("{e}")))?
    .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(Json(ReadResponse { content }))
}

struct PoolRerankerAdapter {
    pool: Arc<ModelPool>,
}

impl Reranker for PoolRerankerAdapter {
    fn rerank(&mut self, query: &str, documents: &[String]) -> Result<Vec<(usize, f32)>> {
        tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(self.pool.rerank_docs(query, documents))
        })
    }
}

async fn handle_search(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<SearchRequest>,
) -> std::result::Result<Json<Vec<SearchHit>>, ApiError> {
    state.touch_global();
    let ws = state
        .get_or_register_workspace(&req.root, true)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let _read_guard = ws.index_lock.read().await;
    let index_dir = ws.root.join(INDEX_DIR_NAME);
    let model_id = IndexManifest::load(&index_dir)
        .map_err(ApiError::internal)?
        .map(|m| m.model_id)
        .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());

    let emb_arc = state
        .models
        .get_or_load_embedder(&model_id)
        .await
        .map_err(ApiError::internal)?;

    let mut emb_guard = emb_arc.lock().await;
    let mut adapter = PoolRerankerAdapter {
        pool: Arc::clone(&state.models),
    };
    let rr_opt: Option<&mut dyn Reranker> = if req.opts.rerank {
        Some(&mut adapter)
    } else {
        None
    };

    let hits = hybrid_search(&ws.root, &req.query, &req.opts, emb_guard.as_mut(), rr_opt)
        .map_err(ApiError::internal)?;

    Ok(Json(hits))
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

async fn handle_lsp_edit(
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

    // Reindexação incremental imediata se o workspace já estiver indexado
    let index_dir = ws.root.join(INDEX_DIR_NAME);
    if let Ok(Some(manifest)) = IndexManifest::load(&index_dir) {
        if let Ok(emb_arc) = state.models.get_or_load_embedder(&manifest.model_id).await {
            let _write_guard = ws.index_lock.write().await;
            let mut emb_guard = emb_arc.lock().await;
            let _ = index_workspace(
                &ws.root,
                emb_guard.as_mut(),
                &IndexOptions {
                    force: false,
                    switch_model: false,
                },
            );
        }
    }

    ws.touch();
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
        .rename(&ws.root, &req.path, &req.symbol, &req.new_name)
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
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

    // Se o workspace já estiver indexado, dispara reindexação incremental imediata
    let index_dir = ws.root.join(INDEX_DIR_NAME);
    if let Ok(Some(manifest)) = IndexManifest::load(&index_dir) {
        if let Ok(emb_arc) = state.models.get_or_load_embedder(&manifest.model_id).await {
            let _write_guard = ws.index_lock.write().await;
            let mut emb_guard = emb_arc.lock().await;
            let _ = index_workspace(
                &ws.root,
                emb_guard.as_mut(),
                &IndexOptions {
                    force: false,
                    switch_model: false,
                },
            );
        }
    }

    ws.touch();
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

/// Middleware de segurança aplicado a todos os endpoints `/v1/*`:
/// 1. Valida o header `Host` contra allowlist estrita de loopback (bloqueia DNS rebinding com `403`);
/// 2. Exige `Authorization: Bearer <token>` em tempo constante (bloqueia acesso não autenticado com `401`).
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
            Json(serde_json::json!({ "error": "Host header não autorizado (proteção contra DNS rebinding)" })),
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
            Json(
                serde_json::json!({ "error": "Token de autenticação Bearer ausente ou inválido" }),
            ),
        )
            .into_response();
    }

    next.run(req).await
}

// ---------- Boot & Ciclo de Vida do Daemon ----------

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

/// Inicia o daemon HTTP multi-repositório em background (retornando handle para testes ou await).
pub async fn start_daemon(config: DaemonConfig, models: Arc<ModelPool>) -> Result<RunningDaemon> {
    let bind_addr = format!("{}:{}", config.host, config.port);
    let listener = match TcpListener::bind(&bind_addr).await {
        Ok(l) => l,
        Err(err) if config.auto_port_fallback => {
            tracing::warn!(
                "Porta {} indisponível ({err}); fazendo fallback para porta livre",
                bind_addr
            );
            TcpListener::bind(format!("{}:0", config.host)).await?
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
    };

    write_discovery_atomic(&config.runtime_dir, &info)?;

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let state = Arc::new(DaemonState {
        config: config.clone(),
        actual_port,
        auth_token,
        started_instant: Instant::now(),
        last_activity: StdMutex::new(Instant::now()),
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
                        && idle_state.global_idle_elapsed()
                            >= Duration::from_secs(idle_state.config.daemon_idle_secs)
                    {
                        tracing::info!(
                            "Daemon atingiu daemon_idle_secs ({}s); iniciando shutdown limpo",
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
        .route("/v1/regex", post(handle_regex))
        .route("/v1/files", post(handle_files))
        .route("/v1/search", post(handle_search))
        .route("/v1/outline", post(handle_outline))
        .route("/v1/read", post(handle_read))
        .route("/v1/lsp/refs", post(handle_lsp_refs))
        .route("/v1/lsp/def", post(handle_lsp_def))
        .route("/v1/lsp/edit", post(handle_lsp_edit))
        .route("/v1/lsp/diag", post(handle_lsp_diag))
        .route("/v1/lsp/rename", post(handle_lsp_rename))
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
        server_res.map_err(|e| anyhow!("Erro no servidor HTTP do daemon: {e}"))
    });

    Ok(RunningDaemon {
        info,
        state,
        join_handle,
    })
}

/// Executa o daemon em primeiro plano até receber Ctrl+C, `/v1/shutdown` ou `daemon_idle_secs`.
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

// ---------- Cliente HTTP do Daemon (usado pela CLI e testes) ----------

#[derive(Clone)]
pub struct DaemonClient {
    base_url: String,
    token: String,
    http: reqwest::Client,
}

impl DaemonClient {
    pub fn from_info(info: &DaemonDiscoveryInfo) -> Self {
        Self::with_token(info.base_url(), info.token.clone())
    }

    pub fn with_token(base_url: String, token: String) -> Self {
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(900))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            base_url,
            token,
            http,
        }
    }

    pub fn new(base_url: String) -> Self {
        Self::with_token(base_url, String::new())
    }

    /// Descobre um daemon saudável via `daemon.json`. Remove automaticamente `daemon.json` órfão.
    pub async fn discover_healthy(runtime_dir: &Path) -> Option<(DaemonDiscoveryInfo, Self)> {
        let info = read_discovery(runtime_dir)?;
        if !is_pid_alive(info.pid) {
            remove_discovery_if_pid(runtime_dir, info.pid);
            return None;
        }
        let client = Self::from_info(&info);
        match tokio::time::timeout(Duration::from_millis(800), client.health()).await {
            Ok(Ok(h)) if h.ok => Some((info, client)),
            _ => {
                remove_discovery_if_pid(runtime_dir, info.pid);
                None
            }
        }
    }

    /// Garante um daemon rodando (reutiliza existente ou faz auto-start detached em background).
    pub async fn ensure_running(
        runtime_dir: &Path,
        port: u16,
        daemon_idle_secs: u64,
        reranker_idle_secs: u64,
        workspace_idle_secs: u64,
    ) -> Result<(DaemonDiscoveryInfo, Self)> {
        if let Some(found) = Self::discover_healthy(runtime_dir).await {
            return Ok(found);
        }

        let exe = std::env::current_exe()
            .context("Não foi possível localizar o binário atual do smgrep para auto-start")?;
        let mut cmd = std::process::Command::new(exe);
        cmd.args([
            "--runtime-dir",
            &runtime_dir.to_string_lossy(),
            "daemon",
            "start",
            "--foreground",
            "--port",
            &port.to_string(),
            "--idle-secs",
            &daemon_idle_secs.to_string(),
            "--reranker-idle-secs",
            &reranker_idle_secs.to_string(),
            "--workspace-idle-secs",
            &workspace_idle_secs.to_string(),
        ]);
        cmd.stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        cmd.spawn()
            .context("Falha ao iniciar processo em background do smgrep daemon")?;

        let deadline = Instant::now() + Duration::from_secs(6);
        while Instant::now() < deadline {
            if let Some(found) = Self::discover_healthy(runtime_dir).await {
                return Ok(found);
            }
            tokio::time::sleep(Duration::from_millis(60)).await;
        }

        anyhow::bail!("Timeout aguardando smgrep daemon responder em /v1/health")
    }

    async fn post_json<Req: Serialize, Resp: for<'de> Deserialize<'de>>(
        &self,
        path: &str,
        body: &Req,
    ) -> Result<Resp> {
        let url = format!("{}{}", self.base_url, path);
        let mut req = self.http.post(&url).json(body);
        if !self.token.is_empty() {
            req = req.bearer_auth(&self.token);
        }
        let resp = req.send().await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                if let Some(err) = v.get("error").and_then(|e| e.as_str()) {
                    anyhow::bail!("{err}");
                }
            }
            anyhow::bail!("Daemon HTTP {status}: {text}");
        }
        Ok(resp.json::<Resp>().await?)
    }

    pub async fn health(&self) -> Result<DaemonHealthResponse> {
        let url = format!("{}/v1/health", self.base_url);
        let mut req = self.http.get(&url);
        if !self.token.is_empty() {
            req = req.bearer_auth(&self.token);
        }
        let resp = req.send().await?;
        if !resp.status().is_success() {
            anyhow::bail!("Health check falhou: HTTP {}", resp.status());
        }
        Ok(resp.json::<DaemonHealthResponse>().await?)
    }

    pub async fn shutdown(&self) -> Result<ShutdownResponse> {
        self.post_json("/v1/shutdown", &serde_json::json!({})).await
    }

    pub async fn index(&self, req: &IndexRequest) -> Result<IndexReport> {
        self.post_json("/v1/index", req).await
    }

    pub async fn status(&self, root: &Path) -> Result<IndexStatus> {
        self.post_json(
            "/v1/status",
            &StatusRequest {
                root: root.to_path_buf(),
            },
        )
        .await
    }

    pub async fn regex(
        &self,
        root: &Path,
        pattern: &str,
        opts: RegexOptions,
    ) -> Result<Vec<RegexMatch>> {
        self.post_json(
            "/v1/regex",
            &RegexRequest {
                root: root.to_path_buf(),
                pattern: pattern.to_string(),
                opts,
            },
        )
        .await
    }

    pub async fn files(&self, root: &Path, opts: FilesOptions) -> Result<Vec<FileEntry>> {
        self.post_json(
            "/v1/files",
            &FilesRequest {
                root: root.to_path_buf(),
                opts,
            },
        )
        .await
    }

    pub async fn search(
        &self,
        root: &Path,
        query: &str,
        opts: SearchOptions,
    ) -> Result<Vec<SearchHit>> {
        self.post_json(
            "/v1/search",
            &SearchRequest {
                root: root.to_path_buf(),
                query: query.to_string(),
                opts,
            },
        )
        .await
    }

    pub async fn outline(&self, root: &Path, path: &str) -> Result<Vec<SymbolOutline>> {
        self.post_json(
            "/v1/outline",
            &OutlineRequest {
                root: root.to_path_buf(),
                path: path.to_string(),
            },
        )
        .await
    }

    pub async fn read(
        &self,
        root: &Path,
        path: &str,
        start_line: usize,
        end_line: usize,
    ) -> Result<String> {
        let resp: ReadResponse = self
            .post_json(
                "/v1/read",
                &ReadRequest {
                    root: root.to_path_buf(),
                    path: path.to_string(),
                    start_line,
                    end_line,
                },
            )
            .await?;
        Ok(resp.content)
    }

    pub async fn lsp_refs(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        limit: usize,
    ) -> Result<Vec<RegexMatch>> {
        self.post_json(
            "/v1/lsp/refs",
            &LspRefsRequest {
                root: root.to_path_buf(),
                path: path.to_string(),
                symbol: symbol.to_string(),
                limit,
            },
        )
        .await
    }

    pub async fn lsp_def(&self, root: &Path, path: &str, symbol: &str) -> Result<Vec<SearchHit>> {
        self.post_json(
            "/v1/lsp/def",
            &LspDefRequest {
                root: root.to_path_buf(),
                path: path.to_string(),
                symbol: symbol.to_string(),
            },
        )
        .await
    }

    pub async fn lsp_edit(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        new_body: &str,
        start_line: Option<usize>,
    ) -> Result<LspEditResult> {
        self.post_json(
            "/v1/lsp/edit",
            &LspEditRequest {
                root: root.to_path_buf(),
                path: path.to_string(),
                symbol: symbol.to_string(),
                new_body: new_body.to_string(),
                start_line,
            },
        )
        .await
    }

    pub async fn lsp_diag(
        &self,
        root: &Path,
        paths: Vec<String>,
        opts: DiagOptions,
    ) -> Result<Vec<DiagnosticItem>> {
        self.post_json(
            "/v1/lsp/diag",
            &LspDiagRequest {
                root: root.to_path_buf(),
                paths,
                opts,
            },
        )
        .await
    }

    pub async fn lsp_rename(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        new_name: &str,
    ) -> Result<LspRenameResult> {
        self.post_json(
            "/v1/lsp/rename",
            &LspRenameRequest {
                root: root.to_path_buf(),
                path: path.to_string(),
                symbol: symbol.to_string(),
                new_name: new_name.to_string(),
            },
        )
        .await
    }

    pub async fn patch(
        &self,
        root: &Path,
        path: &str,
        old_text: &str,
        new_text: &str,
        opts: PatchOptions,
    ) -> Result<PatchResult> {
        self.post_json(
            "/v1/patch",
            &PatchRequest {
                root: root.to_path_buf(),
                path: path.to_string(),
                old_text: old_text.to_string(),
                new_text: new_text.to_string(),
                opts,
            },
        )
        .await
    }

    pub async fn git_diff(&self, root: &Path, opts: GitDiffOptions) -> Result<GitDiffResult> {
        self.post_json(
            "/v1/git/diff",
            &GitDiffRequest {
                root: root.to_path_buf(),
                opts,
            },
        )
        .await
    }

    pub async fn git_recent(
        &self,
        root: &Path,
        opts: GitRecentOptions,
    ) -> Result<Vec<GitCommitEntry>> {
        self.post_json(
            "/v1/git/recent",
            &GitRecentRequest {
                root: root.to_path_buf(),
                opts,
            },
        )
        .await
    }
}
