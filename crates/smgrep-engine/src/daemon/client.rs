//! Typed async HTTP client and daemon auto-start / stale-replacement orchestration.

use super::discovery::{
    apply_runtime_env_to_command, current_binary_fingerprint, is_connection_refused_error,
    is_daemon_binary_stale, is_pid_alive, read_discovery, remove_discovery_if_pid,
    resolve_current_exe_clean, try_acquire_daemon_start_lock,
};
use super::protocol::{
    FilesRequest, GitDiffRequest, GitRecentRequest, IndexRequest, LspDefRequest, LspDiagRequest,
    LspEditRequest, LspHoverRequest, LspHoverResponse, LspRefsRequest, LspRenameRequest,
    OutlineRequest, PatchRequest, ReadRequest, ReadResponse, ReadSymbolRequest, RegexRequest,
    RepoMapRequest, SearchPairRequest, SearchPairResponse, SearchRequest, ShutdownResponse,
    StatusRequest, VerifyRequest,
};
use crate::repo_map::{RepoMapOptions, RepoMapResult};
use crate::store::IndexReport;
use crate::verify::{VerifyOptions, VerifyResult};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use smgrep_core::{
    CleanReport, DaemonDiscoveryInfo, DaemonHealthResponse, DiagOptions, DiagnosticItem, FileEntry,
    FilesOptions, GitCommitEntry, GitDiffOptions, GitDiffResult, GitRecentOptions, IndexStatus,
    LspEditResult, LspRenameResult, PatchOptions, PatchResult, ReadSymbolResult, RegexMatch,
    RegexOptions, SearchHit, SearchOptions, SymbolOutline,
};
use std::path::Path;
use std::time::{Duration, Instant};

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

    /// Discovers a healthy daemon via `daemon.json`, automatically cleaning stale files.
    pub async fn discover_healthy(runtime_dir: &Path) -> Option<(DaemonDiscoveryInfo, Self)> {
        Self::discover_healthy_inner(runtime_dir, true).await
    }

    /// Discovers a healthy daemon via `daemon.json` without deleting `daemon.json`.
    /// Used by read-only inspection commands (`daemon status`, `doctor`) so sandboxed
    /// callers never unlink a live host daemon's discovery file.
    pub async fn discover_healthy_readonly(
        runtime_dir: &Path,
    ) -> Option<(DaemonDiscoveryInfo, Self)> {
        Self::discover_healthy_inner(runtime_dir, false).await
    }

    async fn discover_healthy_inner(
        runtime_dir: &Path,
        prune_stale: bool,
    ) -> Option<(DaemonDiscoveryInfo, Self)> {
        let info = read_discovery(runtime_dir)?;
        if !is_pid_alive(info.pid) {
            if prune_stale {
                remove_discovery_if_pid(runtime_dir, info.pid);
            }
            return None;
        }
        let client = Self::from_info(&info);
        match tokio::time::timeout(Duration::from_millis(1500), client.health()).await {
            Ok(Ok(h)) if h.ok => Some((info, client)),
            Ok(Err(err))
                if err
                    .downcast_ref::<reqwest::Error>()
                    .is_some_and(reqwest::Error::is_connect) =>
            {
                // Target PID is dead/reused or its port actively refuses connections; never unlink
                // a live host daemon's discovery file if sandbox/firewall returned EACCES/EPERM.
                if prune_stale
                    && (!is_pid_alive(info.pid) || is_connection_refused_error(err.as_ref()))
                {
                    remove_discovery_if_pid(runtime_dir, info.pid);
                }
                None
            }
            _ => {
                // Never delete daemon.json on transient health timeouts while the daemon PID is alive.
                if prune_stale && !is_pid_alive(info.pid) {
                    remove_discovery_if_pid(runtime_dir, info.pid);
                }
                None
            }
        }
    }

    /// Shuts down `info.pid` gracefully when its binary fingerprint differs from `local_fp`.
    /// Per-call HTTP timeouts prevent a hung stale daemon from stalling auto-start.
    pub async fn stop_stale_daemon_if_mismatched(
        runtime_dir: &Path,
        info: &DaemonDiscoveryInfo,
        client: &Self,
        local_fp: Option<&str>,
    ) -> bool {
        if !is_daemon_binary_stale(info, local_fp) {
            return false;
        }
        tracing::info!(
            "Detected stale smgrep daemon (pid {}, ver {}); restarting with current binary",
            info.pid,
            info.version
        );
        let _ = tokio::time::timeout(Duration::from_millis(1000), client.shutdown()).await;
        let stop_deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < stop_deadline {
            let same_discovery = read_discovery(runtime_dir).is_some_and(|d| d.pid == info.pid);
            let pid_alive = is_pid_alive(info.pid);
            let stopped = !pid_alive
                || !matches!(
                    tokio::time::timeout(Duration::from_millis(500), client.health()).await,
                    Ok(Ok(h)) if h.ok
                );
            if !pid_alive || (!same_discovery && stopped) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(40)).await;
        }
        remove_discovery_if_pid(runtime_dir, info.pid);
        true
    }

    /// Ensures a running daemon (reuses existing healthy instance or auto-starts in background).
    /// Replaces a stale background daemon transparently when the on-disk `smgrep` executable changed.
    /// Serializes cold-start spawning across concurrent processes via `daemon.start.lock`.
    pub async fn ensure_running(
        runtime_dir: &Path,
        port: u16,
        daemon_idle_secs: u64,
        reranker_idle_secs: u64,
        workspace_idle_secs: u64,
    ) -> Result<(DaemonDiscoveryInfo, Self)> {
        let lsp_idle_secs = std::env::var("SMGREP_LSP_IDLE_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(crate::lsp::DEFAULT_LSP_IDLE_SECS);
        Self::ensure_running_with_lsp_idle(
            runtime_dir,
            port,
            daemon_idle_secs,
            reranker_idle_secs,
            workspace_idle_secs,
            lsp_idle_secs,
        )
        .await
    }

    /// Variant of [`ensure_running`](Self::ensure_running) that forwards `lsp_idle_secs`.
    pub async fn ensure_running_with_lsp_idle(
        runtime_dir: &Path,
        port: u16,
        daemon_idle_secs: u64,
        reranker_idle_secs: u64,
        workspace_idle_secs: u64,
        lsp_idle_secs: u64,
    ) -> Result<(DaemonDiscoveryInfo, Self)> {
        let local_fp = current_binary_fingerprint();
        let overall_deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < overall_deadline {
            if let Some((info, client)) = Self::discover_healthy(runtime_dir).await {
                if !is_daemon_binary_stale(&info, local_fp.as_deref()) {
                    return Ok((info, client));
                }
            }

            let Some(_lock_guard) = try_acquire_daemon_start_lock(runtime_dir)? else {
                tokio::time::sleep(Duration::from_millis(60)).await;
                continue;
            };

            if let Some((info, client)) = Self::discover_healthy(runtime_dir).await {
                if !Self::stop_stale_daemon_if_mismatched(
                    runtime_dir,
                    &info,
                    &client,
                    local_fp.as_deref(),
                )
                .await
                {
                    return Ok((info, client));
                }
            }

            let exe = resolve_current_exe_clean()?;
            let mut cmd = std::process::Command::new(&exe);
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
                "--lsp-idle-secs",
                &lsp_idle_secs.to_string(),
            ]);
            apply_runtime_env_to_command(&mut cmd, exe.parent());
            cmd.stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
            cmd.spawn()
                .context("Failed to spawn background smgrep daemon process")?;

            let spawn_deadline = (Instant::now() + Duration::from_secs(8)).min(overall_deadline);
            while Instant::now() < spawn_deadline {
                if let Some(found) = Self::discover_healthy(runtime_dir).await {
                    return Ok(found);
                }
                tokio::time::sleep(Duration::from_millis(60)).await;
            }

            anyhow::bail!("Timed out waiting for smgrep daemon to respond on /v1/health");
        }

        anyhow::bail!("Timed out waiting for smgrep daemon to respond on /v1/health")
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
        req = attach_client_env_headers(req);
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

    pub async fn clean(&self, root: &Path) -> Result<CleanReport> {
        self.post_json(
            "/v1/clean",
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

    pub async fn search_pair(
        &self,
        root: &Path,
        query: &str,
        sem_opts: SearchOptions,
        hybrid_opts: SearchOptions,
    ) -> Result<(Vec<SearchHit>, Vec<SearchHit>)> {
        let resp: SearchPairResponse = self
            .post_json(
                "/v1/search-pair",
                &SearchPairRequest {
                    root: root.to_path_buf(),
                    query: query.to_string(),
                    sem_opts,
                    hybrid_opts,
                },
            )
            .await?;
        Ok((resp.sem_hits, resp.hybrid_hits))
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

    pub async fn read_symbol(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        start_line: Option<usize>,
        max_lines: Option<usize>,
    ) -> Result<ReadSymbolResult> {
        self.post_json(
            "/v1/read-symbol",
            &ReadSymbolRequest {
                root: root.to_path_buf(),
                path: path.to_string(),
                symbol: symbol.to_string(),
                start_line,
                max_lines,
            },
        )
        .await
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

    pub async fn edit_symbol(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        new_body: &str,
        start_line: Option<usize>,
    ) -> Result<LspEditResult> {
        self.post_json(
            "/v1/edit-symbol",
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

    pub async fn lsp_hover(&self, root: &Path, path: &str, symbol: &str) -> Result<Option<String>> {
        let resp: LspHoverResponse = self
            .post_json(
                "/v1/lsp/hover",
                &LspHoverRequest {
                    root: root.to_path_buf(),
                    path: path.to_string(),
                    symbol: symbol.to_string(),
                },
            )
            .await?;
        Ok(resp.hover)
    }

    pub async fn repo_map(&self, root: &Path, opts: &RepoMapOptions) -> Result<RepoMapResult> {
        self.post_json(
            "/v1/repo-map",
            &RepoMapRequest {
                root: root.to_path_buf(),
                opts: opts.clone(),
            },
        )
        .await
    }

    pub async fn verify(&self, root: &Path, opts: &VerifyOptions) -> Result<VerifyResult> {
        self.post_json(
            "/v1/verify",
            &VerifyRequest {
                root: root.to_path_buf(),
                opts: opts.clone(),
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
        line: Option<usize>,
    ) -> Result<LspRenameResult> {
        self.post_json(
            "/v1/lsp/rename",
            &LspRenameRequest {
                root: root.to_path_buf(),
                path: path.to_string(),
                symbol: symbol.to_string(),
                new_name: new_name.to_string(),
                line,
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

/// Percent-encodes `%`, ASCII control bytes (`< 0x20` / `0x7f`), and non-ASCII bytes (`>= 0x80`)
/// as `%XX` so arbitrary UTF-8 paths and values travel safely in HTTP headers.
pub(super) fn percent_encode_header_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for &b in raw.as_bytes() {
        if b == b'%' || !(0x20..0x7f).contains(&b) {
            out.push_str(&format!("%{b:02X}"));
        } else {
            out.push(b as char);
        }
    }
    out
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decodes `%XX` sequences produced by [`percent_encode_header_value`] back into UTF-8.
pub(super) fn percent_decode_header_value(encoded: &str) -> Option<String> {
    let bytes = encoded.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = hex_nibble(bytes[i + 1])?;
            let lo = hex_nibble(bytes[i + 2])?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn attach_client_env_headers(mut req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    if let Ok(raw) = std::env::var("SMGREP_VERIFY_TIMEOUT_SECS") {
        if let Ok(secs) = raw.trim().parse::<u64>() {
            if secs >= 1 {
                req = req.header("x-smgrep-verify-timeout-secs", secs.to_string());
            }
        }
    }
    if let Ok(raw) = std::env::var("SMGREP_TRUST_FILE") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            req = req.header("x-smgrep-trust-file", percent_encode_header_value(trimmed));
        }
    }
    if let Ok(raw) = std::env::var("SMGREP_ALLOW_IGNORED_READ") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let val = if matches!(trimmed.to_ascii_lowercase().as_str(), "1" | "true" | "yes") {
                "1"
            } else {
                "0"
            };
            req = req.header("x-smgrep-allow-ignored-read", val);
        }
    }
    if let Ok(raw) = std::env::var("SMGREP_MAX_OUTPUT_BYTES") {
        if let Ok(bytes) = raw.trim().parse::<usize>() {
            if bytes > 0 {
                req = req.header("x-smgrep-max-output-bytes", bytes.to_string());
            }
        }
    }
    if let Ok(raw) = std::env::var("SMGREP_LMDB_MAP_MB") {
        if let Ok(mb) = raw.trim().parse::<usize>() {
            if mb >= 1 {
                req = req.header("x-smgrep-lmdb-map-mb", mb.to_string());
            }
        }
    }
    if let Ok(raw) = std::env::var("SMGREP_CHUNK_MODE") {
        let lower = raw.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "ast" | "lines65" | "lines") {
            req = req.header("x-smgrep-chunk-mode", lower);
        }
    }
    req
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_encode_decode_header_value_round_trips() {
        let cases = [
            "/tmp/smgrep/trusted.json",
            r"C:\Users\Dev\AppData\Local\smgrep\trusted.json",
            "/tmp/my workspace/dir with spaces/trusted.json",
            "/tmp/100%real/%20literal%/trusted.json",
            "café/trusted.json",
            "line1\nline2\t\x7fend",
        ];
        for raw in cases {
            let encoded = percent_encode_header_value(raw);
            assert!(
                encoded.bytes().all(|b| (0x20..0x7f).contains(&b)),
                "encoded value must be printable ASCII: {encoded:?}"
            );
            let decoded = percent_decode_header_value(&encoded).expect("valid percent-encoding");
            assert_eq!(decoded, raw);
        }

        assert_eq!(
            percent_encode_header_value("café/trusted.json"),
            "caf%C3%A9/trusted.json"
        );
        assert_eq!(percent_decode_header_value("%"), None);
        assert_eq!(percent_decode_header_value("%2"), None);
        assert_eq!(percent_decode_header_value("%ZZ"), None);
        assert_eq!(percent_decode_header_value("%FF"), None);
    }
}
