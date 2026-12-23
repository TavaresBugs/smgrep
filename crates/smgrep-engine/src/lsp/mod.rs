//! Direct native LSP client (`Content-Length` JSON-RPC 2.0 over stdio) with optional
//! external bridge fallback (`SMGREP_LSP_COMMAND`).
//!
//! - Default mode (`"native"`): spawns language servers directly (`typescript-language-server`,
//!   `rust-analyzer`, `basedpyright-langserver`/`pyright-langserver`, `gopls`, `clangd`, `jdtls`,
//!   `csharp-ls`) or custom `--stdio` servers declared in `.smgrep.toml` `[lsp.<name>]`, with zero Python wrapper.
//! - Uses native Tree-sitter outlines (`outline.rs`) to resolve symbol positions (`line`, `character`)
//!   before invoking `textDocument/references`, `textDocument/definition`, `textDocument/diagnostic`,
//!   and `textDocument/rename`.
//! - Optional external bridge mode (`SMGREP_LSP_COMMAND=serena` or test overrides): communicates
//!   strictly over stdio JSON-RPC (`Apache-2.0` <-> `GPL-3.0-or-later` isolation).
//! - 100% lazy per-workspace startup + mandatory idle shutdown (`lsp_idle_secs`, default `600 s`).

mod native;
mod resolve;
mod serena_bridge;
#[cfg(test)]
mod tests;
mod workspace_edit;

use crate::repo_config::RepoConfig;
use crate::suggest::{
    check_symbol_in_local_outline, resolve_workspace_path_with_suggestions,
    suggest_symbol_not_found,
};
use anyhow::{bail, Context, Result};
use native::{
    extract_lsp_hover_text, locate_rename_cursor_utf16, locate_symbol_cursor_utf16,
    locate_symbol_outline_and_cursor_utf16, parse_lsp_locations_as_hits,
    parse_lsp_locations_as_matches, NativeLspSession,
};
pub use resolve::{detected_custom_lsp_servers, detected_native_lsp_servers};
use resolve::{LspServerSpec, NativeServerKind};
use serde_json::{json, Value};
use serena_bridge::{
    is_symbol_not_found_err, parse_serena_defs, parse_serena_diags, parse_serena_refs,
    parse_serena_rename, SerenaSession,
};
use smgrep_core::{
    normalize_rel_path, DiagOptions, DiagnosticItem, LspRenameResult, RegexMatch, SearchHit,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Mutex, RwLock};
use workspace_edit::apply_workspace_edit_with_hooks;

pub const DEFAULT_LSP_IDLE_SECS: u64 = 600;
pub const NATIVE_LSP_COMMAND: &str = "native";

/// Configuration for LSP sessions (defaults to direct native LSP servers).
#[derive(Debug, Clone)]
pub struct LspBridgeConfig {
    pub command: String,
    pub args: Vec<String>,
    pub idle_secs: u64,
    pub call_timeout_secs: u64,
}

impl Default for LspBridgeConfig {
    fn default() -> Self {
        let command = std::env::var("SMGREP_LSP_COMMAND")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| NATIVE_LSP_COMMAND.to_string());

        let args = if let Ok(raw) = std::env::var("SMGREP_LSP_ARGS") {
            if raw.trim().starts_with('[') {
                serde_json::from_str::<Vec<String>>(&raw).unwrap_or_default()
            } else {
                raw.split_whitespace().map(|s| s.to_string()).collect()
            }
        } else if command == "uvx" {
            vec![
                "--from".into(),
                "git+https://github.com/oraios/serena".into(),
                "serena".into(),
                "start-mcp-server".into(),
            ]
        } else if command == NATIVE_LSP_COMMAND {
            Vec::new()
        } else {
            vec!["start-mcp-server".into()]
        };

        let idle_secs = std::env::var("SMGREP_LSP_IDLE_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_LSP_IDLE_SECS);

        Self {
            command,
            args,
            idle_secs,
            call_timeout_secs: 60,
        }
    }
}

// ---------- Unified LspManager ----------

type NativeSessionKey = (PathBuf, LspServerSpec);
type NativeSessionMap = HashMap<NativeSessionKey, Arc<Mutex<NativeLspSession>>>;
type NativeSessionEntry = (NativeSessionKey, Arc<Mutex<NativeLspSession>>);

/// Manages lazy per-workspace LSP sessions (native direct LSP by default,
/// or external MCP bridge when `SMGREP_LSP_COMMAND` / custom `LspBridgeConfig` is set).
pub struct LspManager {
    config: LspBridgeConfig,
    native_sessions: RwLock<NativeSessionMap>,
    bridge_sessions: RwLock<HashMap<PathBuf, Arc<Mutex<SerenaSession>>>>,
}

impl LspManager {
    pub fn new(config: LspBridgeConfig) -> Self {
        Self {
            config,
            native_sessions: RwLock::new(HashMap::new()),
            bridge_sessions: RwLock::new(HashMap::new()),
        }
    }

    pub fn is_native_mode(&self) -> bool {
        self.config.command == NATIVE_LSP_COMMAND
    }

    pub fn idle_secs(&self) -> u64 {
        self.config.idle_secs
    }

    pub async fn active_session_roots(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        {
            let map = self.native_sessions.read().await;
            for (root, spec) in map.keys() {
                out.push(format!("{}:{}", root.display(), spec.label()));
            }
        }
        {
            let map = self.bridge_sessions.read().await;
            for root in map.keys() {
                out.push(root.display().to_string());
            }
        }
        out.sort();
        out
    }

    /// Non-blocking snapshot used by `/v1/health` so concurrent LSP calls never stall health checks.
    pub fn try_active_session_roots(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        if let Ok(map) = self.native_sessions.try_read() {
            for (root, spec) in map.keys() {
                out.push(format!("{}:{}", root.display(), spec.label()));
            }
        }
        if let Ok(map) = self.bridge_sessions.try_read() {
            for root in map.keys() {
                out.push(root.display().to_string());
            }
        }
        out.sort();
        out
    }

    pub async fn active_pids(&self) -> Vec<u32> {
        let mut pids = Vec::new();
        let native_list: Vec<Arc<Mutex<NativeLspSession>>> = {
            let map = self.native_sessions.read().await;
            map.values().cloned().collect()
        };
        for sess in native_list {
            let guard = sess.lock().await;
            if let Some(pid) = guard.pid {
                pids.push(pid);
            }
        }
        let bridge_list: Vec<Arc<Mutex<SerenaSession>>> = {
            let map = self.bridge_sessions.read().await;
            map.values().cloned().collect()
        };
        for sess in bridge_list {
            let guard = sess.lock().await;
            if let Some(pid) = guard.pid {
                pids.push(pid);
            }
        }
        pids
    }

    async fn get_or_spawn_native(
        &self,
        canon_root: &Path,
        spec: LspServerSpec,
    ) -> Result<Arc<Mutex<NativeLspSession>>> {
        let key = (canon_root.to_path_buf(), spec.clone());
        let cached = {
            let map = self.native_sessions.read().await;
            map.get(&key).cloned()
        };
        if let Some(sess) = cached {
            if sess.lock().await.is_alive() {
                return Ok(sess);
            }
            let evicted = {
                let mut map = self.native_sessions.write().await;
                if map.get(&key).is_some_and(|cur| Arc::ptr_eq(cur, &sess)) {
                    map.remove(&key)
                } else {
                    None
                }
            };
            if let Some(dead) = evicted {
                dead.lock().await.shutdown().await;
            }
        }

        let spawned =
            NativeLspSession::spawn(canon_root, spec, self.config.call_timeout_secs).await?;
        let arc = Arc::new(Mutex::new(spawned));
        let mut map = self.native_sessions.write().await;
        if let Some(existing) = map.get(&key).cloned() {
            drop(map);
            arc.lock().await.shutdown().await;
            return Ok(existing);
        }
        map.insert(key, arc.clone());
        Ok(arc)
    }

    async fn get_or_spawn_bridge(&self, canon_root: &Path) -> Result<Arc<Mutex<SerenaSession>>> {
        {
            let map = self.bridge_sessions.read().await;
            if let Some(sess) = map.get(canon_root) {
                return Ok(sess.clone());
            }
        }

        let spawned = SerenaSession::spawn_and_activate(&self.config, canon_root).await?;
        let arc = Arc::new(Mutex::new(spawned));
        let mut map = self.bridge_sessions.write().await;
        if let Some(existing) = map.get(canon_root).cloned() {
            drop(map);
            arc.lock().await.shutdown().await;
            return Ok(existing);
        }
        map.insert(canon_root.to_path_buf(), arc.clone());
        Ok(arc)
    }

    pub async fn evict_idle_sessions(&self, idle_limit: Duration) -> usize {
        if idle_limit.is_zero() {
            return 0;
        }
        let mut evicted = 0usize;

        let native_cand: Vec<NativeSessionEntry> = {
            let map = self.native_sessions.read().await;
            map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        };
        let mut native_stale = Vec::new();
        for (key, sess_arc) in native_cand {
            let guard = sess_arc.lock().await;
            if guard.last_used.elapsed() >= idle_limit {
                native_stale.push(key);
            }
        }
        for key in native_stale {
            let removed = {
                let mut map = self.native_sessions.write().await;
                map.remove(&key)
            };
            if let Some(sess_arc) = removed {
                sess_arc.lock().await.shutdown().await;
                evicted += 1;
            }
        }

        let bridge_cand: Vec<(PathBuf, Arc<Mutex<SerenaSession>>)> = {
            let map = self.bridge_sessions.read().await;
            map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        };
        let mut bridge_stale = Vec::new();
        for (root, sess_arc) in bridge_cand {
            let guard = sess_arc.lock().await;
            if guard.last_used.elapsed() >= idle_limit {
                bridge_stale.push(root);
            }
        }
        for root in bridge_stale {
            let removed = {
                let mut map = self.bridge_sessions.write().await;
                map.remove(&root)
            };
            if let Some(sess_arc) = removed {
                sess_arc.lock().await.shutdown().await;
                evicted += 1;
            }
        }

        evicted
    }

    pub async fn shutdown_all(&self) {
        let all_native: Vec<Arc<Mutex<NativeLspSession>>> = {
            let mut map = self.native_sessions.write().await;
            map.drain().map(|(_, v)| v).collect()
        };
        for sess in all_native {
            sess.lock().await.shutdown().await;
        }
        let all_bridge: Vec<Arc<Mutex<SerenaSession>>> = {
            let mut map = self.bridge_sessions.write().await;
            map.drain().map(|(_, v)| v).collect()
        };
        for sess in all_bridge {
            sess.lock().await.shutdown().await;
        }
    }

    /// `smg.refs(path, symbol, { limit? })` -> flat `Match[]`.
    pub async fn refs(
        &self,
        workspace_root: &Path,
        path: &str,
        symbol: &str,
        limit: usize,
    ) -> Result<Vec<RegexMatch>> {
        let canon_root = workspace_root
            .canonicalize()
            .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
        let canon_target = resolve_workspace_path_with_suggestions(&canon_root, path)?;
        let rel = normalize_rel_path(&canon_root, &canon_target)?;
        let cap = if limit == 0 { 50 } else { limit };

        if check_symbol_in_local_outline(&canon_root, &rel, symbol) == Some(false) {
            bail!("{}", suggest_symbol_not_found(&canon_root, &rel, symbol));
        }

        if self.is_native_mode() {
            let spec = LspServerSpec::resolve(&canon_root, &canon_target, &rel)?;
            let (line0, char0) =
                locate_symbol_cursor_utf16(&canon_root, &canon_target, &rel, symbol)?;
            let sess_arc = self.get_or_spawn_native(&canon_root, spec).await?;
            let timeout = Duration::from_secs(self.config.call_timeout_secs.max(5));
            let mut sess = sess_arc.lock().await;
            sess.refresh_opened_docs().await?;
            let uri = sess
                .ensure_open_and_wait(&canon_target, Duration::from_secs(10))
                .await?;
            let mut matches = Vec::new();
            let attempts = sess.cold_retry_attempts();
            for attempt in 0..attempts {
                let raw = sess
                    .lsp_call(
                        "textDocument/references",
                        json!({
                            "textDocument": { "uri": uri },
                            "position": { "line": line0, "character": char0 },
                            "context": { "includeDeclaration": false }
                        }),
                        timeout,
                    )
                    .await?;
                matches = parse_lsp_locations_as_matches(&canon_root, &raw, cap);
                if !matches.is_empty() || attempt + 1 >= attempts {
                    break;
                }
                sess.pump_idle_notifications(Duration::from_millis(450))
                    .await;
            }
            return Ok(matches);
        }

        let sess_arc = self.get_or_spawn_bridge(&canon_root).await?;
        let timeout = Duration::from_secs(self.config.call_timeout_secs.max(5));
        let raw = {
            let mut sess = sess_arc.lock().await;
            match sess
                .call_tool(
                    "find_referencing_symbols",
                    json!({ "name_path": symbol, "relative_path": rel }),
                    timeout,
                )
                .await
            {
                Ok(v) => v,
                Err(err) if is_symbol_not_found_err(&err) => {
                    bail!("{}", suggest_symbol_not_found(&canon_root, &rel, symbol));
                }
                Err(err) => return Err(err),
            }
        };

        Ok(parse_serena_refs(&canon_root, &raw, cap))
    }

    /// `smg.def(path, symbol)` -> flat `Hit[]`.
    pub async fn def(
        &self,
        workspace_root: &Path,
        path: &str,
        symbol: &str,
    ) -> Result<Vec<SearchHit>> {
        let canon_root = workspace_root
            .canonicalize()
            .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
        let canon_target = resolve_workspace_path_with_suggestions(&canon_root, path)?;
        let rel = normalize_rel_path(&canon_root, &canon_target)?;

        if check_symbol_in_local_outline(&canon_root, &rel, symbol) == Some(false) {
            bail!("{}", suggest_symbol_not_found(&canon_root, &rel, symbol));
        }

        if self.is_native_mode() {
            let spec = LspServerSpec::resolve(&canon_root, &canon_target, &rel)?;
            let (chosen, line0, char0) =
                locate_symbol_outline_and_cursor_utf16(&canon_root, &canon_target, &rel, symbol)?;
            let sess_arc = self.get_or_spawn_native(&canon_root, spec).await?;
            let timeout = Duration::from_secs(self.config.call_timeout_secs.max(5));
            let mut sess = sess_arc.lock().await;
            sess.refresh_opened_docs().await?;
            let uri = sess
                .ensure_open_and_wait(&canon_target, Duration::from_secs(10))
                .await?;
            let attempts = sess.cold_retry_attempts();
            let mut hits = Vec::new();
            for attempt in 0..attempts {
                let raw = sess
                    .lsp_call(
                        "textDocument/definition",
                        json!({
                            "textDocument": { "uri": uri },
                            "position": { "line": line0, "character": char0 }
                        }),
                        timeout,
                    )
                    .await?;
                hits = parse_lsp_locations_as_hits(&canon_root, symbol, &raw);
                if !hits.is_empty() || attempt + 1 >= attempts {
                    break;
                }
                sess.pump_idle_notifications(Duration::from_millis(450))
                    .await;
            }
            if hits.is_empty() {
                // `chosen` was already confirmed in `rel`'s local AST outline; fall back to its
                // declaration span instead of falsely claiming the symbol does not exist.
                hits.push(SearchHit {
                    path: rel,
                    start_line: chosen.start_line,
                    end_line: chosen.end_line,
                    symbol: Some(chosen.name),
                    kind: Some(chosen.kind),
                    signature: chosen.signature,
                    score: 1.0,
                    match_pct: None,
                    snippet: None,
                    content: None,
                });
            }
            return Ok(hits);
        }

        let sess_arc = self.get_or_spawn_bridge(&canon_root).await?;
        let timeout = Duration::from_secs(self.config.call_timeout_secs.max(5));
        let raw = {
            let mut sess = sess_arc.lock().await;
            match sess
                .call_tool(
                    "find_symbol",
                    json!({
                        "name_path_pattern": symbol,
                        "relative_path": rel,
                        "include_body": false
                    }),
                    timeout,
                )
                .await
            {
                Ok(v) => v,
                Err(err) if is_symbol_not_found_err(&err) => {
                    bail!("{}", suggest_symbol_not_found(&canon_root, &rel, symbol));
                }
                Err(err) => return Err(err),
            }
        };

        let hits = parse_serena_defs(&canon_root, &rel, symbol, &raw);
        if hits.is_empty() {
            bail!("{}", suggest_symbol_not_found(&canon_root, &rel, symbol));
        }
        Ok(hits)
    }

    /// `smg.hover(path, symbol)` -> compact type/signature/doc summary via native LSP.
    pub async fn hover(
        &self,
        workspace_root: &Path,
        path: &str,
        symbol: &str,
    ) -> Result<Option<String>> {
        let canon_root = workspace_root
            .canonicalize()
            .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
        let canon_target = resolve_workspace_path_with_suggestions(&canon_root, path)?;
        let rel = normalize_rel_path(&canon_root, &canon_target)?;

        if check_symbol_in_local_outline(&canon_root, &rel, symbol) == Some(false) {
            bail!("{}", suggest_symbol_not_found(&canon_root, &rel, symbol));
        }

        if self.is_native_mode() {
            let spec = LspServerSpec::resolve(&canon_root, &canon_target, &rel)?;
            let (line0, char0) =
                locate_symbol_cursor_utf16(&canon_root, &canon_target, &rel, symbol)?;
            let sess_arc = self.get_or_spawn_native(&canon_root, spec).await?;
            let timeout = Duration::from_secs(self.config.call_timeout_secs.max(5));
            let mut sess = sess_arc.lock().await;
            sess.refresh_opened_docs().await?;
            let uri = sess
                .ensure_open_and_wait(&canon_target, Duration::from_secs(10))
                .await?;
            let attempts = sess.cold_retry_attempts().min(2);
            let mut parsed = None;
            for attempt in 0..attempts {
                let raw = sess
                    .lsp_call(
                        "textDocument/hover",
                        json!({
                            "textDocument": { "uri": uri },
                            "position": { "line": line0, "character": char0 }
                        }),
                        timeout,
                    )
                    .await?;
                parsed = extract_lsp_hover_text(&raw);
                if parsed.is_some() || attempt + 1 >= attempts {
                    break;
                }
                sess.pump_idle_notifications(Duration::from_millis(450))
                    .await;
            }
            return Ok(parsed);
        }

        let hits = self.def(workspace_root, path, symbol).await?;
        Ok(hits.into_iter().next().and_then(|h| h.signature))
    }

    /// `smg.diag(paths, { severity?, limit? })` -> `DiagnosticItem[]`.
    pub async fn diag(
        &self,
        workspace_root: &Path,
        paths: &[String],
        opts: &DiagOptions,
    ) -> Result<Vec<DiagnosticItem>> {
        if paths.is_empty() {
            bail!("smg.diag(paths): provide at least one file.");
        }
        let canon_root = workspace_root
            .canonicalize()
            .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;

        let mut targets = Vec::new();
        for p in paths.iter().take(25) {
            let canon_target = resolve_workspace_path_with_suggestions(&canon_root, p)?;
            let rel = normalize_rel_path(&canon_root, &canon_target)?;
            if !targets.iter().any(|(_, r)| r == &rel) {
                targets.push((canon_target, rel));
            }
        }

        let limit = if opts.limit == 0 { 50 } else { opts.limit };
        let sev_filter = opts.severity.as_deref().map(normalize_severity);
        let timeout = Duration::from_secs(self.config.call_timeout_secs.max(5));
        let mut all_diags = Vec::new();

        if self.is_native_mode() {
            // Group targets by resolved server spec so push-only servers open the whole batch
            // and share a single notification pump instead of waiting serially per clean file.
            let mut spec_groups: Vec<(LspServerSpec, Vec<(PathBuf, String)>)> = Vec::new();
            for (canon_target, rel) in targets {
                let spec = LspServerSpec::resolve(&canon_root, &canon_target, &rel)?;
                if let Some((_, list)) = spec_groups.iter_mut().find(|(s, _)| s == &spec) {
                    list.push((canon_target, rel));
                } else {
                    spec_groups.push((spec, vec![(canon_target, rel)]));
                }
            }

            for (spec, group_targets) in spec_groups {
                let sess_arc = self.get_or_spawn_native(&canon_root, spec).await?;
                let mut sess = sess_arc.lock().await;
                sess.refresh_opened_docs().await?;

                let mut opened: Vec<(String, String)> = Vec::with_capacity(group_targets.len());
                for (canon_target, rel) in &group_targets {
                    let uri = sess.ensure_open(canon_target).await?;
                    opened.push((rel.clone(), uri));
                }

                // Prefer pull diagnostics (LSP 3.17); remember capability per session so push-only
                // servers (e.g. typescript-language-server) skip redundant MethodNotFound calls.
                let mut resolved_per_file: Vec<(String, String, bool, Vec<DiagnosticItem>)> =
                    Vec::with_capacity(opened.len());
                for (rel, uri) in opened {
                    let mut file_diags: Vec<DiagnosticItem> = Vec::new();
                    let mut got_authoritative = false;

                    if sess.supports_pull_diagnostics != Some(false) {
                        match sess
                            .lsp_call(
                                "textDocument/diagnostic",
                                json!({ "textDocument": { "uri": uri } }),
                                timeout.min(Duration::from_secs(10)),
                            )
                            .await
                        {
                            Ok(pull_res) => {
                                if let Some(items) =
                                    pull_res.get("items").and_then(|v| v.as_array())
                                {
                                    sess.supports_pull_diagnostics = Some(true);
                                    sess.workspace_ready = true;
                                    got_authoritative = true;
                                    for item in items {
                                        if let Some(obj) = item.as_object() {
                                            if let Some(d) =
                                                parse_diag_object(&canon_root, &rel, obj)
                                            {
                                                file_diags.push(d);
                                            }
                                        }
                                    }
                                } else if pull_res.get("kind").and_then(|v| v.as_str())
                                    == Some("unchanged")
                                {
                                    sess.supports_pull_diagnostics = Some(true);
                                    if sess.diagnostics_by_uri.contains_key(&uri) {
                                        got_authoritative = true;
                                    }
                                }
                            }
                            Err(err) => {
                                let msg = err.to_string();
                                if msg.contains("LSP (-32601)")
                                    || msg.contains("LSP (-32600)")
                                    || msg.to_ascii_lowercase().contains("method not found")
                                    || msg.to_ascii_lowercase().contains("not supported")
                                {
                                    sess.supports_pull_diagnostics = Some(false);
                                }
                            }
                        }
                    }

                    resolved_per_file.push((rel, uri, got_authoritative, file_diags));
                }

                let pending_uris: Vec<String> = resolved_per_file
                    .iter()
                    .filter(|(_, uri, got_auth, _)| {
                        !*got_auth && !sess.diagnostics_by_uri.contains_key(uri)
                    })
                    .map(|(_, uri, _, _)| uri.clone())
                    .collect();
                if !pending_uris.is_empty() {
                    sess.pump_notifications_until_all(&pending_uris, Duration::from_millis(2500))
                        .await;
                }

                for (rel, uri, got_authoritative, mut file_diags) in resolved_per_file {
                    if !got_authoritative {
                        if let Some(raw_arr) = sess.diagnostics_by_uri.get(&uri) {
                            for item in raw_arr {
                                if let Some(obj) = item.as_object() {
                                    if let Some(d) = parse_diag_object(&canon_root, &rel, obj) {
                                        file_diags.push(d);
                                    }
                                }
                            }
                        }
                    }

                    for item in file_diags {
                        if let Some(ref want) = sev_filter {
                            if &item.severity != want {
                                continue;
                            }
                        }
                        all_diags.push(item);
                        if all_diags.len() >= limit {
                            return Ok(all_diags);
                        }
                    }
                }
            }
            return Ok(all_diags);
        }

        let sess_arc = self.get_or_spawn_bridge(&canon_root).await?;
        for (_, rel) in &targets {
            let raw = {
                let mut sess = sess_arc.lock().await;
                sess.call_tool(
                    "get_diagnostics_for_file",
                    json!({ "relative_path": rel }),
                    timeout,
                )
                .await?
            };
            let parsed = parse_serena_diags(&canon_root, rel, &raw);
            for item in parsed {
                if let Some(ref want) = sev_filter {
                    if &item.severity != want {
                        continue;
                    }
                }
                all_diags.push(item);
                if all_diags.len() >= limit {
                    return Ok(all_diags);
                }
            }
        }

        Ok(all_diags)
    }

    /// Spawns applicable native language servers in the background and opens one entry file
    /// per server so initial workspace analysis overlaps with the agent's read steps.
    pub async fn prewarm_workspace(&self, workspace_root: &Path) -> usize {
        if !self.is_native_mode() {
            return 0;
        }
        let Ok(canon_root) = workspace_root.canonicalize() else {
            return 0;
        };

        let mut candidates: Vec<(LspServerSpec, Option<PathBuf>)> = Vec::new();
        let push_native = |list: &mut Vec<(LspServerSpec, Option<PathBuf>)>,
                           kind: NativeServerKind,
                           rels: &[&str]| {
            let spec = LspServerSpec::Native(kind);
            if list.iter().any(|(s, _)| s == &spec) {
                return;
            }
            let entry = rels
                .iter()
                .map(|r| canon_root.join(r))
                .find(|p| p.is_file());
            list.push((spec, entry));
        };

        if canon_root.join("Cargo.toml").is_file() {
            push_native(
                &mut candidates,
                NativeServerKind::Rust,
                &["src/lib.rs", "src/main.rs"],
            );
        }
        if canon_root.join("tsconfig.json").is_file()
            || canon_root.join("tsconfig.base.json").is_file()
            || canon_root.join("package.json").is_file()
        {
            push_native(
                &mut candidates,
                NativeServerKind::TypeScript,
                &[
                    "src/index.ts",
                    "src/main.ts",
                    "apps/web/src/app/page.tsx",
                    "index.ts",
                ],
            );
        }
        if canon_root.join("pyproject.toml").is_file()
            || canon_root.join("requirements.txt").is_file()
        {
            push_native(
                &mut candidates,
                NativeServerKind::Python,
                &["src/__init__.py", "main.py", "app.py"],
            );
        }
        if canon_root.join("go.mod").is_file() {
            push_native(&mut candidates, NativeServerKind::Go, &["main.go"]);
        }

        let cfg = RepoConfig::load(&canon_root);
        for custom in cfg.lsp_servers.into_values() {
            if custom.command.trim().is_empty() || custom.extensions.is_empty() {
                continue;
            }
            let spec = LspServerSpec::Custom {
                name: custom.name,
                command: custom.command,
                args: custom.args,
                language_id: custom.language_id,
            };
            if !candidates.iter().any(|(s, _)| s == &spec) {
                candidates.push((spec, None));
            }
        }

        let mut started = 0usize;
        for (spec, entry_opt) in candidates {
            let key = (canon_root.clone(), spec.clone());
            {
                let map = self.native_sessions.read().await;
                if map.contains_key(&key) {
                    continue;
                }
            }
            if spec.resolve_binary(&canon_root).is_err() {
                continue;
            }
            if let Ok(sess_arc) = self.get_or_spawn_native(&canon_root, spec).await {
                if let Some(entry_path) = entry_opt {
                    let mut sess = sess_arc.lock().await;
                    let _ = sess.ensure_open(&entry_path).await;
                }
                started += 1;
            }
        }
        started
    }

    /// `smg.rename(path, symbol, newName, opts?)` -> workspace-wide safe rename.
    pub async fn rename(
        &self,
        workspace_root: &Path,
        path: &str,
        symbol: &str,
        new_name: &str,
        line: Option<usize>,
    ) -> Result<LspRenameResult> {
        let new_name = new_name.trim();
        if new_name.is_empty() {
            bail!("smg.rename(path, symbol, newName): `newName` cannot be empty.");
        }
        let canon_root = workspace_root
            .canonicalize()
            .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
        let canon_target = resolve_workspace_path_with_suggestions(&canon_root, path)?;
        let rel = normalize_rel_path(&canon_root, &canon_target)?;

        if self.is_native_mode() {
            let spec = LspServerSpec::resolve(&canon_root, &canon_target, &rel)?;
            let (line0, char0) =
                locate_rename_cursor_utf16(&canon_root, &canon_target, &rel, symbol, line)?;
            let sess_arc = self.get_or_spawn_native(&canon_root, spec).await?;
            let timeout = Duration::from_secs(self.config.call_timeout_secs.max(5));
            let (workspace_edit, expected_hashes) = {
                let mut sess = sess_arc.lock().await;
                sess.refresh_opened_docs().await?;
                let uri = sess
                    .ensure_open_and_wait(&canon_target, Duration::from_secs(10))
                    .await?;
                let hashes: HashMap<PathBuf, [u8; 32]> = sess
                    .opened_docs
                    .iter()
                    .map(|(p, (_, hash))| (p.clone(), *hash))
                    .collect();
                let max_attempts = sess.cold_retry_attempts();
                let mut edit = Value::Null;
                for attempt in 0..max_attempts {
                    edit = sess
                        .lsp_call(
                            "textDocument/rename",
                            json!({
                                "textDocument": { "uri": uri },
                                "position": { "line": line0, "character": char0 },
                                "newName": new_name
                            }),
                            timeout,
                        )
                        .await?;
                    if !edit.is_null() {
                        sess.workspace_ready = true;
                        break;
                    }
                    if attempt + 1 < max_attempts {
                        sess.pump_idle_notifications(Duration::from_millis(500))
                            .await;
                    }
                }
                (edit, hashes)
            };
            return apply_workspace_edit_with_hooks(
                &canon_root,
                symbol,
                new_name,
                &workspace_edit,
                &expected_hashes,
                |_, _, _| {},
            );
        }

        if line.is_some() {
            bail!("smg.rename(..., {{ line }}) is only supported with native LSP servers.");
        }
        if check_symbol_in_local_outline(&canon_root, &rel, symbol) == Some(false) {
            bail!("{}", suggest_symbol_not_found(&canon_root, &rel, symbol));
        }

        let sess_arc = self.get_or_spawn_bridge(&canon_root).await?;
        let timeout = Duration::from_secs(self.config.call_timeout_secs.max(5));
        let raw = {
            let mut sess = sess_arc.lock().await;
            match sess
                .call_tool(
                    "rename_symbol",
                    json!({
                        "name_path": symbol,
                        "relative_path": rel,
                        "new_name": new_name
                    }),
                    timeout,
                )
                .await
            {
                Ok(v) => v,
                Err(err) if is_symbol_not_found_err(&err) => {
                    bail!("{}", suggest_symbol_not_found(&canon_root, &rel, symbol));
                }
                Err(err) => return Err(err),
            }
        };

        parse_serena_rename(&canon_root, symbol, new_name, &raw)
    }
}

pub(super) fn path_to_file_uri(path: &Path) -> String {
    let raw_lossy = path.to_string_lossy();
    let stripped = raw_lossy.strip_prefix(r"\\?\").unwrap_or(&raw_lossy);
    let raw = stripped.replace('\\', "/");
    let mut encoded = String::from("file://");
    if !raw.starts_with('/') {
        encoded.push('/');
    }
    for b in raw.as_bytes() {
        match *b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'/' | b'-' | b'_' | b'.' | b'~' | b':' => {
                encoded.push(*b as char)
            }
            _ => encoded.push_str(&format!("%{:02X}", b)),
        }
    }
    encoded
}

pub(super) fn file_uri_to_path(uri: &str) -> Option<PathBuf> {
    let raw_after_scheme = uri.strip_prefix("file://")?;
    let rest = if raw_after_scheme.starts_with('/') {
        raw_after_scheme
    } else if raw_after_scheme.len() >= 10
        && raw_after_scheme[..9].eq_ignore_ascii_case("localhost")
        && raw_after_scheme.as_bytes()[9] == b'/'
    {
        &raw_after_scheme[9..]
    } else {
        // Reject remote hosts (`file://host/path`) per RFC 8089 security hygiene.
        return None;
    };
    let mut bytes = Vec::with_capacity(rest.len());
    let raw = rest.as_bytes();
    let mut i = 0usize;
    while i < raw.len() {
        if raw[i] == b'%' && i + 2 < raw.len() {
            if let (Some(hi), Some(lo)) = (hex_val(raw[i + 1]), hex_val(raw[i + 2])) {
                bytes.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        bytes.push(raw[i]);
        i += 1;
    }
    let decoded = String::from_utf8(bytes).ok()?;
    let b = decoded.as_bytes();
    let normalized = if b.len() >= 3 && b[0] == b'/' && b[1].is_ascii_alphabetic() && b[2] == b':' {
        &decoded[1..]
    } else {
        decoded.as_str()
    };
    Some(PathBuf::from(normalized))
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub(super) fn extract_signature_from_info(info: &str) -> Option<String> {
    let head = info.split("\n---").next().unwrap_or(info);
    let mut blocks = Vec::new();
    let mut in_fence = false;
    let mut current = Vec::new();
    for line in head.lines() {
        if line.trim_start().starts_with("```") {
            if in_fence {
                if !current.is_empty() {
                    blocks.push(current.join(" "));
                    current.clear();
                }
                in_fence = false;
            } else {
                in_fence = true;
            }
        } else if in_fence {
            let t = line.trim();
            if !t.is_empty() {
                current.push(t.to_string());
            }
        }
    }
    blocks
        .into_iter()
        .last()
        .map(|s| truncate_single_line(&s, 200))
}

pub(super) fn clean_rel_path(canon_root: &Path, raw: &str) -> String {
    let p = Path::new(raw.trim());
    if p.is_absolute() {
        normalize_rel_path(canon_root, p).unwrap_or_else(|_| raw.replace('\\', "/"))
    } else {
        raw.trim()
            .replace('\\', "/")
            .trim_start_matches("./")
            .to_string()
    }
}

pub(super) fn truncate_single_line(s: &str, max_chars: usize) -> String {
    let single = s
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if single.chars().count() <= max_chars {
        single
    } else {
        let cut: String = single.chars().take(max_chars.saturating_sub(3)).collect();
        format!("{cut}...")
    }
}

pub(super) fn normalize_severity(raw: &str) -> String {
    match raw.trim().to_lowercase().as_str() {
        "error" | "err" | "1" => "error".to_string(),
        "warning" | "warn" | "2" => "warn".to_string(),
        "info" | "information" | "3" => "info".to_string(),
        "hint" | "4" => "hint".to_string(),
        other => other.to_string(),
    }
}

fn severity_from_value(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => normalize_severity(s),
        Some(Value::Number(n)) => match n.as_u64() {
            Some(1) => "error".to_string(),
            Some(2) => "warn".to_string(),
            Some(3) => "info".to_string(),
            Some(4) => "hint".to_string(),
            _ => "info".to_string(),
        },
        _ => "error".to_string(),
    }
}

pub(super) fn parse_diag_object(
    canon_root: &Path,
    default_rel: &str,
    obj: &serde_json::Map<String, Value>,
) -> Option<DiagnosticItem> {
    let message = obj
        .get("message")
        .or_else(|| obj.get("msg"))
        .or_else(|| obj.get("text"))
        .and_then(|v| v.as_str())?
        .trim();
    if message.is_empty() {
        return None;
    }
    let raw_path = obj
        .get("relative_path")
        .or_else(|| obj.get("path"))
        .or_else(|| obj.get("file"))
        .and_then(|v| v.as_str())
        .unwrap_or(default_rel);

    let (line, col) = if let Some(range) = obj.get("range").and_then(|r| r.get("start")) {
        let l = range.get("line").and_then(|v| v.as_u64()).unwrap_or(0) as usize + 1;
        let c = range.get("character").and_then(|v| v.as_u64()).unwrap_or(0) as usize + 1;
        (l, c)
    } else {
        let l = obj
            .get("line")
            .or_else(|| obj.get("start_line"))
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            .max(1) as usize;
        let c = obj
            .get("col")
            .or_else(|| obj.get("column"))
            .or_else(|| obj.get("character"))
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            .max(1) as usize;
        (l, c)
    };

    let severity = severity_from_value(obj.get("severity").or_else(|| obj.get("level")));
    let code = obj.get("code").and_then(|v| match v {
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    });

    Some(DiagnosticItem {
        path: clean_rel_path(canon_root, raw_path),
        line,
        col,
        severity,
        code,
        message: truncate_single_line(message, 220),
    })
}

#[cfg(test)]
mod p0_health_tests {
    use super::resolve::NativeServerKind;
    use super::*;
    use std::path::PathBuf;

    fn write_mock_lsp(dir: &Path, script_body: &str) -> PathBuf {
        let p = dir.join("mock_lsp.py");
        std::fs::write(&p, script_body).unwrap();
        p
    }

    const MOCK_LSP_PY: &str = r#"
import json, sys, time

def send(obj):
    body = json.dumps(obj).encode("utf-8")
    sys.stdout.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii").decode("ascii"))
    sys.stdout.flush()
    sys.stdout.buffer.write(body)
    sys.stdout.buffer.flush()

closed_uris = []

def recv():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        s = line.decode("ascii", errors="replace").strip()
        if not s:
            break
        if ":" in s:
            k, v = s.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    n = int(headers["content-length"])
    raw = sys.stdin.buffer.read(n)
    return json.loads(raw.decode("utf-8"))

while True:
    msg = recv()
    if msg is None:
        break
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"capabilities": {}}})
    elif method == "test/partial_timeout":
        # Emit truncated frame then stall so client times out mid-frame.
        sys.stdout.buffer.write(b"Content-Length: 500\r\n\r\n{\"jsonrpc\":\"2.0\",\"id\":")
        sys.stdout.buffer.flush()
        time.sleep(5)
    elif method == "test/ping":
        send({"jsonrpc": "2.0", "id": mid, "result": {"ok": True}})
    elif method == "test/die":
        sys.exit(1)
    elif method == "test/huge_header":
        sys.stdout.buffer.write(b"Content-Length: 999999999\r\n\r\n{}")
        sys.stdout.buffer.flush()
    elif method == "test/did_close_log":
        send({"jsonrpc": "2.0", "id": mid, "result": {"closed": closed_uris}})
    elif method == "textDocument/didClose":
        closed_uris.append(msg.get("params", {}).get("textDocument", {}).get("uri", ""))
"#;

    #[tokio::test]
    async fn p0_08_mid_frame_timeout_poisons_and_evicts_cached_session() {
        let dir = tempfile::TempDir::new().unwrap();
        let script = write_mock_lsp(dir.path(), MOCK_LSP_PY);
        let spec = LspServerSpec::Native(NativeServerKind::Rust);
        let py = if std::process::Command::new("python3")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            PathBuf::from("python3")
        } else {
            PathBuf::from("python")
        };

        let mut sess = NativeLspSession::spawn_with_resolved(
            dir.path(),
            spec,
            py,
            vec![script.to_string_lossy().into_owned()],
            5,
        )
        .await
        .unwrap();

        let ok1 = sess
            .lsp_call("test/ping", json!({}), Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(ok1, json!({"ok": true}));

        let err = sess
            .lsp_call(
                "test/partial_timeout",
                json!({}),
                Duration::from_millis(200),
            )
            .await
            .expect_err("partial frame must time out");
        assert!(err.to_string().contains("Timed out"), "got: {err}");

        // Without poisoning + eviction, next ping hangs/reads garbage from truncated stream.
        assert!(
            !sess.is_alive(),
            "session remained marked alive after mid-frame timeout!"
        );
        sess.shutdown().await;
    }

    #[tokio::test]
    async fn p0_08_dead_cached_session_is_detected_by_is_alive() {
        let dir = tempfile::TempDir::new().unwrap();
        let script = write_mock_lsp(dir.path(), MOCK_LSP_PY);
        let spec = LspServerSpec::Native(NativeServerKind::Rust);
        let py = if std::process::Command::new("python3")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            PathBuf::from("python3")
        } else {
            PathBuf::from("python")
        };

        let mut sess = NativeLspSession::spawn_with_resolved(
            dir.path(),
            spec,
            py,
            vec![script.to_string_lossy().into_owned()],
            5,
        )
        .await
        .unwrap();
        let _ = sess
            .lsp_call("test/die", json!({}), Duration::from_millis(500))
            .await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            !sess.is_alive(),
            "exited LSP child must report is_alive() == false"
        );
        sess.shutdown().await;
    }

    #[tokio::test]
    async fn p1_22_oversized_content_length_fails_and_poisons_session() {
        let dir = tempfile::TempDir::new().unwrap();
        let script = write_mock_lsp(dir.path(), MOCK_LSP_PY);
        let spec = LspServerSpec::Native(NativeServerKind::Rust);
        let py = if std::process::Command::new("python3")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            PathBuf::from("python3")
        } else {
            PathBuf::from("python")
        };

        let mut sess = NativeLspSession::spawn_with_resolved(
            dir.path(),
            spec,
            py,
            vec![script.to_string_lossy().into_owned()],
            5,
        )
        .await
        .unwrap();

        let err = sess
            .lsp_call("test/huge_header", json!({}), Duration::from_secs(2))
            .await
            .expect_err("oversized Content-Length must fail");
        assert!(
            err.to_string().contains("maximum frame size"),
            "unexpected err: {err}"
        );
        assert!(
            !sess.is_alive(),
            "session must be poisoned after huge frame"
        );
        sess.shutdown().await;
    }

    #[tokio::test]
    async fn p1_22_refresh_opened_docs_sends_did_close_for_deleted_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let script = write_mock_lsp(dir.path(), MOCK_LSP_PY);
        let file = dir.path().join("temp.rs");
        std::fs::write(&file, "pub fn x() {}\n").unwrap();
        let canon = file.canonicalize().unwrap();
        let expected_uri = path_to_file_uri(&canon);

        let spec = LspServerSpec::Native(NativeServerKind::Rust);
        let py = if std::process::Command::new("python3")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            PathBuf::from("python3")
        } else {
            PathBuf::from("python")
        };

        let mut sess = NativeLspSession::spawn_with_resolved(
            dir.path(),
            spec,
            py,
            vec![script.to_string_lossy().into_owned()],
            5,
        )
        .await
        .unwrap();

        let _ = sess.ensure_open(&canon).await.unwrap();
        std::fs::remove_file(&canon).unwrap();
        sess.refresh_opened_docs().await.unwrap();

        let log = sess
            .lsp_call("test/did_close_log", json!({}), Duration::from_secs(2))
            .await
            .unwrap();
        let closed = log["closed"].as_array().cloned().unwrap_or_default();
        assert!(
            closed.iter().any(|u| u.as_str() == Some(&expected_uri)),
            "expected didClose for {expected_uri}, got: {log}"
        );
        assert!(
            !sess.opened_docs.contains_key(&canon),
            "deleted file stayed in opened_docs"
        );
        sess.shutdown().await;
    }
}
