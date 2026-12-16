//! Bridge LSP lazy para o `serena` via processo filho externo MCP `stdio` (Etapa 3A).
//!
//! - Isolamento estrito de licença (`Apache-2.0` ↔ `GPL-3.0-or-later`): zero vínculo de código,
//!   comunicação exclusiva via JSON-RPC sobre stdin/stdout de processo filho.
//! - Inicialização 100% lazy por workspace: nenhum processo Python/LSP sobe até a primeira chamada
//!   a `smg.refs`, `smg.def` ou `smg.edit`.
//! - Ativação silenciosa do projeto: qualquer texto de onboarding ou lista de facades do `serena`
//!   é descartado no backend Rust e nunca vaza para a saída do `smgrep`.
//! - Idle shutdown obrigatório (`lsp_idle_secs`, padrão `600 s`) + encerramento garantido no
//!   shutdown do daemon.

use anyhow::{anyhow, bail, Context, Result};
use crate::patch::compute_compact_diff;
use crate::suggest::{
    check_symbol_in_local_outline, resolve_workspace_path_with_suggestions,
    suggest_symbol_not_found,
};
use smgrep_core::{
    normalize_rel_path, DiagOptions, DiagnosticItem, LspEditResult, LspRenameResult, RegexMatch,
    RenameFileEdit, SearchHit,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, RwLock};

pub const DEFAULT_LSP_IDLE_SECS: u64 = 600;

/// Configuração do processo externo MCP do `serena`.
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
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "uvx".to_string());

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

struct SerenaSession {
    child: Child,
    pid: Option<u32>,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
    last_used: Instant,
}

impl SerenaSession {
    async fn spawn_and_activate(cfg: &LspBridgeConfig, canonical_root: &Path) -> Result<Self> {
        let mut cmd = Command::new(&cfg.command);
        let mut spawn_args = cfg.args.clone();
        let is_serena_mcp = spawn_args.iter().any(|a| a == "start-mcp-server");
        let has_project_flag = spawn_args
            .iter()
            .any(|a| a == "--project" || a.starts_with("--project="));
        if is_serena_mcp && !has_project_flag {
            spawn_args.push("--project".to_string());
            spawn_args.push(canonical_root.to_string_lossy().to_string());
        }
        cmd.args(&spawn_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|err| match err.kind() {
            ErrorKind::NotFound => anyhow!(
                "Serena LSP não encontrado ('{}'). Instale o serena/uvx ou configure [lsp] em smgrep.toml.",
                cfg.command
            ),
            _ => anyhow!(
                "Falha ao iniciar processo externo Serena ('{}'): {err}",
                cfg.command
            ),
        })?;

        let pid = child.id();
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("Falha ao abrir stdin do processo Serena"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("Falha ao abrir stdout do processo Serena"))?;

        let mut session = Self {
            child,
            pid,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: 1,
            last_used: Instant::now(),
        };

        let timeout = Duration::from_secs(cfg.call_timeout_secs.max(5));

        // 1. Handshake MCP initialize
        let _ = session
            .rpc_call(
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": { "name": "smgrep", "version": env!("CARGO_PKG_VERSION") }
                }),
                timeout,
            )
            .await
            .context("Falha no handshake MCP initialize com Serena")?;

        session
            .rpc_notify("notifications/initialized", json!({}))
            .await?;

        // 2. Ativação silenciosa do projeto (descarta qualquer texto de onboarding/facades!)
        let _ = session
            .call_tool(
                "activate_project",
                json!({ "project": canonical_root.to_string_lossy() }),
                timeout,
            )
            .await;

        session.last_used = Instant::now();
        Ok(session)
    }

    async fn rpc_notify(&mut self, method: &str, params: Value) -> Result<()> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let line = format!("{}\n", serde_json::to_string(&msg)?);
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn rpc_call(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;

        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let line = format!("{}\n", serde_json::to_string(&req)?);
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;

        let resp = tokio::time::timeout(timeout, async {
            let mut buf = String::new();
            loop {
                buf.clear();
                let n = self.stdout.read_line(&mut buf).await?;
                if n == 0 {
                    bail!("Processo Serena encerrou inesperadamente durante '{method}'.");
                }
                let trimmed = buf.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                    // Ignora eventuais linhas não JSON-RPC na saída
                    continue;
                };
                if val.get("id").and_then(|v| v.as_u64()) == Some(id) {
                    return Ok::<Value, anyhow::Error>(val);
                }
            }
        })
        .await
        .map_err(|_| anyhow!("Timeout aguardando resposta do Serena em '{method}'."))??;

        self.last_used = Instant::now();

        if let Some(err) = resp.get("error") {
            let msg = err
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("erro desconhecido no Serena");
            bail!("Serena LSP: {msg}");
        }

        Ok(resp.get("result").cloned().unwrap_or(Value::Null))
    }

    async fn call_tool(&mut self, name: &str, arguments: Value, timeout: Duration) -> Result<Value> {
        let result = self
            .rpc_call(
                "tools/call",
                json!({
                    "name": name,
                    "arguments": arguments
                }),
                timeout,
            )
            .await?;

        if result.get("isError").and_then(|v| v.as_bool()) == Some(true) {
            let text = extract_mcp_text(&result);
            bail!(
                "Serena LSP ({name}): {}",
                truncate_single_line(&text, 240)
            );
        }
        Ok(result)
    }

    async fn shutdown(&mut self) {
        let _ = self.stdin.shutdown().await;
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

/// Gerenciador multi-repositório de sessões lazy do Serena LSP.
pub struct LspManager {
    config: LspBridgeConfig,
    sessions: RwLock<HashMap<PathBuf, Arc<Mutex<SerenaSession>>>>,
}

impl LspManager {
    pub fn new(config: LspBridgeConfig) -> Self {
        Self {
            config,
            sessions: RwLock::new(HashMap::new()),
        }
    }

    pub fn idle_secs(&self) -> u64 {
        self.config.idle_secs
    }

    pub async fn active_session_roots(&self) -> Vec<String> {
        let guard = self.sessions.read().await;
        let mut list: Vec<String> = guard.keys().map(|p| p.display().to_string()).collect();
        list.sort();
        list
    }

    pub async fn active_pids(&self) -> Vec<u32> {
        let sessions: Vec<Arc<Mutex<SerenaSession>>> = {
            let guard = self.sessions.read().await;
            guard.values().cloned().collect()
        };
        let mut pids = Vec::new();
        for s in sessions {
            if let Some(pid) = s.lock().await.pid {
                pids.push(pid);
            }
        }
        pids
    }

    async fn get_or_spawn(&self, canonical_root: &Path) -> Result<Arc<Mutex<SerenaSession>>> {
        {
            let guard = self.sessions.read().await;
            if let Some(existing) = guard.get(canonical_root) {
                return Ok(Arc::clone(existing));
            }
        }

        let mut guard = self.sessions.write().await;
        if let Some(existing) = guard.get(canonical_root) {
            return Ok(Arc::clone(existing));
        }

        let session = SerenaSession::spawn_and_activate(&self.config, canonical_root).await?;
        let arc = Arc::new(Mutex::new(session));
        guard.insert(canonical_root.to_path_buf(), Arc::clone(&arc));
        Ok(arc)
    }

    /// Encerra processos Serena ociosos há pelo menos `idle_limit`.
    pub async fn evict_idle_sessions(&self, idle_limit: Duration) -> usize {
        let candidates: Vec<(PathBuf, Arc<Mutex<SerenaSession>>)> = {
            let guard = self.sessions.read().await;
            guard
                .iter()
                .map(|(k, v)| (k.clone(), Arc::clone(v)))
                .collect()
        };

        let mut stale_keys = Vec::new();
        for (key, sess) in candidates {
            let expired = {
                let guard = sess.lock().await;
                guard.last_used.elapsed() >= idle_limit
            };
            if expired {
                stale_keys.push(key);
            }
        }

        let mut evicted = 0usize;
        if !stale_keys.is_empty() {
            let mut guard = self.sessions.write().await;
            for key in stale_keys {
                if let Some(sess) = guard.remove(&key) {
                    sess.lock().await.shutdown().await;
                    tracing::info!(
                        "Sessão Serena LSP encerrada por inatividade em {}",
                        key.display()
                    );
                    evicted += 1;
                }
            }
        }
        evicted
    }

    /// Encerra todas as sessões Serena ativas (chamado no shutdown limpo do daemon).
    pub async fn shutdown_all(&self) {
        let all: Vec<Arc<Mutex<SerenaSession>>> = {
            let mut guard = self.sessions.write().await;
            guard.drain().map(|(_, v)| v).collect()
        };
        for sess in all {
            sess.lock().await.shutdown().await;
        }
    }

    /// `smg.refs(path, symbol, { limit? })` -> `Match[]` plano sem vazamento do Serena.
    pub async fn refs(
        &self,
        workspace_root: &Path,
        path: &str,
        symbol: &str,
        limit: usize,
    ) -> Result<Vec<RegexMatch>> {
        let canon_root = workspace_root
            .canonicalize()
            .with_context(|| format!("Workspace inválido: {}", workspace_root.display()))?;
        let canon_target = resolve_workspace_path_with_suggestions(&canon_root, path)?;
        let rel = normalize_rel_path(&canon_root, &canon_target)?;
        let cap = if limit == 0 { 50 } else { limit };

        if check_symbol_in_local_outline(&canon_root, &rel, symbol) == Some(false) {
            bail!("{}", suggest_symbol_not_found(&canon_root, &rel, symbol));
        }

        let sess_arc = self.get_or_spawn(&canon_root).await?;
        let timeout = Duration::from_secs(self.config.call_timeout_secs.max(5));
        let raw = {
            let mut sess = sess_arc.lock().await;
            match sess
                .call_tool(
                    "find_referencing_symbols",
                    json!({
                        "name_path": symbol,
                        "relative_path": rel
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

        Ok(parse_serena_refs(&canon_root, &raw, cap))
    }

    /// `smg.def(path, symbol)` -> `Hit[]` plano sem vazamento do Serena.
    pub async fn def(
        &self,
        workspace_root: &Path,
        path: &str,
        symbol: &str,
    ) -> Result<Vec<SearchHit>> {
        let canon_root = workspace_root
            .canonicalize()
            .with_context(|| format!("Workspace inválido: {}", workspace_root.display()))?;
        let canon_target = resolve_workspace_path_with_suggestions(&canon_root, path)?;
        let rel = normalize_rel_path(&canon_root, &canon_target)?;

        if check_symbol_in_local_outline(&canon_root, &rel, symbol) == Some(false) {
            bail!("{}", suggest_symbol_not_found(&canon_root, &rel, symbol));
        }

        let sess_arc = self.get_or_spawn(&canon_root).await?;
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

    /// `smg.edit(path, symbol, newBody)` -> `LspEditResult` com validação estrita de path traversal + diff enxuto.
    pub async fn edit(
        &self,
        workspace_root: &Path,
        path: &str,
        symbol: &str,
        new_body: &str,
    ) -> Result<LspEditResult> {
        let canon_root = workspace_root
            .canonicalize()
            .with_context(|| format!("Workspace inválido: {}", workspace_root.display()))?;
        let canon_target = resolve_workspace_path_with_suggestions(&canon_root, path)?;
        let rel = normalize_rel_path(&canon_root, &canon_target)?;

        let before = std::fs::read_to_string(&canon_target).unwrap_or_default();

        if check_symbol_in_local_outline(&canon_root, &rel, symbol) == Some(false) {
            bail!("{}", suggest_symbol_not_found(&canon_root, &rel, symbol));
        }

        let sess_arc = self.get_or_spawn(&canon_root).await?;
        let timeout = Duration::from_secs(self.config.call_timeout_secs.max(5));
        let _raw = {
            let mut sess = sess_arc.lock().await;
            match sess
                .call_tool(
                    "replace_symbol_body",
                    json!({
                        "name_path": symbol,
                        "relative_path": rel,
                        "body": new_body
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

        let after = std::fs::read_to_string(&canon_target).unwrap_or_default();
        let (lines_changed, diff) = compute_compact_diff(&before, &after);

        Ok(LspEditResult {
            ok: true,
            path: rel,
            symbol: symbol.to_string(),
            lines_changed,
            diff,
            syntax_errors_delta: 0,
        })
    }

    /// `smg.diag(paths, { severity?, limit? })` -> diagnósticos instantâneos do LSP via `serena`.
    pub async fn diag(
        &self,
        workspace_root: &Path,
        paths: &[String],
        opts: &DiagOptions,
    ) -> Result<Vec<DiagnosticItem>> {
        if paths.is_empty() {
            bail!("smg.diag(paths): informe ao menos um arquivo.");
        }
        let canon_root = workspace_root
            .canonicalize()
            .with_context(|| format!("Workspace inválido: {}", workspace_root.display()))?;

        // Cap padrão de 10 arquivos por chamada para não sobrecarregar o LSP
        let mut rel_paths = Vec::new();
        for p in paths.iter().take(10) {
            let canon_target = resolve_workspace_path_with_suggestions(&canon_root, p)?;
            let rel = normalize_rel_path(&canon_root, &canon_target)?;
            if !rel_paths.contains(&rel) {
                rel_paths.push(rel);
            }
        }

        let sess_arc = self.get_or_spawn(&canon_root).await?;
        let timeout = Duration::from_secs(self.config.call_timeout_secs.max(5));
        let limit = if opts.limit == 0 { 50 } else { opts.limit };
        let sev_filter = opts.severity.as_deref().map(normalize_severity);

        let mut all_diags = Vec::new();
        for rel in &rel_paths {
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

    /// `smg.rename(path, symbol, newName)` -> renomeação segura em todo o projeto via `serena`.
    pub async fn rename(
        &self,
        workspace_root: &Path,
        path: &str,
        symbol: &str,
        new_name: &str,
    ) -> Result<LspRenameResult> {
        let new_name = new_name.trim();
        if new_name.is_empty() {
            bail!("smg.rename(path, symbol, newName): `newName` não pode ser vazio.");
        }
        let canon_root = workspace_root
            .canonicalize()
            .with_context(|| format!("Workspace inválido: {}", workspace_root.display()))?;
        let canon_target = resolve_workspace_path_with_suggestions(&canon_root, path)?;
        let rel = normalize_rel_path(&canon_root, &canon_target)?;

        if check_symbol_in_local_outline(&canon_root, &rel, symbol) == Some(false) {
            bail!("{}", suggest_symbol_not_found(&canon_root, &rel, symbol));
        }

        let sess_arc = self.get_or_spawn(&canon_root).await?;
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

        Ok(parse_serena_rename(&canon_root, &rel, symbol, new_name, &raw))
    }
}

// ---------- Parsers anti-ruído das respostas do Serena ----------

fn extract_mcp_text(result: &Value) -> String {
    if let Some(arr) = result.get("content").and_then(|v| v.as_array()) {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                parts.push(t);
            }
        }
        return parts.join("\n");
    }
    result.as_str().unwrap_or("").to_string()
}

fn extract_json_payload(result: &Value) -> Option<Value> {
    if let Some(structured) = result.get("structuredContent") {
        if let Some(inner_str) = structured.get("result").and_then(|v| v.as_str()) {
            if let Ok(parsed) = serde_json::from_str::<Value>(inner_str.trim()) {
                return Some(parsed);
            }
        }
        if !structured.is_null() && structured.get("result").is_none() {
            return Some(structured.clone());
        }
    }
    let text = extract_mcp_text(result);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    serde_json::from_str::<Value>(trimmed).ok()
}

/// Extrai a linha marcada com `>` em `content_around_reference` do Serena
/// (ex: `"  > 804:        read_lines(...)"` -> `(804, "read_lines(...)")`).
fn parse_serena_ref_snippet(snippet: &str) -> Option<(usize, String)> {
    for line in snippet.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix('>') {
            let rest = rest.trim_start();
            if let Some((num_str, code)) = rest.split_once(':') {
                if let Ok(line_no) = num_str.trim().parse::<usize>() {
                    return Some((line_no, truncate_single_line(code, 200)));
                }
            }
        }
    }
    None
}

/// Extrai assinatura limpa do bloco `info` (Markdown hover) retornado pelo Serena.
fn extract_signature_from_info(info: &str) -> Option<String> {
    let head = info.split("
---").next().unwrap_or(info);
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

fn clean_rel_path(canon_root: &Path, raw: &str) -> String {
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

fn truncate_single_line(s: &str, max_chars: usize) -> String {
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

fn parse_serena_refs(canon_root: &Path, result: &Value, limit: usize) -> Vec<RegexMatch> {
    let mut out = Vec::new();
    let Some(val) = extract_json_payload(result) else {
        return out;
    };

    // Formato nativo do Serena v2: { "<relative_path>": { "<Kind>": [ { name_path, body_location, content_around_reference } ] } }
    if let Value::Object(ref map) = val {
        let is_flat_wrapper = map.contains_key("references")
            || map.contains_key("items")
            || map.contains_key("results")
            || map.contains_key("relative_path")
            || map.contains_key("path");
        if !is_flat_wrapper {
            let mut file_keys: Vec<&String> = map.keys().collect();
            file_keys.sort();
            for file_path in file_keys {
                let Some(by_kind) = map.get(file_path).and_then(|v| v.as_object()) else {
                    continue;
                };
                for entries in by_kind.values() {
                    let Some(arr) = entries.as_array() else {
                        continue;
                    };
                    for item in arr {
                        let Some(obj) = item.as_object() else {
                            continue;
                        };
                        let snippet = obj
                            .get("content_around_reference")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let (line, text) = if let Some((ln, txt)) = parse_serena_ref_snippet(snippet)
                        {
                            (ln, txt)
                        } else {
                            let ln = obj
                                .get("body_location")
                                .and_then(|b| b.get("start_line"))
                                .and_then(|v| v.as_u64())
                                .map(|n| n as usize + 1)
                                .unwrap_or(1);
                            let txt = obj
                                .get("name_path")
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            (ln, truncate_single_line(txt, 200))
                        };
                        out.push(RegexMatch {
                            path: clean_rel_path(canon_root, file_path),
                            line,
                            column: 1,
                            text,
                        });
                        if out.len() >= limit {
                            return out;
                        }
                    }
                }
            }
            return out;
        }
    }

    let items = match val {
        Value::Array(a) => a,
        Value::Object(ref m) => m
            .get("references")
            .or_else(|| m.get("items"))
            .or_else(|| m.get("results"))
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_else(|| vec![val]),
        _ => Vec::new(),
    };

    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let raw_path = obj
            .get("relative_path")
            .or_else(|| obj.get("path"))
            .or_else(|| obj.get("location").and_then(|l| l.get("relative_path")))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if raw_path.is_empty() {
            continue;
        }
        let line = obj
            .get("line")
            .or_else(|| obj.get("start_line"))
            .or_else(|| obj.get("body_location").and_then(|b| b.get("start_line")))
            .or_else(|| obj.get("location").and_then(|l| l.get("line")))
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;
        let col = obj
            .get("col")
            .or_else(|| obj.get("column"))
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;
        let text_raw = obj
            .get("text")
            .or_else(|| obj.get("content_around_reference"))
            .or_else(|| obj.get("snippet"))
            .or_else(|| obj.get("name_path"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        out.push(RegexMatch {
            path: clean_rel_path(canon_root, raw_path),
            line,
            column: col,
            text: truncate_single_line(text_raw, 200),
        });
        if out.len() >= limit {
            break;
        }
    }
    out
}

fn parse_serena_defs(
    canon_root: &Path,
    default_rel: &str,
    default_sym: &str,
    result: &Value,
) -> Vec<SearchHit> {
    let mut out = Vec::new();
    if let Some(val) = extract_json_payload(result) {
        let items = match val {
            Value::Array(a) => a,
            Value::Object(ref m) => m
                .get("symbols")
                .or_else(|| m.get("definitions"))
                .or_else(|| m.get("results"))
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_else(|| vec![val]),
            _ => Vec::new(),
        };

        for item in items {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let raw_path = obj
                .get("relative_path")
                .or_else(|| obj.get("path"))
                .and_then(|v| v.as_str())
                .unwrap_or(default_rel);
            let (start, end) = if let Some(bl) = obj.get("body_location").and_then(|b| b.as_object()) {
                // Serena body_location é 0-indexed; convertemos para 1-indexed inclusivo.
                let s = bl.get("start_line").and_then(|v| v.as_u64()).unwrap_or(0) as usize + 1;
                let e = bl.get("end_line").and_then(|v| v.as_u64()).unwrap_or(s.saturating_sub(1) as u64) as usize + 1;
                (s, e)
            } else {
                let s = obj
                    .get("start_line")
                    .or_else(|| obj.get("start"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1) as usize;
                let e = obj
                    .get("end_line")
                    .or_else(|| obj.get("end"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(s as u64) as usize;
                (s, e)
            };
            let sym = obj
                .get("name_path")
                .or_else(|| obj.get("name"))
                .or_else(|| obj.get("symbol"))
                .and_then(|v| v.as_str())
                .unwrap_or(default_sym)
                .to_string();
            let kind = obj
                .get("kind")
                .and_then(|v| v.as_str())
                .map(|s| s.to_lowercase());
            let sig = obj
                .get("signature")
                .or_else(|| obj.get("sig"))
                .and_then(|v| v.as_str())
                .map(|s| truncate_single_line(s, 200))
                .or_else(|| {
                    obj.get("info")
                        .and_then(|v| v.as_str())
                        .and_then(extract_signature_from_info)
                });

            out.push(SearchHit {
                path: clean_rel_path(canon_root, raw_path),
                start_line: start,
                end_line: end.max(start),
                symbol: Some(sym),
                kind,
                signature: sig,
                score: 1.0,
                match_pct: None,
                snippet: None,
                content: None,
            });
        }
    }
    out
}

/// Gera diff enxuto linha a linha entre `before` e `after` (sem dependência externa).

fn is_symbol_not_found_err(err: &anyhow::Error) -> bool {
    let lower = err.to_string().to_lowercase();
    lower.contains("not found")
        || lower.contains("no symbol")
        || lower.contains("could not find")
        || lower.contains("unknown symbol")
}

fn normalize_severity(raw: &str) -> String {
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

fn parse_diag_object(canon_root: &Path, default_rel: &str, obj: &serde_json::Map<String, Value>) -> Option<DiagnosticItem> {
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
        // LSP Range é 0-indexed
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

fn collect_diags_recursive(
    canon_root: &Path,
    default_rel: &str,
    val: &Value,
    out: &mut Vec<DiagnosticItem>,
) {
    match val {
        Value::Array(arr) => {
            for item in arr {
                collect_diags_recursive(canon_root, default_rel, item, out);
            }
        }
        Value::Object(map) => {
            if let Some(diag) = parse_diag_object(canon_root, default_rel, map) {
                out.push(diag);
                return;
            }
            // Formato agrupado do Serena (`get_diagnostics_for_file`): por símbolo ou chave `diagnostics`
            if let Some(arr) = map.get("diagnostics") {
                collect_diags_recursive(canon_root, default_rel, arr, out);
                return;
            }
            for v in map.values() {
                if v.is_array() || v.is_object() {
                    collect_diags_recursive(canon_root, default_rel, v, out);
                }
            }
        }
        _ => {}
    }
}

fn parse_serena_diags(canon_root: &Path, default_rel: &str, result: &Value) -> Vec<DiagnosticItem> {
    let mut out = Vec::new();
    if let Some(val) = extract_json_payload(result) {
        collect_diags_recursive(canon_root, default_rel, &val, &mut out);
    }
    out
}

fn parse_serena_rename(
    canon_root: &Path,
    default_rel: &str,
    symbol: &str,
    new_name: &str,
    result: &Value,
) -> LspRenameResult {
    let mut edits: Vec<RenameFileEdit> = Vec::new();

    if let Some(val) = extract_json_payload(result) {
        if let Some(arr) = val
            .get("edits")
            .or_else(|| val.get("files"))
            .and_then(|v| v.as_array())
        {
            for item in arr {
                if let Some(obj) = item.as_object() {
                    let raw_p = obj
                        .get("path")
                        .or_else(|| obj.get("relative_path"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if raw_p.is_empty() {
                        continue;
                    }
                    let count = obj
                        .get("count")
                        .or_else(|| obj.get("edits"))
                        .and_then(|v| v.as_u64())
                        .unwrap_or(1) as usize;
                    edits.push(RenameFileEdit {
                        path: clean_rel_path(canon_root, raw_p),
                        count,
                    });
                } else if let Some(s) = item.as_str() {
                    edits.push(RenameFileEdit {
                        path: clean_rel_path(canon_root, s),
                        count: 1,
                    });
                }
            }
        } else if let Some(obj) = val.as_object() {
            // Formato mapa `{ "<path>": <count_or_array> }`
            let mut keys: Vec<&String> = obj.keys().collect();
            keys.sort();
            for k in keys {
                if matches!(k.as_str(), "ok" | "symbol" | "newName" | "new_name" | "filesChanged" | "message") {
                    continue;
                }
                let count = match obj.get(k) {
                    Some(Value::Number(n)) => n.as_u64().unwrap_or(1) as usize,
                    Some(Value::Array(a)) => a.len().max(1),
                    _ => 1,
                };
                edits.push(RenameFileEdit {
                    path: clean_rel_path(canon_root, k),
                    count,
                });
            }
        }
    }

    if edits.is_empty() {
        // Fallback para resposta textual do Serena ("Successfully renamed ... in N files")
        let text = extract_mcp_text(result);
        for line in text.lines() {
            let trimmed = line.trim().trim_start_matches('-').trim();
            if trimmed.contains('/') && (trimmed.contains('.') || trimmed.ends_with(')')) {
                let candidate = trimmed.split_whitespace().next().unwrap_or("").trim_end_matches(':');
                if !candidate.is_empty() && !candidate.starts_with("SERENA") {
                    edits.push(RenameFileEdit {
                        path: clean_rel_path(canon_root, candidate),
                        count: 1,
                    });
                }
            }
        }
    }

    if edits.is_empty() {
        edits.push(RenameFileEdit {
            path: default_rel.to_string(),
            count: 1,
        });
    }

    let files_changed = edits.len();
    LspRenameResult {
        ok: true,
        symbol: symbol.to_string(),
        new_name: new_name.to_string(),
        files_changed,
        edits,
    }
}
