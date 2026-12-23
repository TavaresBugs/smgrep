use super::resolve::LspServerSpec;
use super::{file_uri_to_path, path_to_file_uri, truncate_single_line};
use crate::language::Language;
use crate::outline::{extract_outline, extract_outline_from_str, resolve_symbol_outline};
use crate::patch::sha256_bytes;
use crate::suggest::suggest_symbol_not_found;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use smgrep_core::{normalize_rel_path, RegexMatch, SearchHit, SymbolOutline};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

// ---------- Direct Native LSP Session (Content-Length JSON-RPC 2.0) ----------

pub(super) struct NativeLspSession {
    spec: LspServerSpec,
    child: Child,
    pub(super) pid: Option<u32>,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
    spawned_at: Instant,
    pub(super) last_used: Instant,
    pub(super) workspace_ready: bool,
    pub(super) supports_pull_diagnostics: Option<bool>,
    pub(super) opened_docs: HashMap<PathBuf, (i64, [u8; 32])>,
    pub(super) diagnostics_by_uri: HashMap<String, Vec<Value>>,
    in_frame: bool,
    poisoned: bool,
}

impl NativeLspSession {
    pub(super) async fn spawn(
        canon_root: &Path,
        spec: LspServerSpec,
        call_timeout_secs: u64,
    ) -> Result<Self> {
        let (bin, args) = spec.resolve_binary(canon_root)?;
        Self::spawn_with_resolved(canon_root, spec, bin, args, call_timeout_secs).await
    }

    pub(super) async fn spawn_with_resolved(
        canon_root: &Path,
        spec: LspServerSpec,
        bin: PathBuf,
        args: Vec<String>,
        call_timeout_secs: u64,
    ) -> Result<Self> {
        let mut cmd = Command::new(&bin);
        cmd.args(&args)
            .current_dir(canon_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|err| {
            anyhow!(
                "Failed to spawn native LSP '{}' ({}): {err}",
                bin.display(),
                spec.label()
            )
        })?;

        let pid = child.id();
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("Failed to open stdin for native LSP"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("Failed to open stdout for native LSP"))?;
        let stderr_tail = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        if let Some(stderr) = child.stderr.take() {
            let tail_buf = std::sync::Arc::clone(&stderr_tail);
            tokio::spawn(async move {
                use tokio::io::AsyncReadExt;
                let mut reader = stderr;
                let mut chunk = [0u8; 1024];
                while let Ok(n) = reader.read(&mut chunk).await {
                    if n == 0 {
                        break;
                    }
                    let txt = String::from_utf8_lossy(&chunk[..n]);
                    if let Ok(mut guard) = tail_buf.lock() {
                        guard.push_str(&txt);
                        if guard.len() > 2048 {
                            let drop_to = guard.len() - 1536;
                            let safe = guard
                                .char_indices()
                                .find(|&(i, _)| i >= drop_to)
                                .map(|(i, _)| i)
                                .unwrap_or(guard.len());
                            guard.drain(..safe);
                        }
                    }
                }
            });
        }

        let mut session = Self {
            spec: spec.clone(),
            child,
            pid,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: 1,
            spawned_at: Instant::now(),
            last_used: Instant::now(),
            workspace_ready: false,
            supports_pull_diagnostics: None,
            opened_docs: HashMap::new(),
            diagnostics_by_uri: HashMap::new(),
            in_frame: false,
            poisoned: false,
        };

        let timeout = Duration::from_secs(call_timeout_secs.max(5));
        let root_uri = path_to_file_uri(canon_root);
        let root_name = canon_root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("workspace");

        let _ = session
            .lsp_call(
                "initialize",
                json!({
                    "processId": std::process::id(),
                    "clientInfo": { "name": "smgrep", "version": env!("CARGO_PKG_VERSION") },
                    "rootPath": canon_root.to_string_lossy(),
                    "rootUri": root_uri,
                    "workspaceFolders": [{ "uri": root_uri, "name": root_name }],
                    "capabilities": {
                        "window": { "workDoneProgress": true },
                        "workspace": { "workspaceEdit": { "documentChanges": true } },
                        "textDocument": {
                            "synchronization": { "didSave": true },
                            "definition": { "linkSupport": true },
                            "references": {},
                            "rename": { "prepareSupport": false },
                            "publishDiagnostics": { "relatedInformation": false },
                            "diagnostic": {}
                        }
                    }
                }),
                timeout,
            )
            .await
            .map_err(|err| {
                let tail = stderr_tail
                    .lock()
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                match tail {
                    Some(t) => anyhow!(
                        "Native LSP '{}' initialize failed ({err}): {t}",
                        spec.label()
                    ),
                    None => anyhow!("Native LSP '{}' initialize failed: {err}", spec.label()),
                }
            })?;

        session.lsp_notify("initialized", json!({})).await?;
        session.last_used = Instant::now();
        Ok(session)
    }

    pub(super) fn is_alive(&mut self) -> bool {
        !self.poisoned && matches!(self.child.try_wait(), Ok(None))
    }

    async fn send_frame(&mut self, payload: &Value) -> Result<()> {
        let body = serde_json::to_vec(payload)?;
        let header = format!("Content-Length: {}\r\n\r\n", body.len());
        let write_res: Result<()> = async {
            self.stdin.write_all(header.as_bytes()).await?;
            self.stdin.write_all(&body).await?;
            self.stdin.flush().await?;
            Ok(())
        }
        .await;
        if let Err(err) = write_res {
            self.poisoned = true;
            return Err(err);
        }
        Ok(())
    }

    async fn read_frame(&mut self) -> Result<Value> {
        let mut content_len: Option<usize> = None;
        let mut line = String::new();
        loop {
            line.clear();
            let n = match self.stdout.read_line(&mut line).await {
                Ok(n) => n,
                Err(err) => {
                    self.poisoned = true;
                    return Err(err.into());
                }
            };
            if n == 0 {
                self.poisoned = true;
                bail!("Native LSP closed stdout unexpectedly.");
            }
            self.in_frame = true;
            let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                if k.trim().eq_ignore_ascii_case("Content-Length") {
                    content_len = v.trim().parse::<usize>().ok();
                }
            }
        }
        let Some(len) = content_len else {
            self.poisoned = true;
            bail!("Missing Content-Length header from LSP");
        };
        const MAX_LSP_FRAME_BYTES: usize = 32 * 1024 * 1024;
        if len > MAX_LSP_FRAME_BYTES {
            self.poisoned = true;
            bail!(
                "LSP Content-Length {len} exceeds maximum frame size ({MAX_LSP_FRAME_BYTES} bytes)"
            );
        }
        let mut buf = vec![0u8; len];
        if let Err(err) = self.stdout.read_exact(&mut buf).await {
            self.poisoned = true;
            return Err(err.into());
        }
        let val: Value = match serde_json::from_slice(&buf) {
            Ok(v) => v,
            Err(err) => {
                self.poisoned = true;
                return Err(err.into());
            }
        };
        self.in_frame = false;
        Ok(val)
    }

    async fn handle_server_message(&mut self, msg: &Value) -> Result<()> {
        // Server-initiated request -> reply immediately so server never deadlocks.
        if let Some(req_id) = msg.get("id").cloned() {
            if let Some(method) = msg.get("method").and_then(|m| m.as_str()) {
                let result = match method {
                    "workspace/configuration" => {
                        let count = msg
                            .get("params")
                            .and_then(|p| p.get("items"))
                            .and_then(|i| i.as_array())
                            .map(|a| a.len())
                            .unwrap_or(0);
                        Value::Array(vec![Value::Null; count])
                    }
                    "workspace/diagnostic/refresh" => {
                        self.workspace_ready = true;
                        Value::Null
                    }
                    _ => Value::Null,
                };
                self.send_frame(&json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": result
                }))
                .await?;
            }
            return Ok(());
        }

        match msg.get("method").and_then(|m| m.as_str()) {
            Some("textDocument/publishDiagnostics") => {
                self.workspace_ready = true;
                if let Some(params) = msg.get("params") {
                    if let Some(uri) = params.get("uri").and_then(|u| u.as_str()) {
                        let diags = params
                            .get("diagnostics")
                            .and_then(|d| d.as_array())
                            .cloned()
                            .unwrap_or_default();
                        self.diagnostics_by_uri.insert(uri.to_string(), diags);
                    }
                }
            }
            Some("$/progress") => {
                if let Some(params) = msg.get("params") {
                    let token = params.get("token").and_then(|t| t.as_str()).unwrap_or("");
                    let kind = params
                        .get("value")
                        .and_then(|v| v.get("kind"))
                        .and_then(|k| k.as_str());
                    if kind == Some("end")
                        && (token.contains("cachePriming") || token.contains("flycheck"))
                    {
                        self.workspace_ready = true;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    async fn lsp_notify(&mut self, method: &str, params: Value) -> Result<()> {
        self.send_frame(&json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        }))
        .await
    }

    pub(super) async fn lsp_call(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value> {
        const MAX_TRANSIENT_RETRIES: usize = 4;
        for attempt in 0..=MAX_TRANSIENT_RETRIES {
            let id = self.next_id;
            self.next_id += 1;
            self.send_frame(&json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params
            }))
            .await?;

            let resp_res = tokio::time::timeout(timeout, async {
                loop {
                    let msg = self.read_frame().await?;
                    if msg.get("id").and_then(|v| v.as_u64()) == Some(id)
                        && msg.get("method").is_none()
                    {
                        return Ok::<Value, anyhow::Error>(msg);
                    }
                    self.handle_server_message(&msg).await?;
                }
            })
            .await;
            let resp = match resp_res {
                Ok(inner) => inner?,
                Err(_) => {
                    self.poisoned = true;
                    bail!("Timed out waiting for native LSP response on '{method}'.");
                }
            };

            self.last_used = Instant::now();

            if let Some(err) = resp.get("error") {
                let msg = err
                    .get("message")
                    .and_then(|m| m.as_str())
                    .unwrap_or("unknown LSP error");
                let code = err.get("code").and_then(|c| c.as_i64()).unwrap_or(0);
                // -32801 (ContentModified) and -32802 (ServerCancelled) are transient LSP errors
                // while language servers (especially rust-analyzer) settle initial indexing.
                if matches!(code, -32801 | -32802) && attempt < MAX_TRANSIENT_RETRIES {
                    let backoff_ms = 200 + (attempt as u64) * 150;
                    self.pump_idle_notifications(Duration::from_millis(backoff_ms))
                        .await;
                    continue;
                }
                bail!("LSP ({code}): {msg}");
            }

            return Ok(resp.get("result").cloned().unwrap_or(Value::Null));
        }
        unreachable!()
    }

    pub(super) async fn pump_idle_notifications(&mut self, max_wait: Duration) {
        let deadline = Instant::now() + max_wait;
        while Instant::now() < deadline {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            match tokio::time::timeout(rem, self.read_frame()).await {
                Ok(Ok(msg)) => {
                    let _ = self.handle_server_message(&msg).await;
                }
                Ok(Err(_)) => {
                    self.poisoned = true;
                    break;
                }
                Err(_) => {
                    if self.in_frame {
                        self.poisoned = true;
                    }
                    break;
                }
            }
        }
    }

    pub(super) async fn ensure_open_and_wait(
        &mut self,
        canon_target: &Path,
        wait_ready: Duration,
    ) -> Result<String> {
        let uri = self.ensure_open(canon_target).await?;
        if !self.workspace_ready && !self.diagnostics_by_uri.contains_key(&uri) {
            self.pump_notifications_until(&uri, true, wait_ready).await;
        }
        Ok(uri)
    }

    pub(super) fn cold_retry_attempts(&self) -> usize {
        if !self.workspace_ready || self.spawned_at.elapsed() < Duration::from_secs(6) {
            3
        } else {
            1
        }
    }

    async fn pump_notifications_until(
        &mut self,
        target_uri: &str,
        stop_on_workspace_ready: bool,
        max_wait: Duration,
    ) {
        let deadline = Instant::now() + max_wait;
        while Instant::now() < deadline {
            if self.diagnostics_by_uri.contains_key(target_uri)
                || (stop_on_workspace_ready && self.workspace_ready)
            {
                break;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            match tokio::time::timeout(rem, self.read_frame()).await {
                Ok(Ok(msg)) => {
                    let _ = self.handle_server_message(&msg).await;
                }
                Ok(Err(_)) => {
                    self.poisoned = true;
                    break;
                }
                Err(_) => {
                    if self.in_frame {
                        self.poisoned = true;
                    }
                    break;
                }
            }
        }
    }

    pub(super) async fn pump_notifications_until_all(
        &mut self,
        target_uris: &[String],
        max_wait: Duration,
    ) {
        let deadline = Instant::now() + max_wait;
        while Instant::now() < deadline {
            if target_uris
                .iter()
                .all(|uri| self.diagnostics_by_uri.contains_key(uri))
            {
                break;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            match tokio::time::timeout(rem, self.read_frame()).await {
                Ok(Ok(msg)) => {
                    let _ = self.handle_server_message(&msg).await;
                }
                Ok(Err(_)) => {
                    self.poisoned = true;
                    break;
                }
                Err(_) => {
                    if self.in_frame {
                        self.poisoned = true;
                    }
                    break;
                }
            }
        }
    }

    pub(super) async fn ensure_open(&mut self, canon_target: &Path) -> Result<String> {
        let raw_bytes = std::fs::read(canon_target)
            .with_context(|| format!("Failed to read {}", canon_target.display()))?;
        let hash = sha256_bytes(&raw_bytes);
        let text = String::from_utf8_lossy(&raw_bytes).into_owned();
        let uri = path_to_file_uri(canon_target);

        match self.opened_docs.get(canon_target).cloned() {
            None => {
                self.lsp_notify(
                    "textDocument/didOpen",
                    json!({
                        "textDocument": {
                            "uri": uri,
                            "languageId": self.spec.language_id(canon_target),
                            "version": 1,
                            "text": text
                        }
                    }),
                )
                .await?;
                self.opened_docs
                    .insert(canon_target.to_path_buf(), (1, hash));
            }
            Some((ver, prev_hash)) if prev_hash != hash => {
                let next_ver = ver + 1;
                self.diagnostics_by_uri.remove(&uri);
                self.lsp_notify(
                    "textDocument/didChange",
                    json!({
                        "textDocument": { "uri": uri, "version": next_ver },
                        "contentChanges": [{ "text": text }]
                    }),
                )
                .await?;
                self.opened_docs
                    .insert(canon_target.to_path_buf(), (next_ver, hash));
            }
            Some(_) => {}
        }

        Ok(uri)
    }

    /// Ensures any files previously opened on disk still match their last `didOpen`/`didChange`
    /// hash, emitting `didChange` for modified files so LSP coordinates stay synchronized.
    pub(super) async fn refresh_opened_docs(&mut self) -> Result<()> {
        let tracked: Vec<(PathBuf, i64, [u8; 32])> = self
            .opened_docs
            .iter()
            .map(|(p, (ver, hash))| (p.clone(), *ver, *hash))
            .collect();
        for (path, ver, prev_hash) in tracked {
            let raw_bytes = match std::fs::read(&path) {
                Ok(b) => b,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    let uri = path_to_file_uri(&path);
                    self.opened_docs.remove(&path);
                    self.diagnostics_by_uri.remove(&uri);
                    self.lsp_notify(
                        "textDocument/didClose",
                        json!({ "textDocument": { "uri": uri } }),
                    )
                    .await?;
                    continue;
                }
                Err(_) => continue,
            };
            let hash = sha256_bytes(&raw_bytes);
            if hash == prev_hash {
                continue;
            }
            let text = String::from_utf8_lossy(&raw_bytes).into_owned();
            let uri = path_to_file_uri(&path);
            let next_ver = ver + 1;
            self.diagnostics_by_uri.remove(&uri);
            self.lsp_notify(
                "textDocument/didChange",
                json!({
                    "textDocument": { "uri": uri, "version": next_ver },
                    "contentChanges": [{ "text": text }]
                }),
            )
            .await?;
            self.opened_docs.insert(path, (next_ver, hash));
        }
        Ok(())
    }

    pub(super) async fn shutdown(&mut self) {
        let _ = self.stdin.shutdown().await;
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

// ---------- Native LSP Coordinate, Parsing & WorkspaceEdit Helpers ----------

pub(super) fn locate_symbol_outline_and_cursor_utf16(
    canon_root: &Path,
    canon_target: &Path,
    rel: &str,
    symbol: &str,
) -> Result<(SymbolOutline, usize, usize)> {
    let raw = std::fs::read(canon_target)
        .with_context(|| format!("Failed to read '{rel}' for symbol location"))?;
    let text = String::from_utf8_lossy(&raw);
    let lang = Language::from_path(canon_target);
    let syms = extract_outline_from_str(lang, &text)
        .with_context(|| format!("Tree-sitter outline unsupported for '{rel}'"))?;
    let chosen = resolve_symbol_outline(canon_root, rel, &syms, symbol, None)?;
    let leaf = symbol
        .trim()
        .rsplit(&['/', '.'][..])
        .next()
        .unwrap_or(symbol.trim());

    let lines: Vec<&str> = text.lines().collect();
    let start_idx = chosen.start_line.saturating_sub(1);
    let end_idx = chosen.end_line.min(lines.len());

    for (idx, line) in lines.iter().enumerate().take(end_idx).skip(start_idx) {
        if let Some(byte_col) = find_identifier_byte_offset(line, leaf) {
            let utf16_col: usize = line[..byte_col].encode_utf16().count();
            return Ok((chosen, idx, utf16_col));
        }
    }

    Ok((chosen, start_idx, 0))
}

pub(super) fn locate_symbol_cursor_utf16(
    canon_root: &Path,
    canon_target: &Path,
    rel: &str,
    symbol: &str,
) -> Result<(usize, usize)> {
    let (_, line0, char0) =
        locate_symbol_outline_and_cursor_utf16(canon_root, canon_target, rel, symbol)?;
    Ok((line0, char0))
}

/// Resolves cursor coordinates for `smg.rename`, supporting structural outline
/// declarations as well as local variables and parameters (via optional `{ line }`
/// or automatic resolution when unique in the file).
pub(super) fn locate_rename_cursor_utf16(
    canon_root: &Path,
    canon_target: &Path,
    rel: &str,
    symbol: &str,
    line_opt: Option<usize>,
) -> Result<(usize, usize)> {
    let trimmed_sym = symbol.trim();
    if trimmed_sym.is_empty() {
        bail!("symbol cannot be empty in smg.rename().");
    }
    let leaf = trimmed_sym
        .rsplit(&['/', '.'][..])
        .next()
        .unwrap_or(trimmed_sym);

    let raw = std::fs::read(canon_target)
        .with_context(|| format!("Failed to read '{rel}' for symbol location"))?;
    let text = String::from_utf8_lossy(&raw);
    let lines: Vec<&str> = text.lines().collect();

    if let Some(line1) = line_opt {
        if line1 == 0 {
            bail!("line must be >= 1 in smg.rename(path, symbol, newName, {{ line }}).");
        }
        let line_idx = line1 - 1;
        let line_str = lines.get(line_idx).copied().ok_or_else(|| {
            anyhow!(
                "Line {line1} out of range for '{rel}' ({} lines).",
                lines.len()
            )
        })?;
        let byte_col = find_identifier_byte_offset(line_str, leaf)
            .ok_or_else(|| anyhow!("Identifier '{leaf}' not found on line {line1} of '{rel}'."))?;
        let utf16_col = line_str[..byte_col].encode_utf16().count();
        return Ok((line_idx, utf16_col));
    }

    let lang = Language::from_path(canon_target);
    if let Ok(syms) = extract_outline_from_str(lang, &text) {
        if syms.iter().any(|s| s.name == trimmed_sym || s.name == leaf) {
            let chosen = resolve_symbol_outline(canon_root, rel, &syms, trimmed_sym, None)?;
            let start_idx = chosen.start_line.saturating_sub(1);
            let end_idx = chosen.end_line.min(lines.len());
            for (idx, line) in lines.iter().enumerate().take(end_idx).skip(start_idx) {
                if let Some(byte_col) = find_identifier_byte_offset(line, leaf) {
                    let utf16_col = line[..byte_col].encode_utf16().count();
                    return Ok((idx, utf16_col));
                }
            }
            return Ok((start_idx, 0));
        }
    }

    let mut candidate_hits: Vec<(usize, usize)> = Vec::new();
    for (idx, line_str) in lines.iter().enumerate() {
        if let Some(byte_col) = find_identifier_byte_offset(line_str, leaf) {
            let utf16_col = line_str[..byte_col].encode_utf16().count();
            candidate_hits.push((idx, utf16_col));
        }
    }

    match candidate_hits.len() {
        0 => bail!("{}", suggest_symbol_not_found(canon_root, rel, trimmed_sym)),
        1 => Ok(candidate_hits[0]),
        _ => {
            let preview: Vec<String> = candidate_hits
                .iter()
                .take(8)
                .map(|(l0, _)| (l0 + 1).to_string())
                .collect();
            let suffix = if candidate_hits.len() > 8 {
                ", ..."
            } else {
                ""
            };
            bail!(
                "Identifier '{leaf}' is not a top-level outline symbol in '{rel}' and appears on {} lines ({}{suffix}). Pass {{ line }} in smg.rename(path, symbol, newName, {{ line }}).",
                candidate_hits.len(),
                preview.join(", ")
            );
        }
    }
}

fn find_identifier_byte_offset(line: &str, ident: &str) -> Option<usize> {
    if ident.is_empty() {
        return None;
    }
    let is_ident_char = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$';
    let bytes = line.as_bytes();
    let mut search_from = 0usize;
    while let Some(pos) = line[search_from..].find(ident) {
        let abs = search_from + pos;
        let left_ok = abs == 0 || !is_ident_char(bytes[abs - 1]);
        let right_idx = abs + ident.len();
        let right_ok = right_idx >= bytes.len() || !is_ident_char(bytes[right_idx]);
        if left_ok && right_ok {
            return Some(abs);
        }
        search_from = abs + ident.len();
    }
    None
}

pub(super) fn split_hover_markdown(
    md: &str,
    code_parts: &mut Vec<String>,
    doc_parts: &mut Vec<String>,
) {
    let mut in_fence = false;
    let mut cur_code = Vec::new();
    for line in md.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            if in_fence {
                if !cur_code.is_empty() {
                    code_parts.push(cur_code.join("\n"));
                    cur_code.clear();
                }
                in_fence = false;
            } else {
                in_fence = true;
            }
            continue;
        }
        if in_fence {
            if !trimmed.is_empty() {
                cur_code.push(line.trim_end().to_string());
            }
        } else if !trimmed.is_empty() && trimmed != "---" {
            doc_parts.push(trimmed.to_string());
        }
    }
    if !cur_code.is_empty() {
        code_parts.push(cur_code.join("\n"));
    }
}

pub(super) fn extract_lsp_hover_text(result: &Value) -> Option<String> {
    if result.is_null() {
        return None;
    }
    let contents = result.get("contents")?;
    let mut code_parts: Vec<String> = Vec::new();
    let mut doc_parts: Vec<String> = Vec::new();

    match contents {
        Value::String(s) => split_hover_markdown(s, &mut code_parts, &mut doc_parts),
        Value::Object(map) => {
            let val = map.get("value").and_then(|v| v.as_str()).unwrap_or("");
            if map.get("language").is_some() {
                if !val.trim().is_empty() {
                    code_parts.push(val.trim().to_string());
                }
            } else {
                split_hover_markdown(val, &mut code_parts, &mut doc_parts);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                match item {
                    Value::String(s) => split_hover_markdown(s, &mut code_parts, &mut doc_parts),
                    Value::Object(m) => {
                        let val = m.get("value").and_then(|v| v.as_str()).unwrap_or("");
                        if m.get("language").is_some() {
                            if !val.trim().is_empty() {
                                code_parts.push(val.trim().to_string());
                            }
                        } else {
                            split_hover_markdown(val, &mut code_parts, &mut doc_parts);
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }

    let sig = code_parts
        .into_iter()
        .map(|s| truncate_single_line(&s, 260))
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let doc = truncate_single_line(&doc_parts.join(" "), 260);

    match (sig.is_empty(), doc.is_empty()) {
        (true, true) => None,
        (false, true) => Some(sig),
        (true, false) => Some(format!("DOC:{doc}")),
        (false, false) => Some(format!("{sig}\n---\n{doc}")),
    }
}

fn extract_lsp_location_items(result: &Value) -> Vec<(PathBuf, usize, usize, usize)> {
    let items: Vec<&Value> = match result {
        Value::Null => Vec::new(),
        Value::Array(arr) => arr.iter().collect(),
        Value::Object(_) => vec![result],
        _ => Vec::new(),
    };

    let mut out = Vec::new();
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let (uri, range) = if let Some(uri) = obj.get("targetUri").and_then(|v| v.as_str()) {
            let r = obj
                .get("targetSelectionRange")
                .or_else(|| obj.get("targetRange"));
            (uri, r)
        } else if let Some(uri) = obj.get("uri").and_then(|v| v.as_str()) {
            (uri, obj.get("range"))
        } else {
            continue;
        };
        let Some(abs_path) = file_uri_to_path(uri) else {
            continue;
        };
        let start = range.and_then(|r| r.get("start"));
        let end = range.and_then(|r| r.get("end"));
        let start_line = start
            .and_then(|s| s.get("line"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize
            + 1;
        let col = start
            .and_then(|s| s.get("character"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize
            + 1;
        let end_line = end
            .and_then(|e| e.get("line"))
            .and_then(|v| v.as_u64())
            .map(|l| l as usize + 1)
            .unwrap_or(start_line)
            .max(start_line);
        out.push((abs_path, start_line, end_line, col));
    }
    out
}

fn read_single_line_text(abs_path: &Path, one_idx_line: usize) -> String {
    let Ok(content) = std::fs::read_to_string(abs_path) else {
        return String::new();
    };
    content
        .lines()
        .nth(one_idx_line.saturating_sub(1))
        .map(|l| truncate_single_line(l, 200))
        .unwrap_or_default()
}

pub(super) fn parse_lsp_locations_as_matches(
    canon_root: &Path,
    result: &Value,
    limit: usize,
) -> Vec<RegexMatch> {
    let mut out = Vec::new();
    let mut seen: HashSet<(String, usize, usize)> = HashSet::new();
    for (abs_path, line, _end, col) in extract_lsp_location_items(result) {
        let Ok(canon) = abs_path.canonicalize() else {
            continue;
        };
        let Ok(rel) = normalize_rel_path(canon_root, &canon) else {
            continue;
        };
        if !seen.insert((rel.clone(), line, col)) {
            continue;
        }
        let text = read_single_line_text(&canon, line);
        out.push(RegexMatch {
            path: rel,
            line,
            column: col,
            text,
            ..Default::default()
        });
        if out.len() >= limit {
            break;
        }
    }
    out
}

pub(super) fn parse_lsp_locations_as_hits(
    canon_root: &Path,
    symbol: &str,
    result: &Value,
) -> Vec<SearchHit> {
    let mut out = Vec::new();
    let mut seen: HashSet<(String, usize)> = HashSet::new();
    for (abs_path, start_line, mut end_line, _col) in extract_lsp_location_items(result) {
        let Ok(canon) = abs_path.canonicalize() else {
            continue;
        };
        let Ok(rel) = normalize_rel_path(canon_root, &canon) else {
            continue;
        };
        if !seen.insert((rel.clone(), start_line)) {
            continue;
        }

        let mut sym_name = symbol.to_string();
        let mut kind = None;
        let mut sig = None;
        let leaf = symbol
            .trim()
            .rsplit(&['/', '.'][..])
            .next()
            .unwrap_or(symbol.trim());
        if let Ok(outline) = extract_outline(canon_root, &rel) {
            if let Some(found) = outline
                .iter()
                .filter(|s| start_line >= s.start_line && start_line <= s.end_line)
                .min_by_key(|s| {
                    (
                        s.name != leaf,
                        s.end_line.saturating_sub(s.start_line),
                        s.start_line,
                    )
                })
            {
                sym_name = found.name.clone();
                kind = Some(found.kind.clone());
                sig = found.signature.clone();
                end_line = found.end_line.max(start_line);
            }
        }
        if sig.is_none() {
            let line_txt = read_single_line_text(&canon, start_line);
            if !line_txt.is_empty() {
                sig = Some(line_txt);
            }
        }

        out.push(SearchHit {
            path: rel,
            start_line,
            end_line,
            symbol: Some(sym_name),
            kind,
            signature: sig,
            score: 1.0,
            match_pct: None,
            snippet: None,
            content: None,
        });
    }
    out
}
