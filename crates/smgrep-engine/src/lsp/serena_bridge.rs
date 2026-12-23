use super::{
    clean_rel_path, extract_signature_from_info, parse_diag_object, truncate_single_line,
    LspBridgeConfig,
};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use smgrep_core::{DiagnosticItem, LspRenameResult, RegexMatch, RenameFileEdit, SearchHit};
use std::io::ErrorKind;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

// ---------- External Serena MCP Bridge (explicit SMGREP_LSP_COMMAND override) ----------

pub(super) struct SerenaSession {
    child: Child,
    pub(super) pid: Option<u32>,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
    pub(super) last_used: Instant,
}

impl SerenaSession {
    pub(super) async fn spawn_and_activate(
        cfg: &LspBridgeConfig,
        canonical_root: &Path,
    ) -> Result<Self> {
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
                "Serena LSP not found ('{}'). Configure SMGREP_LSP_COMMAND / SMGREP_LSP_ARGS.",
                cfg.command
            ),
            _ => anyhow!(
                "Failed to spawn external LSP bridge ('{}'): {err}",
                cfg.command
            ),
        })?;

        let pid = child.id();
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("Failed to open stdin of external LSP process"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("Failed to open stdout of external LSP process"))?;

        let mut session = Self {
            child,
            pid,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: 1,
            last_used: Instant::now(),
        };

        let timeout = Duration::from_secs(cfg.call_timeout_secs.max(5));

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
            .context("External LSP MCP initialize handshake failed")?;

        session
            .rpc_notify("notifications/initialized", json!({}))
            .await?;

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
                    bail!("External LSP process closed unexpectedly during '{method}'.");
                }
                let trimmed = buf.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                    continue;
                };
                if val.get("id").and_then(|v| v.as_u64()) == Some(id) {
                    return Ok::<Value, anyhow::Error>(val);
                }
            }
        })
        .await
        .map_err(|_| anyhow!("Timed out waiting for external LSP response on '{method}'."))??;

        self.last_used = Instant::now();

        if let Some(err) = resp.get("error") {
            let msg = err
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("unknown external LSP error");
            bail!("External LSP: {msg}");
        }

        Ok(resp.get("result").cloned().unwrap_or(Value::Null))
    }

    pub(super) async fn call_tool(
        &mut self,
        name: &str,
        arguments: Value,
        timeout: Duration,
    ) -> Result<Value> {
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
                "External LSP ({name}): {}",
                truncate_single_line(&text, 240)
            );
        }
        Ok(result)
    }

    pub(super) async fn shutdown(&mut self) {
        let _ = self.stdin.shutdown().await;
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

// ---------- Noise-filtering parsers for external Serena MCP responses ----------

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

pub(super) fn extract_json_payload(result: &Value) -> Option<Value> {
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

pub(super) fn parse_serena_refs(
    canon_root: &Path,
    result: &Value,
    limit: usize,
) -> Vec<RegexMatch> {
    let mut out = Vec::new();
    let Some(val) = extract_json_payload(result) else {
        return out;
    };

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
                        let (line, text) = if let Some((ln, txt)) =
                            parse_serena_ref_snippet(snippet)
                        {
                            (ln, txt)
                        } else {
                            let ln = obj
                                .get("body_location")
                                .and_then(|b| b.get("start_line"))
                                .and_then(|v| v.as_u64())
                                .map(|n| n as usize + 1)
                                .unwrap_or(1);
                            let txt = obj.get("name_path").and_then(|v| v.as_str()).unwrap_or("");
                            (ln, truncate_single_line(txt, 200))
                        };
                        out.push(RegexMatch {
                            path: clean_rel_path(canon_root, file_path),
                            line,
                            column: 1,
                            text,
                            ..Default::default()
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
            ..Default::default()
        });
        if out.len() >= limit {
            break;
        }
    }
    out
}

pub(super) fn parse_serena_defs(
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
            let (start, end) =
                if let Some(bl) = obj.get("body_location").and_then(|b| b.as_object()) {
                    let s = bl.get("start_line").and_then(|v| v.as_u64()).unwrap_or(0) as usize + 1;
                    let e = bl
                        .get("end_line")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(s.saturating_sub(1) as u64) as usize
                        + 1;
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

pub(super) fn is_symbol_not_found_err(err: &anyhow::Error) -> bool {
    let lower = err.to_string().to_lowercase();
    lower.contains("not found")
        || lower.contains("no symbol")
        || lower.contains("could not find")
        || lower.contains("unknown symbol")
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

pub(super) fn parse_serena_diags(
    canon_root: &Path,
    default_rel: &str,
    result: &Value,
) -> Vec<DiagnosticItem> {
    let mut out = Vec::new();
    if let Some(val) = extract_json_payload(result) {
        collect_diags_recursive(canon_root, default_rel, &val, &mut out);
    }
    out
}

pub(super) fn parse_serena_rename(
    canon_root: &Path,
    symbol: &str,
    new_name: &str,
    result: &Value,
) -> Result<LspRenameResult> {
    if result.get("isError").and_then(|v| v.as_bool()) == Some(true) {
        let msg = extract_mcp_text(result);
        anyhow::bail!("Serena rename failed for '{symbol}': {}", msg.trim());
    }

    let mut edits: Vec<RenameFileEdit> = Vec::new();

    if let Some(val) = extract_json_payload(result) {
        if val.get("ok").and_then(|v| v.as_bool()) == Some(false) {
            let msg = val
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("rename reported ok=false");
            anyhow::bail!("Serena rename failed for '{symbol}': {msg}");
        }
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
            let mut keys: Vec<&String> = obj.keys().collect();
            keys.sort();
            for k in keys {
                if matches!(
                    k.as_str(),
                    "ok" | "symbol" | "newName" | "new_name" | "filesChanged" | "message"
                ) {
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
        let text = extract_mcp_text(result);
        for line in text.lines() {
            let trimmed = line.trim().trim_start_matches('-').trim();
            if trimmed.contains('/') && (trimmed.contains('.') || trimmed.ends_with(')')) {
                let candidate = trimmed
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_end_matches(':');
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
        anyhow::bail!(
            "Serena rename returned no parseable edit targets for '{symbol}' -> '{new_name}'."
        );
    }

    Ok(LspRenameResult {
        ok: true,
        symbol: symbol.to_string(),
        new_name: new_name.to_string(),
        files_changed: edits.len(),
        edits,
    })
}

#[cfg(test)]
mod p1_21_serena_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn p1_21_parse_serena_rename_fails_on_error_and_unparsable_payloads() {
        let root = Path::new("/tmp/repo");
        let err_payload = json!({
            "isError": true,
            "content": [{ "type": "text", "text": "Symbol ambiguous" }]
        });
        assert!(parse_serena_rename(root, "foo", "bar", &err_payload).is_err());

        let false_ok = json!({
            "content": [{ "type": "text", "text": "{\"ok\": false, \"message\": \"conflict\"}" }]
        });
        assert!(parse_serena_rename(root, "foo", "bar", &false_ok).is_err());

        let garbage = json!({
            "content": [{ "type": "text", "text": "something unexpected happened" }]
        });
        assert!(parse_serena_rename(root, "foo", "bar", &garbage).is_err());

        let valid = json!({
            "content": [{ "type": "text", "text": "{\"edits\": [{\"path\": \"src/a.rs\", \"count\": 2}]}" }]
        });
        let res = parse_serena_rename(root, "foo", "bar", &valid).unwrap();
        assert!(res.ok);
        assert_eq!(res.files_changed, 1);
        assert_eq!(res.edits[0].path, "src/a.rs");
        assert_eq!(res.edits[0].count, 2);
    }
}
