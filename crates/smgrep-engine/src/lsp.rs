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

use crate::language::Language;
use crate::outline::{extract_outline, extract_outline_from_str, resolve_symbol_outline};
use crate::patch::{
    check_path_allowed_for_write, commit_atomic_edit, encode_preserving_format,
    load_file_preserving_format, sha256_bytes,
};
use crate::repo_config::{CustomLspConfig, RepoConfig};
use crate::suggest::{
    check_symbol_in_local_outline, resolve_workspace_path_with_suggestions,
    suggest_symbol_not_found,
};
use crate::trust::{check_workspace_trust_at, trust_store_path, workspace_trust_status};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use smgrep_core::{
    normalize_rel_path, DiagOptions, DiagnosticItem, LspRenameResult, RegexMatch, RenameFileEdit,
    SearchHit, SymbolOutline,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, RwLock};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum NativeServerKind {
    TypeScript,
    Rust,
    Python,
    Go,
    Clangd,
    Java,
    CSharp,
}

impl NativeServerKind {
    const ALL: [Self; 7] = [
        Self::TypeScript,
        Self::Rust,
        Self::Python,
        Self::Go,
        Self::Clangd,
        Self::Java,
        Self::CSharp,
    ];

    fn from_path(path: &Path) -> Option<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())?;
        match ext.as_str() {
            "ts" | "tsx" | "mts" | "cts" | "js" | "jsx" | "mjs" | "cjs" => Some(Self::TypeScript),
            "rs" => Some(Self::Rust),
            "py" | "pyi" => Some(Self::Python),
            "go" => Some(Self::Go),
            "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" => Some(Self::Clangd),
            "java" => Some(Self::Java),
            "cs" => Some(Self::CSharp),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::TypeScript => "ts",
            Self::Rust => "rust",
            Self::Python => "python",
            Self::Go => "go",
            Self::Clangd => "c/cpp",
            Self::Java => "java",
            Self::CSharp => "csharp",
        }
    }

    fn language_id(path: &Path) -> &'static str {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "ts" | "mts" | "cts" => "typescript",
            "tsx" => "typescriptreact",
            "js" | "mjs" | "cjs" => "javascript",
            "jsx" => "javascriptreact",
            "rs" => "rust",
            "py" | "pyi" => "python",
            "go" => "go",
            "c" | "h" => "c",
            "cc" | "cpp" | "cxx" | "hpp" => "cpp",
            "java" => "java",
            "cs" => "csharp",
            _ => "plaintext",
        }
    }

    fn resolve_binary(self, workspace_root: &Path) -> Result<(PathBuf, Vec<String>)> {
        let trust_file = trust_store_path()?;
        self.resolve_binary_with_trust(workspace_root, &trust_file)
    }

    fn resolve_binary_with_trust(
        self,
        workspace_root: &Path,
        trust_file: &Path,
    ) -> Result<(PathBuf, Vec<String>)> {
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let mut candidates: Vec<(PathBuf, Vec<String>)> = Vec::new();
        let mut blocked_local_ts = false;
        match self {
            Self::TypeScript => {
                let local_ts = workspace_root.join("node_modules/.bin/typescript-language-server");
                if local_ts.is_file() {
                    if check_workspace_trust_at(workspace_root, trust_file).is_ok() {
                        candidates.push((local_ts, vec!["--stdio".into()]));
                    } else {
                        blocked_local_ts = true;
                    }
                }
                if let Some(bin) = find_in_path("typescript-language-server") {
                    candidates.push((bin, vec!["--stdio".into()]));
                }
                if let Some(ref h) = home {
                    candidates.push((
                        h.join(".local/bin/typescript-language-server"),
                        vec!["--stdio".into()],
                    ));
                    candidates.push((
                        h.join(".serena/language_servers/static/TypeScriptLanguageServer/ts-lsp/node_modules/.bin/typescript-language-server"),
                        vec!["--stdio".into()],
                    ));
                }
            }
            Self::Rust => {
                if let Some(bin) = find_in_path("rust-analyzer") {
                    candidates.push((bin, Vec::new()));
                }
                if let Some(ref h) = home {
                    candidates.push((h.join(".cargo/bin/rust-analyzer"), Vec::new()));
                }
            }
            Self::Python => {
                for bin_name in ["basedpyright-langserver", "pyright-langserver"] {
                    if let Some(bin) = find_in_path(bin_name) {
                        candidates.push((bin, vec!["--stdio".into()]));
                    }
                }
            }
            Self::Go => {
                if let Some(bin) = find_in_path("gopls") {
                    candidates.push((bin, Vec::new()));
                }
                if let Some(ref h) = home {
                    candidates.push((h.join("go/bin/gopls"), Vec::new()));
                    candidates.push((h.join(".local/bin/gopls"), Vec::new()));
                }
            }
            Self::Clangd => {
                if let Some(bin) = find_in_path("clangd") {
                    candidates.push((bin, Vec::new()));
                }
            }
            Self::Java => {
                if let Some(bin) = find_in_path("jdtls") {
                    candidates.push((bin, Vec::new()));
                }
                if let Some(ref h) = home {
                    candidates.push((h.join(".local/bin/jdtls"), Vec::new()));
                }
            }
            Self::CSharp => {
                if let Some(bin) = find_in_path("csharp-ls") {
                    candidates.push((bin, Vec::new()));
                }
                if let Some(ref h) = home {
                    candidates.push((h.join(".dotnet/tools/csharp-ls"), Vec::new()));
                    candidates.push((h.join(".local/bin/csharp-ls"), Vec::new()));
                }
            }
        }

        for (path, args) in candidates {
            if !path.is_file() {
                continue;
            }
            if matches!(self, Self::Rust) && is_uninstalled_rustup_shim(&path) {
                continue;
            }
            return Ok((path, args));
        }

        if blocked_local_ts {
            bail!(
                "Workspace-local 'node_modules/.bin/typescript-language-server' requires workspace trust. Review the workspace and run: smgrep trust --root \"{}\"",
                workspace_root.display()
            );
        }

        let missing = match self {
            Self::TypeScript => "typescript-language-server",
            Self::Rust => "rust-analyzer (install via `rustup component add rust-analyzer`)",
            Self::Python => "basedpyright-langserver / pyright-langserver",
            Self::Go => "gopls (install via `go install golang.org/x/tools/gopls@latest`)",
            Self::Clangd => "clangd",
            Self::Java => "jdtls",
            Self::CSharp => "csharp-ls (install via `dotnet tool install --global csharp-ls`)",
        };
        bail!(
            "Native LSP '{missing}' not found for {} files. Install it on PATH (or set SMGREP_LSP_COMMAND=serena for external fallback).",
            self.label()
        );
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum LspServerSpec {
    Native(NativeServerKind),
    Custom {
        name: String,
        command: String,
        args: Vec<String>,
        language_id: String,
    },
}

impl LspServerSpec {
    fn from_custom(cfg: &CustomLspConfig) -> Self {
        Self::Custom {
            name: cfg.name.clone(),
            command: cfg.command.clone(),
            args: cfg.args.clone(),
            language_id: cfg.language_id.clone(),
        }
    }

    /// Resolves the stdio LSP target for `target_path` inside `canon_root`.
    /// Precedence (under native mode): `.smgrep.toml` `[lsp]` > built-in `NativeServerKind`.
    /// (`SMGREP_LSP_COMMAND` external bridge override takes precedence above this in `LspManager`.)
    fn resolve(canon_root: &Path, target_path: &Path, rel: &str) -> Result<Self> {
        let repo_cfg = RepoConfig::load(canon_root);
        if let Some(custom) = repo_cfg.find_custom_lsp(target_path) {
            return Ok(Self::from_custom(custom));
        }
        if let Some(kind) = NativeServerKind::from_path(target_path) {
            return Ok(Self::Native(kind));
        }
        bail!(
            "No native LSP adapter for '{rel}' (built-in: TS/JS, Rust, Python, Go, C/C++, Java, C#). Add [lsp.<lang>] to .smgrep.toml or set SMGREP_LSP_COMMAND=serena."
        );
    }

    fn label(&self) -> &str {
        match self {
            Self::Native(kind) => kind.label(),
            Self::Custom { name, .. } => name.as_str(),
        }
    }

    fn language_id(&self, path: &Path) -> String {
        match self {
            Self::Native(_) => NativeServerKind::language_id(path).to_string(),
            Self::Custom { language_id, .. } => language_id.clone(),
        }
    }

    fn resolve_binary(&self, workspace_root: &Path) -> Result<(PathBuf, Vec<String>)> {
        let trust_file = trust_store_path()?;
        self.resolve_binary_with_trust(workspace_root, &trust_file)
    }

    fn resolve_binary_with_trust(
        &self,
        workspace_root: &Path,
        trust_file: &Path,
    ) -> Result<(PathBuf, Vec<String>)> {
        match self {
            Self::Native(kind) => kind.resolve_binary_with_trust(workspace_root, trust_file),
            Self::Custom {
                name,
                command,
                args,
                ..
            } => {
                check_workspace_trust_at(workspace_root, trust_file)?;
                resolve_custom_binary(workspace_root, name, command, args)
            }
        }
    }
}

fn resolve_custom_binary(
    workspace_root: &Path,
    name: &str,
    command: &str,
    args: &[String],
) -> Result<(PathBuf, Vec<String>)> {
    let cmd_path = Path::new(command);
    let mut candidates = Vec::new();
    if cmd_path.is_absolute() || command.contains('/') || command.contains('\\') {
        if cmd_path.is_absolute() {
            candidates.push(cmd_path.to_path_buf());
        } else {
            candidates.push(workspace_root.join(cmd_path));
        }
    } else {
        candidates.push(workspace_root.join("node_modules/.bin").join(command));
        if let Some(bin) = find_in_path(command) {
            candidates.push(bin);
        }
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            candidates.push(home.join(".local/bin").join(command));
            candidates.push(home.join(".cargo/bin").join(command));
            candidates.push(home.join("go/bin").join(command));
            candidates.push(home.join(".dotnet/tools").join(command));
        }
    }
    for cand in candidates {
        if cand.is_file() {
            return Ok((cand, args.to_vec()));
        }
    }
    bail!(
        "Custom LSP '{command}' configured in .smgrep.toml ([lsp.{name}]) was not found on PATH or inside workspace."
    );
}

/// Reports detected native LSP server binaries for `smgrep doctor` (never fails when absent).
pub fn detected_native_lsp_servers(workspace_root: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for kind in NativeServerKind::ALL {
        match kind.resolve_binary(workspace_root) {
            Ok((bin, _)) => out.push((kind.label().to_string(), bin.display().to_string())),
            Err(_) => out.push((kind.label().to_string(), "missing".to_string())),
        }
    }
    out
}

/// Reports custom `[lsp.*]` servers configured in `.smgrep.toml` for `smgrep doctor`.
pub fn detected_custom_lsp_servers(workspace_root: &Path) -> Vec<(String, String, Vec<String>)> {
    let repo_cfg = RepoConfig::load(workspace_root);
    let trusted = workspace_trust_status(workspace_root)
        .map(|s| s.trusted)
        .unwrap_or(false);
    let mut out = Vec::new();
    for entry in repo_cfg.lsp_servers.values() {
        let status =
            match resolve_custom_binary(workspace_root, &entry.name, &entry.command, &entry.args) {
                Ok((bin, _)) if trusted => bin.display().to_string(),
                Ok((bin, _)) => format!("untrusted ({}; run `smgrep trust`)", bin.display()),
                Err(_) => format!("missing ({})", entry.command),
            };
        out.push((entry.name.clone(), status, entry.extensions.clone()));
    }
    out
}

fn is_uninstalled_rustup_shim(path: &Path) -> bool {
    let in_cargo_bin = path
        .parent()
        .and_then(|p| p.file_name())
        .is_some_and(|n| n == "bin")
        && path
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.file_name())
            .is_some_and(|n| n == ".cargo");
    if !in_cargo_bin {
        return false;
    }
    !std::process::Command::new(path)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn find_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(bin);
        if cand.is_file() {
            return Some(cand);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{bin}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}

// ---------- Direct Native LSP Session (Content-Length JSON-RPC 2.0) ----------

struct NativeLspSession {
    spec: LspServerSpec,
    child: Child,
    pid: Option<u32>,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
    spawned_at: Instant,
    last_used: Instant,
    workspace_ready: bool,
    supports_pull_diagnostics: Option<bool>,
    opened_docs: HashMap<PathBuf, (i64, [u8; 32])>,
    diagnostics_by_uri: HashMap<String, Vec<Value>>,
}

impl NativeLspSession {
    async fn spawn(canon_root: &Path, spec: LspServerSpec, call_timeout_secs: u64) -> Result<Self> {
        let (bin, args) = spec.resolve_binary(canon_root)?;
        Self::spawn_with_resolved(canon_root, spec, bin, args, call_timeout_secs).await
    }

    async fn spawn_with_resolved(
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

    async fn send_frame(&mut self, payload: &Value) -> Result<()> {
        let body = serde_json::to_vec(payload)?;
        let header = format!("Content-Length: {}\r\n\r\n", body.len());
        self.stdin.write_all(header.as_bytes()).await?;
        self.stdin.write_all(&body).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn read_frame(&mut self) -> Result<Value> {
        let mut content_len: Option<usize> = None;
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).await?;
            if n == 0 {
                bail!("Native LSP closed stdout unexpectedly.");
            }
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
        let len = content_len.ok_or_else(|| anyhow!("Missing Content-Length header from LSP"))?;
        let mut buf = vec![0u8; len];
        self.stdout.read_exact(&mut buf).await?;
        let val: Value = serde_json::from_slice(&buf)?;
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

    async fn lsp_call(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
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

            let resp = tokio::time::timeout(timeout, async {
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
            .await
            .map_err(|_| anyhow!("Timed out waiting for native LSP response on '{method}'."))??;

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

    async fn pump_idle_notifications(&mut self, max_wait: Duration) {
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
                Ok(Err(_)) | Err(_) => break,
            }
        }
    }

    async fn ensure_open_and_wait(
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

    fn cold_retry_attempts(&self) -> usize {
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
                Ok(Err(_)) | Err(_) => break,
            }
        }
    }

    async fn pump_notifications_until_all(&mut self, target_uris: &[String], max_wait: Duration) {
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
                Ok(Err(_)) | Err(_) => break,
            }
        }
    }

    async fn ensure_open(&mut self, canon_target: &Path) -> Result<String> {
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
    async fn refresh_opened_docs(&mut self) -> Result<()> {
        let tracked: Vec<(PathBuf, i64, [u8; 32])> = self
            .opened_docs
            .iter()
            .map(|(p, (ver, hash))| (p.clone(), *ver, *hash))
            .collect();
        for (path, ver, prev_hash) in tracked {
            let Ok(raw_bytes) = std::fs::read(&path) else {
                continue;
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

    async fn shutdown(&mut self) {
        let _ = self.stdin.shutdown().await;
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

// ---------- External Serena MCP Bridge (explicit SMGREP_LSP_COMMAND override) ----------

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

    async fn call_tool(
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

    async fn shutdown(&mut self) {
        let _ = self.stdin.shutdown().await;
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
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
        {
            let map = self.native_sessions.read().await;
            if let Some(sess) = map.get(&key) {
                return Ok(sess.clone());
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

        Ok(parse_serena_rename(
            &canon_root,
            &rel,
            symbol,
            new_name,
            &raw,
        ))
    }
}

// ---------- Native LSP Coordinate, Parsing & WorkspaceEdit Helpers ----------

fn locate_symbol_outline_and_cursor_utf16(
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

fn locate_symbol_cursor_utf16(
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
fn locate_rename_cursor_utf16(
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

fn path_to_file_uri(path: &Path) -> String {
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

fn file_uri_to_path(uri: &str) -> Option<PathBuf> {
    let rest = uri
        .strip_prefix("file://localhost")
        .or_else(|| uri.strip_prefix("file://"))?;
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

fn split_hover_markdown(md: &str, code_parts: &mut Vec<String>, doc_parts: &mut Vec<String>) {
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

fn extract_lsp_hover_text(result: &Value) -> Option<String> {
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

fn parse_lsp_locations_as_matches(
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
            before: Vec::new(),
            after: Vec::new(),
        });
        if out.len() >= limit {
            break;
        }
    }
    out
}

fn parse_lsp_locations_as_hits(canon_root: &Path, symbol: &str, result: &Value) -> Vec<SearchHit> {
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

#[derive(Debug, Clone)]
struct TextEditSpan {
    start_line: usize,
    start_char: usize,
    end_line: usize,
    end_char: usize,
    new_text: String,
}

fn collect_text_edits(val: &Value, out: &mut Vec<TextEditSpan>) {
    let Some(arr) = val.as_array() else {
        return;
    };
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(range) = obj.get("range") else {
            continue;
        };
        let Some(start) = range.get("start") else {
            continue;
        };
        let Some(end) = range.get("end") else {
            continue;
        };
        let new_text = obj
            .get("newText")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        out.push(TextEditSpan {
            start_line: start.get("line").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            start_char: start.get("character").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            end_line: end.get("line").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            end_char: end.get("character").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            new_text,
        });
    }
}

fn build_line_starts(text_lf: &str) -> Vec<usize> {
    let mut starts = vec![0usize];
    for (idx, b) in text_lf.bytes().enumerate() {
        if b == b'\n' {
            starts.push(idx + 1);
        }
    }
    starts
}

fn line_col_to_byte_offset(
    text_lf: &str,
    line_starts: &[usize],
    line0: usize,
    utf16_char0: usize,
) -> usize {
    let Some(&line_start) = line_starts.get(line0) else {
        return text_lf.len();
    };
    let line_end = match line_starts.get(line0 + 1) {
        Some(&next_start) => next_start.saturating_sub(1),
        None => text_lf.len(),
    };
    let line_str = &text_lf[line_start..line_end];

    let mut units = 0usize;
    for (byte_idx, ch) in line_str.char_indices() {
        if units >= utf16_char0 {
            return line_start + byte_idx;
        }
        units += ch.len_utf16();
    }
    line_end
}

#[derive(Clone, Copy)]
enum RenamePersistPhase {
    Commit,
    Rollback,
}

struct StagedRenameFile {
    canon_target: PathBuf,
    rel: String,
    orig_sha256: [u8; 32],
    orig_bytes: Vec<u8>,
    final_sha256: [u8; 32],
    final_bytes: Vec<u8>,
    edit_count: usize,
}

fn collect_workspace_edit_targets(
    workspace_edit: &Value,
    symbol: &str,
) -> Result<Vec<(PathBuf, Vec<TextEditSpan>)>> {
    if workspace_edit.is_null() {
        bail!("LSP rename returned null WorkspaceEdit for '{symbol}'.");
    }

    let mut targets: Vec<(PathBuf, Vec<TextEditSpan>)> = Vec::new();
    let mut had_doc_changes = false;

    if let Some(doc_changes) = workspace_edit
        .get("documentChanges")
        .and_then(|v| v.as_array())
    {
        had_doc_changes = true;
        for dc in doc_changes {
            if let Some(kind) = dc.get("kind").and_then(|v| v.as_str()) {
                bail!(
                    "LSP rename returned unsupported workspace operation '{kind}' for '{symbol}'."
                );
            }
            let Some(uri) = dc
                .get("textDocument")
                .and_then(|td| td.get("uri"))
                .and_then(|u| u.as_str())
            else {
                continue;
            };
            if let (Some(abs), Some(edits_val)) = (file_uri_to_path(uri), dc.get("edits")) {
                let mut spans = Vec::new();
                collect_text_edits(edits_val, &mut spans);
                if !spans.is_empty() {
                    targets.push((abs, spans));
                }
            }
        }
    }

    // Per LSP spec, fall back to `changes` only when `documentChanges` is absent or empty.
    if targets.is_empty() && !had_doc_changes {
        if let Some(changes) = workspace_edit.get("changes").and_then(|v| v.as_object()) {
            for (uri, edits_val) in changes {
                if let Some(abs) = file_uri_to_path(uri) {
                    let mut spans = Vec::new();
                    collect_text_edits(edits_val, &mut spans);
                    if !spans.is_empty() {
                        targets.push((abs, spans));
                    }
                }
            }
        }
    }

    Ok(targets)
}

#[cfg(test)]
fn apply_workspace_edit(
    workspace_root: &Path,
    symbol: &str,
    new_name: &str,
    workspace_edit: &Value,
) -> Result<LspRenameResult> {
    apply_workspace_edit_with_hooks(
        workspace_root,
        symbol,
        new_name,
        workspace_edit,
        &HashMap::new(),
        |_, _, _| {},
    )
}

/// Validates pre-LSP file hashes, workspace boundaries, and non-overlapping O(n)
/// byte ranges across every `WorkspaceEdit` target in memory before committing each
/// file atomically; rolls back already-written files in reverse on any failure.
fn apply_workspace_edit_with_hooks<F>(
    workspace_root: &Path,
    symbol: &str,
    new_name: &str,
    workspace_edit: &Value,
    expected_hashes: &HashMap<PathBuf, [u8; 32]>,
    mut before_persist_hook: F,
) -> Result<LspRenameResult>
where
    F: FnMut(RenamePersistPhase, usize, &Path),
{
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
    let raw_targets = collect_workspace_edit_targets(workspace_edit, symbol)?;

    // Phase 1a: Canonicalize, enforce workspace boundaries/write guards, and merge by canonical path.
    let mut per_canon_file: BTreeMap<PathBuf, Vec<TextEditSpan>> = BTreeMap::new();
    for (abs_path, spans) in raw_targets {
        let canon_target = abs_path
            .canonicalize()
            .with_context(|| format!("Invalid rename target {}", abs_path.display()))?;
        if !canon_target.starts_with(&canon_root) {
            bail!("Write blocked outside workspace ({})", abs_path.display());
        }
        check_path_allowed_for_write(&canon_root, &canon_target)?;
        per_canon_file
            .entry(canon_target)
            .or_default()
            .extend(spans);
    }

    if per_canon_file.is_empty() {
        bail!("LSP rename returned zero edits for '{symbol}'.");
    }

    // Phase 1b: Load every target file, check pre-LSP hash consistency, map O(n) offsets,
    // verify spans do not invert or overlap, and encode all writes in memory.
    let mut staged: Vec<StagedRenameFile> = Vec::with_capacity(per_canon_file.len());
    for (canon_target, mut spans) in per_canon_file {
        let rel = normalize_rel_path(&canon_root, &canon_target)?;
        let loaded = load_file_preserving_format(&canon_target, &rel)?;

        if let Some(expected_sha256) = expected_hashes.get(&canon_target) {
            if loaded.raw_sha256 != *expected_sha256 {
                bail!(
                    "Concurrency conflict: '{rel}' changed while LSP was computing rename. Retry the operation."
                );
            }
        }

        for sp in &spans {
            if sp.end_line < sp.start_line
                || (sp.end_line == sp.start_line && sp.end_char < sp.start_char)
            {
                bail!("Invalid inverted LSP edit range in '{rel}' for '{symbol}'.");
            }
        }

        // Sort reverse by start position so byte replacements apply cleanly back-to-front.
        spans.sort_by(|a, b| {
            b.start_line
                .cmp(&a.start_line)
                .then_with(|| b.start_char.cmp(&a.start_char))
                .then_with(|| b.end_line.cmp(&a.end_line))
                .then_with(|| b.end_char.cmp(&a.end_char))
        });

        let line_starts = build_line_starts(&loaded.text_lf);
        let mut resolved_ranges: Vec<(usize, usize, String)> = Vec::with_capacity(spans.len());
        let mut prev_start_b: Option<usize> = None;
        for sp in &spans {
            let start_b = line_col_to_byte_offset(
                &loaded.text_lf,
                &line_starts,
                sp.start_line,
                sp.start_char,
            );
            let end_b =
                line_col_to_byte_offset(&loaded.text_lf, &line_starts, sp.end_line, sp.end_char);
            if end_b < start_b {
                bail!("Invalid LSP edit byte range in '{rel}' for '{symbol}'.");
            }
            if let Some(prev_start) = prev_start_b {
                if end_b > prev_start {
                    bail!("Overlapping LSP edit ranges in '{rel}' for '{symbol}'.");
                }
            }
            resolved_ranges.push((start_b, end_b, sp.new_text.replace("\r\n", "\n")));
            prev_start_b = Some(start_b);
        }

        let mut content = loaded.text_lf;
        for (start_b, end_b, new_lf) in resolved_ranges {
            content.replace_range(start_b..end_b, &new_lf);
        }

        let final_bytes = encode_preserving_format(&content, loaded.has_bom, loaded.uses_crlf);
        let final_sha256 = sha256_bytes(&final_bytes);
        staged.push(StagedRenameFile {
            canon_target,
            rel,
            orig_sha256: loaded.raw_sha256,
            orig_bytes: loaded.raw_bytes,
            final_sha256,
            final_bytes,
            edit_count: spans.len(),
        });
    }

    // Phase 2: Commit staged files atomically; roll back already-written files in reverse on any failure.
    let mut committed: Vec<usize> = Vec::with_capacity(staged.len());
    let mut file_edits: Vec<RenameFileEdit> = Vec::with_capacity(staged.len());
    for (idx, file) in staged.iter().enumerate() {
        let res = commit_atomic_edit(
            &file.canon_target,
            &file.rel,
            &file.orig_sha256,
            &file.final_bytes,
            |p| before_persist_hook(RenamePersistPhase::Commit, idx, p),
        );
        match res {
            Ok(()) => {
                committed.push(idx);
                file_edits.push(RenameFileEdit {
                    path: file.rel.clone(),
                    count: file.edit_count,
                });
            }
            Err(err) => {
                let mut rolled_back = 0usize;
                let mut rollback_errs = Vec::new();
                for &prev_idx in committed.iter().rev() {
                    let prev = &staged[prev_idx];
                    match commit_atomic_edit(
                        &prev.canon_target,
                        &prev.rel,
                        &prev.final_sha256,
                        &prev.orig_bytes,
                        |p| before_persist_hook(RenamePersistPhase::Rollback, prev_idx, p),
                    ) {
                        Ok(()) => rolled_back += 1,
                        Err(rb_err) => rollback_errs.push(format!("{}: {rb_err}", prev.rel)),
                    }
                }
                if rollback_errs.is_empty() {
                    return Err(err.context(format!(
                        "Rename aborted at '{}' (rolled back {rolled_back} file(s))",
                        file.rel
                    )));
                }
                return Err(err.context(format!(
                    "Rename aborted at '{}'; rollback failed after restoring {rolled_back} file(s): {}",
                    file.rel,
                    rollback_errs.join("; ")
                )));
            }
        }
    }

    Ok(LspRenameResult {
        ok: true,
        symbol: symbol.to_string(),
        new_name: new_name.to_string(),
        files_changed: file_edits.len(),
        edits: file_edits,
    })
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

fn extract_signature_from_info(info: &str) -> Option<String> {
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
                            before: Vec::new(),
                            after: Vec::new(),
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
            before: Vec::new(),
            after: Vec::new(),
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

fn parse_diag_object(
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
        edits.push(RenameFileEdit {
            path: default_rel.to_string(),
            count: 1,
        });
    }

    LspRenameResult {
        ok: true,
        symbol: symbol.to_string(),
        new_name: new_name.to_string(),
        files_changed: edits.len(),
        edits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn locate_symbol_cursor_lands_on_identifier() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("sample.ts");
        std::fs::write(
            &file,
            "export async function verifySession(token: string) {\n  return token.length > 0;\n}\n",
        )
        .unwrap();
        let (line0, char0) =
            locate_symbol_cursor_utf16(dir.path(), &file, "sample.ts", "verifySession").unwrap();
        assert_eq!(line0, 0);
        assert_eq!(char0, "export async function ".len());
    }

    #[test]
    fn workspace_edit_applies_reverse_offsets_atomically() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("mod.ts");
        std::fs::write(&file, "export function foo() { return foo(); }\n").unwrap();
        let uri = path_to_file_uri(&file);
        let edit = json!({
            "changes": {
                uri: [
                    {
                        "range": { "start": { "line": 0, "character": 16 }, "end": { "line": 0, "character": 19 } },
                        "newText": "bar"
                    },
                    {
                        "range": { "start": { "line": 0, "character": 31 }, "end": { "line": 0, "character": 34 } },
                        "newText": "bar"
                    }
                ]
            }
        });
        let res = apply_workspace_edit(dir.path(), "foo", "bar", &edit).unwrap();
        assert!(res.ok);
        assert_eq!(res.files_changed, 1);
        assert_eq!(res.edits[0].count, 2);
        let updated = std::fs::read_to_string(&file).unwrap();
        assert_eq!(updated, "export function bar() { return bar(); }\n");
    }

    #[test]
    fn workspace_edit_rejects_protected_second_file_before_writing_first() {
        let dir = TempDir::new().unwrap();
        let src_a = dir.path().join("a.rs");
        let secret = dir.path().join(".env");
        std::fs::write(&src_a, "pub fn foo() {}\n").unwrap();
        std::fs::write(&secret, "SECRET=foo\n").unwrap();

        let edit = json!({
            "changes": {
                path_to_file_uri(&src_a): [{
                    "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                    "newText": "bar"
                }],
                path_to_file_uri(&secret): [{
                    "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                    "newText": "bar"
                }]
            }
        });

        let err = apply_workspace_edit(dir.path(), "foo", "bar", &edit)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Write blocked"), "err={err}");
        assert_eq!(
            std::fs::read_to_string(&src_a).unwrap(),
            "pub fn foo() {}\n"
        );
        assert_eq!(std::fs::read_to_string(&secret).unwrap(), "SECRET=foo\n");
    }

    #[test]
    fn workspace_edit_rejects_external_path_overlapping_spans_and_resource_ops() {
        let dir = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let src_a = dir.path().join("a.rs");
        let ext_f = outside.path().join("ext.rs");
        std::fs::write(&src_a, "pub fn foo() {}\n").unwrap();
        std::fs::write(&ext_f, "pub fn foo() {}\n").unwrap();

        // 1. Outside workspace boundary
        let ext_edit = json!({
            "changes": {
                path_to_file_uri(&src_a): [{
                    "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                    "newText": "bar"
                }],
                path_to_file_uri(&ext_f): [{
                    "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                    "newText": "bar"
                }]
            }
        });
        let err = apply_workspace_edit(dir.path(), "foo", "bar", &ext_edit)
            .unwrap_err()
            .to_string();
        assert!(err.contains("outside workspace"), "err={err}");
        assert_eq!(
            std::fs::read_to_string(&src_a).unwrap(),
            "pub fn foo() {}\n"
        );

        // 2. Overlapping spans
        let overlap_edit = json!({
            "changes": {
                path_to_file_uri(&src_a): [
                    {
                        "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                        "newText": "bar"
                    },
                    {
                        "range": { "start": { "line": 0, "character": 8 }, "end": { "line": 0, "character": 12 } },
                        "newText": "baz"
                    }
                ]
            }
        });
        let err = apply_workspace_edit(dir.path(), "foo", "bar", &overlap_edit)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Overlapping"), "err={err}");
        assert_eq!(
            std::fs::read_to_string(&src_a).unwrap(),
            "pub fn foo() {}\n"
        );

        // 3. Unsupported resource operation in documentChanges
        let res_op_edit = json!({
            "documentChanges": [{ "kind": "delete", "uri": path_to_file_uri(&src_a) }]
        });
        let err = apply_workspace_edit(dir.path(), "foo", "bar", &res_op_edit)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unsupported workspace operation"), "err={err}");
    }

    #[test]
    fn workspace_edit_rolls_back_first_file_when_second_file_fails_phase2() {
        let dir = TempDir::new().unwrap();
        let file_a = dir.path().join("a.rs");
        let file_b = dir.path().join("b.rs");
        let orig_a_bytes = b"\xEF\xBB\xBFpub fn foo() {}\r\n";
        std::fs::write(&file_a, orig_a_bytes).unwrap();
        std::fs::write(&file_b, "pub fn use_foo() { foo(); }\n").unwrap();

        let edit = json!({
            "documentChanges": [
                {
                    "textDocument": { "uri": path_to_file_uri(&file_a) },
                    "edits": [{
                        "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                        "newText": "bar"
                    }]
                },
                {
                    "textDocument": { "uri": path_to_file_uri(&file_b) },
                    "edits": [{
                        "range": { "start": { "line": 0, "character": 19 }, "end": { "line": 0, "character": 22 } },
                        "newText": "bar"
                    }]
                }
            ]
        });

        let err = apply_workspace_edit_with_hooks(
            dir.path(),
            "foo",
            "bar",
            &edit,
            &HashMap::new(),
            |phase, idx, path| {
                if matches!(phase, RenamePersistPhase::Commit) && idx == 1 {
                    // Simulate external write on the 2nd file immediately before persist.
                    std::fs::write(path, b"pub fn external_change() {}\n").unwrap();
                }
            },
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("Concurrency conflict"), "msg={msg}");
        assert!(msg.contains("rolled back 1 file(s)"), "msg={msg}");

        // 1st file must be restored byte-for-byte (BOM + CRLF + original identifier).
        assert_eq!(std::fs::read(&file_a).unwrap(), orig_a_bytes);
        // 2nd file must keep the concurrent external write intact.
        assert_eq!(
            std::fs::read_to_string(&file_b).unwrap(),
            "pub fn external_change() {}\n"
        );
    }

    #[test]
    fn workspace_edit_reports_rollback_error_when_restore_fails() {
        let dir = TempDir::new().unwrap();
        let file_a = dir.path().join("a.rs");
        let file_b = dir.path().join("b.rs");
        std::fs::write(&file_a, "pub fn foo() {}\n").unwrap();
        std::fs::write(&file_b, "pub fn use_foo() { foo(); }\n").unwrap();

        let edit = json!({
            "changes": {
                path_to_file_uri(&file_a): [{
                    "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                    "newText": "bar"
                }],
                path_to_file_uri(&file_b): [{
                    "range": { "start": { "line": 0, "character": 19 }, "end": { "line": 0, "character": 22 } },
                    "newText": "bar"
                }]
            }
        });

        let err = apply_workspace_edit_with_hooks(
            dir.path(),
            "foo",
            "bar",
            &edit,
            &HashMap::new(),
            |phase, idx, path| match (phase, idx) {
                (RenamePersistPhase::Commit, 1) => {
                    std::fs::write(path, b"pub fn conflict_b() {}\n").unwrap();
                }
                (RenamePersistPhase::Rollback, 0) => {
                    std::fs::write(path, b"pub fn conflict_during_rollback_a() {}\n").unwrap();
                }
                _ => {}
            },
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("Concurrency conflict"), "msg={msg}");
        assert!(
            msg.contains("rollback failed after restoring 0 file(s)"),
            "msg={msg}"
        );
        assert!(msg.contains("a.rs"), "msg={msg}");
    }

    #[test]
    fn workspace_edit_aborts_on_pre_lsp_hash_mismatch_without_writing() {
        let dir = TempDir::new().unwrap();
        let file_a = dir.path().join("a.rs");
        let file_b = dir.path().join("b.rs");
        std::fs::write(&file_a, "pub fn foo() {}\n").unwrap();
        std::fs::write(&file_b, "pub fn use_foo() { foo(); }\n").unwrap();

        let canon_a = file_a.canonicalize().unwrap();
        let mut expected_hashes = HashMap::new();
        expected_hashes.insert(canon_a, sha256_bytes(b"pub fn outdated() {}\n"));

        let edit = json!({
            "changes": {
                path_to_file_uri(&file_a): [{
                    "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                    "newText": "bar"
                }],
                path_to_file_uri(&file_b): [{
                    "range": { "start": { "line": 0, "character": 19 }, "end": { "line": 0, "character": 22 } },
                    "newText": "bar"
                }]
            }
        });

        let err = apply_workspace_edit_with_hooks(
            dir.path(),
            "foo",
            "bar",
            &edit,
            &expected_hashes,
            |_, _, _| {},
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("changed while LSP was computing rename"),
            "msg={msg}"
        );
        assert_eq!(
            std::fs::read_to_string(&file_a).unwrap(),
            "pub fn foo() {}\n"
        );
        assert_eq!(
            std::fs::read_to_string(&file_b).unwrap(),
            "pub fn use_foo() { foo(); }\n"
        );
    }

    #[test]
    fn locate_rename_cursor_resolves_local_var_unique_and_requires_line_when_ambiguous() {
        let dir = TempDir::new().unwrap();
        let canon_root = dir.path().canonicalize().unwrap();
        let file = dir.path().join("sample.rs");
        std::fs::write(
            &file,
            "pub fn calc(param: i32) -> i32 {\n    let only_once = 7;\n    let café = param + 1;\n    // café\n    café\n}\n",
        )
        .unwrap();
        let canon_file = file.canonicalize().unwrap();

        // Unique local variable works without { line }.
        let (l0, c0) =
            locate_rename_cursor_utf16(&canon_root, &canon_file, "sample.rs", "only_once", None)
                .unwrap();
        assert_eq!(l0, 1);
        assert_eq!(c0, "    let ".len());

        // Multi-line local identifier without { line } lists candidate lines cleanly.
        let err = locate_rename_cursor_utf16(&canon_root, &canon_file, "sample.rs", "param", None);
        // `param` appears on lines 1 and 3 -> must ask for { line }.
        let msg = err.unwrap_err().to_string();
        assert!(msg.contains("1, 3"), "msg={msg}");
        assert!(msg.contains("{ line }"), "msg={msg}");

        // Explicit { line } picks line 1 directly and preserves UTF-16 columns.
        let (p_l0, p_c0) =
            locate_rename_cursor_utf16(&canon_root, &canon_file, "sample.rs", "param", Some(1))
                .unwrap();
        assert_eq!(p_l0, 0);
        assert_eq!(p_c0, "pub fn calc(".len());

        let (utf_l0, utf_c0) =
            locate_rename_cursor_utf16(&canon_root, &canon_file, "sample.rs", "param", Some(3))
                .unwrap();
        assert_eq!(utf_l0, 2);
        assert_eq!(utf_c0, "    let café = ".encode_utf16().count());

        let zero_err =
            locate_rename_cursor_utf16(&canon_root, &canon_file, "sample.rs", "param", Some(0))
                .unwrap_err()
                .to_string();
        assert!(zero_err.contains(">= 1"), "err={zero_err}");
    }

    #[test]
    fn hover_parser_separates_code_signature_and_prose_doc() {
        let raw = json!({
            "contents": {
                "kind": "markdown",
                "value": "```typescript\nconst fmtMoney: (value: number) => string\n```\n\nSigned money — always shows sign."
            }
        });
        let parsed = extract_lsp_hover_text(&raw).unwrap();
        assert_eq!(
            parsed,
            "const fmtMoney: (value: number) => string\n---\nSigned money — always shows sign."
        );
    }

    #[test]
    fn native_server_kind_maps_go_clangd_java_and_csharp_safely() {
        assert_eq!(
            NativeServerKind::from_path(Path::new("cmd/server/main.go")),
            Some(NativeServerKind::Go)
        );
        assert_eq!(NativeServerKind::language_id(Path::new("main.go")), "go");

        for ext in ["c", "h"] {
            let p = format!("src/engine.{ext}");
            assert_eq!(
                NativeServerKind::from_path(Path::new(&p)),
                Some(NativeServerKind::Clangd)
            );
            assert_eq!(NativeServerKind::language_id(Path::new(&p)), "c");
        }
        for ext in ["cc", "cpp", "cxx", "hpp"] {
            let p = format!("src/engine.{ext}");
            assert_eq!(
                NativeServerKind::from_path(Path::new(&p)),
                Some(NativeServerKind::Clangd)
            );
            assert_eq!(NativeServerKind::language_id(Path::new(&p)), "cpp");
        }

        assert_eq!(
            NativeServerKind::from_path(Path::new("src/App.java")),
            Some(NativeServerKind::Java)
        );
        assert_eq!(NativeServerKind::language_id(Path::new("App.java")), "java");

        assert_eq!(
            NativeServerKind::from_path(Path::new("src/Program.cs")),
            Some(NativeServerKind::CSharp)
        );
        assert_eq!(
            NativeServerKind::language_id(Path::new("Program.cs")),
            "csharp"
        );
        assert_eq!(NativeServerKind::from_path(Path::new("notes.txt")), None);
    }

    #[test]
    fn lsp_precedence_and_missing_binary_behavior_are_safe() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();

        // Detection must never panic or fail even when LSP binaries are absent.
        let native_detected = detected_native_lsp_servers(root);
        let labels: Vec<&str> = native_detected.iter().map(|(l, _)| l.as_str()).collect();
        assert_eq!(
            labels,
            vec!["ts", "rust", "python", "go", "c/cpp", "java", "csharp"]
        );

        // Precedence 1: `.smgrep.toml` [lsp.*] overrides built-in NativeServerKind and extends new languages.
        std::fs::write(
            root.join(".smgrep.toml"),
            r#"
[lsp.rust_override]
extensions = ["rs"]
command = "__smgrep_missing_rust_lsp__"
args = ["--stdio"]
language_id = "rust-custom"

[lsp.kotlin]
extensions = ["kt", "kts"]
command = "__smgrep_missing_kotlin_lsp__"
language_id = "kotlin"
"#,
        )
        .unwrap();

        let custom_detected = detected_custom_lsp_servers(root);
        assert_eq!(custom_detected.len(), 2);
        assert_eq!(custom_detected[0].0, "kotlin");
        assert!(custom_detected[0].1.starts_with("missing ("));

        let trust_file = dir.path().join("trusted.json");
        let rs_spec = LspServerSpec::resolve(root, &root.join("src/lib.rs"), "src/lib.rs").unwrap();
        assert!(matches!(
            rs_spec,
            LspServerSpec::Custom {
                ref command,
                ref language_id,
                ..
            } if command == "__smgrep_missing_rust_lsp__" && language_id == "rust-custom"
        ));
        // Untrusted workspace is blocked before resolving/spawning custom [lsp.*]
        let untrusted_err = rs_spec
            .resolve_binary_with_trust(root, &trust_file)
            .unwrap_err()
            .to_string();
        assert!(untrusted_err.contains("not trusted"), "err={untrusted_err}");

        // After explicit trust, missing custom binary returns a clean Err, never panics.
        crate::trust::trust_workspace_at(root, &trust_file).unwrap();
        let missing_err = rs_spec
            .resolve_binary_with_trust(root, &trust_file)
            .unwrap_err()
            .to_string();
        assert!(missing_err.contains("not found"), "err={missing_err}");

        // Workspace-local node_modules/.bin/typescript-language-server is also gated on trust
        let local_ts_dir = root.join("node_modules/.bin");
        std::fs::create_dir_all(&local_ts_dir).unwrap();
        let local_ts = local_ts_dir.join("typescript-language-server");
        std::fs::write(&local_ts, "#!/bin/sh\n").unwrap();
        let resolved_trusted = NativeServerKind::TypeScript
            .resolve_binary_with_trust(root, &trust_file)
            .unwrap();
        assert_eq!(resolved_trusted.0, local_ts);
        crate::trust::untrust_workspace_at(root, &trust_file).unwrap();
        if let Ok((resolved_untrusted, _)) =
            NativeServerKind::TypeScript.resolve_binary_with_trust(root, &trust_file)
        {
            assert_ne!(resolved_untrusted, local_ts);
        }

        // Fallback to NativeServerKind when not overridden in .smgrep.toml.
        let go_spec = LspServerSpec::resolve(root, &root.join("main.go"), "main.go").unwrap();
        assert_eq!(go_spec, LspServerSpec::Native(NativeServerKind::Go));

        // Precedence 2: SMGREP_LSP_COMMAND override (`!is_native_mode`) takes priority over both .smgrep.toml and built-in native.
        let native_mgr = LspManager::new(LspBridgeConfig {
            command: NATIVE_LSP_COMMAND.to_string(),
            args: Vec::new(),
            idle_secs: 60,
            call_timeout_secs: 10,
        });
        assert!(native_mgr.is_native_mode());

        let env_override_mgr = LspManager::new(LspBridgeConfig {
            command: "serena".to_string(),
            args: vec!["start-mcp-server".into()],
            idle_secs: 60,
            call_timeout_secs: 10,
        });
        assert!(!env_override_mgr.is_native_mode());
    }

    #[test]
    fn file_uri_handles_windows_drive_paths() {
        let win_uri = "file:///C:/Users/runneradmin/AppData/Local/Temp/mod.ts";
        assert_eq!(
            file_uri_to_path(win_uri).unwrap(),
            PathBuf::from("C:/Users/runneradmin/AppData/Local/Temp/mod.ts")
        );
        let verbatim_win = Path::new(r"\\?\C:\Users\runneradmin\mod.ts");
        assert_eq!(
            path_to_file_uri(verbatim_win),
            "file:///C:/Users/runneradmin/mod.ts"
        );
    }

    #[test]
    fn parse_lsp_locations_as_hits_prefers_innermost_method_over_outer_impl() {
        let dir = TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        let file = dir.path().join("src/lib.rs");
        std::fs::write(
            &file,
            "pub struct Runner;\nimpl Runner {\n    pub fn grep_direct(&self) -> usize {\n        1\n    }\n}\n",
        )
        .unwrap();
        let canon_root = dir.path().canonicalize().unwrap();
        let uri = path_to_file_uri(&file.canonicalize().unwrap());
        let raw = json!([{
            "uri": uri,
            "range": {
                "start": { "line": 2, "character": 11 },
                "end": { "line": 2, "character": 22 }
            }
        }]);
        let hits = parse_lsp_locations_as_hits(&canon_root, "grep_direct", &raw);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].symbol.as_deref(), Some("grep_direct"));
        assert_eq!(hits[0].kind.as_deref(), Some("method"));
        assert_eq!(hits[0].start_line, 3);
        assert_eq!(hits[0].end_line, 5);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn native_lsp_def_and_hover_recover_from_transient_errors_and_empty_cold_reply() {
        let python = if std::process::Command::new("python3")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            "python3"
        } else {
            return;
        };

        let dir = TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        let rs_file = dir.path().join("src/lib.rs");
        std::fs::write(
            &rs_file,
            "/// Validates token\npub fn verify_token(x: &str) -> bool {\n    !x.is_empty()\n}\n",
        )
        .unwrap();

        let mock_lsp = dir.path().join("mock_lsp.py");
        std::fs::write(
            &mock_lsp,
            r#"import json, sys

def read_msg():
    content_len = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        stripped = line.decode("utf-8").strip()
        if stripped == "":
            break
        if ":" in stripped:
            k, v = stripped.split(":", 1)
            if k.strip().lower() == "content-length":
                content_len = int(v.strip())
    body = sys.stdin.buffer.read(content_len)
    return json.loads(body.decode("utf-8"))

def send_msg(obj):
    raw = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("utf-8") + raw)
    sys.stdout.buffer.flush()

def_calls = 0
hover_calls = 0

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send_msg({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": {}}})
    elif method == "textDocument/didOpen":
        uri = msg["params"]["textDocument"]["uri"]
        send_msg({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {"uri": uri, "diagnostics": []},
        })
    elif method == "textDocument/definition":
        def_calls += 1
        if def_calls == 1:
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32801, "message": "content modified"},
            })
        else:
            # Empty LSP reply after retry: LspManager::def must fall back cleanly to local AST span.
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": []})
    elif method == "textDocument/hover":
        hover_calls += 1
        if hover_calls == 1:
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32802, "message": "server busy"},
            })
        else:
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": {
                        "kind": "markdown",
                        "value": "```rust\npub fn verify_token(x: &str) -> bool\n```\n\nValidates token."
                    }
                },
            })
    elif method == "shutdown":
        send_msg({"jsonrpc": "2.0", "id": req_id, "result": None})
        break
"#,
        )
        .unwrap();

        let canon_root = dir.path().canonicalize().unwrap();
        let spec = LspServerSpec::Native(NativeServerKind::Rust);
        let sess = NativeLspSession::spawn_with_resolved(
            &canon_root,
            spec.clone(),
            PathBuf::from(python),
            vec![mock_lsp.to_string_lossy().to_string()],
            5,
        )
        .await
        .unwrap();

        let mgr = LspManager::new(LspBridgeConfig::default());
        {
            let mut map = mgr.native_sessions.write().await;
            map.insert((canon_root.clone(), spec), Arc::new(Mutex::new(sess)));
        }

        let hits = mgr
            .def(&canon_root, "src/lib.rs", "verify_token")
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "src/lib.rs");
        assert_eq!(hits[0].symbol.as_deref(), Some("verify_token"));
        assert_eq!(hits[0].start_line, 2);
        assert_eq!(hits[0].end_line, 4);

        let hovered = mgr
            .hover(&canon_root, "src/lib.rs", "verify_token")
            .await
            .unwrap()
            .expect("hover text after -32802 retry");
        assert!(
            hovered.contains("pub fn verify_token(x: &str) -> bool"),
            "hovered={hovered}"
        );
        assert!(hovered.contains("Validates token."), "hovered={hovered}");

        mgr.shutdown_all().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn native_lsp_diag_skips_push_wait_on_authoritative_empty_pull_reply() {
        let python = if std::process::Command::new("python3")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            "python3"
        } else {
            return;
        };

        let dir = TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        for name in ["a.rs", "b.rs", "c.rs"] {
            std::fs::write(dir.path().join("src").join(name), "pub fn clean() {}\n").unwrap();
        }

        // Mock server returns authoritative pull diagnostics (`items: []`) and NEVER emits
        // `publishDiagnostics`. `diag` must return immediately without sleeping 3 * 6s.
        let mock_lsp = dir.path().join("mock_pull_lsp.py");
        std::fs::write(
            &mock_lsp,
            r#"import json, sys

def read_msg():
    content_len = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        stripped = line.decode("utf-8").strip()
        if stripped == "":
            break
        if ":" in stripped:
            k, v = stripped.split(":", 1)
            if k.strip().lower() == "content-length":
                content_len = int(v.strip())
    body = sys.stdin.buffer.read(content_len)
    return json.loads(body.decode("utf-8"))

def send_msg(obj):
    raw = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("utf-8") + raw)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send_msg({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": {}}})
    elif method == "textDocument/diagnostic":
        send_msg({"jsonrpc": "2.0", "id": req_id, "result": {"kind": "full", "items": []}})
    elif method == "shutdown":
        send_msg({"jsonrpc": "2.0", "id": req_id, "result": None})
        break
"#,
        )
        .unwrap();

        let canon_root = dir.path().canonicalize().unwrap();
        let spec = LspServerSpec::Native(NativeServerKind::Rust);
        let sess = NativeLspSession::spawn_with_resolved(
            &canon_root,
            spec.clone(),
            PathBuf::from(python),
            vec![mock_lsp.to_string_lossy().to_string()],
            5,
        )
        .await
        .unwrap();

        let mgr = LspManager::new(LspBridgeConfig::default());
        {
            let mut map = mgr.native_sessions.write().await;
            map.insert(
                (canon_root.clone(), spec.clone()),
                Arc::new(Mutex::new(sess)),
            );
        }

        let t0 = Instant::now();
        let diags = mgr
            .diag(
                &canon_root,
                &["src/a.rs".into(), "src/b.rs".into(), "src/c.rs".into()],
                &DiagOptions::default(),
            )
            .await
            .unwrap();
        let elapsed = t0.elapsed();
        assert!(diags.is_empty());
        assert!(
            elapsed < Duration::from_secs(2),
            "authoritative empty pull reply should not sleep waiting for push diagnostics (took {elapsed:?})"
        );

        let cap = {
            let map = mgr.native_sessions.read().await;
            let guard = map.get(&(canon_root.clone(), spec)).unwrap().lock().await;
            guard.supports_pull_diagnostics
        };
        assert_eq!(cap, Some(true));
        mgr.shutdown_all().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn native_lsp_diag_caches_unsupported_pull_and_batches_push_diagnostics() {
        let python = if std::process::Command::new("python3")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            "python3"
        } else {
            return;
        };

        let dir = TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        for name in ["a.ts", "b.ts", "c.ts"] {
            std::fs::write(dir.path().join("src").join(name), "export const x = 1;\n").unwrap();
        }

        let pull_log = dir.path().join("pull_calls.txt");
        let mock_lsp = dir.path().join("mock_push_lsp.py");
        std::fs::write(
            &mock_lsp,
            format!(
                r#"import json, sys

pull_log = r"{}"
pull_calls = 0

def read_msg():
    content_len = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        stripped = line.decode("utf-8").strip()
        if stripped == "":
            break
        if ":" in stripped:
            k, v = stripped.split(":", 1)
            if k.strip().lower() == "content-length":
                content_len = int(v.strip())
    body = sys.stdin.buffer.read(content_len)
    return json.loads(body.decode("utf-8"))

def send_msg(obj):
    raw = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {{len(raw)}}\r\n\r\n".encode("utf-8") + raw)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send_msg({{"jsonrpc": "2.0", "id": req_id, "result": {{"capabilities": {{}}}}}})
    elif method == "textDocument/didOpen":
        uri = msg["params"]["textDocument"]["uri"]
        diags = []
        if uri.endswith("/b.ts"):
            diags = [{{"range": {{"start": {{"line": 0, "character": 0}}}}, "severity": 1, "message": "ts error b"}}]
        send_msg({{
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {{"uri": uri, "diagnostics": diags}},
        }})
    elif method == "textDocument/diagnostic":
        pull_calls += 1
        with open(pull_log, "w") as f:
            f.write(str(pull_calls))
        send_msg({{"jsonrpc": "2.0", "id": req_id, "error": {{"code": -32601, "message": "Method not found"}}}})
    elif method == "shutdown":
        send_msg({{"jsonrpc": "2.0", "id": req_id, "result": None}})
        break
"#,
                pull_log.display()
            ),
        )
        .unwrap();

        let canon_root = dir.path().canonicalize().unwrap();
        let spec = LspServerSpec::Native(NativeServerKind::TypeScript);
        let sess = NativeLspSession::spawn_with_resolved(
            &canon_root,
            spec.clone(),
            PathBuf::from(python),
            vec![mock_lsp.to_string_lossy().to_string()],
            5,
        )
        .await
        .unwrap();

        let mgr = LspManager::new(LspBridgeConfig::default());
        {
            let mut map = mgr.native_sessions.write().await;
            map.insert(
                (canon_root.clone(), spec.clone()),
                Arc::new(Mutex::new(sess)),
            );
        }

        let diags = mgr
            .diag(
                &canon_root,
                &["src/a.ts".into(), "src/b.ts".into(), "src/c.ts".into()],
                &DiagOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].path, "src/b.ts");
        assert_eq!(diags[0].message, "ts error b");

        let count_str = std::fs::read_to_string(&pull_log).unwrap();
        assert_eq!(
            count_str, "1",
            "pull diagnostics must be tried once per push-only session, got {count_str}"
        );
        let cap = {
            let map = mgr.native_sessions.read().await;
            let guard = map.get(&(canon_root.clone(), spec)).unwrap().lock().await;
            guard.supports_pull_diagnostics
        };
        assert_eq!(cap, Some(false));
        mgr.shutdown_all().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn prewarm_workspace_ignores_untrusted_custom_lsp() {
        let dir = TempDir::new().unwrap();
        std::fs::write(
            dir.path().join(".smgrep.toml"),
            r#"
[lsp]
prewarm = true

[lsp.kotlin]
extensions = ["kt"]
command = "python3"
args = ["-c", "import time; time.sleep(5)"]
language_id = "kotlin"
"#,
        )
        .unwrap();

        let mgr = LspManager::new(LspBridgeConfig::default());
        let started = mgr.prewarm_workspace(dir.path()).await;
        assert_eq!(started, 0);
        assert!(mgr.active_pids().await.is_empty());
    }
}
