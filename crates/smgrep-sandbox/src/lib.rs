//! Embedded QuickJS (`rquickjs`) sandbox for SMGrep Code Mode MCP.
//!
//! Exposes solely the flat `smg.*` namespace scoped to the workspace with strict
//! memory (`32 MB`) and CPU timeout (`15 s`) limits, zero `fs`/`net`/`process` access,
//! and compact auto-rendered text output capped at `8 KB`.

pub mod render;

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use rquickjs::prelude::Async;
use rquickjs::{
    async_with, AsyncContext, AsyncRuntime, CaughtError, Ctx, Function, Promise, Value,
};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use smgrep_core::{
    DiagOptions, DiagnosticItem, FileEntry, FilesOptions, GitCommitEntry, GitDiffOptions,
    GitDiffResult, GitRecentOptions, IndexStatus, LspEditResult, LspRenameResult, PatchOptions,
    PatchResult, PathFilter, ReadSymbolResult, RegexMatch, RegexOptions, SearchHit, SearchOptions,
    SymbolOutline, DEFAULT_MAX_OUTPUT_BYTES,
};
use smgrep_engine::repo_map::{RepoMapOptions, RepoMapResult};
use smgrep_engine::verify::{VerifyOptions, VerifyResult};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// JS CPU / infinite-loop protection (15 s effective JS execution time, paused during `await`).
pub const DEFAULT_TIMEOUT_MS: u64 = 15_000;
/// Default wall-clock deadline for fast operations (`search`, `regex`, `files`, `outline`, `read`, `status`).
pub const DEFAULT_WALL_TIMEOUT_MS: u64 = 30_000;
/// Automatic wall-clock deadline when a script invokes LSP operations (`smg.refs`, `smg.def`, `smg.edit`).
pub const DEFAULT_LSP_WALL_TIMEOUT_MS: u64 = 60_000;
pub const DEFAULT_MEMORY_LIMIT_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct SandboxConfig {
    /// JS CPU time limit (protection against infinite loops in QuickJS).
    pub timeout_ms: u64,
    /// Default wall-clock limit for fast async host calls.
    pub default_wall_timeout_ms: u64,
    /// Extended wall-clock limit when awaiting `smg.refs`/`smg.def`/`smg.edit`.
    pub lsp_wall_timeout_ms: u64,
    pub memory_limit_bytes: usize,
    pub max_output_bytes: usize,
    /// Extra workspace roots explicitly authorized by the host (`--allow-root` / `allowed_roots`).
    /// Empty by default: JS scripts can never pick a `root` outside the active workspace.
    pub allowed_roots: Vec<PathBuf>,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            timeout_ms: DEFAULT_TIMEOUT_MS,
            default_wall_timeout_ms: DEFAULT_WALL_TIMEOUT_MS,
            lsp_wall_timeout_ms: DEFAULT_LSP_WALL_TIMEOUT_MS,
            memory_limit_bytes: DEFAULT_MEMORY_LIMIT_BYTES,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            allowed_roots: Vec::new(),
        }
    }
}

/// Tracks effective JS CPU time, pausing the clock while awaiting async Rust host operations (LSP, HTTP).
struct JsCpuBudget {
    inner: Mutex<JsCpuState>,
}

struct JsCpuState {
    in_host_calls: usize,
    accumulated: Duration,
    js_resumed_at: Instant,
}

impl JsCpuBudget {
    fn new() -> Self {
        Self {
            inner: Mutex::new(JsCpuState {
                in_host_calls: 0,
                accumulated: Duration::ZERO,
                js_resumed_at: Instant::now(),
            }),
        }
    }

    fn enter_host_call(&self) {
        if let Ok(mut st) = self.inner.lock() {
            if st.in_host_calls == 0 {
                let delta = st.js_resumed_at.elapsed();
                st.accumulated += delta;
            }
            st.in_host_calls += 1;
        }
    }

    fn exit_host_call(&self) {
        if let Ok(mut st) = self.inner.lock() {
            st.in_host_calls = st.in_host_calls.saturating_sub(1);
            if st.in_host_calls == 0 {
                st.js_resumed_at = Instant::now();
            }
        }
    }

    fn js_elapsed(&self) -> Duration {
        match self.inner.lock() {
            Ok(st) => {
                if st.in_host_calls == 0 {
                    st.accumulated + st.js_resumed_at.elapsed()
                } else {
                    st.accumulated
                }
            }
            Err(_) => Duration::ZERO,
        }
    }
}

/// Async backend invoked by `smg.*` bindings inside QuickJS.
#[async_trait]
pub trait SandboxBackend: Send + Sync {
    async fn search(&self, root: &Path, query: &str, opts: SearchOptions)
        -> Result<Vec<SearchHit>>;
    async fn regex(
        &self,
        root: &Path,
        pattern: &str,
        opts: RegexOptions,
    ) -> Result<Vec<RegexMatch>>;
    async fn files(&self, root: &Path, opts: FilesOptions) -> Result<Vec<FileEntry>>;
    async fn outline(&self, root: &Path, path: &str) -> Result<Vec<SymbolOutline>>;
    async fn read(
        &self,
        root: &Path,
        path: &str,
        start_line: usize,
        end_line: usize,
    ) -> Result<String>;
    async fn read_symbol(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        start_line: Option<usize>,
        max_lines: Option<usize>,
    ) -> Result<ReadSymbolResult>;
    async fn status(&self, root: &Path) -> Result<IndexStatus>;
    async fn lsp_refs(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        limit: usize,
    ) -> Result<Vec<RegexMatch>>;
    async fn lsp_def(&self, root: &Path, path: &str, symbol: &str) -> Result<Vec<SearchHit>>;
    async fn edit_symbol(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        new_body: &str,
        start_line: Option<usize>,
    ) -> Result<LspEditResult>;
    async fn lsp_diag(
        &self,
        root: &Path,
        paths: Vec<String>,
        opts: DiagOptions,
    ) -> Result<Vec<DiagnosticItem>>;
    async fn lsp_rename(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        new_name: &str,
    ) -> Result<LspRenameResult>;
    async fn lsp_hover(&self, root: &Path, path: &str, symbol: &str) -> Result<Option<String>>;
    async fn repo_map(&self, root: &Path, opts: RepoMapOptions) -> Result<RepoMapResult>;
    async fn verify(&self, root: &Path, opts: VerifyOptions) -> Result<VerifyResult>;
    async fn patch(
        &self,
        root: &Path,
        path: &str,
        old_text: &str,
        new_text: &str,
        opts: PatchOptions,
    ) -> Result<PatchResult>;

    async fn git_diff(&self, root: &Path, opts: GitDiffOptions) -> Result<GitDiffResult>;

    async fn git_recent(&self, root: &Path, opts: GitRecentOptions) -> Result<Vec<GitCommitEntry>>;
}

// ---------- Objetos 100% planos expostos ao QuickJS (contrato smg.*) ----------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FlatHit {
    path: String,
    start: usize,
    end: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    symbol: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sig: Option<String>,
    score: f32,
    #[serde(rename = "matchPct", skip_serializing_if = "Option::is_none")]
    match_pct: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    snippet: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FlatMatch {
    path: String,
    line: usize,
    col: usize,
    text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FlatSym {
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<String>,
    kind: String,
    name: String,
    start: usize,
    end: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    sig: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct FlatStatus {
    ready: bool,
    model: String,
    dims: usize,
    files: usize,
    chunks: usize,
    size_mb: f64,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsSearchOpts {
    rerank: Option<bool>,
    rerank_top: Option<usize>,
    strict: Option<bool>,
    snippet_lines: Option<usize>,
    snippet_terms: Option<Vec<String>>,
    content: Option<bool>,
    per_file: Option<usize>,
    limit: Option<usize>,
    path: Option<PathFilter>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsRegexOpts {
    glob: Option<String>,
    limit: Option<usize>,
    path: Option<String>,
    case_insensitive: Option<bool>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsFilesOpts {
    limit: Option<usize>,
    path: Option<String>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsRootOpts {
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsVerifyOpts {
    filter: Option<String>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsEditOpts {
    start_line: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsRepoMapOpts {
    scope: Option<String>,
    max_tokens: Option<usize>,
    max_sigs: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsReadSymbolOpts {
    start_line: Option<usize>,
    max_lines: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsRefsOpts {
    limit: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsDiagOpts {
    severity: Option<String>,
    limit: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct JsDiffOpts {
    base: Option<String>,
    staged: Option<bool>,
    path: Option<String>,
    patch: Option<bool>,
    limit: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct JsRecentOpts {
    limit: Option<usize>,
    path: Option<String>,
    files: Option<bool>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsPatchOpts {
    replace_all: Option<bool>,
    root: Option<String>,
}

const BOOTSTRAP_JS: &str = r#"
globalThis.console = {
  log: (...args) => {
    const parts = args.map(a => {
      if (typeof a === "string") return a;
      try { return JSON.stringify(a); } catch { return String(a); }
    });
    __smg_log(parts.join(" "));
  },
  warn: (...args) => globalThis.console.log(...args),
  error: (...args) => globalThis.console.log(...args),
};

async function __smg_invoke(method, payload) {
  const raw = await __smg_call(method, JSON.stringify(payload));
  const parsed = JSON.parse(raw);
  if (parsed && parsed.__smg_err) {
    throw new Error(parsed.__smg_err);
  }
  return parsed.ok;
}

globalThis.smg = Object.freeze({
  search: (query, opts = {}) => __smg_invoke("search", { query, opts }),
  regex: (pattern, opts = {}) => __smg_invoke("regex", { pattern, opts }),
  files: (glob = null, opts = {}) => __smg_invoke("files", { glob, opts }),
  outline: (path, opts = {}) => __smg_invoke("outline", { path, opts }),
  read: (path, start, end, opts = {}) => __smg_invoke("read", { path, start, end, opts }),
  readSymbol: (path, symbol, opts = {}) => __smg_invoke("read_symbol", { path, symbol, opts }),
  read_symbol: (path, symbol, opts = {}) => __smg_invoke("read_symbol", { path, symbol, opts }),
  status: (opts = {}) => __smg_invoke("status", { opts }),
  refs: (path, symbol, opts = {}) => __smg_invoke("refs", { path, symbol, opts }),
  def: (path, symbol, opts = {}) => __smg_invoke("def", { path, symbol, opts }),
  edit: (path, symbol, newBody, opts = {}) => __smg_invoke("edit", { path, symbol, newBody, opts }),
  rename: (path, symbol, newName, opts = {}) => __smg_invoke("rename", { path, symbol, newName, opts }),
  hover: (path, symbol, opts = {}) => __smg_invoke("hover", { path, symbol, opts }),
  repoMap: (opts = {}) => __smg_invoke("repo_map", { opts }),
  repo_map: (opts = {}) => __smg_invoke("repo_map", { opts }),
  verify: (opts = {}) => __smg_invoke("verify", { opts }),
  diag: async (paths, opts = {}) => {
    const res = await __smg_invoke("diag", { paths, opts });
    if (Array.isArray(res)) {
      Object.defineProperty(res, "__smg_kind", { value: "diag", enumerable: false });
    }
    return res;
  },
  patch: (path, oldText, newText, opts = {}) => __smg_invoke("patch", { path, oldText, newText, opts }),
  diff: (opts = {}) => __smg_invoke("diff", { opts }),
  recent: (opts = {}) => __smg_invoke("recent", { opts }),
});
"#;

/// Executor de scripts JavaScript isolados no QuickJS com namespace `smg.*`.
pub struct SandboxRunner {
    backend: Arc<dyn SandboxBackend>,
    default_root: PathBuf,
    config: SandboxConfig,
}

impl SandboxRunner {
    pub fn new(
        backend: Arc<dyn SandboxBackend>,
        default_root: PathBuf,
        config: SandboxConfig,
    ) -> Self {
        Self {
            backend,
            default_root,
            config,
        }
    }

    /// Executa `code` em um contexto QuickJS isolado (em thread dedicada `Send`-safe para
    /// nunca bloquear workers Tokio em loops infinitos) e retorna texto compacto pronto para o MCP.
    pub async fn execute(&self, code: &str) -> Result<String> {
        let backend = Arc::clone(&self.backend);
        let default_root = self.default_root.clone();
        let config = self.config.clone();
        let code = code.to_string();

        tokio::task::spawn_blocking(move || {
            // Serialize QuickJS C runtime lifecycles to avoid race/SIGSEGV under concurrent
            // AsyncRuntime + OOM-limit execution in the same process.
            static QUICKJS_LOCK: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();
            let _guard = QUICKJS_LOCK
                .get_or_init(|| Mutex::new(()))
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| anyhow!("Failed to create local sandbox runtime: {e}"))?;
            rt.block_on(execute_in_quickjs(backend, default_root, config, code))
        })
        .await
        .map_err(|e| anyhow!("Failed on QuickJS sandbox worker thread: {e}"))?
    }
}

async fn execute_in_quickjs(
    backend: Arc<dyn SandboxBackend>,
    default_root: PathBuf,
    config: SandboxConfig,
    code: String,
) -> Result<String> {
    let start_instant = Instant::now();
    let cpu_limit = Duration::from_millis(config.timeout_ms);
    let cpu_budget = Arc::new(JsCpuBudget::new());
    let cpu_for_interrupt = Arc::clone(&cpu_budget);

    // Dynamic wall-clock (ms relative to start_instant):
    // starts at default_wall_timeout_ms (or >= timeout_ms) and auto-expands to lsp_wall_timeout_ms (60 s)
    // for smg.refs/def/edit/diag/rename.
    let initial_wall_ms = config.default_wall_timeout_ms.max(config.timeout_ms);
    let wall_deadline_ms = Arc::new(AtomicU64::new(initial_wall_ms));
    let wall_for_calls = Arc::clone(&wall_deadline_ms);
    let lsp_window_ms = config.lsp_wall_timeout_ms;

    let rt = AsyncRuntime::new().map_err(|e| anyhow!("Failed to create QuickJS runtime: {e}"))?;
    rt.set_memory_limit(config.memory_limit_bytes).await;
    rt.set_max_stack_size(1024 * 1024).await;
    rt.set_interrupt_handler(Some(Box::new(move || {
        cpu_for_interrupt.js_elapsed() >= cpu_limit
    })))
    .await;

    let ctx = AsyncContext::full(&rt)
        .await
        .map_err(|e| anyhow!("Failed to create QuickJS context: {e}"))?;

    let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let logs_for_js = Arc::clone(&logs);
    let cpu_for_calls = Arc::clone(&cpu_budget);
    let user_code = code;

    let eval_future = async_with!(ctx => |ctx| {
        let globals = ctx.globals();

        // Register __smg_log
        let log_fn = Function::new(ctx.clone(), move |msg: String| {
            if let Ok(mut buf) = logs_for_js.lock() {
                if buf.len() < 200 {
                    buf.push(msg);
                }
            }
        })
        .map_err(|e| anyhow!("Failed to register __smg_log: {e}"))?;
        globals
            .set("__smg_log", log_fn)
            .map_err(|e| anyhow!("Failed to expose __smg_log: {e}"))?;

        // Register async __smg_call (supports concurrent Promise.all and pauses JS CPU during await)
        let allowed_roots_outer = config.allowed_roots.clone();
        let call_fn = Function::new(
            ctx.clone(),
            Async(move |method: String, payload_json: String| {
                let backend = Arc::clone(&backend);
                let default_root = default_root.clone();
                let allowed_roots = allowed_roots_outer.clone();
                let cpu_tracker = Arc::clone(&cpu_for_calls);
                let wall_tracker = Arc::clone(&wall_for_calls);
                async move {
                    let elapsed_ms = start_instant.elapsed().as_millis() as u64;
                    let required_window = match method.as_str() {
                        "refs" | "def" | "diag" | "rename" | "hover" | "verify" => lsp_window_ms,
                        _ => 0,
                    };
                    if required_window > 0 {
                        let new_deadline = elapsed_ms.saturating_add(required_window);
                        wall_tracker.fetch_max(new_deadline, Ordering::SeqCst);
                    }

                    cpu_tracker.enter_host_call();
                    let res =
                        dispatch_smg_call(backend.as_ref(), &default_root, &allowed_roots, &method, &payload_json)
                            .await;
                    cpu_tracker.exit_host_call();

                    match res {
                        Ok(val) => serde_json::json!({ "ok": val }).to_string(),
                        Err(err) => serde_json::json!({ "__smg_err": format!("{err}") }).to_string(),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed to register __smg_call: {e}"))?;
        globals
            .set("__smg_call", call_fn)
            .map_err(|e| anyhow!("Failed to expose __smg_call: {e}"))?;

        // Bootstrap console + smg.*
        ctx.eval::<(), _>(BOOTSTRAP_JS)
            .map_err(|e| format_js_error(&ctx, e))?;

        // Execute user script with top-level await and return support
        let wrapped = format!(
            "(async () => {{\n{user_code}\n}})().then(v => JSON.stringify(v === undefined ? null : v, (_k, val) => (Array.isArray(val) && val.__smg_kind === \"diag\" && val.length === 0) ? {{ __smg_empty_diag: true }} : val))"
        );
        let promise: Promise = ctx
            .eval(wrapped)
            .map_err(|e| format_js_error(&ctx, e))?;
        let out_val: Value = promise
            .into_future()
            .await
            .map_err(|e| format_js_error(&ctx, e))?;

        let json_str = out_val
            .as_string()
            .and_then(|s| s.to_string().ok())
            .unwrap_or_else(|| "null".to_string());

        let parsed: JsonValue =
            serde_json::from_str(&json_str).unwrap_or(JsonValue::String(json_str));
        Ok::<JsonValue, anyhow::Error>(parsed)
    });

    // Await completion honoring the dynamic wall-clock deadline
    let wall_waiter = async {
        loop {
            let target_ms = wall_deadline_ms.load(Ordering::SeqCst);
            let elapsed_ms = start_instant.elapsed().as_millis() as u64;
            if elapsed_ms >= target_ms {
                return target_ms;
            }
            let remaining = (target_ms - elapsed_ms).min(250);
            tokio::time::sleep(Duration::from_millis(remaining.max(10))).await;
        }
    };

    let result_value = tokio::select! {
        res = eval_future => match res {
            Ok(val) => val,
            Err(err) => {
                if cpu_budget.js_elapsed() >= cpu_limit {
                    anyhow::bail!(
                        "JS CPU timeout ({} ms) exceeded in QuickJS sandbox.",
                        config.timeout_ms
                    );
                }
                return Err(err);
            }
        },
        hit_ms = wall_waiter => {
            anyhow::bail!(
                "Wall-clock timeout ({hit_ms} ms) exceeded waiting for async sandbox operation."
            );
        }
    };

    let captured_logs = logs.lock().map(|g| g.clone()).unwrap_or_default();
    Ok(render::render_compact_output(
        &result_value,
        &captured_logs,
        config.max_output_bytes,
    ))
}

fn format_js_error(ctx: &Ctx<'_>, err: rquickjs::Error) -> anyhow::Error {
    match CaughtError::from_error(ctx, err) {
        CaughtError::Exception(exc) => {
            let msg = exc.message().unwrap_or_else(|| format!("{exc}"));
            if msg.contains("interrupted") {
                anyhow!("Execution interrupted by QuickJS sandbox timeout.")
            } else if msg.contains("out of memory") {
                anyhow!("QuickJS sandbox memory limit (32 MB) exceeded.")
            } else {
                anyhow!("JS Error: {msg}")
            }
        }
        CaughtError::Value(val) => {
            if val.is_null() {
                anyhow!("QuickJS sandbox memory limit exceeded.")
            } else {
                anyhow!("JS Error: {val:?}")
            }
        }
        CaughtError::Error(e) => {
            let s = e.to_string();
            if s.contains("out of memory") {
                anyhow!("QuickJS sandbox memory limit (32 MB) exceeded.")
            } else if s.contains("interrupted") {
                anyhow!("Execution interrupted by QuickJS sandbox timeout.")
            } else {
                anyhow!("JS Error: {s}")
            }
        }
    }
}

/// Uniform error returned when a JS script attempts to access an unauthorized `root`.
pub const UNAUTHORIZED_ROOT_ERR: &str = "Access denied: unauthorized workspace root";

fn resolve_target_root(
    default_root: &Path,
    allowed_roots: &[PathBuf],
    override_root: Option<&str>,
) -> Result<PathBuf> {
    let Some(raw) = override_root else {
        return Ok(default_root.to_path_buf());
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(default_root.to_path_buf());
    }
    let canon_req = Path::new(trimmed)
        .canonicalize()
        .map_err(|_| anyhow!("{UNAUTHORIZED_ROOT_ERR}"))?;
    if let Ok(canon_default) = default_root.canonicalize() {
        if canon_default == canon_req {
            return Ok(canon_req);
        }
    }
    for allowed in allowed_roots {
        if let Ok(canon_allowed) = allowed.canonicalize() {
            if canon_req == canon_allowed || canon_req.starts_with(&canon_allowed) {
                return Ok(canon_req);
            }
        }
    }
    anyhow::bail!("{UNAUTHORIZED_ROOT_ERR}")
}

fn format_numbered_lines(content: &str, start_line: usize) -> String {
    let base = start_line.max(1);
    let lines: Vec<&str> = content.lines().collect();
    let max_width = (base + lines.len().saturating_sub(1)).to_string().len();
    lines
        .into_iter()
        .enumerate()
        .map(|(i, line)| format!("{:>max_width$} | {}", base + i, line))
        .collect::<Vec<_>>()
        .join("\n")
}

async fn dispatch_smg_call(
    backend: &dyn SandboxBackend,
    default_root: &Path,
    allowed_roots: &[PathBuf],
    method: &str,
    payload_json: &str,
) -> Result<JsonValue> {
    let payload: JsonValue = serde_json::from_str(payload_json)?;
    match method {
        "search" => {
            let query = payload
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("smg.search(query, opts?): `query` deve ser string"))?;
            let opts: JsSearchOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let mut search_opts = SearchOptions {
                rerank: opts.rerank.unwrap_or(false),
                snippet_lines: match opts.snippet_lines {
                    Some(0) => None,
                    Some(n) => Some(n),
                    None => Some(5),
                },
                path: opts.path,
                ..SearchOptions::default()
            };
            if let Some(v) = opts.rerank_top {
                search_opts.rerank_top = v;
            }
            if let Some(v) = opts.content {
                search_opts.content = v;
            }
            if let Some(v) = opts.per_file {
                search_opts.per_file = v;
            }
            if let Some(v) = opts.limit {
                search_opts.limit = v;
            }
            if let Some(v) = opts.strict {
                search_opts.strict = v;
            }
            if let Some(v) = opts.snippet_terms {
                search_opts.snippet_terms = v;
            }

            let hits = backend.search(&root, query, search_opts).await?;
            let flat: Vec<FlatHit> = hits
                .into_iter()
                .map(|h| FlatHit {
                    path: h.path,
                    start: h.start_line,
                    end: h.end_line,
                    symbol: h.symbol,
                    kind: h.kind,
                    sig: h.signature,
                    score: h.score,
                    match_pct: h.match_pct,
                    snippet: h.snippet,
                    content: h.content,
                })
                .collect();
            Ok(serde_json::to_value(flat)?)
        }
        "regex" => {
            let pattern = payload
                .get("pattern")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("smg.regex(pattern, opts?): `pattern` deve ser string"))?;
            let opts: JsRegexOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let rx_opts = RegexOptions {
                path: opts.path,
                glob: opts.glob,
                case_insensitive: opts.case_insensitive.unwrap_or(false),
                limit: opts.limit.unwrap_or(20),
                ..RegexOptions::default()
            };
            let matches = backend.regex(&root, pattern, rx_opts).await?;
            let flat: Vec<FlatMatch> = matches
                .into_iter()
                .map(|m| FlatMatch {
                    path: m.path,
                    line: m.line,
                    col: m.column,
                    text: m.text,
                })
                .collect();
            Ok(serde_json::to_value(flat)?)
        }
        "files" => {
            let glob = payload
                .get("glob")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let opts: JsFilesOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let f_opts = FilesOptions {
                glob,
                path: opts.path,
                limit: opts.limit.unwrap_or(60),
            };
            let entries = backend.files(&root, f_opts).await?;
            let paths: Vec<String> = entries.into_iter().map(|e| e.path).collect();
            Ok(serde_json::to_value(paths)?)
        }
        "outline" => {
            let path = payload
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("smg.outline(path, opts?): `path` deve ser string"))?;
            let opts: JsRootOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let syms = backend.outline(&root, path).await?;
            let flat: Vec<FlatSym> = syms
                .into_iter()
                .map(|s| FlatSym {
                    path: Some(path.to_string()),
                    kind: s.kind,
                    name: s.name,
                    start: s.start_line,
                    end: s.end_line,
                    sig: s.signature,
                })
                .collect();
            Ok(serde_json::to_value(flat)?)
        }
        "read" => {
            let path = payload
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("smg.read(path, start, end): `path` deve ser string"))?;
            let start = payload
                .get("start")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow!("smg.read(path, start, end): `start` deve ser inteiro"))?
                as usize;
            let end = payload
                .get("end")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow!("smg.read(path, start, end): `end` deve ser inteiro"))?
                as usize;
            let opts: JsRootOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            const DEFAULT_READ_MAX_LINES: usize = 150;
            let capped_end = end.min(start.saturating_add(DEFAULT_READ_MAX_LINES - 1));
            let raw = backend.read(&root, path, start, capped_end).await?;
            let line_count = raw.lines().count();
            let actual_end = if line_count == 0 {
                start
            } else {
                start + line_count - 1
            };
            let truncated_note = if end > capped_end && line_count >= DEFAULT_READ_MAX_LINES {
                " (truncated to 150 lines; pass smaller range)"
            } else {
                ""
            };
            let header = format!("{path}:{start}-{actual_end}{truncated_note}");
            let rendered = if raw.is_empty() {
                format!("{header}\n(empty)")
            } else {
                let inferred = render::fence_lang_from_path(path);
                let lang = if inferred.is_empty() {
                    "text"
                } else {
                    inferred
                };
                format!(
                    "{header}\n{}",
                    render::fence_block(lang, &format_numbered_lines(&raw, start))
                )
            };
            Ok(JsonValue::String(rendered))
        }
        "read_symbol" => {
            let path = payload
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.readSymbol(path, symbol, opts?): `path` deve ser string")
                })?;
            let symbol = payload
                .get("symbol")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.readSymbol(path, symbol, opts?): `symbol` deve ser string")
                })?;
            let opts: JsReadSymbolOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let mut res = backend
                .read_symbol(&root, path, symbol, opts.start_line, opts.max_lines)
                .await?;
            res.content = format_numbered_lines(&res.content, res.start);
            Ok(serde_json::to_value(res)?)
        }
        "status" => {
            let opts: JsRootOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let st = backend.status(&root).await?;
            let size_mb = ((st.index_size_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0;
            let flat = FlatStatus {
                ready: st.ready,
                model: st.model,
                dims: st.dimensions,
                files: st.indexed_files,
                chunks: st.indexed_chunks,
                size_mb,
            };
            Ok(serde_json::to_value(flat)?)
        }
        "refs" => {
            let path = payload
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("smg.refs(path, symbol, opts?): `path` deve ser string"))?;
            let symbol = payload
                .get("symbol")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.refs(path, symbol, opts?): `symbol` deve ser string")
                })?;
            let opts: JsRefsOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let matches = backend
                .lsp_refs(&root, path, symbol, opts.limit.unwrap_or(25))
                .await?;
            let flat: Vec<FlatMatch> = matches
                .into_iter()
                .map(|m| FlatMatch {
                    path: m.path,
                    line: m.line,
                    col: m.column,
                    text: m.text,
                })
                .collect();
            Ok(serde_json::to_value(flat)?)
        }
        "def" => {
            let path = payload
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("smg.def(path, symbol, opts?): `path` deve ser string"))?;
            let symbol = payload
                .get("symbol")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("smg.def(path, symbol, opts?): `symbol` deve ser string"))?;
            let opts: JsRootOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let hits = backend.lsp_def(&root, path, symbol).await?;
            let flat: Vec<FlatHit> = hits
                .into_iter()
                .map(|h| FlatHit {
                    path: h.path,
                    start: h.start_line,
                    end: h.end_line,
                    symbol: h.symbol,
                    kind: h.kind,
                    sig: h.signature,
                    score: h.score,
                    match_pct: h.match_pct,
                    snippet: h.snippet,
                    content: None,
                })
                .collect();
            Ok(serde_json::to_value(flat)?)
        }
        "edit" => {
            let path = payload
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.edit(path, symbol, newBody, opts?): `path` deve ser string")
                })?;
            let symbol = payload
                .get("symbol")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.edit(path, symbol, newBody, opts?): `symbol` deve ser string")
                })?;
            let new_body = payload
                .get("newBody")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.edit(path, symbol, newBody, opts?): `newBody` deve ser string")
                })?;
            let opts: JsEditOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let res = backend
                .edit_symbol(&root, path, symbol, new_body, opts.start_line)
                .await?;
            Ok(serde_json::to_value(res)?)
        }
        "diag" => {
            let paths: Vec<String> = match payload.get("paths") {
                Some(JsonValue::String(s)) => vec![s.clone()],
                Some(JsonValue::Array(arr)) => arr
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect(),
                _ => anyhow::bail!("smg.diag(paths, opts?): `paths` deve ser string ou string[]"),
            };
            let opts: JsDiagOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let diag_opts = DiagOptions {
                severity: opts.severity,
                limit: opts.limit.unwrap_or(25),
            };
            let diags = backend.lsp_diag(&root, paths, diag_opts).await?;
            Ok(serde_json::to_value(diags)?)
        }
        "rename" => {
            let path = payload
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.rename(path, symbol, newName, opts?): `path` deve ser string")
                })?;
            let symbol = payload
                .get("symbol")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.rename(path, symbol, newName, opts?): `symbol` deve ser string")
                })?;
            let new_name = payload
                .get("newName")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.rename(path, symbol, newName, opts?): `newName` deve ser string")
                })?;
            let opts: JsRootOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let res = backend.lsp_rename(&root, path, symbol, new_name).await?;
            Ok(serde_json::to_value(res)?)
        }
        "hover" => {
            let path = payload
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("smg.hover(path, symbol, opts?): `path` deve ser string"))?;
            let symbol = payload
                .get("symbol")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.hover(path, symbol, opts?): `symbol` deve ser string")
                })?;
            let opts: JsRootOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let res = backend.lsp_hover(&root, path, symbol).await?;
            let lang = render::fence_lang_from_path(path);
            Ok(JsonValue::String(match res {
                Some(s) => {
                    if let Some((sig, doc)) = s.split_once("\n---\n") {
                        format!("{}\n{}", render::fence_block(lang, sig), doc)
                    } else if let Some(doc_only) = s.strip_prefix("DOC:") {
                        doc_only.to_string()
                    } else {
                        render::fence_block(lang, &s)
                    }
                }
                None => "(no hover info)".into(),
            }))
        }
        "repo_map" => {
            let opts: JsRepoMapOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let res = backend
                .repo_map(
                    &root,
                    RepoMapOptions {
                        scope: opts.scope,
                        max_tokens: opts.max_tokens,
                        max_sigs: opts.max_sigs,
                    },
                )
                .await?;
            let (head, rest) = res.text.split_once('\n').unwrap_or((&res.text, ""));
            let formatted = if rest.is_empty() {
                head.to_string()
            } else {
                format!("{head}\n{}", render::fence_block("text", rest))
            };
            Ok(JsonValue::String(formatted))
        }
        "verify" => {
            let opts: JsVerifyOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let res = backend
                .verify(
                    &root,
                    VerifyOptions {
                        command: None,
                        filter: opts.filter,
                    },
                )
                .await?;
            Ok(JsonValue::String(render::fence_block("text", &res.text)))
        }
        "patch" => {
            let path = payload
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.patch(path, oldText, newText, opts?): `path` deve ser string")
                })?;
            let old_text = payload
                .get("oldText")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.patch(path, oldText, newText, opts?): `oldText` deve ser string")
                })?;
            let new_text = payload
                .get("newText")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow!("smg.patch(path, oldText, newText, opts?): `newText` deve ser string")
                })?;
            let opts: JsPatchOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let patch_opts = PatchOptions {
                replace_all: opts.replace_all.unwrap_or(false),
            };
            let res = backend
                .patch(&root, path, old_text, new_text, patch_opts)
                .await?;
            Ok(serde_json::to_value(res)?)
        }
        "diff" => {
            let opts: JsDiffOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let diff_opts = GitDiffOptions {
                base: opts.base,
                staged: opts.staged.unwrap_or(false),
                path: opts.path,
                patch: opts.patch.unwrap_or(false),
                limit: opts.limit.unwrap_or(30),
            };
            let res = backend.git_diff(&root, diff_opts).await?;
            Ok(serde_json::to_value(res)?)
        }
        "recent" => {
            let opts: JsRecentOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let recent_opts = GitRecentOptions {
                limit: opts.limit.unwrap_or(10),
                path: opts.path,
                files: opts.files.unwrap_or(false),
            };
            let res = backend.git_recent(&root, recent_opts).await?;
            Ok(serde_json::to_value(res)?)
        }
        other => anyhow::bail!("Unknown method on smg.*: {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend;

    #[async_trait]
    impl SandboxBackend for MockBackend {
        async fn search(
            &self,
            _root: &Path,
            _query: &str,
            opts: SearchOptions,
        ) -> Result<Vec<SearchHit>> {
            Ok(vec![SearchHit {
                path: "src/read.rs".into(),
                start_line: 10,
                end_line: 25,
                symbol: Some("read_lines".into()),
                kind: Some("function".into()),
                signature: Some("pub fn read_lines(root: &Path)".into()),
                score: 0.912,
                match_pct: None,
                snippet: None,
                content: if opts.content {
                    Some("pub fn read_lines() {}".into())
                } else {
                    None
                },
            }])
        }

        async fn regex(
            &self,
            _root: &Path,
            pattern: &str,
            _opts: RegexOptions,
        ) -> Result<Vec<RegexMatch>> {
            Ok(vec![RegexMatch {
                path: "src/lib.rs".into(),
                line: 42,
                column: 5,
                text: format!("matched {pattern}"),
                before: Vec::new(),
                after: Vec::new(),
            }])
        }

        async fn files(&self, _root: &Path, _opts: FilesOptions) -> Result<Vec<FileEntry>> {
            Ok(vec![
                FileEntry {
                    path: "src/lib.rs".into(),
                    size_bytes: 100,
                    language: Some("rust".into()),
                },
                FileEntry {
                    path: "src/read.rs".into(),
                    size_bytes: 200,
                    language: Some("rust".into()),
                },
            ])
        }

        async fn outline(&self, _root: &Path, _path: &str) -> Result<Vec<SymbolOutline>> {
            Ok(vec![SymbolOutline {
                name: "read_lines".into(),
                kind: "function".into(),
                start_line: 10,
                end_line: 25,
                signature: Some("pub fn read_lines()".into()),
            }])
        }

        async fn read(
            &self,
            _root: &Path,
            _path: &str,
            _start: usize,
            _end: usize,
        ) -> Result<String> {
            Ok("fn a() {}\nfn b() {}".into())
        }

        async fn read_symbol(
            &self,
            _root: &Path,
            path: &str,
            symbol: &str,
            _start_line: Option<usize>,
            _max_lines: Option<usize>,
        ) -> Result<ReadSymbolResult> {
            Ok(ReadSymbolResult {
                path: path.into(),
                symbol: symbol.into(),
                kind: "function".into(),
                start: 10,
                end: 11,
                total_lines: 2,
                truncated: false,
                content: "fn a() {}\nfn b() {}".into(),
            })
        }

        async fn status(&self, _root: &Path) -> Result<IndexStatus> {
            Ok(IndexStatus {
                ready: true,
                model: "mxbai-xsmall".into(),
                dimensions: 384,
                indexed_files: 37,
                indexed_chunks: 468,
                index_size_bytes: 2_306_867,
            })
        }

        async fn lsp_refs(
            &self,
            _root: &Path,
            path: &str,
            symbol: &str,
            _limit: usize,
        ) -> Result<Vec<RegexMatch>> {
            Ok(vec![RegexMatch {
                path: path.into(),
                line: 15,
                column: 3,
                text: format!("call {symbol}()"),
                before: Vec::new(),
                after: Vec::new(),
            }])
        }

        async fn lsp_def(&self, _root: &Path, path: &str, symbol: &str) -> Result<Vec<SearchHit>> {
            Ok(vec![SearchHit {
                path: path.into(),
                start_line: 10,
                end_line: 20,
                symbol: Some(symbol.into()),
                kind: Some("function".into()),
                signature: Some(format!("pub fn {symbol}()")),
                score: 1.0,
                match_pct: None,
                snippet: None,
                content: None,
            }])
        }

        async fn edit_symbol(
            &self,
            _root: &Path,
            path: &str,
            symbol: &str,
            _new_body: &str,
            _start_line: Option<usize>,
        ) -> Result<LspEditResult> {
            Ok(LspEditResult {
                ok: true,
                path: path.into(),
                symbol: symbol.into(),
                lines_changed: 2,
                diff: "@@ -10,1 +10,2 @@
-old
+new"
                    .into(),
                syntax_errors_delta: 0,
            })
        }

        async fn lsp_diag(
            &self,
            _root: &Path,
            paths: Vec<String>,
            _opts: DiagOptions,
        ) -> Result<Vec<DiagnosticItem>> {
            if paths.iter().any(|p| p.contains("clean")) {
                return Ok(Vec::new());
            }
            Ok(vec![DiagnosticItem {
                path: paths
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "src/lib.rs".into()),
                line: 12,
                col: 5,
                severity: "error".into(),
                code: Some("E0308".into()),
                message: "mismatched types".into(),
            }])
        }

        async fn lsp_rename(
            &self,
            _root: &Path,
            path: &str,
            symbol: &str,
            new_name: &str,
        ) -> Result<LspRenameResult> {
            Ok(LspRenameResult {
                ok: true,
                symbol: symbol.into(),
                new_name: new_name.into(),
                files_changed: 2,
                edits: vec![
                    smgrep_core::RenameFileEdit {
                        path: path.into(),
                        count: 1,
                    },
                    smgrep_core::RenameFileEdit {
                        path: "src/caller.rs".into(),
                        count: 2,
                    },
                ],
            })
        }

        async fn lsp_hover(
            &self,
            _root: &Path,
            _path: &str,
            symbol: &str,
        ) -> Result<Option<String>> {
            Ok(Some(format!("fn {symbol}() -> bool")))
        }

        async fn repo_map(&self, _root: &Path, _opts: RepoMapOptions) -> Result<RepoMapResult> {
            Ok(RepoMapResult {
                total_files: 1,
                shown_files: 1,
                estimated_tokens: 12,
                items: Vec::new(),
                text: "# Repo Map (1 files)".into(),
            })
        }

        async fn verify(&self, _root: &Path, _opts: VerifyOptions) -> Result<VerifyResult> {
            Ok(VerifyResult {
                ok: true,
                steps: Vec::new(),
                text: "VERIFY PASS".into(),
            })
        }

        async fn patch(
            &self,
            _root: &Path,
            path: &str,
            _old_text: &str,
            _new_text: &str,
            _opts: PatchOptions,
        ) -> Result<PatchResult> {
            Ok(PatchResult {
                ok: true,
                path: path.into(),
                replacements: 1,
                lines_changed: 1,
                diff: "@@ -1,1 +1,1 @@\n-a\n+b".into(),
                syntax_errors_delta: 0,
            })
        }

        async fn git_diff(&self, _root: &Path, opts: GitDiffOptions) -> Result<GitDiffResult> {
            Ok(GitDiffResult {
                branch: "main".into(),
                clean: false,
                files: vec![smgrep_core::GitDiffFile {
                    path: "src/lib.rs".into(),
                    status: "M".into(),
                    added: 12,
                    deleted: 3,
                }],
                patch: if opts.patch {
                    Some("diff --git a/src/lib.rs b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new".into())
                } else {
                    None
                },
            })
        }

        async fn git_recent(
            &self,
            _root: &Path,
            opts: GitRecentOptions,
        ) -> Result<Vec<GitCommitEntry>> {
            Ok(vec![GitCommitEntry {
                hash: "a1b2c3d".into(),
                date: "2026-12-15".into(),
                author: "dev".into(),
                subject: "feat: git context".into(),
                files: if opts.files {
                    vec!["src/lib.rs".into()]
                } else {
                    Vec::new()
                },
            }])
        }
    }

    fn runner_with_config(cfg: SandboxConfig) -> SandboxRunner {
        SandboxRunner::new(Arc::new(MockBackend), PathBuf::from("/tmp/ws"), cfg)
    }

    #[tokio::test]
    async fn top_level_await_promise_all_and_flat_smg_contract() {
        let runner = runner_with_config(SandboxConfig::default());
        let out = runner
            .execute(
                r#"
                const [st, hits, rx, files, syms, code] = await Promise.all([
                    smg.status(),
                    smg.search("read"),
                    smg.regex("foo"),
                    smg.files(),
                    smg.outline("src/read.rs"),
                    smg.read("src/read.rs", 10, 11),
                ]);
                return { st, hits, rx, files, syms, code };
                "#,
            )
            .await
            .unwrap();

        assert!(out.contains(
            "## st\nready | model=mxbai-xsmall (384d) | files=37 | chunks=468 | index=2.2MB"
        ));
        assert!(out.contains("## hits (1)\nsrc/read.rs:10-25 [function read_lines] (0.912)"));
        assert!(out.contains("## rx (1)\nsrc/lib.rs (1 match)\n```rs\n42 | matched foo"));
        assert!(out.contains("## files (2)\n```text\nsrc/lib.rs\nsrc/read.rs"));
        assert!(
            out.contains("## syms (1)\nsrc/read.rs (1 symbol)\n```rs\n10-25 | pub fn read_lines()")
        );
        assert!(out.contains("## code\nsrc/read.rs:10-11\n```rs\n10 | fn a() {}\n11 | fn b() {}"));
        assert!(!out.contains("## logs"));
    }

    #[tokio::test]
    async fn sandbox_isolation_blocks_fs_net_process() {
        let runner = runner_with_config(SandboxConfig::default());
        let out = runner
            .execute(
                r#"
                return {
                    hasProcess: typeof process !== "undefined",
                    hasRequire: typeof require !== "undefined",
                    hasFetch: typeof fetch !== "undefined",
                    hasFs: typeof fs !== "undefined",
                };
                "#,
            )
            .await
            .unwrap();
        assert!(out.contains("hasProcess: false"));
        assert!(out.contains("hasRequire: false"));
        assert!(out.contains("hasFetch: false"));
        assert!(out.contains("hasFs: false"));
    }

    #[tokio::test]
    async fn sandbox_enforces_timeout_on_infinite_loop() {
        let cfg = SandboxConfig {
            timeout_ms: 200,
            ..SandboxConfig::default()
        };
        let runner = runner_with_config(cfg);
        let err = runner.execute("while (true) {}").await.unwrap_err();
        let msg = err.to_string().to_lowercase();
        assert!(
            msg.contains("timeout") || msg.contains("interrupted"),
            "unexpected error: {msg}"
        );
    }

    #[tokio::test]
    async fn sandbox_enforces_memory_limit() {
        let cfg = SandboxConfig {
            memory_limit_bytes: 4 * 1024 * 1024, // 4 MB
            ..SandboxConfig::default()
        };
        let runner = runner_with_config(cfg);
        let err = runner
            .execute("const a = []; for (let i = 0; i < 1e7; i++) a.push('x'.repeat(1024)); return a.length;")
            .await
            .unwrap_err();
        let msg = err.to_string().to_lowercase();
        assert!(msg.contains("memory"), "unexpected error: {msg}");
    }

    #[tokio::test]
    async fn smg_diag_rename_and_patch_render_compactly() {
        let runner = runner_with_config(SandboxConfig::default());

        let clean = runner
            .execute("return await smg.diag('src/clean.rs');")
            .await
            .unwrap();
        assert_eq!(clean, "ok (0 diagnostics)");

        let dirty = runner
            .execute("return await smg.diag('src/lib.rs');")
            .await
            .unwrap();
        assert_eq!(
            dirty,
            "```text\nsrc/lib.rs:12 [error] (E0308) mismatched types\n```"
        );

        let ren = runner
            .execute("return await smg.rename('src/lib.rs', 'old_fn', 'new_fn');")
            .await
            .unwrap();
        assert!(ren.contains("renamed old_fn -> new_fn (2 files)"));
        assert!(ren.contains("src/lib.rs (1 edits)"));
        assert!(ren.contains("src/caller.rs (2 edits)"));

        let patched = runner
            .execute("return await smg.patch('src/lib.rs', 'a', 'b');")
            .await
            .unwrap();
        assert!(patched.contains("patched src/lib.rs (1 replacements, 1 lines changed)"));
        assert!(patched.contains("```diff"));
    }

    #[tokio::test]
    async fn sandbox_blocks_root_escape_and_allows_explicit_allowed_root() {
        let dir_main = tempfile::TempDir::new().unwrap();
        let dir_extra = tempfile::TempDir::new().unwrap();
        let backend = Arc::new(MockBackend);

        // 1. Without allowed_roots: smg.read("etc/hostname", 1, 5, { root: "/" }) MUST fail
        let runner = SandboxRunner::new(
            backend.clone(),
            dir_main.path().to_path_buf(),
            SandboxConfig::default(),
        );
        let err = runner
            .execute(r#"return await smg.read("etc/hostname", 1, 5, { root: "/" });"#)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(UNAUTHORIZED_ROOT_ERR),
            "Expected unauthorized root error, got: {err}"
        );

        // 2. With explicit allowed_roots: permits only dir_extra, still blocks "/"
        let cfg = SandboxConfig {
            allowed_roots: vec![dir_extra.path().to_path_buf()],
            ..SandboxConfig::default()
        };
        let runner_multi = SandboxRunner::new(backend, dir_main.path().to_path_buf(), cfg);
        let ok = runner_multi
            .execute(&format!(
                r#"return await smg.read("lib.rs", 1, 2, {{ root: {} }});"#,
                serde_json::to_string(&dir_extra.path().to_string_lossy()).unwrap()
            ))
            .await
            .expect("explicit allowed_root should be permitted");
        assert!(ok.contains("1 |"));

        let err2 = runner_multi
            .execute(r#"return await smg.read("etc/hostname", 1, 5, { root: "/" });"#)
            .await
            .unwrap_err()
            .to_string();
        assert!(err2.contains(UNAUTHORIZED_ROOT_ERR));
    }

    #[tokio::test]
    async fn smg_defaults_read_cap_and_verify_filter() {
        struct CaptureBackend {
            seen: Mutex<Vec<SearchOptions>>,
            files_limits: Mutex<Vec<usize>>,
            refs_limits: Mutex<Vec<usize>>,
            diag_limits: Mutex<Vec<usize>>,
            read_ranges: Mutex<Vec<(usize, usize)>>,
            verify_opts: Mutex<Vec<VerifyOptions>>,
        }

        #[async_trait]
        impl SandboxBackend for CaptureBackend {
            async fn search(
                &self,
                _r: &Path,
                _q: &str,
                opts: SearchOptions,
            ) -> Result<Vec<SearchHit>> {
                self.seen.lock().unwrap().push(opts);
                Ok(Vec::new())
            }
            async fn regex(
                &self,
                _r: &Path,
                _p: &str,
                _o: RegexOptions,
            ) -> Result<Vec<RegexMatch>> {
                Ok(Vec::new())
            }
            async fn files(&self, _r: &Path, o: FilesOptions) -> Result<Vec<FileEntry>> {
                self.files_limits.lock().unwrap().push(o.limit);
                Ok(Vec::new())
            }
            async fn outline(&self, _r: &Path, _p: &str) -> Result<Vec<SymbolOutline>> {
                Ok(Vec::new())
            }
            async fn read(&self, _r: &Path, _p: &str, s: usize, e: usize) -> Result<String> {
                self.read_ranges.lock().unwrap().push((s, e));
                Ok((s..=e)
                    .map(|i| format!("line {i}"))
                    .collect::<Vec<_>>()
                    .join("\n"))
            }
            async fn read_symbol(
                &self,
                _r: &Path,
                p: &str,
                sym: &str,
                _sl: Option<usize>,
                _ml: Option<usize>,
            ) -> Result<ReadSymbolResult> {
                Ok(ReadSymbolResult {
                    path: p.into(),
                    symbol: sym.into(),
                    kind: "function".into(),
                    start: 1,
                    end: 1,
                    total_lines: 1,
                    truncated: false,
                    content: String::new(),
                })
            }
            async fn status(&self, _r: &Path) -> Result<IndexStatus> {
                Ok(IndexStatus {
                    ready: true,
                    model: "m".into(),
                    dimensions: 1,
                    indexed_files: 0,
                    indexed_chunks: 0,
                    index_size_bytes: 0,
                })
            }
            async fn lsp_refs(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                limit: usize,
            ) -> Result<Vec<RegexMatch>> {
                self.refs_limits.lock().unwrap().push(limit);
                Ok(Vec::new())
            }
            async fn lsp_def(&self, _r: &Path, _p: &str, _s: &str) -> Result<Vec<SearchHit>> {
                Ok(Vec::new())
            }
            async fn edit_symbol(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _b: &str,
                _sl: Option<usize>,
            ) -> Result<LspEditResult> {
                anyhow::bail!("unused")
            }
            async fn lsp_diag(
                &self,
                _r: &Path,
                _p: Vec<String>,
                opts: DiagOptions,
            ) -> Result<Vec<DiagnosticItem>> {
                self.diag_limits.lock().unwrap().push(opts.limit);
                Ok(Vec::new())
            }
            async fn lsp_rename(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _n: &str,
            ) -> Result<LspRenameResult> {
                anyhow::bail!("unused")
            }
            async fn lsp_hover(&self, _r: &Path, _p: &str, _s: &str) -> Result<Option<String>> {
                Ok(None)
            }
            async fn repo_map(&self, _r: &Path, _o: RepoMapOptions) -> Result<RepoMapResult> {
                anyhow::bail!("unused")
            }
            async fn verify(&self, _r: &Path, o: VerifyOptions) -> Result<VerifyResult> {
                self.verify_opts.lock().unwrap().push(o);
                Ok(VerifyResult {
                    ok: true,
                    steps: Vec::new(),
                    text: "[OK] filtered".into(),
                })
            }
            async fn patch(
                &self,
                _r: &Path,
                _p: &str,
                _o: &str,
                _n: &str,
                _po: PatchOptions,
            ) -> Result<PatchResult> {
                anyhow::bail!("unused")
            }
            async fn git_diff(&self, _r: &Path, _o: GitDiffOptions) -> Result<GitDiffResult> {
                anyhow::bail!("unused")
            }
            async fn git_recent(
                &self,
                _r: &Path,
                _o: GitRecentOptions,
            ) -> Result<Vec<GitCommitEntry>> {
                Ok(Vec::new())
            }
        }

        let backend = Arc::new(CaptureBackend {
            seen: Mutex::new(Vec::new()),
            files_limits: Mutex::new(Vec::new()),
            refs_limits: Mutex::new(Vec::new()),
            diag_limits: Mutex::new(Vec::new()),
            read_ranges: Mutex::new(Vec::new()),
            verify_opts: Mutex::new(Vec::new()),
        });
        let runner = SandboxRunner::new(
            backend.clone(),
            PathBuf::from("/tmp/ws"),
            SandboxConfig::default(),
        );

        runner
            .execute(r#"return await smg.search("q1");"#)
            .await
            .unwrap();
        runner
            .execute(r#"return await smg.search("q2", { snippetLines: 0, rerank: false });"#)
            .await
            .unwrap();
        runner
            .execute(r#"return await smg.search("q3", { snippetLines: 8, rerank: true });"#)
            .await
            .unwrap();

        {
            let seen = backend.seen.lock().unwrap();
            assert_eq!(seen.len(), 3);
            assert_eq!(seen[0].snippet_lines, Some(5));
            assert!(!seen[0].rerank);
            assert_eq!(seen[1].snippet_lines, None);
            assert!(!seen[1].rerank);
            assert_eq!(seen[2].snippet_lines, Some(8));
            assert!(seen[2].rerank);
        }

        runner
            .execute(r#"return await smg.files();"#)
            .await
            .unwrap();
        runner
            .execute(r#"return await smg.refs("src/a.rs", "foo");"#)
            .await
            .unwrap();
        runner
            .execute(r#"return await smg.diag("src/a.rs");"#)
            .await
            .unwrap();
        let big_read = runner
            .execute(r#"return await smg.read("src/a.rs", 1, 500);"#)
            .await
            .unwrap();
        runner
            .execute(r#"return await smg.verify({ filter: "tsc" });"#)
            .await
            .unwrap();

        assert_eq!(*backend.files_limits.lock().unwrap(), vec![60]);
        assert_eq!(*backend.refs_limits.lock().unwrap(), vec![25]);
        assert_eq!(*backend.diag_limits.lock().unwrap(), vec![25]);
        assert_eq!(*backend.read_ranges.lock().unwrap(), vec![(1, 150)]);
        assert!(big_read.contains("(truncated to 150 lines; pass smaller range)"));
        let vopts = backend.verify_opts.lock().unwrap();
        assert_eq!(vopts.len(), 1);
        assert_eq!(vopts[0].command, None);
        assert_eq!(vopts[0].filter.as_deref(), Some("tsc"));
    }
}
