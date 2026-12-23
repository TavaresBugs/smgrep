//! Embedded QuickJS runtime, OOM-guarded allocator, CPU watchdog, and `smg.*` host bridge.

use super::cascade::{
    apply_hover_enrichment, execute_bounded_read, execute_lookup, execute_outline_flat,
    execute_read_symbols, execute_status_flat, hits_to_flat, match_to_flat,
};
use super::{
    render, resolve_target_root, FlatHit, FlatMatch, JsDefOpts, JsDiagOpts, JsDiffOpts, JsEditOpts,
    JsFilesOpts, JsLookupOpts, JsPatchOpts, JsReadSymbolOpts, JsRecentOpts, JsRefsOpts,
    JsRegexOpts, JsRenameOpts, JsRepoMapOpts, JsRootOpts, JsSearchOpts, JsVerifyOpts,
    SandboxBackend, SandboxConfig,
};
use anyhow::{anyhow, Result};
use rquickjs::allocator::{Allocator, RustAllocator};
use rquickjs::prelude::Async;
use rquickjs::{AsyncContext, AsyncRuntime, CaughtError, Ctx, Function, Promise, Value};
use serde_json::Value as JsonValue;
use smgrep_core::{
    DiagOptions, FilesOptions, GitDiffOptions, GitRecentOptions, PatchOptions, RegexOptions,
    SearchOptions,
};
use smgrep_engine::repo_map::RepoMapOptions;
use smgrep_engine::verify::VerifyOptions;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub(super) struct JsCpuBudget {
    inner: Mutex<JsCpuState>,
}

struct JsCpuState {
    in_host_calls: usize,
    accumulated: Duration,
    js_resumed_at: Instant,
}

impl JsCpuBudget {
    pub(super) fn new() -> Self {
        Self {
            inner: Mutex::new(JsCpuState {
                in_host_calls: 0,
                accumulated: Duration::ZERO,
                js_resumed_at: Instant::now(),
            }),
        }
    }

    pub(super) fn enter_host_call(&self) {
        if let Ok(mut st) = self.inner.lock() {
            if st.in_host_calls == 0 {
                let delta = st.js_resumed_at.elapsed();
                st.accumulated += delta;
            }
            st.in_host_calls += 1;
        }
    }

    pub(super) fn exit_host_call(&self) {
        if let Ok(mut st) = self.inner.lock() {
            st.in_host_calls = st.in_host_calls.saturating_sub(1);
            if st.in_host_calls == 0 {
                st.js_resumed_at = Instant::now();
            }
        }
    }

    pub(super) fn js_elapsed(&self) -> Duration {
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
  lookup: (query, opts = {}) => __smg_invoke("lookup", { query, opts }),
  regex: (pattern, opts = {}) => __smg_invoke("regex", { pattern, opts }),
  files: (glob = null, opts = {}) => __smg_invoke("files", { glob, opts }),
  outline: (paths, opts = {}) => __smg_invoke("outline", { paths, opts }),
  read: (path, target, endOrOpts, opts = {}) => {
    if (Array.isArray(target)) {
      const o = endOrOpts && typeof endOrOpts === "object" ? endOrOpts : opts;
      return Promise.all(
        target.map((sym) => __smg_invoke("read_symbol", { path, symbol: sym, opts: o }))
      );
    }
    if (typeof target === "string") {
      const o = endOrOpts && typeof endOrOpts === "object" ? endOrOpts : opts;
      return __smg_invoke("read_symbol", { path, symbol: target, opts: o });
    }
    if (target === undefined || target === null || typeof target === "object") {
      const o = target && typeof target === "object" ? target : opts;
      return __smg_invoke("read", { path, start: 1, end: 150, opts: o });
    }
    if (endOrOpts === undefined || endOrOpts === null || typeof endOrOpts === "object") {
      const o = endOrOpts && typeof endOrOpts === "object" ? endOrOpts : opts;
      return __smg_invoke("read", { path, start: target, end: target + 149, opts: o });
    }
    return __smg_invoke("read", { path, start: target, end: endOrOpts, opts });
  },
  readSymbol: (path, symbol, opts = {}) => __smg_invoke("read_symbol", { path, symbol, opts }),
  read_symbol: (path, symbol, opts = {}) => __smg_invoke("read_symbol", { path, symbol, opts }),
  status: (opts = {}) => __smg_invoke("status", { opts }),
  refs: (path, symbol, opts = {}) => __smg_invoke("refs", { path, symbol, opts }),
  def: (path, symbol, opts = {}) => __smg_invoke("def", { path, symbol, opts }),
  edit: (path, target, bodyOrOpts, opts = {}) => {
    if (target && typeof target === "object") {
      const o = bodyOrOpts && typeof bodyOrOpts === "object" ? bodyOrOpts : opts;
      return __smg_invoke("patch", {
        path,
        oldText: target.oldText,
        newText: target.newText,
        opts: { replaceAll: target.replaceAll, ...o },
      });
    }
    if (opts && opts.literal) {
      return __smg_invoke("patch", { path, oldText: target, newText: bodyOrOpts, opts });
    }
    return __smg_invoke("edit", { path, symbol: target, newBody: bodyOrOpts, opts });
  },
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

/// Hard heap limiter for QuickJS with a tiny emergency grace budget after OOM.
///
/// In QuickJS-ng (`rquickjs 0.9`), hitting `JS_SetMemoryLimit` inside an `async`
/// closure can trigger recursive `JS_ThrowOutOfMemory` inside `build_backtrace`,
/// freeing `rt->current_exception` while `build_backtrace` still holds it (UAF).
/// Allowing small (`<= 16 KB`) allocations up to `limit + 256 KB` once `oom_flag`
/// trips lets QuickJS build the exception/backtrace safely while the interrupt
/// handler and post-eval check immediately abort execution.
struct SandboxAllocator {
    used: usize,
    limit: usize,
    grace_ceiling: usize,
    oom_flag: Arc<AtomicBool>,
}

impl SandboxAllocator {
    const OOM_GRACE_BYTES: usize = 256 * 1024;
    const OOM_SINGLE_ALLOC_CAP: usize = 16 * 1024;

    fn new(limit: usize, oom_flag: Arc<AtomicBool>) -> Self {
        Self {
            used: 0,
            limit,
            grace_ceiling: limit.saturating_add(Self::OOM_GRACE_BYTES),
            oom_flag,
        }
    }

    fn budget_allows(&self, delta: usize) -> bool {
        if delta == 0 {
            return true;
        }
        if !self.oom_flag.load(Ordering::Acquire) {
            if self.used.saturating_add(delta) > self.limit {
                self.oom_flag.store(true, Ordering::Release);
                return false;
            }
            return true;
        }
        delta <= Self::OOM_SINGLE_ALLOC_CAP && self.used.saturating_add(delta) <= self.grace_ceiling
    }
}

unsafe impl Allocator for SandboxAllocator {
    fn alloc(&mut self, size: usize) -> *mut u8 {
        if !self.budget_allows(size) {
            return std::ptr::null_mut();
        }
        let ptr = RustAllocator.alloc(size);
        if !ptr.is_null() {
            let actual = unsafe { RustAllocator::usable_size(ptr) };
            self.used = self.used.saturating_add(actual);
        }
        ptr
    }

    fn calloc(&mut self, count: usize, size: usize) -> *mut u8 {
        let Some(total) = count.checked_mul(size) else {
            return std::ptr::null_mut();
        };
        if total == 0 || !self.budget_allows(total) {
            return std::ptr::null_mut();
        }
        let ptr = RustAllocator.calloc(count, size);
        if !ptr.is_null() {
            let actual = unsafe { RustAllocator::usable_size(ptr) };
            self.used = self.used.saturating_add(actual);
        }
        ptr
    }

    unsafe fn dealloc(&mut self, ptr: *mut u8) {
        if ptr.is_null() {
            return;
        }
        let size = RustAllocator::usable_size(ptr);
        self.used = self.used.saturating_sub(size);
        RustAllocator.dealloc(ptr);
    }

    unsafe fn realloc(&mut self, ptr: *mut u8, new_size: usize) -> *mut u8 {
        if ptr.is_null() {
            return self.alloc(new_size);
        }
        if new_size == 0 {
            self.dealloc(ptr);
            return std::ptr::null_mut();
        }
        let old_size = RustAllocator::usable_size(ptr);
        let needed = new_size.saturating_sub(old_size);
        if !self.budget_allows(needed) {
            return std::ptr::null_mut();
        }
        let new_ptr = RustAllocator.realloc(ptr, new_size);
        if !new_ptr.is_null() {
            let actual_new = RustAllocator::usable_size(new_ptr);
            self.used = self
                .used
                .saturating_sub(old_size)
                .saturating_add(actual_new);
        }
        new_ptr
    }

    unsafe fn usable_size(ptr: *mut u8) -> usize {
        RustAllocator::usable_size(ptr)
    }
}

pub(super) async fn execute_in_quickjs(
    backend: Arc<dyn SandboxBackend>,
    default_root: PathBuf,
    config: SandboxConfig,
    code: String,
) -> Result<String> {
    let start_instant = Instant::now();
    let cpu_limit = Duration::from_millis(config.timeout_ms);
    let cpu_budget = Arc::new(JsCpuBudget::new());
    let cpu_for_interrupt = Arc::clone(&cpu_budget);
    let oom_flag = Arc::new(AtomicBool::new(false));
    let oom_for_interrupt = Arc::clone(&oom_flag);

    // Dynamic wall-clock (ms relative to start_instant):
    // starts at default_wall_timeout_ms (or >= timeout_ms) and auto-expands to lsp_wall_timeout_ms (60 s)
    // for smg.refs/def/edit/diag/rename.
    let initial_wall_ms = config.default_wall_timeout_ms.max(config.timeout_ms);
    let wall_deadline_ms = Arc::new(AtomicU64::new(initial_wall_ms));
    let wall_for_calls = Arc::clone(&wall_deadline_ms);
    let lsp_window_ms = config.lsp_wall_timeout_ms;

    let rt = AsyncRuntime::new_with_alloc(SandboxAllocator::new(
        config.memory_limit_bytes,
        Arc::clone(&oom_flag),
    ))
    .map_err(|e| anyhow!("Failed to create QuickJS runtime: {e}"))?;
    rt.set_max_stack_size(1024 * 1024).await;
    rt.set_interrupt_handler(Some(Box::new(move || {
        oom_for_interrupt.load(Ordering::Acquire) || cpu_for_interrupt.js_elapsed() >= cpu_limit
    })))
    .await;

    let ctx = AsyncContext::full(&rt)
        .await
        .map_err(|e| anyhow!("Failed to create QuickJS context: {e}"))?;

    let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let logs_for_js = Arc::clone(&logs);
    let logs_for_calls = Arc::clone(&logs);
    let cpu_for_calls = Arc::clone(&cpu_budget);
    let user_code = code;

    let eval_future = ctx.async_with(async |ctx| {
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
        let read_only = config.read_only;
        let allow_verify = config.allow_verify;
        let allowed_methods_outer = config.allowed_methods.clone();
        let call_fn = Function::new(
            ctx.clone(),
            Async(move |method: String, payload_json: String| {
                let backend = Arc::clone(&backend);
                let default_root = default_root.clone();
                let allowed_roots = allowed_roots_outer.clone();
                let allowed_methods = allowed_methods_outer.clone();
                let cpu_tracker = Arc::clone(&cpu_for_calls);
                let wall_tracker = Arc::clone(&wall_for_calls);
                let call_logs = Arc::clone(&logs_for_calls);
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
                    let res = dispatch_smg_call(
                        backend.as_ref(),
                        &default_root,
                        &allowed_roots,
                        read_only,
                        allow_verify,
                        allowed_methods.as_deref(),
                        &method,
                        &payload_json,
                        &call_logs,
                    )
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
        res = eval_future => {
            if oom_flag.load(Ordering::Acquire) {
                anyhow::bail!(
                    "QuickJS sandbox memory limit ({} MB) exceeded.",
                    config.memory_limit_bytes.div_ceil(1024 * 1024)
                );
            }
            match res {
                Ok(Ok(val)) => val,
                Ok(Err(err)) => {
                    if cpu_budget.js_elapsed() >= cpu_limit {
                        anyhow::bail!(
                            "JS CPU timeout ({} ms) exceeded in QuickJS sandbox.",
                            config.timeout_ms
                        );
                    }
                    return Err(err);
                }
                Err(job_err) => {
                    if cpu_budget.js_elapsed() >= cpu_limit {
                        anyhow::bail!(
                            "JS CPU timeout ({} ms) exceeded in QuickJS sandbox.",
                            config.timeout_ms
                        );
                    }
                    let err = ctx
                        .with(|ctx| match job_err.into_value(&ctx) {
                            Ok(val) => format_js_error(&ctx, ctx.throw(val)),
                            Err(e) => format_js_error(&ctx, e),
                        })
                        .await;
                    return Err(err);
                }
            }
        }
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

fn req_str<'a>(payload: &'a JsonValue, sig: &str, field: &str) -> Result<&'a str> {
    payload
        .get(field)
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("{sig}: `{field}` must be a string"))
}

fn req_usize(payload: &JsonValue, sig: &str, field: &str) -> Result<usize> {
    payload
        .get(field)
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .ok_or_else(|| anyhow!("{sig}: `{field}` must be an integer"))
}

fn push_truncation_warn(logs: &Mutex<Vec<String>>, msg: String) {
    if let Ok(mut buf) = logs.lock() {
        if buf.len() < 200 {
            buf.push(msg);
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn dispatch_smg_call(
    backend: &dyn SandboxBackend,
    default_root: &Path,
    allowed_roots: &[PathBuf],
    read_only: bool,
    allow_verify: bool,
    allowed_methods: Option<&[&'static str]>,
    method: &str,
    payload_json: &str,
    logs: &Mutex<Vec<String>>,
) -> Result<JsonValue> {
    if let Some(allowed) = allowed_methods {
        if !allowed.contains(&method) {
            anyhow::bail!(
                "Method 'smg.{method}' is not allowed in this MCP toolset. Use `cli` for search/regex/files/outline/symbol/status."
            );
        }
    }
    if read_only && matches!(method, "edit" | "patch" | "rename") {
        let display_op = if method == "patch" { "edit" } else { method };
        anyhow::bail!("Write operation 'smg.{display_op}' is disabled in --read-only MCP mode.");
    }
    if !allow_verify && method == "verify" {
        anyhow::bail!("Verification 'smg.verify' is disabled in --no-verify MCP mode.");
    }
    let payload: JsonValue = serde_json::from_str(payload_json)?;
    match method {
        "search" => {
            let query = req_str(&payload, "smg.search(query, opts?)", "query")?;
            let opts: JsSearchOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let mut search_opts = SearchOptions {
                rerank: opts
                    .rerank
                    .unwrap_or_else(smgrep_engine::reranker::is_rerank_env_enabled),
                snippet_lines: if opts.content.unwrap_or(false) {
                    None
                } else {
                    opts.snippet_lines.filter(|&n| n > 0)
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
            Ok(serde_json::to_value(hits_to_flat(hits))?)
        }
        "lookup" => {
            let query = req_str(&payload, "smg.lookup(query, opts?)", "query")?;
            let opts: JsLookupOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let flat = execute_lookup(backend, &root, query, opts).await?;
            Ok(serde_json::to_value(flat)?)
        }
        "regex" => {
            let pattern = req_str(&payload, "smg.regex(pattern, opts?)", "pattern")?;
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
            let flat: Vec<FlatMatch> = matches.into_iter().map(match_to_flat).collect();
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
            let target_val = payload.get("paths").or_else(|| payload.get("path"));
            let paths: Vec<String> = match target_val {
                Some(JsonValue::String(s)) => vec![s.trim().to_string()],
                Some(JsonValue::Array(arr)) => {
                    let mut uniq = Vec::new();
                    for item in arr {
                        if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                            if !uniq.iter().any(|u| u == s) {
                                uniq.push(s.to_string());
                            }
                        }
                    }
                    uniq
                }
                _ => {
                    anyhow::bail!("smg.outline(paths, opts?): `paths` must be a string or string[]")
                }
            };
            if paths.is_empty() || paths.iter().any(|p| p.is_empty()) {
                anyhow::bail!("smg.outline(paths, opts?): `paths` cannot be empty");
            }
            let opts: JsRootOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            if paths.len() > 25 {
                push_truncation_warn(
                    logs,
                    format!(
                        "warn: smg.outline processed first 25 of {} paths ({} skipped)",
                        paths.len(),
                        paths.len() - 25
                    ),
                );
            }
            let flat = execute_outline_flat(backend, &root, &paths).await?;
            Ok(serde_json::to_value(flat)?)
        }
        "read" => {
            const SIG: &str = "smg.read(path, start, end)";
            let path = req_str(&payload, SIG, "path")?;
            let start = req_usize(&payload, SIG, "start")?;
            let end = req_usize(&payload, SIG, "end")?;
            let opts: JsRootOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let rendered = execute_bounded_read(backend, &root, path, start, end).await?;
            Ok(JsonValue::String(rendered))
        }
        "read_symbol" => {
            const SIG: &str = "smg.readSymbol(path, symbol, opts?)";
            let path = req_str(&payload, SIG, "path")?;
            let symbol = req_str(&payload, SIG, "symbol")?;
            let opts: JsReadSymbolOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let mut results = execute_read_symbols(
                backend,
                &root,
                path,
                &[symbol.to_string()],
                opts.start_line,
                opts.max_lines,
            )
            .await?;
            Ok(serde_json::to_value(results.remove(0))?)
        }
        "status" => {
            let opts: JsRootOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let flat = execute_status_flat(backend, &root).await?;
            Ok(serde_json::to_value(flat)?)
        }
        "refs" => {
            const SIG: &str = "smg.refs(path, symbol, opts?)";
            let path = req_str(&payload, SIG, "path")?;
            let symbol = req_str(&payload, SIG, "symbol")?;
            let opts: JsRefsOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let req_limit = opts.limit.unwrap_or(25);
            let eff_limit = if req_limit == 0 { 50 } else { req_limit };
            let matches = backend.lsp_refs(&root, path, symbol, req_limit).await?;
            if matches.len() >= eff_limit {
                push_truncation_warn(
                    logs,
                    format!(
                        "warn: smg.refs reached limit {eff_limit} for {path}:{symbol} (more references may exist; pass a higher {{ limit }})"
                    ),
                );
            }
            let flat: Vec<FlatMatch> = matches.into_iter().map(match_to_flat).collect();
            Ok(serde_json::to_value(flat)?)
        }
        "def" => {
            const SIG: &str = "smg.def(path, symbol, opts?)";
            let path = req_str(&payload, SIG, "path")?;
            let symbol = req_str(&payload, SIG, "symbol")?;
            let opts: JsDefOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let wants_hover = opts.hover.unwrap_or(true);
            let (hits_res, hover_res) = if wants_hover {
                tokio::join!(
                    backend.lsp_def(&root, path, symbol),
                    backend.lsp_hover(&root, path, symbol)
                )
            } else {
                (backend.lsp_def(&root, path, symbol).await, Ok(None))
            };
            let hits = hits_res?;
            let mut flat: Vec<FlatHit> = hits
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
            if let (Ok(Some(hover_raw)), Some(first)) = (hover_res, flat.first_mut()) {
                apply_hover_enrichment(first, &hover_raw);
            }
            Ok(serde_json::to_value(flat)?)
        }
        "edit" => {
            const SIG: &str = "smg.edit(path, symbol, newBody, opts?)";
            let path = req_str(&payload, SIG, "path")?;
            let symbol = req_str(&payload, SIG, "symbol")?;
            let new_body = req_str(&payload, SIG, "newBody")?;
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
                _ => anyhow::bail!("smg.diag(paths, opts?): `paths` must be a string or string[]"),
            };
            let opts: JsDiagOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            if paths.len() > 25 {
                push_truncation_warn(
                    logs,
                    format!(
                        "warn: smg.diag processed first 25 of {} paths ({} skipped)",
                        paths.len(),
                        paths.len() - 25
                    ),
                );
            }
            let req_limit = opts.limit.unwrap_or(25);
            let eff_limit = if req_limit == 0 { 50 } else { req_limit };
            let diag_opts = DiagOptions {
                severity: opts.severity,
                limit: req_limit,
            };
            let diags = backend.lsp_diag(&root, paths, diag_opts).await?;
            if diags.len() >= eff_limit {
                push_truncation_warn(
                    logs,
                    format!(
                        "warn: smg.diag reached limit {eff_limit} (more diagnostics may exist; pass a higher {{ limit }})"
                    ),
                );
            }
            Ok(serde_json::to_value(diags)?)
        }
        "rename" => {
            const SIG: &str = "smg.rename(path, symbol, newName, opts?)";
            let path = req_str(&payload, SIG, "path")?;
            let symbol = req_str(&payload, SIG, "symbol")?;
            let new_name = req_str(&payload, SIG, "newName")?;
            let opts: JsRenameOpts = payload
                .get("opts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let line = opts.line.or(opts.start_line);
            if line == Some(0) {
                anyhow::bail!(
                    "line must be >= 1 in smg.rename(path, symbol, newName, {{ line }})."
                );
            }
            let root = resolve_target_root(default_root, allowed_roots, opts.root.as_deref())?;
            let res = backend
                .lsp_rename(&root, path, symbol, new_name, line)
                .await?;
            Ok(serde_json::to_value(res)?)
        }
        "hover" => {
            const SIG: &str = "smg.hover(path, symbol, opts?)";
            let path = req_str(&payload, SIG, "path")?;
            let symbol = req_str(&payload, SIG, "symbol")?;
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
            const SIG: &str = "smg.patch(path, oldText, newText, opts?)";
            let path = req_str(&payload, SIG, "path")?;
            let old_text = req_str(&payload, SIG, "oldText")?;
            let new_text = req_str(&payload, SIG, "newText")?;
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
