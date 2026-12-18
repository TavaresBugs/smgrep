//! Embedded QuickJS (`rquickjs`) sandbox for SMGrep Code Mode MCP.
//!
//! Exposes solely the flat `smg.*` namespace scoped to the workspace with strict
//! memory (`32 MB`) and CPU timeout (`15 s`) limits, zero `fs`/`net`/`process` access,
//! and compact auto-rendered text output capped at `24 KB`.

pub mod cli;
pub mod render;

pub use cli::DirectCliOpts;

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use rquickjs::allocator::{Allocator, RustAllocator};
use rquickjs::prelude::Async;
use rquickjs::{
    async_with, AsyncContext, AsyncRuntime, CaughtError, Ctx, Function, Promise, Value,
};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use smgrep_core::{
    DiagOptions, DiagnosticItem, FileEntry, FilesOptions, GitCommitEntry, GitDiffOptions,
    GitDiffResult, GitRecentOptions, IndexStatus, LspEditResult, LspRenameResult, PatchOptions,
    PatchResult, PathFilter, ReadSymbolResult, RegexContextLine, RegexMatch, RegexOptions,
    SearchHit, SearchMode, SearchOptions, SymbolOutline, DEFAULT_MAX_OUTPUT_BYTES,
};
use smgrep_engine::repo_map::{RepoMapOptions, RepoMapResult};
use smgrep_engine::verify::{VerifyOptions, VerifyResult};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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
    /// Disables write operations (`smg.patch`, `smg.edit`, `smg.rename`) inside QuickJS.
    pub read_only: bool,
    /// Allows `smg.verify` inside QuickJS (still gated by workspace trust in the engine).
    pub allow_verify: bool,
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
            read_only: false,
            allow_verify: true,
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
        line: Option<usize>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    symbol: Option<String>,
    #[serde(
        default,
        rename = "symbolKind",
        skip_serializing_if = "Option::is_none"
    )]
    symbol_kind: Option<String>,
    #[serde(
        default,
        rename = "symbolRange",
        skip_serializing_if = "Option::is_none"
    )]
    symbol_range: Option<[usize; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    before: Vec<RegexContextLine>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    after: Vec<RegexContextLine>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FlatSym {
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<String>,
    kind: String,
    name: String,
    start: usize,
    end: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    sig: Option<String>,
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct FlatStatus {
    ready: bool,
    model: String,
    dims: usize,
    files: usize,
    chunks: usize,
    size_mb: f64,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    stale_files: usize,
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
struct JsLookupOpts {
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
struct JsRenameOpts {
    line: Option<usize>,
    start_line: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsDefOpts {
    hover: Option<bool>,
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

/// Direct options for declarative MCP `search` (skips QuickJS VM overhead).
#[derive(Debug, Clone, Default)]
pub struct DirectSearchOpts {
    pub query: String,
    pub root: Option<String>,
    pub path: Option<PathFilter>,
    pub mode: SearchMode,
    pub limit: Option<usize>,
    pub content: bool,
    pub snippet_lines: Option<usize>,
    pub strict: bool,
    pub lookup: bool,
    pub inline_max_lines: Option<usize>,
}

/// Direct options for declarative MCP `grep` (skips QuickJS VM overhead).
#[derive(Debug, Clone, Default)]
pub struct DirectGrepOpts {
    pub pattern: Option<String>,
    pub root: Option<String>,
    pub path: Option<String>,
    pub paths: Vec<String>,
    pub glob: Option<String>,
    pub fixed: bool,
    pub case_insensitive: bool,
    pub word: bool,
    pub files_only: bool,
    pub context: Option<usize>,
    pub limit: Option<usize>,
    pub inline_max_lines: Option<usize>,
}

const DEFAULT_SMART_INLINE_MAX_LINES: usize = 150;
const SMART_INLINE_BROAD_SWEEP_MAX_LINES: usize = 40;
const SMART_INLINE_FOCUSED_MAX_SYMBOLS: usize = 4;
const SMART_INLINE_MAX_CANDIDATES: usize = 8;
const SMART_INLINE_BUDGET_SAFETY_MARGIN: usize = 256;

fn merged_grep_paths(path: Option<&str>, paths: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for raw in path.into_iter().chain(paths.iter().map(String::as_str)) {
        for part in raw.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() || trimmed == "." {
                continue;
            }
            if !out.iter().any(|existing| existing == trimmed) {
                out.push(trimmed.to_string());
            }
        }
    }
    out
}

/// Executor de scripts JavaScript isolados no QuickJS com namespace `smg.*`.
pub struct SandboxRunner {
    pub(crate) backend: Arc<dyn SandboxBackend>,
    pub(crate) default_root: PathBuf,
    pub(crate) config: SandboxConfig,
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

    pub fn is_read_only(&self) -> bool {
        self.config.read_only
    }

    /// Executes a closed batch of read-only `smgrep` CLI subcommands against the warm daemon.
    pub async fn cli_direct(&self, opts: DirectCliOpts) -> Result<String> {
        cli::run_cli_batch(self, opts).await
    }

    /// Executes declarative semantic/hybrid/lexical search directly via backend without spawning QuickJS.
    pub async fn search_direct(&self, opts: DirectSearchOpts) -> Result<String> {
        self.search_direct_with_budget(opts, self.config.max_output_bytes)
            .await
    }

    pub(crate) async fn search_direct_with_budget(
        &self,
        opts: DirectSearchOpts,
        max_output_bytes: usize,
    ) -> Result<String> {
        let trimmed = opts.query.trim();
        if trimmed.is_empty() {
            anyhow::bail!("search: `query` cannot be empty");
        }
        let root = resolve_target_root(
            &self.default_root,
            &self.config.allowed_roots,
            opts.root.as_deref(),
        )?;

        if opts.lookup {
            let flat = execute_lookup(
                self.backend.as_ref(),
                &root,
                trimmed,
                JsLookupOpts {
                    limit: opts.limit,
                    path: opts.path,
                    root: None,
                },
            )
            .await?;
            let val = serde_json::to_value(flat)?;
            return Ok(render::render_compact_output(&val, &[], max_output_bytes));
        }

        let search_opts = SearchOptions {
            path: opts.path.clone(),
            mode: opts.mode,
            content: opts.content,
            snippet_lines: match opts.snippet_lines {
                Some(0) => None,
                Some(n) => Some(n),
                None => (!opts.content).then_some(5),
            },
            strict: opts.strict,
            limit: opts.limit.unwrap_or(8).clamp(1, 50),
            ..SearchOptions::default()
        };

        let inline_max = opts
            .inline_max_lines
            .unwrap_or(DEFAULT_SMART_INLINE_MAX_LINES);
        let val = match self.backend.search(&root, trimmed, search_opts).await {
            Ok(mut hits) => {
                if !opts.content && inline_max > 0 {
                    self.promote_short_search_hits(&root, &mut hits, inline_max, max_output_bytes)
                        .await;
                }
                serde_json::to_value(hits_to_flat(hits))?
            }
            Err(err)
                if opts.mode == SearchMode::Hybrid && !opts.strict && is_unindexed_error(&err) =>
            {
                let flat = execute_lookup(
                    self.backend.as_ref(),
                    &root,
                    trimmed,
                    JsLookupOpts {
                        limit: opts.limit,
                        path: opts.path,
                        root: None,
                    },
                )
                .await?;
                serde_json::to_value(flat)?
            }
            Err(err) => return Err(err),
        };
        Ok(render::render_compact_output(&val, &[], max_output_bytes))
    }

    /// Executes filtered `grep-searcher` regex/literal search (or filtered file listing when `pattern` is omitted)
    /// directly via backend without spawning QuickJS.
    pub async fn grep_direct(&self, opts: DirectGrepOpts) -> Result<String> {
        self.grep_direct_with_budget(opts, self.config.max_output_bytes)
            .await
    }

    pub(crate) async fn grep_direct_with_budget(
        &self,
        opts: DirectGrepOpts,
        max_output_bytes: usize,
    ) -> Result<String> {
        let root = resolve_target_root(
            &self.default_root,
            &self.config.allowed_roots,
            opts.root.as_deref(),
        )?;
        let pattern = opts
            .pattern
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let merged_paths = merged_grep_paths(opts.path.as_deref(), &opts.paths);
        let (rx_path, rx_paths) = match merged_paths.len() {
            0 => (None, Vec::new()),
            1 => (Some(merged_paths[0].clone()), Vec::new()),
            _ => (None, merged_paths),
        };

        let val = if let Some(pat) = pattern {
            let ctx = opts.context.unwrap_or(0).min(5);
            let rx_opts = RegexOptions {
                path: rx_path,
                paths: rx_paths,
                glob: opts.glob.clone(),
                case_insensitive: opts.case_insensitive,
                word_regexp: opts.word,
                fixed_strings: opts.fixed,
                files_with_matches: opts.files_only,
                before_context: ctx,
                after_context: ctx,
                limit: opts.limit.unwrap_or(20).clamp(1, 200),
            };
            let mut matches = self.backend.regex(&root, pat, rx_opts).await?;
            if opts.files_only {
                let paths: Vec<String> = matches.into_iter().map(|m| m.path).collect();
                serde_json::to_value(paths)?
            } else if matches.is_empty() {
                if let Some(hint_output) = self
                    .regex_zero_hit_fallback(&root, pat, &opts, max_output_bytes)
                    .await
                {
                    return Ok(hint_output);
                }
                serde_json::to_value(Vec::<FlatMatch>::new())?
            } else {
                let inline_max = opts
                    .inline_max_lines
                    .unwrap_or(DEFAULT_SMART_INLINE_MAX_LINES);
                if ctx == 0 && inline_max >= 2 {
                    self.inline_short_regex_symbols(
                        &root,
                        &mut matches,
                        inline_max,
                        max_output_bytes,
                    )
                    .await;
                }
                let flat: Vec<FlatMatch> = matches.into_iter().map(match_to_flat).collect();
                serde_json::to_value(flat)?
            }
        } else {
            let entries = self
                .backend
                .files(
                    &root,
                    FilesOptions {
                        glob: opts.glob,
                        path: rx_path.or_else(|| rx_paths.into_iter().next()),
                        limit: opts.limit.unwrap_or(60).clamp(1, 200),
                    },
                )
                .await?;
            let paths: Vec<String> = entries.into_iter().map(|e| e.path).collect();
            serde_json::to_value(paths)?
        };
        Ok(render::render_compact_output(&val, &[], max_output_bytes))
    }

    /// Executa `code` em um contexto QuickJS isolado (em thread dedicada `Send`-safe para
    /// nunca bloquear workers Tokio em loops infinitos) e retorna texto compacto pronto para o MCP.
    pub async fn execute(&self, code: &str) -> Result<String> {
        self.execute_with_root(code, None).await
    }

    /// Executes `code` in QuickJS with an optional default workspace `root` override for calls omitting `{ root }`.
    pub async fn execute_with_root(&self, code: &str, root: Option<&str>) -> Result<String> {
        let backend = Arc::clone(&self.backend);
        let default_root =
            resolve_target_root(&self.default_root, &self.config.allowed_roots, root)?;
        let mut config = self.config.clone();
        if default_root != self.default_root
            && !config.allowed_roots.iter().any(|r| r == &self.default_root)
        {
            config.allowed_roots.push(self.default_root.clone());
        }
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
        let read_only = config.read_only;
        let allow_verify = config.allow_verify;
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
                    let res = dispatch_smg_call(
                        backend.as_ref(),
                        &default_root,
                        &allowed_roots,
                        read_only,
                        allow_verify,
                        &method,
                        &payload_json,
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
        res = eval_future => match res {
            Ok(val) => {
                if oom_flag.load(Ordering::Acquire) {
                    anyhow::bail!(
                        "QuickJS sandbox memory limit ({} MB) exceeded.",
                        config.memory_limit_bytes.div_ceil(1024 * 1024)
                    );
                }
                val
            }
            Err(err) => {
                if oom_flag.load(Ordering::Acquire) {
                    anyhow::bail!(
                        "QuickJS sandbox memory limit ({} MB) exceeded.",
                        config.memory_limit_bytes.div_ceil(1024 * 1024)
                    );
                }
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
    smgrep_core::format_numbered_lines(content, start_line)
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

async fn dispatch_smg_call(
    backend: &dyn SandboxBackend,
    default_root: &Path,
    allowed_roots: &[PathBuf],
    read_only: bool,
    allow_verify: bool,
    method: &str,
    payload_json: &str,
) -> Result<JsonValue> {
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
            let content_requested = opts.content.unwrap_or(false);
            let mut search_opts = SearchOptions {
                rerank: opts.rerank.unwrap_or(false),
                snippet_lines: match opts.snippet_lines {
                    Some(0) => None,
                    Some(n) => Some(n),
                    None => (!content_requested).then_some(5),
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
            let matches = backend
                .lsp_refs(&root, path, symbol, opts.limit.unwrap_or(25))
                .await?;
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
            let diag_opts = DiagOptions {
                severity: opts.severity,
                limit: opts.limit.unwrap_or(25),
            };
            let diags = backend.lsp_diag(&root, paths, diag_opts).await?;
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

pub(crate) async fn execute_outline_flat(
    backend: &dyn SandboxBackend,
    root: &Path,
    paths: &[String],
) -> Result<Vec<FlatSym>> {
    let mut flat = Vec::new();
    for p in paths.iter().take(25) {
        let syms = backend.outline(root, p).await?;
        flat.extend(syms.into_iter().map(|s| FlatSym {
            path: Some(p.clone()),
            kind: s.kind,
            name: s.name,
            start: s.start_line,
            end: s.end_line,
            sig: s.signature,
        }));
    }
    Ok(flat)
}

pub(crate) async fn execute_bounded_read(
    backend: &dyn SandboxBackend,
    root: &Path,
    path: &str,
    start: usize,
    end: usize,
) -> Result<String> {
    let max_lines = smgrep_engine::read::DEFAULT_READ_MAX_LINES;
    let capped_end = end.min(start.saturating_add(max_lines - 1));
    let raw = backend.read(root, path, start, capped_end).await?;
    let line_count = raw.lines().count();
    let actual_end = if line_count == 0 {
        start
    } else {
        start + line_count - 1
    };
    let truncated_note = if end > capped_end && line_count >= max_lines {
        " (truncated to 150 lines; pass smaller range)"
    } else {
        ""
    };
    let header = format!("{path}:{start}-{actual_end}{truncated_note}");
    if raw.is_empty() {
        return Ok(format!("{header}\n(empty)"));
    }
    let inferred = render::fence_lang_from_path(path);
    let lang = if inferred.is_empty() {
        "text"
    } else {
        inferred
    };
    Ok(format!(
        "{header}\n{}",
        render::fence_block(lang, &format_numbered_lines(&raw, start))
    ))
}

pub(crate) async fn execute_read_symbols(
    backend: &dyn SandboxBackend,
    root: &Path,
    path: &str,
    symbols: &[String],
    start_line: Option<usize>,
    max_lines: Option<usize>,
) -> Result<Vec<ReadSymbolResult>> {
    let mut results = Vec::with_capacity(symbols.len());
    let hint = if symbols.len() == 1 { start_line } else { None };
    for sym in symbols {
        let mut res = backend
            .read_symbol(root, path, sym, hint, max_lines)
            .await?;
        res.content = format_numbered_lines(&res.content, res.start);
        results.push(res);
    }
    Ok(results)
}

pub(crate) async fn execute_status_flat(
    backend: &dyn SandboxBackend,
    root: &Path,
) -> Result<FlatStatus> {
    let st = backend.status(root).await?;
    let size_mb = ((st.index_size_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0;
    Ok(FlatStatus {
        ready: st.ready,
        model: st.model,
        dims: st.dimensions,
        files: st.indexed_files,
        chunks: st.indexed_chunks,
        size_mb,
        stale_files: st.stale_files,
    })
}

fn match_to_flat(m: RegexMatch) -> FlatMatch {
    FlatMatch {
        path: m.path,
        line: m.line,
        col: m.column,
        text: m.text,
        symbol: m.symbol,
        symbol_kind: m.symbol_kind,
        symbol_range: m.symbol_range,
        before: m.before,
        after: m.after,
    }
}

/// Converts a regex/literal pattern into clean query terms for semantic/BM25 fallback on `0` hits.
fn build_semantic_fallback_query(pattern: &str) -> Option<String> {
    let mut tokens: Vec<&str> = Vec::new();
    for tok in pattern.split(|c: char| !c.is_alphanumeric() && c != '_') {
        let trimmed = tok.trim();
        if trimmed.len() >= 3 && !tokens.contains(&trimmed) {
            tokens.push(trimmed);
            if tokens.len() >= 8 {
                break;
            }
        }
    }
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" "))
    }
}

impl SandboxRunner {
    /// Expands top short search hits (`<= max_lines`) into full numbered code when they fit cleanly
    /// Cascade-fills top ranked search hits (`<= max_lines`) into leftover `max_output_bytes`
    /// slack after reserving space for all candidate paths/snippets so later results never truncate.
    async fn promote_short_search_hits(
        &self,
        root: &Path,
        hits: &mut [SearchHit],
        max_lines: usize,
        max_output_bytes: usize,
    ) {
        let Ok(base_val) = serde_json::to_value(hits_to_flat(hits.to_vec())) else {
            return;
        };
        let base_bytes = render::measure_compact_output_bytes(&base_val);
        let mut remaining = max_output_bytes
            .saturating_sub(base_bytes)
            .saturating_sub(SMART_INLINE_BUDGET_SAFETY_MARGIN);
        if remaining < 80 {
            return;
        }

        let mut expanded = 0usize;
        for hit in hits.iter_mut() {
            if expanded >= SMART_INLINE_MAX_CANDIDATES || remaining < 80 {
                break;
            }
            if hit.content.is_some()
                || hit.start_line == 0
                || hit.end_line < hit.start_line
                || hit
                    .kind
                    .as_deref()
                    .is_some_and(|k| k.starts_with("visual:") || k.starts_with("audio:"))
            {
                continue;
            }
            let span = hit.end_line - hit.start_line + 1;
            if span > max_lines {
                continue;
            }
            let Ok(code) = self
                .backend
                .read(root, &hit.path, hit.start_line, hit.end_line)
                .await
            else {
                continue;
            };
            let trimmed = code.trim_end_matches(['\n', '\r']);
            if trimmed.is_empty() {
                continue;
            }
            let formatted_len = smgrep_core::format_numbered_lines(trimmed, hit.start_line).len();
            let old_snippet_len = hit.snippet.as_ref().map_or(0, |s| s.trim_end().len());
            let delta_bytes = formatted_len.saturating_sub(old_snippet_len) + 16;
            if delta_bytes > remaining {
                continue;
            }
            remaining = remaining.saturating_sub(delta_bytes);
            hit.content = Some(trimmed.to_string());
            expanded += 1;
        }
    }

    /// Cascade-fills enclosing AST symbols (`2..=max_lines`) into leftover `max_output_bytes` slack
    /// for top definitions or focused source matches (`<= 4` prod symbols) without truncating later matches.
    async fn inline_short_regex_symbols(
        &self,
        root: &Path,
        matches: &mut [RegexMatch],
        max_lines: usize,
        max_output_bytes: usize,
    ) {
        let mut unique_prod_symbols: HashSet<(&str, usize, usize)> = HashSet::new();
        for m in matches.iter() {
            if smgrep_core::path_search_tier(&m.path) == 0 {
                if let Some([s, e]) = m.symbol_range {
                    if s > 0 && e >= s {
                        unique_prod_symbols.insert((m.path.as_str(), s, e));
                    }
                }
            }
        }
        let focused_source = !unique_prod_symbols.is_empty()
            && unique_prod_symbols.len() <= SMART_INLINE_FOCUSED_MAX_SYMBOLS;

        let flat_base: Vec<FlatMatch> = matches.iter().cloned().map(match_to_flat).collect();
        let Ok(base_val) = serde_json::to_value(flat_base) else {
            return;
        };
        let base_bytes = render::measure_compact_output_bytes(&base_val);
        let mut remaining = max_output_bytes
            .saturating_sub(base_bytes)
            .saturating_sub(SMART_INLINE_BUDGET_SAFETY_MARGIN);
        if remaining < 80 {
            return;
        }

        let mut expanded_symbols: HashSet<(String, usize, usize)> = HashSet::new();
        for m in matches.iter_mut() {
            if expanded_symbols.len() >= SMART_INLINE_MAX_CANDIDATES || remaining < 80 {
                break;
            }
            let Some([s, e]) = m.symbol_range else {
                continue;
            };
            if s == 0 || e <= s || m.line < s || m.line > e {
                continue;
            }
            let span = e - s + 1;
            let tier = smgrep_core::path_search_tier(&m.path);
            let is_definition = m.line == s;
            let is_focused_prod = focused_source && tier == 0;
            if !is_definition && !is_focused_prod {
                continue;
            }
            let allowed_span =
                if focused_source || (is_definition && tier == 0 && expanded_symbols.is_empty()) {
                    max_lines
                } else {
                    max_lines.min(SMART_INLINE_BROAD_SWEEP_MAX_LINES)
                };
            if span > allowed_span {
                continue;
            }
            let key = (m.path.clone(), s, e);
            if expanded_symbols.contains(&key) {
                continue;
            }

            let Ok(raw) = self.backend.read(root, &m.path, s, e).await else {
                continue;
            };
            let lines: Vec<&str> = raw.split('\n').collect();
            if lines.len() != span {
                continue;
            }
            let delta_bytes = raw
                .len()
                .saturating_sub(m.text.len())
                .saturating_add(span * 8);
            if delta_bytes > remaining {
                continue;
            }

            for (offset, text) in lines.iter().enumerate() {
                let line_no = s + offset;
                let clean = text.trim_end().to_string();
                if line_no < m.line {
                    m.before.push(RegexContextLine {
                        line: line_no,
                        text: clean,
                    });
                } else if line_no > m.line {
                    m.after.push(RegexContextLine {
                        line: line_no,
                        text: clean,
                    });
                }
            }
            remaining = remaining.saturating_sub(delta_bytes);
            expanded_symbols.insert(key);
        }
    }

    async fn regex_zero_hit_fallback(
        &self,
        root: &Path,
        pattern: &str,
        opts: &DirectGrepOpts,
        max_output_bytes: usize,
    ) -> Option<String> {
        let fallback_query = build_semantic_fallback_query(pattern)?;
        let path_filter =
            PathFilter::from_vec(merged_grep_paths(opts.path.as_deref(), &opts.paths));

        let search_opts = SearchOptions {
            limit: if opts.glob.is_some() { 10 } else { 3 },
            content: false,
            mode: SearchMode::Hybrid,
            rerank: false,
            rerank_top: 0,
            path: path_filter,
            per_file: 1,
            strict: false,
            snippet_lines: Some(2),
            snippet_terms: Vec::new(),
        };

        let mut hits = self
            .backend
            .search(root, &fallback_query, search_opts)
            .await
            .ok()?;

        if let Some(ref g) = opts.glob {
            if let Ok(gm) = globset::Glob::new(g).map(|compiled| compiled.compile_matcher()) {
                hits.retain(|h| gm.is_match(&h.path));
            }
        }
        hits.truncate(3);
        if hits.is_empty() {
            return None;
        }

        let flat = hits_to_flat(hits);
        let val = serde_json::to_value(flat).ok()?;
        let body = render::render_compact_output(&val, &[], max_output_bytes.saturating_sub(140));
        if body.is_empty() || body == "(empty)" {
            return None;
        }
        let note = format!(
            "(0 exact matches for `{pattern}`; closest indexed hints for `{fallback_query}` — verify before citing)\n{body}"
        );
        Some(render::enforce_byte_budget(note, max_output_bytes))
    }
}

fn apply_hover_enrichment(hit: &mut FlatHit, hover_raw: &str) {
    let trimmed = hover_raw.trim();
    if trimmed.is_empty() {
        return;
    }
    let (h_sig, h_doc) = if let Some((s, d)) = trimmed.split_once("\n---\n") {
        (s.trim(), d.trim())
    } else if let Some(d) = trimmed.strip_prefix("DOC:") {
        ("", d.trim())
    } else {
        (trimmed, "")
    };

    if hit.sig.is_none() && !h_sig.is_empty() {
        hit.sig = Some(h_sig.to_string());
    }
    if hit.snippet.is_none() {
        let extra = match (h_sig.is_empty(), h_doc.is_empty()) {
            (false, false) if hit.sig.as_deref() != Some(h_sig) => format!("{h_sig}\n{h_doc}"),
            (_, false) => h_doc.to_string(),
            (false, true) if hit.sig.as_deref() != Some(h_sig) => h_sig.to_string(),
            _ => String::new(),
        };
        if !extra.is_empty() {
            hit.snippet = Some(extra);
        }
    }
}

fn hits_to_flat(hits: Vec<SearchHit>) -> Vec<FlatHit> {
    hits.into_iter()
        .map(|h| {
            let start = h.start_line;
            FlatHit {
                path: h.path,
                start,
                end: h.end_line,
                symbol: h.symbol,
                kind: h.kind,
                sig: h.signature,
                score: h.score,
                match_pct: h.match_pct,
                snippet: h.snippet,
                content: h.content.map(|c| format_numbered_lines(&c, start)),
            }
        })
        .collect()
}

fn escape_regex_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        if matches!(
            ch,
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '^' | '$' | '|'
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn is_lookup_stopword(lower: &str) -> bool {
    matches!(
        lower,
        "how"
            | "what"
            | "where"
            | "when"
            | "which"
            | "does"
            | "from"
            | "with"
            | "into"
            | "that"
            | "this"
            | "find"
            | "check"
            | "show"
            | "list"
            | "read"
            | "edit"
            | "file"
            | "files"
            | "line"
            | "lines"
            | "code"
            | "func"
            | "function"
            | "method"
            | "class"
            | "struct"
            | "symbol"
            | "como"
            | "onde"
            | "para"
            | "funcao"
            | "arquivo"
            | "arquivos"
            | "codigo"
    )
}

fn extract_lookup_candidates(query: &str) -> (Vec<String>, Vec<String>) {
    let mut idents: Vec<String> = Vec::new();
    let mut keywords: Vec<String> = Vec::new();

    for raw in query.split(|c: char| !c.is_alphanumeric() && c != '_' && c != ':' && c != '.') {
        let leaf = raw
            .rsplit("::")
            .next()
            .unwrap_or(raw)
            .rsplit('.')
            .next()
            .unwrap_or(raw)
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
        if leaf.len() < 3 {
            continue;
        }
        let lower = leaf.to_ascii_lowercase();
        if is_lookup_stopword(&lower) {
            continue;
        }
        let looks_ident = leaf.contains('_')
            || (leaf.chars().any(|c| c.is_ascii_uppercase())
                && leaf.chars().any(|c| c.is_ascii_lowercase()))
            || !query.trim().contains(' ');
        if looks_ident && !idents.contains(&leaf.to_string()) {
            idents.push(leaf.to_string());
        }
        if !keywords.contains(&leaf.to_string()) {
            keywords.push(leaf.to_string());
        }
    }

    idents.sort_by_key(|s| std::cmp::Reverse((usize::from(s.contains('_')), s.len())));
    idents.truncate(2);
    keywords.sort_by_key(|s| std::cmp::Reverse(s.len()));
    keywords.truncate(3);
    (idents, keywords)
}

fn single_positive_path(filter: Option<&PathFilter>) -> Option<String> {
    let patterns = filter?.to_patterns();
    if patterns.len() != 1 {
        return None;
    }
    let pat = patterns[0].trim();
    if pat.is_empty() || pat.starts_with('!') {
        return None;
    }
    Some(pat.to_string())
}

fn hits_overlap(a: &FlatHit, b: &FlatHit) -> bool {
    if a.path != b.path {
        return false;
    }
    let ov_start = a.start.max(b.start);
    let ov_end = a.end.min(b.end);
    ov_end >= ov_start && (ov_end - ov_start + 1) * 2 >= (b.end.saturating_sub(b.start) + 1)
}

async fn resolve_match_to_hit(
    backend: &dyn SandboxBackend,
    root: &Path,
    m: &RegexMatch,
) -> Option<FlatHit> {
    if let Ok(syms) = backend.outline(root, &m.path).await {
        let best_sym = syms
            .iter()
            .filter(|s| s.start_line <= m.line && m.line <= s.end_line)
            .min_by_key(|s| s.end_line.saturating_sub(s.start_line))
            .or_else(|| {
                syms.iter()
                    .filter(|s| s.start_line.abs_diff(m.line) <= 2)
                    .min_by_key(|s| s.start_line.abs_diff(m.line))
            });
        if let Some(sym) = best_sym {
            let sym_span = sym.end_line.saturating_sub(sym.start_line) + 1;
            if sym_span > 120 && m.line >= sym.start_line + 100 {
                let start = m.line.saturating_sub(20).max(sym.start_line);
                let end = (start + 119).min(sym.end_line);
                if let Ok(text) = backend.read(root, &m.path, start, end).await {
                    let count = text.lines().count().max(1);
                    return Some(FlatHit {
                        path: m.path.clone(),
                        start,
                        end: start + count - 1,
                        symbol: Some(sym.name.clone()),
                        kind: Some(sym.kind.clone()),
                        sig: sym.signature.clone(),
                        score: 1.0,
                        match_pct: None,
                        snippet: None,
                        content: Some(format_numbered_lines(&text, start)),
                    });
                }
            }
            if let Ok(res) = backend
                .read_symbol(root, &m.path, &sym.name, Some(sym.start_line), Some(120))
                .await
            {
                return Some(FlatHit {
                    path: res.path,
                    start: res.start,
                    end: res.end,
                    symbol: Some(res.symbol),
                    kind: Some(res.kind),
                    sig: sym.signature.clone(),
                    score: 1.0,
                    match_pct: None,
                    snippet: None,
                    content: Some(format_numbered_lines(&res.content, res.start)),
                });
            }
        }
    }

    let start = m.line.saturating_sub(2).max(1);
    let end = m.line.saturating_add(25);
    let text = backend.read(root, &m.path, start, end).await.ok()?;
    let line_count = text.lines().count().max(1);
    Some(FlatHit {
        path: m.path.clone(),
        start,
        end: start + line_count - 1,
        symbol: None,
        kind: None,
        sig: None,
        score: 0.9,
        match_pct: None,
        snippet: None,
        content: Some(format_numbered_lines(&text, start)),
    })
}

fn is_unindexed_error(err: &anyhow::Error) -> bool {
    let low = err.to_string().to_lowercase();
    low.contains("not yet indexed") || low.contains("no semantic index")
}

/// Resolves exact symbol declarations and semantic behavior in a single call, returning
/// line-numbered code blocks with automatic declaration/regex fallback when unindexed.
async fn execute_lookup(
    backend: &dyn SandboxBackend,
    root: &Path,
    query: &str,
    opts: JsLookupOpts,
) -> Result<Vec<FlatHit>> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        anyhow::bail!("smg.lookup(query, opts?): `query` cannot be empty");
    }
    let limit = opts.limit.unwrap_or(4).clamp(1, 10);
    let regex_path = single_positive_path(opts.path.as_ref());
    let (idents, keywords) = extract_lookup_candidates(trimmed);

    let search_opts = SearchOptions {
        content: true,
        snippet_lines: None,
        per_file: 2,
        limit,
        path: opts.path,
        ..SearchOptions::default()
    };

    let decl_pat = (!idents.is_empty()).then(|| {
        let joined = idents
            .iter()
            .map(|id| escape_regex_literal(id))
            .collect::<Vec<_>>()
            .join("|");
        format!(
            r"(?m)^[\t ]*(?:pub(?:\([^)]*\))?\s+)?(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:unsafe\s+)?(?:fn|struct|enum|trait|impl\b[^\n{{]*\b|type|const|static|mod|function|class|interface|def|func)\s+[A-Za-z0-9_]*(?:{joined})"
        )
    });

    let search_fut = backend.search(root, trimmed, search_opts);
    let decl_fut = async {
        match decl_pat {
            Some(ref pat) => {
                backend
                    .regex(
                        root,
                        pat,
                        RegexOptions {
                            path: regex_path.clone(),
                            limit: limit.max(6),
                            ..RegexOptions::default()
                        },
                    )
                    .await
            }
            None => Ok(Vec::new()),
        }
    };

    let (search_res, decl_res) = tokio::join!(search_fut, decl_fut);
    let mut decl_matches = decl_res.unwrap_or_default();

    let is_unindexed = matches!(&search_res, Err(e) if is_unindexed_error(e));

    if is_unindexed && decl_matches.is_empty() && !keywords.is_empty() {
        let fallback_pat = keywords
            .iter()
            .map(|k| escape_regex_literal(k))
            .collect::<Vec<_>>()
            .join("|");
        decl_matches = backend
            .regex(
                root,
                &fallback_pat,
                RegexOptions {
                    path: regex_path,
                    case_insensitive: true,
                    limit: limit.saturating_mul(2),
                    ..RegexOptions::default()
                },
            )
            .await
            .unwrap_or_default();
    }

    let mut out: Vec<FlatHit> = Vec::new();
    let mut seen_locs: Vec<(String, usize)> = Vec::new();
    for m in decl_matches {
        if out.len() >= limit.min(3) {
            break;
        }
        if seen_locs
            .iter()
            .any(|(p, ln)| p == &m.path && ln.abs_diff(m.line) <= 5)
        {
            continue;
        }
        if let Some(hit) = resolve_match_to_hit(backend, root, &m).await {
            seen_locs.push((hit.path.clone(), hit.start));
            out.push(hit);
        }
    }

    match search_res {
        Ok(hits) => {
            for hit in hits_to_flat(hits) {
                if out.len() >= limit {
                    break;
                }
                if !out.iter().any(|existing| hits_overlap(existing, &hit)) {
                    out.push(hit);
                }
            }
            Ok(out)
        }
        Err(_err) if !out.is_empty() && is_unindexed => Ok(out),
        Err(err) => Err(err),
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
                ..Default::default()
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
                stale_files: 0,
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
                ..Default::default()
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
            _line: Option<usize>,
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
            "```text\nsrc/lib.rs:12:5 [error] (E0308) mismatched types\n```"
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

        let unified_patch = runner
            .execute("return await smg.edit('src/lib.rs', { oldText: 'a', newText: 'b' });")
            .await
            .unwrap();
        assert!(unified_patch.contains("patched src/lib.rs (1 replacements, 1 lines changed)"));

        let batch_outlines = runner
            .execute("return await smg.outline(['src/read.rs', 'src/lib.rs']);")
            .await
            .unwrap();
        assert!(batch_outlines.contains("src/read.rs (1 symbol)"));
        assert!(batch_outlines.contains("src/lib.rs (1 symbol)"));

        let def_with_hover = runner
            .execute("return await smg.def('src/lib.rs', 'verify');")
            .await
            .unwrap();
        assert!(def_with_hover.contains("src/lib.rs:10-20 [function verify]"));
        assert!(def_with_hover.contains("fn verify() -> bool"));

        let smart_reads = runner
            .execute(
                r#"
                const short = await smg.read('src/read.rs');
                const bySym = await smg.read('src/read.rs', 'read_lines');
                const batchSym = await smg.read('src/read.rs', ['read_lines', 'verify']);
                return { short, bySym, batchSym };
                "#,
            )
            .await
            .unwrap();
        assert!(smart_reads.contains("## short\nsrc/read.rs:1-2"));
        assert!(smart_reads.contains("## bySym\nsrc/read.rs:10-11 [function read_lines]"));
        assert!(smart_reads.contains("## batchSym (2)\nsrc/read.rs:10-11 [function read_lines]"));
        assert!(smart_reads.contains("src/read.rs:10-11 [function verify]"));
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
                    stale_files: 0,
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
                _line: Option<usize>,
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

    #[tokio::test]
    async fn read_only_and_no_verify_flags_block_mutating_and_verify_calls() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = Arc::new(MockBackend);
        let cfg = SandboxConfig {
            read_only: true,
            allow_verify: false,
            ..SandboxConfig::default()
        };
        let runner = SandboxRunner::new(backend, dir.path().to_path_buf(), cfg);

        // Read/search operations still work
        let out = runner
            .execute(r#"return await smg.read("src/a.rs", 1, 5);"#)
            .await
            .unwrap();
        assert!(out.contains("src/a.rs"));

        // Write operations are blocked
        for script in [
            r#"return await smg.patch("src/a.rs", "old", "new");"#,
            r#"return await smg.edit("src/a.rs", "fn_a", "fn fn_a() {}");"#,
            r#"return await smg.rename("src/a.rs", "fn_a", "fn_b");"#,
        ] {
            let err = runner.execute(script).await.unwrap_err().to_string();
            assert!(err.contains("--read-only"), "err={err}");
        }

        // Verify is blocked when allow_verify=false
        let verify_err = runner
            .execute(r#"return await smg.verify();"#)
            .await
            .unwrap_err()
            .to_string();
        assert!(verify_err.contains("--no-verify"), "err={verify_err}");
    }

    #[tokio::test]
    async fn legacy_rerank_options_still_accepted_without_error() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = Arc::new(MockBackend);
        let runner =
            SandboxRunner::new(backend, dir.path().to_path_buf(), SandboxConfig::default());
        let out = runner
            .execute(
                r#"return await smg.search("session token", { rerank: true, rerankTop: 20 });"#,
            )
            .await
            .unwrap();
        assert!(out.contains("src/read.rs"));

        let err = runner
            .execute(r#"return await smg.read("src/read.rs", false);"#)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("must be an integer"), "err={err}");
    }

    #[tokio::test]
    async fn search_content_true_disables_default_snippet_and_numbers_lines() {
        let dir = tempfile::TempDir::new().unwrap();
        struct NumberedBackend;
        #[async_trait]
        impl SandboxBackend for NumberedBackend {
            async fn search(
                &self,
                _r: &Path,
                _q: &str,
                opts: SearchOptions,
            ) -> Result<Vec<SearchHit>> {
                assert!(opts.content);
                assert_eq!(opts.snippet_lines, None);
                Ok(vec![SearchHit {
                    path: "src/guard.rs".into(),
                    start_line: 40,
                    end_line: 41,
                    symbol: Some("verify_guard".into()),
                    kind: Some("function".into()),
                    signature: None,
                    score: 0.9,
                    match_pct: Some(95.0),
                    snippet: Some("SHOULD_NOT_APPEAR".into()),
                    content: Some("pub fn verify_guard() {\n    true\n}".into()),
                }])
            }
            async fn regex(
                &self,
                _r: &Path,
                _p: &str,
                _o: RegexOptions,
            ) -> Result<Vec<RegexMatch>> {
                Ok(Vec::new())
            }
            async fn files(&self, _r: &Path, _o: FilesOptions) -> Result<Vec<FileEntry>> {
                Ok(Vec::new())
            }
            async fn outline(&self, _r: &Path, _p: &str) -> Result<Vec<SymbolOutline>> {
                Ok(Vec::new())
            }
            async fn read(&self, _r: &Path, _p: &str, _s: usize, _e: usize) -> Result<String> {
                Ok(String::new())
            }
            async fn read_symbol(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _sl: Option<usize>,
                _ml: Option<usize>,
            ) -> Result<ReadSymbolResult> {
                anyhow::bail!("unused")
            }
            async fn status(&self, _r: &Path) -> Result<IndexStatus> {
                anyhow::bail!("unused")
            }
            async fn lsp_refs(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _l: usize,
            ) -> Result<Vec<RegexMatch>> {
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
                _o: DiagOptions,
            ) -> Result<Vec<DiagnosticItem>> {
                Ok(Vec::new())
            }
            async fn lsp_rename(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _n: &str,
                _line: Option<usize>,
            ) -> Result<LspRenameResult> {
                anyhow::bail!("unused")
            }
            async fn lsp_hover(&self, _r: &Path, _p: &str, _s: &str) -> Result<Option<String>> {
                Ok(None)
            }
            async fn repo_map(&self, _r: &Path, _o: RepoMapOptions) -> Result<RepoMapResult> {
                anyhow::bail!("unused")
            }
            async fn verify(&self, _r: &Path, _o: VerifyOptions) -> Result<VerifyResult> {
                anyhow::bail!("unused")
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

        let runner = SandboxRunner::new(
            Arc::new(NumberedBackend),
            dir.path().to_path_buf(),
            SandboxConfig::default(),
        );
        let out = runner
            .execute(r#"return await smg.search("verify guard", { content: true });"#)
            .await
            .unwrap();
        assert!(out.contains("40 | pub fn verify_guard()"), "out={out}");
        assert!(out.contains("41 |     true"), "out={out}");
        assert!(!out.contains("SHOULD_NOT_APPEAR"), "out={out}");
    }

    #[tokio::test]
    async fn lookup_falls_back_to_declaration_symbol_when_unindexed() {
        let dir = tempfile::TempDir::new().unwrap();
        struct UnindexedLookupBackend;
        #[async_trait]
        impl SandboxBackend for UnindexedLookupBackend {
            async fn search(
                &self,
                _r: &Path,
                _q: &str,
                _o: SearchOptions,
            ) -> Result<Vec<SearchHit>> {
                anyhow::bail!("Workspace not yet indexed (missing .smgrep/manifest.json).")
            }
            async fn regex(
                &self,
                _r: &Path,
                pattern: &str,
                _o: RegexOptions,
            ) -> Result<Vec<RegexMatch>> {
                assert!(pattern.contains("check_path_guard"), "pattern={pattern}");
                Ok(vec![RegexMatch {
                    path: "src/patch.rs".into(),
                    line: 12,
                    column: 1,
                    text: "pub fn check_path_guard() -> bool {".into(),
                    ..Default::default()
                }])
            }
            async fn files(&self, _r: &Path, _o: FilesOptions) -> Result<Vec<FileEntry>> {
                Ok(vec![FileEntry {
                    path: "src/patch.rs".into(),
                    size_bytes: 120,
                    language: Some("rust".into()),
                }])
            }
            async fn outline(&self, _r: &Path, _p: &str) -> Result<Vec<SymbolOutline>> {
                Ok(vec![SymbolOutline {
                    name: "check_path_guard".into(),
                    kind: "function".into(),
                    start_line: 12,
                    end_line: 14,
                    signature: Some("pub fn check_path_guard() -> bool".into()),
                }])
            }
            async fn read(&self, _r: &Path, _p: &str, _s: usize, _e: usize) -> Result<String> {
                Ok(String::new())
            }
            async fn read_symbol(
                &self,
                _r: &Path,
                path: &str,
                sym: &str,
                _sl: Option<usize>,
                _ml: Option<usize>,
            ) -> Result<ReadSymbolResult> {
                Ok(ReadSymbolResult {
                    path: path.into(),
                    symbol: sym.into(),
                    kind: "function".into(),
                    start: 12,
                    end: 14,
                    total_lines: 3,
                    truncated: false,
                    content: "pub fn check_path_guard() -> bool {\n    true\n}".into(),
                })
            }
            async fn status(&self, _r: &Path) -> Result<IndexStatus> {
                anyhow::bail!("unused")
            }
            async fn lsp_refs(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _l: usize,
            ) -> Result<Vec<RegexMatch>> {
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
                _o: DiagOptions,
            ) -> Result<Vec<DiagnosticItem>> {
                Ok(Vec::new())
            }
            async fn lsp_rename(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _n: &str,
                _line: Option<usize>,
            ) -> Result<LspRenameResult> {
                anyhow::bail!("unused")
            }
            async fn lsp_hover(&self, _r: &Path, _p: &str, _s: &str) -> Result<Option<String>> {
                Ok(None)
            }
            async fn repo_map(&self, _r: &Path, _o: RepoMapOptions) -> Result<RepoMapResult> {
                anyhow::bail!("unused")
            }
            async fn verify(&self, _r: &Path, _o: VerifyOptions) -> Result<VerifyResult> {
                anyhow::bail!("unused")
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

        let runner = SandboxRunner::new(
            Arc::new(UnindexedLookupBackend),
            dir.path().to_path_buf(),
            SandboxConfig::default(),
        );
        let out = runner
            .execute(r#"return await smg.lookup("check_path_guard");"#)
            .await
            .unwrap();
        assert!(
            out.contains("src/patch.rs:12-14 [function check_path_guard]"),
            "out={out}"
        );
        assert!(
            out.contains("12 | pub fn check_path_guard() -> bool"),
            "out={out}"
        );

        let direct_lookup = runner
            .search_direct(DirectSearchOpts {
                query: "check_path_guard".into(),
                ..DirectSearchOpts::default()
            })
            .await
            .unwrap();
        assert!(direct_lookup.contains("12 | pub fn check_path_guard() -> bool"));

        let direct_grep = runner
            .grep_direct(DirectGrepOpts {
                pattern: Some("check_path_guard".into()),
                fixed: true,
                ..DirectGrepOpts::default()
            })
            .await
            .unwrap();
        assert!(direct_grep.contains("src/patch.rs (1 match)"));
        assert!(direct_grep.contains("12 | pub fn check_path_guard()"));

        let direct_grep_files = runner
            .grep_direct(DirectGrepOpts {
                pattern: Some("check_path_guard".into()),
                files_only: true,
                ..DirectGrepOpts::default()
            })
            .await
            .unwrap();
        assert_eq!(direct_grep_files, "```text\nsrc/patch.rs\n```");

        let direct_list_files = runner
            .grep_direct(DirectGrepOpts {
                glob: Some("*.rs".into()),
                ..DirectGrepOpts::default()
            })
            .await
            .unwrap();
        assert!(direct_list_files.contains("src/patch.rs"));

        let escape_err = runner
            .search_direct(DirectSearchOpts {
                query: "check_path_guard".into(),
                root: Some("/etc".into()),
                ..DirectSearchOpts::default()
            })
            .await
            .unwrap_err();
        assert!(escape_err.to_string().contains(UNAUTHORIZED_ROOT_ERR));

        let secondary = tempfile::TempDir::new().unwrap();
        let scoped_runner = SandboxRunner::new(
            Arc::new(UnindexedLookupBackend),
            dir.path().to_path_buf(),
            SandboxConfig {
                allowed_roots: vec![secondary.path().to_path_buf()],
                ..SandboxConfig::default()
            },
        );
        let sec_str = secondary.path().to_string_lossy().to_string();
        let pri_str = dir.path().to_string_lossy().to_string();
        let override_out = scoped_runner
            .execute_with_root(
                &format!(
                    "const pri = await smg.lookup('check_path_guard', {{ root: {pri_json} }}); const sec = await smg.lookup('check_path_guard'); return {{ pri, sec }};",
                    pri_json = serde_json::to_string(&pri_str).unwrap(),
                ),
                Some(&sec_str),
            )
            .await
            .unwrap();
        assert!(override_out.contains("## pri"));
        assert!(override_out.contains("src/patch.rs:12-14"));

        let exec_escape = scoped_runner
            .execute_with_root("return 1;", Some("/etc"))
            .await
            .unwrap_err();
        assert!(exec_escape.to_string().contains(UNAUTHORIZED_ROOT_ERR));
    }

    #[tokio::test]
    async fn regex_zero_hit_returns_semantic_fallback_or_empty_when_unindexed() {
        struct ZeroRegexBackend {
            indexed: bool,
        }
        #[async_trait::async_trait]
        impl SandboxBackend for ZeroRegexBackend {
            async fn search(
                &self,
                _r: &Path,
                q: &str,
                _o: SearchOptions,
            ) -> Result<Vec<SearchHit>> {
                if !self.indexed {
                    anyhow::bail!("Workspace not yet indexed");
                }
                assert!(q.contains("missingTokenHelper"));
                Ok(vec![
                    SearchHit {
                        path: "src/auth.rs".into(),
                        start_line: 1,
                        end_line: 5,
                        symbol: Some("verify_token".into()),
                        kind: Some("function".into()),
                        signature: Some("pub fn verify_token()".into()),
                        score: 0.9,
                        match_pct: Some(92.0),
                        snippet: Some("1 | pub fn verify_token()".into()),
                        content: None,
                    },
                    SearchHit {
                        path: "web/app.ts".into(),
                        start_line: 10,
                        end_line: 15,
                        symbol: Some("checkAuth".into()),
                        kind: Some("function".into()),
                        signature: None,
                        score: 0.7,
                        match_pct: Some(74.0),
                        snippet: None,
                        content: None,
                    },
                ])
            }
            async fn regex(
                &self,
                _r: &Path,
                _p: &str,
                _o: RegexOptions,
            ) -> Result<Vec<RegexMatch>> {
                Ok(Vec::new())
            }
            async fn files(&self, _r: &Path, _o: FilesOptions) -> Result<Vec<FileEntry>> {
                Ok(Vec::new())
            }
            async fn outline(&self, _r: &Path, _p: &str) -> Result<Vec<SymbolOutline>> {
                Ok(Vec::new())
            }
            async fn read(&self, _r: &Path, _p: &str, _s: usize, _e: usize) -> Result<String> {
                Ok(String::new())
            }
            async fn read_symbol(
                &self,
                _r: &Path,
                p: &str,
                s: &str,
                _sl: Option<usize>,
                _ml: Option<usize>,
            ) -> Result<ReadSymbolResult> {
                anyhow::bail!("no symbol {s} in {p}")
            }
            async fn status(&self, _r: &Path) -> Result<IndexStatus> {
                unreachable!()
            }
            async fn lsp_refs(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _l: usize,
            ) -> Result<Vec<RegexMatch>> {
                Ok(Vec::new())
            }
            async fn lsp_def(&self, _r: &Path, _p: &str, _s: &str) -> Result<Vec<SearchHit>> {
                Ok(Vec::new())
            }
            async fn lsp_hover(&self, _r: &Path, _p: &str, _s: &str) -> Result<Option<String>> {
                Ok(None)
            }
            async fn lsp_diag(
                &self,
                _r: &Path,
                _p: Vec<String>,
                _o: DiagOptions,
            ) -> Result<Vec<DiagnosticItem>> {
                Ok(Vec::new())
            }
            async fn lsp_rename(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _n: &str,
                _l: Option<usize>,
            ) -> Result<LspRenameResult> {
                unreachable!()
            }
            async fn edit_symbol(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _nb: &str,
                _sl: Option<usize>,
            ) -> Result<LspEditResult> {
                unreachable!()
            }
            async fn patch(
                &self,
                _r: &Path,
                _p: &str,
                _o: &str,
                _n: &str,
                _opts: PatchOptions,
            ) -> Result<PatchResult> {
                unreachable!()
            }
            async fn repo_map(&self, _r: &Path, _o: RepoMapOptions) -> Result<RepoMapResult> {
                unreachable!()
            }
            async fn git_diff(&self, _r: &Path, _o: GitDiffOptions) -> Result<GitDiffResult> {
                unreachable!()
            }
            async fn git_recent(
                &self,
                _r: &Path,
                _o: GitRecentOptions,
            ) -> Result<Vec<GitCommitEntry>> {
                unreachable!()
            }
            async fn verify(&self, _r: &Path, _o: VerifyOptions) -> Result<VerifyResult> {
                unreachable!()
            }
        }

        let dir = tempfile::TempDir::new().unwrap();
        let indexed_runner = SandboxRunner::new(
            Arc::new(ZeroRegexBackend { indexed: true }),
            dir.path().to_path_buf(),
            SandboxConfig::default(),
        );
        let hinted = indexed_runner
            .grep_direct(DirectGrepOpts {
                pattern: Some("missingTokenHelper".into()),
                glob: Some("*.rs".into()),
                ..DirectGrepOpts::default()
            })
            .await
            .unwrap();
        assert!(hinted.contains("0 exact matches for `missingTokenHelper`"));
        assert!(hinted.contains("src/auth.rs:1-5"));
        assert!(!hinted.contains("web/app.ts"));

        let unindexed_runner = SandboxRunner::new(
            Arc::new(ZeroRegexBackend { indexed: false }),
            dir.path().to_path_buf(),
            SandboxConfig::default(),
        );
        let empty = unindexed_runner
            .grep_direct(DirectGrepOpts {
                pattern: Some("missingTokenHelper".into()),
                ..DirectGrepOpts::default()
            })
            .await
            .unwrap();
        assert_eq!(empty, "(empty)");
    }

    #[tokio::test]
    async fn smart_inline_expands_short_symbols_and_keeps_large_ones_compact() {
        struct SmartInlineBackend;
        #[async_trait]
        impl SandboxBackend for SmartInlineBackend {
            async fn search(
                &self,
                _r: &Path,
                _q: &str,
                _o: SearchOptions,
            ) -> Result<Vec<SearchHit>> {
                Ok(vec![
                    SearchHit {
                        path: "src/small.ts".into(),
                        start_line: 10,
                        end_line: 14,
                        symbol: Some("addTax".into()),
                        kind: Some("function".into()),
                        signature: None,
                        score: 0.99,
                        match_pct: Some(98.0),
                        snippet: Some("10 | export function addTax(n: number) {\n  ...".into()),
                        content: None,
                    },
                    SearchHit {
                        path: "src/medium.ts".into(),
                        start_line: 1,
                        end_line: 65,
                        symbol: Some("processOrder".into()),
                        kind: Some("function".into()),
                        signature: None,
                        score: 0.95,
                        match_pct: Some(94.0),
                        snippet: Some(" 1 | export function processOrder() {\n  ...".into()),
                        content: None,
                    },
                    SearchHit {
                        path: "src/huge.ts".into(),
                        start_line: 1,
                        end_line: 200,
                        symbol: Some("hugeImporter".into()),
                        kind: Some("function".into()),
                        signature: None,
                        score: 0.91,
                        match_pct: Some(90.0),
                        snippet: Some(" 1 | export function hugeImporter() {\n  ...".into()),
                        content: None,
                    },
                ])
            }
            async fn regex(
                &self,
                _r: &Path,
                pattern: &str,
                opts: RegexOptions,
            ) -> Result<Vec<RegexMatch>> {
                if pattern == "wide_sweep" {
                    return Ok((1..=6)
                        .map(|i| RegexMatch {
                            path: format!("src/caller_{i}.ts"),
                            line: 15,
                            column: 5,
                            text: "  callHelper();".into(),
                            symbol: Some(format!("caller{i}")),
                            symbol_kind: Some("function".into()),
                            symbol_range: Some([10, 18]),
                            ..Default::default()
                        })
                        .collect());
                }
                let mut rows = vec![
                    RegexMatch {
                        path: "src/small.ts".into(),
                        line: 10,
                        column: 1,
                        text: "export function addTax(n: number) {".into(),
                        symbol: Some("addTax".into()),
                        symbol_kind: Some("function".into()),
                        symbol_range: Some([10, 14]),
                        ..Default::default()
                    },
                    RegexMatch {
                        path: "src/medium.ts".into(),
                        line: 1,
                        column: 1,
                        text: "export function processOrder() {".into(),
                        symbol: Some("processOrder".into()),
                        symbol_kind: Some("function".into()),
                        symbol_range: Some([1, 65]),
                        ..Default::default()
                    },
                    RegexMatch {
                        path: "src/huge.ts".into(),
                        line: 40,
                        column: 3,
                        text: "  const t = addTax(10);".into(),
                        symbol: Some("hugeImporter".into()),
                        symbol_kind: Some("function".into()),
                        symbol_range: Some([1, 200]),
                        ..Default::default()
                    },
                ];
                if !opts.paths.is_empty() {
                    rows.retain(|m| opts.paths.iter().any(|p| m.path.starts_with(p)));
                }
                Ok(rows)
            }
            async fn files(&self, _r: &Path, _o: FilesOptions) -> Result<Vec<FileEntry>> {
                unreachable!()
            }
            async fn outline(&self, _r: &Path, _p: &str) -> Result<Vec<SymbolOutline>> {
                unreachable!()
            }
            async fn read(
                &self,
                _r: &Path,
                path: &str,
                start: usize,
                end: usize,
            ) -> Result<String> {
                if path == "src/small.ts" && start == 10 {
                    return Ok(
                        "export function addTax(n: number) {\n  const rate = 0.1;\n  const fee = n * rate;\n  return n + fee;\n}"
                            .into(),
                    );
                }
                if path == "src/medium.ts" {
                    let body = (start..=end)
                        .map(|n| {
                            if n == 1 {
                                "export function processOrder() {".to_string()
                            } else if n == end {
                                "}".to_string()
                            } else {
                                format!("  const step{n} = {n};")
                            }
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    return Ok(body);
                }
                Ok(["  // caller line"; 9].join("\n"))
            }
            async fn read_symbol(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _sl: Option<usize>,
                _ml: Option<usize>,
            ) -> Result<ReadSymbolResult> {
                unreachable!()
            }
            async fn status(&self, _r: &Path) -> Result<IndexStatus> {
                unreachable!()
            }
            async fn lsp_refs(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _l: usize,
            ) -> Result<Vec<RegexMatch>> {
                unreachable!()
            }
            async fn lsp_def(&self, _r: &Path, _p: &str, _s: &str) -> Result<Vec<SearchHit>> {
                unreachable!()
            }
            async fn edit_symbol(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _b: &str,
                _sl: Option<usize>,
            ) -> Result<LspEditResult> {
                unreachable!()
            }
            async fn lsp_diag(
                &self,
                _r: &Path,
                _p: Vec<String>,
                _o: DiagOptions,
            ) -> Result<Vec<DiagnosticItem>> {
                unreachable!()
            }
            async fn lsp_rename(
                &self,
                _r: &Path,
                _p: &str,
                _s: &str,
                _n: &str,
                _line: Option<usize>,
            ) -> Result<LspRenameResult> {
                unreachable!()
            }
            async fn lsp_hover(&self, _r: &Path, _p: &str, _s: &str) -> Result<Option<String>> {
                unreachable!()
            }
            async fn repo_map(&self, _r: &Path, _o: RepoMapOptions) -> Result<RepoMapResult> {
                unreachable!()
            }
            async fn verify(&self, _r: &Path, _o: VerifyOptions) -> Result<VerifyResult> {
                unreachable!()
            }
            async fn patch(
                &self,
                _r: &Path,
                _p: &str,
                _o: &str,
                _n: &str,
                _po: PatchOptions,
            ) -> Result<PatchResult> {
                unreachable!()
            }
            async fn git_diff(&self, _r: &Path, _o: GitDiffOptions) -> Result<GitDiffResult> {
                unreachable!()
            }
            async fn git_recent(
                &self,
                _r: &Path,
                _o: GitRecentOptions,
            ) -> Result<Vec<GitCommitEntry>> {
                unreachable!()
            }
        }

        let dir = tempfile::TempDir::new().unwrap();
        let runner = SandboxRunner::new(
            Arc::new(SmartInlineBackend),
            dir.path().to_path_buf(),
            SandboxConfig {
                max_output_bytes: 9500,
                ..SandboxConfig::default()
            },
        );

        let s_out = runner
            .search_direct(DirectSearchOpts {
                query: "tax calculation".into(),
                ..DirectSearchOpts::default()
            })
            .await
            .unwrap();
        assert!(
            s_out.contains("12 |   const fee = n * rate;"),
            "s_out={s_out}"
        );
        assert!(
            s_out.contains("42 |   const step42 = 42;"),
            "expected cascade fill for 65L hit: s_out={s_out}"
        );
        assert!(
            s_out.contains("./src/huge.ts:1-200 [hugeImporter]"),
            "s_out={s_out}"
        );
        assert!(!s_out.contains("[truncated:"), "s_out={s_out}");

        let g_out = runner
            .grep_direct(DirectGrepOpts {
                pattern: Some("addTax".into()),
                ..DirectGrepOpts::default()
            })
            .await
            .unwrap();
        assert!(
            g_out.contains("[function addTax L10-14] (5L)"),
            "g_out={g_out}"
        );
        assert!(g_out.contains("13 -   return n + fee;"), "g_out={g_out}");
        assert!(
            g_out.contains("42 -   const step42 = 42;"),
            "expected cascade fill for 65L regex def: g_out={g_out}"
        );
        assert!(
            g_out.contains("[function hugeImporter L1-200] (200L)"),
            "g_out={g_out}"
        );
        assert!(!g_out.contains("caller line"), "g_out={g_out}");
        assert!(!g_out.contains("[truncated:"), "g_out={g_out}");

        let capped_out = runner
            .grep_direct(DirectGrepOpts {
                pattern: Some("addTax".into()),
                inline_max_lines: Some(30),
                ..DirectGrepOpts::default()
            })
            .await
            .unwrap();
        assert!(capped_out.contains("13 -   return n + fee;"));
        assert!(!capped_out.contains("const step42"));

        let sweep_out = runner
            .grep_direct(DirectGrepOpts {
                pattern: Some("wide_sweep".into()),
                ..DirectGrepOpts::default()
            })
            .await
            .unwrap();
        assert!(
            !sweep_out.contains("// caller line"),
            "sweep_out={sweep_out}"
        );

        let disabled_out = runner
            .grep_direct(DirectGrepOpts {
                pattern: Some("addTax".into()),
                inline_max_lines: Some(0),
                ..DirectGrepOpts::default()
            })
            .await
            .unwrap();
        assert!(
            !disabled_out.contains("13 -   return n + fee;"),
            "disabled={disabled_out}"
        );

        let multi_path_out = runner
            .grep_direct(DirectGrepOpts {
                pattern: Some("addTax".into()),
                paths: vec!["src/small.ts".into(), "src/huge.ts".into()],
                ..DirectGrepOpts::default()
            })
            .await
            .unwrap();
        assert!(multi_path_out.contains("src/small.ts"));
        assert!(multi_path_out.contains("src/huge.ts"));
        assert!(!multi_path_out.contains("src/medium.ts"));
    }
}
