//! Embedded QuickJS (`rquickjs`) sandbox for SMGrep Code Mode MCP.
//!
//! Exposes solely the flat `smg.*` namespace scoped to the workspace with strict
//! memory (`32 MB`) and CPU timeout (`15 s`) limits, zero `fs`/`net`/`process` access,
//! and compact auto-rendered text output capped at `24 KB`.

mod cascade;
pub mod cli;
mod js_runtime;
pub mod render;
#[cfg(test)]
mod tests;

pub(crate) use cascade::{execute_outline_flat_with_warning, execute_status_flat};
pub use cli::DirectCliOpts;
use js_runtime::execute_in_quickjs;

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use smgrep_core::{
    DiagOptions, DiagnosticItem, FileEntry, FilesOptions, GitCommitEntry, GitDiffOptions,
    GitDiffResult, GitRecentOptions, IndexStatus, LspEditResult, LspRenameResult, PatchOptions,
    PatchResult, PathFilter, ReadSymbolResult, RegexContextLine, RegexMatch, RegexOptions,
    SearchHit, SearchMode, SearchOptions, SymbolOutline, DEFAULT_MAX_OUTPUT_BYTES,
};
use smgrep_engine::repo_map::{RepoMapOptions, RepoMapResult};
use smgrep_engine::verify::{VerifyOptions, VerifyResult};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// JS CPU / infinite-loop protection (15 s effective JS execution time, paused during `await`).
pub const DEFAULT_TIMEOUT_MS: u64 = 15_000;
/// Default wall-clock deadline for fast operations (`search`, `regex`, `files`, `outline`, `read`, `status`).
pub const DEFAULT_WALL_TIMEOUT_MS: u64 = 30_000;
/// Automatic wall-clock deadline when a script invokes LSP operations (`smg.refs`, `smg.def`, `smg.edit`).
pub const DEFAULT_LSP_WALL_TIMEOUT_MS: u64 = 60_000;
pub const DEFAULT_MEMORY_LIMIT_BYTES: usize = 32 * 1024 * 1024;

/// QuickJS host methods allowed under `McpToolset::CliHybrid` (`execute` is scoped to
/// outline/read/repoMap/status + LSP/edit; `hover` stays internal to `def`).
pub const CLI_HYBRID_ALLOWED_METHODS: &[&str] = &[
    "repo_map",
    "outline",
    "read",
    "read_symbol",
    "status",
    "refs",
    "def",
    "diag",
    "rename",
    "edit",
    "patch",
];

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
    /// Optional hard allowlist of QuickJS `dispatch_smg_call` method names (`None` = all allowed).
    pub allowed_methods: Option<Vec<&'static str>>,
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
            allowed_methods: None,
        }
    }
}

#[async_trait]
pub trait SandboxBackend: Send + Sync {
    async fn search(&self, root: &Path, query: &str, opts: SearchOptions)
        -> Result<Vec<SearchHit>>;
    async fn search_pair(
        &self,
        root: &Path,
        query: &str,
        sem_opts: SearchOptions,
        hybrid_opts: SearchOptions,
    ) -> Result<(Vec<SearchHit>, Vec<SearchHit>)> {
        let sem_hits = self.search(root, query, sem_opts).await?;
        let hyb_hits = self.search(root, query, hybrid_opts).await?;
        Ok((sem_hits, hyb_hits))
    }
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

// ---------- Flat DTOs exposed to QuickJS and compact renderers ----------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FlatHit {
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
pub(crate) struct FlatMatch {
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
pub(crate) struct JsSearchOpts {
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
pub(crate) struct JsLookupOpts {
    limit: Option<usize>,
    path: Option<PathFilter>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsRegexOpts {
    glob: Option<String>,
    limit: Option<usize>,
    path: Option<String>,
    case_insensitive: Option<bool>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsFilesOpts {
    limit: Option<usize>,
    path: Option<String>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsRootOpts {
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsRenameOpts {
    line: Option<usize>,
    start_line: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsDefOpts {
    hover: Option<bool>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsVerifyOpts {
    filter: Option<String>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsEditOpts {
    start_line: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsRepoMapOpts {
    scope: Option<String>,
    max_tokens: Option<usize>,
    max_sigs: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsReadSymbolOpts {
    start_line: Option<usize>,
    max_lines: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsRefsOpts {
    limit: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsDiagOpts {
    severity: Option<String>,
    limit: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsDiffOpts {
    base: Option<String>,
    staged: Option<bool>,
    path: Option<String>,
    patch: Option<bool>,
    limit: Option<usize>,
    root: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsRecentOpts {
    limit: Option<usize>,
    path: Option<String>,
    files: Option<bool>,
    root: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsPatchOpts {
    replace_all: Option<bool>,
    root: Option<String>,
}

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
    pub files_only: bool,
    pub strict: bool,
    pub lookup: bool,
    pub inline_max_lines: Option<usize>,
    pub rerank: bool,
    pub rerank_top: Option<usize>,
    pub per_file: Option<usize>,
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

/// Isolated QuickJS JavaScript runner exposing the `smg.*` namespace.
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

/// Uniform error returned when a JS script attempts to access an unauthorized `root`.
pub const UNAUTHORIZED_ROOT_ERR: &str = "Access denied: unauthorized workspace root";

pub(crate) fn resolve_target_root(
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

pub(crate) fn format_numbered_lines(content: &str, start_line: usize) -> String {
    smgrep_core::format_numbered_lines(content, start_line)
}
