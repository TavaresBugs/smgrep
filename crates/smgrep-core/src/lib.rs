//! Shared data contracts, multi-repo daemon types, output guardrails, and core traits for `smgrep`.

use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Component, Path, PathBuf};

/// Default byte cap on serialized Code Mode responses and symbol reads (~6,000 tokens).
///
/// This is an `smgrep` payload guard — **not** an MCP protocol limit — designed to protect
/// agent context windows from runaway responses. Override with `SMGREP_MAX_OUTPUT_BYTES`.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 24_576;

/// Returns the active output byte cap from `SMGREP_MAX_OUTPUT_BYTES` or [`DEFAULT_MAX_OUTPUT_BYTES`].
pub fn max_output_bytes_from_env() -> usize {
    std::env::var("SMGREP_MAX_OUTPUT_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_OUTPUT_BYTES)
}

/// Metadata written to the multi-repo daemon auto-discovery file (`daemon.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonDiscoveryInfo {
    pub pid: u32,
    pub host: String,
    pub port: u16,
    pub started_at: u64,
    pub version: String,
    #[serde(default)]
    pub token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_fingerprint: Option<String>,
}

impl DaemonDiscoveryInfo {
    pub fn base_url(&self) -> String {
        let h = self.host.trim();
        if h.contains(':') && !(h.starts_with('[') && h.ends_with(']')) {
            format!("http://[{h}]:{}", self.port)
        } else {
            format!("http://{h}:{}", self.port)
        }
    }
}

/// Health and telemetry payload returned by the multi-repo daemon (`GET /v1/health`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonHealthResponse {
    pub ok: bool,
    pub pid: u32,
    pub host: String,
    pub port: u16,
    pub version: String,
    pub uptime_secs: u64,
    pub active_workspaces: Vec<String>,
    pub loaded_embedders: Vec<String>,
    pub embedder_loads_total: u64,
    pub daemon_idle_secs: u64,
    pub workspace_idle_secs: u64,
    #[serde(default)]
    pub lsp_idle_secs: u64,
    #[serde(default)]
    pub active_lsp_sessions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_fingerprint: Option<String>,
}

/// Individual compiler/LSP diagnostic (`smg.diag`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticItem {
    pub path: String,
    pub line: usize,
    pub col: usize,
    pub severity: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub message: String,
}

/// Options for diagnostic queries (`smg.diag`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagOptions {
    pub severity: Option<String>,
    #[serde(default = "default_diag_limit")]
    pub limit: usize,
}

fn default_diag_limit() -> usize {
    50
}

impl Default for DiagOptions {
    fn default() -> Self {
        Self {
            severity: None,
            limit: default_diag_limit(),
        }
    }
}

/// Per-file edit count returned by `smg.rename`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenameFileEdit {
    pub path: String,
    pub count: usize,
}

/// Flat workspace-wide symbol rename result (`smg.rename`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspRenameResult {
    pub ok: bool,
    pub symbol: String,
    pub new_name: String,
    pub files_changed: usize,
    #[serde(default)]
    pub edits: Vec<RenameFileEdit>,
}

/// Options for `smg.diff({ base?, staged?, path?, patch?, limit? })`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitDiffOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
    #[serde(default)]
    pub staged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default)]
    pub patch: bool,
    #[serde(default = "default_git_diff_limit")]
    pub limit: usize,
}

fn default_git_diff_limit() -> usize {
    30
}

impl Default for GitDiffOptions {
    fn default() -> Self {
        Self {
            base: None,
            staged: false,
            path: None,
            patch: false,
            limit: default_git_diff_limit(),
        }
    }
}

/// Flat changed-file entry in `smg.diff`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitDiffFile {
    pub path: String,
    pub status: String,
    pub added: usize,
    pub deleted: usize,
}

/// Flat skim-first result for `smg.diff`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitDiffResult {
    pub branch: String,
    pub clean: bool,
    pub files: Vec<GitDiffFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch: Option<String>,
}

/// Options for `smg.recent({ limit?, path?, files? })`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitRecentOptions {
    #[serde(default = "default_git_recent_limit")]
    pub limit: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default)]
    pub files: bool,
}

fn default_git_recent_limit() -> usize {
    10
}

impl Default for GitRecentOptions {
    fn default() -> Self {
        Self {
            limit: default_git_recent_limit(),
            path: None,
            files: false,
        }
    }
}

/// Flat recent commit entry returned by `smg.recent`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitCommitEntry {
    pub hash: String,
    pub date: String,
    pub author: String,
    pub subject: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatchOptions {
    #[serde(default)]
    pub replace_all: bool,
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Flat result for surgical literal patching (`smg.patch`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatchResult {
    pub ok: bool,
    pub path: String,
    pub replacements: usize,
    pub lines_changed: usize,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub diff: String,
    #[serde(skip_serializing_if = "is_zero_usize", default)]
    pub syntax_errors_delta: usize,
}

/// Flat result for Tree-sitter symbol editing (`smg.edit`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspEditResult {
    pub ok: bool,
    pub path: String,
    pub symbol: String,
    pub lines_changed: usize,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub diff: String,
    #[serde(skip_serializing_if = "is_zero_usize", default)]
    pub syntax_errors_delta: usize,
}

/// Multi-repository HTTP request envelope (every endpoint takes `root`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceRequest<T> {
    pub root: PathBuf,
    #[serde(flatten)]
    pub payload: T,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RegexContextLine {
    pub line: usize,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegexOptions {
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paths: Vec<String>,
    pub glob: Option<String>,
    #[serde(default)]
    pub case_insensitive: bool,
    #[serde(default)]
    pub word_regexp: bool,
    #[serde(default)]
    pub fixed_strings: bool,
    #[serde(default)]
    pub files_with_matches: bool,
    #[serde(default)]
    pub before_context: usize,
    #[serde(default)]
    pub after_context: usize,
    #[serde(default = "default_regex_limit")]
    pub limit: usize,
}

impl RegexOptions {
    /// Returns normalized, deduplicated non-empty target path filters (`path` + `paths`).
    pub fn effective_paths(&self) -> Vec<String> {
        let mut out = Vec::new();
        for raw in self
            .path
            .iter()
            .chain(self.paths.iter())
            .map(String::as_str)
        {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed == "." {
                continue;
            }
            if !out.iter().any(|existing| existing == trimmed) {
                out.push(trimmed.to_string());
            }
        }
        out
    }
}

impl Default for RegexOptions {
    fn default() -> Self {
        Self {
            path: None,
            paths: Vec::new(),
            glob: None,
            case_insensitive: false,
            word_regexp: false,
            fixed_strings: false,
            files_with_matches: false,
            before_context: 0,
            after_context: 0,
            limit: default_regex_limit(),
        }
    }
}

fn default_regex_limit() -> usize {
    20
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RegexMatch {
    pub path: String,
    pub line: usize,
    pub column: usize,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol_range: Option<[usize; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub before: Vec<RegexContextLine>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub after: Vec<RegexContextLine>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanReport {
    pub ok: bool,
    pub removed: bool,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilesOptions {
    pub glob: Option<String>,
    pub path: Option<String>,
    #[serde(default = "default_files_limit")]
    pub limit: usize,
}

fn default_files_limit() -> usize {
    200
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileEntry {
    pub path: String,
    pub size_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
}

/// Flexible scope filter for `smg.search`:
/// accepts either a single `string` (e.g. `"crates/"`, `"!docs/"`) or a `string[]` list
/// (e.g. `["src/", "lib/"]`, `["src/", "!src/generated/"]`). Each entry may also be a
/// comma-separated list (`"src,lib"`), as in `--path src,lib`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum PathFilter {
    Single(String),
    Multiple(Vec<String>),
}

impl PathFilter {
    pub fn to_patterns(&self) -> Vec<String> {
        let entries = match self {
            PathFilter::Single(s) => std::slice::from_ref(s),
            PathFilter::Multiple(v) => v.as_slice(),
        };
        entries
            .iter()
            .flat_map(|entry| entry.split(','))
            .map(str::trim)
            .filter(|part| !part.is_empty() && *part != ".")
            .map(str::to_string)
            .collect()
    }

    pub fn from_vec(mut v: Vec<String>) -> Option<Self> {
        v.retain(|s| !s.trim().is_empty());
        match v.len() {
            0 => None,
            1 => Some(PathFilter::Single(v.remove(0))),
            _ => Some(PathFilter::Multiple(v)),
        }
    }
}

impl From<String> for PathFilter {
    fn from(s: String) -> Self {
        PathFilter::Single(s)
    }
}

impl From<&str> for PathFilter {
    fn from(s: &str) -> Self {
        PathFilter::Single(s.to_string())
    }
}

impl From<Vec<String>> for PathFilter {
    fn from(v: Vec<String>) -> Self {
        PathFilter::Multiple(v)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    #[default]
    Hybrid,
    Sem,
    Lex,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchOptions {
    pub path: Option<PathFilter>,
    #[serde(default)]
    pub mode: SearchMode,
    /// Skim-first by default (`mgrep` style): omits full chunk bodies.
    #[serde(default)]
    pub content: bool,
    #[serde(default = "default_per_file")]
    pub per_file: usize,
    #[serde(default = "default_search_limit")]
    pub limit: usize,
    /// Applies adaptive score cutoff (`match_pct >= 48%`), always preserving at least 1 hit.
    #[serde(default)]
    pub strict: bool,
    /// When set, includes a centered `N`-line snippet around the sensitive anchor region.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snippet_lines: Option<usize>,
    /// Extra terms/symbols used to center the sliding `--snippet` window.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub snippet_terms: Vec<String>,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            path: None,
            mode: SearchMode::Hybrid,
            content: false,
            per_file: default_per_file(),
            limit: default_search_limit(),
            strict: false,
            snippet_lines: None,
            snippet_terms: Vec::new(),
        }
    }
}

fn default_per_file() -> usize {
    0
}

fn default_search_limit() -> usize {
    8
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    pub score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_pct: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

/// Formats a compact header for a code/text search hit:
/// `./path:start-end (NL) [sym] (XX.X%)` (or `(0.xxx)` when `match_pct` is absent).
pub fn format_search_hit_header(
    path: &str,
    start_line: usize,
    end_line: usize,
    symbol: Option<&str>,
    score: f32,
    match_pct: Option<f32>,
) -> String {
    let display_path = if path.starts_with("./") {
        path.to_string()
    } else {
        format!("./{path}")
    };
    let len_tag = if start_line > 0 && end_line >= start_line {
        format!(" ({}L)", end_line.saturating_sub(start_line) + 1)
    } else {
        String::new()
    };
    let sym_tag = symbol
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| format!(" [{s}]"))
        .unwrap_or_default();
    if let Some(pct) = match_pct {
        format!("{display_path}:{start_line}-{end_line}{len_tag}{sym_tag} ({pct:.1}%)")
    } else {
        format!("{display_path}:{start_line}-{end_line}{len_tag}{sym_tag} ({score:.3})")
    }
}

/// Formats visual (`visual:image` / `visual:pdf_page`) or audio (`audio:clip`) hits without emitting binary snippets.
/// Returns `None` for normal text/code hits.
pub fn format_visual_hit_header(
    path: &str,
    start_line: usize,
    symbol: Option<&str>,
    signature: Option<&str>,
    kind: Option<&str>,
    score: f32,
    match_pct: Option<f32>,
) -> Option<String> {
    let display_path = if path.starts_with("./") {
        path.to_string()
    } else {
        format!("./{path}")
    };
    let score_label = if let Some(pct) = match_pct {
        format!("{pct:.1}%")
    } else {
        format!("{score:.3}")
    };
    match kind {
        Some("visual:pdf_page") => Some(format!(
            "{display_path} [page {start_line}, visual] ({score_label})"
        )),
        Some("visual:image") => {
            let dims = signature
                .or(symbol)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            match dims {
                Some(d) => Some(format!("{display_path} [visual {d}] ({score_label})")),
                None => Some(format!("{display_path} [visual] ({score_label})")),
            }
        }
        Some("audio:clip") => {
            let start_min = start_line / 60;
            let start_sec = start_line % 60;
            let end_min = match_line_end_or_start(symbol, start_line) / 60;
            let end_sec = match_line_end_or_start(symbol, start_line) % 60;
            Some(format!(
                "{display_path} [{start_min:02}:{start_sec:02}-{end_min:02}:{end_sec:02}, audio] ({score_label})"
            ))
        }
        _ => None,
    }
}

fn match_line_end_or_start(symbol: Option<&str>, fallback: usize) -> usize {
    symbol
        .and_then(|s| s.rsplit('-').next())
        .and_then(|end| end.trim().parse::<usize>().ok())
        .unwrap_or(fallback)
}

/// Formats a compact enclosing AST symbol tag for regex matches (e.g. `[function foo L10-42] (33L)`).
pub fn format_match_symbol_tag(
    symbol: Option<&str>,
    kind: Option<&str>,
    range: Option<[usize; 2]>,
) -> Option<String> {
    let sym = symbol.map(str::trim).filter(|s| !s.is_empty())?;
    let kind_prefix = kind
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .map(|k| format!("{k} "))
        .unwrap_or_default();
    let (range_suffix, span_suffix) = match range {
        Some([start, end]) if start > 0 && end >= start => (
            format!(" L{start}-{end}"),
            format!(" ({}L)", end - start + 1),
        ),
        _ => (String::new(), String::new()),
    };
    Some(format!("[{kind_prefix}{sym}{range_suffix}]{span_suffix}"))
}

/// Returns `true` if a lowercased relative workspace path points to tests or specs.
pub fn is_test_rel_path(lower_path: &str) -> bool {
    let base = lower_path.rsplit('/').next().unwrap_or(lower_path);
    lower_path == "tests.rs"
        || lower_path.ends_with("/tests.rs")
        || lower_path.starts_with("tests/")
        || lower_path.starts_with("test/")
        || lower_path.starts_with("e2e/")
        || lower_path.starts_with("__tests__/")
        || lower_path.contains("/tests/")
        || lower_path.contains("/test/")
        || lower_path.contains("/e2e/")
        || lower_path.contains("/__tests__/")
        || lower_path.contains("_test.")
        || lower_path.contains("_spec.")
        || lower_path.contains(".test.")
        || lower_path.contains(".spec.")
        || (base.starts_with("test_") && base.ends_with(".py"))
}

fn is_camel_test_filename(rel_path: &str) -> bool {
    let base = rel_path.rsplit('/').next().unwrap_or(rel_path);
    for ext in [".java", ".kt", ".kts", ".cs"] {
        if let Some(stem) = base.strip_suffix(ext) {
            return stem.ends_with("Test") || stem.ends_with("Tests");
        }
    }
    false
}

/// Returns `true` if a lowercased relative workspace path points to structured data or notebooks.
pub fn is_data_rel_path(lower_path: &str) -> bool {
    lower_path.ends_with(".json")
        || lower_path.ends_with(".jsonl")
        || lower_path.ends_with(".tsv")
        || lower_path.ends_with(".csv")
        || lower_path.ends_with(".ipynb")
}

/// Returns `true` if a lowercased relative workspace path points to legal/packaging boilerplate
/// (`LICENSE`, `LICENSE.txt`, `COPYING`, `COPYING.LESSER`, `NOTICE.md`, `MANIFEST.in`)
/// without demoting source files like `src/license.rs` or `src/notice.py`.
pub fn is_boilerplate_rel_path(lower_path: &str) -> bool {
    const LEGAL_EXTS: &[&str] = &[
        "txt",
        "md",
        "rst",
        "adoc",
        "html",
        "pdf",
        "apache",
        "mit",
        "bsd",
        "lesser",
        "gpl",
        "lgpl",
        "agpl",
        "mpl",
        "isc",
        "unlicense",
    ];
    let base = lower_path.rsplit('/').next().unwrap_or(lower_path);
    if matches!(base, "license" | "copying" | "notice" | "manifest.in") {
        return true;
    }
    for prefix in ["license.", "copying.", "notice."] {
        if let Some(ext) = base.strip_prefix(prefix) {
            return LEGAL_EXTS.contains(&ext);
        }
    }
    false
}

/// Returns `true` if a lowercased relative workspace path points to a config file
/// (`.toml`, `.cfg`, `.ini`) that should rank below production code without being ignored.
pub fn is_config_rel_path(lower_path: &str) -> bool {
    lower_path.ends_with(".toml") || lower_path.ends_with(".cfg") || lower_path.ends_with(".ini")
}

/// Classifies a relative workspace path into search priority tiers:
/// `0` = production/source code, `1` = tests/specs/fixtures/configs, `2` = docs/data/boilerplate.
pub fn path_search_tier(rel_path: &str) -> u8 {
    let lower = rel_path.to_ascii_lowercase();
    if lower.ends_with(".md")
        || lower.ends_with(".mdx")
        || lower.starts_with("docs/")
        || lower.contains("/docs/")
        || is_data_rel_path(&lower)
        || is_boilerplate_rel_path(&lower)
    {
        return 2;
    }
    if is_test_rel_path(&lower)
        || is_camel_test_filename(rel_path)
        || lower.starts_with("fixtures/")
        || lower.starts_with("__fixtures__/")
        || lower.contains("/fixtures/")
        || lower.contains("/__fixtures__/")
        || is_config_rel_path(&lower)
    {
        return 1;
    }
    0
}

/// Infers a clean Markdown code-fence language tag from a workspace file path.
pub fn fence_lang_from_path(path: &str) -> &'static str {
    let ext = path
        .rsplit('.')
        .next()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "ts" | "mts" | "cts" => "ts",
        "tsx" => "tsx",
        "js" | "mjs" | "cjs" => "js",
        "jsx" => "jsx",
        "rs" => "rs",
        "py" | "pyi" => "py",
        "go" => "go",
        "java" => "java",
        "kt" | "kts" => "kotlin",
        "cs" => "csharp",
        "c" | "h" => "c",
        "cpp" | "hpp" | "cc" | "cxx" => "cpp",
        "rb" => "rb",
        "php" => "php",
        "sh" | "bash" | "zsh" => "bash",
        "json" => "json",
        "toml" => "toml",
        "yaml" | "yml" => "yaml",
        "md" | "markdown" => "md",
        "css" | "scss" => "css",
        "html" | "htm" => "html",
        "sql" => "sql",
        _ => "",
    }
}

/// Formats source lines with right-aligned 1-indexed `{line:>w} | ` prefixes.
pub fn format_numbered_lines(content: &str, start_line: usize) -> String {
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

/// Formats a compact 1-line status summary shared by CLI `status` and MCP `smg.status`.
pub fn format_status_line(
    ready: bool,
    model: &str,
    dims: usize,
    files: usize,
    chunks: usize,
    size_mb: f64,
) -> String {
    format_status_line_with_stale(ready, model, dims, files, chunks, size_mb, 0)
}

/// Formats a compact 1-line status summary with optional stale-file count warning.
pub fn format_status_line_with_stale(
    ready: bool,
    model: &str,
    dims: usize,
    files: usize,
    chunks: usize,
    size_mb: f64,
    stale_files: usize,
) -> String {
    let ready_label = if ready { "ready" } else { "not-ready" };
    let base = format!(
        "{ready_label} | model={model} ({dims}d) | files={files} | chunks={chunks} | index={size_mb:.1}MB"
    );
    if stale_files > 0 {
        format!("{base} | stale={stale_files} (reindex needed: smgrep index)")
    } else {
        base
    }
}

/// Formats the status line of an index built with a model this version does not ship. A plain
/// `smgrep index` cannot refresh it, so only the command that rebuilds it is suggested.
pub fn format_unsupported_model_status_line(
    model: &str,
    dims: usize,
    files: usize,
    chunks: usize,
    size_mb: f64,
) -> String {
    let base = format_status_line(false, model, dims, files, chunks, size_mb);
    format!("{base} | unsupported model (rebuild needed: smgrep index --switch-model)")
}

/// Formats an `IndexStatus` using the shared compact status line.
pub fn format_index_status(status: &IndexStatus) -> String {
    let size_mb = ((status.index_size_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0;
    if status.unsupported_model {
        return format_unsupported_model_status_line(
            &status.model,
            status.dimensions,
            status.indexed_files,
            status.indexed_chunks,
            size_mb,
        );
    }
    format_status_line_with_stale(
        status.ready,
        &status.model,
        status.dimensions,
        status.indexed_files,
        status.indexed_chunks,
        size_mb,
        status.stale_files,
    )
}

/// Formats aligned symbol outline rows (`{start}-{end} | {signature_or_kind_name}`).
pub fn format_symbol_outline_rows(symbols: &[SymbolOutline]) -> String {
    let max_width = symbols
        .iter()
        .map(|s| format!("{}-{}", s.start_line, s.end_line).len())
        .max()
        .unwrap_or(1);
    symbols
        .iter()
        .map(|s| {
            let range = format!("{}-{}", s.start_line, s.end_line);
            let label = s
                .signature
                .as_deref()
                .map(str::trim)
                .filter(|sig| !sig.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("{} {}", s.kind, s.name));
            format!("{range:>max_width$} | {label}")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Formats a single commit entry consistently across CLI `recent` and MCP `smg.recent`.
pub fn format_git_commit_entry(
    hash: &str,
    date: &str,
    author: &str,
    subject: &str,
    files: &[&str],
) -> String {
    let mut out = format!("{hash} {date} {author} | {subject}");
    if !files.is_empty() {
        let shown: Vec<&str> = files.iter().take(8).copied().collect();
        let suffix = if files.len() > 8 {
            format!(" (+{} more)", files.len() - 8)
        } else {
            String::new()
        };
        out.push_str(&format!("\n  files: {}{}", shown.join(", "), suffix));
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolOutline {
    pub name: String,
    pub kind: String,
    pub start_line: usize,
    pub end_line: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
}

/// Result of surgical AST symbol read (`smg.read(path, sym)` / `smgrep symbol`).
///
/// Has no artificial 150-line cap when `max_lines` is `None`; payload size is guarded by
/// `SMGREP_MAX_OUTPUT_BYTES` (default [`DEFAULT_MAX_OUTPUT_BYTES`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReadSymbolResult {
    pub path: String,
    pub symbol: String,
    pub kind: String,
    pub start: usize,
    pub end: usize,
    pub total_lines: usize,
    pub truncated: bool,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStatus {
    pub ready: bool,
    pub model: String,
    pub dimensions: usize,
    pub indexed_files: usize,
    pub indexed_chunks: usize,
    pub index_size_bytes: u64,
    #[serde(default)]
    pub stale_files: usize,
    /// The index was built with a model this version does not ship, so it must be rebuilt.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unsupported_model: bool,
}

/// Primary workspace engine interface (in-process or via the multi-repo HTTP daemon).
#[async_trait]
pub trait CodeEngine: Send + Sync {
    async fn regex(&self, pattern: &str, opts: RegexOptions) -> Result<Vec<RegexMatch>>;
    async fn files(&self, opts: FilesOptions) -> Result<Vec<FileEntry>>;
    async fn search(&self, query: &str, opts: SearchOptions) -> Result<Vec<SearchHit>>;
    async fn outline(&self, path: &str) -> Result<Vec<SymbolOutline>>;
    async fn read(&self, path: &str, start_line: usize, end_line: usize) -> Result<String>;
    async fn status(&self) -> Result<IndexStatus>;
}

/// Normalizes a path to forward-slash relative form (portable across Linux, macOS, and Windows).
pub fn normalize_rel_path(workspace_root: &Path, target: &Path) -> Result<String> {
    let rel = target.strip_prefix(workspace_root).unwrap_or(target);
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(s) => parts.push(s.to_string_lossy().to_string()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                anyhow::bail!("Path outside workspace is not allowed")
            }
        }
    }
    Ok(parts.join("/"))
}

/// Uniform error message for any workspace escape attempt (prevents existence oracles).
pub const WORKSPACE_ESCAPE_ERR: &str = "Access denied: path outside workspace root";

/// Structured error returned by the canonical workspace path validator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkspacePathError {
    /// Lexical escape attempt (`..`, absolute path, Windows drive, NUL) or external/broken symlink.
    Escape,
    /// Lexically and symlink-valid path inside the workspace that does not exist on disk.
    NotFound { rel: String },
    /// Invalid or inaccessible workspace root.
    InvalidWorkspace(String),
}

impl std::fmt::Display for WorkspacePathError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorkspacePathError::Escape => write!(f, "{WORKSPACE_ESCAPE_ERR}"),
            WorkspacePathError::NotFound { rel } => write!(f, "File not found: {rel}."),
            WorkspacePathError::InvalidWorkspace(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for WorkspacePathError {}

/// Pure lexical validation BEFORE any filesystem syscall (`stat`/`lstat`/`canonicalize`).
///
/// Rejects `..` (`Component::ParentDir`), absolute paths (`/` or `\`), Windows drive/UNC prefixes
/// (`C:\`, `\\?\`, UNC), and NUL bytes with one uniform error (zero existence oracle),
/// while preserving legitimate filenames containing `..` such as `a..b.rs`.
pub fn validate_rel_path_lexical(raw: &str) -> Result<PathBuf> {
    if raw.contains('\0') {
        anyhow::bail!("{WORKSPACE_ESCAPE_ERR}");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("{WORKSPACE_ESCAPE_ERR}");
    }

    let bytes = trimmed.as_bytes();
    // Block Unix/Windows absolute paths, UNC (\server, //server), and extended-length (\?\)
    if trimmed.starts_with('/') || trimmed.starts_with('\\') {
        anyhow::bail!("{WORKSPACE_ESCAPE_ERR}");
    }
    // Block Windows drive prefixes (e.g. C:\foo, D:bar) on any OS
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        anyhow::bail!("{WORKSPACE_ESCAPE_ERR}");
    }

    // Check native std::path components
    for comp in Path::new(trimmed).components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            anyhow::bail!("{WORKSPACE_ESCAPE_ERR}");
        }
    }

    // Separator-agnostic check (`/` and `\`) to block `..\foo` on Linux/macOS too
    let mut clean = PathBuf::new();
    for seg in trimmed.split(['/', '\\']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            anyhow::bail!("{WORKSPACE_ESCAPE_ERR}");
        }
        clean.push(seg);
    }

    Ok(clean)
}

/// Resolves a relative path inside the workspace through the single canonical validator:
/// 1. Pure lexical check before any syscall (closes existence oracle);
/// 2. Symlink checks on every ancestor component and the target (external or broken symlinks
///    return the exact same `WorkspacePathError::Escape`);
/// 3. Returns `WorkspacePathError::NotFound` only when the file does not exist inside the workspace.
pub fn resolve_workspace_path_checked(
    workspace_root: &Path,
    raw: &str,
) -> std::result::Result<PathBuf, WorkspacePathError> {
    let clean_rel = validate_rel_path_lexical(raw).map_err(|_| WorkspacePathError::Escape)?;
    let canon_root = workspace_root.canonicalize().map_err(|e| {
        WorkspacePathError::InvalidWorkspace(format!(
            "Invalid workspace '{}': {e}",
            workspace_root.display()
        ))
    })?;

    if clean_rel.as_os_str().is_empty() {
        return Ok(canon_root);
    }

    // Validate each ancestor component to prevent directory symlink escape even if target does not exist
    let mut cur = canon_root.clone();
    for comp in clean_rel.components() {
        cur.push(comp);
        if let Ok(meta) = std::fs::symlink_metadata(&cur) {
            if meta.file_type().is_symlink() {
                let target = cur.canonicalize().map_err(|_| WorkspacePathError::Escape)?;
                if !target.starts_with(&canon_root) {
                    return Err(WorkspacePathError::Escape);
                }
            }
        }
    }

    let candidate = canon_root.join(&clean_rel);
    if candidate.symlink_metadata().is_ok() {
        let canon_target = candidate
            .canonicalize()
            .map_err(|_| WorkspacePathError::Escape)?;
        if !canon_target.starts_with(&canon_root) {
            return Err(WorkspacePathError::Escape);
        }
        return Ok(canon_target);
    }

    let rel_display = clean_rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().to_string()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/");
    Err(WorkspacePathError::NotFound { rel: rel_display })
}

/// Resolves a relative path inside the workspace while preventing path traversal and existence oracles.
pub fn resolve_workspace_path(workspace_root: &Path, rel: &str) -> Result<PathBuf> {
    resolve_workspace_path_checked(workspace_root, rel).map_err(|e| anyhow::anyhow!("{e}"))
}

/// Recursively strips `null` keys, empty strings, and empty arrays.
pub fn strip_empty_json(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let cleaned = map
                .into_iter()
                .filter_map(|(k, v)| {
                    let v = strip_empty_json(v);
                    match &v {
                        Value::Null => None,
                        Value::String(s) if s.is_empty() => None,
                        Value::Array(a) if a.is_empty() => None,
                        _ => Some((k, v)),
                    }
                })
                .collect();
            Value::Object(cleaned)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(strip_empty_json).collect()),
        other => other,
    }
}

fn split_symbol_pair(tok: &str) -> Option<(&str, Vec<String>)> {
    // Scan from the right for a single `:` not belonging to a Rust `::` qualifier.
    let bytes = tok.as_bytes();
    let mut split_at = None;
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        if bytes[i] == b':' {
            let prev_colon = i > 0 && bytes[i - 1] == b':';
            let next_colon = i + 1 < bytes.len() && bytes[i + 1] == b':';
            if !prev_colon && !next_colon {
                split_at = Some(i);
                break;
            }
        }
    }
    let idx = split_at?;
    let path = &tok[..idx];
    let rest = &tok[idx + 1..];
    // Avoid splitting a bare Windows drive prefix like `C:\foo.ts` without `:sym`.
    if path.len() == 1 && rest.starts_with(['\\', '/']) {
        return None;
    }
    let syms: Vec<String> = rest
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    if path.is_empty() || syms.is_empty() {
        return None;
    }
    Some((path, syms))
}

/// Parses either multi-file `path:sym1,sym2` pairs or single-file `<path> <sym1> <sym2>...` args
/// into grouped `(path, symbols)` targets.
pub fn parse_symbol_targets(tokens: &[String]) -> Result<Vec<(String, Vec<String>)>> {
    if tokens.is_empty() {
        anyhow::bail!("symbol: expected `<path>:<sym>[,<sym2>...]` or `<path> <sym1> [<sym2>...]`");
    }

    let any_colon = tokens.iter().any(|t| split_symbol_pair(t).is_some());
    if any_colon {
        let mut grouped: Vec<(String, Vec<String>)> = Vec::new();
        for tok in tokens {
            let (path, syms) = split_symbol_pair(tok).ok_or_else(|| {
                anyhow::anyhow!(
                    "symbol: invalid target `{tok}`; expected `<path>:<sym>[,<sym2>...]` when using multi-file syntax"
                )
            })?;
            if let Some((_, existing)) = grouped.iter_mut().find(|(p, _)| p == path) {
                for s in syms {
                    if !existing.contains(&s) {
                        existing.push(s);
                    }
                }
            } else {
                grouped.push((path.to_string(), syms));
            }
        }
        return Ok(grouped);
    }

    if tokens.len() < 2 {
        anyhow::bail!(
            "symbol: expected `<path>:<sym>` or `<path> <sym1> [<sym2>...]`, got `{}`",
            tokens[0]
        );
    }
    let mut syms = Vec::new();
    for s in &tokens[1..] {
        let trimmed = s.trim();
        if !trimmed.is_empty() && !syms.iter().any(|x| x == trimmed) {
            syms.push(trimmed.to_string());
        }
    }
    if syms.is_empty() {
        anyhow::bail!("symbol: expected at least one non-empty symbol name");
    }
    Ok(vec![(tokens[0].clone(), syms)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_strips_empty_and_truncates() {
        let v = serde_json::json!({
            "ok": true,
            "emptyStr": "",
            "emptyArr": [],
            "nothing": null
        });
        let out = serde_json::to_string(&strip_empty_json(v)).unwrap();
        assert_eq!(out, r#"{"ok":true}"#);
    }

    #[test]
    fn formats_audio_hit_headers_as_mmss_spans() {
        let out = format_visual_hit_header(
            "calls/reuniao.mp3",
            30,
            Some("30-60"),
            Some("16000Hz"),
            Some("audio:clip"),
            0.91,
            Some(89.1),
        )
        .unwrap();
        assert_eq!(out, "./calls/reuniao.mp3 [00:30-01:00, audio] (89.1%)");
    }

    #[test]
    fn normalize_rel_path_enforces_slash_and_blocks_parent() {
        let root = Path::new("/tmp/workspace");
        let nested = Path::new("/tmp/workspace/src/engine/read.rs");
        assert_eq!(
            normalize_rel_path(root, nested).unwrap(),
            "src/engine/read.rs"
        );

        let escape = Path::new("../etc/passwd");
        assert!(normalize_rel_path(root, escape).is_err());

        // P1 #16: absolute paths outside workspace must be rejected, not stripped.
        assert!(
            normalize_rel_path(root, Path::new("/etc/passwd")).is_err(),
            "out-of-workspace absolute path must fail"
        );
        #[cfg(windows)]
        assert!(normalize_rel_path(root, Path::new(r"C:\Windows\System32\drivers")).is_err());
        // Valid relative paths without RootDir/Prefix remain allowed.
        assert_eq!(
            normalize_rel_path(root, Path::new("src/main.rs")).unwrap(),
            "src/main.rs"
        );
    }

    #[test]
    fn validate_rel_path_lexical_rejects_escapes_and_allows_double_dots_in_name() {
        let legitimate = validate_rel_path_lexical("a..b.rs").expect("a..b.rs should be valid");
        assert_eq!(legitimate, PathBuf::from("a..b.rs"));

        let nested_legitimate =
            validate_rel_path_lexical("src/a..b.rs").expect("src/a..b.rs should be valid");
        assert_eq!(nested_legitimate, PathBuf::from("src").join("a..b.rs"));

        for rejected in [
            "..",
            "a/../b",
            r"..\x",
            "/etc/passwd",
            r"\srv\x",
            r"C:\x",
            "D:bar",
            "foo\0bar",
            "\0",
            "",
            "   ",
        ] {
            let err = validate_rel_path_lexical(rejected)
                .expect_err(&format!("input '{rejected:?}' must be rejected"));
            assert_eq!(
                err.to_string(),
                WORKSPACE_ESCAPE_ERR,
                "unexpected error message for '{rejected:?}'"
            );
        }
    }

    #[test]
    fn resolve_workspace_path_checked_enforces_oracle_free_errors() {
        let ws = tempfile::tempdir().unwrap();
        let ws_canon = ws.path().canonicalize().unwrap();
        std::fs::write(ws.path().join("a..b.rs"), "fn double_dot() {}\n").unwrap();

        let ok = resolve_workspace_path_checked(ws.path(), "a..b.rs").unwrap();
        assert_eq!(ok, ws_canon.join("a..b.rs"));

        for escape_input in [
            "..",
            "a/../b",
            "/etc/passwd",
            r"\srv\x",
            r"C:\x",
            "D:bar",
            "a\0b.rs",
            "",
            "   ",
        ] {
            let err = resolve_workspace_path_checked(ws.path(), escape_input)
                .expect_err(&format!("input '{escape_input:?}' must return Escape"));
            assert_eq!(err, WorkspacePathError::Escape);
            assert_eq!(err.to_string(), WORKSPACE_ESCAPE_ERR);
        }

        let missing = resolve_workspace_path_checked(ws.path(), "src/does_not_exist.rs")
            .expect_err("missing in-workspace file must return NotFound");
        assert_eq!(
            missing,
            WorkspacePathError::NotFound {
                rel: "src/does_not_exist.rs".to_string()
            }
        );
    }

    #[cfg(unix)]
    #[test]
    fn resolve_workspace_path_checked_handles_unix_symlinks() {
        use std::os::unix::fs::symlink;

        let ws = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let ws_canon = ws.path().canonicalize().unwrap();

        let inside_target = ws.path().join("real.rs");
        std::fs::write(&inside_target, "pub fn inside() {}\n").unwrap();

        let outside_target = outside.path().join("secret.txt");
        std::fs::write(&outside_target, "secret\n").unwrap();

        let outside_dir = outside.path().join("ext_dir");
        std::fs::create_dir_all(&outside_dir).unwrap();

        let inside_link = ws.path().join("inside_link.rs");
        symlink(&inside_target, &inside_link).unwrap();

        let outside_link = ws.path().join("outside_link.rs");
        symlink(&outside_target, &outside_link).unwrap();

        let broken_link = ws.path().join("broken_link.rs");
        symlink(ws.path().join("missing_target.rs"), &broken_link).unwrap();

        let dir_escape_link = ws.path().join("ext_dir_link");
        symlink(&outside_dir, &dir_escape_link).unwrap();

        let resolved_inside = resolve_workspace_path_checked(ws.path(), "inside_link.rs")
            .expect("internal symlink should resolve cleanly");
        assert_eq!(resolved_inside, ws_canon.join("real.rs"));

        let escape_err = resolve_workspace_path_checked(ws.path(), "outside_link.rs")
            .expect_err("external symlink must fail with Escape");
        assert_eq!(escape_err, WorkspacePathError::Escape);

        let broken_err = resolve_workspace_path_checked(ws.path(), "broken_link.rs")
            .expect_err("broken symlink must fail with Escape (no existence oracle)");
        assert_eq!(broken_err, WorkspacePathError::Escape);
        assert_eq!(broken_err.to_string(), escape_err.to_string());
        assert_eq!(broken_err.to_string(), WORKSPACE_ESCAPE_ERR);

        let dir_escape_err =
            resolve_workspace_path_checked(ws.path(), "ext_dir_link/nonexistent.txt")
                .expect_err("symlinked external ancestor dir must fail with Escape");
        assert_eq!(dir_escape_err, WorkspacePathError::Escape);
    }

    #[test]
    fn parse_symbol_targets_handles_multi_file_pairs_and_single_file_list() {
        let multi = parse_symbol_targets(&[
            "src/a.ts:fnA,fnB".into(),
            "src/b.ts:fnC".into(),
            "src/a.ts:fnB,fnD".into(),
        ])
        .unwrap();
        assert_eq!(
            multi,
            vec![
                (
                    "src/a.ts".into(),
                    vec!["fnA".into(), "fnB".into(), "fnD".into()]
                ),
                ("src/b.ts".into(), vec!["fnC".into()]),
            ]
        );

        let single =
            parse_symbol_targets(&["src/a.ts".into(), "fnA".into(), "fnB".into()]).unwrap();
        assert_eq!(
            single,
            vec![("src/a.ts".into(), vec!["fnA".into(), "fnB".into()])]
        );

        assert!(parse_symbol_targets(&["src/a.ts:fnA".into(), "bareSym".into()]).is_err());
        assert!(parse_symbol_targets(&["src/a.ts".into()]).is_err());
    }

    #[test]
    fn path_search_tier_demotes_boilerplate_and_configs_without_hitting_code_or_build() {
        for p in [
            "LICENSE",
            "LICENSE.txt",
            "LICENSE.md",
            "COPYING",
            "COPYING.LESSER",
            "NOTICE",
            "sub/NOTICE.txt",
            "MANIFEST.in",
        ] {
            assert_eq!(path_search_tier(p), 2, "expected tier 2 for {p}");
        }
        for p in ["pyproject.toml", "setup.cfg", "pytest.ini", "a/b.toml"] {
            assert_eq!(path_search_tier(p), 1, "expected tier 1 for {p}");
        }
        for p in [
            "src/license_validator.py",
            "src/notice_banner.tsx",
            "Dockerfile",
            "Makefile",
            "src/main.rs",
            "contests.rs",
            "src/contests.rs",
        ] {
            assert_eq!(path_search_tier(p), 0, "expected tier 0 for {p}");
        }
        assert!(is_test_rel_path("tests.rs"));
        assert!(is_test_rel_path("crates/engine/src/lsp/tests.rs"));
        assert!(!is_test_rel_path("contests.rs"));
        assert!(!is_test_rel_path("src/contests.rs"));
        assert!(!is_test_rel_path("src/my_tests.rs"));
        assert_eq!(path_search_tier("crates/engine/src/lsp/tests.rs"), 1);

        // P1 #13: source files named license.* / notice.* stay tier 0.
        for p in ["src/license.rs", "src/notice.py", "license.ts", "notice.kt"] {
            assert_eq!(path_search_tier(p), 0, "expected tier 0 for {p}");
        }
        // P1 #14: expanded test/spec/fixture conventions.
        for p in [
            "test_foo.py",
            "pkg/test_auth.py",
            "__tests__/app.tsx",
            "src/__tests__/app.ts",
            "spec/foo_spec.rb",
            "src/FooTest.java",
            "src/FooTests.kt",
            "src/AuthTest.cs",
            "__fixtures__/sample.json",
        ] {
            assert!(
                path_search_tier(p) >= 1,
                "expected non-prod tier (>=1) for {p}, got {}",
                path_search_tier(p)
            );
        }
        for p in ["src/Contest.java", "src/Latest.kt", "src/contest.cs"] {
            assert_eq!(path_search_tier(p), 0, "expected tier 0 for {p}");
        }

        // P1 #31: Rust :: qualifiers stay attached to symbol after single `:`.
        let parsed = parse_symbol_targets(&["src/lib.rs:Foo::bar,Baz::qux".to_string()]).unwrap();
        assert_eq!(
            parsed,
            vec![(
                "src/lib.rs".to_string(),
                vec!["Foo::bar".to_string(), "Baz::qux".to_string()]
            )]
        );
    }

    #[test]
    fn daemon_discovery_base_url_brackets_ipv6_hosts() {
        let mk = |host: &str| DaemonDiscoveryInfo {
            pid: 1,
            host: host.to_string(),
            port: 7878,
            started_at: 0,
            version: "0.1.0".to_string(),
            token: String::new(),
            binary_fingerprint: None,
        };
        assert_eq!(mk("::1").base_url(), "http://[::1]:7878");
        assert_eq!(mk("[::1]").base_url(), "http://[::1]:7878");
        assert_eq!(mk("fe80::1").base_url(), "http://[fe80::1]:7878");
        assert_eq!(mk("127.0.0.1").base_url(), "http://127.0.0.1:7878");
    }
}
