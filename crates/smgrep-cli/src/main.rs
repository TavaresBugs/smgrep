mod doctor;
mod render;

use anyhow::Result;
use clap::{CommandFactory, Parser, Subcommand};
use render::{
    cap_read_end, print_compact_json, print_index_report, render_clean_output, render_diff_output,
    render_files_output, render_init_report, render_outline_outputs, render_read_output,
    render_read_symbol_outputs, render_recent_output, render_regex_output, render_search_hits,
    render_status_output, render_trust_list, render_trust_status,
};
use smgrep_core::{
    resolve_workspace_path_checked, CleanReport, FileEntry, FilesOptions, GitCommitEntry,
    GitDiffOptions, GitDiffResult, GitRecentOptions, IndexStatus, PathFilter, ReadSymbolResult,
    RegexOptions, SearchHit, SearchMode, SearchOptions, SymbolOutline, WorkspacePathError,
};
use smgrep_engine::brief::{execute_brief_search, BriefRenderOptions, MAX_DESCRIPTIONS};
use smgrep_engine::daemon::{
    default_runtime_dir, remove_discovery_force, run_daemon_foreground, DaemonClient, DaemonConfig,
    IndexRequest, DEFAULT_DAEMON_IDLE_SECS, DEFAULT_DAEMON_PORT, DEFAULT_WORKSPACE_IDLE_SECS,
};
use smgrep_engine::index_scope::IndexScope;
use smgrep_engine::lsp::DEFAULT_LSP_IDLE_SECS;
use smgrep_engine::models::resolve_model_spec;
use smgrep_engine::repo_map::{RepoMapOptions, RepoMapResult};
use smgrep_engine::store::{IndexManifest, IndexOptions, IndexReport, INDEX_DIR_NAME};
use smgrep_engine::trust::{
    list_trusted_workspaces, trust_workspace, untrust_workspace, workspace_trust_status,
};
use smgrep_engine::verify::{VerifyOptions, VerifyResult};
use smgrep_engine::LocalEngine;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(clap::Args, Debug, Clone)]
struct SearchArgs {
    /// Hybrid search mode combining BM25 + vectors + RRF (default)
    #[arg(long, conflicts_with_all = ["sem", "lex"])]
    hybrid: bool,
    /// Pure dense vector semantic search (skipping BM25 lexical retrieval)
    #[arg(long, conflicts_with_all = ["hybrid", "lex"])]
    sem: bool,
    /// Pure BM25 lexical search (no embedding model required at query time)
    #[arg(long, conflicts_with_all = ["hybrid", "sem"])]
    lex: bool,
    /// Apply adaptive score cutoff (>= 48% match), preserving at least 1 hit
    #[arg(long)]
    strict: bool,
    /// Print only unique matching file paths
    #[arg(short = 'o', long = "files-only")]
    files_only: bool,
    /// Render a centered N-line anchor snippet around the matching region
    #[arg(long)]
    snippet: Option<usize>,
    /// Include full chunk contents (default: false / skim-first)
    #[arg(short = 'c', long)]
    content: bool,
    /// Maximum hits per file (default: 1 when limit <= 8, otherwise 5)
    #[arg(long)]
    per_file: Option<usize>,
    /// Maximum hits returned (default: 8 for semantic search, 20 with -r)
    #[arg(short = 'm', long)]
    limit: Option<usize>,
    /// Filter results by relative path prefix (repeatable or comma-separated on semantic search; supports !prefix exclusion)
    #[arg(long)]
    path: Vec<String>,
    /// Emit compact JSON array output (default: ./path:start-end (NL) [sym] (XX.X%), ./path [visual ...], or ./path [MM:SS-MM:SS, audio])
    #[arg(long, conflicts_with = "jsonl")]
    json: bool,
    /// Emit streaming JSONL (one JSON object per line)
    #[arg(long, conflicts_with = "json")]
    jsonl: bool,
}

#[derive(clap::Args, Debug, Clone, Default)]
struct RegexFlags {
    /// Case-insensitive regex search
    #[arg(short = 'i', long)]
    case_insensitive: bool,
    /// Show line numbers (always enabled; accepted for grep/rg flag compatibility)
    #[arg(short = 'n', long = "line-number")]
    line_number: bool,
    /// Match whole words only
    #[arg(short = 'w', long = "word-regexp")]
    word_regexp: bool,
    /// Interpret pattern as fixed literal string (no regex metacharacters)
    #[arg(short = 'F', long = "fixed-strings")]
    fixed_strings: bool,
    /// Print only matching file paths
    #[arg(short = 'l', long = "files-with-matches")]
    files_with_matches: bool,
    /// Show NUM lines of context before and after each match
    #[arg(short = 'C', long = "context")]
    context: Option<usize>,
    /// Show NUM lines of context before each match
    #[arg(short = 'B', long = "before-context")]
    before_context: Option<usize>,
    /// Show NUM lines of context after each match
    #[arg(short = 'A', long = "after-context")]
    after_context: Option<usize>,
    /// Glob filter for regex search (e.g. "*.rs")
    #[arg(long)]
    glob: Option<String>,
}

#[derive(Parser)]
#[command(
    name = "smgrep",
    bin_name = "smgrep",
    version,
    about = "Local-first semantic code search CLI & MCP for AI agents",
    subcommand_precedence_over_arg = true
)]
struct Cli {
    /// Workspace root directory (default: current directory)
    #[arg(long, global = true, default_value = ".")]
    root: PathBuf,

    /// Run directly in-process without starting or connecting to the HTTP daemon
    #[arg(long, global = true, default_value_t = false)]
    no_daemon: bool,

    /// Runtime directory for daemon.json (overrides SMGREP_RUNTIME_DIR)
    #[arg(long, global = true, env = "SMGREP_RUNTIME_DIR")]
    runtime_dir: Option<PathBuf>,

    /// What the code does, in your own words. Works best as 2 to 4 descriptions of one target: a question, what it does, keywords, a bug symptom. Prints the code of the best files. With -r/--regex: one pattern, then files or folders
    #[arg(value_name = "QUERY")]
    query: Vec<String>,

    /// Enable built-in deterministic regex search (shortcut for `smgrep regex`)
    #[arg(short = 'r', long = "regex")]
    regex_mode: bool,

    #[command(flatten)]
    rx: RegexFlags,

    #[command(flatten)]
    search: SearchArgs,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
enum McpToolsetArg {
    Hybrid,
    #[default]
    #[value(name = "cli-hybrid")]
    CliHybrid,
    Cli,
}

#[derive(Subcommand)]
enum Commands {
    /// List workspace files respecting .gitignore and .smgrepignore (plus legacy .ckignore/.osgrepignore)
    Files {
        /// Glob pattern filter (e.g. "*.rs")
        #[arg(long)]
        glob: Option<String>,
        /// Restrict listing to a relative file or subdirectory
        #[arg(long)]
        path: Option<String>,
        /// Maximum files returned (default: 200)
        #[arg(long, default_value_t = 200)]
        limit: usize,
        /// Emit compact JSON array output
        #[arg(long)]
        json: bool,
    },
    /// Deterministic regex search (ripgrep / grep-searcher) with compact output
    Regex {
        /// Regular expression pattern (or literal text when -F is set)
        pattern: String,
        /// Restrict search to relative file(s) or subdirector(y/ies)
        #[arg(long)]
        path: Vec<String>,
        /// Optional relative file(s) or subdirector(y/ies)
        paths: Vec<String>,
        #[command(flatten)]
        flags: RegexFlags,
        /// Print only matching file paths (alias for -l)
        #[arg(short = 'o', long = "files-only")]
        files_only: bool,
        /// Maximum matches returned (default: 20)
        #[arg(short = 'm', long, default_value_t = 20)]
        limit: usize,
        /// Emit compact JSON array output
        #[arg(long, conflicts_with = "jsonl")]
        json: bool,
        /// Emit streaming JSONL (one JSON object per line)
        #[arg(long, conflicts_with = "json")]
        jsonl: bool,
    },
    /// Extract AST symbol outline (Tree-sitter + Markdown headings) without loading function bodies
    Outline {
        /// Relative workspace file path(s)
        #[arg(required = true)]
        files: Vec<String>,
        /// Emit compact JSON output
        #[arg(long)]
        json: bool,
    },
    /// Surgical 1-indexed line-range read (capped at 150 lines by default unless --full is set)
    Read {
        /// Relative workspace file path
        file: String,
        /// First 1-indexed line to read
        start_line: usize,
        /// Last 1-indexed line to read (inclusive)
        end_line: usize,
        /// Bypass the 150-line safety cap and print the entire requested range
        #[arg(long, default_value_t = false)]
        full: bool,
        /// Emit compact JSON object output
        #[arg(long)]
        json: bool,
    },
    /// Read one or more complete symbols via AST outline (`<path>:<sym1,sym2>` or `<path> <sym1>...`; no 150-line cap, byte-capped by `SMGREP_MAX_OUTPUT_BYTES`)
    #[command(visible_alias = "symbol")]
    ReadSymbol {
        /// Target `<path>:<sym1,sym2...>` pairs or `<path> <sym1> [<sym2>...]`
        #[arg(required = true)]
        targets: Vec<String>,
        /// Start line hint when multiple overloaded symbols match
        #[arg(long)]
        start_line: Option<usize>,
        /// Optional maximum lines returned per symbol body (omit for full symbol)
        #[arg(long)]
        max_lines: Option<usize>,
        /// Emit compact JSON output
        #[arg(long)]
        json: bool,
    },
    /// Build or incrementally update the workspace index (Tantivy BM25 + Arroy/Heed vectors)
    Index {
        /// Embedding preset (reuses existing index model by default, or embeddinggemma-2-q8-768)
        #[arg(long)]
        model: Option<String>,
        /// Force full reindex ignoring incremental cache
        #[arg(long)]
        force: bool,
        /// Allow switching embedding model by rebuilding the index from scratch
        #[arg(long)]
        switch_model: bool,
        /// Emit compact JSON index report
        #[arg(long)]
        json: bool,
    },
    /// Show workspace index readiness and metadata
    Status {
        /// Emit compact JSON status object
        #[arg(long)]
        json: bool,
    },
    /// Remove the workspace search index (`.smgrep/`) cleanly
    Clean {
        /// Emit compact JSON clean report
        #[arg(long)]
        json: bool,
    },
    /// Semantic search, same as `smgrep "<query>"`: prints code by default; -o, -m, -c, --snippet, --per-file, --strict, --json, --jsonl, or a mode flag print locations
    Search {
        /// What the code does. Works best as 2 to 4 descriptions of one target: a question, what it does, keywords, a bug symptom
        #[arg(required = true)]
        query: Vec<String>,
        #[command(flatten)]
        args: SearchArgs,
    },
    /// Inspect runtime environment (OS/arch, llama-server, mmproj/pdftoppm/ffmpeg media tools, LSP servers, models)
    Doctor {
        /// Emit pretty-printed JSON diagnostics
        #[arg(long)]
        json: bool,
    },
    /// Detect stack + non-code asset floods and generate .smgrepignore and .smgrep.toml
    Init {
        /// Overwrite existing .smgrepignore and .smgrep.toml files
        #[arg(long)]
        force: bool,
        /// Emit compact JSON init report
        #[arg(long)]
        json: bool,
    },
    /// Generate token-bounded AST repository map ranked by import graph centrality
    RepoMap {
        /// Restrict map to a relative directory prefix
        #[arg(long)]
        scope: Option<String>,
        /// Token budget for generated AST map (default: 1500 or .smgrep.toml)
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Emit compact JSON repo-map payload
        #[arg(long)]
        json: bool,
    },
    /// Run .smgrep.toml (or auto-detected) verification commands with compact failure-only output
    Verify {
        /// Override .smgrep.toml [verify].commands with a single shell command
        #[arg(long)]
        cmd: Option<String>,
        /// Run only configured/detected verify commands matching this case-insensitive substring
        #[arg(long, value_name = "PATTERN")]
        filter: Option<String>,
        /// Emit compact JSON verification report
        #[arg(long)]
        json: bool,
    },
    /// Manage the multi-repository HTTP daemon (start | stop | status)
    Daemon {
        #[command(subcommand)]
        action: DaemonAction,
    },
    /// Skim-first Git status summary (or secret-redacted diff with --patch)
    Diff {
        /// Base revision or range (e.g. HEAD~3, main..HEAD)
        #[arg(long)]
        base: Option<String>,
        /// Inspect staged changes (--cached)
        #[arg(long, default_value_t = false)]
        staged: bool,
        /// Restrict diff to a relative file or subdirectory
        #[arg(long)]
        path: Option<String>,
        /// Include full diff hunks (with automatic secret redaction)
        #[arg(long, default_value_t = false)]
        patch: bool,
        /// Maximum changed files listed (default: 30)
        #[arg(long, default_value_t = 30)]
        limit: usize,
        /// Emit compact JSON diff object
        #[arg(long)]
        json: bool,
    },
    /// List recent Git commits for the repository
    Recent {
        /// Number of commits (default: 10, max: 30)
        #[arg(long, default_value_t = 10)]
        limit: usize,
        /// Restrict history to a relative file or subdirectory
        #[arg(long)]
        path: Option<String>,
        /// Include modified files per commit
        #[arg(long, default_value_t = false)]
        files: bool,
        /// Emit compact JSON commits array
        #[arg(long)]
        json: bool,
    },
    /// Start stdio MCP server (`hybrid`: search/grep/execute; `cli`: batched locator; `cli-hybrid`: cli + LSP/edit execute)
    Mcp {
        /// MCP transport mode (only 'stdio' is supported)
        #[arg(long, default_value = "stdio")]
        transport: String,
        /// Additional workspace roots explicitly permitted during MCP sessions (repeatable)
        #[arg(
            long = "allow-root",
            env = "SMGREP_ALLOWED_ROOTS",
            value_delimiter = ','
        )]
        allow_roots: Vec<PathBuf>,
        /// Disable write operations (`smg.patch`, `smg.edit`, `smg.rename`) inside MCP
        #[arg(
            long = "read-only",
            env = "SMGREP_MCP_READ_ONLY",
            default_value_t = false
        )]
        read_only: bool,
        /// Disable `smg.verify` inside MCP
        #[arg(
            long = "no-verify",
            env = "SMGREP_MCP_NO_VERIFY",
            default_value_t = false
        )]
        no_verify: bool,
        /// Select MCP tool surface (`cli-hybrid`: `cli` + LSP `execute`; `cli`: 1 batched locator tool; `hybrid`: 3 older tools)
        #[arg(
            long = "toolset",
            env = "SMGREP_MCP_TOOLSET",
            value_enum,
            default_value_t = McpToolsetArg::CliHybrid
        )]
        toolset: McpToolsetArg,
        /// Include LSP/atomic-edit `execute` tool alongside `--toolset cli`
        #[arg(
            long = "with-lsp",
            env = "SMGREP_MCP_WITH_LSP",
            default_value_t = false
        )]
        with_lsp: bool,
    },
    /// Authorize (or inspect/revoke) execution of repository commands (.smgrep.toml, verify, local LSP)
    Trust {
        /// Revoke trust for the workspace
        #[arg(long, conflicts_with_all = ["list", "status"])]
        revoke: bool,
        /// List all trusted workspaces
        #[arg(long, conflicts_with_all = ["revoke", "status"])]
        list: bool,
        /// Show trust status for the workspace without modifying it
        #[arg(long, conflicts_with_all = ["revoke", "list"])]
        status: bool,
        /// Emit compact JSON output
        #[arg(long)]
        json: bool,
    },
    /// Execute a read-only `&&`-chained cascade batch (shares MCP `cli` behavior: <=150L inline + 0-hit fallback)
    Cli {
        /// Single quoted batch string (or unquoted subcommand tokens)
        #[arg(num_args = 1.., trailing_var_arg = true, allow_hyphen_values = true, required = true)]
        args: Vec<String>,
    },
}

#[derive(Subcommand)]
enum DaemonAction {
    /// Start the multi-repository daemon (background by default, or --foreground)
    Start {
        /// Loopback HTTP port (default: 4444 or SMGREP_PORT)
        #[arg(long, env = "SMGREP_PORT", default_value_t = DEFAULT_DAEMON_PORT)]
        port: u16,
        /// Global idle shutdown timeout in seconds (0 = disabled; default: 1800)
        #[arg(long, default_value_t = DEFAULT_DAEMON_IDLE_SECS)]
        idle_secs: u64,
        /// Idle timeout before closing inactive workspace watchers (default: 600)
        #[arg(long, default_value_t = DEFAULT_WORKSPACE_IDLE_SECS)]
        workspace_idle_secs: u64,
        /// Idle timeout before closing idle on-demand LSP servers (default: 600)
        #[arg(long, env = "SMGREP_LSP_IDLE_SECS", default_value_t = DEFAULT_LSP_IDLE_SECS)]
        lsp_idle_secs: u64,
        /// Keep daemon attached to the current terminal
        #[arg(long, default_value_t = false)]
        foreground: bool,
    },
    /// Gracefully stop the running daemon
    Stop,
    /// Show daemon health, loaded models, and active workspaces
    Status,
}

fn build_verify_options(cmd: Option<String>, filter: Option<String>) -> VerifyOptions {
    VerifyOptions {
        command: cmd,
        filter,
    }
}

fn build_regex_options(
    raw_paths: Vec<String>,
    extra_paths: Vec<String>,
    flags: RegexFlags,
    limit: usize,
) -> RegexOptions {
    let mut all = Vec::new();
    for raw in raw_paths.into_iter().chain(extra_paths) {
        for part in raw.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() || trimmed == "." {
                continue;
            }
            if !all.iter().any(|p| p == trimmed) {
                all.push(trimmed.to_string());
            }
        }
    }
    let (path, paths) = match all.len() {
        0 => (None, Vec::new()),
        1 => (Some(all.remove(0)), Vec::new()),
        _ => (None, all),
    };
    RegexOptions {
        path,
        paths,
        glob: flags.glob,
        case_insensitive: flags.case_insensitive,
        word_regexp: flags.word_regexp,
        fixed_strings: flags.fixed_strings,
        files_with_matches: flags.files_with_matches,
        before_context: flags.before_context.or(flags.context).unwrap_or(0),
        after_context: flags.after_context.or(flags.context).unwrap_or(0),
        limit,
    }
}

fn build_search_options(args: &SearchArgs) -> SearchOptions {
    let mode = if args.lex {
        SearchMode::Lex
    } else if args.sem {
        SearchMode::Sem
    } else {
        SearchMode::Hybrid
    };
    SearchOptions {
        path: PathFilter::from_vec(args.path.clone()),
        mode,
        content: args.content,
        per_file: args.per_file.unwrap_or(0),
        limit: args.limit.unwrap_or(8),
        strict: args.strict,
        snippet_lines: args.snippet,
        snippet_terms: Vec::new(),
    }
}

/// Whether to print code (the default) instead of one location per hit. Any flag that shapes the
/// list of hits keeps the plain list, so scripts and `--json` consumers see no change.
fn wants_brief(args: &SearchArgs) -> bool {
    let plain_list = args.hybrid
        || args.sem
        || args.lex
        || args.strict
        || args.files_only
        || args.content
        || args.json
        || args.jsonl
        || args.snippet.is_some()
        || args.per_file.is_some()
        || args.limit.is_some();
    !plain_list
}

fn single_query(mut queries: Vec<String>, hint: &str) -> Result<String> {
    if queries.len() > 1 {
        anyhow::bail!("{} queries given, but {hint}", queries.len());
    }
    queries
        .pop()
        .ok_or_else(|| anyhow::anyhow!("a query is required"))
}

/// Reads `-r "pattern" src lib` as `grep` does: the pattern, then files or folders.
fn split_regex_args(root: &Path, mut args: Vec<String>) -> Result<(String, Vec<String>)> {
    let paths = args.split_off(1.min(args.len()));
    let pattern = single_query(args, "-r takes one pattern")?;
    for path in paths.iter().flat_map(|p| p.split(',')).map(str::trim) {
        if let Err(WorkspacePathError::NotFound { .. }) = resolve_workspace_path_checked(root, path)
        {
            anyhow::bail!(
                "no file or folder named `{path}`. -r takes one pattern, then paths; for several patterns, use \"a|b\""
            );
        }
    }
    Ok((pattern, paths))
}

/// `a\|b` means "or" in `grep` but a literal `|` here, so an empty answer could mislead.
fn literal_pipe_hint(pattern: &str, opts: &RegexOptions) -> Option<String> {
    (!opts.fixed_strings && pattern.contains(r"\|")).then(|| {
        format!(
            r#"No match. `\|` is a literal `|` here; if you meant "or", use "{}""#,
            pattern.replace(r"\|", "|")
        )
    })
}

/// Brings the index up to date before a search. A missing one is only created at the root of a Git
/// repository, so a search in a home or sub directory never starts indexing it.
async fn refresh_index(backend: &CliBackend) -> Result<()> {
    let root = backend.root();
    let index_dir = root.join(INDEX_DIR_NAME);
    if let Some(manifest) = IndexManifest::load(&index_dir)? {
        // An index from a removed model can be neither updated nor searched.
        resolve_model_spec(&manifest.model_id)?;
        if let Err(err) = backend.index(None, &IndexOptions::default()).await {
            eprintln!("warning: searching the index as it is; update failed: {err:#}");
        }
        return Ok(());
    }
    if !root.join(".git").exists() {
        // The search itself reports the missing index and how to create it.
        return Ok(());
    }
    eprintln!("No index yet: building it once (the first use also downloads the model)...");
    let report = backend.index(None, &IndexOptions::default()).await?;
    let ignore = index_dir.join(".gitignore");
    if !ignore.exists() {
        // Nobody asked for these files, so they must not show up in `git status`.
        let _ = std::fs::write(&ignore, "*\n");
    }
    eprintln!("Indexed files: {}.", report.total_files);
    Ok(())
}

async fn search_brief(
    backend: &CliBackend,
    scope: &IndexScope,
    mut queries: Vec<String>,
    args: &SearchArgs,
) -> Result<String> {
    if queries.len() > MAX_DESCRIPTIONS {
        eprintln!("warning: using the first {MAX_DESCRIPTIONS} descriptions");
        queries.truncate(MAX_DESCRIPTIONS);
    }
    let base_opts = scope.widen(build_search_options(args))?;
    refresh_index(backend).await?;
    let mut out = execute_brief_search(
        scope.dir(),
        &queries,
        &base_opts,
        BriefRenderOptions::default(),
        |text, sem_opts, hyb_opts| async move {
            let (sem, hyb) = backend.search_pair(&text, &sem_opts, &hyb_opts).await?;
            Ok((scope.localize(sem), scope.localize(hyb)))
        },
    )
    .await?;
    if let Some(note) = scope.note(true) {
        out.push_str(&note);
        out.push('\n');
    }
    Ok(out)
}

async fn run_search(
    backend: &CliBackend,
    scope: &IndexScope,
    query: Vec<String>,
    args: &SearchArgs,
) -> Result<()> {
    if wants_brief(args) {
        print!("{}", search_brief(backend, scope, query, args).await?);
        return Ok(());
    }
    let query = single_query(
        query,
        "the output flags take one; drop them to search several parts at once",
    )?;
    let opts = scope.widen(build_search_options(args))?;
    let hits = scope.localize(backend.search(&query, &opts).await?);
    render_search_hits(&hits, args.files_only, args.json, args.jsonl)
}

fn init_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .try_init();
}

fn block_on_client<F: std::future::Future<Output = Result<()>>>(fut: F) -> Result<()> {
    init_tracing();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(fut)
}

fn block_on_server<F: std::future::Future<Output = Result<()>>>(fut: F) -> Result<()> {
    init_tracing();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let res = rt.block_on(fut);
    rt.shutdown_background();
    res
}

async fn resolve_daemon_client(runtime_dir: &Path) -> Result<DaemonClient> {
    let port = std::env::var("SMGREP_PORT")
        .ok()
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(DEFAULT_DAEMON_PORT);
    let (_, client) = DaemonClient::ensure_running(
        runtime_dir,
        port,
        DEFAULT_DAEMON_IDLE_SECS,
        DEFAULT_WORKSPACE_IDLE_SECS,
    )
    .await?;
    Ok(client)
}

/// Unifies workspace CLI commands across `--no-daemon` local execution and the warm daemon client.
enum CliBackend {
    Local {
        engine: LocalEngine,
        canon_root: PathBuf,
    },
    Daemon {
        client: DaemonClient,
        canon_root: PathBuf,
    },
}

impl CliBackend {
    fn root(&self) -> &Path {
        match self {
            Self::Local { canon_root, .. } | Self::Daemon { canon_root, .. } => canon_root,
        }
    }

    async fn connect(root_arg: &Path, runtime_dir: &Path, no_daemon: bool) -> Result<Self> {
        if no_daemon {
            return Ok(Self::Local {
                engine: LocalEngine::new(root_arg)?,
                canon_root: root_arg.canonicalize()?,
            });
        }
        Ok(Self::Daemon {
            canon_root: root_arg.canonicalize()?,
            client: resolve_daemon_client(runtime_dir).await?,
        })
    }

    async fn connect_for_clean(
        root_arg: &Path,
        runtime_dir: &Path,
        no_daemon: bool,
    ) -> Result<Self> {
        if !no_daemon && runtime_dir.join("daemon.json").exists() {
            if let Some((_, client)) = DaemonClient::discover_healthy(runtime_dir).await {
                return Ok(Self::Daemon {
                    canon_root: root_arg.canonicalize()?,
                    client,
                });
            }
        }
        Ok(Self::Local {
            engine: LocalEngine::new(root_arg)?,
            canon_root: root_arg.canonicalize()?,
        })
    }

    async fn files(&self, opts: &FilesOptions) -> Result<Vec<FileEntry>> {
        match self {
            Self::Local { engine, .. } => engine.files_sync(opts),
            Self::Daemon { client, canon_root } => client.files(canon_root, opts.clone()).await,
        }
    }

    async fn outline(&self, file: &str) -> Result<Vec<SymbolOutline>> {
        match self {
            Self::Local { engine, .. } => engine.outline_sync(file),
            Self::Daemon { client, canon_root } => client.outline(canon_root, file).await,
        }
    }

    async fn read(&self, file: &str, start_line: usize, end_line: usize) -> Result<String> {
        match self {
            Self::Local { engine, .. } => engine.read_sync(file, start_line, end_line),
            Self::Daemon { client, canon_root } => {
                client.read(canon_root, file, start_line, end_line).await
            }
        }
    }

    async fn read_symbol(
        &self,
        file: &str,
        symbol: &str,
        start_line: Option<usize>,
        max_lines: Option<usize>,
    ) -> Result<ReadSymbolResult> {
        match self {
            Self::Local { engine, .. } => {
                engine.read_symbol_sync(file, symbol, start_line, max_lines)
            }
            Self::Daemon { client, canon_root } => {
                client
                    .read_symbol(canon_root, file, symbol, start_line, max_lines)
                    .await
            }
        }
    }

    async fn index(&self, model: Option<String>, opts: &IndexOptions) -> Result<IndexReport> {
        match self {
            Self::Local { engine, .. } => engine.index_auto_sync(model.as_deref(), opts),
            Self::Daemon { client, canon_root } => {
                client
                    .index(&IndexRequest {
                        root: canon_root.clone(),
                        model,
                        force: opts.force,
                        switch_model: opts.switch_model,
                    })
                    .await
            }
        }
    }

    async fn status(&self) -> Result<IndexStatus> {
        match self {
            Self::Local { engine, .. } => engine.status_sync(),
            Self::Daemon { client, canon_root } => client.status(canon_root).await,
        }
    }

    async fn clean(&self) -> Result<CleanReport> {
        match self {
            Self::Local { engine, .. } => engine.clean_sync(),
            Self::Daemon { client, canon_root } => client.clean(canon_root).await,
        }
    }

    async fn repo_map(&self, opts: &RepoMapOptions) -> Result<RepoMapResult> {
        match self {
            Self::Local { engine, .. } => engine.repo_map_sync(opts),
            Self::Daemon { client, canon_root } => client.repo_map(canon_root, opts).await,
        }
    }

    async fn verify(&self, opts: &VerifyOptions) -> Result<VerifyResult> {
        match self {
            Self::Local { engine, .. } => engine.verify_sync(opts),
            Self::Daemon { client, canon_root } => client.verify(canon_root, opts).await,
        }
    }

    async fn search(&self, query: &str, opts: &SearchOptions) -> Result<Vec<SearchHit>> {
        match self {
            Self::Local { engine, .. } => engine.search_sync(query, opts),
            Self::Daemon { client, canon_root } => {
                client.search(canon_root, query, opts.clone()).await
            }
        }
    }

    async fn search_pair(
        &self,
        query: &str,
        sem_opts: &SearchOptions,
        hybrid_opts: &SearchOptions,
    ) -> Result<(Vec<SearchHit>, Vec<SearchHit>)> {
        match self {
            Self::Local { engine, .. } => {
                engine.search_brief_pair_sync(query, sem_opts, hybrid_opts)
            }
            Self::Daemon { client, canon_root } => {
                client
                    .search_pair(canon_root, query, sem_opts.clone(), hybrid_opts.clone())
                    .await
            }
        }
    }

    async fn git_diff(&self, opts: &GitDiffOptions) -> Result<GitDiffResult> {
        match self {
            Self::Local { canon_root, .. } => smgrep_engine::git::git_diff(canon_root, opts).await,
            Self::Daemon { client, canon_root } => client.git_diff(canon_root, opts.clone()).await,
        }
    }

    async fn git_recent(&self, opts: &GitRecentOptions) -> Result<Vec<GitCommitEntry>> {
        match self {
            Self::Local { canon_root, .. } => {
                smgrep_engine::git::git_recent(canon_root, opts).await
            }
            Self::Daemon { client, canon_root } => {
                client.git_recent(canon_root, opts.clone()).await
            }
        }
    }
}

fn run_regex_sync(
    root: &Path,
    pattern: String,
    opts: RegexOptions,
    json: bool,
    jsonl: bool,
) -> Result<()> {
    let files_only = opts.files_with_matches;
    let matches = LocalEngine::new(root)?.regex_sync(&pattern, &opts)?;
    if matches.is_empty() {
        if let Some(hint) = literal_pipe_hint(&pattern, &opts) {
            eprintln!("{hint}");
        }
    }
    render_regex_output(&matches, files_only, json, jsonl)
}

fn run_trust_command(
    root: PathBuf,
    revoke: bool,
    list: bool,
    status: bool,
    json: bool,
) -> Result<()> {
    if list {
        render_trust_list(&list_trusted_workspaces()?, json)
    } else if revoke {
        let removed = untrust_workspace(&root)?;
        if json {
            print_compact_json(&serde_json::json!({
                "root": root.canonicalize().unwrap_or(root),
                "revoked": removed
            }))
        } else if removed {
            println!("Revoked workspace trust.");
            Ok(())
        } else {
            println!("Workspace was not trusted.");
            Ok(())
        }
    } else if status {
        let st = workspace_trust_status(&root)?;
        render_trust_status(&st, json, false)
    } else {
        let st = trust_workspace(&root)?;
        render_trust_status(&st, json, true)
    }
}

async fn run_daemon_lifecycle(runtime_dir: &Path, action: DaemonAction) -> Result<()> {
    match action {
        DaemonAction::Start {
            port,
            idle_secs,
            workspace_idle_secs,
            lsp_idle_secs,
            foreground: _,
        } => {
            let (info, _) = DaemonClient::ensure_running_with_lsp_idle(
                runtime_dir,
                port,
                idle_secs,
                workspace_idle_secs,
                lsp_idle_secs,
            )
            .await?;
            print_compact_json(&info)?;
        }
        DaemonAction::Stop => {
            if let Some((_, client)) = DaemonClient::discover_healthy(runtime_dir).await {
                let resp = client.shutdown().await?;
                for _ in 0..25 {
                    if DaemonClient::discover_healthy(runtime_dir).await.is_none() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(40)).await;
                }
                print_compact_json(&resp)?;
            } else {
                remove_discovery_force(runtime_dir);
                print_compact_json(&serde_json::json!({
                    "ok": true,
                    "message": "Daemon was already stopped"
                }))?;
            }
        }
        DaemonAction::Status => {
            if let Some((_, client)) = DaemonClient::discover_healthy_readonly(runtime_dir).await {
                let health = client.health().await?;
                print_compact_json(&health)?;
            } else {
                print_compact_json(&serde_json::json!({
                    "running": false
                }))?;
            }
        }
    }
    Ok(())
}

/// Rebuilds a `cli` batch command string from either a single quoted argument or unquoted tokens.
fn join_cli_batch_args(args: &[String]) -> String {
    if args.len() == 1 {
        return args[0].clone();
    }
    args.iter()
        .map(|tok| {
            if tok == "&&" || tok == ";" {
                tok.clone()
            } else if tok.is_empty()
                || tok
                    .chars()
                    .any(|c| c.is_whitespace() || c == '"' || c == '\'' || c == '\\')
            {
                let escaped = tok.replace('\\', "\\\\").replace('"', "\\\"");
                format!("\"{escaped}\"")
            } else {
                tok.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

async fn run_async_command(
    root_arg: PathBuf,
    no_daemon: bool,
    runtime_dir: PathBuf,
    command: Commands,
) -> Result<()> {
    match command {
        Commands::Daemon { action } => run_daemon_lifecycle(&runtime_dir, action).await,
        Commands::Doctor { json } => doctor::run_doctor(&root_arg, &runtime_dir, json).await,
        Commands::Cli { args } => {
            let cmd = join_cli_batch_args(&args);
            let out =
                smgrep_mcp::run_cli_direct_command(root_arg, runtime_dir, no_daemon, cmd).await?;
            if out.ends_with('\n') {
                print!("{out}");
            } else {
                println!("{out}");
            }
            Ok(())
        }
        Commands::Clean { json } => {
            let backend = CliBackend::connect_for_clean(&root_arg, &runtime_dir, no_daemon).await?;
            let report = backend.clean().await?;
            render_clean_output(&report, json)
        }
        Commands::Search { query, args } => {
            let scope = IndexScope::find(&root_arg)?;
            let backend = CliBackend::connect(scope.root(), &runtime_dir, no_daemon).await?;
            run_search(&backend, &scope, query, &args).await
        }
        Commands::Status { json } => {
            let scope = IndexScope::find(&root_arg)?;
            let backend = CliBackend::connect(scope.root(), &runtime_dir, no_daemon).await?;
            render_status_output(&backend.status().await?, json)
        }
        other => {
            let backend = CliBackend::connect(&root_arg, &runtime_dir, no_daemon).await?;
            dispatch_backend_command(&backend, other).await
        }
    }
}

async fn dispatch_backend_command(backend: &CliBackend, command: Commands) -> Result<()> {
    match command {
        Commands::Files {
            glob,
            path,
            limit,
            json,
        } => {
            let opts = FilesOptions { glob, path, limit };
            let entries = backend.files(&opts).await?;
            render_files_output(&entries, json)?;
        }
        Commands::Outline { files, json } => {
            let mut groups = Vec::with_capacity(files.len());
            for file in files {
                let symbols = backend.outline(&file).await?;
                groups.push((file, symbols));
            }
            render_outline_outputs(&groups, json)?;
        }
        Commands::Read {
            file,
            start_line,
            end_line,
            full,
            json,
        } => {
            let capped_end = cap_read_end(start_line, end_line, full);
            let snippet = backend.read(&file, start_line, capped_end).await?;
            render_read_output(&file, start_line, end_line, capped_end, &snippet, json)?;
        }
        Commands::ReadSymbol {
            targets,
            start_line,
            max_lines,
            json,
        } => {
            let grouped = smgrep_core::parse_symbol_targets(&targets)?;
            let total_targets: usize = grouped.iter().map(|(_, s)| s.len()).sum();
            let hint = if total_targets == 1 { start_line } else { None };
            let mut results = Vec::new();
            let mut errs = Vec::new();
            for (file, symbols) in grouped {
                for symbol in symbols {
                    match backend.read_symbol(&file, &symbol, hint, max_lines).await {
                        Ok(res) => results.push(res),
                        Err(err) => {
                            let msg = format!("{file}:{symbol}: {err}");
                            if total_targets == 1 {
                                return Err(err);
                            }
                            errs.push(msg);
                        }
                    }
                }
            }
            if results.is_empty() && !errs.is_empty() {
                anyhow::bail!("{}", errs.join("; "));
            }
            for e in errs {
                eprintln!("warning: {e}");
            }
            render_read_symbol_outputs(&results, json)?;
        }
        Commands::Index {
            model,
            force,
            switch_model,
            json,
        } => {
            let report = backend
                .index(
                    model,
                    &IndexOptions {
                        force,
                        switch_model,
                    },
                )
                .await?;
            print_index_report(&report, json)?;
        }
        Commands::RepoMap {
            scope,
            max_tokens,
            json,
        } => {
            let res = backend
                .repo_map(&RepoMapOptions {
                    scope,
                    max_tokens,
                    max_sigs: None,
                })
                .await?;
            if json {
                print_compact_json(&res)?;
            } else {
                println!("{}", res.text);
            }
        }
        Commands::Verify { cmd, filter, json } => {
            let res = backend.verify(&build_verify_options(cmd, filter)).await?;
            if json {
                print_compact_json(&res)?;
            } else {
                println!("{}", res.text);
            }
            if !res.ok {
                std::process::exit(1);
            }
        }
        Commands::Diff {
            base,
            staged,
            path,
            patch,
            limit,
            json,
        } => {
            let res = backend
                .git_diff(&GitDiffOptions {
                    base,
                    staged,
                    path,
                    patch,
                    limit,
                })
                .await?;
            render_diff_output(&res, json)?;
        }
        Commands::Recent {
            limit,
            path,
            files,
            json,
        } => {
            let res = backend
                .git_recent(&GitRecentOptions { limit, path, files })
                .await?;
            render_recent_output(&res, json)?;
        }
        Commands::Clean { .. }
        | Commands::Cli { .. }
        | Commands::Daemon { .. }
        | Commands::Doctor { .. }
        | Commands::Init { .. }
        | Commands::Regex { .. }
        | Commands::Mcp { .. }
        | Commands::Search { .. }
        | Commands::Status { .. }
        | Commands::Trust { .. } => unreachable!(),
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let runtime_dir = cli.runtime_dir.clone().unwrap_or_else(default_runtime_dir);

    let command = match cli.command {
        Some(cmd) => cmd,
        None => match cli.query {
            query if query.is_empty() => {
                Cli::command().print_help()?;
                println!();
                return Ok(());
            }
            query if cli.regex_mode => {
                let (query, paths) = split_regex_args(&cli.root, query)?;
                let mut opts = build_regex_options(
                    cli.search.path,
                    paths,
                    cli.rx,
                    cli.search.limit.unwrap_or(20),
                );
                opts.files_with_matches |= cli.search.files_only;
                return run_regex_sync(&cli.root, query, opts, cli.search.json, cli.search.jsonl);
            }
            query => Commands::Search {
                query,
                args: cli.search,
            },
        },
    };

    match command {
        Commands::Regex {
            pattern,
            path,
            paths,
            flags,
            files_only,
            limit,
            json,
            jsonl,
        } => {
            let mut opts = build_regex_options(path, paths, flags, limit);
            opts.files_with_matches |= files_only;
            run_regex_sync(&cli.root, pattern, opts, json, jsonl)
        }
        Commands::Init { force, json } => {
            let report = LocalEngine::new(&cli.root)?.init_sync(force)?;
            render_init_report(&report, json)
        }
        Commands::Daemon {
            action:
                DaemonAction::Start {
                    port,
                    idle_secs,
                    workspace_idle_secs,
                    lsp_idle_secs,
                    foreground: true,
                },
        } => block_on_server(async move {
            let mut cfg = DaemonConfig {
                port,
                runtime_dir,
                daemon_idle_secs: idle_secs,
                workspace_idle_secs,
                ..DaemonConfig::default()
            };
            cfg.lsp.idle_secs = lsp_idle_secs;
            run_daemon_foreground(cfg).await
        }),
        Commands::Mcp {
            transport,
            allow_roots,
            read_only,
            no_verify,
            toolset,
            with_lsp,
        } => {
            if transport != "stdio" {
                anyhow::bail!("Unsupported MCP transport: '{transport}'. Use 'stdio'.");
            }
            let workspace_root = std::env::var("SMGREP_ROOT")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| cli.root.clone())
                .canonicalize()?;
            let canon_allowed: Vec<PathBuf> = allow_roots
                .into_iter()
                .filter_map(|p| p.canonicalize().ok())
                .collect();
            let mcp_toolset = match (toolset, with_lsp) {
                (McpToolsetArg::Hybrid, _) => smgrep_mcp::McpToolset::Hybrid,
                (McpToolsetArg::CliHybrid, _) | (McpToolsetArg::Cli, true) => {
                    smgrep_mcp::McpToolset::CliHybrid
                }
                (McpToolsetArg::Cli, false) => smgrep_mcp::McpToolset::CliOnly,
            };
            block_on_server(smgrep_mcp::run_mcp_stdio_with_options(
                workspace_root,
                runtime_dir,
                smgrep_mcp::McpServerOptions {
                    allowed_roots: canon_allowed,
                    read_only,
                    allow_verify: !no_verify,
                    toolset: mcp_toolset,
                },
            ))
        }
        Commands::Trust {
            revoke,
            list,
            status,
            json,
        } => run_trust_command(cli.root, revoke, list, status, json),
        other => block_on_client(run_async_command(
            cli.root,
            cli.no_daemon,
            runtime_dir,
            other,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::format_doctor_llama_state;
    use smgrep_engine::embedder::LlamaServerCapabilities;
    use smgrep_engine::read::DEFAULT_READ_MAX_LINES;

    #[test]
    fn cli_supports_direct_search_and_explicit_subcommand() {
        let direct = Cli::try_parse_from([
            "smgrep",
            "-m",
            "5",
            "--snippet",
            "5",
            "--path",
            "src/",
            "database connection",
        ])
        .unwrap();
        assert!(direct.command.is_none());
        assert_eq!(direct.query, ["database connection"]);
        assert_eq!(direct.search.limit, Some(5));
        assert_eq!(direct.search.snippet, Some(5));
        assert_eq!(direct.search.path, vec!["src/"]);

        let rx_direct = Cli::try_parse_from([
            "smgrep",
            "-r",
            "-i",
            "--glob",
            "*.rs",
            "-m",
            "5",
            "--path",
            "crates/",
            "hygiene_multiplier",
        ])
        .unwrap();
        assert!(rx_direct.command.is_none());
        assert!(rx_direct.regex_mode);
        assert!(rx_direct.rx.case_insensitive);
        assert_eq!(rx_direct.rx.glob.as_deref(), Some("*.rs"));
        assert_eq!(rx_direct.search.limit, Some(5));
        assert_eq!(rx_direct.query, ["hygiene_multiplier"]);

        let rx_ctx = Cli::try_parse_from([
            "smgrep",
            "-r",
            "-w",
            "-F",
            "-l",
            "-C",
            "2",
            "--jsonl",
            "foo.bar()",
        ])
        .unwrap();
        assert!(rx_ctx.regex_mode);
        assert!(rx_ctx.rx.word_regexp);
        assert!(rx_ctx.rx.fixed_strings);
        assert!(rx_ctx.rx.files_with_matches);
        assert_eq!(rx_ctx.rx.context, Some(2));
        assert!(rx_ctx.search.jsonl);

        let lex_cmd = Cli::try_parse_from(["smgrep", "--lex", "--jsonl", "backoff"]).unwrap();
        assert!(lex_cmd.search.lex);
        assert!(lex_cmd.search.jsonl);

        // A plain `smgrep mcp` must open the surface we document and benchmark.
        let mcp_cmd = Cli::try_parse_from(["smgrep", "mcp"]).unwrap();
        assert!(matches!(
            mcp_cmd.command,
            Some(Commands::Mcp {
                toolset: McpToolsetArg::CliHybrid,
                ..
            })
        ));

        let clean_cmd = Cli::try_parse_from(["smgrep", "clean", "--json"]).unwrap();
        assert!(matches!(
            clean_cmd.command,
            Some(Commands::Clean { json: true })
        ));

        let status_cmd = Cli::try_parse_from(["smgrep", "status"]).unwrap();
        assert!(matches!(
            status_cmd.command,
            Some(Commands::Status { json: false })
        ));

        let regex_cmd = Cli::try_parse_from(["smgrep", "regex", "foo", "--json"]).unwrap();
        assert!(matches!(
            regex_cmd.command,
            Some(Commands::Regex { json: true, .. })
        ));

        let sub =
            Cli::try_parse_from(["smgrep", "search", "-m", "3", "--strict", "backoff policy"])
                .unwrap();
        match sub.command.unwrap() {
            Commands::Search { query, args } => {
                assert_eq!(query, ["backoff policy"]);
                assert_eq!(args.limit, Some(3));
                assert!(args.strict);
            }
            _ => panic!("expected Commands::Search"),
        }

        let idx = Cli::try_parse_from(["smgrep", "--no-daemon", "--root", ".", "index"]).unwrap();
        match idx.command {
            Some(Commands::Index { ref model, .. }) => assert!(model.is_none()),
            _ => panic!("expected Commands::Index"),
        }
        assert!(idx.query.is_empty());

        let doc = Cli::try_parse_from(["smgrep", "doctor"]).unwrap();
        assert!(matches!(doc.command, Some(Commands::Doctor { .. })));

        Cli::command().debug_assert();

        let mcp_cli_only = Cli::try_parse_from(["smgrep", "mcp", "--toolset", "cli"]).unwrap();
        assert!(matches!(
            mcp_cli_only.command,
            Some(Commands::Mcp {
                toolset: McpToolsetArg::Cli,
                with_lsp: false,
                ..
            })
        ));

        let mcp_cli_lsp =
            Cli::try_parse_from(["smgrep", "mcp", "--toolset", "cli", "--with-lsp"]).unwrap();
        assert!(matches!(
            mcp_cli_lsp.command,
            Some(Commands::Mcp {
                toolset: McpToolsetArg::Cli,
                with_lsp: true,
                ..
            })
        ));

        let mcp_cli_hyb =
            Cli::try_parse_from(["smgrep", "mcp", "--toolset", "cli-hybrid"]).unwrap();
        assert!(matches!(
            mcp_cli_hyb.command,
            Some(Commands::Mcp {
                toolset: McpToolsetArg::CliHybrid,
                ..
            })
        ));

        let rs_batch =
            Cli::try_parse_from(["smgrep", "read-symbol", "src/a.ts", "fnA", "CONST_B"]).unwrap();
        match rs_batch.command {
            Some(Commands::ReadSymbol { targets, .. }) => {
                assert_eq!(
                    smgrep_core::parse_symbol_targets(&targets).unwrap(),
                    vec![(
                        "src/a.ts".to_string(),
                        vec!["fnA".to_string(), "CONST_B".to_string()]
                    )]
                );
            }
            _ => panic!("expected Commands::ReadSymbol"),
        }

        let sym_multi =
            Cli::try_parse_from(["smgrep", "symbol", "src/a.ts:fnA,CONST_B", "src/b.ts:fnC"])
                .unwrap();
        match sym_multi.command {
            Some(Commands::ReadSymbol { targets, .. }) => {
                assert_eq!(
                    smgrep_core::parse_symbol_targets(&targets).unwrap(),
                    vec![
                        (
                            "src/a.ts".to_string(),
                            vec!["fnA".to_string(), "CONST_B".to_string()]
                        ),
                        ("src/b.ts".to_string(), vec!["fnC".to_string()]),
                    ]
                );
            }
            _ => panic!("expected Commands::ReadSymbol via `symbol` alias"),
        }

        let s_files = Cli::try_parse_from(["smgrep", "-o", "how auth works"]).unwrap();
        assert!(s_files.search.files_only);
        assert!(!s_files.regex_mode);

        let sym_default = Cli::try_parse_from(["smgrep", "symbol", "src/a.ts:fnA"]).unwrap();
        assert!(matches!(
            sym_default.command,
            Some(Commands::ReadSymbol {
                max_lines: None,
                ..
            })
        ));
        let sym_explicit =
            Cli::try_parse_from(["smgrep", "symbol", "src/a.ts:fnA", "--max-lines", "500"])
                .unwrap();
        assert!(matches!(
            sym_explicit.command,
            Some(Commands::ReadSymbol {
                max_lines: Some(500),
                ..
            })
        ));

        let r_capped = Cli::try_parse_from(["smgrep", "read", "src/a.ts", "1", "500"]).unwrap();
        assert!(matches!(
            r_capped.command,
            Some(Commands::Read { full: false, .. })
        ));
        assert_eq!(cap_read_end(1, 500, false), DEFAULT_READ_MAX_LINES);
        assert_eq!(cap_read_end(1, 500, true), 500);

        let caps = LlamaServerCapabilities {
            pooling_mean: true,
            flash_attn: true,
            mmproj: true,
        };
        let formatted = format_doctor_llama_state("/usr/bin/llama-server", caps);
        assert!(formatted.contains("-mm: ok"));
        let report = IndexReport {
            model: "embeddinggemma-2-q8-768".into(),
            dimensions: 768,
            files_indexed: 1,
            files_skipped: 0,
            files_removed: 0,
            chunks_added: 1,
            total_files: 1,
            total_chunks: 1,
            elapsed_ms: 5,
            warnings: vec!["visual warning".into()],
        };
        let json_str = serde_json::to_string(&report).unwrap();
        assert!(json_str.contains("\"warnings\":[\"visual warning\"]"));
    }

    #[test]
    fn several_descriptions_print_code_unless_a_flag_shapes_the_list() {
        let parse = |args: &[&str]| {
            Cli::try_parse_from(std::iter::once("smgrep").chain(args.iter().copied())).unwrap()
        };
        let two = parse(&["retry a request", "give up", "--path", "src/"]);
        assert!(two.command.is_none());
        assert_eq!(two.query, ["retry a request", "give up"]);
        assert!(wants_brief(&two.search));
        match parse(&["search", "status", "index"]).command {
            Some(Commands::Search { query, .. }) => assert_eq!(query, ["status", "index"]),
            _ => panic!("expected Commands::Search"),
        }

        for flags in [
            &["-o"][..],
            &["-c"],
            &["-m", "5"],
            &["--snippet", "5"],
            &["--per-file", "2"],
            &["--strict"],
            &["--sem"],
            &["--lex"],
            &["--hybrid"],
            &["--json"],
            &["--jsonl"],
        ] {
            let args: Vec<&str> = flags.iter().copied().chain(["retry"]).collect();
            assert!(!wants_brief(&parse(&args).search), "{flags:?}");
        }
        assert!(single_query(vec!["a".into(), "b".into()], "one only").is_err());
        assert_eq!(single_query(vec!["a".into()], "one only").unwrap(), "a");
    }

    #[test]
    fn regex_mode_takes_a_pattern_then_paths_like_grep() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let split = |args: &[&str]| {
            split_regex_args(root, args.iter().map(|a| a.to_string()).collect())
                .map_err(|e| e.to_string())
        };
        assert_eq!(split(&["foo"]), Ok(("foo".into(), vec![])));
        assert_eq!(
            split(&["foo", "src", "src/main.rs,Cargo.toml", "."]),
            Ok((
                "foo".into(),
                vec!["src".into(), "src/main.rs,Cargo.toml".into(), ".".into()]
            ))
        );
        // A second pattern must not be dropped in silence just because another path exists.
        let err = split(&["foo", "bar", "src"]).unwrap_err();
        assert!(err.contains("`bar`") && err.contains("a|b"), "{err}");

        let cli = Cli::try_parse_from(["smgrep", "-rn", "foo", "src"]).unwrap();
        assert!(cli.regex_mode);
        assert_eq!(cli.query, ["foo", "src"]);
    }

    #[test]
    fn an_empty_answer_explains_the_grep_style_or() {
        let opts = RegexOptions::default();
        let hint = literal_pipe_hint(r"foo\|bar", &opts).unwrap();
        assert!(hint.ends_with(r#"use "foo|bar""#), "{hint}");
        assert!(literal_pipe_hint("foo|bar", &opts).is_none());
        let literal = RegexOptions {
            fixed_strings: true,
            ..RegexOptions::default()
        };
        assert!(literal_pipe_hint(r"foo\|bar", &literal).is_none());
    }

    #[test]
    fn missing_index_is_not_created_outside_a_git_root() {
        let dir = std::env::temp_dir().join(format!("smgrep-no-git-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let backend = CliBackend::connect(&dir, &dir.join("rt"), true)
                .await
                .unwrap();
            refresh_index(&backend).await.unwrap();
        });
        assert!(!dir.join(INDEX_DIR_NAME).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_on_an_index_from_a_removed_model_says_how_to_rebuild_it() {
        let dir = std::env::temp_dir().join(format!("smgrep-old-model-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let index_dir = dir.join(INDEX_DIR_NAME);
        std::fs::create_dir_all(&index_dir).unwrap();
        IndexManifest::new("mxbai-xsmall", 384)
            .save(&index_dir)
            .unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let err = rt.block_on(async {
            let backend = CliBackend::connect(&dir, &dir.join("rt"), true)
                .await
                .unwrap();
            refresh_index(&backend).await.unwrap_err().to_string()
        });
        assert!(err.contains("mxbai-xsmall"), "{err}");
        assert!(err.contains("`smgrep index --switch-model`"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_regex_and_search_options_handle_paths_context_and_modes() {
        let rx_opts = build_regex_options(
            vec!["crates/a,.".into(), "crates/b".into()],
            vec!["crates/b, crates/c".into()],
            RegexFlags {
                glob: Some("*.rs".into()),
                case_insensitive: true,
                line_number: false,
                word_regexp: false,
                fixed_strings: true,
                files_with_matches: false,
                context: Some(2),
                before_context: Some(4),
                after_context: None,
            },
            15,
        );
        assert!(rx_opts.path.is_none());
        assert_eq!(rx_opts.paths, vec!["crates/a", "crates/b", "crates/c"]);
        assert_eq!(rx_opts.before_context, 4);
        assert_eq!(rx_opts.after_context, 2);
        assert_eq!(rx_opts.limit, 15);

        let single = build_regex_options(vec!["src/".into()], Vec::new(), RegexFlags::default(), 5);
        assert_eq!(single.path.as_deref(), Some("src/"));
        assert!(single.paths.is_empty());

        let cli = Cli::try_parse_from([
            "smgrep",
            "--lex",
            "--per-file",
            "2",
            "--snippet",
            "4",
            "-m",
            "6",
            "token",
        ])
        .unwrap();
        let s_opts = build_search_options(&cli.search);
        assert_eq!(s_opts.mode, SearchMode::Lex);
        assert_eq!(s_opts.per_file, 2);
        assert_eq!(s_opts.snippet_lines, Some(4));
        assert_eq!(s_opts.limit, 6);

        let quoted = Cli::try_parse_from([
            "smgrep",
            "cli",
            "search \"foo bar\" && regex A|B src/ -m 10",
        ])
        .unwrap();
        assert!(matches!(quoted.command, Some(Commands::Cli { .. })));
        if let Some(Commands::Cli { args }) = quoted.command {
            assert_eq!(
                join_cli_batch_args(&args),
                "search \"foo bar\" && regex A|B src/ -m 10"
            );
        }

        let unquoted = Cli::try_parse_from([
            "smgrep", "cli", "search", "foo bar", "&&", "regex", "A|B", "src/", "-m", "10",
        ])
        .unwrap();
        if let Some(Commands::Cli { args }) = unquoted.command {
            assert_eq!(
                join_cli_batch_args(&args),
                "search \"foo bar\" && regex A|B src/ -m 10"
            );
        }
    }

    #[test]
    fn cli_backend_uses_local_mode_without_spawning_daemon() {
        let dir = std::env::temp_dir().join(format!("smgrep-cli-backend-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let rt_dir = dir.join("runtime");
        std::fs::create_dir_all(&rt_dir).unwrap();
        std::fs::write(dir.join("lib.rs"), "pub fn alpha() {}\n").unwrap();

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let backend = CliBackend::connect(&dir, &rt_dir, true).await.unwrap();
            assert!(matches!(backend, CliBackend::Local { .. }));
            let files = backend
                .files(&FilesOptions {
                    glob: None,
                    path: None,
                    limit: 10,
                })
                .await
                .unwrap();
            assert_eq!(files.len(), 1);
            assert_eq!(files[0].path, "lib.rs");

            let clean_backend = CliBackend::connect_for_clean(&dir, &rt_dir, false)
                .await
                .unwrap();
            assert!(matches!(clean_backend, CliBackend::Local { .. }));
            let clean = clean_backend.clean().await.unwrap();
            assert!(!clean.removed);
        });
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_filter_flag_parses_wires_and_renders_help() {
        let filtered = Cli::try_parse_from(["smgrep", "verify", "--filter", "clippy"]).unwrap();
        match filtered.command {
            Some(Commands::Verify { cmd, filter, json }) => {
                assert!(!json);
                let opts = build_verify_options(cmd, filter);
                assert_eq!(opts.command, None);
                assert_eq!(opts.filter.as_deref(), Some("clippy"));
            }
            _ => panic!("expected verify command"),
        }

        let both = Cli::try_parse_from([
            "smgrep",
            "verify",
            "--cmd",
            "cargo test",
            "--filter",
            "test",
            "--json",
        ])
        .unwrap();
        match both.command {
            Some(Commands::Verify { cmd, filter, json }) => {
                assert!(json);
                let opts = build_verify_options(cmd, filter);
                assert_eq!(opts.command.as_deref(), Some("cargo test"));
                assert_eq!(opts.filter.as_deref(), Some("test"));
            }
            _ => panic!("expected verify command"),
        }

        let mut cmd = Cli::command();
        let verify_cmd = cmd
            .find_subcommand_mut("verify")
            .expect("verify subcommand must exist");
        let help = verify_cmd.render_long_help().to_string();
        assert!(
            help.contains("--filter <PATTERN>"),
            "verify help missing --filter <PATTERN>:\n{help}"
        );
    }
}
