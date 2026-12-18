use anyhow::Result;
use clap::{CommandFactory, Parser, Subcommand};
use smgrep_core::{
    FilesOptions, GitDiffOptions, GitRecentOptions, PathFilter, RegexOptions, SearchMode,
    SearchOptions,
};
use smgrep_engine::audio::detect_ffmpeg_bin;
use smgrep_engine::daemon::{
    current_binary_fingerprint, default_runtime_dir, is_daemon_binary_stale,
    remove_discovery_force, run_daemon_foreground, DaemonClient, DaemonConfig, IndexRequest,
    DEFAULT_DAEMON_IDLE_SECS, DEFAULT_DAEMON_PORT, DEFAULT_RERANKER_IDLE_SECS,
    DEFAULT_WORKSPACE_IDLE_SECS,
};
use smgrep_engine::embedder::{
    check_llama_server_capabilities, file_sha256_hex, inspect_mmproj_status_for_model,
    resolve_llama_server_embed_bin, resolve_user_home_dir, LlamaServerCapabilities,
    MmprojCacheStatus,
};
use smgrep_engine::lsp::{
    detected_custom_lsp_servers, detected_native_lsp_servers, DEFAULT_LSP_IDLE_SECS,
};
use smgrep_engine::models::{
    DEFAULT_MODEL_ID, GEMMA2_CACHE_DIR, GEMMA2_Q8_0_FILENAME, GEMMA2_Q8_0_SHA256,
    GEMMA2_STAGING_CACHE_DIR, GEMMA2_TOKENIZER_SHA256, NEMOTRON_CACHE_DIR, NEMOTRON_Q6_K_FILENAME,
    NEMOTRON_Q6_K_SHA256, NEMOTRON_TOKENIZER_SHA256,
};
use smgrep_engine::read::DEFAULT_READ_MAX_LINES;
use smgrep_engine::repo_config::{detect_stacks, CONFIG_FILENAME, IGNORE_FILENAME};
use smgrep_engine::repo_map::RepoMapOptions;
use smgrep_engine::store::IndexOptions;
use smgrep_engine::trust::{
    list_trusted_workspaces, trust_workspace, untrust_workspace, workspace_trust_status,
};
use smgrep_engine::verify::VerifyOptions;
use smgrep_engine::visual::detect_pdftoppm_bin;
use smgrep_engine::LocalEngine;
use std::path::PathBuf;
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
    /// [Optional/legacy] Enable local ONNX cross-encoder reranking (jina-reranker-v2-base-multilingual FP16, CC-BY-NC-4.0); unnecessary with default EmbeddingGemma 2 GPU 1-shot
    #[arg(long)]
    rerank: bool,
    /// Number of RRF candidates passed to the neural reranker
    #[arg(long, default_value_t = 40)]
    rerank_top: usize,
    /// Apply adaptive score cutoff (>= 48% match), preserving at least 1 hit
    #[arg(long)]
    strict: bool,
    /// Render a centered N-line anchor snippet around the matching region
    #[arg(long)]
    snippet: Option<usize>,
    /// Include full chunk contents (default: false / skim-first)
    #[arg(long)]
    content: bool,
    /// Maximum hits per file (default: 1 when limit <= 8, otherwise 2)
    #[arg(long)]
    per_file: Option<usize>,
    /// Maximum hits returned (default: 8 for semantic search, 20 with -r)
    #[arg(short = 'm', long)]
    limit: Option<usize>,
    /// Filter results by relative path prefix (repeatable on semantic search; supports !prefix exclusion)
    #[arg(long)]
    path: Vec<String>,
    /// Emit compact JSON array output (default: ./path:start-end (XX.X% match), ./path [visual ...], or ./path [MM:SS-MM:SS, audio])
    #[arg(long, conflicts_with = "jsonl")]
    json: bool,
    /// Emit streaming JSONL (one JSON object per line)
    #[arg(long, conflicts_with = "json")]
    jsonl: bool,
}

#[derive(clap::Args, Debug, Clone)]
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

    /// Direct semantic search query (or regex pattern when combined with -r/--regex)
    #[arg(value_name = "QUERY")]
    query: Option<String>,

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
    #[default]
    Hybrid,
    #[value(name = "cli-hybrid")]
    CliHybrid,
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
    /// Read one or more complete symbols via AST outline (hard cap: 150 lines per symbol)
    ReadSymbol {
        /// Relative workspace file path
        file: String,
        /// One or more symbol names to read from the AST outline
        #[arg(required = true)]
        symbols: Vec<String>,
        /// Start line hint when multiple overloaded symbols match
        #[arg(long)]
        start_line: Option<usize>,
        /// Maximum lines returned per symbol body (hard cap: 150)
        #[arg(long, default_value_t = 150)]
        max_lines: usize,
        /// Emit compact JSON output
        #[arg(long)]
        json: bool,
    },
    /// Build or incrementally update the workspace index (Tantivy BM25 + Arroy/Heed vectors)
    Index {
        /// Embedding preset (reuses existing index model by default, or embeddinggemma-2-q8-768 on CUDA / mxbai-xsmall on CPU)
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
    /// 1-shot hybrid semantic search (BM25 + vectors + RRF) with optional --snippet and legacy --rerank
    Search {
        query: String,
        #[command(flatten)]
        args: SearchArgs,
    },
    /// Inspect runtime environment (OS/arch, ONNX EP, llama-server, mmproj/pdftoppm/ffmpeg media tools, LSP servers, models)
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
    /// Start stdio Code Mode MCP server exposing `execute` with `smg.*`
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
        /// Select MCP tool surface (`hybrid`: 3 tools; `cli-hybrid`: batched `cli` + `execute`)
        #[arg(
            long = "toolset",
            env = "SMGREP_MCP_TOOLSET",
            value_enum,
            default_value_t = McpToolsetArg::Hybrid
        )]
        toolset: McpToolsetArg,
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
        /// [Legacy] Idle timeout before unloading NeuralReranker when --rerank is used (default: 300)
        #[arg(long, default_value_t = DEFAULT_RERANKER_IDLE_SECS)]
        reranker_idle_secs: u64,
        /// Idle timeout before closing inactive workspace watchers (default: 600)
        #[arg(long, default_value_t = DEFAULT_WORKSPACE_IDLE_SECS)]
        workspace_idle_secs: u64,
        /// Idle timeout before closing on-demand Serena LSP bridge (default: 600)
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

fn print_compact_json<T: serde::Serialize>(value: &T) -> Result<()> {
    println!("{}", serde_json::to_string(value)?);
    Ok(())
}

fn print_jsonl<T: serde::Serialize>(items: &[T]) -> Result<()> {
    for item in items {
        println!("{}", serde_json::to_string(item)?);
    }
    Ok(())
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

fn render_regex_output(
    matches: &[smgrep_core::RegexMatch],
    files_only: bool,
    json: bool,
    jsonl: bool,
) -> Result<()> {
    if json {
        print_compact_json(&matches)?;
    } else if jsonl {
        print_jsonl(matches)?;
    } else if files_only {
        for m in matches {
            println!("./{}", m.path);
        }
    } else {
        let has_context = matches
            .iter()
            .any(|m| !m.before.is_empty() || !m.after.is_empty());
        let mut last_path: Option<&str> = None;
        let mut last_tag: Option<String> = None;
        for (idx, m) in matches.iter().enumerate() {
            if has_context && idx > 0 {
                println!("--");
            }
            if last_path != Some(m.path.as_str()) {
                last_path = Some(&m.path);
                last_tag = None;
            }
            for ctx in &m.before {
                println!("./{}-{}- {}", m.path, ctx.line, ctx.text);
            }
            let tag = smgrep_core::format_match_symbol_tag(
                m.symbol.as_deref(),
                m.symbol_kind.as_deref(),
                m.symbol_range,
            );
            let suffix = match tag {
                Some(ref t) if last_tag.as_deref() != Some(t.as_str()) => {
                    last_tag = Some(t.clone());
                    format!("  {t}")
                }
                _ => String::new(),
            };
            println!("./{}:{}: {}{suffix}", m.path, m.line, m.text);
            for ctx in &m.after {
                println!("./{}-{}- {}", m.path, ctx.line, ctx.text);
            }
        }
    }
    Ok(())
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

#[cfg(all(unix, feature = "cuda"))]
fn maybe_reexec_with_cuda_env() {
    use std::os::unix::process::CommandExt;
    if std::env::var_os("SMGREP_CUDA_ENV_APPLIED").is_some() {
        return;
    }
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return;
    };
    let mut lib_dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if dir.is_dir() {
                lib_dirs.push(dir.to_path_buf());
            }
        }
    }
    for sub in [".cache/smgrep/bin", ".cache/smgrep/lib"] {
        let p = home.join(sub);
        if p.is_dir() {
            lib_dirs.push(p);
        }
    }
    if lib_dirs.is_empty() {
        return;
    }
    let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
    let needed: Vec<String> = lib_dirs
        .into_iter()
        .map(|p| p.display().to_string())
        .filter(|s| !existing.split(':').any(|e| e == s))
        .collect();
    if needed.is_empty() {
        return;
    }
    let new_ld = if existing.is_empty() {
        needed.join(":")
    } else {
        format!("{}:{existing}", needed.join(":"))
    };
    if let Ok(exe) = std::env::current_exe() {
        let mut cmd = std::process::Command::new(exe);
        cmd.args(std::env::args_os().skip(1))
            .env("LD_LIBRARY_PATH", new_ld)
            .env("SMGREP_CUDA_ENV_APPLIED", "1");
        let _ = cmd.exec();
    }
}

#[cfg(not(all(unix, feature = "cuda")))]
fn maybe_reexec_with_cuda_env() {}

async fn resolve_daemon_client(runtime_dir: &std::path::Path) -> Result<DaemonClient> {
    let port = std::env::var("SMGREP_PORT")
        .ok()
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(DEFAULT_DAEMON_PORT);
    let (_, client) = DaemonClient::ensure_running(
        runtime_dir,
        port,
        DEFAULT_DAEMON_IDLE_SECS,
        DEFAULT_RERANKER_IDLE_SECS,
        DEFAULT_WORKSPACE_IDLE_SECS,
    )
    .await?;
    Ok(client)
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
        rerank: args.rerank,
        rerank_top: args.rerank_top,
        content: args.content,
        per_file: args.per_file.unwrap_or(0),
        limit: args.limit.unwrap_or(8),
        strict: args.strict,
        snippet_lines: args.snippet,
        snippet_terms: Vec::new(),
    }
}

fn print_index_report(report: &smgrep_engine::store::IndexReport, json: bool) -> Result<()> {
    if json {
        print_compact_json(report)?;
    } else {
        let secs = report.elapsed_ms as f64 / 1000.0;
        println!(
            "indexed {} files ({} chunks added, {} total files, {} total chunks, {}d {}) in {:.2}s",
            report.files_indexed,
            report.chunks_added,
            report.total_files,
            report.total_chunks,
            report.dimensions,
            report.model,
            secs
        );
        if report.files_skipped > 0 || report.files_removed > 0 {
            println!(
                "  skipped={} removed={}",
                report.files_skipped, report.files_removed
            );
        }
    }
    for w in &report.warnings {
        eprintln!("warning: {w}");
    }
    Ok(())
}

fn render_files_output(entries: &[smgrep_core::FileEntry], json: bool) -> Result<()> {
    if json {
        return print_compact_json(&entries);
    }
    for entry in entries {
        println!("{}", entry.path);
    }
    Ok(())
}

fn render_outline_outputs(
    groups: &[(String, Vec<smgrep_core::SymbolOutline>)],
    json: bool,
) -> Result<()> {
    if json {
        if groups.len() == 1 {
            return print_compact_json(&groups[0].1);
        }
        let mapped: Vec<_> = groups
            .iter()
            .map(|(file, symbols)| serde_json::json!({ "path": file, "symbols": symbols }))
            .collect();
        return print_compact_json(&mapped);
    }
    for (idx, (file, symbols)) in groups.iter().enumerate() {
        if idx > 0 {
            println!();
        }
        if symbols.is_empty() {
            println!("{file} (0 symbols)");
            continue;
        }
        let noun = if symbols.len() == 1 {
            "symbol"
        } else {
            "symbols"
        };
        println!(
            "{file} ({} {noun})\n{}",
            symbols.len(),
            smgrep_core::format_symbol_outline_rows(symbols)
        );
    }
    Ok(())
}

fn cap_read_end(start_line: usize, end_line: usize, full: bool) -> usize {
    if full {
        end_line
    } else {
        end_line.min(start_line.saturating_add(DEFAULT_READ_MAX_LINES - 1))
    }
}

fn render_read_output(
    file: &str,
    start_line: usize,
    requested_end: usize,
    capped_end: usize,
    snippet: &str,
    json: bool,
) -> Result<()> {
    let line_count = snippet.lines().count();
    let actual_end = if line_count == 0 {
        start_line
    } else {
        start_line + line_count - 1
    };
    let truncated = requested_end > capped_end && line_count >= DEFAULT_READ_MAX_LINES;
    if json {
        return print_compact_json(&serde_json::json!({
            "path": file,
            "start": start_line,
            "end": actual_end,
            "truncated": truncated,
            "content": snippet,
        }));
    }
    let truncated_note = if truncated {
        " (truncated to 150 lines; pass --full or smaller range)"
    } else {
        ""
    };
    if snippet.is_empty() {
        println!("{file}:{start_line}-{actual_end}{truncated_note}\n(empty)");
    } else {
        println!(
            "{file}:{start_line}-{actual_end}{truncated_note}\n{}",
            smgrep_core::format_numbered_lines(snippet, start_line)
        );
    }
    Ok(())
}

fn render_read_symbol_outputs(results: &[smgrep_core::ReadSymbolResult], json: bool) -> Result<()> {
    if json {
        if results.len() == 1 {
            return print_compact_json(&results[0]);
        }
        return print_compact_json(&results);
    }
    for (idx, res) in results.iter().enumerate() {
        if idx > 0 {
            println!();
        }
        let suffix = if res.truncated {
            format!(" (truncated, total {} lines)", res.total_lines)
        } else {
            String::new()
        };
        let numbered = smgrep_core::format_numbered_lines(&res.content, res.start);
        println!(
            "{}:{}-{} [{} {}]{suffix}\n{numbered}",
            res.path, res.start, res.end, res.kind, res.symbol
        );
    }
    Ok(())
}

fn render_status_output(st: &smgrep_core::IndexStatus, json: bool) -> Result<()> {
    if json {
        return print_compact_json(st);
    }
    println!("{}", smgrep_core::format_index_status(st));
    Ok(())
}

fn render_clean_output(report: &smgrep_core::CleanReport, json: bool) -> Result<()> {
    if json {
        return print_compact_json(report);
    }
    if report.removed {
        println!("removed index at {}", report.path);
    } else {
        println!("no index found at {}", report.path);
    }
    Ok(())
}

fn render_diff_output(res: &smgrep_core::GitDiffResult, json: bool) -> Result<()> {
    if json {
        return print_compact_json(res);
    }
    if res.clean || res.files.is_empty() {
        println!("branch={} | clean", res.branch);
    } else {
        println!("branch={} | {} changed", res.branch, res.files.len());
        for f in &res.files {
            println!("  {}  {} (+{}/-{})", f.status, f.path, f.added, f.deleted);
        }
    }
    if let Some(patch) = &res.patch {
        let trimmed = patch.trim_end();
        if !trimmed.is_empty() {
            println!("{trimmed}");
        }
    }
    Ok(())
}

fn render_recent_output(commits: &[smgrep_core::GitCommitEntry], json: bool) -> Result<()> {
    if json {
        return print_compact_json(&commits);
    }
    if commits.is_empty() {
        println!("(no commits)");
        return Ok(());
    }
    for c in commits {
        let files: Vec<&str> = c.files.iter().map(String::as_str).collect();
        println!(
            "{}",
            smgrep_core::format_git_commit_entry(&c.hash, &c.date, &c.author, &c.subject, &files)
        );
    }
    Ok(())
}

fn format_doctor_llama_state(bin: &str, caps: LlamaServerCapabilities) -> String {
    format!(
        "ok ({bin}) [--pooling mean: {}, -fa on: {}, -mm: {}]",
        if caps.pooling_mean {
            "ok"
        } else {
            "unsupported"
        },
        if caps.flash_attn { "ok" } else { "unsupported" },
        if caps.mmproj { "ok" } else { "unsupported" },
    )
}

fn render_search_hits(hits: &[smgrep_core::SearchHit], json: bool, jsonl: bool) -> Result<()> {
    if json {
        print_compact_json(&hits)?;
    } else if jsonl {
        print_jsonl(hits)?;
    } else {
        for h in hits {
            if let Some(visual_header) = smgrep_core::format_visual_hit_header(
                &h.path,
                h.start_line,
                h.symbol.as_deref(),
                h.signature.as_deref(),
                h.kind.as_deref(),
                h.score,
                h.match_pct,
            ) {
                println!("{visual_header}");
                continue;
            }
            let display_path = if h.path.starts_with("./") {
                h.path.clone()
            } else {
                format!("./{}", h.path)
            };
            if let Some(pct) = h.match_pct {
                println!(
                    "{display_path}:{}-{} ({pct:.1}% match)",
                    h.start_line, h.end_line
                );
            } else {
                println!(
                    "{display_path}:{}-{} ({:.3})",
                    h.start_line, h.end_line, h.score
                );
            }
            if let Some(snip) = &h.snippet {
                println!("{snip}");
            }
            if let Some(code) = &h.content {
                let lang = smgrep_core::fence_lang_from_path(&h.path);
                let numbered = smgrep_core::format_numbered_lines(code.trim_end(), h.start_line);
                println!("```{lang}\n{numbered}\n```");
            }
        }
    }
    Ok(())
}

fn execute_search_sync_fast(root: &std::path::Path, query: String, args: SearchArgs) -> Result<()> {
    let opts = build_search_options(&args);
    if opts.rerank {
        maybe_reexec_with_cuda_env();
    }
    let hits = LocalEngine::new(root)?.search_sync(&query, &opts)?;
    render_search_hits(&hits, args.json, args.jsonl)
}

async fn execute_search(
    root: &std::path::Path,
    runtime_dir: &std::path::Path,
    query: String,
    args: SearchArgs,
) -> Result<()> {
    let opts = build_search_options(&args);
    let canon = root.canonicalize()?;
    let hits = resolve_daemon_client(runtime_dir)
        .await?
        .search(&canon, &query, opts)
        .await?;
    render_search_hits(&hits, args.json, args.jsonl)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let runtime_dir = cli.runtime_dir.clone().unwrap_or_else(default_runtime_dir);

    let Some(command) = cli.command else {
        if let Some(query) = cli.query {
            if cli.regex_mode {
                let opts = build_regex_options(
                    cli.search.path,
                    Vec::new(),
                    cli.rx,
                    cli.search.limit.unwrap_or(20),
                );
                let files_only = opts.files_with_matches;
                let matches = LocalEngine::new(&cli.root)?.regex_sync(&query, &opts)?;
                render_regex_output(&matches, files_only, cli.search.json, cli.search.jsonl)?;
            } else if cli.no_daemon {
                execute_search_sync_fast(&cli.root, query, cli.search)?;
            } else {
                block_on_client(execute_search(&cli.root, &runtime_dir, query, cli.search))?;
            }
        } else {
            Cli::command().print_help()?;
            println!();
        }
        return Ok(());
    };

    match command {
        Commands::Regex {
            pattern,
            path,
            paths,
            flags,
            limit,
            json,
            jsonl,
        } => {
            let opts = build_regex_options(path, paths, flags, limit);
            let files_only = opts.files_with_matches;
            let matches = LocalEngine::new(&cli.root)?.regex_sync(&pattern, &opts)?;
            render_regex_output(&matches, files_only, json, jsonl)?;
        }
        Commands::Files {
            glob,
            path,
            limit,
            json,
        } if cli.no_daemon => {
            let opts = FilesOptions { glob, path, limit };
            let entries = LocalEngine::new(&cli.root)?.files_sync(&opts)?;
            render_files_output(&entries, json)?;
        }
        Commands::Outline { files, json } if cli.no_daemon => {
            let engine = LocalEngine::new(&cli.root)?;
            let mut groups = Vec::with_capacity(files.len());
            for file in files {
                let symbols = engine.outline_sync(&file)?;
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
        } if cli.no_daemon => {
            let capped_end = cap_read_end(start_line, end_line, full);
            let snippet = LocalEngine::new(&cli.root)?.read_sync(&file, start_line, capped_end)?;
            render_read_output(&file, start_line, end_line, capped_end, &snippet, json)?;
        }
        Commands::ReadSymbol {
            file,
            symbols,
            start_line,
            max_lines,
            json,
        } if cli.no_daemon => {
            let engine = LocalEngine::new(&cli.root)?;
            let hint = if symbols.len() == 1 { start_line } else { None };
            let mut results = Vec::with_capacity(symbols.len());
            for symbol in symbols {
                results.push(engine.read_symbol_sync(&file, &symbol, hint, Some(max_lines))?);
            }
            render_read_symbol_outputs(&results, json)?;
        }
        Commands::Index {
            model,
            force,
            switch_model,
            json,
        } if cli.no_daemon => {
            maybe_reexec_with_cuda_env();
            let report = LocalEngine::new(&cli.root)?.index_auto_sync(
                model.as_deref(),
                &IndexOptions {
                    force,
                    switch_model,
                },
            )?;
            print_index_report(&report, json)?;
        }
        Commands::Status { json } if cli.no_daemon => {
            let st = LocalEngine::new(&cli.root)?.status_sync()?;
            render_status_output(&st, json)?;
        }
        Commands::Clean { json } if cli.no_daemon || !runtime_dir.join("daemon.json").exists() => {
            let report = LocalEngine::new(&cli.root)?.clean_sync()?;
            render_clean_output(&report, json)?;
        }
        Commands::Init { force, json } => {
            let report = LocalEngine::new(&cli.root)?.init_sync(force)?;
            if json {
                print_compact_json(&report)?;
            } else {
                println!("stacks: {}", report.detected_stacks.join(", "));
                if !report.noisy_dirs.is_empty() {
                    println!("noisy dirs: {}", report.noisy_dirs.join(", "));
                }
                let state = |created: bool| {
                    if created {
                        "created"
                    } else {
                        "kept (use --force to overwrite)"
                    }
                };
                println!("  {}: {}", report.ignore_path, state(report.created_ignore));
                println!("  {}: {}", report.config_path, state(report.created_config));
                if report.created_config {
                    println!(
                        "  next: review .smgrep.toml and run `smgrep trust` to allow verify/custom LSP commands"
                    );
                }
            }
        }
        Commands::RepoMap {
            scope,
            max_tokens,
            json,
        } if cli.no_daemon => {
            let res = LocalEngine::new(&cli.root)?.repo_map_sync(&RepoMapOptions {
                scope,
                max_tokens,
                max_sigs: None,
            })?;
            if json {
                print_compact_json(&res)?;
            } else {
                println!("{}", res.text);
            }
        }
        Commands::Verify { cmd, json } if cli.no_daemon => {
            let res = LocalEngine::new(&cli.root)?.verify_sync(&VerifyOptions {
                command: cmd,
                ..VerifyOptions::default()
            })?;
            if json {
                print_compact_json(&res)?;
            } else {
                println!("{}", res.text);
            }
            if !res.ok {
                std::process::exit(1);
            }
        }
        Commands::Search { query, args } if cli.no_daemon => {
            execute_search_sync_fast(&cli.root, query, args)?;
        }
        Commands::Daemon {
            action:
                DaemonAction::Start {
                    port,
                    idle_secs,
                    reranker_idle_secs,
                    workspace_idle_secs,
                    lsp_idle_secs,
                    foreground: true,
                },
        } => {
            block_on_server(async move {
                let mut cfg = DaemonConfig {
                    port,
                    runtime_dir,
                    daemon_idle_secs: idle_secs,
                    reranker_idle_secs,
                    workspace_idle_secs,
                    ..DaemonConfig::default()
                };
                cfg.lsp.idle_secs = lsp_idle_secs;
                run_daemon_foreground(cfg).await
            })?;
        }
        Commands::Mcp {
            transport,
            allow_roots,
            read_only,
            no_verify,
            toolset,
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
            let mcp_toolset = match toolset {
                McpToolsetArg::Hybrid => smgrep_mcp::McpToolset::Hybrid,
                McpToolsetArg::CliHybrid => smgrep_mcp::McpToolset::CliHybrid,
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
            ))?;
        }
        Commands::Trust {
            revoke,
            list,
            status,
            json,
        } => {
            if list {
                let entries = list_trusted_workspaces()?;
                if json {
                    let mapped: std::collections::BTreeMap<_, _> = entries.into_iter().collect();
                    print_compact_json(&mapped)?;
                } else if entries.is_empty() {
                    println!("No trusted workspaces recorded.");
                } else {
                    for (path, rec) in entries {
                        let sha = rec.config_sha256.as_deref().unwrap_or("none");
                        println!("{path} (.smgrep.toml sha256={sha})");
                    }
                }
            } else if revoke {
                let removed = untrust_workspace(&cli.root)?;
                if json {
                    print_compact_json(&serde_json::json!({
                        "root": cli.root.canonicalize().unwrap_or(cli.root),
                        "revoked": removed
                    }))?;
                } else if removed {
                    println!("Revoked workspace trust.");
                } else {
                    println!("Workspace was not trusted.");
                }
            } else if status {
                let st = workspace_trust_status(&cli.root)?;
                if json {
                    print_compact_json(&st)?;
                } else {
                    println!(
                        "trust: {} ({})",
                        if st.trusted { "trusted" } else { "untrusted" },
                        st.reason
                    );
                    println!("  root: {}", st.root);
                    if !st.verify_commands.is_empty() {
                        println!("  [verify].commands: {}", st.verify_commands.join("; "));
                    }
                    if !st.custom_lsp_servers.is_empty() {
                        println!("  [lsp.*]: {}", st.custom_lsp_servers.join("; "));
                    }
                }
            } else {
                let st = trust_workspace(&cli.root)?;
                if json {
                    print_compact_json(&st)?;
                } else {
                    println!("Trusted workspace: {}", st.root);
                    if let Some(ref sha) = st.config_sha256 {
                        println!("  .smgrep.toml sha256: {sha}");
                    } else {
                        println!("  .smgrep.toml: absent");
                    }
                    if !st.verify_commands.is_empty() {
                        println!("  [verify].commands: {}", st.verify_commands.join("; "));
                    }
                    if !st.custom_lsp_servers.is_empty() {
                        println!("  [lsp.*]: {}", st.custom_lsp_servers.join("; "));
                    }
                }
            }
        }
        other => {
            block_on_client(run_async_command(
                cli.root,
                cli.no_daemon,
                runtime_dir,
                other,
            ))?;
        }
    }

    Ok(())
}

async fn run_async_command(
    root_arg: PathBuf,
    no_daemon: bool,
    runtime_dir: PathBuf,
    command: Commands,
) -> Result<()> {
    match command {
        Commands::Daemon { action } => match action {
            DaemonAction::Start {
                port,
                idle_secs,
                reranker_idle_secs,
                workspace_idle_secs,
                lsp_idle_secs: _,
                foreground: _,
            } => {
                let (info, _) = DaemonClient::ensure_running(
                    &runtime_dir,
                    port,
                    idle_secs,
                    reranker_idle_secs,
                    workspace_idle_secs,
                )
                .await?;
                print_compact_json(&info)?;
            }
            DaemonAction::Stop => {
                if let Some((_, client)) = DaemonClient::discover_healthy(&runtime_dir).await {
                    let resp = client.shutdown().await?;
                    for _ in 0..25 {
                        if DaemonClient::discover_healthy(&runtime_dir).await.is_none() {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(40)).await;
                    }
                    print_compact_json(&resp)?;
                } else {
                    remove_discovery_force(&runtime_dir);
                    print_compact_json(&serde_json::json!({
                        "ok": true,
                        "message": "Daemon was already stopped"
                    }))?;
                }
            }
            DaemonAction::Status => {
                if let Some((_, client)) =
                    DaemonClient::discover_healthy_readonly(&runtime_dir).await
                {
                    let health = client.health().await?;
                    print_compact_json(&health)?;
                } else {
                    print_compact_json(&serde_json::json!({
                        "running": false
                    }))?;
                }
            }
        },
        Commands::Files {
            glob,
            path,
            limit,
            json,
        } => {
            let opts = FilesOptions { glob, path, limit };
            let root = root_arg.canonicalize()?;
            let entries = resolve_daemon_client(&runtime_dir)
                .await?
                .files(&root, opts)
                .await?;
            render_files_output(&entries, json)?;
        }
        Commands::Outline { files, json } => {
            let root = root_arg.canonicalize()?;
            let client = resolve_daemon_client(&runtime_dir).await?;
            let mut groups = Vec::with_capacity(files.len());
            for file in files {
                let symbols = client.outline(&root, &file).await?;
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
            let root = root_arg.canonicalize()?;
            let capped_end = cap_read_end(start_line, end_line, full);
            let snippet = resolve_daemon_client(&runtime_dir)
                .await?
                .read(&root, &file, start_line, capped_end)
                .await?;
            render_read_output(&file, start_line, end_line, capped_end, &snippet, json)?;
        }
        Commands::ReadSymbol {
            file,
            symbols,
            start_line,
            max_lines,
            json,
        } => {
            let root = root_arg.canonicalize()?;
            let client = resolve_daemon_client(&runtime_dir).await?;
            let hint = if symbols.len() == 1 { start_line } else { None };
            let mut results = Vec::with_capacity(symbols.len());
            for symbol in symbols {
                results.push(
                    client
                        .read_symbol(&root, &file, &symbol, hint, Some(max_lines))
                        .await?,
                );
            }
            render_read_symbol_outputs(&results, json)?;
        }
        Commands::Index {
            model,
            force,
            switch_model,
            json,
        } => {
            let root = root_arg.canonicalize()?;
            let report = resolve_daemon_client(&runtime_dir)
                .await?
                .index(&IndexRequest {
                    root,
                    model,
                    force,
                    switch_model,
                })
                .await?;
            print_index_report(&report, json)?;
        }
        Commands::Status { json } => {
            let root = root_arg.canonicalize()?;
            let st = resolve_daemon_client(&runtime_dir)
                .await?
                .status(&root)
                .await?;
            render_status_output(&st, json)?;
        }
        Commands::Clean { json } => {
            let report =
                if let Some((_, client)) = DaemonClient::discover_healthy(&runtime_dir).await {
                    let root = root_arg.canonicalize()?;
                    client.clean(&root).await?
                } else {
                    LocalEngine::new(&root_arg)?.clean_sync()?
                };
            render_clean_output(&report, json)?;
        }
        Commands::Search { query, args } => {
            execute_search(&root_arg, &runtime_dir, query, args).await?;
        }
        Commands::RepoMap {
            scope,
            max_tokens,
            json,
        } => {
            let root = root_arg.canonicalize()?;
            let res = resolve_daemon_client(&runtime_dir)
                .await?
                .repo_map(
                    &root,
                    &RepoMapOptions {
                        scope,
                        max_tokens,
                        max_sigs: None,
                    },
                )
                .await?;
            if json {
                print_compact_json(&res)?;
            } else {
                println!("{}", res.text);
            }
        }
        Commands::Verify { cmd, json } => {
            let root = root_arg.canonicalize()?;
            let res = resolve_daemon_client(&runtime_dir)
                .await?
                .verify(
                    &root,
                    &VerifyOptions {
                        command: cmd,
                        ..VerifyOptions::default()
                    },
                )
                .await?;
            if json {
                print_compact_json(&res)?;
            } else {
                println!("{}", res.text);
            }
            if !res.ok {
                std::process::exit(1);
            }
        }
        Commands::Doctor { json } => {
            let gpu = if cfg!(feature = "cuda") {
                "cuda (auto-fallback to CPU if unavailable)"
            } else if cfg!(feature = "coreml") {
                "coreml"
            } else if cfg!(feature = "directml") {
                "directml"
            } else {
                "cpu (portable default)"
            };
            let (daemon_state, daemon_version_mismatch) =
                match DaemonClient::discover_healthy_readonly(&runtime_dir).await {
                    Some((info, _)) => {
                        let local_fp = current_binary_fingerprint();
                        let mismatch = if info.version != env!("CARGO_PKG_VERSION") {
                            Some(info.version.clone())
                        } else if is_daemon_binary_stale(&info, local_fp.as_deref()) {
                            Some(format!("{} (rebuilt binary on disk)", info.version))
                        } else {
                            None
                        };
                        (
                            format!(
                                "running at {} (pid {}, v{})",
                                info.base_url(),
                                info.pid,
                                info.version
                            ),
                            mismatch,
                        )
                    }
                    None => ("stopped (auto-start enabled)".to_string(), None),
                };
            let (llama_state, llama_pooling_mean, llama_flash_attn, llama_mmproj) =
                match resolve_llama_server_embed_bin() {
                    Ok(p) => {
                        let caps = check_llama_server_capabilities(&p);
                        (
                            format_doctor_llama_state(&p, caps),
                            caps.pooling_mean,
                            caps.flash_attn,
                            caps.mmproj,
                        )
                    }
                    Err(_) => (
                        format!(
                            "not found in PATH / ~/.cache/smgrep/bin (required for default {DEFAULT_MODEL_ID} GPU preset)"
                        ),
                        false,
                        false,
                        false,
                    ),
                };
            let home_dir = resolve_user_home_dir().unwrap_or_else(|| PathBuf::from("."));
            let cache_root = home_dir.join(".cache/smgrep");
            let hf_hub_cache = home_dir.join(".cache/huggingface/hub");

            let resolve_cached_sha = |primary_dir: &str,
                                      staging_dir: Option<&str>,
                                      file: &str,
                                      expected_sha: &str|
             -> (bool, bool) {
                let official = cache_root.join(primary_dir).join(file);
                let candidate = if official.is_file() {
                    Some(official)
                } else {
                    staging_dir
                        .map(|s| cache_root.join(s).join(file))
                        .filter(|p| p.is_file())
                };
                match candidate {
                    Some(p) => {
                        let ok = file_sha256_hex(&p)
                            .map(|h| h == expected_sha)
                            .unwrap_or(false);
                        (true, ok)
                    }
                    None => (false, false),
                }
            };

            let (gemma_gguf_present, gemma_gguf_sha_ok) = resolve_cached_sha(
                GEMMA2_CACHE_DIR,
                Some(GEMMA2_STAGING_CACHE_DIR),
                GEMMA2_Q8_0_FILENAME,
                GEMMA2_Q8_0_SHA256,
            );
            let (gemma_tok_present, gemma_tok_sha_ok) = resolve_cached_sha(
                GEMMA2_CACHE_DIR,
                Some(GEMMA2_STAGING_CACHE_DIR),
                "tokenizer.json",
                GEMMA2_TOKENIZER_SHA256,
            );
            let gemma_ok = gemma_gguf_sha_ok && gemma_tok_sha_ok;

            let (nemotron_gguf_present, nemotron_gguf_sha_ok) = resolve_cached_sha(
                NEMOTRON_CACHE_DIR,
                None,
                NEMOTRON_Q6_K_FILENAME,
                NEMOTRON_Q6_K_SHA256,
            );
            let (nemotron_tok_present, nemotron_tok_sha_ok) = resolve_cached_sha(
                NEMOTRON_CACHE_DIR,
                None,
                "tokenizer.json",
                NEMOTRON_TOKENIZER_SHA256,
            );
            let nemotron_ok = nemotron_gguf_sha_ok && nemotron_tok_sha_ok;

            let format_mmproj = |status: &MmprojCacheStatus, opt_in_hint: &str| match status {
                MmprojCacheStatus::Cached { sha_ok: true, .. } => (
                    "cached",
                    format!("cached (sha256 ok, opt-in {opt_in_hint})"),
                ),
                MmprojCacheStatus::Cached { sha_ok: false, .. } => {
                    ("corrupted", "corrupted (sha256 mismatch)".to_string())
                }
                MmprojCacheStatus::Staged { sha_ok: true, .. } => (
                    "staged",
                    format!("staged (reused on demand when {opt_in_hint} is enabled)"),
                ),
                MmprojCacheStatus::Staged { sha_ok: false, .. } => (
                    "corrupted",
                    "staged corrupted (sha256 mismatch)".to_string(),
                ),
                MmprojCacheStatus::Missing => (
                    "not_downloaded",
                    format!("not downloaded (opt-in via {opt_in_hint})"),
                ),
            };

            let active_mmproj_model = if cfg!(feature = "cuda") {
                DEFAULT_MODEL_ID
            } else {
                "embeddinggemma-2-q8-768"
            };
            let gemma_mmproj_status = inspect_mmproj_status_for_model("embeddinggemma-2-q8-768");
            let nemotron_mmproj_status =
                inspect_mmproj_status_for_model("nemotron-3.5-embed-q6-1024");
            let active_mmproj_status = inspect_mmproj_status_for_model(active_mmproj_model);
            let (gemma_mmproj_json, gemma_mmproj_label) =
                format_mmproj(&gemma_mmproj_status, "[visual]/[audio]");
            let (nemotron_mmproj_json, _) =
                format_mmproj(&nemotron_mmproj_status, "[visual].enabled = true");
            let (active_mmproj_json, _) = format_mmproj(&active_mmproj_status, "[visual]/[audio]");
            let pdftoppm_bin = detect_pdftoppm_bin();
            let ffmpeg_bin = detect_ffmpeg_bin();

            let qwen_ok = cache_root
                .join("qwen3_embedding_0.6b_gguf/Qwen3-Embedding-0.6B-Q8_0.gguf")
                .is_file();
            let qwen_tok_ok = cache_root
                .join("qwen3_embedding_0.6b_gguf/tokenizer.json")
                .is_file();
            let jina_ok = cache_root
                .join("jina_reranker_v2_fp16/model_fp16.onnx")
                .is_file();
            let mxbai_ok = hf_hub_cache
                .join("models--mixedbread-ai--mxbai-embed-xsmall-v1")
                .exists();

            let ws_canon = root_arg.canonicalize().unwrap_or_else(|_| root_arg.clone());
            let active_binary = std::env::current_exe()
                .ok()
                .map(|p| p.display().to_string());
            let extra_bin_dirs = [home_dir.join(".cargo/bin"), home_dir.join(".local/bin")];
            let installed_binaries =
                detect_smgrep_binaries(std::env::var_os("PATH").as_deref(), &extra_bin_dirs);
            let duplicate_binaries: Vec<String> = if installed_binaries.len() > 1 {
                installed_binaries
            } else {
                Vec::new()
            };
            let lsp_servers = detected_native_lsp_servers(&ws_canon);
            let custom_lsp_servers = detected_custom_lsp_servers(&ws_canon);
            let stacks = detect_stacks(&ws_canon);
            let has_ignore = ws_canon.join(IGNORE_FILENAME).is_file();
            let has_config = ws_canon.join(CONFIG_FILENAME).is_file();
            let trust_st = workspace_trust_status(&ws_canon).ok();
            let workspace_trusted = trust_st.as_ref().is_some_and(|s| s.trusted);
            let legacy_ignores: Vec<&str> = [".ckignore", ".osgrepignore"]
                .into_iter()
                .filter(|f| ws_canon.join(f).is_file())
                .collect();
            if json {
                let custom_lsp_json: std::collections::BTreeMap<_, _> = custom_lsp_servers
                    .iter()
                    .map(|(name, bin, exts)| {
                        (
                            name.clone(),
                            serde_json::json!({ "binary": bin, "extensions": exts }),
                        )
                    })
                    .collect();
                let payload = serde_json::json!({
                    "version": env!("CARGO_PKG_VERSION"),
                    "binaryPath": active_binary,
                    "duplicateBinaries": duplicate_binaries,
                    "daemonVersionMismatch": daemon_version_mismatch,
                    "os": std::env::consts::OS,
                    "arch": std::env::consts::ARCH,
                    "defaultModel": DEFAULT_MODEL_ID,
                    "onnxEp": gpu,
                    "llamaServer": llama_state,
                    "llamaPoolingMean": llama_pooling_mean,
                    "llamaFlashAttn": llama_flash_attn,
                    "llamaMmproj": llama_mmproj,
                    "daemon": daemon_state,
                    "models": {
                        "embeddinggemma2Q8768": gemma_ok,
                        "embeddinggemma2Sha256Ok": gemma_gguf_sha_ok,
                        "embeddinggemma2TokenizerSha256Ok": gemma_tok_sha_ok,
                        "embeddinggemma2Mmproj": gemma_mmproj_json,
                        "mmproj": active_mmproj_json,
                        "nemotron35EmbedQ61024": nemotron_ok,
                        "nemotronSha256Ok": nemotron_gguf_sha_ok,
                        "nemotronTokenizerSha256Ok": nemotron_tok_sha_ok,
                        "nemotronMmproj": nemotron_mmproj_json,
                        "qwen3Emb06bGguf": qwen_ok && qwen_tok_ok,
                        "jinaV2Fp16": jina_ok,
                        "mxbaiXsmall": mxbai_ok
                    },
                    "pdftoppm": pdftoppm_bin,
                    "ffmpeg": ffmpeg_bin,
                    "lspServers": lsp_servers.iter().map(|(k, v)| (k.clone(), v.clone())).collect::<std::collections::BTreeMap<_, _>>(),
                    "customLspServers": custom_lsp_json,
                    "workspace": {
                        "root": ws_canon,
                        "stacks": stacks,
                        "hasSmgrepIgnore": has_ignore,
                        "hasSmgrepToml": has_config,
                        "trusted": workspace_trusted,
                        "legacyIgnores": legacy_ignores
                    }
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
                return Ok(());
            }

            println!("smgrep doctor v{}", env!("CARGO_PKG_VERSION"));
            if let Some(ref exe) = active_binary {
                println!("  {:<15} {exe}", "binary:");
            }
            println!(
                "  {:<15} {}/{}",
                "os/arch:",
                std::env::consts::OS,
                std::env::consts::ARCH
            );
            println!("  {:<15} {DEFAULT_MODEL_ID}", "default model:");
            println!("  {:<15} {gpu}", "onnx ep:");
            println!("  {:<15} {llama_state}", "llama-server:");
            println!("  {:<15} {daemon_state}", "daemon:");
            println!("  models (~/.cache/smgrep):");
            let sha_label = |present: bool, sha_ok: bool| -> &'static str {
                if !present {
                    "missing (auto-downloaded on first index)"
                } else if sha_ok {
                    "present (sha256 ok)"
                } else {
                    "corrupted (sha256 mismatch)"
                }
            };
            println!(
                "    {:<28} {} (tokenizer.json: {})",
                "embeddinggemma-2-q8-768:",
                sha_label(gemma_gguf_present, gemma_gguf_sha_ok),
                sha_label(gemma_tok_present, gemma_tok_sha_ok)
            );
            println!(
                "    {:<28} {gemma_mmproj_label}",
                "embeddinggemma-2-mmproj:"
            );
            println!(
                "    {:<28} {}",
                "pdftoppm (PDF visual):",
                match &pdftoppm_bin {
                    Some(bin) => format!("ok ({bin})"),
                    None => "missing (optional; install poppler-utils for PDF visual search)"
                        .to_string(),
                }
            );
            println!(
                "    {:<28} {}",
                "ffmpeg (audio opt-in):",
                match &ffmpeg_bin {
                    Some(bin) => format!("ok ({bin})"),
                    None => "missing (optional; install ffmpeg for [audio] indexing)".to_string(),
                }
            );
            println!(
                "    {:<28} {}",
                "mxbai-xsmall:",
                if mxbai_ok {
                    "present (hf-hub CPU fallback)"
                } else {
                    "not cached (CPU fallback; auto-downloaded on CPU index)"
                }
            );
            println!(
                "    {:<28} {} (legacy GPU preset)",
                "nemotron-3.5-embed-q6-1024:",
                if nemotron_ok {
                    "present (sha256 ok)"
                } else if nemotron_gguf_present || nemotron_tok_present {
                    "incomplete/corrupted"
                } else {
                    "not cached"
                }
            );
            println!(
                "    {:<28} {} (tokenizer.json: {})",
                "qwen3-emb-0.6b-gguf:",
                if qwen_ok {
                    "present (legacy preset)"
                } else {
                    "not cached (optional legacy preset)"
                },
                if qwen_tok_ok { "present" } else { "not cached" }
            );
            println!(
                "    {:<28} {}",
                "jina-v2-fp16:",
                if jina_ok {
                    "present (optional legacy --rerank, CC-BY-NC-4.0)"
                } else {
                    "not cached (optional legacy --rerank only)"
                }
            );
            println!("  lsp servers:");
            for (lang, bin) in &lsp_servers {
                println!("    {lang:<8} {bin}");
            }
            if !custom_lsp_servers.is_empty() {
                println!("  custom lsp (.smgrep.toml):");
                for (name, bin, exts) in &custom_lsp_servers {
                    println!("    {name:<8} {bin} [{}]", exts.join(", "));
                }
            }
            println!(
                "  {:<15} stacks=[{}] .smgrepignore={} .smgrep.toml={} trusted={}",
                "workspace:",
                stacks.join(", "),
                has_ignore,
                has_config,
                workspace_trusted
            );
            if !legacy_ignores.is_empty() {
                println!(
                    "  {:<15} legacy ignore file(s) detected ({}); prefer .smgrepignore",
                    "warning:",
                    legacy_ignores.join(", ")
                );
            }
            if !duplicate_binaries.is_empty() {
                println!(
                    "  {:<15} multiple distinct `smgrep` binaries found ({}); remove older copies, run `smgrep daemon stop`, and restart your MCP client",
                    "warning:",
                    duplicate_binaries.join(", ")
                );
            }
            if let Some(ref daemon_ver) = daemon_version_mismatch {
                println!(
                    "  {:<15} running daemon v{daemon_ver} differs from CLI v{}; run `smgrep daemon stop` and restart your MCP client",
                    "warning:",
                    env!("CARGO_PKG_VERSION")
                );
            }
            if !cfg!(feature = "cuda") {
                println!("  CPU-only tip: pass `--model mxbai-xsmall` when indexing without GPU");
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
            let root = root_arg.canonicalize()?;
            let opts = GitDiffOptions {
                base,
                staged,
                path,
                patch,
                limit,
            };
            let res = if no_daemon {
                smgrep_engine::git::git_diff(&root, &opts).await?
            } else {
                resolve_daemon_client(&runtime_dir)
                    .await?
                    .git_diff(&root, opts)
                    .await?
            };
            render_diff_output(&res, json)?;
        }
        Commands::Recent {
            limit,
            path,
            files,
            json,
        } => {
            let root = root_arg.canonicalize()?;
            let opts = GitRecentOptions { limit, path, files };
            let res = if no_daemon {
                smgrep_engine::git::git_recent(&root, &opts).await?
            } else {
                resolve_daemon_client(&runtime_dir)
                    .await?
                    .git_recent(&root, opts)
                    .await?
            };
            render_recent_output(&res, json)?;
        }
        Commands::Init { .. }
        | Commands::Regex { .. }
        | Commands::Mcp { .. }
        | Commands::Trust { .. } => unreachable!(),
    }
    Ok(())
}

fn detect_smgrep_binaries(
    path_env: Option<&std::ffi::OsStr>,
    extra_dirs: &[PathBuf],
) -> Vec<String> {
    let bin_name = if cfg!(windows) {
        "smgrep.exe"
    } else {
        "smgrep"
    };
    let mut dirs: Vec<PathBuf> = path_env
        .map(|raw| std::env::split_paths(raw).collect())
        .unwrap_or_default();
    for extra in extra_dirs {
        if !dirs.iter().any(|d| d == extra) {
            dirs.push(extra.clone());
        }
    }

    let mut seen_canon: Vec<PathBuf> = Vec::new();
    let mut distinct: Vec<String> = Vec::new();
    for dir in dirs {
        let cand = dir.join(bin_name);
        if !cand.is_file() {
            continue;
        }
        let canon = cand.canonicalize().unwrap_or_else(|_| cand.clone());
        if seen_canon.iter().any(|p| p == &canon) {
            continue;
        }
        seen_canon.push(canon);
        distinct.push(cand.display().to_string());
    }
    distinct
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_supports_direct_search_and_explicit_subcommand() {
        let direct = Cli::try_parse_from([
            "smgrep",
            "-m",
            "5",
            "--rerank",
            "--snippet",
            "5",
            "--path",
            "src/",
            "database connection",
        ])
        .unwrap();
        assert!(direct.command.is_none());
        assert_eq!(direct.query.as_deref(), Some("database connection"));
        assert_eq!(direct.search.limit, Some(5));
        assert!(direct.search.rerank);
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
        assert_eq!(rx_direct.query.as_deref(), Some("hygiene_multiplier"));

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
                assert_eq!(query, "backoff policy");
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
        assert!(idx.query.is_none());

        let doc = Cli::try_parse_from(["smgrep", "doctor"]).unwrap();
        assert!(matches!(doc.command, Some(Commands::Doctor { .. })));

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
            Some(Commands::ReadSymbol { file, symbols, .. }) => {
                assert_eq!(file, "src/a.ts");
                assert_eq!(symbols, vec!["fnA", "CONST_B"]);
            }
            _ => panic!("expected Commands::ReadSymbol"),
        }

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
        let report = smgrep_engine::store::IndexReport {
            model: "nemotron-3.5-embed-q6-1024".into(),
            dimensions: 1024,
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
    fn detect_smgrep_binaries_ignores_symlinks_and_flags_distinct_copies() {
        let base = std::env::temp_dir().join(format!("smgrep-cli-bin-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let bin_a_dir = base.join("cargo_bin");
        let bin_b_dir = base.join("local_bin");
        let bin_c_dir = base.join("old_bin");
        std::fs::create_dir_all(&bin_a_dir).unwrap();
        std::fs::create_dir_all(&bin_b_dir).unwrap();
        std::fs::create_dir_all(&bin_c_dir).unwrap();

        let bin_name = if cfg!(windows) {
            "smgrep.exe"
        } else {
            "smgrep"
        };
        let bin_a = bin_a_dir.join(bin_name);
        std::fs::write(&bin_a, b"v2").unwrap();

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&bin_a, bin_b_dir.join(bin_name)).unwrap();
            let path_joined = std::env::join_paths([&bin_a_dir, &bin_b_dir]).unwrap();
            let single = detect_smgrep_binaries(Some(path_joined.as_os_str()), &[]);
            assert_eq!(single.len(), 1, "symlink should deduplicate: {single:?}");
        }

        let bin_c = bin_c_dir.join(bin_name);
        std::fs::write(&bin_c, b"v1").unwrap();
        let path_joined = std::env::join_paths([&bin_a_dir, &bin_c_dir]).unwrap();
        let dup = detect_smgrep_binaries(Some(path_joined.as_os_str()), &[]);
        assert_eq!(
            dup.len(),
            2,
            "distinct copies must both be reported: {dup:?}"
        );
        let _ = std::fs::remove_dir_all(&base);
    }
}
