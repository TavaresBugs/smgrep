use anyhow::Result;
use clap::{CommandFactory, Parser, Subcommand};
use smgrep_core::{
    FilesOptions, GitDiffOptions, GitRecentOptions, PathFilter, RegexOptions, SearchOptions,
};
use smgrep_engine::daemon::{
    default_runtime_dir, remove_discovery_force, run_daemon_foreground, DaemonClient, DaemonConfig,
    IndexRequest, DEFAULT_DAEMON_IDLE_SECS, DEFAULT_DAEMON_PORT, DEFAULT_RERANKER_IDLE_SECS,
    DEFAULT_WORKSPACE_IDLE_SECS,
};
use smgrep_engine::embedder::resolve_llama_server_embed_bin;
use smgrep_engine::lsp::DEFAULT_LSP_IDLE_SECS;
use smgrep_engine::models::DEFAULT_MODEL_ID;
use smgrep_engine::store::IndexOptions;
use smgrep_engine::LocalEngine;
use std::path::PathBuf;
use std::time::Duration;

#[derive(clap::Args, Debug, Clone)]
struct SearchArgs {
    /// Enable local ONNX cross-encoder reranking (jina-reranker-v2-base-multilingual FP16, CC-BY-NC-4.0) over top RRF candidates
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
    /// Emit compact JSON output (default: clean ./path:start-end (XX.X% match) lines)
    #[arg(long)]
    json: bool,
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

    /// Case-insensitive regex search (used with -r/--regex)
    #[arg(short = 'i', long)]
    case_insensitive: bool,

    /// Glob filter for regex search (used with -r/--regex, e.g. "*.rs")
    #[arg(long)]
    glob: Option<String>,

    #[command(flatten)]
    search: SearchArgs,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// List workspace files respecting .gitignore, .ckignore, and .smgrepignore
    Files {
        #[arg(long)]
        glob: Option<String>,
        #[arg(long)]
        path: Option<String>,
        #[arg(long, default_value_t = 200)]
        limit: usize,
    },
    /// Deterministic regex search (ripgrep / grep-searcher) with compact output
    Regex {
        pattern: String,
        #[arg(long)]
        path: Option<String>,
        #[arg(long)]
        glob: Option<String>,
        #[arg(short = 'i', long)]
        case_insensitive: bool,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Extract AST symbol outline (Tree-sitter + Markdown headings) without loading function bodies
    Outline { file: String },
    /// Surgical 1-indexed line-range read (with path traversal guard)
    Read {
        file: String,
        start_line: usize,
        end_line: usize,
    },
    /// Build or incrementally update the workspace index (Tantivy BM25 + Arroy/Heed vectors)
    Index {
        /// Embedding preset (default: qwen3-emb-0.6b-gguf on CUDA, mxbai-xsmall on CPU; also: bge-small, nomic-v1.5, jina-code)
        #[arg(long, default_value = DEFAULT_MODEL_ID)]
        model: String,
        /// Force full reindex ignoring incremental cache
        #[arg(long)]
        force: bool,
        /// Allow switching embedding model by rebuilding the index from scratch
        #[arg(long)]
        switch_model: bool,
    },
    /// Show workspace index readiness and metadata
    Status,
    /// Hybrid semantic search (BM25 + vectors + RRF) with mgrep-style output, --rerank, and --snippet
    Search {
        query: String,
        #[command(flatten)]
        args: SearchArgs,
    },
    /// Inspect runtime environment (OS/arch, ONNX EP, llama-server, daemon, cached models)
    Doctor,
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
    },
    /// Start stdio Code Mode MCP server exposing `execute` with `smg.*`
    Mcp {
        #[arg(long, default_value = "stdio")]
        transport: String,
        /// Additional workspace roots explicitly permitted during MCP sessions (repeatable)
        #[arg(
            long = "allow-root",
            env = "SMGREP_ALLOWED_ROOTS",
            value_delimiter = ','
        )]
        allow_roots: Vec<PathBuf>,
    },
}

#[derive(Subcommand)]
enum DaemonAction {
    /// Start the multi-repository daemon (background by default, or --foreground)
    Start {
        #[arg(long, env = "SMGREP_PORT", default_value_t = DEFAULT_DAEMON_PORT)]
        port: u16,
        /// Global idle shutdown timeout in seconds (0 = disabled; default: 1800)
        #[arg(long, default_value_t = DEFAULT_DAEMON_IDLE_SECS)]
        idle_secs: u64,
        /// Idle timeout before unloading NeuralReranker (default: 300)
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

async fn execute_regex(
    root: &std::path::Path,
    no_daemon: bool,
    runtime_dir: &std::path::Path,
    pattern: String,
    opts: RegexOptions,
) -> Result<Vec<smgrep_core::RegexMatch>> {
    if no_daemon {
        LocalEngine::new(root)?.regex_sync(&pattern, &opts)
    } else {
        let canon = root.canonicalize()?;
        resolve_daemon_client(runtime_dir)
            .await?
            .regex(&canon, &pattern, opts)
            .await
    }
}

async fn execute_search(
    root: &std::path::Path,
    no_daemon: bool,
    runtime_dir: &std::path::Path,
    query: String,
    args: SearchArgs,
) -> Result<()> {
    let opts = SearchOptions {
        path: PathFilter::from_vec(args.path),
        rerank: args.rerank,
        rerank_top: args.rerank_top,
        content: args.content,
        per_file: args.per_file.unwrap_or(0),
        limit: args.limit.unwrap_or(8),
        strict: args.strict,
        snippet_lines: args.snippet,
        snippet_terms: Vec::new(),
    };
    let hits = if no_daemon {
        LocalEngine::new(root)?.search_sync(&query, &opts)?
    } else {
        let canon = root.canonicalize()?;
        resolve_daemon_client(runtime_dir)
            .await?
            .search(&canon, &query, opts)
            .await?
    };
    if args.json {
        print_compact_json(&hits)?;
    } else {
        for h in &hits {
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
                println!("```\n{}\n```", code.trim_end());
            }
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let runtime_dir = cli.runtime_dir.clone().unwrap_or_else(default_runtime_dir);

    let Some(command) = cli.command else {
        if let Some(query) = cli.query {
            if cli.regex_mode {
                if cli.search.path.len() > 1 {
                    anyhow::bail!(
                        "-r/--regex accepts a single --path prefix; pass one path or combine with --glob"
                    );
                }
                let opts = RegexOptions {
                    path: cli.search.path.into_iter().next(),
                    glob: cli.glob,
                    case_insensitive: cli.case_insensitive,
                    limit: cli.search.limit.unwrap_or(20),
                };
                let matches =
                    execute_regex(&cli.root, cli.no_daemon, &runtime_dir, query, opts).await?;
                if cli.search.json {
                    print_compact_json(&matches)?;
                } else {
                    for m in &matches {
                        println!("./{}:{}: {}", m.path, m.line, m.text);
                    }
                }
            } else {
                execute_search(&cli.root, cli.no_daemon, &runtime_dir, query, cli.search).await?;
            }
        } else {
            Cli::command().print_help()?;
            println!();
        }
        return Ok(());
    };

    match command {
        Commands::Daemon { action } => match action {
            DaemonAction::Start {
                port,
                idle_secs,
                reranker_idle_secs,
                workspace_idle_secs,
                lsp_idle_secs,
                foreground,
            } => {
                if foreground {
                    let mut cfg = DaemonConfig::default();
                    cfg.port = port;
                    cfg.runtime_dir = runtime_dir;
                    cfg.daemon_idle_secs = idle_secs;
                    cfg.reranker_idle_secs = reranker_idle_secs;
                    cfg.workspace_idle_secs = workspace_idle_secs;
                    cfg.lsp.idle_secs = lsp_idle_secs;
                    run_daemon_foreground(cfg).await?;
                } else {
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
            }
            DaemonAction::Stop => {
                if let Some((_, client)) = DaemonClient::discover_healthy(&runtime_dir).await {
                    let resp = client.shutdown().await?;
                    // Wait briefly for graceful shutdown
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
                if let Some((_, client)) = DaemonClient::discover_healthy(&runtime_dir).await {
                    let health = client.health().await?;
                    print_compact_json(&health)?;
                } else {
                    print_compact_json(&serde_json::json!({
                        "running": false
                    }))?;
                }
            }
        },
        Commands::Files { glob, path, limit } => {
            let opts = FilesOptions { glob, path, limit };
            let entries = if cli.no_daemon {
                LocalEngine::new(&cli.root)?.files_sync(&opts)?
            } else {
                let root = cli.root.canonicalize()?;
                resolve_daemon_client(&runtime_dir)
                    .await?
                    .files(&root, opts)
                    .await?
            };
            print_compact_json(&entries)?;
        }
        Commands::Regex {
            pattern,
            path,
            glob,
            case_insensitive,
            limit,
        } => {
            let opts = RegexOptions {
                path,
                glob,
                case_insensitive,
                limit,
            };
            let matches =
                execute_regex(&cli.root, cli.no_daemon, &runtime_dir, pattern, opts).await?;
            print_compact_json(&matches)?;
        }
        Commands::Outline { file } => {
            let symbols = if cli.no_daemon {
                LocalEngine::new(&cli.root)?.outline_sync(&file)?
            } else {
                let root = cli.root.canonicalize()?;
                resolve_daemon_client(&runtime_dir)
                    .await?
                    .outline(&root, &file)
                    .await?
            };
            print_compact_json(&symbols)?;
        }
        Commands::Read {
            file,
            start_line,
            end_line,
        } => {
            let snippet = if cli.no_daemon {
                LocalEngine::new(&cli.root)?.read_sync(&file, start_line, end_line)?
            } else {
                let root = cli.root.canonicalize()?;
                resolve_daemon_client(&runtime_dir)
                    .await?
                    .read(&root, &file, start_line, end_line)
                    .await?
            };
            println!("{snippet}");
        }
        Commands::Index {
            model,
            force,
            switch_model,
        } => {
            let report = if cli.no_daemon {
                LocalEngine::new(&cli.root)?.index_sync(
                    &model,
                    &IndexOptions {
                        force,
                        switch_model,
                    },
                )?
            } else {
                let root = cli.root.canonicalize()?;
                resolve_daemon_client(&runtime_dir)
                    .await?
                    .index(&IndexRequest {
                        root,
                        model: Some(model),
                        force,
                        switch_model,
                    })
                    .await?
            };
            print_compact_json(&report)?;
        }
        Commands::Status => {
            let st = if cli.no_daemon {
                LocalEngine::new(&cli.root)?.status_sync()?
            } else {
                let root = cli.root.canonicalize()?;
                resolve_daemon_client(&runtime_dir)
                    .await?
                    .status(&root)
                    .await?
            };
            print_compact_json(&st)?;
        }
        Commands::Search { query, args } => {
            execute_search(&cli.root, cli.no_daemon, &runtime_dir, query, args).await?;
        }
        Commands::Doctor => {
            let gpu = if cfg!(feature = "cuda") {
                "cuda (auto-fallback to CPU if unavailable)"
            } else if cfg!(feature = "coreml") {
                "coreml"
            } else if cfg!(feature = "directml") {
                "directml"
            } else {
                "cpu (portable default)"
            };
            let daemon_state = match DaemonClient::discover_healthy(&runtime_dir).await {
                Some((info, _)) => format!("running at {} (pid {})", info.base_url(), info.pid),
                None => "stopped (auto-start enabled)".to_string(),
            };
            let llama_state = match resolve_llama_server_embed_bin() {
                Ok(p) => format!("ok ({p})"),
                Err(_) => "not found in PATH / ~/.cache/smgrep/bin (required for default qwen3-emb-0.6b-gguf GPU preset)".to_string(),
            };
            let home_dir = std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            let cache_root = home_dir.join(".cache/smgrep");
            let hf_hub_cache = home_dir.join(".cache/huggingface/hub");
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

            println!("smgrep doctor v{}", env!("CARGO_PKG_VERSION"));
            println!(
                "  os/arch:      {}/{}",
                std::env::consts::OS,
                std::env::consts::ARCH
            );
            println!("  onnx ep:      {gpu}");
            println!("  llama-server: {llama_state}");
            println!("  daemon:       {daemon_state}");
            println!("  models (~/.cache/smgrep):");
            println!(
                "    qwen3-emb-0.6b-gguf: {} (tokenizer.json: {})",
                if qwen_ok {
                    "present"
                } else {
                    "missing (auto-downloaded on first index)"
                },
                if qwen_tok_ok {
                    "present"
                } else {
                    "missing (auto-downloaded on first index)"
                }
            );
            println!(
                "    jina-v2-fp16:        {}",
                if jina_ok {
                    "present (optional CC-BY-NC-4.0)"
                } else {
                    "missing (optional; downloaded only on --rerank)"
                }
            );
            println!(
                "    mxbai-xsmall:        {}",
                if mxbai_ok {
                    "present (hf-hub)"
                } else {
                    "not cached (optional CPU-only preset)"
                }
            );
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
        } => {
            let root = cli.root.canonicalize()?;
            let opts = GitDiffOptions {
                base,
                staged,
                path,
                patch,
                limit,
            };
            let res = if cli.no_daemon {
                smgrep_engine::git::git_diff(&root, &opts).await?
            } else {
                resolve_daemon_client(&runtime_dir)
                    .await?
                    .git_diff(&root, opts)
                    .await?
            };
            print_compact_json(&res)?;
        }
        Commands::Recent { limit, path, files } => {
            let root = cli.root.canonicalize()?;
            let opts = GitRecentOptions { limit, path, files };
            let res = if cli.no_daemon {
                smgrep_engine::git::git_recent(&root, &opts).await?
            } else {
                resolve_daemon_client(&runtime_dir)
                    .await?
                    .git_recent(&root, opts)
                    .await?
            };
            print_compact_json(&res)?;
        }
        Commands::Mcp {
            transport,
            allow_roots,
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
            smgrep_mcp::run_mcp_stdio(workspace_root, runtime_dir, canon_allowed).await?;
        }
    }

    Ok(())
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
        assert!(rx_direct.case_insensitive);
        assert_eq!(rx_direct.glob.as_deref(), Some("*.rs"));
        assert_eq!(rx_direct.search.limit, Some(5));
        assert_eq!(rx_direct.query.as_deref(), Some("hygiene_multiplier"));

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
        assert!(matches!(idx.command, Some(Commands::Index { .. })));
        assert!(idx.query.is_none());

        let doc = Cli::try_parse_from(["smgrep", "doctor"]).unwrap();
        assert!(matches!(doc.command, Some(Commands::Doctor)));
    }
}
