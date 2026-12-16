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
    /// Ativa cross-encoder ONNX local (jina-reranker-v2-base-multilingual FP16) sobre os top candidatos do RRF
    #[arg(long)]
    rerank: bool,
    /// Quantidade de candidatos RRF enviados ao reranker neural
    #[arg(long, default_value_t = 40)]
    rerank_top: usize,
    /// Aplica corte adaptativo de score (>= 48% match), mantendo ao menos 1 resultado
    #[arg(long)]
    strict: bool,
    /// Renderiza recorte centrado de N linhas na parte sensível do chunk (âncora + janela deslizante)
    #[arg(long)]
    snippet: Option<usize>,
    /// Inclui o conteúdo completo dos chunks (padrão: false / skim-first)
    #[arg(long)]
    content: bool,
    /// Limite máximo de resultados por arquivo (padrão: 1 quando limit <= 8, senão 2)
    #[arg(long)]
    per_file: Option<usize>,
    /// Quantidade máxima de resultados retornados (padrão: 8 na busca semântica, 20 com -r)
    #[arg(short = 'm', long)]
    limit: Option<usize>,
    /// Filtra resultados sob um prefixo de caminho relativo
    #[arg(long)]
    path: Vec<String>,
    /// Emite saída em JSON compacto (padrão: formato limpo ./path:start-end (XX.X% match))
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
    /// Diretório raiz do workspace (default: diretório atual)
    #[arg(long, global = true, default_value = ".")]
    root: PathBuf,

    /// Executa diretamente in-process sem usar nem iniciar o daemon HTTP
    #[arg(long, global = true, default_value_t = false)]
    no_daemon: bool,

    /// Diretório de runtime para daemon.json (sobrescreve SMGREP_RUNTIME_DIR)
    #[arg(long, global = true, env = "SMGREP_RUNTIME_DIR")]
    runtime_dir: Option<PathBuf>,

    /// Consulta direta estilo mgrep (ou padrão regex quando combinada com -r/--regex)
    #[arg(value_name = "QUERY")]
    query: Option<String>,

    /// Ativa busca regex determinística nativa (atalho para `smgrep regex`)
    #[arg(short = 'r', long = "regex")]
    regex_mode: bool,

    /// Busca regex case-insensitive (usado com -r/--regex)
    #[arg(short = 'i', long)]
    case_insensitive: bool,

    /// Filtro glob para busca regex (usado com -r/--regex, ex.: "*.rs")
    #[arg(long)]
    glob: Option<String>,

    #[command(flatten)]
    search: SearchArgs,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Lista arquivos respeitando .gitignore, .ckignore e .smgrepignore
    Files {
        #[arg(long)]
        glob: Option<String>,
        #[arg(long)]
        path: Option<String>,
        #[arg(long, default_value_t = 200)]
        limit: usize,
    },
    /// Busca determinística (ripgrep / grep-searcher) com saída enxuta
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
    /// Extrai árvore de símbolos (Tree-sitter + Markdown headings) sem carregar corpo das funções
    Outline { file: String },
    /// Leitura cirúrgica por intervalo de linhas (1-indexed, com trava contra path traversal)
    Read {
        file: String,
        start_line: usize,
        end_line: usize,
    },
    /// Indexa o workspace (BM25 Tantivy + vetores Arroy/Heed) com suporte incremental
    Index {
        /// Modelo/preset de embedding (padrão: qwen3-emb-0.6b-gguf; também: mxbai-xsmall, bge-small, nomic-v1.5, jina-code)
        #[arg(long, default_value = DEFAULT_MODEL_ID)]
        model: String,
        /// Força reindexação completa ignorando cache incremental
        #[arg(long)]
        force: bool,
        /// Permite trocar o modelo de embedding recriando o índice do zero
        #[arg(long)]
        switch_model: bool,
    },
    /// Exibe status e metadados do índice do workspace
    Status,
    /// Busca híbrida (BM25 + vetores + RRF) com formato limpo estilo mgrep, --rerank e --snippet opcionais
    Search {
        query: String,
        #[command(flatten)]
        args: SearchArgs,
    },
    /// Diagnóstico rápido do ambiente (SO, arquitetura, ONNX/GPU e daemon)
    Doctor,
    /// Gerencia o daemon HTTP multi-repositório (start | stop | status)
    Daemon {
        #[command(subcommand)]
        action: DaemonAction,
    },
    /// Resumo Git skim-first (ou diff com --patch) via daemon
    Diff {
        /// Revisão ou range base (ex.: HEAD~3, main..HEAD)
        #[arg(long)]
        base: Option<String>,
        /// Inspecionar alterações staged (--cached)
        #[arg(long, default_value_t = false)]
        staged: bool,
        /// Restringir diff a um arquivo ou subdiretório relativo
        #[arg(long)]
        path: Option<String>,
        /// Incluir hunks completos do diff (com redação automática de segredos)
        #[arg(long, default_value_t = false)]
        patch: bool,
        /// Limite de arquivos listados (padrão: 30)
        #[arg(long, default_value_t = 30)]
        limit: usize,
    },
    /// Lista commits recentes do repositório Git via daemon
    Recent {
        /// Quantidade de commits (padrão: 10, máximo: 30)
        #[arg(long, default_value_t = 10)]
        limit: usize,
        /// Restringir histórico a um arquivo ou subdiretório relativo
        #[arg(long)]
        path: Option<String>,
        /// Incluir arquivos modificados em cada commit
        #[arg(long, default_value_t = false)]
        files: bool,
    },
    /// Servidor Code Mode MCP (stdio) expondo a tool `execute` com namespace `smg.*`
    Mcp {
        #[arg(long, default_value = "stdio")]
        transport: String,
        /// Diretórios adicionais explicitamente autorizados para acesso na sessão MCP (repetível)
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
    /// Inicia o daemon multi-repositório (em background por padrão, ou --foreground)
    Start {
        #[arg(long, env = "SMGREP_PORT", default_value_t = DEFAULT_DAEMON_PORT)]
        port: u16,
        /// Timeout de inatividade global em segundos (0 = desativado; padrão: 1800)
        #[arg(long, default_value_t = DEFAULT_DAEMON_IDLE_SECS)]
        idle_secs: u64,
        /// Timeout para descarregar NeuralReranker ocioso (padrão: 300)
        #[arg(long, default_value_t = DEFAULT_RERANKER_IDLE_SECS)]
        reranker_idle_secs: u64,
        /// Timeout para encerrar watcher de workspace ocioso (padrão: 600)
        #[arg(long, default_value_t = DEFAULT_WORKSPACE_IDLE_SECS)]
        workspace_idle_secs: u64,
        /// Timeout para encerrar bridge Serena LSP ociosa (padrão: 600)
        #[arg(long, env = "SMGREP_LSP_IDLE_SECS", default_value_t = DEFAULT_LSP_IDLE_SECS)]
        lsp_idle_secs: u64,
        /// Mantém o daemon anexado ao terminal atual
        #[arg(long, default_value_t = false)]
        foreground: bool,
    },
    /// Encerra o daemon em execução de forma limpa
    Stop,
    /// Exibe saúde, modelos carregados e workspaces ativos no daemon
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
                    // Aguardar breve encerramento limpo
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
                        "message": "Daemon já estava parado"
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
                anyhow::bail!("Transporte MCP não suportado: '{transport}'. Use 'stdio'.");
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
            _ => panic!("esperava Commands::Search"),
        }

        let idx = Cli::try_parse_from(["smgrep", "--no-daemon", "--root", ".", "index"]).unwrap();
        assert!(matches!(idx.command, Some(Commands::Index { .. })));
        assert!(idx.query.is_none());

        let doc = Cli::try_parse_from(["smgrep", "doctor"]).unwrap();
        assert!(matches!(doc.command, Some(Commands::Doctor)));
    }
}
