//! Hybrid MCP server (`rmcp`, `stdio` transport) for `smgrep`.
//!
//! Exposes **3 tools**: declarative read-only `search` and `grep` (zero JS VM overhead)
//! plus `execute` (Code Mode in `rquickjs`, `smg.*`) connected to the multi-repository
//! HTTP daemon (with transparent auto-start).

use anyhow::Result;
use async_trait::async_trait;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{
    CallToolResult, ContentBlock, Implementation, ListResourcesResult, MetaObject,
    PaginatedRequestParams, ReadResourceRequestParams, ReadResourceResponse, ReadResourceResult,
    Resource, ResourceContents, ServerCapabilities, ServerConfig, ToolAnnotations,
};
use rmcp::schemars::JsonSchema;
use rmcp::service::{RequestContext, RoleServer};
use rmcp::{tool, tool_handler, tool_router, ErrorData as McpError, ServerHandler, ServiceExt};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use smgrep_core::{
    DiagOptions, DiagnosticItem, FileEntry, FilesOptions, GitCommitEntry, GitDiffOptions,
    GitDiffResult, GitRecentOptions, IndexStatus, LspEditResult, LspRenameResult, PatchOptions,
    PatchResult, PathFilter, ReadSymbolResult, RegexMatch, RegexOptions, SearchHit, SearchMode,
    SearchOptions, SymbolOutline,
};
use smgrep_engine::daemon::{
    DaemonClient, DEFAULT_DAEMON_IDLE_SECS, DEFAULT_DAEMON_PORT, DEFAULT_RERANKER_IDLE_SECS,
    DEFAULT_WORKSPACE_IDLE_SECS,
};
use smgrep_engine::repo_map::{RepoMapOptions, RepoMapResult};
use smgrep_engine::verify::{VerifyOptions, VerifyResult};
use smgrep_sandbox::{
    DirectGrepOpts, DirectSearchOpts, SandboxBackend, SandboxConfig, SandboxRunner,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;

pub const SKILL_RESOURCE_URI: &str = "skill://smgrep/SKILL.md";
pub const EMBEDDED_SKILL_MD: &str = include_str!("../../../skills/smgrep/SKILL.md");

pub fn skill_sha256_hex() -> String {
    let mut h = Sha256::new();
    h.update(EMBEDDED_SKILL_MD.as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Sent in the `initialize` response. Clients that defer tool definitions show the agent
/// tool names and this text at session start, so it explains when to reach for each tool.
pub const SERVER_INSTRUCTIONS: &str = "smgrep exposes three MCP tools for fast local code intelligence: \
`search` (declarative semantic + BM25 code search; use first for behavior/concepts, pass `content: true` or `lookup: true` for line-numbered code), \
`grep` (declarative filtered literal/regex search respecting `.gitignore`/`.smgrepignore`/noise filters; use for exact identifiers, strings, or exhaustive matches), and \
`execute` (QuickJS Code Mode calling `smg.*`, plain JS, no TS syntax — use for AST `outline`/`readSymbol`, LSP `refs`/`def`/`diag`, safe `edit`/`patch`/`rename`, `repoMap`, Git `diff`/`recent`, and `verify`). \
For deep multi-file audits, locate with `search`/`grep` -> `smg.outline` first, then read only the discovered function ranges instead of whole files. Full guide: resource skill://smgrep/SKILL.md.";

pub const EXECUTE_TOOL_DESCRIPTION: &str = r#"Code Mode (QuickJS `smg.*`) for AST outline/readSymbol, LSP refs/def/diag, safe edit/patch/rename, repoMap, Git, and verify. Use `search`/`grep` tools for simple searches. Plain JS (await/return, no TS syntax), 24KB default max.
type O={root?:string};
// Media kind "visual:pdf_page"|"visual:image"|"audio:clip" -> open file; no read/outline.
type Hit={path:string;start:number;end:number;symbol?:string;kind?:string;sig?:string;score:number;matchPct?:number;snippet?:string;content?:string};
type Match={path:string;line:number;col:number;text:string};
type DiffRes={ok:boolean;path:string;linesChanged:number;diff?:string;syntaxErrorsDelta?:number};
declare const smg:{
  search(q:string,o?:O&{strict?:boolean/*top only*/;snippetLines?:number;snippetTerms?:string[]/*anchors*/;content?:boolean/*full text*/;perFile?:number;limit?:number;path?:string|string[]}):Promise<Hit[]>;
  lookup(q:string,o?:O&{limit?:number;path?:string|string[]}):Promise<Hit[]>;
  regex(pat:string,o?:O&{glob?:string;limit?:number;path?:string;caseInsensitive?:boolean}):Promise<Match[]>;
  files(glob?:string,o?:O&{limit?:number;path?:string}):Promise<string[]>;
  outline(p:string,o?:O):Promise<{kind:string;name:string;start:number;end:number;sig?:string}[]>;
  read(p:string,start:number,end:number,o?:O):Promise<string>;
  readSymbol(p:string,sym:string,o?:O&{startLine?:number;maxLines?:number}):Promise<{path:string;symbol:string;kind:string;start:number;end:number;truncated:boolean;content:string}>;
  status(o?:O):Promise<{ready:boolean;model:string;dims:number;files:number;chunks:number;sizeMb:number;staleFiles?:number}>;
  refs(p:string,sym:string,o?:O&{limit?:number}):Promise<Match[]>;
  def(p:string,sym:string,o?:O):Promise<Hit[]>;
  hover(p:string,sym:string,o?:O):Promise<string>;
  edit(p:string,sym:string,body:string,o?:O&{startLine?:number}):Promise<DiffRes&{symbol:string}>;
  rename(p:string,sym:string,newName:string,o?:O):Promise<{ok:boolean;symbol:string;newName:string;filesChanged:number;edits:{path:string;count:number}[]}>;
  diag(paths:string|string[],o?:O&{severity?:string;limit?:number}):Promise<{path:string;line:number;col:number;severity:string;code?:string;message:string}[]>;
  patch(p:string,oldText:string,newText:string,o?:O&{replaceAll?:boolean}):Promise<DiffRes&{replacements:number}>;
  diff(o?:O&{base?:string;staged?:boolean;path?:string;patch?:boolean;limit?:number}):Promise<{branch:string;clean:boolean;files:{path:string;status:string;added:number;deleted:number}[];patch?:string}>;
  recent(o?:O&{limit?:number;path?:string;files?:boolean}):Promise<{hash:string;date:string;author:string;subject:string;files?:string[]}[]>;
  repoMap(o?:O&{scope?:string;maxTokens?:number;maxSigs?:number}):Promise<string>;
  verify(o?:O&{filter?:string}):Promise<string>;
};"#;

/// Sandbox backend backed by the multi-repository HTTP daemon (with transparent auto-start).
pub struct DaemonSandboxBackend {
    runtime_dir: PathBuf,
    fixed_client: Option<DaemonClient>,
    cached_client: Mutex<Option<DaemonClient>>,
}

impl DaemonSandboxBackend {
    pub fn with_auto_start(runtime_dir: PathBuf) -> Self {
        Self {
            runtime_dir,
            fixed_client: None,
            cached_client: Mutex::new(None),
        }
    }

    pub fn with_client(client: DaemonClient) -> Self {
        Self {
            runtime_dir: PathBuf::new(),
            fixed_client: Some(client),
            cached_client: Mutex::new(None),
        }
    }

    async fn client(&self) -> Result<DaemonClient> {
        if let Some(ref c) = self.fixed_client {
            return Ok(c.clone());
        }
        {
            let guard = self.cached_client.lock().await;
            if let Some(ref c) = *guard {
                if c.health().await.is_ok() {
                    return Ok(c.clone());
                }
            }
        }
        let port = std::env::var("SMGREP_PORT")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(DEFAULT_DAEMON_PORT);
        let (_, client) = DaemonClient::ensure_running(
            &self.runtime_dir,
            port,
            DEFAULT_DAEMON_IDLE_SECS,
            DEFAULT_RERANKER_IDLE_SECS,
            DEFAULT_WORKSPACE_IDLE_SECS,
        )
        .await?;
        let mut guard = self.cached_client.lock().await;
        *guard = Some(client.clone());
        Ok(client)
    }
}

#[async_trait]
impl SandboxBackend for DaemonSandboxBackend {
    async fn search(
        &self,
        root: &Path,
        query: &str,
        opts: SearchOptions,
    ) -> Result<Vec<SearchHit>> {
        self.client().await?.search(root, query, opts).await
    }

    async fn regex(
        &self,
        root: &Path,
        pattern: &str,
        opts: RegexOptions,
    ) -> Result<Vec<RegexMatch>> {
        self.client().await?.regex(root, pattern, opts).await
    }

    async fn files(&self, root: &Path, opts: FilesOptions) -> Result<Vec<FileEntry>> {
        self.client().await?.files(root, opts).await
    }

    async fn outline(&self, root: &Path, path: &str) -> Result<Vec<SymbolOutline>> {
        self.client().await?.outline(root, path).await
    }

    async fn read(
        &self,
        root: &Path,
        path: &str,
        start_line: usize,
        end_line: usize,
    ) -> Result<String> {
        self.client()
            .await?
            .read(root, path, start_line, end_line)
            .await
    }

    async fn read_symbol(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        start_line: Option<usize>,
        max_lines: Option<usize>,
    ) -> Result<ReadSymbolResult> {
        self.client()
            .await?
            .read_symbol(root, path, symbol, start_line, max_lines)
            .await
    }

    async fn status(&self, root: &Path) -> Result<IndexStatus> {
        self.client().await?.status(root).await
    }

    async fn lsp_refs(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        limit: usize,
    ) -> Result<Vec<RegexMatch>> {
        self.client()
            .await?
            .lsp_refs(root, path, symbol, limit)
            .await
    }

    async fn lsp_def(&self, root: &Path, path: &str, symbol: &str) -> Result<Vec<SearchHit>> {
        self.client().await?.lsp_def(root, path, symbol).await
    }

    async fn edit_symbol(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        new_body: &str,
        start_line: Option<usize>,
    ) -> Result<LspEditResult> {
        self.client()
            .await?
            .edit_symbol(root, path, symbol, new_body, start_line)
            .await
    }

    async fn lsp_diag(
        &self,
        root: &Path,
        paths: Vec<String>,
        opts: DiagOptions,
    ) -> Result<Vec<DiagnosticItem>> {
        self.client().await?.lsp_diag(root, paths, opts).await
    }

    async fn lsp_rename(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        new_name: &str,
    ) -> Result<LspRenameResult> {
        self.client()
            .await?
            .lsp_rename(root, path, symbol, new_name)
            .await
    }

    async fn lsp_hover(&self, root: &Path, path: &str, symbol: &str) -> Result<Option<String>> {
        self.client().await?.lsp_hover(root, path, symbol).await
    }

    async fn repo_map(&self, root: &Path, opts: RepoMapOptions) -> Result<RepoMapResult> {
        self.client().await?.repo_map(root, &opts).await
    }

    async fn verify(&self, root: &Path, opts: VerifyOptions) -> Result<VerifyResult> {
        self.client().await?.verify(root, &opts).await
    }

    async fn patch(
        &self,
        root: &Path,
        path: &str,
        old_text: &str,
        new_text: &str,
        opts: PatchOptions,
    ) -> Result<PatchResult> {
        self.client()
            .await?
            .patch(root, path, old_text, new_text, opts)
            .await
    }

    async fn git_diff(&self, root: &Path, opts: GitDiffOptions) -> Result<GitDiffResult> {
        self.client().await?.git_diff(root, opts).await
    }

    async fn git_recent(&self, root: &Path, opts: GitRecentOptions) -> Result<Vec<GitCommitEntry>> {
        self.client().await?.git_recent(root, opts).await
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum McpSearchMode {
    #[default]
    Hybrid,
    Sem,
    Lex,
}

impl From<McpSearchMode> for SearchMode {
    fn from(mode: McpSearchMode) -> Self {
        match mode {
            McpSearchMode::Hybrid => SearchMode::Hybrid,
            McpSearchMode::Sem => SearchMode::Sem,
            McpSearchMode::Lex => SearchMode::Lex,
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SearchToolRequest {
    /// Behavior query or symbol name (prefer English for CPU).
    pub query: String,
    /// Workspace root override.
    pub root: Option<String>,
    /// Prefix/exclusion filter (e.g. "src/,!tests/").
    pub path: Option<String>,
    /// "hybrid" (default), "sem", or "lex" (fast BM25).
    pub mode: Option<McpSearchMode>,
    /// Max hits (default 8; 4 if lookup).
    pub limit: Option<usize>,
    /// Return full numbered chunks (default false).
    pub content: Option<bool>,
    /// Semantic + AST declaration lookup (works unindexed).
    pub lookup: Option<bool>,
    /// Top calibrated hits only (>= 48%).
    pub strict: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct GrepToolRequest {
    /// Regex or literal (`fixed: true`).
    pub pattern: String,
    /// Workspace root override.
    pub root: Option<String>,
    /// Relative dir or file scope.
    pub path: Option<String>,
    /// File glob (e.g. "*.rs").
    pub glob: Option<String>,
    /// Literal match (`-F`).
    pub fixed: Option<bool>,
    /// Ignore case (`-i`).
    pub case_insensitive: Option<bool>,
    /// Whole words (`-w`).
    pub word: Option<bool>,
    /// Paths only (`-l`).
    pub files_only: Option<bool>,
    /// Max matches (default 20).
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ExecuteRequest {
    /// JavaScript code using `smg.*` (top-level await, Promise.all, and return).
    pub code: String,
    /// Optional workspace root override for `smg.*` calls omitting `root`.
    pub root: Option<String>,
}

#[derive(Clone)]
pub struct SmgrepMcpService {
    tool_router: ToolRouter<Self>,
    runner: Arc<SandboxRunner>,
}

impl std::fmt::Debug for SmgrepMcpService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SmgrepMcpService").finish()
    }
}

fn parse_path_filter(raw: Option<String>) -> Option<PathFilter> {
    let text = raw?;
    let parts: Vec<String> = text
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    PathFilter::from_vec(parts)
}

fn render_tool_result(res: Result<String>) -> Result<CallToolResult, McpError> {
    match res {
        Ok(rendered) => Ok(CallToolResult::success(vec![ContentBlock::text(rendered)])),
        Err(err) => Ok(CallToolResult::error(vec![ContentBlock::text(format!(
            "{err}"
        ))])),
    }
}

#[tool_router]
impl SmgrepMcpService {
    pub fn new(
        backend: Arc<dyn SandboxBackend>,
        default_root: PathBuf,
        config: SandboxConfig,
    ) -> Self {
        let mut tool_router = Self::tool_router();
        let read_only_mcp = config.read_only;
        for name in ["search", "grep", "execute"] {
            if let Some(route) = tool_router.map.get_mut(name) {
                let mut meta_map = serde_json::Map::new();
                meta_map.insert("anthropic/alwaysLoad".into(), serde_json::json!(true));
                route.attr.meta = Some(MetaObject(meta_map));
                let is_ro = if name == "execute" {
                    read_only_mcp
                } else {
                    true
                };
                route.attr.annotations =
                    Some(ToolAnnotations::new().read_only(is_ro).destructive(!is_ro));
            }
        }
        Self {
            tool_router,
            runner: Arc::new(SandboxRunner::new(backend, default_root, config)),
        }
    }

    #[tool(
        name = "search",
        description = "Fast semantic + BM25 code search (`hybrid` default, `lex` fast BM25). Use first when you do not know exact names; set `content: true` or `lookup: true` for line-numbered code."
    )]
    async fn search(
        &self,
        Parameters(req): Parameters<SearchToolRequest>,
    ) -> Result<CallToolResult, McpError> {
        let res = self
            .runner
            .search_direct(DirectSearchOpts {
                query: req.query,
                root: req.root,
                path: parse_path_filter(req.path),
                mode: req.mode.unwrap_or_default().into(),
                limit: req.limit,
                content: req.content.unwrap_or(false),
                snippet_lines: None,
                strict: req.strict.unwrap_or(false),
                lookup: req.lookup.unwrap_or(false),
            })
            .await;
        render_tool_result(res)
    }

    #[tool(
        name = "grep",
        description = "Fast filtered literal/regex search (`grep-searcher`) honoring `.gitignore`, `.smgrepignore`, and noise filters. Use for exact identifiers, strings, or exhaustive matches."
    )]
    async fn grep(
        &self,
        Parameters(req): Parameters<GrepToolRequest>,
    ) -> Result<CallToolResult, McpError> {
        let res = self
            .runner
            .grep_direct(DirectGrepOpts {
                pattern: req.pattern,
                root: req.root,
                path: req.path,
                glob: req.glob,
                fixed: req.fixed.unwrap_or(false),
                case_insensitive: req.case_insensitive.unwrap_or(false),
                word: req.word.unwrap_or(false),
                files_only: req.files_only.unwrap_or(false),
                limit: req.limit,
            })
            .await;
        render_tool_result(res)
    }

    #[tool(
        name = "execute",
        description = "Code Mode (QuickJS `smg.*`) for AST outline/readSymbol, LSP refs/def/diag, safe edit/patch/rename, repoMap, Git, and verify. Use `search`/`grep` tools for simple searches. Plain JS (await/return, no TS syntax), 24KB default max.\ntype O={root?:string};\n// Media kind \"visual:pdf_page\"|\"visual:image\"|\"audio:clip\" -> open file; no read/outline.\ntype Hit={path:string;start:number;end:number;symbol?:string;kind?:string;sig?:string;score:number;matchPct?:number;snippet?:string;content?:string};\ntype Match={path:string;line:number;col:number;text:string};\ntype DiffRes={ok:boolean;path:string;linesChanged:number;diff?:string;syntaxErrorsDelta?:number};\ndeclare const smg:{\n  search(q:string,o?:O&{strict?:boolean/*top only*/;snippetLines?:number;snippetTerms?:string[]/*anchors*/;content?:boolean/*full text*/;perFile?:number;limit?:number;path?:string|string[]}):Promise<Hit[]>;\n  lookup(q:string,o?:O&{limit?:number;path?:string|string[]}):Promise<Hit[]>;\n  regex(pat:string,o?:O&{glob?:string;limit?:number;path?:string;caseInsensitive?:boolean}):Promise<Match[]>;\n  files(glob?:string,o?:O&{limit?:number;path?:string}):Promise<string[]>;\n  outline(p:string,o?:O):Promise<{kind:string;name:string;start:number;end:number;sig?:string}[]>;\n  read(p:string,start:number,end:number,o?:O):Promise<string>;\n  readSymbol(p:string,sym:string,o?:O&{startLine?:number;maxLines?:number}):Promise<{path:string;symbol:string;kind:string;start:number;end:number;truncated:boolean;content:string}>;\n  status(o?:O):Promise<{ready:boolean;model:string;dims:number;files:number;chunks:number;sizeMb:number;staleFiles?:number}>;\n  refs(p:string,sym:string,o?:O&{limit?:number}):Promise<Match[]>;\n  def(p:string,sym:string,o?:O):Promise<Hit[]>;\n  hover(p:string,sym:string,o?:O):Promise<string>;\n  edit(p:string,sym:string,body:string,o?:O&{startLine?:number}):Promise<DiffRes&{symbol:string}>;\n  rename(p:string,sym:string,newName:string,o?:O):Promise<{ok:boolean;symbol:string;newName:string;filesChanged:number;edits:{path:string;count:number}[]}>;\n  diag(paths:string|string[],o?:O&{severity?:string;limit?:number}):Promise<{path:string;line:number;col:number;severity:string;code?:string;message:string}[]>;\n  patch(p:string,oldText:string,newText:string,o?:O&{replaceAll?:boolean}):Promise<DiffRes&{replacements:number}>;\n  diff(o?:O&{base?:string;staged?:boolean;path?:string;patch?:boolean;limit?:number}):Promise<{branch:string;clean:boolean;files:{path:string;status:string;added:number;deleted:number}[];patch?:string}>;\n  recent(o?:O&{limit?:number;path?:string;files?:boolean}):Promise<{hash:string;date:string;author:string;subject:string;files?:string[]}[]>;\n  repoMap(o?:O&{scope?:string;maxTokens?:number;maxSigs?:number}):Promise<string>;\n  verify(o?:O&{filter?:string}):Promise<string>;\n};"
    )]
    async fn execute(
        &self,
        Parameters(req): Parameters<ExecuteRequest>,
    ) -> Result<CallToolResult, McpError> {
        render_tool_result(
            self.runner
                .execute_with_root(&req.code, req.root.as_deref())
                .await,
        )
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for SmgrepMcpService {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_resources()
                .build(),
        )
        .with_server_info(
            Implementation::new("smgrep", env!("CARGO_PKG_VERSION")).with_title("smgrep"),
        )
        .with_instructions(SERVER_INSTRUCTIONS)
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> std::result::Result<ListResourcesResult, McpError> {
        let digest = skill_sha256_hex();
        let byte_len = EMBEDDED_SKILL_MD.len();
        let res = Resource::new(SKILL_RESOURCE_URI, "smgrep")
            .with_title("smgrep Workflow Skill (SEP-2640)")
            .with_description(format!(
                "Semantic-first workflow skill for smgrep execute (smg.*); bytes={byte_len}; sha256:{digest}"
            ))
            .with_mime_type("text/markdown")
            .with_size(byte_len as u64);
        Ok(ListResourcesResult::with_all_items(vec![res]))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> std::result::Result<ReadResourceResponse, McpError> {
        if request.uri != SKILL_RESOURCE_URI {
            return Err(McpError::resource_not_found(
                format!("Resource not found: {}", request.uri),
                None,
            ));
        }
        let digest = skill_sha256_hex();
        let mut meta_map = serde_json::Map::new();
        meta_map.insert("bytes".into(), serde_json::json!(EMBEDDED_SKILL_MD.len()));
        meta_map.insert(
            "digest".into(),
            serde_json::json!(format!("sha256:{digest}")),
        );
        meta_map.insert(
            "spec".into(),
            serde_json::json!("io.modelcontextprotocol/skills"),
        );
        Ok(ReadResourceResult::new(vec![ResourceContents::text(
            EMBEDDED_SKILL_MD,
            SKILL_RESOURCE_URI,
        )
        .with_mime_type("text/markdown")
        .with_meta(MetaObject(meta_map))])
        .into())
    }
}

#[derive(Debug, Clone, Default)]
pub struct McpServerOptions {
    pub allowed_roots: Vec<PathBuf>,
    pub read_only: bool,
    pub allow_verify: bool,
}

/// Starts the MCP server over `stdio` transport (logs always go to `stderr`).
pub async fn run_mcp_stdio(
    default_root: PathBuf,
    runtime_dir: PathBuf,
    allowed_roots: Vec<PathBuf>,
) -> Result<()> {
    run_mcp_stdio_with_options(
        default_root,
        runtime_dir,
        McpServerOptions {
            allowed_roots,
            read_only: false,
            allow_verify: true,
        },
    )
    .await
}

/// Starts the MCP server over `stdio` transport with explicit sandbox policy options.
pub async fn run_mcp_stdio_with_options(
    default_root: PathBuf,
    runtime_dir: PathBuf,
    opts: McpServerOptions,
) -> Result<()> {
    let backend = Arc::new(DaemonSandboxBackend::with_auto_start(runtime_dir));
    let mut cfg = SandboxConfig {
        allowed_roots: opts.allowed_roots,
        read_only: opts.read_only,
        allow_verify: opts.allow_verify,
        ..SandboxConfig::default()
    };
    if let Ok(max_bytes) = std::env::var("SMGREP_MAX_OUTPUT_BYTES") {
        if let Ok(parsed) = max_bytes.parse::<usize>() {
            cfg.max_output_bytes = parsed;
        }
    }
    if let Ok(timeout_ms) = std::env::var("SMGREP_SANDBOX_TIMEOUT_MS") {
        if let Ok(parsed) = timeout_ms.parse::<u64>() {
            cfg.timeout_ms = parsed.max(1000);
        }
    }
    let service = SmgrepMcpService::new(backend, default_root, cfg);
    let transport = sanitizing_stdio_transport();
    let server = service.serve(transport).await?;
    server.waiting().await?;
    Ok(())
}

enum IncomingAction {
    Forward(String),
    DirectReply(String),
    Drop,
}

fn is_known_client_jsonrpc_message(raw: &str) -> bool {
    match serde_json::from_str::<rmcp::model::ClientJsonRpcMessage>(raw) {
        Ok(rmcp::model::JsonRpcMessage::Request(req)) => {
            !matches!(req.request, rmcp::model::ClientRequest::CustomRequest(_))
        }
        Ok(rmcp::model::JsonRpcMessage::Notification(notif)) => !matches!(
            notif.notification,
            rmcp::model::ClientNotification::CustomNotification(_)
        ),
        Ok(_) => true,
        Err(_) => false,
    }
}

/// Normalizes incoming MCP JSON-RPC lines and validates them against known `rmcp::model::ClientJsonRpcMessage` variants.
/// Unrecognized client requests (outside built-in `rmcp` requests) receive a clean
/// JSON-RPC `-32601 Method not found` reply instead of falling through or crashing `rmcp::transport::async_rw`.
fn classify_incoming_jsonrpc_line(line: &str) -> IncomingAction {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return IncomingAction::Drop;
    }
    if is_known_client_jsonrpc_message(trimmed) {
        return IncomingAction::Forward(trimmed.to_string());
    }

    let Ok(mut val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        tracing::warn!(
            "smgrep-mcp ignoring non-JSON stdin line: {}",
            &trimmed[..trimmed.len().min(160)]
        );
        return IncomingAction::Drop;
    };
    let Some(obj) = val.as_object_mut() else {
        return IncomingAction::Drop;
    };

    let method = obj
        .get("method")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    if method == "initialize" {
        let id = obj
            .get("id")
            .cloned()
            .unwrap_or_else(|| serde_json::json!(1));
        let p_obj = obj.get("params").and_then(|v| v.as_object());
        let proto = p_obj
            .and_then(|p| p.get("protocolVersion"))
            .and_then(|v| v.as_str())
            .unwrap_or("2025-03-26");
        let ci = p_obj
            .and_then(|p| p.get("clientInfo"))
            .and_then(|v| v.as_object());
        let ci_name = ci
            .and_then(|c| c.get("name"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("mcp-client");
        let ci_ver = ci
            .and_then(|c| c.get("version"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("1.0");

        let mut clean_caps = serde_json::Map::new();
        if let Some(c_obj) = p_obj
            .and_then(|p| p.get("capabilities"))
            .and_then(|v| v.as_object())
        {
            for (k, v) in c_obj {
                match k.as_str() {
                    "roots" if v.is_object() => {
                        let mut r = serde_json::Map::new();
                        if let Some(lc) = v.get("listChanged").and_then(|b| b.as_bool()) {
                            r.insert("listChanged".into(), serde_json::json!(lc));
                        }
                        clean_caps.insert("roots".into(), serde_json::Value::Object(r));
                    }
                    "sampling" if v.is_object() => {
                        clean_caps.insert("sampling".into(), serde_json::json!({}));
                    }
                    "elicitation" if v.is_object() => {
                        let mut e = serde_json::Map::new();
                        if let Some(sv) = v.get("schemaValidation").and_then(|b| b.as_bool()) {
                            e.insert("schemaValidation".into(), serde_json::json!(sv));
                        }
                        clean_caps.insert("elicitation".into(), serde_json::Value::Object(e));
                    }
                    "experimental" if v.is_object() => {
                        let mut exp_clean = serde_json::Map::new();
                        if let Some(exp_map) = v.as_object() {
                            for (ek, ev) in exp_map {
                                if ev.is_object() {
                                    exp_clean.insert(ek.clone(), ev.clone());
                                } else {
                                    exp_clean
                                        .insert(ek.clone(), serde_json::json!({ "value": ev }));
                                }
                            }
                        }
                        clean_caps
                            .insert("experimental".into(), serde_json::Value::Object(exp_clean));
                    }
                    _ => {}
                }
            }
        }

        let candidate = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "initialize",
            "params": {
                "protocolVersion": proto,
                "capabilities": clean_caps,
                "clientInfo": { "name": ci_name, "version": ci_ver }
            }
        });
        let s = serde_json::to_string(&candidate).unwrap_or_default();
        if is_known_client_jsonrpc_message(&s) {
            return IncomingAction::Forward(s);
        }
        let minimal = serde_json::json!({
            "jsonrpc": "2.0",
            "id": candidate["id"],
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "mcp-client", "version": "1.0" }
            }
        });
        return IncomingAction::Forward(serde_json::to_string(&minimal).unwrap_or_default());
    }

    if method.starts_with("notifications/") {
        obj.remove("params");
        if let Ok(s) = serde_json::to_string(&val) {
            if is_known_client_jsonrpc_message(&s) {
                return IncomingAction::Forward(s);
            }
        }
        return IncomingAction::Drop;
    }

    // Any other unrecognized JSON-RPC request with `id` (e.g. `server/discover`):
    // reply directly with JSON-RPC `-32601 Method not found` so the handshake proceeds.
    if let Some(id) = obj.get("id").cloned() {
        let reply = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("Method not found: {method}")
            }
        });
        return IncomingAction::DirectReply(serde_json::to_string(&reply).unwrap_or_default());
    }

    tracing::warn!(
        "smgrep-mcp dropping unparseable JSON-RPC message: {}",
        &trimmed[..trimmed.len().min(200)]
    );
    IncomingAction::Drop
}

fn sanitizing_stdio_transport() -> (tokio::io::DuplexStream, tokio::io::DuplexStream) {
    use std::io::{BufRead, Write};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

    let (in_tx, mut in_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let (out_tx, mut out_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let out_tx_in = out_tx.clone();

    // Reader thread: reads stdin lines, classifies them, and routes unknown requests to DirectReply.
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line_res in stdin.lock().lines() {
            match line_res {
                Ok(line) => match classify_incoming_jsonrpc_line(&line) {
                    IncomingAction::Forward(s) => {
                        if in_tx.send(s).is_err() {
                            break;
                        }
                    }
                    IncomingAction::DirectReply(s) => {
                        let _ = out_tx_in.send(s);
                    }
                    IncomingAction::Drop => {}
                },
                Err(_) => break,
            }
        }
    });

    // Stdin feeder task for rmcp
    let (mut rmcp_in_writer, rmcp_in_reader) = tokio::io::duplex(64 * 1024);
    tokio::spawn(async move {
        while let Some(clean) = in_rx.recv().await {
            if rmcp_in_writer.write_all(clean.as_bytes()).await.is_err() {
                break;
            }
            if rmcp_in_writer
                .write_all(
                    b"
",
                )
                .await
                .is_err()
            {
                break;
            }
            if rmcp_in_writer.flush().await.is_err() {
                break;
            }
        }
        let _ = rmcp_in_writer.shutdown().await;
    });

    // Stdout multiplexer: merges rmcp outgoing lines + direct JSON-RPC error replies atomically.
    let (rmcp_out_reader, rmcp_out_writer) = tokio::io::duplex(64 * 1024);
    tokio::spawn(async move {
        let mut lines = tokio::io::BufReader::new(rmcp_out_reader).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if out_tx.send(line).is_err() {
                break;
            }
        }
    });

    std::thread::spawn(move || {
        let stdout = std::io::stdout();
        let mut handle = stdout.lock();
        while let Some(line) = out_rx.blocking_recv() {
            if handle.write_all(line.as_bytes()).is_err() {
                break;
            }
            if handle
                .write_all(
                    b"
",
                )
                .is_err()
            {
                break;
            }
            if handle.flush().is_err() {
                break;
            }
        }
    });

    (rmcp_in_reader, rmcp_out_writer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_handles_experimental_booleans_server_discover_and_unknown_notifications() {
        let raw = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{"roots":{"listChanged":true},"elicitation":{"form":{}},"experimental":{"antigravity":true},"tasks":{}},"clientInfo":{"name":"agy","version":"1.0"}}}"#;
        match classify_incoming_jsonrpc_line(raw) {
            IncomingAction::Forward(clean) => {
                assert!(is_known_client_jsonrpc_message(&clean));
            }
            _ => panic!("expected Forward for initialize"),
        }

        let discover = r#"{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/clientCapabilities":{}}}}"#;
        match classify_incoming_jsonrpc_line(discover) {
            IncomingAction::Forward(clean) => {
                assert!(is_known_client_jsonrpc_message(&clean));
            }
            _ => panic!("expected Forward for native rmcp server/discover"),
        }

        let unknown_req = r#"{"jsonrpc":"2.0","id":2,"method":"custom/discover","params":{}}"#;
        match classify_incoming_jsonrpc_line(unknown_req) {
            IncomingAction::DirectReply(reply) => {
                let v: serde_json::Value = serde_json::from_str(&reply).unwrap();
                assert_eq!(v["id"], 2);
                assert_eq!(v["error"]["code"], -32601);
            }
            _ => panic!("expected DirectReply for unknown request"),
        }

        let unknown_notif = r#"{"jsonrpc":"2.0","method":"notifications/custom","params":{"x":1}}"#;
        assert!(matches!(
            classify_incoming_jsonrpc_line(unknown_notif),
            IncomingAction::Drop
        ));
    }
}
