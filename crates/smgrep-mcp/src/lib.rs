//! Servidor Code Mode MCP (`rmcp`, transporte `stdio`) do `smgrep`.
//!
//! Expõe **1 tool (`execute`)** com descrição `.d.ts` enxuta,
//! executando scripts JavaScript no sandbox `rquickjs` (`smg.*`) conectados ao daemon
//! HTTP multi-repositório (com auto-start transparente).

use anyhow::Result;
use async_trait::async_trait;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{
    AnnotateAble, CallToolResult, Content, Implementation, ListResourcesResult, Meta,
    PaginatedRequestParam, RawResource, ReadResourceRequestParam, ReadResourceResult,
    ResourceContents, ServerCapabilities, ServerInfo,
};
use rmcp::schemars::JsonSchema;
use rmcp::service::{RequestContext, RoleServer};
use rmcp::{tool, tool_handler, tool_router, ErrorData as McpError, ServerHandler, ServiceExt};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use smgrep_core::{
    DiagOptions, DiagnosticItem, FileEntry, FilesOptions, GitCommitEntry, GitDiffOptions,
    GitDiffResult, GitRecentOptions, IndexStatus, LspEditResult, LspRenameResult, PatchOptions,
    PatchResult, RegexMatch, RegexOptions, SearchHit, SearchOptions, SymbolOutline,
};
use smgrep_engine::daemon::{
    DaemonClient, DEFAULT_DAEMON_IDLE_SECS, DEFAULT_DAEMON_PORT, DEFAULT_RERANKER_IDLE_SECS,
    DEFAULT_WORKSPACE_IDLE_SECS,
};
use smgrep_sandbox::{SandboxBackend, SandboxConfig, SandboxRunner};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;

pub const SKILL_RESOURCE_URI: &str = "skill://smgrep/SKILL.md";
pub const EMBEDDED_SKILL_MD: &str = include_str!("../../../configs/antigravity.skill.md");

pub fn skill_sha256_hex() -> String {
    let mut h = Sha256::new();
    h.update(EMBEDDED_SKILL_MD.as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub const EXECUTE_TOOL_DESCRIPTION: &str = r#"Run JS (top-level await, Promise.all, return) in QuickJS. Auto-renders compact text (max 8KB, skim-first).
type Hit={path:string;start:number;end:number;symbol?:string;kind?:string;sig?:string;score:number;matchPct?:number;snippet?:string;content?:string};
type Match={path:string;line:number;col:number;text:string};
type DiffRes={ok:boolean;path:string;linesChanged:number;diff?:string;syntaxErrorsDelta?:number};
declare const smg:{
  /** Hybrid search (snippetLines=5 default, 0 disables; rerank=false default, true enables CC-BY-NC reranker). */
  search(q:string,o?:{rerank?:boolean;rerankTop?:number;strict?:boolean;snippetLines?:number;snippetTerms?:string[];content?:boolean;perFile?:number;limit?:number;path?:string|string[]}):Promise<Hit[]>;
  regex(pat:string,o?:{glob?:string;limit?:number;path?:string;caseInsensitive?:boolean}):Promise<Match[]>;
  files(glob?:string,o?:{limit?:number;path?:string}):Promise<string[]>;
  outline(p:string):Promise<{kind:string;name:string;start:number;end:number;sig?:string}[]>;
  read(p:string,start:number,end:number):Promise<string>;
  status():Promise<{ready:boolean;model:string;dims:number;files:number;chunks:number;sizeMb:number}>;
  refs(p:string,sym:string,o?:{limit?:number}):Promise<Match[]>;
  def(p:string,sym:string):Promise<Hit[]>;
  edit(p:string,sym:string,body:string,o?:{startLine?:number}):Promise<DiffRes&{symbol:string}>;
  rename(p:string,sym:string,newName:string):Promise<{ok:boolean;symbol:string;newName:string;filesChanged:number;edits:{path:string;count:number}[]}>;
  diag(paths:string|string[],o?:{severity?:string;limit?:number}):Promise<{path:string;line:number;col:number;severity:string;code?:string;message:string}[]>;
  patch(p:string,oldText:string,newText:string,o?:{replaceAll?:boolean}):Promise<DiffRes&{replacements:number}>;
  diff(o?:{base?:string;staged?:boolean;path?:string;patch?:boolean;limit?:number}):Promise<{branch:string;clean:boolean;files:{path:string;status:string;added:number;deleted:number}[];patch?:string}>;
  recent(o?:{limit?:number;path?:string;files?:boolean}):Promise<{hash:string;date:string;author:string;subject:string;files?:string[]}[]>;
};"#;

/// Backend do sandbox conectado ao daemon HTTP multi-repositório (com auto-start transparente).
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

    async fn lsp_edit(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        new_body: &str,
        start_line: Option<usize>,
    ) -> Result<LspEditResult> {
        self.client()
            .await?
            .lsp_edit(root, path, symbol, new_body, start_line)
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

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ExecuteRequest {
    /// JavaScript code using `smg.*` (top-level await, Promise.all, and return).
    pub code: String,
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

#[tool_router]
impl SmgrepMcpService {
    pub fn new(
        backend: Arc<dyn SandboxBackend>,
        default_root: PathBuf,
        config: SandboxConfig,
    ) -> Self {
        Self {
            tool_router: Self::tool_router(),
            runner: Arc::new(SandboxRunner::new(backend, default_root, config)),
        }
    }

    #[tool(
        name = "execute",
        description = "Run JS (top-level await, Promise.all, return) in QuickJS. Auto-renders compact text (max 8KB, skim-first).\ntype Hit={path:string;start:number;end:number;symbol?:string;kind?:string;sig?:string;score:number;matchPct?:number;snippet?:string;content?:string};\ntype Match={path:string;line:number;col:number;text:string};\ntype DiffRes={ok:boolean;path:string;linesChanged:number;diff?:string;syntaxErrorsDelta?:number};\ndeclare const smg:{\n  /** Hybrid search (snippetLines=5 default, 0 disables; rerank=false default, true enables CC-BY-NC reranker). */\n  search(q:string,o?:{rerank?:boolean;rerankTop?:number;strict?:boolean;snippetLines?:number;snippetTerms?:string[];content?:boolean;perFile?:number;limit?:number;path?:string|string[]}):Promise<Hit[]>;\n  regex(pat:string,o?:{glob?:string;limit?:number;path?:string;caseInsensitive?:boolean}):Promise<Match[]>;\n  files(glob?:string,o?:{limit?:number;path?:string}):Promise<string[]>;\n  outline(p:string):Promise<{kind:string;name:string;start:number;end:number;sig?:string}[]>;\n  read(p:string,start:number,end:number):Promise<string>;\n  status():Promise<{ready:boolean;model:string;dims:number;files:number;chunks:number;sizeMb:number}>;\n  refs(p:string,sym:string,o?:{limit?:number}):Promise<Match[]>;\n  def(p:string,sym:string):Promise<Hit[]>;\n  edit(p:string,sym:string,body:string,o?:{startLine?:number}):Promise<DiffRes&{symbol:string}>;\n  rename(p:string,sym:string,newName:string):Promise<{ok:boolean;symbol:string;newName:string;filesChanged:number;edits:{path:string;count:number}[]}>;\n  diag(paths:string|string[],o?:{severity?:string;limit?:number}):Promise<{path:string;line:number;col:number;severity:string;code?:string;message:string}[]>;\n  patch(p:string,oldText:string,newText:string,o?:{replaceAll?:boolean}):Promise<DiffRes&{replacements:number}>;\n  diff(o?:{base?:string;staged?:boolean;path?:string;patch?:boolean;limit?:number}):Promise<{branch:string;clean:boolean;files:{path:string;status:string;added:number;deleted:number}[];patch?:string}>;\n  recent(o?:{limit?:number;path?:string;files?:boolean}):Promise<{hash:string;date:string;author:string;subject:string;files?:string[]}[]>;\n};"
    )]
    async fn execute(
        &self,
        Parameters(req): Parameters<ExecuteRequest>,
    ) -> Result<CallToolResult, McpError> {
        match self.runner.execute(&req.code).await {
            Ok(rendered) => Ok(CallToolResult::success(vec![Content::text(rendered)])),
            Err(err) => Ok(CallToolResult::error(vec![Content::text(format!("{err}"))])),
        }
    }
}

#[tool_handler]
impl ServerHandler for SmgrepMcpService {
    fn get_info(&self) -> ServerInfo {
        ServerInfo {
            server_info: Implementation {
                name: "smgrep".into(),
                version: env!("CARGO_PKG_VERSION").into(),
                title: Some("smgrep".into()),
                icons: None,
                website_url: None,
            },
            capabilities: ServerCapabilities::builder()
                .enable_tools()
                .enable_resources()
                .build(),
            instructions: None,
            ..Default::default()
        }
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParam>,
        _context: RequestContext<RoleServer>,
    ) -> std::result::Result<ListResourcesResult, McpError> {
        let digest = skill_sha256_hex();
        let byte_len = EMBEDDED_SKILL_MD.len();
        let mut raw = RawResource::new(SKILL_RESOURCE_URI, "smgrep");
        raw.title = Some("smgrep Workflow Skill (SEP-2640)".into());
        raw.description = Some(format!(
            "Anti-grep workflow skill for smgrep execute (smg.*); bytes={byte_len}; sha256:{digest}"
        ));
        raw.mime_type = Some("text/markdown".into());
        raw.size = Some(byte_len as u32);
        Ok(ListResourcesResult {
            resources: vec![raw.no_annotation()],
            next_cursor: None,
        })
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParam,
        _context: RequestContext<RoleServer>,
    ) -> std::result::Result<ReadResourceResult, McpError> {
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
        Ok(ReadResourceResult {
            contents: vec![ResourceContents::TextResourceContents {
                uri: SKILL_RESOURCE_URI.into(),
                mime_type: Some("text/markdown".into()),
                text: EMBEDDED_SKILL_MD.to_string(),
                meta: Some(Meta(meta_map)),
            }],
        })
    }
}

/// Inicia o servidor MCP em transporte `stdio` (logs sempre em `stderr`).
pub async fn run_mcp_stdio(
    default_root: PathBuf,
    runtime_dir: PathBuf,
    allowed_roots: Vec<PathBuf>,
) -> Result<()> {
    let backend = Arc::new(DaemonSandboxBackend::with_auto_start(runtime_dir));
    let mut cfg = SandboxConfig {
        allowed_roots,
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
    let server = service.serve(rmcp::transport::stdio()).await?;
    server.waiting().await?;
    Ok(())
}
