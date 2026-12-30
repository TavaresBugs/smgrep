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
    current_binary_fingerprint, DaemonClient, DEFAULT_DAEMON_IDLE_SECS, DEFAULT_DAEMON_PORT,
    DEFAULT_WORKSPACE_IDLE_SECS,
};
use smgrep_engine::git::{git_diff, git_recent};
use smgrep_engine::index_scope::IndexScope;
use smgrep_engine::repo_map::{RepoMapOptions, RepoMapResult};
use smgrep_engine::verify::{VerifyOptions, VerifyResult};
use smgrep_engine::LocalEngine;
use smgrep_sandbox::{
    DirectCliOpts, DirectGrepOpts, DirectSearchOpts, SandboxBackend, SandboxConfig, SandboxRunner,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;

pub const SKILL_RESOURCE_URI: &str = "skill://smgrep/SKILL.md";
pub const CLI_HYBRID_RESOURCE_URI: &str = "skill://smgrep/cli-hybrid.md";
pub const EMBEDDED_SKILL_MD: &str = include_str!("../../../skills/smgrep/SKILL.md");
pub const EMBEDDED_CLI_HYBRID_MD: &str =
    include_str!("../../../skills/smgrep/references/cli-hybrid.md");

/// Selects which MCP tool surface `smgrep mcp` exposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum McpToolset {
    /// 3-tool surface (`search`, `grep`, `execute`).
    Hybrid,
    /// Default 2-tool surface (`cli` warm batch locator/symbol reader + `execute` for LSP/edit).
    /// Its `cli search` prints the same answer as the terminal, and it is the one we benchmark.
    #[default]
    CliHybrid,
    /// 1-tool pure search/symbol surface (`cli` only, zero QuickJS/LSP overhead).
    CliOnly,
}

pub fn skill_sha256_hex() -> String {
    let mut h = Sha256::new();
    h.update(EMBEDDED_SKILL_MD.as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Sent in the `initialize` response. Clients that defer tool definitions show the agent
/// tool names and this text at session start, so it explains when to reach for each tool.
pub const SERVER_INSTRUCTIONS: &str = "smgrep exposes three MCP tools for hybrid local code intelligence alongside native file tools: \
`search` (declarative semantic + BM25 code search; pass `content: true` or `lookup: true` for numbered code, `mode: \"lex\"` for instant BM25), \
`grep` (declarative filtered literal/regex search, `context`, or file listing by `glob`/`path` omitting `pattern`), and \
`execute` (QuickJS Code Mode exposing 9 boosted AST/LSP/edit tools: `repoMap`, `outline(p|p[])`, `read(p, line|sym)`, `status`, `refs`, `def`(+hover), `diag`, `rename`, `edit`(AST symbol or `{oldText,newText}` patch)). \
Use native read/edit directly when exact paths are known (or for `.smgrepignore`-excluded files), `search` for behavior without names, `grep` for exact symbols, and `execute` when batching AST/LSP calls or refactoring. Full guide: resource skill://smgrep/SKILL.md.";

pub const SERVER_INSTRUCTIONS_CLI_HYBRID: &str = "smgrep exposes two warm-daemon MCP tools alongside native file tools (`read_file`/`edit_file`/`run_command`): \
`cli` to locate code (`search \"<question>\" \"<behavior>\" \"<keywords>\"`, `regex \"symA|symB\" -m 25`, `outline a.ts b.ts`, `symbol a.ts:fnA,fnB`): \
One `search` call, no flags, up to 4 English descriptions of the SAME target, each from a different angle: \
1. Question: \"how does the client decide when to retry a request?\" \
2. Behavior (max 20 words): \"retries failed requests with increasing delay\" \
3. Keywords, without the project's own name: \"retry backoff max attempts\" \
4. Symptom, only when fixing a bug: \"requests keep retrying forever after a 401\" \
Be specific: a vague search of 3 or 4 words usually misses. One target per search. Do not invent names. The closer you aim, the more you find: add `--path src/net` if you know the folder, or the file itself. \
`search` prints the code of the best files, then other candidates. The function that does every part of what was asked is there whole: answer, do not search again. It is cut or only listed: `symbol file:name` prints it whole. The code fits only in part: open the likeliest other candidate. Nothing close: search once more with `--path` on another folder. A name you know: `regex`. \
`execute` ONLY for LSP (`refs`/`def`/`diag`/`rename`) and AST/literal `edit`. \
Use host `read_file` directly whenever you need to read files or spans not returned inline. Guide: skill://smgrep/cli-hybrid.md.";

pub const SERVER_INSTRUCTIONS_CLI_ONLY: &str = "smgrep exposes one warm-daemon tool (`cli`) alongside host `read_file`/`edit_file`/`run_command`: \
chain up to 8 read-only commands via `&&`: `search \"<question>\" \"<behavior>\" \"<keywords>\"`, \
`regex \"<patA|patB>\" [paths...] [-o]`, `outline <paths...>`, `symbol <path:sym1,sym2...>`. \
One `search` call, no flags, up to 4 English descriptions of the SAME target, each from a different angle: \
1. Question: \"how does the client decide when to retry a request?\" \
2. Behavior (max 20 words): \"retries failed requests with increasing delay\" \
3. Keywords, without the project's own name: \"retry backoff max attempts\" \
4. Symptom, only when fixing a bug: \"requests keep retrying forever after a 401\" \
Be specific: a vague search of 3 or 4 words usually misses. One target per search. Do not invent names. The closer you aim, the more you find: add `--path src/net` if you know the folder, or the file itself. \
`search` prints the code of the best files, then other candidates. The function that does every part of what was asked is there whole: answer, do not search again. It is cut or only listed: `symbol file:name` prints it whole. The code fits only in part: open the likeliest other candidate. Nothing close: search once more with `--path` on another folder. A name you know: `regex`. \
Guide: skill://smgrep/cli-hybrid.md.";

pub const CLI_TOOL_DESCRIPTION: &str = "Closed read-only batch `smgrep` locator/symbol reader (output capped, no OS shell). Chain with newlines or `&&` (max 8): `search \"<question>\" \"<behavior>\" \"<keywords>\" [--path P1,P2]` (one flagless call: up to 4 English angles of the SAME target: question, behavior <=20w, keywords without the project name, symptom only for bugs; no invented names; prints the code of the best files, byte-capped; add `--path` when you know the folder or file; any other flag returns a list of locations instead), `regex \"<patA|patB>\" [paths...] [-F] [-i] [-w] [-l|-o] [-C N] [--glob G] [--path P1,P2] [-m N] [--inline-max N | --no-inline]`, `files`, `outline <paths...>`, `symbol <path:sym1,sym2...>`, `status`. Use `symbol` (byte-bounded) or host `read_file` for large spans.";

pub const CLI_HYBRID_EXECUTE_DTS: &str = r#"Limits: refs/diag limit=25 (0->50); diag<=25 paths (warns on cut).
type O={root?:string};
type Hit={path:string;start:number;end:number;symbol?:string;kind?:string;sig?:string;score:number;matchPct?:number;snippet?:string};
type Match={path:string;line:number;col:number;text:string};
type DiffRes={ok:boolean;path:string;linesChanged:number;diff?:string;syntaxErrorsDelta?:number};
declare const smg:{
  refs(p:string,sym:string,o?:O&{limit?:number}):Promise<Match[]>;
  def(p:string,sym:string,o?:O&{hover?:boolean}):Promise<Hit[]>;
  diag(paths:string|string[],o?:O&{severity?:string;limit?:number}):Promise<{path:string;line:number;col:number;severity:string;code?:string;message:string}[]>;
  rename(p:string,sym:string,newName:string,o?:O&{line?:number}):Promise<{ok:boolean;symbol:string;newName:string;filesChanged:number;edits:{path:string;count:number}[]}>;
  edit(p:string,target:string|{oldText:string;newText:string;replaceAll?:boolean},body?:string|O,o?:O&{startLine?:number;literal?:boolean;replaceAll?:boolean}):Promise<DiffRes&{symbol?:string;replacements?:number}>;
};"#;

pub const EXECUTE_TOOL_DESCRIPTION: &str = r#"Code Mode (`smg.*`). For plain search use `search` or `grep`; use this tool to chain steps. 24KB default max. Limits: read(lines)<=150L, read(sym)=full (byte-capped); refs/diag limit=25 (0->50); outline/diag<=25 paths (warns).
type O={root?:string};
type Hit={path:string;start:number;end:number;symbol?:string;kind?:string;sig?:string;score:number;matchPct?:number;snippet?:string};
type Match={path:string;line:number;col:number;text:string};
type DiffRes={ok:boolean;path:string;linesChanged:number;diff?:string;syntaxErrorsDelta?:number};
type ReadSym={path:string;symbol:string;kind:string;start:number;end:number;truncated:boolean;content:string};
declare const smg:{
  repoMap(o?:O&{scope?:string;maxTokens?:number;maxSigs?:number}):Promise<string>;
  outline(paths:string|string[],o?:O):Promise<{path?:string;kind:string;name:string;start:number;end:number;sig?:string}[]>;
  read(p:string,target?:number|string|string[],endOrOpts?:number|(O&{startLine?:number;maxLines?:number}),o?:O):Promise<string|ReadSym|ReadSym[]>;
  status(o?:O):Promise<{ready:boolean;model:string;dims:number;files:number;chunks:number;sizeMb:number;staleFiles?:number}>;
  refs(p:string,sym:string,o?:O&{limit?:number}):Promise<Match[]>;
  def(p:string,sym:string,o?:O&{hover?:boolean}):Promise<Hit[]>;
  diag(paths:string|string[],o?:O&{severity?:string;limit?:number}):Promise<{path:string;line:number;col:number;severity:string;code?:string;message:string}[]>;
  rename(p:string,sym:string,newName:string,o?:O&{line?:number}):Promise<{ok:boolean;symbol:string;newName:string;filesChanged:number;edits:{path:string;count:number}[]}>;
  edit(p:string,target:string|{oldText:string;newText:string;replaceAll?:boolean},body?:string|O,o?:O&{startLine?:number;literal?:boolean;replaceAll?:boolean}):Promise<DiffRes&{symbol?:string;replacements?:number}>;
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
                if let Ok(health) = c.health().await {
                    let local_fp = current_binary_fingerprint();
                    let stale = local_fp
                        .as_deref()
                        .is_some_and(|fp| health.binary_fingerprint.as_deref() != Some(fp));
                    if !stale {
                        return Ok(c.clone());
                    }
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
        let scope = IndexScope::find(root)?;
        let opts = scope.widen(opts)?;
        let client = self.client().await?;
        let hits = client.search(scope.root(), query, opts).await?;
        Ok(scope.localize(hits))
    }

    async fn search_pair(
        &self,
        root: &Path,
        query: &str,
        sem_opts: SearchOptions,
        hybrid_opts: SearchOptions,
    ) -> Result<(Vec<SearchHit>, Vec<SearchHit>)> {
        let scope = IndexScope::find(root)?;
        let (sem_opts, hybrid_opts) = (scope.widen(sem_opts)?, scope.widen(hybrid_opts)?);
        let client = self.client().await?;
        let (sem, hybrid) = client
            .search_pair(scope.root(), query, sem_opts, hybrid_opts)
            .await?;
        Ok((scope.localize(sem), scope.localize(hybrid)))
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
        let scope = IndexScope::find(root)?;
        self.client().await?.status(scope.root()).await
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
        line: Option<usize>,
    ) -> Result<LspRenameResult> {
        self.client()
            .await?
            .lsp_rename(root, path, symbol, new_name, line)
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

/// CLI-oriented sandbox backend: avoids booting a daemon for zero-embedding ops (`regex`,
/// `files`, `outline`, `repo-map`, `status`, git) when no daemon is active, while reusing a
/// running daemon if healthy and lazily auto-starting one only for indexed `search` queries.
struct CliHybridBackend {
    runtime_dir: PathBuf,
    no_daemon: bool,
    daemon: DaemonSandboxBackend,
}

impl CliHybridBackend {
    fn new(runtime_dir: PathBuf, no_daemon: bool) -> Self {
        Self {
            daemon: DaemonSandboxBackend::with_auto_start(runtime_dir.clone()),
            runtime_dir,
            no_daemon,
        }
    }

    async fn healthy_daemon(&self) -> Option<DaemonClient> {
        if self.no_daemon {
            return None;
        }
        DaemonClient::discover_healthy(&self.runtime_dir)
            .await
            .map(|(_, client)| client)
    }
}

#[async_trait]
impl SandboxBackend for CliHybridBackend {
    async fn search(
        &self,
        root: &Path,
        query: &str,
        opts: SearchOptions,
    ) -> Result<Vec<SearchHit>> {
        if self.healthy_daemon().await.is_none() {
            let scope = IndexScope::find(root)?;
            let engine = LocalEngine::new(scope.root())?;
            if !engine.status_sync()?.ready {
                anyhow::bail!("Workspace not yet indexed");
            }
            if self.no_daemon {
                let hits = engine.search_sync(query, &scope.widen(opts)?)?;
                return Ok(scope.localize(hits));
            }
        }
        self.daemon.search(root, query, opts).await
    }

    async fn search_pair(
        &self,
        root: &Path,
        query: &str,
        sem_opts: SearchOptions,
        hybrid_opts: SearchOptions,
    ) -> Result<(Vec<SearchHit>, Vec<SearchHit>)> {
        if self.healthy_daemon().await.is_none() {
            let scope = IndexScope::find(root)?;
            let engine = LocalEngine::new(scope.root())?;
            if !engine.status_sync()?.ready {
                anyhow::bail!("Workspace not yet indexed");
            }
            if self.no_daemon {
                let (sem_opts, hybrid_opts) = (scope.widen(sem_opts)?, scope.widen(hybrid_opts)?);
                let (sem, hybrid) =
                    engine.search_brief_pair_sync(query, &sem_opts, &hybrid_opts)?;
                return Ok((scope.localize(sem), scope.localize(hybrid)));
            }
        }
        self.daemon
            .search_pair(root, query, sem_opts, hybrid_opts)
            .await
    }

    async fn regex(
        &self,
        root: &Path,
        pattern: &str,
        opts: RegexOptions,
    ) -> Result<Vec<RegexMatch>> {
        if let Some(client) = self.healthy_daemon().await {
            return client.regex(root, pattern, opts).await;
        }
        LocalEngine::new(root)?.regex_sync(pattern, &opts)
    }

    async fn files(&self, root: &Path, opts: FilesOptions) -> Result<Vec<FileEntry>> {
        if let Some(client) = self.healthy_daemon().await {
            return client.files(root, opts).await;
        }
        LocalEngine::new(root)?.files_sync(&opts)
    }

    async fn outline(&self, root: &Path, path: &str) -> Result<Vec<SymbolOutline>> {
        if let Some(client) = self.healthy_daemon().await {
            return client.outline(root, path).await;
        }
        LocalEngine::new(root)?.outline_sync(path)
    }

    async fn read(
        &self,
        root: &Path,
        path: &str,
        start_line: usize,
        end_line: usize,
    ) -> Result<String> {
        if let Some(client) = self.healthy_daemon().await {
            return client.read(root, path, start_line, end_line).await;
        }
        LocalEngine::new(root)?.read_sync(path, start_line, end_line)
    }

    async fn read_symbol(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        start_line: Option<usize>,
        max_lines: Option<usize>,
    ) -> Result<ReadSymbolResult> {
        if let Some(client) = self.healthy_daemon().await {
            return client
                .read_symbol(root, path, symbol, start_line, max_lines)
                .await;
        }
        LocalEngine::new(root)?.read_symbol_sync(path, symbol, start_line, max_lines)
    }

    async fn status(&self, root: &Path) -> Result<IndexStatus> {
        if let Some(client) = self.healthy_daemon().await {
            return client.status(IndexScope::find(root)?.root()).await;
        }
        LocalEngine::new(IndexScope::find(root)?.root())?.status_sync()
    }

    async fn lsp_refs(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        limit: usize,
    ) -> Result<Vec<RegexMatch>> {
        self.daemon.lsp_refs(root, path, symbol, limit).await
    }

    async fn lsp_def(&self, root: &Path, path: &str, symbol: &str) -> Result<Vec<SearchHit>> {
        self.daemon.lsp_def(root, path, symbol).await
    }

    async fn edit_symbol(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        new_body: &str,
        start_line: Option<usize>,
    ) -> Result<LspEditResult> {
        self.daemon
            .edit_symbol(root, path, symbol, new_body, start_line)
            .await
    }

    async fn lsp_diag(
        &self,
        root: &Path,
        paths: Vec<String>,
        opts: DiagOptions,
    ) -> Result<Vec<DiagnosticItem>> {
        self.daemon.lsp_diag(root, paths, opts).await
    }

    async fn lsp_rename(
        &self,
        root: &Path,
        path: &str,
        symbol: &str,
        new_name: &str,
        line: Option<usize>,
    ) -> Result<LspRenameResult> {
        self.daemon
            .lsp_rename(root, path, symbol, new_name, line)
            .await
    }

    async fn lsp_hover(&self, root: &Path, path: &str, symbol: &str) -> Result<Option<String>> {
        self.daemon.lsp_hover(root, path, symbol).await
    }

    async fn repo_map(&self, root: &Path, opts: RepoMapOptions) -> Result<RepoMapResult> {
        if let Some(client) = self.healthy_daemon().await {
            return client.repo_map(root, &opts).await;
        }
        LocalEngine::new(root)?.repo_map_sync(&opts)
    }

    async fn verify(&self, root: &Path, opts: VerifyOptions) -> Result<VerifyResult> {
        self.daemon.verify(root, opts).await
    }

    async fn patch(
        &self,
        root: &Path,
        path: &str,
        old_text: &str,
        new_text: &str,
        opts: PatchOptions,
    ) -> Result<PatchResult> {
        self.daemon
            .patch(root, path, old_text, new_text, opts)
            .await
    }

    async fn git_diff(&self, root: &Path, opts: GitDiffOptions) -> Result<GitDiffResult> {
        if let Some(client) = self.healthy_daemon().await {
            return client.git_diff(root, opts).await;
        }
        git_diff(root, &opts).await
    }

    async fn git_recent(&self, root: &Path, opts: GitRecentOptions) -> Result<Vec<GitCommitEntry>> {
        if let Some(client) = self.healthy_daemon().await {
            return client.git_recent(root, opts).await;
        }
        git_recent(root, &opts).await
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
    /// Query/symbol. Write in English (keep code/literals).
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
    /// Regex/literal, or omit to list filtered files.
    pub pattern: Option<String>,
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
    /// Context lines around matches (0-5).
    pub context: Option<usize>,
    /// Max results (default 20 grep / 60 files).
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CliToolRequest {
    /// One or more read-only `smgrep` commands separated by newlines or `&&` (e.g. `search "<q1>" "<q2>" && regex "verify|check" -m 20`). Leading `smgrep ` is optional.
    pub command: String,
    /// Optional workspace root override.
    pub root: Option<String>,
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
    toolset: McpToolset,
    instructions: String,
}

fn format_budget_label(max_output_bytes: usize) -> String {
    let kb = (max_output_bytes as f64) / 1024.0;
    let approx_lines = (max_output_bytes / 52).max(20);
    format!("{kb:.1} KB (~{approx_lines} lines)")
}

fn build_cli_hybrid_execute_description(max_output_bytes: usize) -> String {
    let cap = format_budget_label(max_output_bytes);
    format!(
        "LSP & atomic edit ONLY (`refs`/`def`/`diag`/`rename`/`edit`; max {cap}). Use `cli` for search/outline and host `read_file` directly to read files. Plain JS (await/return, no TS syntax).\n{CLI_HYBRID_EXECUTE_DTS}"
    )
}

fn build_cli_description(toolset: McpToolset, max_output_bytes: usize) -> String {
    let cap = format_budget_label(max_output_bytes);
    let mut desc = CLI_TOOL_DESCRIPTION.replacen(
        "(output capped, no OS shell)",
        &format!("(max {cap} total, no OS shell)"),
        1,
    );
    if toolset == McpToolset::CliHybrid {
        desc.push_str(" Use `execute` for LSP/edits only.");
    }
    desc
}

fn build_runtime_instructions(toolset: McpToolset, max_output_bytes: usize) -> String {
    let base = match toolset {
        McpToolset::Hybrid => return SERVER_INSTRUCTIONS.to_string(),
        McpToolset::CliHybrid => SERVER_INSTRUCTIONS_CLI_HYBRID,
        McpToolset::CliOnly => SERVER_INSTRUCTIONS_CLI_ONLY,
    };
    if max_output_bytes == smgrep_core::DEFAULT_MAX_OUTPUT_BYTES {
        base.to_string()
    } else {
        format!(
            "{base} Active MCP output cap: {} per call.",
            format_budget_label(max_output_bytes)
        )
    }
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
        Self::new_with_toolset(backend, default_root, config, McpToolset::Hybrid)
    }

    pub fn new_with_toolset(
        backend: Arc<dyn SandboxBackend>,
        default_root: PathBuf,
        mut config: SandboxConfig,
        toolset: McpToolset,
    ) -> Self {
        let mut tool_router = Self::tool_router();
        match toolset {
            McpToolset::Hybrid => {
                tool_router.map.remove("cli");
                if config.max_output_bytes != smgrep_core::DEFAULT_MAX_OUTPUT_BYTES {
                    if let Some(route) = tool_router.map.get_mut("execute") {
                        let cap = format_budget_label(config.max_output_bytes);
                        route.attr.description =
                            Some(std::borrow::Cow::Owned(EXECUTE_TOOL_DESCRIPTION.replacen(
                                "24KB default max",
                                &format!("{cap} max"),
                                1,
                            )));
                    }
                }
            }
            McpToolset::CliHybrid => {
                config.allowed_methods = Some(smgrep_sandbox::CLI_HYBRID_ALLOWED_METHODS.to_vec());
                tool_router.map.remove("search");
                tool_router.map.remove("grep");
                if let Some(route) = tool_router.map.get_mut("cli") {
                    route.attr.description = Some(std::borrow::Cow::Owned(build_cli_description(
                        toolset,
                        config.max_output_bytes,
                    )));
                }
                if let Some(route) = tool_router.map.get_mut("execute") {
                    route.attr.description = Some(std::borrow::Cow::Owned(
                        build_cli_hybrid_execute_description(config.max_output_bytes),
                    ));
                }
            }
            McpToolset::CliOnly => {
                tool_router.map.remove("search");
                tool_router.map.remove("grep");
                tool_router.map.remove("execute");
                if let Some(route) = tool_router.map.get_mut("cli") {
                    route.attr.description = Some(std::borrow::Cow::Owned(build_cli_description(
                        toolset,
                        config.max_output_bytes,
                    )));
                }
            }
        }
        let read_only_mcp = config.read_only;
        for name in ["search", "grep", "cli", "execute"] {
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
        let instructions = build_runtime_instructions(toolset, config.max_output_bytes);
        Self {
            tool_router,
            runner: Arc::new(SandboxRunner::new(backend, default_root, config)),
            toolset,
            instructions,
        }
    }

    #[tool(
        name = "cli",
        description = "Closed read-only batch `smgrep` locator/symbol reader (output capped, no OS shell). Chain with newlines or `&&` (max 8): `search \"<question>\" \"<behavior>\" \"<keywords>\" [--path P1,P2]` (one flagless call: up to 4 English angles of the SAME target: question, behavior <=20w, keywords without the project name, symptom only for bugs; no invented names; prints the code of the best files, byte-capped; add `--path` when you know the folder or file; any other flag returns a list of locations instead), `regex \"<patA|patB>\" [paths...] [-F] [-i] [-w] [-l|-o] [-C N] [--glob G] [--path P1,P2] [-m N] [--inline-max N | --no-inline]`, `files`, `outline <paths...>`, `symbol <path:sym1,sym2...>`, `status`. Use `symbol` (byte-bounded) or host `read_file` for large spans. Use `execute` for LSP/edits only."
    )]
    async fn cli(
        &self,
        Parameters(req): Parameters<CliToolRequest>,
    ) -> Result<CallToolResult, McpError> {
        let res = self
            .runner
            .cli_direct(DirectCliOpts {
                command: req.command,
                root: req.root,
            })
            .await;
        render_tool_result(res)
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
                files_only: false,
                strict: req.strict.unwrap_or(false),
                lookup: req.lookup.unwrap_or(false),
                inline_max_lines: None,
                ..DirectSearchOpts::default()
            })
            .await;
        render_tool_result(res)
    }

    #[tool(
        name = "grep",
        description = "Fast filtered literal/regex search (or file listing when `pattern` omitted), honoring `.gitignore`, `.smgrepignore`, and noise filters; supports `context`, `fixed`, `word`, `filesOnly`, `glob`, `path`."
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
                paths: Vec::new(),
                glob: req.glob,
                fixed: req.fixed.unwrap_or(false),
                case_insensitive: req.case_insensitive.unwrap_or(false),
                word: req.word.unwrap_or(false),
                files_only: req.files_only.unwrap_or(false),
                context: req.context,
                limit: req.limit,
                inline_max_lines: None,
            })
            .await;
        render_tool_result(res)
    }

    #[tool(
        name = "execute",
        description = "Code Mode (`smg.*`). For plain search use `search` or `grep`; use this tool to chain steps. 24KB default max. Limits: read(lines)<=150L, read(sym)=full (byte-capped); refs/diag limit=25 (0->50); outline/diag<=25 paths (warns).\ntype O={root?:string};\ntype Hit={path:string;start:number;end:number;symbol?:string;kind?:string;sig?:string;score:number;matchPct?:number;snippet?:string};\ntype Match={path:string;line:number;col:number;text:string};\ntype DiffRes={ok:boolean;path:string;linesChanged:number;diff?:string;syntaxErrorsDelta?:number};\ntype ReadSym={path:string;symbol:string;kind:string;start:number;end:number;truncated:boolean;content:string};\ndeclare const smg:{\n  repoMap(o?:O&{scope?:string;maxTokens?:number;maxSigs?:number}):Promise<string>;\n  outline(paths:string|string[],o?:O):Promise<{path?:string;kind:string;name:string;start:number;end:number;sig?:string}[]>;\n  read(p:string,target?:number|string|string[],endOrOpts?:number|(O&{startLine?:number;maxLines?:number}),o?:O):Promise<string|ReadSym|ReadSym[]>;\n  status(o?:O):Promise<{ready:boolean;model:string;dims:number;files:number;chunks:number;sizeMb:number;staleFiles?:number}>;\n  refs(p:string,sym:string,o?:O&{limit?:number}):Promise<Match[]>;\n  def(p:string,sym:string,o?:O&{hover?:boolean}):Promise<Hit[]>;\n  diag(paths:string|string[],o?:O&{severity?:string;limit?:number}):Promise<{path:string;line:number;col:number;severity:string;code?:string;message:string}[]>;\n  rename(p:string,sym:string,newName:string,o?:O&{line?:number}):Promise<{ok:boolean;symbol:string;newName:string;filesChanged:number;edits:{path:string;count:number}[]}>;\n  edit(p:string,target:string|{oldText:string;newText:string;replaceAll?:boolean},body?:string|O,o?:O&{startLine?:number;literal?:boolean;replaceAll?:boolean}):Promise<DiffRes&{symbol?:string;replacements?:number}>;\n};"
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
        .with_instructions(self.instructions.as_str())
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> std::result::Result<ListResourcesResult, McpError> {
        let digest = skill_sha256_hex();
        let byte_len = EMBEDDED_SKILL_MD.len();
        let main_res = Resource::new(SKILL_RESOURCE_URI, "smgrep")
            .with_title("smgrep Workflow Skill (SEP-2640)")
            .with_description(format!(
                "Semantic-first workflow skill for smgrep execute (smg.*); bytes={byte_len}; sha256:{digest}"
            ))
            .with_mime_type("text/markdown")
            .with_size(byte_len as u64);
        let mut items = Vec::new();
        if matches!(self.toolset, McpToolset::CliHybrid | McpToolset::CliOnly) {
            let cli_res = Resource::new(CLI_HYBRID_RESOURCE_URI, "smgrep-cli-hybrid")
                .with_title("smgrep cli-hybrid Workflow Skill")
                .with_description(
                    "2-tool warm-daemon CLI + execute workflow for smgrep --toolset cli-hybrid",
                )
                .with_mime_type("text/markdown")
                .with_size(EMBEDDED_CLI_HYBRID_MD.len() as u64);
            items.push(cli_res);
        }
        items.push(main_res);
        Ok(ListResourcesResult::with_all_items(items))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> std::result::Result<ReadResourceResponse, McpError> {
        if request.uri == CLI_HYBRID_RESOURCE_URI {
            return Ok(ReadResourceResult::new(vec![ResourceContents::text(
                EMBEDDED_CLI_HYBRID_MD,
                CLI_HYBRID_RESOURCE_URI,
            )
            .with_mime_type("text/markdown")])
            .into());
        }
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
    pub toolset: McpToolset,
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
            toolset: McpToolset::Hybrid,
        },
    )
    .await
}

fn sandbox_config_from_env(
    allowed_roots: Vec<PathBuf>,
    read_only: bool,
    allow_verify: bool,
) -> SandboxConfig {
    let mut cfg = SandboxConfig {
        allowed_roots,
        read_only,
        allow_verify,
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
    cfg
}

/// Executes a read-only cascade-enabled `cli` batch from the shell CLI with an explicit `SandboxConfig`.
pub async fn run_cli_direct_command_with_config(
    default_root: PathBuf,
    runtime_dir: PathBuf,
    no_daemon: bool,
    cfg: SandboxConfig,
    command: String,
) -> Result<String> {
    let canon_root = default_root.canonicalize()?;
    let backend = Arc::new(CliHybridBackend::new(runtime_dir, no_daemon));
    SandboxRunner::new(backend, canon_root, cfg)
        .cli_direct(DirectCliOpts {
            command,
            root: None,
        })
        .await
}

/// Executes a read-only cascade-enabled `cli` batch from the shell CLI using env-configured limits.
pub async fn run_cli_direct_command(
    default_root: PathBuf,
    runtime_dir: PathBuf,
    no_daemon: bool,
    command: String,
) -> Result<String> {
    let cfg = sandbox_config_from_env(Vec::new(), true, false);
    run_cli_direct_command_with_config(default_root, runtime_dir, no_daemon, cfg, command).await
}

/// Starts the MCP server over `stdio` transport with explicit sandbox policy options.
pub async fn run_mcp_stdio_with_options(
    default_root: PathBuf,
    runtime_dir: PathBuf,
    opts: McpServerOptions,
) -> Result<()> {
    let backend = Arc::new(DaemonSandboxBackend::with_auto_start(runtime_dir));
    let cfg = sandbox_config_from_env(opts.allowed_roots, opts.read_only, opts.allow_verify);
    let service = SmgrepMcpService::new_with_toolset(backend, default_root, cfg, opts.toolset);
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
        "smgrep-mcp dropping unparsable JSON-RPC message: {}",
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

    #[test]
    fn cli_hybrid_surfaces_runtime_budget_and_omits_execute_reads() {
        let instr = build_runtime_instructions(McpToolset::CliHybrid, 9500);
        assert!(instr.contains("9.3 KB (~182 lines)"));
        assert!(!instr.contains("read-symbol"));
        assert!(!instr.contains("-m 4"));
        assert!(
            instr.contains("up to 4 English descriptions of the SAME target")
                && instr.contains("only when fixing a bug")
                && instr.contains("answer, do not search again")
                && instr.contains("`symbol file:name` prints it whole")
                && instr.contains("search once more with `--path`")
        );
        let cli_desc = build_cli_description(McpToolset::CliHybrid, 9500);
        assert!(cli_desc.contains("max 9.3 KB (~182 lines) total"));
        assert!(cli_desc.contains("read_file"));
        assert!(cli_desc.contains("symbol"));
        assert!(!cli_desc.contains("-m 4"));
        assert!(
            cli_desc.contains("up to 4 English angles of the SAME target")
                && cli_desc.contains("add `--path` when you know the folder")
        );
        assert!(!cli_desc.contains("repo-map"));
        assert!(!cli_desc.contains("`read <path>"));
        let only_desc = build_cli_description(McpToolset::CliOnly, 9500);
        assert!(!only_desc.contains("Use `execute`"));
        let only_instr = build_runtime_instructions(McpToolset::CliOnly, 9500);
        assert!(!only_instr.contains("-m 4"));
        assert!(
            only_instr.contains("up to 4 English descriptions of the SAME target")
                && only_instr.contains("only when fixing a bug")
                && only_instr.contains("answer, do not search again")
                && only_instr.contains("`symbol file:name` prints it whole")
                && only_instr.contains("search once more with `--path`")
        );
        let exec_desc = build_cli_hybrid_execute_description(9500);
        assert!(exec_desc.contains("max 9.3 KB (~182 lines)"));
        assert!(!exec_desc.contains("read("));
        assert!(!exec_desc.contains("ReadSym"));
        assert!(exec_desc.contains("declare const smg:{"));
    }

    /// A session opened in a subfolder must search by meaning with the index of the project, stay
    /// inside its folder and say so, instead of falling back to word matches in silence.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_session_in_a_subfolder_uses_the_index_of_the_project() {
        use smgrep_engine::daemon::{start_daemon, DaemonConfig, IndexRequest, ModelPool};
        use smgrep_engine::embedder::{Embedder, MockEmbedder};

        let runtime = tempfile::TempDir::new().unwrap();
        let project = tempfile::TempDir::new().unwrap();
        let root = project.path().canonicalize().unwrap();
        let web = root.join("apps").join("web");
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::create_dir_all(web.join("src")).unwrap();
        std::fs::create_dir_all(root.join("api")).unwrap();
        std::fs::write(
            web.join("src").join("retry.rs"),
            "pub fn retry_backoff(tries: u32) -> u32 {\n    tries * 2\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("api").join("retry.rs"),
            "pub fn retry_backoff_server(tries: u32) -> u32 {\n    tries * 3\n}\n",
        )
        .unwrap();

        let pool = ModelPool::with_factory(Arc::new(|model: &str| {
            Ok(Box::new(MockEmbedder::new(model, 768)) as Box<dyn Embedder>)
        }));
        let daemon = start_daemon(
            DaemonConfig {
                port: 0,
                runtime_dir: runtime.path().to_path_buf(),
                ..DaemonConfig::default()
            },
            Arc::new(pool),
        )
        .await
        .unwrap();
        let client = DaemonClient::from_info(&daemon.info);
        client
            .index(&IndexRequest {
                root: root.clone(),
                model: None,
                force: false,
                switch_model: false,
            })
            .await
            .unwrap();

        let run_in = |dir: &Path, allowed_roots: Vec<PathBuf>, command: &str| {
            let backend = Arc::new(DaemonSandboxBackend::with_client(client.clone()));
            let cfg = SandboxConfig {
                allowed_roots,
                ..SandboxConfig::default()
            };
            let command = command.to_string();
            let dir = dir.to_path_buf();
            async move {
                SandboxRunner::new(backend, dir, cfg)
                    .cli_direct(DirectCliOpts {
                        command,
                        root: None,
                    })
                    .await
            }
        };

        let run = |allowed_roots, command| run_in(&web, allowed_roots, command);

        let out = run(Vec::new(), "search \"retry backoff\"").await.unwrap();
        assert!(out.contains("./src/retry.rs:1"), "{out}");
        assert!(!out.contains("retry_backoff_server"), "{out}");
        assert!(out.ends_with("Searched only apps/web/.\n"), "{out}");
        assert!(!out.contains("No index here"), "{out}");

        // `--root` is only suggested to a session that may use it.
        let out = run(vec![root.clone()], "search \"retry backoff\"")
            .await
            .unwrap();
        assert!(out.contains("For the whole project: --root"), "{out}");

        let out = run(Vec::new(), "search \"retry backoff\" --path src -m 5")
            .await
            .unwrap();
        assert!(out.contains("src/retry.rs"), "{out}");
        assert!(!out.contains("apps/web/src"), "{out}");
        let err = run(Vec::new(), "search \"retry backoff\" --path ../../api -m 5").await;
        assert!(!format!("{err:?}").contains("tries * 3"), "{err:?}");

        // Without any index, the word matches say what they are. This is another project because
        // Windows cannot delete an index that the daemon has open.
        let no_index = tempfile::TempDir::new().unwrap();
        std::fs::copy(
            web.join("src").join("retry.rs"),
            no_index.path().join("retry.rs"),
        )
        .unwrap();
        for command in ["search \"retry backoff\"", "search \"retry backoff\" -m 5"] {
            let out = run_in(no_index.path(), Vec::new(), command).await.unwrap();
            assert!(out.starts_with("No index here"), "{command}: {out}");
            assert!(out.contains("retry_backoff"), "{command}: {out}");
        }

        client.shutdown().await.unwrap();
        daemon.join_handle.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn run_cli_direct_command_inlines_regex_and_handles_zero_hits_without_daemon() {
        let dir = std::env::temp_dir().join(format!("smgrep-cli-direct-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let rt_dir = dir.join("runtime");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(&rt_dir).unwrap();
        std::fs::write(
            dir.join("src/lib.rs"),
            "pub fn probe_cascade(x: i32) -> i32 {\n    x + 41\n}\n",
        )
        .unwrap();

        let hit_out = run_cli_direct_command(
            dir.clone(),
            rt_dir.clone(),
            false,
            "regex \"probe_cascade\" src/lib.rs -m 10".to_string(),
        )
        .await
        .unwrap();
        assert!(
            hit_out.contains("x + 41"),
            "expected cascade inline: {hit_out}"
        );

        let zero_out = run_cli_direct_command(
            dir.clone(),
            rt_dir.clone(),
            false,
            "regex \"missing_zz_token\" src/lib.rs".to_string(),
        )
        .await
        .unwrap();
        assert_eq!(
            zero_out.trim(),
            "(empty)",
            "expected clean empty 0-hit result when unindexed: {zero_out}"
        );
        assert!(
            !rt_dir.join("daemon.json").exists(),
            "should not boot daemon when unindexed"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
