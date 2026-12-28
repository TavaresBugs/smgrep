//! End-to-end tests for the stdio MCP server (`hybrid` 3-tool surface & `--toolset cli-hybrid`).

use rmcp::service::RunningService;
use rmcp::ServiceExt;
use serde_json::{json, Value};
use smgrep_engine::daemon::{
    start_daemon, DaemonClient, DaemonConfig, EmbedderFactory, IndexRequest, ModelPool,
    RunningDaemon,
};
use smgrep_engine::embedder::{Embedder, MockEmbedder};
use smgrep_mcp::{
    run_cli_direct_command_with_config, skill_sha256_hex, DaemonSandboxBackend, McpToolset,
    SmgrepMcpService, EMBEDDED_SKILL_MD, SKILL_RESOURCE_URI,
};
use smgrep_sandbox::{SandboxConfig, UNAUTHORIZED_ROOT_ERR};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream};
use tokio::task::JoinHandle;

fn mock_model_pool() -> Arc<ModelPool> {
    let emb_factory: EmbedderFactory = Arc::new(|model_id: &str| {
        Ok(Box::new(MockEmbedder::new(model_id, 64)) as Box<dyn Embedder>)
    });
    Arc::new(ModelPool::with_factory(emb_factory))
}

fn run_git(dir: &Path, args: &[&str]) {
    let out = Command::new("git")
        .current_dir(dir)
        .env("GIT_AUTHOR_NAME", "E2E Dev")
        .env("GIT_AUTHOR_EMAIL", "e2e@example.com")
        .env("GIT_COMMITTER_NAME", "E2E Dev")
        .env("GIT_COMMITTER_EMAIL", "e2e@example.com")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .args(args)
        .output()
        .expect("git must be available");
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

async fn send_rpc(writer: &mut DuplexStream, msg: &Value) {
    let line = format!("{}\n", serde_json::to_string(msg).unwrap());
    writer.write_all(line.as_bytes()).await.unwrap();
    writer.flush().await.unwrap();
}

async fn recv_rpc(reader: &mut BufReader<DuplexStream>) -> Value {
    let mut line = String::new();
    reader.read_line(&mut line).await.unwrap();
    serde_json::from_str(&line).expect("valid JSON-RPC payload from MCP server")
}

struct TestMcpHarness {
    _runtime: TempDir,
    ws: TempDir,
    daemon: RunningDaemon,
    client: DaemonClient,
    writer: DuplexStream,
    reader: BufReader<DuplexStream>,
    server_task: JoinHandle<()>,
}

impl TestMcpHarness {
    async fn start(toolset: McpToolset, with_weights: bool, init_git: bool) -> Self {
        Self::start_with_max_bytes(toolset, with_weights, init_git, None).await
    }

    async fn start_with_max_bytes(
        toolset: McpToolset,
        with_weights: bool,
        init_git: bool,
        max_output_bytes: Option<usize>,
    ) -> Self {
        let runtime = TempDir::new().unwrap();
        let ws = TempDir::new().unwrap();
        fs::create_dir_all(ws.path().join("src")).unwrap();
        if with_weights {
            fs::write(
                ws.path().join("src/auth.rs"),
                "/// Validate session token\npub fn validate_session_token(tok: &str) -> bool {\n    tok.len() >= 8\n}\n",
            )
            .unwrap();
            fs::write(
                ws.path().join("src/weights.ts"),
                "export const EDGE_WEIGHTS = {\n  winRate: 15,\n  profitFactor: 25,\n};\n\nexport const score = (v: number): number => v * EDGE_WEIGHTS.winRate;\n",
            )
            .unwrap();
            if init_git {
                run_git(ws.path(), &["init", "-b", "main"]);
                run_git(ws.path(), &["add", "."]);
                run_git(ws.path(), &["commit", "-m", "init cli-hybrid fixture"]);
            }
        } else {
            fs::write(
                ws.path().join("src/auth.rs"),
                "/// Validate session token and block path traversal\npub fn validate_session_token(tok: &str) -> bool { !tok.is_empty() }\n",
            )
            .unwrap();
            if init_git {
                run_git(ws.path(), &["init", "-b", "main"]);
                run_git(ws.path(), &["add", "src/auth.rs"]);
                run_git(
                    ws.path(),
                    &["commit", "-m", "feat: add session token validator"],
                );
                fs::write(
                    ws.path().join("src/auth.rs"),
                    "/// Validate session token and block path traversal\npub fn validate_session_token(tok: &str) -> bool { tok.len() >= 8 }\n",
                )
                .unwrap();
            }
        }

        let daemon = start_daemon(
            DaemonConfig {
                host: "127.0.0.1".into(),
                port: 0,
                auto_port_fallback: true,
                runtime_dir: runtime.path().to_path_buf(),
                debounce_ms: 80,
                daemon_idle_secs: 0,
                workspace_idle_secs: 0,
                idle_check_interval_ms: 500,
                lsp: Default::default(),
            },
            mock_model_pool(),
        )
        .await
        .unwrap();

        let client = DaemonClient::from_info(&daemon.info);
        client
            .index(&IndexRequest {
                root: ws.path().to_path_buf(),
                model: Some("embeddinggemma-2-q8-768".into()),
                force: false,
                switch_model: false,
            })
            .await
            .unwrap();

        let (client_to_server_tx, server_rx) = tokio::io::duplex(64 * 1024);
        let (server_tx, server_to_client_rx) = tokio::io::duplex(64 * 1024);

        let backend = Arc::new(DaemonSandboxBackend::with_client(client.clone()));
        let mut sandbox_cfg = SandboxConfig::default();
        if let Some(cap) = max_output_bytes {
            sandbox_cfg.max_output_bytes = cap;
        }
        let service = SmgrepMcpService::new_with_toolset(
            backend,
            ws.path().canonicalize().unwrap(),
            sandbox_cfg,
            toolset,
        );

        let server_task = tokio::spawn(async move {
            let running: RunningService<_, _> =
                service.serve((server_rx, server_tx)).await.unwrap();
            let _ = running.waiting().await;
        });

        Self {
            _runtime: runtime,
            ws,
            daemon,
            client,
            writer: client_to_server_tx,
            reader: BufReader::new(server_to_client_rx),
            server_task,
        }
    }

    async fn initialize(&mut self) -> Value {
        send_rpc(
            &mut self.writer,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": { "name": "test-client", "version": "0.1.0" }
                }
            }),
        )
        .await;
        let resp = recv_rpc(&mut self.reader).await;
        send_rpc(
            &mut self.writer,
            &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        )
        .await;
        resp
    }

    async fn request(&mut self, id: u64, method: &str, params: Value) -> Value {
        send_rpc(
            &mut self.writer,
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params
            }),
        )
        .await;
        recv_rpc(&mut self.reader).await
    }

    async fn call_tool(&mut self, id: u64, name: &str, arguments: Value) -> Value {
        self.request(
            id,
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        )
        .await
    }

    async fn shutdown(self) {
        drop(self.writer);
        let _ = self.server_task.await;
        self.client.shutdown().await.unwrap();
        self.daemon.join_handle.await.unwrap().unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_hybrid_initialize_schema_and_resources_e2e() {
    let mut mcp = TestMcpHarness::start(McpToolset::Hybrid, false, false).await;

    let init_resp = mcp.initialize().await;
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "smgrep");
    assert_eq!(
        init_resp["result"]["instructions"],
        smgrep_mcp::SERVER_INSTRUCTIONS
    );
    assert!(
        init_resp["result"]["capabilities"]["resources"].is_object(),
        "MCP resources capability must be enabled"
    );

    let list_resp = mcp.request(2, "tools/list", json!({})).await;
    let tools = list_resp["result"]["tools"].as_array().unwrap();
    assert_eq!(
        tools.len(),
        3,
        "default hybrid mode must expose 3 tools (`search`, `grep`, `execute`)"
    );
    let mut tool_names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    tool_names.sort();
    assert_eq!(tool_names, vec!["execute", "grep", "search"]);

    for t in tools {
        assert_eq!(
            t["_meta"]["anthropic/alwaysLoad"],
            json!(true),
            "tool {} must include anthropic/alwaysLoad meta",
            t["name"]
        );
    }
    let search_tool = tools.iter().find(|t| t["name"] == "search").unwrap();
    assert_eq!(search_tool["annotations"]["readOnlyHint"], json!(true));
    let grep_tool = tools.iter().find(|t| t["name"] == "grep").unwrap();
    assert_eq!(grep_tool["annotations"]["readOnlyHint"], json!(true));
    let exec_tool = tools.iter().find(|t| t["name"] == "execute").unwrap();
    assert_eq!(exec_tool["annotations"]["readOnlyHint"], json!(false));
    assert_eq!(
        exec_tool["description"],
        smgrep_mcp::EXECUTE_TOOL_DESCRIPTION
    );
    let desc_text = exec_tool["description"].as_str().unwrap();
    assert!(
        desc_text
            .contains("For plain search use `search` or `grep`; use this tool to chain steps."),
        "execute description missing routing sentence: {desc_text}"
    );
    assert!(desc_text.contains("type O={root?:string};"));
    assert!(desc_text.contains("outline(paths:string|string[],o?:O)"));
    assert!(desc_text.contains("read(p:string,target?:number|string"));
    assert!(desc_text.contains("def(p:string,sym:string,o?:O&{hover?:boolean})"));
    assert!(desc_text.contains("edit(p:string,target:string|{oldText:string;newText:string"));
    let tools_schema_bytes = serde_json::to_string(&list_resp["result"]).unwrap().len();
    assert!(
        tools_schema_bytes < 5000,
        "tools/list schema too large: {tools_schema_bytes} bytes ({list_resp})"
    );

    let res_list = mcp.request(3, "resources/list", json!({})).await;
    let resources = res_list["result"]["resources"].as_array().unwrap();
    assert_eq!(resources.len(), 1);
    assert_eq!(resources[0]["uri"], SKILL_RESOURCE_URI);
    assert_eq!(resources[0]["mimeType"], "text/markdown");
    assert_eq!(resources[0]["size"], EMBEDDED_SKILL_MD.len());
    let expected_sha = format!("sha256:{}", skill_sha256_hex());
    assert!(
        resources[0]["description"]
            .as_str()
            .unwrap()
            .contains(&expected_sha),
        "resource description must include SHA-256 digest"
    );

    let res_read = mcp
        .request(4, "resources/read", json!({ "uri": SKILL_RESOURCE_URI }))
        .await;
    let contents = res_read["result"]["contents"].as_array().unwrap();
    assert_eq!(contents.len(), 1);
    assert_eq!(contents[0]["uri"], SKILL_RESOURCE_URI);
    assert_eq!(contents[0]["mimeType"], "text/markdown");
    assert_eq!(contents[0]["text"], EMBEDDED_SKILL_MD);
    assert_eq!(contents[0]["_meta"]["digest"], expected_sha);

    mcp.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_hybrid_execute_and_declarative_search_grep_flows_e2e() {
    let mut mcp = TestMcpHarness::start(McpToolset::Hybrid, false, true).await;
    let _ = mcp.initialize().await;

    // 1. Chain smg.regex + smg.search + smg.outline in one execute script
    let call_resp = mcp
        .call_tool(
            5,
            "execute",
            json!({
                "code": "const [rx, hits, syms] = await Promise.all([smg.regex('validate_session_token'), smg.search('validate_session_token'), smg.outline('src/auth.rs')]); return { rx, hits, syms };"
            }),
        )
        .await;
    assert_ne!(call_resp["result"]["isError"], json!(true));
    let text = call_resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        text.contains("## rx (1)\n./src/auth.rs:")
            && text.contains("[function validate_session_token]")
            && text.contains("```rs\n2 |")
    );
    assert!(
        text.contains("## hits (1)\n./src/auth.rs:")
            && text.contains("[validate_session_token]")
            && text.contains("%)")
    );
    assert!(text.contains(
        "## syms (1)\nsrc/auth.rs (1 symbol)\n```rs\n2-2 | pub fn validate_session_token"
    ));
    assert!(!text.contains("## logs"));

    // 2. Chain smg.diff + smg.recent + smg.outline
    let git_call_resp = mcp
        .call_tool(
            6,
            "execute",
            json!({
                "code": "const [diff, recent, outline] = await Promise.all([smg.diff(), smg.recent({ limit: 5 }), smg.outline('src/auth.rs')]); return { diff, recent, outline };"
            }),
        )
        .await;
    assert_ne!(git_call_resp["result"]["isError"], json!(true));
    let git_text = git_call_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        git_text.contains("## diff\nbranch=main | 1 changed\n```text\nM  src/auth.rs (+1/-1)"),
        "unexpected smg.diff rendering: {git_text}"
    );
    assert!(
        git_text.contains("## recent (1)")
            && git_text.contains("E2E Dev | feat: add session token validator"),
        "unexpected smg.recent rendering: {git_text}"
    );
    assert!(git_text.contains(
        "## outline (1)\nsrc/auth.rs (1 symbol)\n```rs\n2-2 | pub fn validate_session_token"
    ));

    // 3. smg.lookup declaration enrichment
    let lookup_resp = mcp
        .call_tool(
            7,
            "execute",
            json!({ "code": "return await smg.lookup('validate_session_token', { limit: 2 });" }),
        )
        .await;
    assert_ne!(lookup_resp["result"]["isError"], json!(true));
    let lookup_txt = lookup_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        lookup_txt.contains("src/auth.rs:")
            && lookup_txt.contains("validate_session_token")
            && lookup_txt.contains("2 | pub fn validate_session_token"),
        "unexpected smg.lookup output: {lookup_txt}"
    );

    // 4. Declarative search (hybrid content + lex) and declarative grep (fixed, glob listing, context)
    let decl_search = mcp
        .call_tool(
            8,
            "search",
            json!({ "query": "validate_session_token", "content": true, "limit": 2 }),
        )
        .await;
    assert_ne!(decl_search["result"]["isError"], json!(true));
    let decl_search_txt = decl_search["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        decl_search_txt.contains("src/auth.rs:")
            && decl_search_txt.contains("2 | pub fn validate_session_token"),
        "unexpected declarative search output: {decl_search_txt}"
    );

    let decl_grep = mcp
        .call_tool(
            9,
            "grep",
            json!({ "pattern": "validate_session_token", "fixed": true }),
        )
        .await;
    assert_ne!(decl_grep["result"]["isError"], json!(true));
    let decl_grep_txt = decl_grep["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        decl_grep_txt.contains("./src/auth.rs:2-2 (1L) [function validate_session_token]")
            && decl_grep_txt.contains("2 | pub fn validate_session_token"),
        "unexpected declarative grep output: {decl_grep_txt}"
    );

    let lex_search = mcp
        .call_tool(
            10,
            "search",
            json!({ "query": "validate_session_token", "mode": "lex", "limit": 2 }),
        )
        .await;
    assert_ne!(lex_search["result"]["isError"], json!(true));
    let lex_txt = lex_search["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        lex_txt.contains("src/auth.rs:") && lex_txt.contains("validate_session_token"),
        "unexpected declarative lex search output: {lex_txt}"
    );

    let grep_files_resp = mcp.call_tool(11, "grep", json!({ "glob": "*.rs" })).await;
    let grep_files_txt = grep_files_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        grep_files_txt.contains("src/auth.rs"),
        "grep without pattern should list filtered files: {grep_files_txt}"
    );

    let grep_ctx_resp = mcp
        .call_tool(
            12,
            "grep",
            json!({ "pattern": "validate_session_token", "context": 1 }),
        )
        .await;
    let grep_ctx_txt = grep_ctx_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        grep_ctx_txt.contains("1 | /// Validate session token")
            && grep_ctx_txt.contains("2 | pub fn validate_session_token"),
        "grep with context=1 should render context line cleanly: {grep_ctx_txt}"
    );

    // 5. execute smart read/outline batch + explicit allowed root override
    let ws_root_str = mcp
        .ws
        .path()
        .canonicalize()
        .unwrap()
        .to_string_lossy()
        .to_string();
    let exec_root_resp = mcp
        .call_tool(
            13,
            "execute",
            json!({ "code": "return await smg.outline('src/auth.rs');", "root": ws_root_str }),
        )
        .await;
    assert_ne!(exec_root_resp["result"]["isError"], json!(true));
    assert!(exec_root_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("pub fn validate_session_token"));

    let boosted_exec = mcp
        .call_tool(
            14,
            "execute",
            json!({
                "code": "const [fileHead, bySym, batchOut] = await Promise.all([smg.read('src/auth.rs'), smg.read('src/auth.rs', 'validate_session_token'), smg.outline(['src/auth.rs'])]); return { fileHead, bySym, batchOut };"
            }),
        )
        .await;
    assert_ne!(boosted_exec["result"]["isError"], json!(true));
    let boosted_txt = boosted_exec["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(boosted_txt.contains("## fileHead\nsrc/auth.rs:1-2"));
    assert!(boosted_txt.contains("## bySym\nsrc/auth.rs:2-2 [function validate_session_token]"));
    assert!(boosted_txt.contains("## batchOut (1)\nsrc/auth.rs (1 symbol)"));

    mcp.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_hybrid_rejects_unauthorized_roots_e2e() {
    let mut mcp = TestMcpHarness::start(McpToolset::Hybrid, false, false).await;
    let _ = mcp.initialize().await;

    for (id, name, args) in [
        (2, "search", json!({ "query": "passwd", "root": "/etc" })),
        (3, "grep", json!({ "pattern": "root:", "root": "/etc" })),
        (4, "execute", json!({ "code": "return 1;", "root": "/etc" })),
    ] {
        let err_resp = mcp.call_tool(id, name, args).await;
        assert_eq!(err_resp["id"], id);
        assert_eq!(err_resp["result"]["isError"], json!(true));
        let err_txt = err_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            err_txt.contains(UNAUTHORIZED_ROOT_ERR),
            "{name} should reject unauthorized root /etc, got: {err_txt}"
        );
    }

    mcp.shutdown().await;
}

#[test]
fn capabilities_markdown_matches_runtime_tools_list_smg_surface() {
    let caps = include_str!("../../../docs/CAPABILITIES.md");
    let skill = include_str!("../../../skills/smgrep/SKILL.md");
    let mirror = include_str!("../../../configs/antigravity.skill.md");
    assert_eq!(
        skill, mirror,
        "skills/smgrep/SKILL.md and configs/antigravity.skill.md must remain identical"
    );
    assert!(
        skill.lines().count() <= 200,
        "SKILL.md should stay concise (<= 200 lines, got {})",
        skill.lines().count()
    );
    let desc = smgrep_mcp::EXECUTE_TOOL_DESCRIPTION;

    let start = desc
        .find("declare const smg:{")
        .expect("smg declaration missing");
    let before = &desc[..start];
    assert!(
        before.contains("read(lines)<=150L")
            && before.contains("read(sym)=full")
            && before.contains("limit=25")
            && before.contains("outline/diag<=25 paths"),
        "EXECUTE_TOOL_DESCRIPTION must document limits before declare const smg:{{, got: {before}"
    );
    let cli_dts = smgrep_mcp::CLI_HYBRID_EXECUTE_DTS;
    let cli_start = cli_dts
        .find("declare const smg:{")
        .expect("cli-hybrid smg declaration missing");
    assert!(
        cli_dts[..cli_start].contains("limit=25")
            && cli_dts[..cli_start].contains("diag<=25 paths"),
        "CLI_HYBRID_EXECUTE_DTS must document limits before declare const smg:{{"
    );
    let block = &desc[start..];
    let mut declared = Vec::new();
    for line in block.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.starts_with("/**") || trimmed.starts_with("};") || trimmed.is_empty() {
            continue;
        }
        if let Some((name, _)) = trimmed.split_once('(') {
            let clean = name.trim();
            if !clean.is_empty() && clean.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                declared.push(clean.to_string());
            }
        }
    }

    assert_eq!(
        declared.len(),
        9,
        "Expected exact 9 boosted smg.* methods in EXECUTE_TOOL_DESCRIPTION, got: {declared:?}"
    );
    let mut sorted = declared.clone();
    sorted.sort();
    assert_eq!(
        sorted,
        vec!["def", "diag", "edit", "outline", "read", "refs", "rename", "repoMap", "status"]
    );
    for method in &declared {
        let needle = format!("`smg.{method}`");
        assert!(
            caps.contains(&needle),
            "Method {needle} exposed in MCP tools/list is missing from CAPABILITIES.md"
        );
        let skill_needle = format!("smg.{method}");
        assert!(
            skill.contains(&skill_needle),
            "Method {skill_needle} exposed in MCP tools/list is missing from skills/smgrep/SKILL.md"
        );
    }

    // Verify cli-hybrid 5-method parity across DTS, sandbox allowlist, and CAPABILITIES.md.
    let cli_block = &cli_dts[cli_start..];
    let mut cli_declared = Vec::new();
    for line in cli_block.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.starts_with("};") {
            break;
        }
        if trimmed.starts_with("/**") || trimmed.is_empty() {
            continue;
        }
        if let Some((name, _)) = trimmed.split_once('(') {
            let clean = name.trim();
            if !clean.is_empty() && clean.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                cli_declared.push(clean.to_string());
            }
        }
    }
    cli_declared.sort();
    assert_eq!(
        cli_declared,
        vec!["def", "diag", "edit", "refs", "rename"],
        "Expected exact 5 smg.* methods in CLI_HYBRID_EXECUTE_DTS"
    );

    let mut allowed = smgrep_sandbox::CLI_HYBRID_ALLOWED_METHODS.to_vec();
    allowed.sort();
    assert_eq!(
        allowed,
        vec!["def", "diag", "edit", "patch", "refs", "rename"],
        "Expected exact 5 LSP/edit methods + internal patch in CLI_HYBRID_ALLOWED_METHODS"
    );

    let cli_hybrid_bullet = caps
        .lines()
        .find(|line| line.trim_start().starts_with("- ") && line.contains("--toolset cli-hybrid"))
        .expect("missing --toolset cli-hybrid bullet in docs/CAPABILITIES.md");
    let (exposed_part, _blocked_part) = cli_hybrid_bullet
        .split_once("blocking")
        .expect("--toolset cli-hybrid bullet must separate exposed and blocking sections");
    for method in ["smg.refs", "smg.def", "smg.diag", "smg.rename", "smg.edit"] {
        assert!(
            exposed_part.contains(method),
            "exposed cli-hybrid bullet missing {method}: {exposed_part}"
        );
    }
    for blocked in ["smg.repoMap", "smg.outline", "smg.read", "smg.status"] {
        assert!(
            !exposed_part.contains(blocked),
            "exposed cli-hybrid bullet must not list {blocked}: {exposed_part}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_cli_hybrid_toolset_e2e_batch_locator_and_guards() {
    let mut mcp = TestMcpHarness::start(McpToolset::CliHybrid, true, true).await;

    let init_resp = mcp.initialize().await;
    assert_eq!(
        init_resp["result"]["instructions"],
        smgrep_mcp::SERVER_INSTRUCTIONS_CLI_HYBRID
    );

    let list_resp = mcp.request(2, "tools/list", json!({})).await;
    let tools = list_resp["result"]["tools"].as_array().unwrap();
    let mut names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    names.sort();
    assert_eq!(names, vec!["cli", "execute"]);
    let cli_tool = tools.iter().find(|t| t["name"] == "cli").unwrap();
    assert_eq!(cli_tool["annotations"]["readOnlyHint"], json!(true));
    assert_eq!(cli_tool["_meta"]["anthropic/alwaysLoad"], json!(true));
    let exec_tool = tools.iter().find(|t| t["name"] == "execute").unwrap();
    let cli_desc = cli_tool["description"].as_str().unwrap();
    let exec_desc = exec_tool["description"].as_str().unwrap();
    assert!(!cli_desc.contains("read-symbol") && !cli_desc.contains("`read <path>"));
    assert!(!exec_desc.contains("read(") && !exec_desc.contains("ReadSym"));
    let schema_bytes = serde_json::to_string(&list_resp["result"]).unwrap().len();
    assert!(
        schema_bytes <= 3600,
        "cli-hybrid tools/list schema unexpectedly large: {schema_bytes}"
    );

    // 1. Batched cli discovery with cascade auto-inline
    let batch_resp = mcp
        .call_tool(
            3,
            "cli",
            json!({
                "command": "search \"session token\" --snippet 2 -m 3 && regex \"validate_session_token|EDGE_WEIGHTS\" -m 10 && outline src/weights.ts"
            }),
        )
        .await;
    assert_ne!(batch_resp["result"]["isError"], json!(true));
    let batch_txt = batch_resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(batch_txt.contains("[1/3]"));
    assert!(batch_txt.contains("[2/3]"));
    assert!(batch_txt.contains(":2-4 (3L) [function validate_session_token]"));
    assert!(
        batch_txt.contains("profitFactor: 25"),
        "expected cascade auto-inline in regex output: {batch_txt}"
    );
    assert!(batch_txt.contains("[3/3]"));
    assert!(batch_txt.contains("EDGE_WEIGHTS"));

    // 2. Preserve valid sections in `&&` batches when a sibling misses a directory
    let partial_resp = mcp
        .call_tool(
            4,
            "cli",
            json!({ "command": "files src && files missing_pkg" }),
        )
        .await;
    assert_ne!(partial_resp["result"]["isError"], json!(true));
    let partial_txt = partial_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(partial_txt.contains("[1/2]") && partial_txt.contains("src/auth.rs"));
    assert!(
        partial_txt.contains("[2/2]")
            && partial_txt.contains("[error] File not found: missing_pkg.")
    );

    // 3. 0-hit regex returns semantic/BM25 fallback hints from the warm daemon
    let fallback_resp = mcp
        .call_tool(
            5,
            "cli",
            json!({ "command": "regex \"validate_session_token_missing\" -m 5" }),
        )
        .await;
    assert_ne!(fallback_resp["result"]["isError"], json!(true));
    let fallback_txt = fallback_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        fallback_txt.contains("0 exact matches for `validate_session_token_missing`")
            && fallback_txt.contains("src/auth.rs"),
        "expected semantic/BM25 fallback hint on 0-hit regex, got: {fallback_txt}"
    );

    // 4. Reject shell pipes, write commands, standalone read commands, and unauthorized roots
    for (id, bad_cmd, expected) in [
        (6, "search token | head", "without shell pipes"),
        (7, "rename src/auth.rs a b", "execute"),
        (8, "search passwd --root /etc", UNAUTHORIZED_ROOT_ERR),
        (
            9,
            "search token && search passwd --root /etc",
            UNAUTHORIZED_ROOT_ERR,
        ),
        (10, "read src/auth.rs 1 10", "host `read_file`"),
        (
            11,
            "read-symbol src/weights.ts EDGE_WEIGHTS",
            "Use `symbol path:sym1,sym2`",
        ),
        (12, "repo-map", "not exposed in `cli`"),
        (13, "diff", "not exposed in `cli`"),
        (14, "recent", "not exposed in `cli`"),
    ] {
        let err_resp = mcp
            .call_tool(id, "cli", json!({ "command": bad_cmd }))
            .await;
        assert_eq!(err_resp["result"]["isError"], json!(true));
        let txt = err_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(txt.contains(expected), "cmd={bad_cmd}, got={txt}");
    }

    // 5. QuickJS execute under cli-hybrid blocks read/outline/repoMap/status and allows literal smg.edit (internal "patch").
    for (id, blocked_code) in [
        (15, "return await smg.read('src/auth.rs', 1, 5);"),
        (
            16,
            "return await smg.read('src/auth.rs', 'validate_session_token');",
        ),
        (17, "return await smg.outline('src/auth.rs');"),
        (18, "return await smg.repoMap();"),
        (19, "return await smg.status();"),
    ] {
        let err_resp = mcp
            .call_tool(id, "execute", json!({ "code": blocked_code }))
            .await;
        assert_eq!(
            err_resp["result"]["isError"],
            json!(true),
            "expected error for {blocked_code}"
        );
        let txt = err_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            txt.contains("not allowed"),
            "code={blocked_code}, got={txt}"
        );
    }

    let edit_resp = mcp
        .call_tool(
            20,
            "execute",
            json!({
                "code": "return await smg.edit('src/auth.rs', { oldText: 'tok.len() >= 8', newText: 'tok.len() >= 12' });"
            }),
        )
        .await;
    assert_ne!(
        edit_resp["result"]["isError"],
        json!(true),
        "literal smg.edit must succeed under cli-hybrid: {edit_resp}"
    );
    let updated_auth = fs::read_to_string(mcp.ws.path().join("src/auth.rs")).unwrap();
    assert!(
        updated_auth.contains("tok.len() >= 12"),
        "expected literal smg.edit to persist on disk, got: {updated_auth}"
    );

    mcp.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_cli_matches_shell_cli_direct_byte_for_byte_e2e() {
    const CAP_MATCH: usize = 9500;
    const CAP_TIGHT: usize = 1200;
    let batch = "search \"session token\" --snippet 2 -m 3 && regex \"validate_session_token|EDGE_WEIGHTS\" -m 10 && regex \"validate_session_token_missing\" -m 5 && outline src/weights.ts";

    let mut mcp =
        TestMcpHarness::start_with_max_bytes(McpToolset::CliHybrid, true, true, Some(CAP_MATCH))
            .await;
    let _ = mcp.initialize().await;

    let mcp_resp = mcp.call_tool(2, "cli", json!({ "command": batch })).await;
    assert_ne!(mcp_resp["result"]["isError"], json!(true));
    let mcp_out = mcp_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();

    let shell_cfg = SandboxConfig {
        max_output_bytes: CAP_MATCH,
        read_only: true,
        ..SandboxConfig::default()
    };
    let shell_out = run_cli_direct_command_with_config(
        mcp.ws.path().to_path_buf(),
        mcp._runtime.path().to_path_buf(),
        false,
        shell_cfg,
        batch.to_string(),
    )
    .await
    .unwrap();

    assert_eq!(
        shell_out, mcp_out,
        "shell `smgrep cli` and MCP `cli` diverged at {CAP_MATCH} B cap"
    );
    assert!(shell_out.contains("[1/4]") && shell_out.contains("src/auth.rs"));
    assert!(shell_out.contains("[2/4]") && shell_out.contains("profitFactor: 25"));
    assert!(
        shell_out.contains("[3/4]")
            && shell_out.contains("0 exact matches for `validate_session_token_missing`")
    );
    assert!(shell_out.contains("[4/4]") && shell_out.contains("EDGE_WEIGHTS"));
    mcp.shutdown().await;

    // Verify identical water-fill budgeting / truncation under a tight output cap.
    let mut mcp_tight =
        TestMcpHarness::start_with_max_bytes(McpToolset::CliHybrid, true, true, Some(CAP_TIGHT))
            .await;
    let _ = mcp_tight.initialize().await;
    let mcp_tight_resp = mcp_tight
        .call_tool(2, "cli", json!({ "command": batch }))
        .await;
    assert_ne!(mcp_tight_resp["result"]["isError"], json!(true));
    let mcp_tight_out = mcp_tight_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();
    let shell_tight_out = run_cli_direct_command_with_config(
        mcp_tight.ws.path().to_path_buf(),
        mcp_tight._runtime.path().to_path_buf(),
        false,
        SandboxConfig {
            max_output_bytes: CAP_TIGHT,
            read_only: true,
            ..SandboxConfig::default()
        },
        batch.to_string(),
    )
    .await
    .unwrap();

    assert_eq!(
        shell_tight_out, mcp_tight_out,
        "shell `smgrep cli` and MCP `cli` diverged under tight cap {CAP_TIGHT} B"
    );
    assert!(
        shell_tight_out.len() < shell_out.len(),
        "expected tight cap {CAP_TIGHT} B to truncate output below {len}",
        len = shell_out.len()
    );
    mcp_tight.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_cli_only_toolset_exposes_one_tool_with_symbol_and_files_only_e2e() {
    let mut mcp =
        TestMcpHarness::start_with_max_bytes(McpToolset::CliOnly, true, true, Some(9500)).await;

    let init_resp = mcp.initialize().await;
    assert!(init_resp["result"]["instructions"]
        .as_str()
        .unwrap()
        .contains("one warm-daemon tool (`cli`)"));

    let list_resp = mcp.request(2, "tools/list", json!({})).await;
    let tools = list_resp["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names, vec!["cli"]);

    let resp = mcp
        .call_tool(
            3,
            "cli",
            json!({
                "command": "search -o \"session token\" && symbol src/auth.rs:validate_session_token src/weights.ts:EDGE_WEIGHTS,score"
            }),
        )
        .await;
    assert_ne!(resp["result"]["isError"], json!(true));
    let txt = resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(txt.contains("[1/2]") && txt.contains("src/auth.rs"));
    assert!(txt.contains("[2/2]"));
    assert!(txt.contains("tok.len() >= 8"));
    assert!(txt.contains("profitFactor: 25"));
    assert!(txt.contains("v * EDGE_WEIGHTS.winRate"));

    let err_resp = mcp
        .call_tool(4, "cli", json!({ "command": "repo-map" }))
        .await;
    assert_eq!(err_resp["result"]["isError"], json!(true));

    mcp.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_cli_search_matches_brief_byte_for_byte_and_keeps_flagged_modes_e2e() {
    use smgrep_core::SearchOptions;
    use smgrep_engine::brief::{execute_brief_search, BriefRenderOptions};

    let mut mcp =
        TestMcpHarness::start_with_max_bytes(McpToolset::CliHybrid, true, true, Some(24_576)).await;
    let _ = mcp.initialize().await;

    let ws_root = mcp.ws.path().to_path_buf();
    let mcp_single = mcp
        .call_tool(2, "cli", json!({ "command": "search \"session token\"" }))
        .await;
    assert_ne!(mcp_single["result"]["isError"], json!(true));
    let mcp_single_txt = mcp_single["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();

    let direct_single = execute_brief_search(
        &ws_root,
        &["session token".to_string()],
        &SearchOptions::default(),
        BriefRenderOptions::default(),
        |text, sem_opts, hyb_opts| {
            let client = mcp.client.clone();
            let root = ws_root.clone();
            async move { client.search_pair(&root, &text, sem_opts, hyb_opts).await }
        },
    )
    .await
    .unwrap();
    assert_eq!(mcp_single_txt, direct_single);
    assert!(mcp_single_txt.contains("Check: ranking is a guess."));
    assert!(!mcp_single_txt.contains("```"));

    let mcp_multi = mcp
        .call_tool(
            3,
            "cli",
            json!({ "command": "search \"session token\" \"edge weights\"" }),
        )
        .await;
    assert_ne!(mcp_multi["result"]["isError"], json!(true));
    let mcp_multi_txt = mcp_multi["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();

    let direct_multi = execute_brief_search(
        &ws_root,
        &["session token".to_string(), "edge weights".to_string()],
        &SearchOptions::default(),
        BriefRenderOptions::default(),
        |text, sem_opts, hyb_opts| {
            let client = mcp.client.clone();
            let root = ws_root.clone();
            async move { client.search_pair(&root, &text, sem_opts, hyb_opts).await }
        },
    )
    .await
    .unwrap();
    assert_eq!(mcp_multi_txt, direct_multi);

    // Flagged modes keep the legacy fenced/direct output path.
    let files_only_resp = mcp
        .call_tool(
            4,
            "cli",
            json!({ "command": "search \"session token\" -o" }),
        )
        .await;
    assert_ne!(files_only_resp["result"]["isError"], json!(true));
    let files_only_txt = files_only_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(files_only_txt.contains("src/auth.rs"));
    assert!(!files_only_txt.contains("Check: ranking is a guess."));

    let snip_resp = mcp
        .call_tool(
            5,
            "cli",
            json!({ "command": "search \"session token\" --snippet 2 -m 3" }),
        )
        .await;
    assert_ne!(snip_resp["result"]["isError"], json!(true));
    let snip_txt = snip_resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(snip_txt.contains("```"));
    assert!(!snip_txt.contains("Check: ranking is a guess."));

    mcp.shutdown().await;

    // Oversized workspace strictly respects the 9500-byte cap.
    let mut mcp_9500 =
        TestMcpHarness::start_with_max_bytes(McpToolset::CliHybrid, true, true, Some(9_500)).await;
    let _ = mcp_9500.initialize().await;
    for idx in 0..5 {
        let mut lines = vec![format!("pub fn big_worker_{idx}() {{")];
        for ln in 1..=90 {
            lines.push(format!(
                "    let x_{ln:02} = \"session token payload {idx}_{ln:02} {}\";",
                "z".repeat(48)
            ));
        }
        lines.push("}".into());
        fs::write(
            mcp_9500.ws.path().join(format!("src/big_{idx}.rs")),
            lines.join("\n"),
        )
        .unwrap();
    }
    let _ = mcp_9500
        .client
        .index(&IndexRequest {
            root: mcp_9500.ws.path().to_path_buf(),
            model: Some("embeddinggemma-2-q8-768".into()),
            force: true,
            switch_model: false,
        })
        .await
        .unwrap();

    let cap_resp = mcp_9500
        .call_tool(
            2,
            "cli",
            json!({ "command": "search \"session token payload\"" }),
        )
        .await;
    assert_ne!(cap_resp["result"]["isError"], json!(true));
    let cap_txt = cap_resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        cap_txt.len() <= 9_500,
        "expected <= 9500 bytes, got {}",
        cap_txt.len()
    );
    assert!(!cap_txt.contains("```"));
    mcp_9500.shutdown().await;
}
