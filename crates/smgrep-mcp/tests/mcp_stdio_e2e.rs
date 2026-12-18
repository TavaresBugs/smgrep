//! Real E2E test for the stdio MCP server (JSON-RPC):
//! 1. initialize -> notifications/initialized
//! 2. tools/list (exactly 3 tools: `search`, `grep`, `execute`, compact schema <= 6000 bytes)
//! 3. resources/list (contains `skill://smgrep/SKILL.md` with mimeType, size, and sha256)
//! 4. resources/read (returns exact embedded skill contents + valid SHA-256 digest)
//! 5. tools/call chaining `smg.regex` + `smg.search` + `smg.outline`
//! 6. tools/call chaining `smg.diff()` + `smg.recent()` + `smg.outline()` in one script
//! 7. tools/call exercising `smg.lookup` + declarative `search` (`hybrid`/`lex`), `grep`, and root guardrails.

use rmcp::ServiceExt;
use serde_json::{json, Value};
use smgrep_engine::daemon::{
    start_daemon, DaemonClient, DaemonConfig, EmbedderFactory, IndexRequest, ModelPool,
    RerankerFactory,
};
use smgrep_engine::embedder::{Embedder, MockEmbedder};
use smgrep_engine::reranker::{MockReranker, Reranker};
use smgrep_mcp::{
    skill_sha256_hex, DaemonSandboxBackend, SmgrepMcpService, EMBEDDED_SKILL_MD, SKILL_RESOURCE_URI,
};
use smgrep_sandbox::{SandboxConfig, UNAUTHORIZED_ROOT_ERR};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

fn mock_model_pool() -> Arc<ModelPool> {
    let emb_factory: EmbedderFactory = Arc::new(|model_id: &str| {
        Ok(Box::new(MockEmbedder::new(model_id, 64)) as Box<dyn Embedder>)
    });
    let rerank_factory: RerankerFactory =
        Arc::new(|| Ok(Box::new(MockReranker) as Box<dyn Reranker>));
    Arc::new(ModelPool::with_factories(emb_factory, rerank_factory))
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_stdio_jsonrpc_e2e_initialize_list_resources_and_execute() {
    let runtime = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    fs::create_dir_all(ws.path().join("src")).unwrap();
    fs::write(
        ws.path().join("src/auth.rs"),
        "/// Validate session token and block path traversal\npub fn validate_session_token(tok: &str) -> bool { !tok.is_empty() }\n",
    )
    .unwrap();

    // Initialize real Git repo in test workspace + 1 commit + 1 local modification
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

    // 1. Start multi-repo daemon on an ephemeral port + index workspace
    let daemon = start_daemon(
        DaemonConfig {
            host: "127.0.0.1".into(),
            port: 0,
            auto_port_fallback: true,
            runtime_dir: runtime.path().to_path_buf(),
            debounce_ms: 80,
            daemon_idle_secs: 0,
            reranker_idle_secs: 0,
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
            model: Some("mxbai-xsmall".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();

    // 2. Subir servidor MCP rmcp sobre par duplex (simulando stdio JSON-RPC linha a linha)
    let (client_to_server_tx, server_rx) = tokio::io::duplex(64 * 1024);
    let (server_tx, server_to_client_rx) = tokio::io::duplex(64 * 1024);

    let backend = Arc::new(DaemonSandboxBackend::with_client(client.clone()));
    let service = SmgrepMcpService::new(
        backend,
        ws.path().canonicalize().unwrap(),
        SandboxConfig::default(),
    );

    let server_task = tokio::spawn(async move {
        let running = service.serve((server_rx, server_tx)).await.unwrap();
        let _ = running.waiting().await;
    });

    let mut writer = client_to_server_tx;
    let mut reader = BufReader::new(server_to_client_rx);

    async fn send_rpc(writer: &mut tokio::io::DuplexStream, msg: &Value) {
        let line = format!("{}\n", serde_json::to_string(msg).unwrap());
        writer.write_all(line.as_bytes()).await.unwrap();
        writer.flush().await.unwrap();
    }

    async fn recv_rpc(reader: &mut BufReader<tokio::io::DuplexStream>) -> Value {
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        serde_json::from_str(&line).expect("JSON-RPC válido do servidor MCP")
    }

    // 3. Handshake initialize
    send_rpc(
        &mut writer,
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
    let init_resp = recv_rpc(&mut reader).await;
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "smgrep");
    assert_eq!(
        init_resp["result"]["instructions"],
        smgrep_mcp::SERVER_INSTRUCTIONS
    );
    assert!(
        init_resp["result"]["capabilities"]["resources"].is_object(),
        "Capacidade resources deve estar habilitada no MCP"
    );

    send_rpc(
        &mut writer,
        &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
    )
    .await;

    // 4. tools/list -> 3 tools (`search`, `grep`, `execute`) within lean schema budget
    send_rpc(
        &mut writer,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
    )
    .await;
    let list_resp = recv_rpc(&mut reader).await;
    let tools = list_resp["result"]["tools"].as_array().unwrap();
    assert_eq!(
        tools.len(),
        3,
        "MCP deve expor exatamente 3 tools (`search`, `grep`, `execute`)"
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
    assert!(desc_text.contains("type O={root?:string};"));
    assert!(desc_text.contains("outline(paths:string|string[],o?:O)"));
    assert!(desc_text.contains("read(p:string,target?:number|string"));
    assert!(desc_text.contains("def(p:string,sym:string,o?:O&{hover?:boolean})"));
    assert!(desc_text.contains("edit(p:string,target:string|{oldText:string;newText:string"));
    let tools_schema_bytes = serde_json::to_string(&list_resp["result"]).unwrap().len();
    assert!(
        tools_schema_bytes <= 5000,
        "tools/list schema too large: {tools_schema_bytes} bytes ({list_resp})"
    );

    // 4b. resources/list -> contains skill://smgrep/SKILL.md with sha256 and size
    send_rpc(
        &mut writer,
        &json!({ "jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": {} }),
    )
    .await;
    let res_list = recv_rpc(&mut reader).await;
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
        "Resource description must include SHA-256 digest"
    );

    // 4c. resources/read -> returns exact skill text + SHA-256 digest in _meta
    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "resources/read",
            "params": { "uri": SKILL_RESOURCE_URI }
        }),
    )
    .await;
    let res_read = recv_rpc(&mut reader).await;
    let contents = res_read["result"]["contents"].as_array().unwrap();
    assert_eq!(contents.len(), 1);
    assert_eq!(contents[0]["uri"], SKILL_RESOURCE_URI);
    assert_eq!(contents[0]["mimeType"], "text/markdown");
    assert_eq!(contents[0]["text"], EMBEDDED_SKILL_MD);
    assert_eq!(contents[0]["_meta"]["digest"], expected_sha);

    // 5. tools/call executing Promise.all([smg.regex, smg.search, smg.outline])
    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "execute",
                "arguments": {
                    "code": "const [rx, hits, syms] = await Promise.all([smg.regex('validate_session_token'), smg.search('validate_session_token'), smg.outline('src/auth.rs')]); return { rx, hits, syms };"
                }
            }
        }),
    )
    .await;
    let call_resp = recv_rpc(&mut reader).await;
    assert_eq!(call_resp["id"], 5);
    assert_ne!(call_resp["result"]["isError"], json!(true));
    let text = call_resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("## rx (1)\nsrc/auth.rs (1 match)\n```rs\n2 |"));
    assert!(
        text.contains("## hits (1)\n./src/auth.rs:")
            && text.contains("[validate_session_token]")
            && text.contains("% match)")
    );
    assert!(text.contains(
        "## syms (1)\nsrc/auth.rs (1 symbol)\n```rs\n2-2 | pub fn validate_session_token"
    ));
    assert!(!text.contains("## logs"));

    // 6. tools/call chaining smg.diff() + smg.recent() + smg.outline() in a single script
    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "execute",
                "arguments": {
                    "code": "const [diff, recent, outline] = await Promise.all([smg.diff(), smg.recent({ limit: 5 }), smg.outline('src/auth.rs')]); return { diff, recent, outline };"
                }
            }
        }),
    )
    .await;
    let git_call_resp = recv_rpc(&mut reader).await;
    assert_eq!(git_call_resp["id"], 6);
    assert_ne!(git_call_resp["result"]["isError"], json!(true));
    let git_text = git_call_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        git_text.contains("## diff\nbranch=main | 1 changed\n```text\nM  src/auth.rs (+1/-1)"),
        "Unexpected smg.diff rendering: {git_text}"
    );
    assert!(
        git_text.contains("## recent (1)")
            && git_text.contains("E2E Dev | feat: add session token validator"),
        "Unexpected smg.recent rendering: {git_text}"
    );
    assert!(git_text.contains(
        "## outline (1)\nsrc/auth.rs (1 symbol)\n```rs\n2-2 | pub fn validate_session_token"
    ));

    // 7. tools/call exercising smg.lookup (semantic + declaration enrichment + numbered content)
    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "execute",
                "arguments": {
                    "code": "return await smg.lookup('validate_session_token', { limit: 2 });"
                }
            }
        }),
    )
    .await;
    let lookup_resp = recv_rpc(&mut reader).await;
    assert_eq!(lookup_resp["id"], 7);
    assert_ne!(lookup_resp["result"]["isError"], json!(true));
    let lookup_text = lookup_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        lookup_text.contains("src/auth.rs:")
            && lookup_text.contains("validate_session_token")
            && lookup_text.contains("2 | pub fn validate_session_token"),
        "Unexpected smg.lookup output: {lookup_text}"
    );

    // 8. Declarative `search` tool (JSON args, zero QuickJS overhead)
    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "search",
                "arguments": {
                    "query": "validate_session_token",
                    "content": true,
                    "limit": 2
                }
            }
        }),
    )
    .await;
    let decl_search = recv_rpc(&mut reader).await;
    assert_eq!(decl_search["id"], 8);
    assert_ne!(decl_search["result"]["isError"], json!(true));
    let decl_search_txt = decl_search["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        decl_search_txt.contains("src/auth.rs:")
            && decl_search_txt.contains("2 | pub fn validate_session_token"),
        "Unexpected declarative search output: {decl_search_txt}"
    );

    // 9. Declarative `grep` tool (fixed literal string search honoring repo filters)
    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "grep",
                "arguments": {
                    "pattern": "validate_session_token",
                    "fixed": true
                }
            }
        }),
    )
    .await;
    let decl_grep = recv_rpc(&mut reader).await;
    assert_eq!(decl_grep["id"], 9);
    assert_ne!(decl_grep["result"]["isError"], json!(true));
    let decl_grep_txt = decl_grep["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        decl_grep_txt.contains("src/auth.rs (1 match)")
            && decl_grep_txt.contains("2 | pub fn validate_session_token"),
        "Unexpected declarative grep output: {decl_grep_txt}"
    );

    // 10. Declarative `search` with `mode: "lex"` (FTS5 BM25 lexical search)
    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "search",
                "arguments": {
                    "query": "validate_session_token",
                    "mode": "lex",
                    "limit": 2
                }
            }
        }),
    )
    .await;
    let lex_search = recv_rpc(&mut reader).await;
    assert_eq!(lex_search["id"], 10);
    assert_ne!(lex_search["result"]["isError"], json!(true));
    let lex_txt = lex_search["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        lex_txt.contains("src/auth.rs:") && lex_txt.contains("validate_session_token"),
        "Unexpected declarative lex search output: {lex_txt}"
    );

    // 11. Declarative `search`, `grep`, and `execute` enforce workspace root allowlist
    for (id, name, args) in [
        (11, "search", json!({ "query": "passwd", "root": "/etc" })),
        (12, "grep", json!({ "pattern": "root:", "root": "/etc" })),
        (
            13,
            "execute",
            json!({ "code": "return 1;", "root": "/etc" }),
        ),
    ] {
        send_rpc(
            &mut writer,
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": {
                    "name": name,
                    "arguments": args
                }
            }),
        )
        .await;
        let err_resp = recv_rpc(&mut reader).await;
        assert_eq!(err_resp["id"], id);
        assert_eq!(err_resp["result"]["isError"], json!(true));
        let err_txt = err_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            err_txt.contains(UNAUTHORIZED_ROOT_ERR),
            "{name} should reject unauthorized root /etc, got: {err_txt}"
        );
    }

    // 12. `execute` accepts top-level `root` override for allowed workspaces
    let ws_root_str = ws
        .path()
        .canonicalize()
        .unwrap()
        .to_string_lossy()
        .to_string();
    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "execute",
                "arguments": {
                    "code": "return await smg.outline('src/auth.rs');",
                    "root": ws_root_str
                }
            }
        }),
    )
    .await;
    let exec_root_resp = recv_rpc(&mut reader).await;
    assert_eq!(exec_root_resp["id"], 14);
    assert_ne!(exec_root_resp["result"]["isError"], json!(true));
    let exec_root_txt = exec_root_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        exec_root_txt.contains("pub fn validate_session_token"),
        "execute top-level root should outline src/auth.rs cleanly, got: {exec_root_txt}"
    );

    // 13. Boosted `grep` (file listing without `pattern` + `context` lines) and `execute` smart `read`/`outline`
    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "grep",
                "arguments": {
                    "glob": "*.rs"
                }
            }
        }),
    )
    .await;
    let grep_files_resp = recv_rpc(&mut reader).await;
    assert_eq!(grep_files_resp["id"], 15);
    assert_ne!(grep_files_resp["result"]["isError"], json!(true));
    let grep_files_txt = grep_files_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        grep_files_txt.contains("src/auth.rs"),
        "grep without pattern should list filtered files: {grep_files_txt}"
    );

    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 16,
            "method": "tools/call",
            "params": {
                "name": "grep",
                "arguments": {
                    "pattern": "validate_session_token",
                    "context": 1
                }
            }
        }),
    )
    .await;
    let grep_ctx_resp = recv_rpc(&mut reader).await;
    assert_eq!(grep_ctx_resp["id"], 16);
    assert_ne!(grep_ctx_resp["result"]["isError"], json!(true));
    let grep_ctx_txt = grep_ctx_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        grep_ctx_txt.contains("1 - /// Validate session token")
            && grep_ctx_txt.contains("2 | pub fn validate_session_token"),
        "grep with context=1 should render context line cleanly: {grep_ctx_txt}"
    );

    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 17,
            "method": "tools/call",
            "params": {
                "name": "execute",
                "arguments": {
                    "code": "const [fileHead, bySym, batchOut] = await Promise.all([smg.read('src/auth.rs'), smg.read('src/auth.rs', 'validate_session_token'), smg.outline(['src/auth.rs'])]); return { fileHead, bySym, batchOut };"
                }
            }
        }),
    )
    .await;
    let boosted_exec = recv_rpc(&mut reader).await;
    assert_eq!(boosted_exec["id"], 17);
    assert_ne!(boosted_exec["result"]["isError"], json!(true));
    let boosted_txt = boosted_exec["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(boosted_txt.contains("## fileHead\nsrc/auth.rs:1-2"));
    assert!(boosted_txt.contains("## bySym\nsrc/auth.rs:2-2 [function validate_session_token]"));
    assert!(boosted_txt.contains("## batchOut (1)\nsrc/auth.rs (1 symbol)"));

    // Cleanly shut down transport and daemon
    drop(writer);
    let _ = server_task.await;
    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}

#[test]
fn capabilities_markdown_matches_runtime_tools_list_smg_surface() {
    let caps = include_str!("../../../CAPABILITIES.md");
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

    // Parse every declared method inside `declare const smg:{ ... };`
    let start = desc
        .find("declare const smg:{")
        .expect("smg declaration missing");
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
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_cli_hybrid_toolset_e2e_batch_locator_and_guards() {
    let runtime = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    fs::create_dir_all(ws.path().join("src")).unwrap();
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

    run_git(ws.path(), &["init", "-b", "main"]);
    run_git(ws.path(), &["add", "."]);
    run_git(ws.path(), &["commit", "-m", "init cli-hybrid fixture"]);

    let daemon = start_daemon(
        DaemonConfig {
            host: "127.0.0.1".into(),
            port: 0,
            auto_port_fallback: true,
            runtime_dir: runtime.path().to_path_buf(),
            debounce_ms: 80,
            daemon_idle_secs: 0,
            reranker_idle_secs: 0,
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
            model: Some("mxbai-xsmall".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();

    let (client_to_server_tx, server_rx) = tokio::io::duplex(64 * 1024);
    let (server_tx, server_to_client_rx) = tokio::io::duplex(64 * 1024);

    let backend = Arc::new(DaemonSandboxBackend::with_client(client.clone()));
    let service = SmgrepMcpService::new_with_toolset(
        backend,
        ws.path().canonicalize().unwrap(),
        SandboxConfig::default(),
        smgrep_mcp::McpToolset::CliHybrid,
    );

    let server_task = tokio::spawn(async move {
        let running = service.serve((server_rx, server_tx)).await.unwrap();
        let _ = running.waiting().await;
    });

    let mut writer = client_to_server_tx;
    let mut reader = BufReader::new(server_to_client_rx);

    async fn send_rpc(writer: &mut tokio::io::DuplexStream, msg: &Value) {
        let line = format!("{}\n", serde_json::to_string(msg).unwrap());
        writer.write_all(line.as_bytes()).await.unwrap();
        writer.flush().await.unwrap();
    }

    async fn recv_rpc(reader: &mut BufReader<tokio::io::DuplexStream>) -> Value {
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        serde_json::from_str(&line).expect("JSON-RPC válido do servidor MCP")
    }

    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "test-cli-hyb", "version": "0.1.0" }
            }
        }),
    )
    .await;
    let init_resp = recv_rpc(&mut reader).await;
    assert_eq!(
        init_resp["result"]["instructions"],
        smgrep_mcp::SERVER_INSTRUCTIONS_CLI_HYBRID
    );
    send_rpc(
        &mut writer,
        &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
    )
    .await;

    send_rpc(
        &mut writer,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
    )
    .await;
    let list_resp = recv_rpc(&mut reader).await;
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

    // Execute a 1-turn batched cli discovery: cascade auto-inline returns short definitions without extra read calls
    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "cli",
                "arguments": {
                    "command": "search \"session token\" --snippet 2 -m 3 && regex \"validate_session_token|EDGE_WEIGHTS\" -m 10 && outline src/weights.ts"
                }
            }
        }),
    )
    .await;
    let batch_resp = recv_rpc(&mut reader).await;
    assert_ne!(batch_resp["result"]["isError"], json!(true));
    let batch_txt = batch_resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(batch_txt.contains("=== [1/3]"));
    assert!(batch_txt.contains("=== [2/3]"));
    assert!(batch_txt.contains("[function validate_session_token L2-4]"));
    assert!(
        batch_txt.contains("profitFactor: 25"),
        "expected cascade auto-inline in regex output: {batch_txt}"
    );
    assert!(batch_txt.contains("=== [3/3]"));
    assert!(batch_txt.contains("EDGE_WEIGHTS"));

    // Preserve valid sections in `&&` batches when a sibling subcommand hits a missing path
    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "cli",
                "arguments": {
                    "command": "files src && files missing_pkg"
                }
            }
        }),
    )
    .await;
    let partial_resp = recv_rpc(&mut reader).await;
    assert_ne!(partial_resp["result"]["isError"], json!(true));
    let partial_txt = partial_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(partial_txt.contains("=== [1/2]") && partial_txt.contains("src/auth.rs"));
    assert!(
        partial_txt.contains("=== [2/2]")
            && partial_txt.contains("[error] File not found: missing_pkg.")
    );

    // Verify 0-hit regex returns semantic/BM25 fallback hints from the warm daemon
    send_rpc(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "cli",
                "arguments": {
                    "command": "regex \"validate_session_token_missing\" -m 5"
                }
            }
        }),
    )
    .await;
    let fallback_resp = recv_rpc(&mut reader).await;
    assert_ne!(fallback_resp["result"]["isError"], json!(true));
    let fallback_txt = fallback_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        fallback_txt.contains("0 exact matches for `validate_session_token_missing`")
            && fallback_txt.contains("src/auth.rs"),
        "expected semantic/BM25 fallback hint on 0-hit regex, got: {fallback_txt}"
    );

    // Reject shell pipe, write subcommand, and unauthorized root inside cli
    for (id, bad_cmd, expected) in [
        (4, "search token | head", "without shell pipes"),
        (5, "rename src/auth.rs a b", "execute"),
        (6, "search passwd --root /etc", UNAUTHORIZED_ROOT_ERR),
        (
            11,
            "search token && search passwd --root /etc",
            UNAUTHORIZED_ROOT_ERR,
        ),
        (8, "read src/auth.rs 1 10", "native file reader"),
        (
            9,
            "read-symbol src/weights.ts EDGE_WEIGHTS",
            "native file reader",
        ),
    ] {
        send_rpc(
            &mut writer,
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": "cli", "arguments": { "command": bad_cmd } }
            }),
        )
        .await;
        let err_resp = recv_rpc(&mut reader).await;
        assert_eq!(err_resp["result"]["isError"], json!(true));
        let txt = err_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(txt.contains(expected), "cmd={bad_cmd}, got={txt}");
    }

    drop(writer);
    let _ = server_task.await;
    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}
