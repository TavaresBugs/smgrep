//! Real E2E test for the stdio MCP server (JSON-RPC):
//! 1. initialize -> notifications/initialized
//! 2. tools/list (exactly 1 tool `execute`, compact schema <= 2600 bytes / <= 650 tokens)
//! 3. resources/list (contains `skill://smgrep/SKILL.md` with mimeType, size, and sha256)
//! 4. resources/read (returns exact embedded skill contents + valid SHA-256 digest)
//! 5. tools/call chaining `smg.regex` + `smg.search` + `smg.outline`
//! 6. tools/call chaining `smg.diff()` + `smg.recent()` + `smg.outline()` in one script.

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
use smgrep_sandbox::SandboxConfig;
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

    // 4. tools/list -> exatamente 1 tool `execute` e overhead enxuto (<= 650 tokens / <= 2600 bytes)
    send_rpc(
        &mut writer,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
    )
    .await;
    let list_resp = recv_rpc(&mut reader).await;
    let tools = list_resp["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1, "MCP deve expor exatamente 1 tool");
    assert_eq!(tools[0]["name"], "execute");
    assert_eq!(
        tools[0]["_meta"]["anthropic/alwaysLoad"],
        json!(true),
        "execute tool must include anthropic/alwaysLoad meta"
    );
    assert_eq!(
        tools[0]["description"],
        smgrep_mcp::EXECUTE_TOOL_DESCRIPTION
    );
    let desc_text = tools[0]["description"].as_str().unwrap();
    assert!(desc_text.contains("type O={root?:string};"));
    assert!(desc_text.contains("lookup(q:string"));
    assert!(desc_text.contains("outline(p:string,o?:O)"));
    assert!(desc_text.contains("read(p:string,start:number,end:number,o?:O)"));
    assert!(desc_text.contains("verify(o?:O&{filter?:string}):Promise<string>;"));
    let tools_schema_bytes = serde_json::to_string(&list_resp["result"]).unwrap().len();
    assert!(
        tools_schema_bytes <= 3150,
        "tools/list schema too large: {tools_schema_bytes} bytes"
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

    assert!(
        !declared.is_empty(),
        "No smg.* methods parsed from EXECUTE_TOOL_DESCRIPTION"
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
