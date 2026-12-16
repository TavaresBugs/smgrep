//! Teste E2E real do servidor MCP via stdio (JSON-RPC):
//! 1. initialize -> notifications/initialized
//! 2. tools/list (exatamente 1 tool `execute`, schema compacto <= 2600 bytes / <= 650 tokens)
//! 3. resources/list (contendo `skill://smgrep/SKILL.md` com mimeType, size e sha256)
//! 4. resources/read (retornando conteúdo exato da skill embutida + digest SHA-256 válido)
//! 5. tools/call encadeando `smg.regex` + `smg.search` + `smg.outline`
//! 6. tools/call encadeando `smg.diff()` + `smg.recent()` + `smg.outline()` em um único script.

use smgrep_engine::daemon::{
    start_daemon, DaemonClient, DaemonConfig, EmbedderFactory, IndexRequest, ModelPool,
    RerankerFactory,
};
use smgrep_engine::embedder::{Embedder, MockEmbedder};
use smgrep_engine::reranker::{MockReranker, Reranker};
use smgrep_mcp::{
    skill_sha256_hex, DaemonSandboxBackend, SmgrepMcpService, EMBEDDED_SKILL_MD,
    SKILL_RESOURCE_URI,
};
use smgrep_sandbox::SandboxConfig;
use rmcp::ServiceExt;
use serde_json::{json, Value};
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
        .expect("git deve estar disponível");
    assert!(
        out.status.success(),
        "git {:?} falhou: {}",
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
        "/// Valida token de sessao e bloqueia path traversal\npub fn validate_session_token(tok: &str) -> bool { !tok.is_empty() }\n",
    )
    .unwrap();

    // Inicializar repo Git real no workspace de teste + 1 commit + 1 alteração local
    run_git(ws.path(), &["init", "-b", "main"]);
    run_git(ws.path(), &["add", "src/auth.rs"]);
    run_git(
        ws.path(),
        &["commit", "-m", "feat: add session token validator"],
    );
    fs::write(
        ws.path().join("src/auth.rs"),
        "/// Valida token de sessao e bloqueia path traversal\npub fn validate_session_token(tok: &str) -> bool { tok.len() >= 8 }\n",
    )
    .unwrap();

    // 1. Subir daemon multi-repo real em porta livre + indexar workspace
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
    let tools_schema_bytes = serde_json::to_string(&list_resp["result"]).unwrap().len();
    assert!(
        tools_schema_bytes <= 2600,
        "Schema tools/list muito grande: {tools_schema_bytes} bytes"
    );

    // 4b. resources/list -> contém skill://smgrep/SKILL.md com sha256 e size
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
        "Descrição do resource deve incluir digest SHA-256"
    );

    // 4c. resources/read -> retorna conteúdo exato da skill + digest SHA-256 em _meta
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

    // 5. tools/call executando Promise.all([smg.regex, smg.search, smg.outline])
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
    assert!(text.contains("## rx (1)\nsrc/auth.rs:2:"));
    assert!(text.contains("## hits (1)\n./src/auth.rs:") && text.contains("% match)"));
    assert!(text.contains("## syms (1)\n2-2 [function validate_session_token]"));
    assert!(!text.contains("## logs"));

    // 6. tools/call encadeando smg.diff() + smg.recent() + smg.outline() em um único script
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
        git_text.contains("## diff\nbranch=main | 1 changed\nM  src/auth.rs (+1/-1)"),
        "Renderização inesperada de smg.diff: {git_text}"
    );
    assert!(
        git_text.contains("## recent (1)")
            && git_text.contains("E2E Dev | feat: add session token validator"),
        "Renderização inesperada de smg.recent: {git_text}"
    );
    assert!(git_text.contains("## outline (1)\n2-2 [function validate_session_token]"));

    // Encerrar transporte e daemon limpos
    drop(writer);
    let _ = server_task.await;
    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}
