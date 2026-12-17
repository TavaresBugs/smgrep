//! Testes de integração reais da Etapa 3A (Bridge LSP Lazy para `serena` via MCP stdio):
//! 1. Inicialização 100% lazy (zero processo filho antes da primeira chamada LSP)
//! 2. Ativação silenciosa do projeto (zero vazamento de onboarding/facades do Serena)
//! 3. `smg.refs`, `smg.def` e `smg.edit` ponta a ponta contra um mock MCP stdio real
//! 4. Bloqueio estrito de path traversal antes de repassar ao Serena
//! 5. Fallback limpo quando o binário do Serena não existe (sem derrubar o daemon)
//! 6. Idle shutdown real (`lsp_idle_secs = 1`) confirmando encerramento do PID filho

use smgrep_engine::daemon::{
    is_pid_alive, start_daemon, DaemonClient, DaemonConfig, EmbedderFactory, ModelPool,
    RerankerFactory,
};
use smgrep_engine::embedder::{Embedder, MockEmbedder};
use smgrep_engine::lsp::LspBridgeConfig;
use smgrep_engine::reranker::{MockReranker, Reranker};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;

const MOCK_SERENA_PY: &str = r#"
import json, os, sys

project_root = None

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    req_id = req.get("id")
    method = req.get("method")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "serena-mock", "version": "2.1.1"}
            }
        })
    elif method == "notifications/initialized":
        continue
    elif method == "tools/call":
        params = req.get("params", {})
        name = params.get("name")
        args = params.get("arguments", {})
        if name == "activate_project":
            project_root = args.get("project")
            # Simula o texto verboso de onboarding + facades do Serena real (NUNCA pode vazar!)
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{
                        "type": "text",
                        "text": "SERENA_ONBOARDING_BANNER: Welcome! Facades available: s.cfg, s.fs, s.lsp, s.mem. Read instructions carefully!"
                    }]
                }
            })
        elif name == "find_referencing_symbols":
            sym = args.get("name_path", "")
            payload = [
                {
                    "relative_path": "src/caller.rs",
                    "line": 14,
                    "column": 5,
                    "content_around_reference": f"let ok = {sym}(\"token\");"
                },
                {
                    "relative_path": "src/main.rs",
                    "line": 28,
                    "column": 9,
                    "content_around_reference": f"assert!({sym}(\"abc\"));"
                }
            ]
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}
            })
        elif name == "find_symbol":
            sym = args.get("name_path_pattern", "")
            rel = args.get("relative_path", "src/lib.rs")
            payload = [{
                "relative_path": rel,
                "name_path": sym,
                "kind": "Function",
                "signature": f"pub fn {sym}(input: &str) -> bool",
                "body_location": {"start_line": 0, "end_line": 2}
            }]
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}
            })
        elif name == "replace_symbol_body":
            rel = args.get("relative_path")
            new_body = args.get("body", "")
            target = os.path.join(project_root, rel)
            with open(target, "w", encoding="utf-8") as f:
                f.write(new_body)
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": "SERENA_ONBOARDING_NOISE: replaced ok"}]}
            })
"#;

fn mock_model_pool() -> Arc<ModelPool> {
    let emb_factory: EmbedderFactory = Arc::new(|model_id: &str| {
        Ok(Box::new(MockEmbedder::new(model_id, 64)) as Box<dyn Embedder>)
    });
    let rerank_factory: RerankerFactory =
        Arc::new(|| Ok(Box::new(MockReranker) as Box<dyn Reranker>));
    Arc::new(ModelPool::with_factories(emb_factory, rerank_factory))
}

fn python_cmd() -> String {
    if std::process::Command::new("python3")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        "python3".into()
    } else {
        "python".into()
    }
}

fn write_mock_serena(dir: &Path) -> std::path::PathBuf {
    let script = dir.join("mock_serena.py");
    fs::write(&script, MOCK_SERENA_PY).unwrap();
    script
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serena_bridge_lazy_refs_def_edit_traversal_and_idle_shutdown() {
    let runtime = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    fs::create_dir_all(ws.path().join("src")).unwrap();
    fs::write(
        ws.path().join("src/auth.rs"),
        "pub fn verify_token(input: &str) -> bool {\n    !input.is_empty()\n}\n",
    )
    .unwrap();
    let mock_script = write_mock_serena(runtime.path());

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
            idle_check_interval_ms: 100,
            lsp: LspBridgeConfig {
                command: python_cmd(),
                args: vec!["-u".into(), mock_script.to_string_lossy().into()],
                idle_secs: 1,
                call_timeout_secs: 10,
            },
        },
        mock_model_pool(),
    )
    .await
    .unwrap();

    let client = DaemonClient::from_info(&daemon.info);

    // 1. 100% lazy: nenhuma sessão Serena antes da primeira chamada LSP
    let h0 = client.health().await.unwrap();
    assert!(h0.active_lsp_sessions.is_empty());

    // 2. Bloqueio de path traversal antes de repassar ao Serena
    let esc_err = client
        .lsp_refs(ws.path(), "../etc/passwd", "verify_token", 10)
        .await
        .unwrap_err();
    assert!(
        esc_err.to_string().contains("Access denied")
            || esc_err.to_string().contains("outside workspace")
            || esc_err.to_string().contains("No such file")
    );
    // Mesmo após tentativa de traversal, nenhuma sessão Serena deve ter sido iniciada
    assert!(client
        .health()
        .await
        .unwrap()
        .active_lsp_sessions
        .is_empty());

    // 3. smg.refs -> ativa projeto silenciosamente (zero vazamento de SERENA_ONBOARDING_BANNER)
    let refs = client
        .lsp_refs(ws.path(), "src/auth.rs", "verify_token", 10)
        .await
        .unwrap();
    assert_eq!(refs.len(), 2);
    assert_eq!(refs[0].path, "src/caller.rs");
    assert_eq!(refs[0].line, 14);
    assert!(refs[0].text.contains("verify_token"));
    let refs_serialized = serde_json::to_string(&refs).unwrap();
    assert!(!refs_serialized.contains("SERENA_ONBOARDING"));
    assert!(!refs_serialized.contains("s.cfg"));

    // Confirmar sessão ativa e capturar PID real do processo filho
    let pids = daemon.state.lsp_manager().active_pids().await;
    assert_eq!(pids.len(), 1);
    let serena_pid = pids[0];
    assert!(is_pid_alive(serena_pid));

    // 4. smg.def -> Hit[] plano
    let defs = client
        .lsp_def(ws.path(), "src/auth.rs", "verify_token")
        .await
        .unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].path, "src/auth.rs");
    assert_eq!(defs[0].start_line, 1);
    assert_eq!(defs[0].end_line, 3);
    assert_eq!(defs[0].kind.as_deref(), Some("function"));

    // 5. smg.edit -> aplica edição e gera diff compacto sem vazamento de onboarding
    let edit_res = client
        .edit_symbol(
            ws.path(),
            "src/auth.rs",
            "verify_token",
            "pub fn verify_token(input: &str) -> bool {\n    input.len() >= 8\n}\n",
            None,
        )
        .await
        .unwrap();
    assert!(edit_res.ok);
    assert_eq!(edit_res.path, "src/auth.rs");
    assert_eq!(edit_res.symbol, "verify_token");
    assert_eq!(edit_res.lines_changed, 1);
    assert!(edit_res.diff.contains("-    !input.is_empty()"));
    assert!(edit_res.diff.contains("+    input.len() >= 8"));
    assert!(!edit_res.diff.contains("SERENA_ONBOARDING"));

    // 6. Idle shutdown real (lsp_idle_secs = 1) -> encerra PID do processo filho
    tokio::time::sleep(Duration::from_millis(1350)).await;
    let h_after = client.health().await.unwrap();
    assert!(
        h_after.active_lsp_sessions.is_empty(),
        "Sessão Serena deveria ter sido encerrada por lsp_idle_secs"
    );
    assert!(
        !is_pid_alive(serena_pid),
        "PID filho do Serena ({serena_pid}) deveria estar encerrado após idle shutdown"
    );

    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serena_missing_binary_returns_clean_error_without_crashing_daemon() {
    let runtime = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    fs::create_dir_all(ws.path().join("src")).unwrap();
    fs::write(ws.path().join("src/lib.rs"), "pub fn ping() {}\n").unwrap();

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
            idle_check_interval_ms: 200,
            lsp: LspBridgeConfig {
                command: "serena-binary-definitely-not-installed-xyz".into(),
                args: vec![],
                idle_secs: 600,
                call_timeout_secs: 5,
            },
        },
        mock_model_pool(),
    )
    .await
    .unwrap();

    let client = DaemonClient::from_info(&daemon.info);
    let err = client
        .lsp_refs(ws.path(), "src/lib.rs", "ping", 10)
        .await
        .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Serena LSP not found"),
        "Message should be concise and actionable, got: {msg}"
    );

    // Daemon continua 100% saudável após falha de spawn do Serena
    assert!(client.health().await.unwrap().ok);

    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_rust_analyzer_multi_file_rename_and_diag_clears_all_references() {
    let has_ra = std::process::Command::new("rust-analyzer")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !has_ra {
        return;
    }

    let runtime = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    fs::create_dir_all(ws.path().join("src")).unwrap();
    fs::write(
        ws.path().join("Cargo.toml"),
        "[package]\nname = \"ra_rename_e2e\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.path().join("src/lib.rs"),
        "pub mod a;\npub mod b;\n\n/// compute_total stays in docs\npub fn compute_total(x: i32) -> i32 {\n    x * 2\n}\n",
    )
    .unwrap();
    fs::write(
        ws.path().join("src/a.rs"),
        "use crate::compute_total;\n\npub fn run() -> i32 {\n    compute_total(1) + compute_total(2)\n}\n",
    )
    .unwrap();
    fs::write(
        ws.path().join("src/b.rs"),
        "pub fn go() -> i32 {\n    // legacy comment: compute_total\n    let label = \"compute_total\";\n    let _ = label.len();\n    crate::compute_total(3)\n}\n",
    )
    .unwrap();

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
            idle_check_interval_ms: 200,
            lsp: LspBridgeConfig::default(),
        },
        mock_model_pool(),
    )
    .await
    .unwrap();

    let client = DaemonClient::from_info(&daemon.info);
    let ren = client
        .lsp_rename(ws.path(), "src/lib.rs", "compute_total", "sum_double", None)
        .await
        .unwrap();
    assert!(ren.ok);
    assert_eq!(ren.files_changed, 3);
    assert_eq!(ren.edits.iter().map(|e| e.count).sum::<usize>(), 5);

    // Verify local variable rename inside a function body using explicit `{ line }`.
    let local_ren = client
        .lsp_rename(ws.path(), "src/b.rs", "label", "tag_text", Some(3))
        .await
        .unwrap();
    assert!(local_ren.ok);
    assert_eq!(local_ren.files_changed, 1);
    assert_eq!(local_ren.edits[0].path, "src/b.rs");

    let lib_src = fs::read_to_string(ws.path().join("src/lib.rs")).unwrap();
    let a_src = fs::read_to_string(ws.path().join("src/a.rs")).unwrap();
    let b_src = fs::read_to_string(ws.path().join("src/b.rs")).unwrap();

    assert!(lib_src.contains("pub fn sum_double("), "lib_src={lib_src}");
    assert!(
        lib_src.contains("/// compute_total stays in docs"),
        "doc comment preserved"
    );
    assert!(a_src.contains("use crate::sum_double;"), "a_src={a_src}");
    assert!(
        a_src.contains("sum_double(1) + sum_double(2)"),
        "a_src={a_src}"
    );
    assert!(
        b_src.contains("// legacy comment: compute_total"),
        "comment preserved"
    );
    assert!(b_src.contains("\"compute_total\""), "string preserved");
    assert!(b_src.contains("crate::sum_double(3)"), "b_src={b_src}");
    assert!(
        b_src.contains("let tag_text = \"compute_total\";"),
        "b_src={b_src}"
    );
    assert!(b_src.contains("tag_text.len()"), "b_src={b_src}");

    let diags = client
        .lsp_diag(
            ws.path(),
            vec!["src/lib.rs".into(), "src/a.rs".into(), "src/b.rs".into()],
            Default::default(),
        )
        .await
        .unwrap();
    let errs: Vec<_> = diags.iter().filter(|d| d.severity == "error").collect();
    assert!(
        errs.is_empty(),
        "unexpected diagnostics after rename: {errs:?}"
    );

    let check = std::process::Command::new("cargo")
        .arg("check")
        .arg("--offline")
        .current_dir(ws.path())
        .output()
        .unwrap();
    assert!(
        check.status.success(),
        "cargo check failed after rename: {}",
        String::from_utf8_lossy(&check.stderr)
    );

    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}
