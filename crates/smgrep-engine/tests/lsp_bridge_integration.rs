//! Integration tests for direct native LSP and the legacy Serena MCP bridge:
//! 1. 100% lazy startup (no child process before the first LSP request)
//! 2. Silent project activation (zero onboarding/facade leakage)
//! 3. `smg.refs`, `smg.def`, `smg.edit`, `smg.diag` (incl. severity filter), and `smg.rename`
//! 4. Strict path traversal rejection before forwarding to LSP/bridge
//! 5. Clean missing-binary error handling without crashing the daemon
//! 6. Real idle shutdown (`lsp_idle_secs = 1`) terminating the child PID
//! 7. Live `rust-analyzer` multi-file rename + clean `diag` + `cargo check --offline`

mod common;

use common::{mock_model_pool, python_cmd, test_daemon_config, write_mock_serena};
use smgrep_core::DiagOptions;
use smgrep_engine::daemon::{is_pid_alive, start_daemon, DaemonClient};
use smgrep_engine::lsp::LspBridgeConfig;
use std::fs;
use std::time::Duration;
use tempfile::TempDir;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serena_bridge_lazy_ops_traversal_and_idle_shutdown() {
    let runtime = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    fs::create_dir_all(ws.path().join("src")).unwrap();
    fs::write(
        ws.path().join("src/auth.rs"),
        "pub fn verify_token(input: &str) -> bool {\n    !input.is_empty()\n}\n",
    )
    .unwrap();
    fs::write(
        ws.path().join("src/broken.rs"),
        "pub fn broken_fn() -> usize {\n    \"oops\"\n}\n",
    )
    .unwrap();
    fs::write(
        ws.path().join("src/clean.rs"),
        "pub fn clean_fn() -> usize { 1 }\n",
    )
    .unwrap();
    let mock_script = write_mock_serena(runtime.path());

    let mut cfg = test_daemon_config(runtime.path());
    cfg.idle_check_interval_ms = 100;
    cfg.lsp = LspBridgeConfig {
        command: python_cmd(),
        args: vec!["-u".into(), mock_script.to_string_lossy().into()],
        idle_secs: 1,
        call_timeout_secs: 15,
    };

    let daemon = start_daemon(cfg, mock_model_pool()).await.unwrap();
    let client = DaemonClient::from_info(&daemon.info);

    // 1. Lazy init: no bridge process before the first LSP call.
    let h0 = client.health().await.unwrap();
    assert!(h0.active_lsp_sessions.is_empty());

    // 2. Traversal blocked before reaching Serena bridge.
    let esc_err = client
        .lsp_refs(ws.path(), "../etc/passwd", "verify_token", 10)
        .await
        .unwrap_err();
    assert!(
        esc_err.to_string().contains("Access denied")
            || esc_err.to_string().contains("outside workspace")
            || esc_err.to_string().contains("No such file")
    );
    assert!(client
        .health()
        .await
        .unwrap()
        .active_lsp_sessions
        .is_empty());

    // 3. smg.refs activates silently with zero onboarding leak.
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

    let pids = daemon.state.lsp_manager().active_pids().await;
    assert_eq!(pids.len(), 1);
    let serena_pid = pids[0];
    assert!(is_pid_alive(serena_pid));

    // 4. smg.def -> flat SearchHit[]
    let defs = client
        .lsp_def(ws.path(), "src/auth.rs", "verify_token")
        .await
        .unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].path, "src/auth.rs");
    assert_eq!(defs[0].start_line, 1);
    assert_eq!(defs[0].end_line, 3);
    assert_eq!(defs[0].kind.as_deref(), Some("function"));

    // 5. smg.edit -> compact diff with zero onboarding text leak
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

    // 6. smg.diag with severity filter and clean file
    let diags = client
        .lsp_diag(
            ws.path(),
            vec!["src/broken.rs".into()],
            DiagOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(diags.len(), 2);
    assert_eq!(diags[0].path, "src/broken.rs");
    assert_eq!(diags[0].line, 2);
    assert_eq!(diags[0].severity, "error");
    assert_eq!(diags[0].code.as_deref(), Some("E0308"));
    assert!(!diags[0].message.contains("SERENA_ONBOARDING"));

    let only_err = client
        .lsp_diag(
            ws.path(),
            vec!["src/broken.rs".into()],
            DiagOptions {
                severity: Some("error".into()),
                limit: 10,
            },
        )
        .await
        .unwrap();
    assert_eq!(only_err.len(), 1);
    assert_eq!(only_err[0].severity, "error");

    let clean_diags = client
        .lsp_diag(
            ws.path(),
            vec!["src/clean.rs".into()],
            DiagOptions::default(),
        )
        .await
        .unwrap();
    assert!(clean_diags.is_empty());

    // 7. smg.rename via Serena bridge
    let ren = client
        .lsp_rename(ws.path(), "src/clean.rs", "clean_fn", "tidy_fn", None)
        .await
        .unwrap();
    assert!(ren.ok);
    assert_eq!(ren.symbol, "clean_fn");
    assert_eq!(ren.new_name, "tidy_fn");
    assert_eq!(ren.files_changed, 2);
    assert_eq!(ren.edits[0].path, "src/clean.rs");
    assert_eq!(ren.edits[1].path, "src/main.rs");
    assert_eq!(ren.edits[1].count, 3);

    // 8. Real idle shutdown (`lsp_idle_secs = 1`) reaps the child PID
    tokio::time::sleep(Duration::from_millis(1350)).await;
    let h_after = client.health().await.unwrap();
    assert!(
        h_after.active_lsp_sessions.is_empty(),
        "Serena session should expire after lsp_idle_secs"
    );
    assert!(
        !is_pid_alive(serena_pid),
        "Serena child PID ({serena_pid}) should be terminated after idle shutdown"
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

    let mut cfg = test_daemon_config(runtime.path());
    cfg.idle_check_interval_ms = 200;
    cfg.lsp = LspBridgeConfig {
        command: "serena-binary-definitely-not-installed-xyz".into(),
        args: vec![],
        idle_secs: 600,
        call_timeout_secs: 5,
    };

    let daemon = start_daemon(cfg, mock_model_pool()).await.unwrap();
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

    assert!(client.health().await.unwrap().ok);

    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs rust-analyzer on PATH; run with --ignored"]
async fn real_rust_analyzer_multi_file_rename_and_diag_clears_all_references() {
    let has_ra = std::process::Command::new("rust-analyzer")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    assert!(
        has_ra,
        "rust-analyzer not found: rustup component add rust-analyzer rust-src"
    );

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

    let mut cfg = test_daemon_config(runtime.path());
    cfg.idle_check_interval_ms = 200;

    let daemon = start_daemon(cfg, mock_model_pool()).await.unwrap();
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
