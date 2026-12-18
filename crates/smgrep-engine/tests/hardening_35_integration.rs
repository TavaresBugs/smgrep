//! Security hardening and search pre-filter regression tests.

mod common;

use common::{mock_model_pool, test_daemon_config};
use smgrep_core::{DaemonDiscoveryInfo, PathFilter, SearchOptions, WORKSPACE_ESCAPE_ERR};
use smgrep_engine::daemon::{discovery_file_path, start_daemon, DaemonClient};
use smgrep_engine::embedder::MockEmbedder;
use smgrep_engine::outline::extract_outline;
use smgrep_engine::read::read_lines;
use smgrep_engine::search::hybrid_search;
use smgrep_engine::store::{index_workspace, IndexOptions};
use std::fs;
use std::path::Path;
use tempfile::TempDir;

#[test]
fn zero_existence_oracle_and_legitimate_double_dot_filename() {
    let dir = TempDir::new().unwrap();
    let root = dir.path();

    fs::write(
        root.join("a..b.rs"),
        "pub fn double_dot_ok() -> usize {\n    42\n}\n",
    )
    .unwrap();

    // Existing vs. nonexistent outside-workspace targets must yield identical error text.
    let err_existing = read_lines(root, "../../../../etc/hostname", 1, 5)
        .unwrap_err()
        .to_string();
    let err_nonexistent = read_lines(root, "../../../../etc/zzz_does_not_exist_12345", 1, 5)
        .unwrap_err()
        .to_string();
    assert_eq!(err_existing, WORKSPACE_ESCAPE_ERR);
    assert_eq!(err_nonexistent, WORKSPACE_ESCAPE_ERR);
    assert_eq!(err_existing, err_nonexistent);

    // Block Windows drive prefixes and NUL bytes with the same uniform message.
    assert_eq!(
        read_lines(root, r"C:\Windows\System32\drivers\etc\hosts", 1, 5)
            .unwrap_err()
            .to_string(),
        WORKSPACE_ESCAPE_ERR
    );
    assert_eq!(
        read_lines(root, "a..b.rs\0.txt", 1, 5)
            .unwrap_err()
            .to_string(),
        WORKSPACE_ESCAPE_ERR
    );

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(
            "/tmp/definitely_missing_external_target_987654",
            root.join("broken_ext_link.rs"),
        )
        .unwrap();
        let err_broken = read_lines(root, "broken_ext_link.rs", 1, 5)
            .unwrap_err()
            .to_string();
        assert_eq!(err_broken, WORKSPACE_ESCAPE_ERR);
    }

    let content = read_lines(root, "a..b.rs", 1, 3).unwrap();
    assert!(content.contains("pub fn double_dot_ok()"));
    let syms = extract_outline(root, "a..b.rs").unwrap();
    assert_eq!(syms.len(), 1);
    assert_eq!(syms[0].name, "double_dot_ok");
}

#[test]
fn read_and_outline_block_secrets_git_smgrep_and_ignored_files() {
    let dir = TempDir::new().unwrap();
    let root = dir.path();

    fs::write(root.join(".env"), "API_KEY=super_secret_123\n").unwrap();
    fs::write(root.join(".env.local"), "SECRET=abc\n").unwrap();
    fs::write(root.join(".env.example"), "API_KEY=your_key_here\n").unwrap();
    fs::create_dir_all(root.join(".git")).unwrap();
    fs::write(
        root.join(".git/config"),
        "[core]\n\trepositoryformatversion = 0\n",
    )
    .unwrap();
    fs::create_dir_all(root.join(".smgrep")).unwrap();
    fs::write(root.join(".smgrep/manifest.json"), "{}\n").unwrap();
    fs::write(root.join(".smgrepignore"), "private_notes.rs\n").unwrap();
    fs::write(root.join("private_notes.rs"), "pub fn secret_fn() {}\n").unwrap();

    assert!(read_lines(root, ".env", 1, 5).is_err());
    assert!(extract_outline(root, ".env").is_err());
    assert!(read_lines(root, ".env.local", 1, 5).is_err());

    let example = read_lines(root, ".env.example", 1, 5).unwrap();
    assert!(example.contains("your_key_here"));

    assert!(read_lines(root, ".git/config", 1, 5).is_err());
    assert!(extract_outline(root, ".git/config").is_err());
    assert!(read_lines(root, ".smgrep/manifest.json", 1, 5).is_err());

    assert!(read_lines(root, "private_notes.rs", 1, 5).is_err());
    assert!(extract_outline(root, "private_notes.rs").is_err());

    fs::create_dir_all(root.join("nested/sub")).unwrap();
    fs::write(root.join("nested/.gitignore"), "ignored_nested.rs\n").unwrap();
    fs::write(
        root.join("nested/sub/ignored_nested.rs"),
        "pub fn hidden() {}\n",
    )
    .unwrap();
    assert!(read_lines(root, "nested/sub/ignored_nested.rs", 1, 5).is_err());
    assert!(extract_outline(root, "nested/sub/ignored_nested.rs").is_err());

    fs::create_dir_all(root.join(".git/info")).unwrap();
    fs::write(root.join(".git/info/exclude"), "excluded_local.rs\n").unwrap();
    fs::write(root.join("excluded_local.rs"), "pub fn local_only() {}\n").unwrap();
    assert!(read_lines(root, "excluded_local.rs", 1, 5).is_err());
    assert!(extract_outline(root, "excluded_local.rs").is_err());

    // Non-UTF-8 (Latin-1) files read and outline lossily instead of failing.
    let latin1: Vec<u8> = b"// caf\xe9\npub fn latin1_ok() {}\n".to_vec();
    fs::write(root.join("latin1.rs"), latin1).unwrap();
    let txt = read_lines(root, "latin1.rs", 1, 5).unwrap();
    assert!(txt.contains("pub fn latin1_ok()"));
    let syms = extract_outline(root, "latin1.rs").unwrap();
    assert!(syms.iter().any(|s| s.name == "latin1_ok"));
}

#[tokio::test]
async fn daemon_enforces_bearer_auth_host_allowlist_and_0600_permissions() {
    let runtime_dir = TempDir::new().unwrap();
    let ws_dir = TempDir::new().unwrap();
    fs::write(ws_dir.path().join("lib.rs"), "pub fn ok() {}\n").unwrap();

    let mut cfg = test_daemon_config(runtime_dir.path());
    cfg.idle_check_interval_ms = 1000;

    let running = start_daemon(cfg, mock_model_pool()).await.unwrap();
    let info: DaemonDiscoveryInfo = running.info.clone();
    assert_eq!(
        info.token.len(),
        64,
        "token should be 32 hex bytes (64 chars)"
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let disc_path = discovery_file_path(runtime_dir.path());
        let mode = fs::metadata(&disc_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o600,
            "daemon.json must use 0600 permissions on Unix, got {:o}",
            mode
        );
    }

    let raw_http = reqwest::Client::builder().no_proxy().build().unwrap();
    let base = info.base_url();

    let r_read_unauth = raw_http
        .post(format!("{base}/v1/read"))
        .json(&serde_json::json!({
            "root": ws_dir.path(),
            "path": "lib.rs",
            "start_line": 1,
            "end_line": 5
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_read_unauth.status().as_u16(), 401);

    let r_health_unauth = raw_http
        .get(format!("{base}/v1/health"))
        .send()
        .await
        .unwrap();
    assert_eq!(r_health_unauth.status().as_u16(), 401);

    let r_shut_unauth = raw_http
        .post(format!("{base}/v1/shutdown"))
        .json(&serde_json::json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_shut_unauth.status().as_u16(), 401);

    let r_rebinding_read = raw_http
        .post(format!("{base}/v1/read"))
        .header("Host", "evil.com")
        .bearer_auth(&info.token)
        .json(&serde_json::json!({
            "root": ws_dir.path(),
            "path": "lib.rs",
            "start_line": 1,
            "end_line": 5
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_rebinding_read.status().as_u16(), 403);

    let r_rebinding_shut = raw_http
        .post(format!("{base}/v1/shutdown"))
        .header("Host", "evil.com")
        .bearer_auth(&info.token)
        .json(&serde_json::json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_rebinding_shut.status().as_u16(), 403);

    let client = DaemonClient::from_info(&info);
    assert!(client.health().await.unwrap().ok);
    let txt = client.read(ws_dir.path(), "lib.rs", 1, 5).await.unwrap();
    assert!(txt.contains("pub fn ok()"));
    assert!(client.shutdown().await.unwrap().ok);
    let _ = running.join_handle.await;
}

#[test]
fn search_path_prefilter_returns_subdir_hits_despite_60_stronger_external_files() {
    let dir = TempDir::new().unwrap();
    let root: &Path = dir.path();
    fs::create_dir_all(root.join("other")).unwrap();
    fs::create_dir_all(root.join("sub")).unwrap();

    for i in 0..60 {
        fs::write(
            root.join(format!("other/hot_{i:02}.rs")),
            format!(
                "pub fn billing_invoice_ledger_{i}() {{\n    // billing_invoice_ledger billing_invoice_ledger billing_invoice_ledger\n    let billing_invoice_ledger = {i};\n}}\n"
            ),
        )
        .unwrap();
    }

    for j in 0..3 {
        fs::write(
            root.join(format!("sub/target_{j}.rs")),
            format!("pub fn handle_sub_{j}() {{\n    // billing_invoice_ledger handler\n}}\n"),
        )
        .unwrap();
    }

    let mut emb = MockEmbedder::new("test-hash-35", 16);
    index_workspace(
        root,
        &mut emb,
        &IndexOptions {
            force: true,
            switch_model: false,
        },
    )
    .unwrap();

    let global_hits = hybrid_search(
        root,
        "billing_invoice_ledger",
        &SearchOptions {
            path: None,
            limit: 5,
            per_file: 1,
            ..SearchOptions::default()
        },
        &mut emb,
        None,
    )
    .unwrap();
    assert!(global_hits.iter().all(|h| h.path.starts_with("other/")));

    let sub_hits = hybrid_search(
        root,
        "billing_invoice_ledger",
        &SearchOptions {
            path: Some("sub/".into()),
            limit: 5,
            per_file: 2,
            ..SearchOptions::default()
        },
        &mut emb,
        None,
    )
    .unwrap();
    assert_eq!(
        sub_hits.len(),
        3,
        "path prefilter 'sub/' should return the 3 matching sub/ files, got: {sub_hits:?}"
    );
    assert!(sub_hits.iter().all(|h| h.path.starts_with("sub/")));
}

#[test]
fn path_filter_supports_multiple_dirs_and_negation() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("layer_a")).unwrap();
    fs::create_dir_all(root.join("layer_b")).unwrap();
    fs::create_dir_all(root.join("docs")).unwrap();

    fs::write(
        root.join("layer_a/billing.rs"),
        "pub fn compute_invoice_total(cents: u64) -> u64 { cents }\n",
    )
    .unwrap();
    fs::write(
        root.join("layer_b/checkout.rs"),
        "pub fn submit_invoice_payment(cents: u64) -> u64 { cents }\n",
    )
    .unwrap();
    fs::write(
        root.join("docs/billing.md"),
        "# Invoice Total\n\nDocumentation about compute_invoice_total and submit_invoice_payment.\n",
    )
    .unwrap();

    let mut embedder = MockEmbedder::new("mock-384", 384);
    index_workspace(
        root,
        &mut embedder,
        &IndexOptions {
            force: true,
            switch_model: false,
        },
    )
    .unwrap();

    let hits_multi = hybrid_search(
        root,
        "invoice",
        &SearchOptions {
            path: Some(PathFilter::Multiple(vec![
                "layer_a/".to_string(),
                "layer_b/".to_string(),
            ])),
            limit: 5,
            ..Default::default()
        },
        &mut embedder,
        None,
    )
    .unwrap();
    assert!(!hits_multi.is_empty());
    assert!(hits_multi
        .iter()
        .all(|h| h.path.starts_with("layer_a/") || h.path.starts_with("layer_b/")));

    let hits_excl = hybrid_search(
        root,
        "invoice",
        &SearchOptions {
            path: Some("!docs/".into()),
            limit: 5,
            ..Default::default()
        },
        &mut embedder,
        None,
    )
    .unwrap();
    assert!(!hits_excl.is_empty());
    assert!(hits_excl.iter().all(|h| !h.path.starts_with("docs/")));
}

#[test]
fn path_tokens_and_alphanumeric_splitting_prioritize_rare_segments() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("importers")).unwrap();
    fs::create_dir_all(root.join("core")).unwrap();

    fs::write(
        root.join("importers/mt5deals.rs"),
        "pub fn parse_rows(csv: &str) -> usize { csv.lines().count() }\n",
    )
    .unwrap();
    fs::write(
        root.join("core/trade_csv.rs"),
        "pub fn format_trade_csv(row: &str) -> String { row.to_string() }\n",
    )
    .unwrap();

    let mut embedder = MockEmbedder::new("mock-384", 384);
    index_workspace(
        root,
        &mut embedder,
        &IndexOptions {
            force: true,
            switch_model: false,
        },
    )
    .unwrap();

    let hits = hybrid_search(
        root,
        "MT5 importer parser",
        &SearchOptions {
            limit: 5,
            ..Default::default()
        },
        &mut embedder,
        None,
    )
    .unwrap();
    assert!(!hits.is_empty());
    assert_eq!(
        hits[0].path, "importers/mt5deals.rs",
        "path_tokens + alphanumeric split (mt5deals -> mt5 deals) should rank importers/mt5deals.rs first, got: {:?}",
        hits.iter().map(|h| &h.path).collect::<Vec<_>>()
    );
}
