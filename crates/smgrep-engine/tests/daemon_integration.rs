//! Multi-workspace daemon integration tests:
//! 1. Shared model loading and per-workspace isolation on one daemon
//! 2. Live incremental watch indexing of newly added files
//! 3. Idle shutdown policy (reranker unload, watcher stop, discovery file cleanup)
//! 4. Orphan `daemon.json` recovery and binary fingerprint staleness replacement

mod common;

use common::{mock_model_pool, test_daemon_config};
use smgrep_core::{DaemonDiscoveryInfo, FilesOptions, RegexOptions, SearchMode, SearchOptions};
use smgrep_engine::daemon::{
    current_binary_fingerprint, discovery_file_path, is_daemon_binary_stale, start_daemon,
    write_discovery_atomic, DaemonClient, IndexRequest, ModelPool,
};
use std::fs;
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_workspace_single_model_and_isolation() {
    let runtime = TempDir::new().unwrap();
    let ws_a = TempDir::new().unwrap();
    let ws_b = TempDir::new().unwrap();

    fs::create_dir_all(ws_a.path().join("src")).unwrap();
    fs::create_dir_all(ws_b.path().join("src")).unwrap();

    fs::write(
        ws_a.path().join("src/alpha.rs"),
        "/// Process alpha payment invoices\npub fn alpha_invoice_settlement(total: u64) -> u64 { total + 1 }\n",
    )
    .unwrap();
    fs::write(
        ws_b.path().join("src/beta.rs"),
        "/// Render beta shader mesh\npub fn beta_vulkan_shader_pipeline(nodes: usize) -> usize { nodes * 2 }\n",
    )
    .unwrap();

    let daemon = start_daemon(test_daemon_config(runtime.path()), mock_model_pool())
        .await
        .unwrap();
    let client = DaemonClient::from_info(&daemon.info);

    let rep_a = client
        .index(&IndexRequest {
            root: ws_a.path().to_path_buf(),
            model: Some("embeddinggemma-2-q8-768".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();
    let rep_b = client
        .index(&IndexRequest {
            root: ws_b.path().to_path_buf(),
            model: Some("embeddinggemma-2-q8-768".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();
    assert_eq!(rep_a.files_indexed, 1);
    assert_eq!(rep_b.files_indexed, 1);

    let health = client.health().await.unwrap();
    assert_eq!(health.embedder_loads_total, 1);
    assert_eq!(
        health.loaded_embedders,
        vec!["embeddinggemma-2-q8-768".to_string()]
    );
    assert_eq!(health.active_workspaces.len(), 2);

    let hits_a = client
        .search(
            ws_a.path(),
            "alpha_invoice_settlement",
            SearchOptions::default(),
        )
        .await
        .unwrap();
    assert!(!hits_a.is_empty());
    assert!(hits_a.iter().all(|h| h.path == "src/alpha.rs"));

    let hits_b = client
        .search(
            ws_b.path(),
            "beta_vulkan_shader_pipeline",
            SearchOptions::default(),
        )
        .await
        .unwrap();
    assert!(!hits_b.is_empty());
    assert!(hits_b.iter().all(|h| h.path == "src/beta.rs"));

    let files_a = client
        .files(
            ws_a.path(),
            FilesOptions {
                glob: None,
                path: None,
                limit: 50,
            },
        )
        .await
        .unwrap();
    assert_eq!(files_a.len(), 1);
    assert_eq!(files_a[0].path, "src/alpha.rs");

    let rx_b = client
        .regex(
            ws_b.path(),
            "beta_vulkan_shader_pipeline",
            RegexOptions {
                path: None,
                glob: None,
                case_insensitive: false,
                limit: 10,
                ..RegexOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(rx_b.len(), 1);

    let outline_a = client.outline(ws_a.path(), "src/alpha.rs").await.unwrap();
    assert!(outline_a
        .iter()
        .any(|s| s.name == "alpha_invoice_settlement"));

    let snippet = client
        .read(ws_a.path(), "src/alpha.rs", 1, 2)
        .await
        .unwrap();
    assert!(snippet.contains("alpha_invoice_settlement"));

    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
    assert!(!discovery_file_path(runtime.path()).exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn live_incremental_watch_indexes_new_file_automatically() {
    let runtime = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    fs::create_dir_all(ws.path().join("src")).unwrap();
    fs::write(
        ws.path().join("src/init.rs"),
        "pub fn initial_bootstrap() -> bool { true }\n",
    )
    .unwrap();

    let daemon = start_daemon(test_daemon_config(runtime.path()), mock_model_pool())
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

    tokio::time::sleep(Duration::from_millis(120)).await;
    fs::write(
        ws.path().join("src/live_added.rs"),
        "/// Live-indexed function detected by incremental watcher\npub fn quantum_flux_capacitor_handler() -> usize { 42 }\n",
    )
    .unwrap();

    let mut found = false;
    for _ in 0..30 {
        tokio::time::sleep(Duration::from_millis(120)).await;
        let hits = client
            .search(
                ws.path(),
                "quantum_flux_capacitor_handler",
                SearchOptions::default(),
            )
            .await
            .unwrap();
        if hits.iter().any(|h| {
            h.path == "src/live_added.rs"
                && h.symbol.as_deref() == Some("quantum_flux_capacitor_handler")
        }) {
            found = true;
            break;
        }
    }
    assert!(
        found,
        "incremental watcher should auto-index src/live_added.rs"
    );

    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_shutdown_unloads_reranker_stops_watcher_and_removes_discovery() {
    let runtime = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    fs::create_dir_all(ws.path().join("src")).unwrap();
    fs::write(
        ws.path().join("src/idle.rs"),
        "pub fn idle_lifecycle_probe() -> u32 { 7 }\n",
    )
    .unwrap();

    let mut cfg = test_daemon_config(runtime.path());
    cfg.reranker_idle_secs = 1;
    cfg.workspace_idle_secs = 1;
    cfg.daemon_idle_secs = 2;

    let daemon = start_daemon(cfg, mock_model_pool()).await.unwrap();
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

    let opts = SearchOptions {
        rerank: true,
        ..SearchOptions::default()
    };
    let _ = client
        .search(ws.path(), "idle_lifecycle_probe", opts)
        .await
        .unwrap();

    let h_before = client.health().await.unwrap();
    assert!(h_before.reranker_loaded, "reranker should be loaded");
    assert_eq!(h_before.active_workspaces.len(), 1);
    assert!(discovery_file_path(runtime.path()).exists());

    tokio::time::sleep(Duration::from_millis(1250)).await;
    let h_mid = client.health().await.unwrap();
    assert!(
        !h_mid.reranker_loaded,
        "reranker should unload after reranker_idle_secs"
    );
    assert!(
        h_mid.active_workspaces.is_empty(),
        "idle workspace and watcher should close after workspace_idle_secs"
    );

    let join_res = tokio::time::timeout(Duration::from_secs(4), daemon.join_handle)
        .await
        .expect("daemon should shut down automatically after daemon_idle_secs");
    join_res.unwrap().unwrap();

    assert!(
        !discovery_file_path(runtime.path()).exists(),
        "daemon.json should be removed on clean idle shutdown"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn orphan_daemon_json_recovery() {
    let runtime = TempDir::new().unwrap();

    let orphan = DaemonDiscoveryInfo {
        pid: 999_999,
        host: "127.0.0.1".into(),
        port: 59_999,
        started_at: 1,
        version: "0.0.0".into(),
        token: "orphan-token".into(),
        binary_fingerprint: None,
    };
    let path = write_discovery_atomic(runtime.path(), &orphan).unwrap();
    assert!(path.exists());

    assert!(DaemonClient::discover_healthy_readonly(runtime.path())
        .await
        .is_none());
    assert!(
        path.exists(),
        "discover_healthy_readonly must not delete daemon.json"
    );

    let discovered = DaemonClient::discover_healthy(runtime.path()).await;
    assert!(discovered.is_none());
    assert!(
        !path.exists(),
        "orphan daemon.json should be removed automatically"
    );

    let daemon = start_daemon(test_daemon_config(runtime.path()), mock_model_pool())
        .await
        .unwrap();
    let (info, client) = DaemonClient::discover_healthy(runtime.path())
        .await
        .expect("healthy daemon should be discovered");
    assert_eq!(info.port, daemon.info.port);
    assert!(client.health().await.unwrap().ok);

    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}

struct EnvVarReset {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

impl Drop for EnvVarReset {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_loopback_bind_requires_explicit_env_override() {
    let _guard = EnvVarReset {
        key: "SMGREP_ALLOW_NON_LOOPBACK",
        prev: std::env::var_os("SMGREP_ALLOW_NON_LOOPBACK"),
    };
    std::env::remove_var("SMGREP_ALLOW_NON_LOOPBACK");

    let runtime = TempDir::new().unwrap();
    let mut cfg = test_daemon_config(runtime.path());
    cfg.host = "0.0.0.0".into();

    let err = match start_daemon(cfg.clone(), mock_model_pool()).await {
        Ok(_) => panic!("non-loopback bind must be rejected by default"),
        Err(e) => e,
    };
    assert!(
        err.to_string().contains("SMGREP_ALLOW_NON_LOOPBACK"),
        "expected error mentioning override env var, got: {err}"
    );
    assert!(
        !discovery_file_path(runtime.path()).exists(),
        "discovery file must not be written when bind host is rejected"
    );

    std::env::set_var("SMGREP_ALLOW_NON_LOOPBACK", "1");
    let daemon = start_daemon(cfg, mock_model_pool())
        .await
        .expect("non-loopback bind should succeed when SMGREP_ALLOW_NON_LOOPBACK=1");
    assert_eq!(daemon.info.host, "0.0.0.0");

    let client = DaemonClient::with_token(
        format!("http://127.0.0.1:{}", daemon.info.port),
        daemon.info.token.clone(),
    );
    assert!(client.health().await.unwrap().ok);

    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn status_detects_stale_and_catches_up_after_offline_edits_preserving_model() {
    let runtime1 = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    fs::create_dir_all(ws.path().join("src")).unwrap();
    fs::write(
        ws.path().join("src/alpha.rs"),
        "pub fn alpha_handler() -> usize { 1 }\n",
    )
    .unwrap();

    let d1 = start_daemon(test_daemon_config(runtime1.path()), mock_model_pool())
        .await
        .unwrap();
    let c1 = DaemonClient::from_info(&d1.info);
    let r1 = c1
        .index(&IndexRequest {
            root: ws.path().to_path_buf(),
            model: Some("nemotron-3.5-embed-q6-1024".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();
    assert_eq!(r1.model, "nemotron-3.5-embed-q6-1024");
    c1.shutdown().await.unwrap();
    d1.join_handle.await.unwrap().unwrap();

    fs::write(
        ws.path().join("src/offline_added.rs"),
        "/// Added while daemon was stopped\npub fn offline_catchup_sentinel() -> bool { true }\n",
    )
    .unwrap();

    let runtime2 = TempDir::new().unwrap();
    let d2 = start_daemon(test_daemon_config(runtime2.path()), mock_model_pool())
        .await
        .unwrap();
    let c2 = DaemonClient::from_info(&d2.info);
    let initial_st = c2.status(ws.path()).await.unwrap();
    assert_eq!(initial_st.model, "nemotron-3.5-embed-q6-1024");
    assert!(
        initial_st.stale_files >= 1,
        "expected stale_files >= 1 after offline edit, got {:?}",
        initial_st
    );

    let mut healed = false;
    for _ in 0..30 {
        tokio::time::sleep(Duration::from_millis(80)).await;
        let st = c2.status(ws.path()).await.unwrap();
        if st.stale_files == 0 && st.indexed_files == 2 {
            healed = true;
            break;
        }
    }
    assert!(healed, "background catch-up did not heal stale index");

    let bare_reindex = c2
        .index(&IndexRequest {
            root: ws.path().to_path_buf(),
            model: None,
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();
    assert_eq!(bare_reindex.model, "nemotron-3.5-embed-q6-1024");

    c2.shutdown().await.unwrap();
    d2.join_handle.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stale_daemon_binary_fingerprint_triggers_clean_shutdown_and_replacement_readiness() {
    let runtime = TempDir::new().unwrap();
    let daemon = start_daemon(test_daemon_config(runtime.path()), mock_model_pool())
        .await
        .unwrap();

    let local_fp = current_binary_fingerprint().expect("current binary fingerprint");
    assert!(!is_daemon_binary_stale(&daemon.info, Some(&local_fp)));
    assert_eq!(
        daemon.info.binary_fingerprint.as_deref(),
        Some(local_fp.as_str())
    );

    let (_, discovered_client) = DaemonClient::discover_healthy(runtime.path())
        .await
        .expect("healthy daemon");
    let health = discovered_client.health().await.unwrap();
    assert_eq!(
        health.binary_fingerprint.as_deref(),
        Some(local_fp.as_str())
    );

    let mut legacy_info = daemon.info.clone();
    legacy_info.binary_fingerprint = None;
    assert!(is_daemon_binary_stale(&legacy_info, Some(&local_fp)));
    assert!(
        !DaemonClient::stop_stale_daemon_if_mismatched(
            runtime.path(),
            &daemon.info,
            &discovered_client,
            Some(&local_fp),
        )
        .await
    );

    let mut stale_info = daemon.info.clone();
    stale_info.binary_fingerprint = Some("1.2.0:1234:1".to_string());
    write_discovery_atomic(runtime.path(), &stale_info).unwrap();

    let replaced = DaemonClient::stop_stale_daemon_if_mismatched(
        runtime.path(),
        &stale_info,
        &discovered_client,
        Some(&local_fp),
    )
    .await;
    assert!(
        replaced,
        "mismatched daemon fingerprint must trigger shutdown"
    );
    assert!(!discovery_file_path(runtime.path()).exists());
    daemon.join_handle.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r2_unindexed_search_and_search_pair_return_error_without_loading_embedder() {
    let runtime = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    fs::create_dir_all(ws.path().join("src")).unwrap();
    fs::write(
        ws.path().join("src/lib.rs"),
        "pub fn alpha() -> usize { 1 }\n",
    )
    .unwrap();

    let pool = Arc::new(ModelPool::with_factories(
        Arc::new(|_| anyhow::bail!("embedder must not load on unindexed workspace")),
        Arc::new(|| anyhow::bail!("reranker must not load on unindexed workspace")),
    ));
    let daemon = start_daemon(test_daemon_config(runtime.path()), Arc::clone(&pool))
        .await
        .unwrap();
    let client = DaemonClient::from_info(&daemon.info);

    let err_default = client
        .search(ws.path(), "alpha", SearchOptions::default())
        .await
        .expect_err("default search on unindexed workspace must return an error");
    assert!(
        err_default
            .to_string()
            .contains("Workspace not yet indexed"),
        "expected 'Workspace not yet indexed' error, got: {err_default}"
    );

    let err_lex = client
        .search(
            ws.path(),
            "alpha",
            SearchOptions {
                mode: SearchMode::Lex,
                ..Default::default()
            },
        )
        .await
        .expect_err("lex search on unindexed workspace must return an error");
    assert!(
        err_lex.to_string().contains("Workspace not yet indexed"),
        "expected 'Workspace not yet indexed' error, got: {err_lex}"
    );

    let err_pair = client
        .search_pair(
            ws.path(),
            "alpha",
            SearchOptions {
                mode: SearchMode::Sem,
                ..Default::default()
            },
            SearchOptions {
                mode: SearchMode::Hybrid,
                ..Default::default()
            },
        )
        .await
        .expect_err("search_pair on unindexed workspace must return an error");
    assert!(
        err_pair.to_string().contains("Workspace not yet indexed"),
        "expected 'Workspace not yet indexed' error, got: {err_pair}"
    );

    assert_eq!(pool.embedder_loads_total(), 0);

    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}
