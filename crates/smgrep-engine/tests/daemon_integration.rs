//! Multi-workspace daemon integration tests:
//! 1. Shared model loading and per-workspace isolation on one daemon
//! 2. Live incremental watch indexing of newly added files
//! 3. Idle shutdown policy (watcher stop, workspace eviction, discovery file cleanup)
//! 4. Orphan `daemon.json` recovery and binary fingerprint staleness replacement

mod common;

use common::{mock_model_pool, test_daemon_config};
use smgrep_core::{DaemonDiscoveryInfo, FilesOptions, RegexOptions, SearchMode, SearchOptions};
use smgrep_engine::daemon::{
    current_binary_fingerprint, discovery_file_path, is_daemon_binary_stale, start_daemon,
    write_discovery_atomic, DaemonClient, EmbedderFactory, IndexRequest, ModelPool,
};
use smgrep_engine::embedder::{Embedder, MockEmbedder};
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
async fn idle_shutdown_stops_watcher_and_removes_discovery() {
    let runtime = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    fs::create_dir_all(ws.path().join("src")).unwrap();
    fs::write(
        ws.path().join("src/idle.rs"),
        "pub fn idle_lifecycle_probe() -> u32 { 7 }\n",
    )
    .unwrap();

    let mut cfg = test_daemon_config(runtime.path());
    cfg.workspace_idle_secs = 1;
    cfg.daemon_idle_secs = 4;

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

    let _ = client
        .search(ws.path(), "idle_lifecycle_probe", SearchOptions::default())
        .await
        .unwrap();

    let h_before = client.health().await.unwrap();
    assert_eq!(h_before.active_workspaces.len(), 1);
    assert!(discovery_file_path(runtime.path()).exists());

    let deadline = std::time::Instant::now() + Duration::from_millis(2800);
    let h_mid = loop {
        tokio::time::sleep(Duration::from_millis(100)).await;
        let h = client.health().await.unwrap();
        if h.active_workspaces.is_empty() || std::time::Instant::now() >= deadline {
            break h;
        }
    };
    assert!(
        h_mid.active_workspaces.is_empty(),
        "idle workspace and watcher should close after workspace_idle_secs"
    );

    let join_res = tokio::time::timeout(Duration::from_secs(8), daemon.join_handle)
        .await
        .expect("daemon should shut down automatically after daemon_idle_secs");
    join_res.unwrap().unwrap();

    assert!(
        !discovery_file_path(runtime.path()).exists(),
        "daemon.json should be removed on clean idle shutdown"
    );
}

struct SlowEmbedder {
    inner: MockEmbedder,
    delay: Duration,
}

impl Embedder for SlowEmbedder {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    fn embed_documents(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        std::thread::sleep(self.delay);
        self.inner.embed_documents(texts)
    }

    fn embed_query(&mut self, query: &str) -> anyhow::Result<Vec<f32>> {
        self.inner.embed_query(query)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_shutdown_waits_for_long_inflight_request_before_shutting_down() {
    let runtime = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    fs::create_dir_all(ws.path().join("src")).unwrap();
    fs::write(
        ws.path().join("src/inflight.rs"),
        "pub fn inflight_probe() -> u32 { 42 }\n",
    )
    .unwrap();

    let emb_factory: EmbedderFactory = Arc::new(|model_id: &str| {
        Ok(Box::new(SlowEmbedder {
            inner: MockEmbedder::new(model_id, 768),
            delay: Duration::from_millis(1300),
        }) as Box<dyn Embedder>)
    });
    let pool = Arc::new(ModelPool::with_factory(emb_factory));

    let mut cfg = test_daemon_config(runtime.path());
    cfg.daemon_idle_secs = 1;
    cfg.idle_check_interval_ms = 50;

    let daemon = start_daemon(cfg, pool).await.unwrap();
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

    let hits = client
        .search(ws.path(), "inflight_probe", SearchOptions::default())
        .await
        .expect("daemon must stay alive after a long in-flight index request");
    assert!(!hits.is_empty());
    assert!(client.health().await.unwrap().ok);

    let join_res = tokio::time::timeout(Duration::from_secs(5), daemon.join_handle)
        .await
        .expect("daemon should shut down once idle after in-flight work finishes");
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
            model: Some("embeddinggemma-2-q8-768".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();
    assert_eq!(r1.model, "embeddinggemma-2-q8-768");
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
    assert_eq!(initial_st.model, "embeddinggemma-2-q8-768");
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
    assert_eq!(bare_reindex.model, "embeddinggemma-2-q8-768");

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

    let pool = Arc::new(ModelPool::with_factory(Arc::new(|_| {
        anyhow::bail!("embedder must not load on unindexed workspace")
    })));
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

static CLIENT_ENV_LOCK: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();

fn encode_test_header_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for &b in raw.as_bytes() {
        if b == b'%' || !(0x20..0x7f).contains(&b) {
            out.push_str(&format!("%{b:02X}"));
        } else {
            out.push(b as char);
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn p1_25_running_daemon_honors_client_env_overrides_for_verify_and_read() {
    use axum::http::HeaderMap;
    use axum::routing::post;
    use axum::{Json, Router};
    use smgrep_engine::trust::trust_workspace_at;
    use smgrep_engine::verify::{VerifyOptions, VerifyResult};
    use std::collections::HashMap;
    use std::sync::Mutex as StdMutex;
    use std::time::Instant;

    let _env_lock = CLIENT_ENV_LOCK
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await;

    let _guard_trust = EnvVarReset {
        key: "SMGREP_TRUST_FILE",
        prev: std::env::var_os("SMGREP_TRUST_FILE"),
    };
    let _guard_timeout = EnvVarReset {
        key: "SMGREP_VERIFY_TIMEOUT_SECS",
        prev: std::env::var_os("SMGREP_VERIFY_TIMEOUT_SECS"),
    };
    let _guard_ignored = EnvVarReset {
        key: "SMGREP_ALLOW_IGNORED_READ",
        prev: std::env::var_os("SMGREP_ALLOW_IGNORED_READ"),
    };
    let _guard_max_bytes = EnvVarReset {
        key: "SMGREP_MAX_OUTPUT_BYTES",
        prev: std::env::var_os("SMGREP_MAX_OUTPUT_BYTES"),
    };
    let _guard_lmdb = EnvVarReset {
        key: "SMGREP_LMDB_MAP_MB",
        prev: std::env::var_os("SMGREP_LMDB_MAP_MB"),
    };
    let _guard_chunk = EnvVarReset {
        key: "SMGREP_CHUNK_MODE",
        prev: std::env::var_os("SMGREP_CHUNK_MODE"),
    };

    for key in [
        "SMGREP_TRUST_FILE",
        "SMGREP_VERIFY_TIMEOUT_SECS",
        "SMGREP_ALLOW_IGNORED_READ",
        "SMGREP_MAX_OUTPUT_BYTES",
        "SMGREP_LMDB_MAP_MB",
        "SMGREP_CHUNK_MODE",
    ] {
        std::env::remove_var(key);
    }

    let runtime = TempDir::new().unwrap();
    let ws = TempDir::new().unwrap();
    let trust_dir = TempDir::new().unwrap();

    fs::create_dir_all(ws.path().join("src")).unwrap();
    fs::write(
        ws.path().join(".gitignore"),
        "ignored_note.txt\nignored_code.rs\n",
    )
    .unwrap();
    fs::write(
        ws.path().join("ignored_note.txt"),
        "ignored line 1\nignored line 2\n",
    )
    .unwrap();
    fs::write(
        ws.path().join("ignored_code.rs"),
        "pub fn hidden_helper() {}\n",
    )
    .unwrap();
    fs::write(ws.path().join(".env"), "SECRET=123\n").unwrap();

    let mut long_src = String::from("pub fn long_fn() -> usize {\n");
    for i in 0..30 {
        long_src.push_str(&format!("    let item_{i:02}: usize = {i} + 1;\n"));
    }
    long_src.push_str("    item_00\n}\n");
    fs::write(ws.path().join("src/long.rs"), long_src).unwrap();

    let trusted_file = trust_dir.path().join("café").join("trusted.json");
    trust_workspace_at(ws.path(), &trusted_file).unwrap();
    let untrusted_file = trust_dir.path().join("untrusted").join("trusted.json");

    // 1. Start the daemon BEFORE setting client env overrides.
    let daemon = start_daemon(test_daemon_config(runtime.path()), mock_model_pool())
        .await
        .unwrap();
    let client = DaemonClient::from_info(&daemon.info);

    #[cfg(unix)]
    let sleep_cmd = "sleep 3";
    #[cfg(windows)]
    let sleep_cmd = "ping -n 4 127.0.0.1 >nul";

    // Negative security test: HTTP x-smgrep-trust-file header must NEVER override daemon env.
    std::env::set_var("SMGREP_TRUST_FILE", &untrusted_file);
    let raw_http = reqwest::Client::builder().no_proxy().build().unwrap();
    let encoded_trust = encode_test_header_value(&trusted_file.to_string_lossy());
    let encoded_untrusted = encode_test_header_value(&untrusted_file.to_string_lossy());

    let verify_rejected = raw_http
        .post(format!("{}/v1/verify", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-trust-file", &encoded_trust)
        .header("x-smgrep-verify-timeout-secs", "1")
        .json(&serde_json::json!({
            "root": ws.path(),
            "opts": { "command": sleep_cmd, "filter": null }
        }))
        .send()
        .await
        .unwrap();
    let verify_rej_status = verify_rejected.status();
    let verify_rej_body = verify_rejected.text().await.unwrap();
    assert_eq!(
        verify_rej_status,
        reqwest::StatusCode::BAD_REQUEST,
        "x-smgrep-trust-file HTTP header must be ignored and fail untrusted verify; body={verify_rej_body}"
    );
    let verify_rej_lower = verify_rej_body.to_ascii_lowercase();
    assert!(
        verify_rej_lower.contains("trust") || verify_rej_lower.contains("untrusted"),
        "expected trust/untrusted error, got: {verify_rej_body}"
    );

    // Positive daemon-env trust + timeout header test (also sends bogus x-smgrep-trust-file
    // pointing to untrusted_file to prove the header is ignored in both directions).
    std::env::set_var("SMGREP_TRUST_FILE", &trusted_file);
    let start_hdr_verify = Instant::now();
    let verify_resp = raw_http
        .post(format!("{}/v1/verify", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-trust-file", &encoded_untrusted)
        .header("x-smgrep-verify-timeout-secs", "1")
        .json(&serde_json::json!({
            "root": ws.path(),
            "opts": { "command": sleep_cmd, "filter": null }
        }))
        .send()
        .await
        .unwrap();
    let verify_status = verify_resp.status();
    let verify_body = verify_resp.text().await.unwrap();
    assert!(
        verify_status.is_success(),
        "daemon must use its own SMGREP_TRUST_FILE env and ignore x-smgrep-trust-file header; status={verify_status} body={verify_body}"
    );
    let verify_hdr_res: VerifyResult = serde_json::from_str(&verify_body).unwrap();
    assert!(
        !verify_hdr_res.ok,
        "timed-out verify command must report ok=false"
    );
    assert!(
        start_hdr_verify.elapsed() < Duration::from_secs(10),
        "x-smgrep-verify-timeout-secs=1 must bound verify runtime, took {:?}",
        start_hdr_verify.elapsed()
    );
    std::env::remove_var("SMGREP_TRUST_FILE");

    let read_ignored_hdr = raw_http
        .post(format!("{}/v1/read", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-allow-ignored-read", "1")
        .json(&serde_json::json!({
            "root": ws.path(),
            "path": "ignored_note.txt",
            "start_line": 1,
            "end_line": 2
        }))
        .send()
        .await
        .unwrap();
    let read_ignored_status = read_ignored_hdr.status();
    let read_ignored_body = read_ignored_hdr.text().await.unwrap();
    assert!(
        read_ignored_status.is_success(),
        "daemon must honor x-smgrep-allow-ignored-read=1 header for gitignored non-secret file; status={read_ignored_status} body={read_ignored_body}"
    );
    assert!(read_ignored_body.contains("ignored line 1"));
    let read_env_hdr = raw_http
        .post(format!("{}/v1/read", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-allow-ignored-read", "1")
        .json(&serde_json::json!({
            "root": ws.path(),
            "path": ".env",
            "start_line": 1,
            "end_line": 2
        }))
        .send()
        .await
        .unwrap();
    let read_env_status = read_env_hdr.status();
    let read_env_body = read_env_hdr.text().await.unwrap();
    assert_eq!(
        read_env_status,
        reqwest::StatusCode::BAD_REQUEST,
        ".env secret file must remain blocked even with x-smgrep-allow-ignored-read=1; body={read_env_body}"
    );
    assert!(
        read_env_body.contains("secret file"),
        "expected secret file error, got: {read_env_body}"
    );

    let sym_hdr_resp = raw_http
        .post(format!("{}/v1/read-symbol", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-max-output-bytes", "80")
        .json(&serde_json::json!({
            "root": ws.path(),
            "path": "src/long.rs",
            "symbol": "long_fn",
            "start_line": null,
            "max_lines": null
        }))
        .send()
        .await
        .unwrap();
    assert!(sym_hdr_resp.status().is_success());
    let sym_hdr: smgrep_core::ReadSymbolResult = sym_hdr_resp.json().await.unwrap();
    assert!(
        sym_hdr.truncated,
        "x-smgrep-max-output-bytes=80 header must truncate read-symbol output"
    );
    assert!(
        sym_hdr.content.len() <= 80,
        "truncated content len {} exceeded 80",
        sym_hdr.content.len()
    );

    // Explicit header "0" must override daemon's SMGREP_ALLOW_IGNORED_READ=1.
    std::env::set_var("SMGREP_ALLOW_IGNORED_READ", "1");
    let read_denied_hdr = raw_http
        .post(format!("{}/v1/read", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-allow-ignored-read", "0")
        .json(&serde_json::json!({
            "root": ws.path(),
            "path": "ignored_note.txt",
            "start_line": 1,
            "end_line": 2
        }))
        .send()
        .await
        .unwrap();
    let read_denied_status = read_denied_hdr.status();
    let read_denied_body = read_denied_hdr.text().await.unwrap();
    assert_eq!(
        read_denied_status,
        reqwest::StatusCode::BAD_REQUEST,
        "x-smgrep-allow-ignored-read=0 header must override daemon env SMGREP_ALLOW_IGNORED_READ=1; body={read_denied_body}"
    );
    assert!(
        read_denied_body.contains("ignored by workspace rules"),
        "expected ignored file error, got: {read_denied_body}"
    );
    std::env::remove_var("SMGREP_ALLOW_IGNORED_READ");

    // Outline env override checks (default deny, header allow, header deny over env, .env still blocked).
    let outline_default_resp = raw_http
        .post(format!("{}/v1/outline", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .json(&serde_json::json!({
            "root": ws.path(),
            "path": "ignored_code.rs"
        }))
        .send()
        .await
        .unwrap();
    let outline_default_status = outline_default_resp.status();
    let outline_default_body = outline_default_resp.text().await.unwrap();
    assert!(
        !outline_default_status.is_success(),
        "outline must block gitignored file without header; status={outline_default_status} body={outline_default_body}"
    );
    assert!(
        outline_default_body.contains("ignored by workspace rules"),
        "expected ignored by workspace rules error, got: {outline_default_body}"
    );

    let outline_allowed_resp = raw_http
        .post(format!("{}/v1/outline", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-allow-ignored-read", "1")
        .json(&serde_json::json!({
            "root": ws.path(),
            "path": "ignored_code.rs"
        }))
        .send()
        .await
        .unwrap();
    let outline_allowed_status = outline_allowed_resp.status();
    let outline_allowed_body = outline_allowed_resp.text().await.unwrap();
    assert!(
        outline_allowed_status.is_success(),
        "outline must honor x-smgrep-allow-ignored-read=1; status={outline_allowed_status} body={outline_allowed_body}"
    );
    assert!(
        outline_allowed_body.contains("hidden_helper"),
        "expected hidden_helper symbol in outline, got: {outline_allowed_body}"
    );

    std::env::set_var("SMGREP_ALLOW_IGNORED_READ", "1");
    let outline_denied_resp = raw_http
        .post(format!("{}/v1/outline", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-allow-ignored-read", "0")
        .json(&serde_json::json!({
            "root": ws.path(),
            "path": "ignored_code.rs"
        }))
        .send()
        .await
        .unwrap();
    let outline_denied_status = outline_denied_resp.status();
    let outline_denied_body = outline_denied_resp.text().await.unwrap();
    assert!(
        !outline_denied_status.is_success(),
        "x-smgrep-allow-ignored-read=0 must override SMGREP_ALLOW_IGNORED_READ=1 on /v1/outline; body={outline_denied_body}"
    );
    assert!(
        outline_denied_body.contains("ignored by workspace rules"),
        "expected ignored by workspace rules error, got: {outline_denied_body}"
    );
    std::env::remove_var("SMGREP_ALLOW_IGNORED_READ");

    let outline_env_resp = raw_http
        .post(format!("{}/v1/outline", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-allow-ignored-read", "1")
        .json(&serde_json::json!({
            "root": ws.path(),
            "path": ".env"
        }))
        .send()
        .await
        .unwrap();
    let outline_env_status = outline_env_resp.status();
    let outline_env_body = outline_env_resp.text().await.unwrap();
    assert!(
        !outline_env_status.is_success(),
        ".env secret file must remain blocked on /v1/outline even with x-smgrep-allow-ignored-read=1; body={outline_env_body}"
    );
    assert!(
        outline_env_body.contains("secret file"),
        "expected secret file error, got: {outline_env_body}"
    );

    // Client-side header attachment verification against a local header-capture server.
    let captured: Arc<StdMutex<HashMap<String, String>>> = Arc::new(StdMutex::new(HashMap::new()));
    let captured_clone = Arc::clone(&captured);
    let capture_app = Router::new().route(
        "/v1/read",
        post(move |headers: HeaderMap| {
            let store = Arc::clone(&captured_clone);
            async move {
                let mut map = store.lock().unwrap();
                map.clear();
                for (k, v) in headers.iter() {
                    if let Ok(val) = v.to_str() {
                        map.insert(k.as_str().to_string(), val.to_string());
                    }
                }
                Json(serde_json::json!({ "content": "captured" }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let capture_addr = listener.local_addr().unwrap();
    let capture_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, capture_app).await;
    });
    let capture_client = DaemonClient::new(format!("http://{capture_addr}"));

    std::env::set_var("SMGREP_VERIFY_TIMEOUT_SECS", "7");
    std::env::set_var("SMGREP_TRUST_FILE", &trusted_file);
    std::env::set_var("SMGREP_ALLOW_IGNORED_READ", "true");
    std::env::set_var("SMGREP_MAX_OUTPUT_BYTES", "80");
    std::env::set_var("SMGREP_LMDB_MAP_MB", "512");
    std::env::set_var("SMGREP_CHUNK_MODE", "lines65");
    capture_client
        .read(ws.path(), "src/long.rs", 1, 1)
        .await
        .unwrap();
    {
        let hdrs = captured.lock().unwrap();
        assert_eq!(
            hdrs.get("x-smgrep-verify-timeout-secs").map(String::as_str),
            Some("7")
        );
        assert!(
            hdrs.get("x-smgrep-trust-file").is_none(),
            "client must never send x-smgrep-trust-file header"
        );
        assert_eq!(
            hdrs.get("x-smgrep-allow-ignored-read").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            hdrs.get("x-smgrep-max-output-bytes").map(String::as_str),
            Some("80")
        );
        assert_eq!(
            hdrs.get("x-smgrep-lmdb-map-mb").map(String::as_str),
            Some("512")
        );
        assert_eq!(
            hdrs.get("x-smgrep-chunk-mode").map(String::as_str),
            Some("lines65")
        );
    }
    std::env::set_var("SMGREP_ALLOW_IGNORED_READ", "false");
    capture_client
        .read(ws.path(), "src/long.rs", 1, 1)
        .await
        .unwrap();
    {
        let hdrs = captured.lock().unwrap();
        assert_eq!(
            hdrs.get("x-smgrep-allow-ignored-read").map(String::as_str),
            Some("0")
        );
    }
    capture_handle.abort();

    for key in [
        "SMGREP_TRUST_FILE",
        "SMGREP_VERIFY_TIMEOUT_SECS",
        "SMGREP_ALLOW_IGNORED_READ",
        "SMGREP_MAX_OUTPUT_BYTES",
        "SMGREP_LMDB_MAP_MB",
        "SMGREP_CHUNK_MODE",
    ] {
        std::env::remove_var(key);
    }

    // 2. End-to-end DaemonClient verify with SMGREP_TRUST_FILE + SMGREP_VERIFY_TIMEOUT_SECS=1.
    std::env::set_var("SMGREP_TRUST_FILE", &trusted_file);
    std::env::set_var("SMGREP_VERIFY_TIMEOUT_SECS", "1");
    let start_verify = Instant::now();
    let verify_res = client
        .verify(
            ws.path(),
            &VerifyOptions {
                command: Some(sleep_cmd.into()),
                filter: None,
            },
        )
        .await
        .expect("verify should succeed on trust via SMGREP_TRUST_FILE");
    assert!(!verify_res.ok, "verify sleep command should time out");
    assert!(
        start_verify.elapsed() < Duration::from_secs(10),
        "verify timeout=1s was not honored, took {:?}",
        start_verify.elapsed()
    );
    std::env::remove_var("SMGREP_TRUST_FILE");
    std::env::remove_var("SMGREP_VERIFY_TIMEOUT_SECS");

    // 3. End-to-end DaemonClient read with SMGREP_ALLOW_IGNORED_READ.
    assert!(
        client
            .read(ws.path(), "ignored_note.txt", 1, 2)
            .await
            .is_err(),
        "ignored_note.txt must fail before setting SMGREP_ALLOW_IGNORED_READ"
    );
    std::env::set_var("SMGREP_ALLOW_IGNORED_READ", "1");
    let ignored_content = client
        .read(ws.path(), "ignored_note.txt", 1, 2)
        .await
        .expect("ignored_note.txt should succeed when SMGREP_ALLOW_IGNORED_READ=1");
    assert!(ignored_content.contains("ignored line 1"));
    assert!(
        client.read(ws.path(), ".env", 1, 2).await.is_err(),
        ".env must remain blocked even when SMGREP_ALLOW_IGNORED_READ=1"
    );
    std::env::remove_var("SMGREP_ALLOW_IGNORED_READ");

    // 4. End-to-end DaemonClient read_symbol with SMGREP_MAX_OUTPUT_BYTES=80.
    std::env::set_var("SMGREP_MAX_OUTPUT_BYTES", "80");
    let sym_res = client
        .read_symbol(ws.path(), "src/long.rs", "long_fn", None, None)
        .await
        .unwrap();
    assert!(sym_res.truncated, "read_symbol should truncate at 80 bytes");
    assert!(
        sym_res.content.len() <= 80,
        "read_symbol content len {} exceeded 80",
        sym_res.content.len()
    );
    std::env::remove_var("SMGREP_MAX_OUTPUT_BYTES");

    // 5. Raw HTTP header + DaemonClient regex with SMGREP_ALLOW_IGNORED_READ.
    // Raw header proves handle_regex honors x-smgrep-allow-ignored-read without daemon process env.
    let regex_hdr_resp = raw_http
        .post(format!("{}/v1/regex", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-allow-ignored-read", "1")
        .json(&serde_json::json!({
            "root": ws.path(),
            "pattern": "ignored line 1",
            "path": "ignored_note.txt"
        }))
        .send()
        .await
        .unwrap();
    let regex_hdr_status = regex_hdr_resp.status();
    let regex_hdr_body = regex_hdr_resp.text().await.unwrap();
    assert!(
        regex_hdr_status.is_success(),
        "x-smgrep-allow-ignored-read=1 header must allow /v1/regex on ignored_note.txt; status={regex_hdr_status} body={regex_hdr_body}"
    );
    let regex_hdr_hits: Vec<smgrep_core::RegexMatch> =
        serde_json::from_str(&regex_hdr_body).unwrap();
    assert_eq!(regex_hdr_hits.len(), 1);

    assert!(
        client
            .regex(
                ws.path(),
                "ignored line 1",
                RegexOptions {
                    path: Some("ignored_note.txt".into()),
                    ..RegexOptions::default()
                },
            )
            .await
            .is_err(),
        "regex on ignored_note.txt must fail before setting SMGREP_ALLOW_IGNORED_READ"
    );
    std::env::set_var("SMGREP_ALLOW_IGNORED_READ", "1");
    let regex_denied_hdr = raw_http
        .post(format!("{}/v1/regex", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-allow-ignored-read", "0")
        .json(&serde_json::json!({
            "root": ws.path(),
            "pattern": "ignored line 1",
            "path": "ignored_note.txt"
        }))
        .send()
        .await
        .unwrap();
    assert!(
        !regex_denied_hdr.status().is_success(),
        "x-smgrep-allow-ignored-read=0 header must override daemon env SMGREP_ALLOW_IGNORED_READ=1 on /v1/regex"
    );
    let regex_hits = client
        .regex(
            ws.path(),
            "ignored line 1",
            RegexOptions {
                path: Some("ignored_note.txt".into()),
                ..RegexOptions::default()
            },
        )
        .await
        .expect("regex on ignored_note.txt should succeed when SMGREP_ALLOW_IGNORED_READ=1");
    assert_eq!(regex_hits.len(), 1);
    assert!(
        client
            .regex(
                ws.path(),
                "SECRET",
                RegexOptions {
                    path: Some(".env".into()),
                    ..RegexOptions::default()
                },
            )
            .await
            .is_err(),
        ".env must remain blocked for regex even when SMGREP_ALLOW_IGNORED_READ=1"
    );
    std::env::remove_var("SMGREP_ALLOW_IGNORED_READ");

    // 6. Raw HTTP header + DaemonClient index with SMGREP_CHUNK_MODE and SMGREP_LMDB_MAP_MB.
    // 140L fn_alpha + 90L fn_beta (231L total): AST keeps 2 chunks (both <= 150L);
    // Lines65 (max_lines=100) MUST emit at least 3 chunks.
    let ws_idx = TempDir::new().unwrap();
    fs::create_dir_all(ws_idx.path().join("src")).unwrap();
    let mut multi_src = String::from("pub fn fn_alpha() -> usize {\n    let mut s = 0;\n");
    for i in 0..136 {
        multi_src.push_str(&format!("    s += {i};\n"));
    }
    multi_src.push_str("    s\n}\n\npub fn fn_beta() -> usize {\n    let mut t = 0;\n");
    for i in 0..86 {
        multi_src.push_str(&format!("    t += {i};\n"));
    }
    multi_src.push_str("    t\n}\n");
    fs::write(ws_idx.path().join("src/two_fns.rs"), multi_src).unwrap();

    let ast_hdr_resp = raw_http
        .post(format!("{}/v1/index", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-chunk-mode", "ast")
        .header("x-smgrep-lmdb-map-mb", "64")
        .json(&serde_json::json!({
            "root": ws_idx.path(),
            "model": "embeddinggemma-2-q8-768",
            "force": true,
            "switch_model": false
        }))
        .send()
        .await
        .unwrap();
    assert!(ast_hdr_resp.status().is_success());
    let rep_ast: smgrep_engine::store::IndexReport = ast_hdr_resp.json().await.unwrap();

    let l65_hdr_resp = raw_http
        .post(format!("{}/v1/index", daemon.info.base_url()))
        .bearer_auth(&daemon.info.token)
        .header("x-smgrep-chunk-mode", "lines65")
        .header("x-smgrep-lmdb-map-mb", "64")
        .json(&serde_json::json!({
            "root": ws_idx.path(),
            "model": "embeddinggemma-2-q8-768",
            "force": true,
            "switch_model": false
        }))
        .send()
        .await
        .unwrap();
    assert!(l65_hdr_resp.status().is_success());
    let rep_lines65: smgrep_engine::store::IndexReport = l65_hdr_resp.json().await.unwrap();

    assert_eq!(rep_ast.total_chunks, 2, "AST mode should yield 2 fn chunks");
    assert!(
        rep_lines65.total_chunks > rep_ast.total_chunks,
        "x-smgrep-chunk-mode=lines65 header must override running daemon chunk mode (ast={}, lines65={})",
        rep_ast.total_chunks,
        rep_lines65.total_chunks
    );

    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}
