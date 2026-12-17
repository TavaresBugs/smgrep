//! Testes de integração reais da Etapa 1C:
//! 1. 2 workspaces simultâneos no mesmo daemon (1 única carga de modelo + isolamento de índices)
//! 2. Watch incremental ao vivo (novo arquivo encontrado na busca sem `index` manual)
//! 3. Política de Idle Shutdown (unload de reranker, parada de watcher, shutdown limpo e remoção do daemon.json)
//! 4. Recuperação limpa de `daemon.json` órfão

use smgrep_core::{DaemonDiscoveryInfo, FilesOptions, RegexOptions, SearchOptions};
use smgrep_engine::daemon::{
    current_binary_fingerprint, discovery_file_path, is_daemon_binary_stale, start_daemon,
    write_discovery_atomic, DaemonClient, DaemonConfig, EmbedderFactory, IndexRequest, ModelPool,
    RerankerFactory,
};
use smgrep_engine::embedder::{Embedder, MockEmbedder};
use smgrep_engine::reranker::{MockReranker, Reranker};
use std::fs;
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;

fn mock_model_pool() -> Arc<ModelPool> {
    let emb_factory: EmbedderFactory = Arc::new(|model_id: &str| {
        Ok(Box::new(MockEmbedder::new(model_id, 64)) as Box<dyn Embedder>)
    });
    let rerank_factory: RerankerFactory =
        Arc::new(|| Ok(Box::new(MockReranker) as Box<dyn Reranker>));
    Arc::new(ModelPool::with_factories(emb_factory, rerank_factory))
}

fn test_daemon_config(runtime_dir: &std::path::Path) -> DaemonConfig {
    DaemonConfig {
        host: "127.0.0.1".into(),
        port: 0,
        auto_port_fallback: true,
        runtime_dir: runtime_dir.to_path_buf(),
        debounce_ms: 80,
        daemon_idle_secs: 0,
        reranker_idle_secs: 0,
        workspace_idle_secs: 0,
        idle_check_interval_ms: 100,
        lsp: Default::default(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_workspace_single_model_and_isolation() {
    let runtime = TempDir::new().unwrap();
    let ws_a = TempDir::new().unwrap();
    let ws_b = TempDir::new().unwrap();

    fs::create_dir_all(ws_a.path().join("src")).unwrap();
    fs::create_dir_all(ws_b.path().join("src")).unwrap();

    fs::write(
        ws_a.path().join("src/alpha.rs"),
        "/// Processa faturas de pagamento alpha\npub fn alpha_invoice_settlement(total: u64) -> u64 { total + 1 }\n",
    )
    .unwrap();
    fs::write(
        ws_b.path().join("src/beta.rs"),
        "/// Renderiza malha de shader beta\npub fn beta_vulkan_shader_pipeline(nodes: usize) -> usize { nodes * 2 }\n",
    )
    .unwrap();

    let daemon = start_daemon(test_daemon_config(runtime.path()), mock_model_pool())
        .await
        .unwrap();
    let client = DaemonClient::from_info(&daemon.info);

    // Indexar ambos os workspaces com o mesmo modelo
    let rep_a = client
        .index(&IndexRequest {
            root: ws_a.path().to_path_buf(),
            model: Some("mxbai-xsmall".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();
    let rep_b = client
        .index(&IndexRequest {
            root: ws_b.path().to_path_buf(),
            model: Some("mxbai-xsmall".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();
    assert_eq!(rep_a.files_indexed, 1);
    assert_eq!(rep_b.files_indexed, 1);

    // Confirmar 1 única instância de modelo carregada e 2 workspaces ativos
    let health = client.health().await.unwrap();
    assert_eq!(health.embedder_loads_total, 1);
    assert_eq!(health.loaded_embedders, vec!["mxbai-xsmall".to_string()]);
    assert_eq!(health.active_workspaces.len(), 2);

    // Confirmar isolamento total entre buscas nos dois repositórios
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

    // Validar demais endpoints HTTP multi-repo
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
            model: Some("mxbai-xsmall".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();

    // Criar novo arquivo enquanto o watcher está ativo (sem rodar `index` manual)
    tokio::time::sleep(Duration::from_millis(120)).await;
    fs::write(
        ws.path().join("src/live_added.rs"),
        "/// Nova funcao detectada ao vivo pelo watcher incremental\npub fn quantum_flux_capacitor_handler() -> usize { 42 }\n",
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
        "Watcher incremental deveria indexar src/live_added.rs automaticamente"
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
    cfg.idle_check_interval_ms = 100;

    let daemon = start_daemon(cfg, mock_model_pool()).await.unwrap();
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

    // Ativar o reranker lazy via search(rerank: true)
    let opts = SearchOptions {
        rerank: true,
        ..SearchOptions::default()
    };
    let _ = client
        .search(ws.path(), "idle_lifecycle_probe", opts)
        .await
        .unwrap();

    let h_before = client.health().await.unwrap();
    assert!(h_before.reranker_loaded, "reranker deveria estar carregado");
    assert_eq!(h_before.active_workspaces.len(), 1);
    assert!(discovery_file_path(runtime.path()).exists());

    // Aguardar expiração de reranker_idle_secs (1s) e workspace_idle_secs (1s)
    tokio::time::sleep(Duration::from_millis(1250)).await;
    let h_mid = client.health().await.unwrap();
    assert!(
        !h_mid.reranker_loaded,
        "reranker deveria ter sido descarregado após reranker_idle_secs"
    );
    assert!(
        h_mid.active_workspaces.is_empty(),
        "workspace ocioso e watcher deveriam ter sido encerrados após workspace_idle_secs"
    );

    // Aguardar expiração de daemon_idle_secs (2s) e encerramento limpo
    let join_res = tokio::time::timeout(Duration::from_secs(4), daemon.join_handle)
        .await
        .expect("daemon deveria encerrar automaticamente por daemon_idle_secs");
    join_res.unwrap().unwrap();

    assert!(
        !discovery_file_path(runtime.path()).exists(),
        "daemon.json deveria ter sido removido no shutdown limpo"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn orphan_daemon_json_recovery() {
    let runtime = TempDir::new().unwrap();

    // Gravar daemon.json órfão apontando para PID inexistente e porta morta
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

    // discover_healthy_readonly nunca deve remover daemon.json órfão
    assert!(DaemonClient::discover_healthy_readonly(runtime.path())
        .await
        .is_none());
    assert!(
        path.exists(),
        "discover_healthy_readonly não deveria remover daemon.json"
    );

    // discover_healthy deve detectar órfão, retornar None e limpar o arquivo
    let discovered = DaemonClient::discover_healthy(runtime.path()).await;
    assert!(discovered.is_none());
    assert!(
        !path.exists(),
        "daemon.json órfão deveria ter sido removido automaticamente"
    );

    // Subir daemon real no mesmo runtime_dir e confirmar recuperação limpa
    let daemon = start_daemon(test_daemon_config(runtime.path()), mock_model_pool())
        .await
        .unwrap();
    let (info, client) = DaemonClient::discover_healthy(runtime.path())
        .await
        .expect("daemon saudável deveria ser descoberto");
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

    // 1. Index explicitly with custom model `nemotron-3.5-embed-q6-1024`, then shut daemon down.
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

    // 2. Edit/add files while no daemon/watcher is running.
    fs::write(
        ws.path().join("src/offline_added.rs"),
        "/// Added while daemon was stopped\npub fn offline_catchup_sentinel() -> bool { true }\n",
    )
    .unwrap();

    // 3. Re-open workspace on a new daemon: status/open detects stale file, triggers catch-up
    // in background preserving nemotron-3.5-embed-q6-1024, and bare `model: None` index also reuses it.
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
