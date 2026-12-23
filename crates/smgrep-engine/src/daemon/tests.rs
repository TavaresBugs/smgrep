use super::discovery::{daemon_start_lock_path, try_acquire_daemon_start_lock};
use super::validate_daemon_bind_host;

#[test]
fn bind_host_validation_enforces_loopback_unless_overridden() {
    for ok_host in [
        "127.0.0.1",
        "127.0.1.1",
        "::1",
        "[::1]",
        "localhost",
        "LOCALHOST",
    ] {
        assert!(
            validate_daemon_bind_host(ok_host, false).is_ok(),
            "expected loopback host '{ok_host}' to be accepted"
        );
    }

    for bad_host in ["0.0.0.0", "::", "192.168.1.25", "example.com", "", "   "] {
        assert!(
            validate_daemon_bind_host(bad_host, false).is_err(),
            "expected non-loopback/invalid host '{bad_host}' to be rejected"
        );
    }

    for override_host in ["0.0.0.0", "192.168.1.25", "::"] {
        assert!(
            validate_daemon_bind_host(override_host, true).is_ok(),
            "expected host '{override_host}' to be accepted when allow_non_loopback=true"
        );
    }
    assert!(validate_daemon_bind_host("   ", true).is_err());
}

#[test]
fn start_lock_prevents_double_acquire_and_recovers_dead_pid() {
    let dir = tempfile::TempDir::new().unwrap();
    let g1 = try_acquire_daemon_start_lock(dir.path())
        .unwrap()
        .expect("first lock acquisition should succeed");
    assert!(
        try_acquire_daemon_start_lock(dir.path()).unwrap().is_none(),
        "second concurrent lock must wait while live PID holds lock"
    );
    drop(g1);
    assert!(
        !daemon_start_lock_path(dir.path()).exists(),
        "RAII guard must clean lockfile on drop"
    );

    let stale_path = daemon_start_lock_path(dir.path());
    std::fs::write(&stale_path, "99999999:1\n").unwrap();
    let g2 = try_acquire_daemon_start_lock(dir.path())
        .unwrap()
        .expect("dead PID lockfile must be recovered");
    drop(g2);
}

#[tokio::test]
async fn p1_23_reranker_loaded_stays_true_during_scoring() {
    use super::pool::ModelPool;
    use crate::reranker::Reranker;
    use std::sync::Arc;
    use std::time::Duration;

    struct SlowReranker(std::sync::Arc<std::sync::atomic::AtomicBool>);
    impl Reranker for SlowReranker {
        fn rerank(
            &mut self,
            _query: &str,
            documents: &[String],
        ) -> anyhow::Result<Vec<(usize, f32)>> {
            std::thread::sleep(Duration::from_millis(80));
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok((0..documents.len()).map(|i| (i, 1.0)).collect())
        }
    }

    let ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ran_clone = Arc::clone(&ran);
    let pool = Arc::new(ModelPool::with_factories(
        Arc::new(|_| anyhow::bail!("unused")),
        Arc::new(move || Ok(Box::new(SlowReranker(Arc::clone(&ran_clone))))),
    ));

    let p = Arc::clone(&pool);
    let task = tokio::spawn(async move { p.rerank_docs("q", &["doc".to_string()]).await });
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(
        pool.try_is_reranker_loaded(),
        "try_is_reranker_loaded must stay true while rerank is executing"
    );
    let out = task.await.unwrap().unwrap();
    assert_eq!(out.len(), 1);
    assert!(ran.load(std::sync::atomic::Ordering::SeqCst));
}

#[tokio::test]
async fn p1_24_stop_stale_daemon_times_out_cleanly_on_hung_server() {
    use super::client::DaemonClient;
    use super::discovery::{current_binary_fingerprint, write_discovery_atomic};
    use smgrep_core::DaemonDiscoveryInfo;
    use std::time::{Duration, Instant};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    // Accept connection and stall forever (simulates hung stale daemon).
    let _stall = tokio::spawn(async move {
        if let Ok((_sock, _)) = listener.accept().await {
            tokio::time::sleep(Duration::from_secs(10)).await;
        }
    });

    let dir = tempfile::TempDir::new().unwrap();
    let info = DaemonDiscoveryInfo {
        pid: 99999999,
        host: "127.0.0.1".into(),
        port: addr.port(),
        version: "0.0.0-old".into(),
        token: "tok".into(),
        started_at: 1,
        binary_fingerprint: Some("old-fp".into()),
    };
    write_discovery_atomic(dir.path(), &info).unwrap();
    let client = DaemonClient::from_info(&info);
    let start = Instant::now();
    let stopped = DaemonClient::stop_stale_daemon_if_mismatched(
        dir.path(),
        &info,
        &client,
        current_binary_fingerprint().as_deref(),
    )
    .await;
    assert!(stopped);
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "stale stop hung for {:?}",
        start.elapsed()
    );
}
