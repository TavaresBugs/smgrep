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
