//! Runtime directory resolution, `daemon.json` discovery, PID locks, and binary staleness checks.

use crate::lsp::LspBridgeConfig;
use anyhow::{Context, Result};
use smgrep_core::DaemonDiscoveryInfo;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DEFAULT_DAEMON_HOST: &str = "127.0.0.1";
pub const DEFAULT_DAEMON_PORT: u16 = 4444;
pub const DEFAULT_DAEMON_IDLE_SECS: u64 = 1800;
pub const DEFAULT_RERANKER_IDLE_SECS: u64 = 300;
pub const DEFAULT_EMBEDDER_IDLE_SECS: u64 = 600;
pub const DEFAULT_WORKSPACE_IDLE_SECS: u64 = 600;
pub const DEFAULT_DEBOUNCE_MS: u64 = 250;

/// Runtime configuration for the multi-repository daemon.
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub host: String,
    pub port: u16,
    pub auto_port_fallback: bool,
    pub runtime_dir: PathBuf,
    pub debounce_ms: u64,
    pub daemon_idle_secs: u64,
    pub reranker_idle_secs: u64,
    pub workspace_idle_secs: u64,
    pub idle_check_interval_ms: u64,
    pub lsp: LspBridgeConfig,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        let host = std::env::var("SMGREP_HOST").unwrap_or_else(|_| DEFAULT_DAEMON_HOST.into());
        let port = std::env::var("SMGREP_PORT")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(DEFAULT_DAEMON_PORT);
        Self {
            host,
            port,
            auto_port_fallback: true,
            runtime_dir: default_runtime_dir(),
            debounce_ms: DEFAULT_DEBOUNCE_MS,
            daemon_idle_secs: DEFAULT_DAEMON_IDLE_SECS,
            reranker_idle_secs: DEFAULT_RERANKER_IDLE_SECS,
            workspace_idle_secs: DEFAULT_WORKSPACE_IDLE_SECS,
            idle_check_interval_ms: 1000,
            lsp: LspBridgeConfig::default(),
        }
    }
}

/// Default cross-platform runtime directory for `daemon.json`.
pub fn default_runtime_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("SMGREP_RUNTIME_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local).join("smgrep");
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Caches")
                .join("smgrep");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("smgrep");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".cache").join("smgrep");
    }
    std::env::temp_dir().join("smgrep")
}

pub fn discovery_file_path(runtime_dir: &Path) -> PathBuf {
    runtime_dir.join("daemon.json")
}

/// Generates a cryptographically random 32-byte token (64 hex chars) via `OsRng`.
pub fn generate_auth_token() -> String {
    use rand::RngCore;
    let mut bytes = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Constant-time comparison for Bearer tokens.
pub(super) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Atomically writes `daemon.json` with `0600` permissions on Unix (owner-only read/write).
pub fn write_discovery_atomic(runtime_dir: &Path, info: &DaemonDiscoveryInfo) -> Result<PathBuf> {
    std::fs::create_dir_all(runtime_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(runtime_dir, std::fs::Permissions::from_mode(0o700))
            .with_context(|| {
                format!(
                    "Refusing to write daemon token: failed to set 0700 permissions on runtime_dir '{}'",
                    runtime_dir.display()
                )
            })?;
    }

    let target = discovery_file_path(runtime_dir);
    let tmp = runtime_dir.join(format!("daemon.json.tmp.{}", info.pid));
    let payload = serde_json::to_vec(info)?;

    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(&payload)?;
        f.sync_all()?;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(&tmp, payload)?;
    }

    std::fs::rename(&tmp, &target)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(target)
}

pub fn read_discovery(runtime_dir: &Path) -> Option<DaemonDiscoveryInfo> {
    let path = discovery_file_path(runtime_dir);
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

pub fn remove_discovery_if_pid(runtime_dir: &Path, pid: u32) {
    let path = discovery_file_path(runtime_dir);
    if let Some(info) = read_discovery(runtime_dir) {
        if info.pid == pid {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub fn remove_discovery_force(runtime_dir: &Path) {
    let _ = std::fs::remove_file(discovery_file_path(runtime_dir));
}

/// Checks cheaply whether OS process `pid` still exists.
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
    #[cfg(windows)]
    {
        let filter = format!("PID eq {pid}");
        let pid_token = format!("\"{pid}\"");
        std::process::Command::new("tasklist")
            .args(["/FI", &filter, "/FO", "CSV", "/NH"])
            .output()
            .map(|out| {
                out.status.success() && String::from_utf8_lossy(&out.stdout).contains(&pid_token)
            })
            .unwrap_or(false)
    }
}

pub(super) fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(super) fn resolve_current_exe_clean() -> Result<PathBuf> {
    let exe_raw =
        std::env::current_exe().context("Could not locate current smgrep binary for auto-start")?;
    if !exe_raw.exists() {
        let s = exe_raw.to_string_lossy();
        if let Some(clean) = s.strip_suffix(" (deleted)") {
            let candidate = PathBuf::from(clean);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Ok(exe_raw)
}

/// Fingerprint of the on-disk `smgrep` executable used to detect stale background daemons.
pub fn current_binary_fingerprint() -> Option<String> {
    let exe = resolve_current_exe_clean().ok()?;
    let meta = std::fs::metadata(&exe).ok()?;
    let len = meta.len();
    let modified_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Some(format!(
        "{}:{}:{}",
        env!("CARGO_PKG_VERSION"),
        len,
        modified_ns
    ))
}

/// Returns `true` when `info` belongs to an older or different `smgrep` executable build.
pub fn is_daemon_binary_stale(info: &DaemonDiscoveryInfo, local_fp: Option<&str>) -> bool {
    let Some(expected) = local_fp else {
        return false;
    };
    info.binary_fingerprint.as_deref() != Some(expected)
}

pub(super) fn is_connection_refused_error(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(io_err) = e.downcast_ref::<std::io::Error>() {
            if io_err.kind() == std::io::ErrorKind::ConnectionRefused {
                return true;
            }
        }
        cur = e.source();
    }
    false
}

pub(super) struct DaemonStartLockGuard {
    path: PathBuf,
}

impl Drop for DaemonStartLockGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub(super) fn daemon_start_lock_path(runtime_dir: &Path) -> PathBuf {
    runtime_dir.join("daemon.start.lock")
}

fn is_stale_daemon_start_lock(lock_path: &Path) -> bool {
    if let Ok(raw) = std::fs::read_to_string(lock_path) {
        if let Some((pid_str, _)) = raw.trim().split_once(':') {
            if let Ok(pid) = pid_str.parse::<u32>() {
                if !is_pid_alive(pid) {
                    return true;
                }
            }
        }
    }
    std::fs::metadata(lock_path)
        .and_then(|m| m.modified())
        .and_then(|t| t.elapsed().map_err(std::io::Error::other))
        .is_ok_and(|age| age > Duration::from_secs(15))
}

pub(super) fn try_acquire_daemon_start_lock(
    runtime_dir: &Path,
) -> Result<Option<DaemonStartLockGuard>> {
    use std::io::Write;
    std::fs::create_dir_all(runtime_dir)?;
    let lock_path = daemon_start_lock_path(runtime_dir);
    for attempt in 0..2 {
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut file) => {
                let _ = writeln!(file, "{}:{}", std::process::id(), unix_now_secs());
                return Ok(Some(DaemonStartLockGuard { path: lock_path }));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if attempt == 0 && is_stale_daemon_start_lock(&lock_path) {
                    let _ = std::fs::remove_file(&lock_path);
                    continue;
                }
                return Ok(None);
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(None)
}

fn prepend_env_paths(var: &str, dirs: &[PathBuf]) -> Option<String> {
    let mut parts: Vec<String> = dirs
        .iter()
        .filter(|d| d.is_dir())
        .map(|d| d.display().to_string())
        .collect();
    if parts.is_empty() {
        return None;
    }
    if let Ok(existing) = std::env::var(var) {
        if !existing.is_empty() {
            parts.push(existing);
        }
    }
    #[cfg(windows)]
    let sep = if var.eq_ignore_ascii_case("PATH") {
        ";"
    } else {
        ":"
    };
    #[cfg(not(windows))]
    let sep = ":";
    Some(parts.join(sep))
}

pub(super) fn apply_runtime_env_to_command(
    cmd: &mut std::process::Command,
    exe_dir: Option<&Path>,
) {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let mut bin_dirs = Vec::new();
    let mut lib_dirs = Vec::new();

    if let Some(dir) = exe_dir {
        if !dir.as_os_str().is_empty() {
            lib_dirs.push(dir.to_path_buf());
        }
    }
    if let Some(h) = home {
        let cache_bin = h.join(".cache/smgrep/bin");
        let cache_lib = h.join(".cache/smgrep/lib");
        bin_dirs.push(cache_bin.clone());
        lib_dirs.push(cache_bin);
        lib_dirs.push(cache_lib);
    }

    if let Some(val) = prepend_env_paths("PATH", &bin_dirs) {
        cmd.env("PATH", val);
    }
    if let Some(val) = prepend_env_paths("LD_LIBRARY_PATH", &lib_dirs) {
        cmd.env("LD_LIBRARY_PATH", val);
    }
}
