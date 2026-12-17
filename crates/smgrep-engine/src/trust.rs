//! Out-of-repo workspace trust store (`smgrep trust`), akin to `direnv allow`.
//!
//! Prevents untrusted repositories (or tampered `.smgrep.toml` files) from executing
//! `[verify].commands`, `[lsp.*]` custom servers, auto-detected repo verification scripts,
//! or workspace-local `node_modules/.bin/*` binaries without explicit user authorization.
//!
//! Trust records are stored outside the repository under `~/.cache/smgrep/trusted.json`
//! (overridable via `SMGREP_TRUST_FILE`), bound to the canonical workspace path and the
//! SHA-256 digest of `.smgrep.toml` (or `None` when `.smgrep.toml` is absent).

use crate::embedder::smgrep_cache_root;
use crate::repo_config::{RepoConfig, CONFIG_FILENAME};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use smgrep_core::resolve_workspace_path_checked;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tempfile::NamedTempFile;

pub const TRUST_ENV_OVERRIDE: &str = "SMGREP_TRUST_FILE";
const TRUST_STORE_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TrustRecord {
    #[serde(default)]
    pub config_sha256: Option<String>,
    pub trusted_at_unix: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TrustStoreFile {
    version: u32,
    #[serde(default)]
    entries: BTreeMap<String, TrustRecord>,
}

impl Default for TrustStoreFile {
    fn default() -> Self {
        Self {
            version: TRUST_STORE_VERSION,
            entries: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TrustStatus {
    pub root: String,
    pub trusted: bool,
    pub reason: String,
    pub has_config: bool,
    pub config_sha256: Option<String>,
    pub verify_commands: Vec<String>,
    pub custom_lsp_servers: Vec<String>,
}

/// Resolves the out-of-repo trust store path (`SMGREP_TRUST_FILE` > `~/.cache/smgrep/trusted.json`).
pub fn trust_store_path() -> Result<PathBuf> {
    if let Ok(raw) = std::env::var(TRUST_ENV_OVERRIDE) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let cache_root = smgrep_cache_root()
        .context("Cannot resolve user home directory for workspace trust store (~/.cache/smgrep/trusted.json).")?;
    Ok(cache_root.join("trusted.json"))
}

/// Computes the SHA-256 hex digest of `.smgrep.toml` inside `canon_root`, or `None` if absent.
/// Rejects symlinks that escape `canon_root`.
pub fn compute_config_sha256(canon_root: &Path) -> Result<Option<String>> {
    let raw_cfg = canon_root.join(CONFIG_FILENAME);
    match fs::symlink_metadata(&raw_cfg) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(e).with_context(|| {
                format!("Failed to inspect {} for trust check", raw_cfg.display())
            });
        }
        Ok(_) => {}
    }

    let checked = resolve_workspace_path_checked(canon_root, CONFIG_FILENAME)
        .context("Blocked .smgrep.toml symlink escaping workspace root")?;
    let bytes = fs::read(&checked)
        .with_context(|| format!("Failed to read {} for trust check", checked.display()))?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let hex = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    Ok(Some(hex))
}

fn canonical_root_key(workspace_root: &Path) -> Result<(PathBuf, String)> {
    let canon = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
    let key = canon.to_string_lossy().to_string();
    Ok((canon, key))
}

fn read_store(trust_file: &Path) -> Result<TrustStoreFile> {
    match fs::read(trust_file) {
        Ok(bytes) => {
            if bytes.is_empty() {
                return Ok(TrustStoreFile::default());
            }
            let parsed: TrustStoreFile = serde_json::from_slice(&bytes).with_context(|| {
                format!(
                    "Corrupted workspace trust store at {}",
                    trust_file.display()
                )
            })?;
            Ok(parsed)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(TrustStoreFile::default()),
        Err(e) => Err(e).with_context(|| {
            format!(
                "Failed to read workspace trust store {}",
                trust_file.display()
            )
        }),
    }
}

fn write_store_atomic(trust_file: &Path, store: &TrustStoreFile) -> Result<()> {
    let parent = trust_file
        .parent()
        .context("Trust store path must have a parent directory")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("Failed to create trust directory {}", parent.display()))?;
    let payload = serde_json::to_vec_pretty(store)?;

    let mut tmp = NamedTempFile::new_in(parent)
        .with_context(|| format!("Failed to create temp trust file in {}", parent.display()))?;
    tmp.write_all(&payload)?;
    tmp.as_file().sync_all()?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(tmp.path(), fs::Permissions::from_mode(0o600))?;
    }

    tmp.persist(trust_file)
        .map_err(|e| anyhow::anyhow!("Failed to persist {}: {}", trust_file.display(), e.error))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(trust_file, fs::Permissions::from_mode(0o600))?;
    }

    Ok(())
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn build_status(canon_root: &Path, key: String, trust_file: &Path) -> Result<TrustStatus> {
    let config_sha256 = compute_config_sha256(canon_root)?;
    let cfg = RepoConfig::load(canon_root);
    let custom_lsp_servers = cfg
        .lsp_servers
        .iter()
        .map(|(name, spec)| {
            if spec.args.is_empty() {
                format!("{name}: {}", spec.command)
            } else {
                format!("{name}: {} {}", spec.command, spec.args.join(" "))
            }
        })
        .collect();

    let store = read_store(trust_file)?;
    let (trusted, reason) = match store.entries.get(&key) {
        None => (false, "not trusted yet".to_string()),
        Some(rec) if rec.config_sha256 == config_sha256 => (true, "trusted".to_string()),
        Some(_) => (
            false,
            ".smgrep.toml changed since last approval".to_string(),
        ),
    };

    Ok(TrustStatus {
        root: key,
        trusted,
        reason,
        has_config: config_sha256.is_some(),
        config_sha256,
        verify_commands: cfg.verify_commands,
        custom_lsp_servers,
    })
}

/// Grants explicit trust to `workspace_root` using the default trust store.
pub fn trust_workspace(workspace_root: &Path) -> Result<TrustStatus> {
    let path = trust_store_path()?;
    trust_workspace_at(workspace_root, &path)
}

/// Grants explicit trust to `workspace_root` in `trust_file`, recording `.smgrep.toml` SHA-256.
pub fn trust_workspace_at(workspace_root: &Path, trust_file: &Path) -> Result<TrustStatus> {
    let (canon_root, key) = canonical_root_key(workspace_root)?;
    let config_sha256 = compute_config_sha256(&canon_root)?;
    let mut store = read_store(trust_file)?;
    store.entries.insert(
        key.clone(),
        TrustRecord {
            config_sha256,
            trusted_at_unix: now_unix_secs(),
        },
    );
    write_store_atomic(trust_file, &store)?;
    build_status(&canon_root, key, trust_file)
}

/// Revokes trust for `workspace_root` in the default trust store.
pub fn untrust_workspace(workspace_root: &Path) -> Result<bool> {
    let path = trust_store_path()?;
    untrust_workspace_at(workspace_root, &path)
}

/// Revokes trust for `workspace_root` in `trust_file`.
pub fn untrust_workspace_at(workspace_root: &Path, trust_file: &Path) -> Result<bool> {
    let (_, key) = canonical_root_key(workspace_root)?;
    let mut store = read_store(trust_file)?;
    let removed = store.entries.remove(&key).is_some();
    if removed {
        write_store_atomic(trust_file, &store)?;
    }
    Ok(removed)
}

/// Returns current trust status for `workspace_root` from the default trust store.
pub fn workspace_trust_status(workspace_root: &Path) -> Result<TrustStatus> {
    let path = trust_store_path()?;
    workspace_trust_status_at(workspace_root, &path)
}

/// Returns current trust status for `workspace_root` from `trust_file`.
pub fn workspace_trust_status_at(workspace_root: &Path, trust_file: &Path) -> Result<TrustStatus> {
    let (canon_root, key) = canonical_root_key(workspace_root)?;
    build_status(&canon_root, key, trust_file)
}

/// Lists all trusted workspaces from the default trust store.
pub fn list_trusted_workspaces() -> Result<Vec<(String, TrustRecord)>> {
    let path = trust_store_path()?;
    list_trusted_workspaces_at(&path)
}

/// Lists all trusted workspaces from `trust_file`.
pub fn list_trusted_workspaces_at(trust_file: &Path) -> Result<Vec<(String, TrustRecord)>> {
    let store = read_store(trust_file)?;
    Ok(store.entries.into_iter().collect())
}

/// Enforces that `workspace_root` is explicitly trusted and its `.smgrep.toml` matches the
/// approved SHA-256 digest.
pub fn check_workspace_trust(workspace_root: &Path) -> Result<()> {
    let path = trust_store_path()?;
    check_workspace_trust_at(workspace_root, &path)
}

/// Enforces workspace trust against an explicit `trust_file`.
pub fn check_workspace_trust_at(workspace_root: &Path, trust_file: &Path) -> Result<()> {
    let status = workspace_trust_status_at(workspace_root, trust_file)?;
    if status.trusted {
        return Ok(());
    }
    if status.reason.contains("changed") {
        bail!(
            "Workspace trust for '{}' is stale because .smgrep.toml changed. Review .smgrep.toml and re-run: smgrep trust --root \"{}\"",
            status.root,
            status.root
        );
    }
    bail!(
        "Workspace '{}' is not trusted to run repository commands or local binaries (.smgrep.toml / verify / node_modules/.bin). Review .smgrep.toml and run: smgrep trust --root \"{}\"",
        status.root,
        status.root
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn trust_requires_explicit_approval_and_invalidates_on_config_change() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        fs::create_dir_all(&ws).unwrap();
        let trust_file = dir.path().join("cache/trusted.json");

        // Untrusted initially
        let err = check_workspace_trust_at(&ws, &trust_file)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not trusted"), "err={err}");

        // Grant trust with no .smgrep.toml yet
        let st = trust_workspace_at(&ws, &trust_file).unwrap();
        assert!(st.trusted);
        assert!(!st.has_config);
        check_workspace_trust_at(&ws, &trust_file).unwrap();

        // Creating .smgrep.toml invalidates previous trust
        fs::write(
            ws.join(".smgrep.toml"),
            "[verify]\ncommands = [\"echo ok\"]\n",
        )
        .unwrap();
        let stale_err = check_workspace_trust_at(&ws, &trust_file)
            .unwrap_err()
            .to_string();
        assert!(stale_err.contains("stale"), "err={stale_err}");

        // Re-trusting captures the new digest
        let st2 = trust_workspace_at(&ws, &trust_file).unwrap();
        assert!(st2.trusted);
        assert!(st2.has_config);
        assert!(st2.config_sha256.is_some());
        check_workspace_trust_at(&ws, &trust_file).unwrap();

        // Modifying .smgrep.toml invalidates trust again
        fs::write(ws.join(".smgrep.toml"), "[verify]\ncommands = [\"id\"]\n").unwrap();
        assert!(check_workspace_trust_at(&ws, &trust_file).is_err());

        // Re-trust then revoke
        trust_workspace_at(&ws, &trust_file).unwrap();
        assert!(untrust_workspace_at(&ws, &trust_file).unwrap());
        assert!(!untrust_workspace_at(&ws, &trust_file).unwrap());
        assert!(check_workspace_trust_at(&ws, &trust_file).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn external_smgrep_toml_symlink_is_blocked_during_trust_check() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        fs::create_dir_all(&ws).unwrap();
        let outside = dir.path().join("outside.toml");
        fs::write(&outside, "[verify]\ncommands = [\"id\"]\n").unwrap();
        std::os::unix::fs::symlink(&outside, ws.join(".smgrep.toml")).unwrap();

        let trust_file = dir.path().join("trusted.json");
        let err = trust_workspace_at(&ws, &trust_file)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Blocked .smgrep.toml symlink"), "err={err}");
    }
}
