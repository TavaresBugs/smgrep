//! Filtered verification runner (`smgrep verify` / `smg.verify`).
//!
//! Reads `[verify].commands` from `.smgrep.toml` (or auto-detects stack defaults)
//! and filters stdout/stderr down to summary lines, compiler errors, and failed tests.

use crate::repo_config::{detect_stacks, RepoConfig};
use crate::trust::{check_workspace_trust_at, trust_store_path};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const MAX_OUTPUT_LINES_PER_STEP: usize = 35;
pub const DEFAULT_VERIFY_TIMEOUT: Duration = Duration::from_secs(300);
pub const MAX_VERIFY_RAW_BYTES: usize = 256 * 1024;

pub fn resolve_verify_timeout_from_str(raw: Option<&str>) -> Duration {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&secs| secs >= 1)
        .map(Duration::from_secs)
        .unwrap_or(DEFAULT_VERIFY_TIMEOUT)
}

pub fn verify_timeout_from_env() -> Duration {
    let raw = std::env::var("SMGREP_VERIFY_TIMEOUT_SECS").ok();
    resolve_verify_timeout_from_str(raw.as_deref())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifyOptions {
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub filter: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifyStep {
    pub command: String,
    pub ok: bool,
    pub exit_code: i32,
    pub lines: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifyResult {
    pub ok: bool,
    pub steps: Vec<VerifyStep>,
    pub text: String,
}

/// Runs configured or auto-detected verification commands and returns compact filtered output.
///
/// Requires explicit workspace trust (`smgrep trust`) whenever commands come from `.smgrep.toml`
/// or repository auto-detection (`opts.command.is_none()`).
pub fn run_verify(workspace_root: &Path, opts: &VerifyOptions) -> Result<VerifyResult> {
    let trust_file = trust_store_path()?;
    run_verify_with_trust_file(workspace_root, opts, &trust_file)
}

/// Runs verification commands while validating repository trust against an explicit `trust_file`.
pub fn run_verify_with_trust_file(
    workspace_root: &Path,
    opts: &VerifyOptions,
    trust_file: &Path,
) -> Result<VerifyResult> {
    run_verify_with_limits(
        workspace_root,
        opts,
        trust_file,
        verify_timeout_from_env(),
        MAX_VERIFY_RAW_BYTES,
    )
}

/// Runs verification commands with optional per-request trust file and timeout overrides.
pub fn run_verify_with_overrides(
    workspace_root: &Path,
    opts: &VerifyOptions,
    trust_file: Option<&Path>,
    timeout_secs: Option<u64>,
) -> Result<VerifyResult> {
    let resolved_trust = match trust_file {
        Some(p) => p.to_path_buf(),
        None => trust_store_path()?,
    };
    let resolved_timeout = timeout_secs
        .filter(|&s| s >= 1)
        .map(Duration::from_secs)
        .unwrap_or_else(verify_timeout_from_env);
    run_verify_with_limits(
        workspace_root,
        opts,
        &resolved_trust,
        resolved_timeout,
        MAX_VERIFY_RAW_BYTES,
    )
}

fn run_verify_with_limits(
    workspace_root: &Path,
    opts: &VerifyOptions,
    trust_file: &Path,
    timeout: Duration,
    max_raw_bytes: usize,
) -> Result<VerifyResult> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
    check_workspace_trust_at(&canon_root, trust_file)?;
    let cfg = RepoConfig::load(&canon_root);

    let base_commands: Vec<String> = if let Some(ref single) = opts.command {
        let trimmed = single.trim();
        if trimmed.is_empty() {
            bail!("smg.verify: command cannot be empty.");
        }
        vec![trimmed.to_string()]
    } else if !cfg.verify_commands.is_empty() {
        cfg.verify_commands
    } else {
        auto_detect_verify_commands(&canon_root)
    };

    let commands: Vec<String> = if let Some(ref f) = opts.filter {
        let q = f.trim().to_ascii_lowercase();
        if q.is_empty() {
            base_commands
        } else {
            let filtered: Vec<String> = base_commands
                .iter()
                .filter(|c| c.to_ascii_lowercase().contains(&q))
                .cloned()
                .collect();
            if filtered.is_empty() {
                bail!(
                    "No verify command matched filter '{}'. Available: {}",
                    f.trim(),
                    base_commands.join("; ")
                );
            }
            filtered
        }
    } else {
        base_commands
    };

    if commands.is_empty() {
        bail!("No verify commands configured in .smgrep.toml or auto-detected for this workspace.");
    }

    let mut steps = Vec::with_capacity(commands.len());
    let mut all_ok = true;
    let mut rendered = Vec::new();

    for cmd_str in commands {
        let output = run_shell_command_bounded(&canon_root, &cmd_str, timeout, max_raw_bytes)?;
        let code = output.exit_code;
        let ok = output.ok;
        all_ok = all_ok && ok;

        let mut combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        if output.timed_out {
            combined.push_str(&format!(
                "\nverify error: command timed out after {}s and was terminated",
                timeout.as_secs().max(1)
            ));
        }
        if output.truncated {
            combined.push_str(&format!(
                "\nverify warning: output capped at {} KiB raw bytes per stream",
                max_raw_bytes / 1024
            ));
        }
        let lines = filter_verify_lines(&combined, ok);
        let badge = if ok { "OK" } else { "FAIL" };
        rendered.push(format!("[{badge}] {cmd_str}"));
        for l in &lines {
            rendered.push(format!("  {l}"));
        }
        steps.push(VerifyStep {
            command: cmd_str,
            ok,
            exit_code: code,
            lines,
        });
    }

    rendered.push(format!("VERIFY {}", if all_ok { "PASS" } else { "FAIL" }));

    Ok(VerifyResult {
        ok: all_ok,
        steps,
        text: rendered.join("\n"),
    })
}

fn auto_detect_verify_commands(root: &Path) -> Vec<String> {
    let stacks = detect_stacks(root);
    let mut cmds = Vec::new();
    if stacks.iter().any(|s| s == "rust") {
        cmds.push("cargo test --workspace --no-fail-fast".into());
    }
    if stacks.iter().any(|s| s == "node" || s == "typescript") {
        if root.join("scripts/verify-compact.mjs").is_file() {
            cmds.push("node scripts/verify-compact.mjs --changed".into());
        } else {
            if root.join("node_modules/.bin/tsc").is_file() {
                cmds.push("./node_modules/.bin/tsc --noEmit --pretty false".into());
            }
            if root.join("node_modules/.bin/vitest").is_file() {
                cmds.push("./node_modules/.bin/vitest run --reporter=dot".into());
            }
        }
    }
    if stacks.iter().any(|s| s == "python") {
        cmds.push("pytest -q".into());
    }
    if stacks.iter().any(|s| s == "go") {
        cmds.push("go test ./...".into());
    }
    cmds
}

struct BoundedOutput {
    ok: bool,
    exit_code: i32,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    timed_out: bool,
    truncated: bool,
}

fn spawn_capped_reader<R: Read + Send + 'static>(
    mut stream: R,
    max_bytes: usize,
) -> thread::JoinHandle<(Vec<u8>, bool)> {
    thread::spawn(move || {
        let head_cap = max_bytes / 4;
        let tail_cap = max_bytes - head_cap;
        let mut head: Vec<u8> = Vec::with_capacity(head_cap.min(8192));
        let mut tail: VecDeque<u8> = VecDeque::with_capacity(tail_cap.min(8192));
        let mut omitted: u64 = 0;
        let mut buf = [0u8; 8192];

        loop {
            match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let mut slice = &buf[..n];
                    if head.len() < head_cap {
                        let take = (head_cap - head.len()).min(slice.len());
                        head.extend_from_slice(&slice[..take]);
                        slice = &slice[take..];
                    }
                    if !slice.is_empty() {
                        if tail_cap == 0 {
                            omitted = omitted.saturating_add(slice.len() as u64);
                        } else if slice.len() >= tail_cap {
                            let drop_existing = tail.len() as u64;
                            let drop_new = (slice.len() - tail_cap) as u64;
                            omitted = omitted
                                .saturating_add(drop_existing)
                                .saturating_add(drop_new);
                            tail.clear();
                            tail.extend(&slice[slice.len() - tail_cap..]);
                        } else {
                            let overflow = (tail.len() + slice.len()).saturating_sub(tail_cap);
                            if overflow > 0 {
                                tail.drain(..overflow);
                                omitted = omitted.saturating_add(overflow as u64);
                            }
                            tail.extend(slice);
                        }
                    }
                }
                Err(_) => break,
            }
        }

        if omitted == 0 {
            head.extend(tail);
            return (head, false);
        }

        if max_bytes == 0 {
            return (Vec::new(), true);
        }

        let base_omitted = omitted;
        let mut drop_total = 0usize;
        let mut marker = Vec::new();
        for _ in 0..4 {
            let total_omitted = base_omitted.saturating_add(drop_total as u64);
            marker = format!("\n[... omitted {total_omitted} bytes ...]\n").into_bytes();
            let needed = (head.len() + tail.len() + marker.len()).saturating_sub(max_bytes);
            if needed == drop_total {
                break;
            }
            drop_total = needed;
        }

        if marker.len() > max_bytes {
            head.extend(tail);
            head.truncate(max_bytes);
            return (head, true);
        }

        let tail_drop = drop_total.min(tail.len());
        tail.drain(..tail_drop);
        let head_drop = drop_total.saturating_sub(tail_drop);
        head.truncate(head.len().saturating_sub(head_drop));

        let mut out = Vec::with_capacity(head.len() + marker.len() + tail.len());
        out.extend_from_slice(&head);
        out.extend_from_slice(&marker);
        out.extend(tail);
        debug_assert!(out.len() <= max_bytes);
        (out, true)
    })
}

fn kill_process_group(child: &mut Child) {
    let pid = child.id();
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-KILL", "--", &format!("-{pid}")])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
}

fn run_shell_command_bounded(
    cwd: &Path,
    cmd_str: &str,
    timeout: Duration,
    max_raw_bytes: usize,
) -> Result<BoundedOutput> {
    #[cfg(windows)]
    let mut cmd = {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        let mut c = Command::new("cmd");
        c.args(["/C", cmd_str])
            .creation_flags(CREATE_NEW_PROCESS_GROUP);
        c
    };
    #[cfg(not(windows))]
    let mut cmd = {
        use std::os::unix::process::CommandExt;
        let mut c = Command::new("sh");
        c.args(["-lc", cmd_str]).process_group(0);
        c
    };

    let mut child = cmd
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("Failed to execute verify command: {cmd_str}"))?;

    let stdout_handle = child
        .stdout
        .take()
        .map(|s| spawn_capped_reader(s, max_raw_bytes));
    let stderr_handle = child
        .stderr
        .take()
        .map(|s| spawn_capped_reader(s, max_raw_bytes));

    let start = Instant::now();
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed() >= timeout {
                    timed_out = true;
                    kill_process_group(&mut child);
                    break child.wait().with_context(|| {
                        format!("Failed waiting on timed-out verify command: {cmd_str}")
                    })?;
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(err) => {
                kill_process_group(&mut child);
                let _ = child.wait();
                return Err(err)
                    .with_context(|| format!("Failed waiting on verify command: {cmd_str}"));
            }
        }
    };

    let (stdout, out_trunc) = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let (stderr, err_trunc) = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    Ok(BoundedOutput {
        ok: !timed_out && status.success(),
        exit_code: if timed_out {
            -1
        } else {
            status.code().unwrap_or(-1)
        },
        stdout,
        stderr,
        timed_out,
        truncated: out_trunc || err_trunc,
    })
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                let _ = chars.next();
                for inner in chars.by_ref() {
                    if inner.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

fn filter_verify_lines(raw: &str, ok: bool) -> Vec<String> {
    let cleaned: Vec<String> = raw
        .lines()
        .map(strip_ansi)
        .map(|l| l.trim_end().to_string())
        .filter(|l| !l.trim().is_empty())
        .collect();

    if ok {
        let mut summary: Vec<String> = cleaned
            .iter()
            .filter(|l| {
                let lo = l.to_ascii_lowercase();
                lo.contains("test result:")
                    || lo.contains("passed")
                    || lo.contains("verify pass")
                    || lo.contains("[typecheck] ok")
                    || lo.contains("[check-arch] ok")
                    || lo.contains("[tests] ok")
            })
            .cloned()
            .collect();
        if !summary.is_empty() {
            if summary.len() > 6 {
                return summary.split_off(summary.len() - 6);
            }
            return summary;
        }
        return cleaned
            .into_iter()
            .rev()
            .take(3)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
    }

    let important: Vec<String> = cleaned
        .iter()
        .filter(|l| {
            let lo = l.to_ascii_lowercase();
            !lo.starts_with("compiling ")
                && !lo.starts_with("downloading ")
                && !lo.starts_with("running unittests")
                && !lo.ends_with("... ok")
                && !l.contains("node_modules/")
        })
        .cloned()
        .collect();

    let src = if important.is_empty() {
        cleaned
    } else {
        important
    };
    if src.len() <= MAX_OUTPUT_LINES_PER_STEP {
        return src;
    }
    let head_lines = 10;
    let tail_lines = MAX_OUTPUT_LINES_PER_STEP - head_lines;
    let omitted = src.len() - MAX_OUTPUT_LINES_PER_STEP;
    let mut out = Vec::with_capacity(MAX_OUTPUT_LINES_PER_STEP + 1);
    out.extend_from_slice(&src[..head_lines]);
    out.push(format!("... ({omitted} lines omitted) ..."));
    out.extend_from_slice(&src[src.len() - tail_lines..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trust::trust_workspace_at;
    use tempfile::TempDir;

    static VERIFY_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn verify_rejects_untrusted_workspace_and_runs_after_trust() {
        let _env_lock = VERIFY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDir::new().unwrap();
        let root = dir.path().join("repo");
        std::fs::create_dir_all(&root).unwrap();
        let trust_file = dir.path().join("cache/trusted.json");

        std::fs::write(
            root.join(".smgrep.toml"),
            "[verify]\ncommands = [\n  \"echo test result: ok. 2 passed\"\n]\n",
        )
        .unwrap();

        // Untrusted workspace must be rejected before running .smgrep.toml commands
        let err = run_verify_with_trust_file(&root, &VerifyOptions::default(), &trust_file)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not trusted"), "err={err}");

        // Explicit trust unlocks verify
        trust_workspace_at(&root, &trust_file).unwrap();
        let res =
            run_verify_with_trust_file(&root, &VerifyOptions::default(), &trust_file).unwrap();
        assert!(res.ok);
        assert!(res.text.contains("VERIFY PASS"));

        let fail = run_verify_with_trust_file(
            &root,
            &VerifyOptions {
                command: Some("echo error TS2322: bad type && exit 1".into()),
                ..VerifyOptions::default()
            },
            &trust_file,
        )
        .unwrap();
        assert!(!fail.ok);
        assert!(fail.text.contains("error TS2322"));
        assert!(fail.text.contains("VERIFY FAIL"));

        // Modifying .smgrep.toml invalidates trust until re-approved
        std::fs::write(
            root.join(".smgrep.toml"),
            "[verify]\ncommands = [\n  \"echo lint ok\",\n  \"echo test result: ok. 1 passed\"\n]\n",
        )
        .unwrap();
        let stale_err = run_verify_with_trust_file(
            &root,
            &VerifyOptions {
                filter: Some("lint".into()),
                ..VerifyOptions::default()
            },
            &trust_file,
        )
        .unwrap_err()
        .to_string();
        assert!(stale_err.contains("stale"), "err={stale_err}");

        // Re-approving allows filtered execution of updated .smgrep.toml
        trust_workspace_at(&root, &trust_file).unwrap();
        let filtered = run_verify_with_trust_file(
            &root,
            &VerifyOptions {
                filter: Some("lint".into()),
                ..VerifyOptions::default()
            },
            &trust_file,
        )
        .unwrap();
        assert!(filtered.ok);
        assert_eq!(filtered.steps.len(), 1);
        assert!(filtered.steps[0].command.contains("lint"));
    }

    #[test]
    fn p1_18_verify_requires_trust_for_explicit_command_and_bounds_output() {
        let _env_lock = VERIFY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDir::new().unwrap();
        let root = dir.path().join("repo");
        std::fs::create_dir_all(&root).unwrap();
        let trust_file = dir.path().join("cache/trusted.json");

        let untrusted = run_verify_with_trust_file(
            &root,
            &VerifyOptions {
                command: Some("echo should-not-run".into()),
                ..VerifyOptions::default()
            },
            &trust_file,
        );
        assert!(
            untrusted.is_err(),
            "opts.command must require workspace trust"
        );

        trust_workspace_at(&root, &trust_file).unwrap();

        #[cfg(unix)]
        let timeout_cmd = "sleep 5 & sleep 5";
        #[cfg(windows)]
        let timeout_cmd = "ping -n 6 127.0.0.1 >nul";
        let start = Instant::now();
        let timed = run_verify_with_limits(
            &root,
            &VerifyOptions {
                command: Some(timeout_cmd.into()),
                ..VerifyOptions::default()
            },
            &trust_file,
            Duration::from_millis(250),
            MAX_VERIFY_RAW_BYTES,
        )
        .unwrap();
        assert!(!timed.ok);
        assert!(timed.text.contains("timed out"), "text={}", timed.text);
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "timeout kill took too long: {:?}",
            start.elapsed()
        );

        let emit_script = root.join("emit_noise.py");
        std::fs::write(
            &emit_script,
            "import sys\nsys.stdout.write('A' * 400000 + '\\n')\nsys.stdout.flush()\n",
        )
        .unwrap();
        #[cfg(unix)]
        let noisy_cmd = "python3 emit_noise.py";
        #[cfg(windows)]
        let noisy_cmd = "python emit_noise.py";
        let capped = run_shell_command_bounded(
            &root,
            noisy_cmd,
            Duration::from_secs(5),
            MAX_VERIFY_RAW_BYTES,
        )
        .unwrap();
        assert!(
            capped.truncated,
            "stdout > 256 KiB must set truncated (ok={} exit={} out={} err={})",
            capped.ok,
            capped.exit_code,
            capped.stdout.len(),
            String::from_utf8_lossy(&capped.stderr)
        );
        assert!(
            capped.stdout.len() <= MAX_VERIFY_RAW_BYTES,
            "stdout exceeded cap: {}",
            capped.stdout.len()
        );
    }

    struct EnvGuard {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }

    impl EnvGuard {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var_os(key);
            std::env::set_var(key, val);
            Self { key, prev }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }

    #[test]
    fn r3_verify_timeout_defaults_to_300s_and_parses_env_override() {
        let _env_lock = VERIFY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(DEFAULT_VERIFY_TIMEOUT, Duration::from_secs(300));
        assert_eq!(
            resolve_verify_timeout_from_str(None),
            DEFAULT_VERIFY_TIMEOUT
        );
        assert_eq!(
            resolve_verify_timeout_from_str(Some("")),
            DEFAULT_VERIFY_TIMEOUT
        );
        assert_eq!(
            resolve_verify_timeout_from_str(Some("0")),
            DEFAULT_VERIFY_TIMEOUT
        );
        assert_eq!(
            resolve_verify_timeout_from_str(Some("abc")),
            DEFAULT_VERIFY_TIMEOUT
        );
        assert_eq!(
            resolve_verify_timeout_from_str(Some("45")),
            Duration::from_secs(45)
        );
        assert_eq!(
            resolve_verify_timeout_from_str(Some(" 600 ")),
            Duration::from_secs(600)
        );

        let dir = TempDir::new().unwrap();
        let root = dir.path().join("repo");
        std::fs::create_dir_all(&root).unwrap();
        let trust_file = dir.path().join("cache/trusted.json");
        trust_workspace_at(&root, &trust_file).unwrap();

        let _guard = EnvGuard::set("SMGREP_VERIFY_TIMEOUT_SECS", "1");

        #[cfg(unix)]
        let sleep_cmd = "sleep 5 & sleep 5";
        #[cfg(windows)]
        let sleep_cmd = "ping -n 6 127.0.0.1 >nul";

        let start = Instant::now();
        let res = run_verify_with_trust_file(
            &root,
            &VerifyOptions {
                command: Some(sleep_cmd.into()),
                ..VerifyOptions::default()
            },
            &trust_file,
        )
        .unwrap();
        assert!(!res.ok);
        assert!(res.text.contains("timed out"), "text={}", res.text);
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "env timeout override took too long: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn r3_capped_reader_and_filter_preserve_head_and_tail_final_error() {
        let dir = TempDir::new().unwrap();
        let root = dir.path().join("repo");
        std::fs::create_dir_all(&root).unwrap();
        let trust_file = dir.path().join("cache/trusted.json");
        trust_workspace_at(&root, &trust_file).unwrap();

        let emit_script = root.join("emit_tail.py");
        std::fs::write(
            &emit_script,
            concat!(
                "import sys\n",
                "sys.stdout.write('FIRST_START_MARKER\\n')\n",
                "for i in range(30000):\n",
                "    sys.stdout.write(f'noise line {i}\\n')\n",
                "sys.stdout.write('FINAL_FAIL_MARKER: assertion failed at end\\n')\n",
                "sys.stdout.flush()\n",
                "sys.exit(1)\n",
            ),
        )
        .unwrap();

        #[cfg(unix)]
        let cmd = "python3 emit_tail.py";
        #[cfg(windows)]
        let cmd = "python emit_tail.py";

        let res = run_verify_with_limits(
            &root,
            &VerifyOptions {
                command: Some(cmd.into()),
                ..VerifyOptions::default()
            },
            &trust_file,
            Duration::from_secs(15),
            MAX_VERIFY_RAW_BYTES,
        )
        .unwrap();
        assert!(!res.ok);
        assert!(
            res.text.contains("FIRST_START_MARKER"),
            "missing head marker in filtered output:\n{}",
            res.text
        );
        assert!(
            res.text.contains("FINAL_FAIL_MARKER"),
            "missing tail marker in filtered output:\n{}",
            res.text
        );

        let capped =
            run_shell_command_bounded(&root, cmd, Duration::from_secs(15), MAX_VERIFY_RAW_BYTES)
                .unwrap();
        assert!(capped.truncated, "expected truncated=true");
        assert!(
            capped.stdout.len() <= MAX_VERIFY_RAW_BYTES,
            "stdout exceeded cap: {}",
            capped.stdout.len()
        );
        let raw_stdout = String::from_utf8_lossy(&capped.stdout);
        assert!(
            raw_stdout.contains("FIRST_START_MARKER"),
            "missing head marker in capped stdout"
        );
        assert!(
            raw_stdout.contains("FINAL_FAIL_MARKER"),
            "missing tail marker in capped stdout"
        );
        assert!(
            raw_stdout.contains("omitted"),
            "missing omitted marker in capped stdout"
        );

        let payload = vec![b'x'; 256];
        for max_bytes in [0usize, 16, 64] {
            let (out, truncated) =
                spawn_capped_reader(std::io::Cursor::new(payload.clone()), max_bytes)
                    .join()
                    .unwrap();
            assert!(
                truncated,
                "expected truncated=true for max_bytes={max_bytes}"
            );
            assert!(
                out.len() <= max_bytes,
                "out.len()={} exceeded max_bytes={max_bytes}",
                out.len()
            );
            if max_bytes == 64 {
                assert!(
                    String::from_utf8_lossy(&out).contains("omitted"),
                    "expected omitted marker for max_bytes=64"
                );
            }
        }

        let ok_summaries = (1..=10)
            .map(|i| format!("test result: ok. {i} passed"))
            .collect::<Vec<_>>()
            .join("\n");
        let filtered_ok = filter_verify_lines(&ok_summaries, true);
        assert_eq!(filtered_ok.len(), 6);
        assert_eq!(filtered_ok.first().unwrap(), "test result: ok. 5 passed");
        assert_eq!(filtered_ok.last().unwrap(), "test result: ok. 10 passed");
    }

    #[test]
    fn run_verify_with_overrides_honors_trust_file_and_timeout_without_mutating_env() {
        let _env_lock = VERIFY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDir::new().unwrap();
        let root = dir.path().join("repo");
        std::fs::create_dir_all(&root).unwrap();
        let trust_file = dir.path().join("custom/trusted.json");
        let untrusted_file = dir.path().join("other/trusted.json");
        trust_workspace_at(&root, &trust_file).unwrap();

        let _guard_trust = EnvGuard::set("SMGREP_TRUST_FILE", &untrusted_file.to_string_lossy());
        let _guard_timeout = EnvGuard::set("SMGREP_VERIFY_TIMEOUT_SECS", "300");

        #[cfg(unix)]
        let sleep_cmd = "sleep 3";
        #[cfg(windows)]
        let sleep_cmd = "ping -n 4 127.0.0.1 >nul";

        let start = Instant::now();
        let res = run_verify_with_overrides(
            &root,
            &VerifyOptions {
                command: Some(sleep_cmd.into()),
                ..VerifyOptions::default()
            },
            Some(&trust_file),
            Some(1),
        )
        .expect("explicit trust_file override should succeed despite untrusted env var");
        assert!(!res.ok);
        assert!(res.text.contains("timed out"), "text={}", res.text);
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "timeout override=1s took too long: {:?}",
            start.elapsed()
        );
    }
}
