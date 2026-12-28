//! Defensive Git helper (`smg.diff` and `smg.recent`).
//!
//! Spawns `git` directly via `tokio::process::Command` (no `libgit2`, no shell):
//! - `.kill_on_drop(true)` + hard timeout (`5 s`);
//! - Strict read cap on stdout/stderr (`256 KiB` raw);
//! - Mandatory defensive flags (`--no-pager`, `--no-optional-locks`, `--no-textconv`,
//!   `--no-ext-diff`, `-c core.fsmonitor=false`, `-c core.hooksPath=/dev/null` or `NUL`,
//!   `GIT_CONFIG_NOSYSTEM=1`, `GIT_TERMINAL_PROMPT=0`, `--end-of-options`, `--`);
//! - Strict `base`/ref validation (rejects `-*`, whitespace, NUL, and control chars);
//! - Automatic diff redaction for secret files (`.env*`, SSH private keys, key/keystore files),
//!   C-quoted and multi-space paths, PEM private key blocks, and common inline credentials.

use crate::ignore_rules::is_secret_filename;
use anyhow::{bail, Context, Result};
use smgrep_core::{
    validate_rel_path_lexical, GitCommitEntry, GitDiffFile, GitDiffOptions, GitDiffResult,
    GitRecentOptions,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

pub const GIT_TIMEOUT_SECS: u64 = 5;
pub const GIT_MAX_OUTPUT_BYTES: usize = 256 * 1024;
pub const DEFAULT_DIFF_LIMIT: usize = 30;
pub const MAX_DIFF_LIMIT: usize = 200;
pub const DEFAULT_RECENT_LIMIT: usize = 10;
pub const MAX_RECENT_LIMIT: usize = 30;

#[derive(Debug)]
struct GitOutput {
    status_code: Option<i32>,
    success: bool,
    stdout: String,
    stderr: String,
    truncated: bool,
}

/// Validates a Git revision or range (`HEAD~3`, `main..HEAD`, `v1.0.0`).
/// Rejects empty values, leading `-`, whitespace, NUL bytes, or control characters.
pub fn validate_git_ref(reference: &str) -> Result<&str> {
    if reference.is_empty() {
        bail!("Invalid Git reference: empty value.");
    }
    if reference.starts_with('-') {
        bail!(
            "Git reference rejected for safety ('{reference}'): references cannot start with '-'."
        );
    }
    if reference
        .chars()
        .any(|c| c.is_whitespace() || c == '\0' || c.is_control())
    {
        bail!(
            "Invalid Git reference ('{reference}'): spaces, NUL, and control characters are not allowed."
        );
    }
    Ok(reference)
}

/// Normalizes and validates optional `path` filter using the canonical lexical validator.
fn validate_git_path_filter(path: Option<&str>) -> Result<Option<String>> {
    match path.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(None),
        Some(raw) => {
            let rel = validate_rel_path_lexical(raw)?;
            let normalized = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            if normalized.is_empty() {
                Ok(None)
            } else {
                Ok(Some(normalized))
            }
        }
    }
}

async fn read_bounded<R: AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
) -> Result<(Vec<u8>, bool)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut truncated = false;
    loop {
        let n = reader.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        let remaining = max_bytes.saturating_sub(buf.len());
        if remaining > 0 {
            let take = remaining.min(n);
            buf.extend_from_slice(&chunk[..take]);
        }
        if n > remaining {
            truncated = true;
            break;
        }
    }
    Ok((buf, truncated))
}

async fn run_git_defensive(canon_root: &Path, subcommand_args: &[String]) -> Result<GitOutput> {
    let hooks_null = if cfg!(windows) { "NUL" } else { "/dev/null" };

    let mut cmd = Command::new("git");
    cmd.current_dir(canon_root)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_TERMINAL_PROMPT", "0")
        .arg("--no-pager")
        .arg("--no-optional-locks")
        .arg("-c")
        .arg("core.fsmonitor=false")
        .arg("-c")
        .arg("core.quotePath=false")
        .arg("-c")
        .arg("diff.mnemonicPrefix=false")
        .arg("-c")
        .arg("diff.noprefix=false")
        .arg("-c")
        .arg(format!("core.hooksPath={hooks_null}"))
        .args(subcommand_args);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            bail!("Git not found in PATH. Install `git` to use smg.diff() and smg.recent().");
        }
        Err(e) => {
            return Err(e).context("Failed to start `git` process");
        }
    };

    let stdout_pipe = child
        .stdout
        .take()
        .context("Failed to capture `git` stdout")?;
    let stderr_pipe = child
        .stderr
        .take()
        .context("Failed to capture `git` stderr")?;

    let io_future = async {
        let (out_res, err_res) = tokio::join!(
            read_bounded(stdout_pipe, GIT_MAX_OUTPUT_BYTES),
            read_bounded(stderr_pipe, GIT_MAX_OUTPUT_BYTES)
        );
        let (out_bytes, out_trunc) = out_res?;
        let (err_bytes, err_trunc) = err_res?;
        if out_trunc || err_trunc {
            let _ = child.kill().await;
        }
        let status = child.wait().await?;
        Ok::<GitOutput, anyhow::Error>(GitOutput {
            status_code: status.code(),
            success: status.success(),
            stdout: String::from_utf8_lossy(&out_bytes).into_owned(),
            stderr: String::from_utf8_lossy(&err_bytes).into_owned(),
            truncated: out_trunc,
        })
    };

    match tokio::time::timeout(Duration::from_secs(GIT_TIMEOUT_SECS), io_future).await {
        Ok(res) => res,
        Err(_) => {
            let _ = child.kill().await;
            bail!(
                "`git` command exceeded hard {}s timeout and was terminated.",
                GIT_TIMEOUT_SECS
            );
        }
    }
}

fn check_git_repo_error(stderr: &str) -> Option<anyhow::Error> {
    let low = stderr.to_lowercase();
    if low.contains("not a git repository") {
        return Some(anyhow::anyhow!(
            "Workspace is not a Git repository (run `git init` or open a Git repository)."
        ));
    }
    None
}

async fn resolve_branch_and_verify_repo(canon_root: &Path) -> Result<String> {
    let inside = run_git_defensive(
        canon_root,
        &["rev-parse".into(), "--is-inside-work-tree".into()],
    )
    .await?;

    if !inside.success {
        if let Some(err) = check_git_repo_error(&inside.stderr) {
            return Err(err);
        }
        bail!(
            "Workspace is not a Git repository: {}",
            inside.stderr.trim()
        );
    }

    let branch_out = run_git_defensive(
        canon_root,
        &["symbolic-ref".into(), "--short".into(), "HEAD".into()],
    )
    .await?;
    if branch_out.success {
        let name = branch_out.stdout.trim();
        if !name.is_empty() {
            return Ok(name.to_string());
        }
    }

    let rev = run_git_defensive(
        canon_root,
        &["rev-parse".into(), "--short".into(), "HEAD".into()],
    )
    .await?;
    if rev.success {
        let sha = rev.stdout.trim();
        if !sha.is_empty() {
            return Ok(format!("detached@{sha}"));
        }
    }

    Ok("HEAD".to_string())
}

fn parse_numstat_rename_path(raw: &str) -> String {
    if let (Some(open), Some(close)) = (raw.find('{'), raw.rfind('}')) {
        if close > open {
            let inner = &raw[open + 1..close];
            if let Some((_, rhs)) = inner.rsplit_once(" => ") {
                let prefix = &raw[..open];
                let suffix = &raw[close + 1..];
                let joined = format!("{prefix}{rhs}{suffix}");
                return joined.replace("//", "/");
            }
        }
    }
    if let Some((_, rhs)) = raw.rsplit_once(" => ") {
        return rhs.to_string();
    }
    raw.to_string()
}

fn is_secret_rel_path(rel_path: &str) -> bool {
    let fname = rel_path.rsplit('/').next().unwrap_or(rel_path);
    is_secret_filename(fname)
}

fn unescape_git_c_quoted(raw: &str) -> String {
    if raw.len() < 2 || !raw.starts_with('"') || !raw.ends_with('"') {
        return raw.to_string();
    }
    let inner = &raw.as_bytes()[1..raw.len() - 1];
    let mut out: Vec<u8> = Vec::with_capacity(inner.len());
    let mut i = 0;
    while i < inner.len() {
        if inner[i] == b'\\' && i + 1 < inner.len() {
            let next = inner[i + 1];
            match next {
                b'\\' => {
                    out.push(b'\\');
                    i += 2;
                }
                b'"' => {
                    out.push(b'"');
                    i += 2;
                }
                b't' => {
                    out.push(b'\t');
                    i += 2;
                }
                b'n' => {
                    out.push(b'\n');
                    i += 2;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 2;
                }
                b'a' => {
                    out.push(0x07);
                    i += 2;
                }
                b'b' => {
                    out.push(0x08);
                    i += 2;
                }
                b'f' => {
                    out.push(0x0c);
                    i += 2;
                }
                b'v' => {
                    out.push(0x0b);
                    i += 2;
                }
                b'0'..=b'7'
                    if i + 3 < inner.len()
                        && (b'0'..=b'7').contains(&inner[i + 2])
                        && (b'0'..=b'7').contains(&inner[i + 3]) =>
                {
                    let val = ((inner[i + 1] - b'0') as u16) * 64
                        + ((inner[i + 2] - b'0') as u16) * 8
                        + ((inner[i + 3] - b'0') as u16);
                    if val <= 255 {
                        out.push(val as u8);
                        i += 4;
                    } else {
                        out.push(inner[i]);
                        i += 1;
                    }
                }
                other => {
                    out.push(other);
                    i += 2;
                }
            }
        } else {
            out.push(inner[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn strip_any_diff_prefix(path: &str) -> &str {
    for prefix in ["a/", "b/", "i/", "w/", "c/", "o/", "1/", "2/"] {
        if let Some(rest) = path.strip_prefix(prefix) {
            return rest;
        }
    }
    path
}

fn has_rhs_diff_prefix(path: &str) -> bool {
    ["b/", "w/", "o/", "2/"].iter().any(|p| path.starts_with(p))
}

fn has_lhs_diff_prefix(path: &str) -> bool {
    ["a/", "i/", "c/", "1/"].iter().any(|p| path.starts_with(p))
}

fn diff_git_header_is_secret(line: &str) -> bool {
    let rest = line
        .strip_prefix("diff --git ")
        .unwrap_or("")
        .trim_end_matches(['\r', '\n']);

    if rest.starts_with('"') {
        let bytes = rest.as_bytes();
        let mut i = 1;
        let mut escaped = false;
        let mut end_q = None;
        while i < bytes.len() {
            if escaped {
                escaped = false;
            } else if bytes[i] == b'\\' {
                escaped = true;
            } else if bytes[i] == b'"' {
                end_q = Some(i);
                break;
            }
            i += 1;
        }
        if let Some(eq) = end_q {
            let tok_a = &rest[..=eq];
            let tok_b = rest[eq + 1..].trim_start_matches(' ');
            let pa_raw = unescape_git_c_quoted(tok_a);
            let pb_raw = unescape_git_c_quoted(tok_b);
            let pa = strip_any_diff_prefix(&pa_raw);
            let pb = strip_any_diff_prefix(&pb_raw);
            return is_secret_rel_path(pa) || is_secret_rel_path(pb);
        }
        return false;
    }

    if rest.ends_with('"') {
        let mut matched_any = false;
        for (idx, _) in rest.match_indices(" \"") {
            let tok_a = &rest[..idx];
            let tok_b = &rest[idx + 1..];
            let pa_raw = unescape_git_c_quoted(tok_a);
            let pb_raw = unescape_git_c_quoted(tok_b);
            if has_rhs_diff_prefix(&pb_raw) {
                matched_any = true;
                let pa = strip_any_diff_prefix(&pa_raw);
                let pb = strip_any_diff_prefix(&pb_raw);
                if is_secret_rel_path(pa) || is_secret_rel_path(pb) {
                    return true;
                }
            }
        }
        if matched_any {
            return false;
        }
    }

    if rest.len() % 2 == 1 {
        let mid = rest.len() / 2;
        if rest.is_char_boundary(mid)
            && rest.as_bytes()[mid] == b' '
            && has_lhs_diff_prefix(&rest[..mid])
            && has_rhs_diff_prefix(&rest[mid + 1..])
            && rest[2..mid] == rest[mid + 3..]
        {
            return is_secret_rel_path(&rest[2..mid]);
        }
    }

    for sep in [" b/", " w/", " o/", " 2/"] {
        for (idx, _) in rest.match_indices(sep) {
            let pa = strip_any_diff_prefix(&rest[..idx]);
            let pb = strip_any_diff_prefix(&rest[idx + 1..]);
            if is_secret_rel_path(pa) || is_secret_rel_path(pb) {
                return true;
            }
        }
    }
    false
}

fn diff_sub_header_is_secret(line: &str) -> bool {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let (raw, strip_prefix) = if let Some(rest) = trimmed.strip_prefix("--- ") {
        (rest.split('\t').next().unwrap_or(rest), true)
    } else if let Some(rest) = trimmed.strip_prefix("+++ ") {
        (rest.split('\t').next().unwrap_or(rest), true)
    } else if let Some(rest) = trimmed.strip_prefix("rename from ") {
        (rest, false)
    } else if let Some(rest) = trimmed.strip_prefix("rename to ") {
        (rest, false)
    } else if let Some(rest) = trimmed.strip_prefix("copy from ") {
        (rest, false)
    } else if let Some(rest) = trimmed.strip_prefix("copy to ") {
        (rest, false)
    } else {
        return false;
    };
    if raw == "/dev/null" {
        return false;
    }
    let unescaped = unescape_git_c_quoted(raw);
    let path = if strip_prefix {
        strip_any_diff_prefix(&unescaped)
    } else {
        unescaped.as_str()
    };
    is_secret_rel_path(path)
}

fn is_ascii_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn count_while(bytes: &[u8], start: usize, pred: impl Fn(u8) -> bool) -> usize {
    let mut n = 0;
    while start + n < bytes.len() && pred(bytes[start + n]) {
        n += 1;
    }
    n
}

fn match_secret_token(bytes: &[u8], start: usize) -> Option<usize> {
    let slice = &bytes[start..];
    if let Some(rest) = slice.strip_prefix(b"github_pat_") {
        let tail = count_while(rest, 0, is_ascii_word);
        return (tail >= 20).then_some(b"github_pat_".len() + tail);
    }
    for prefix in [b"ghp_", b"gho_", b"ghu_", b"ghs_", b"ghr_"] {
        if let Some(rest) = slice.strip_prefix(prefix) {
            let tail = count_while(rest, 0, |b| b.is_ascii_alphanumeric());
            if tail >= 20 {
                return Some(prefix.len() + tail);
            }
            return None;
        }
    }
    if let Some(rest) = slice.strip_prefix(b"glpat-") {
        let tail = count_while(rest, 0, |b| {
            b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
        });
        return (tail >= 20).then_some(b"glpat-".len() + tail);
    }
    for prefix in [b"xoxb-", b"xoxp-", b"xoxa-", b"xoxr-", b"xoxs-"] {
        if let Some(rest) = slice.strip_prefix(prefix) {
            let tail = count_while(rest, 0, |b| b.is_ascii_alphanumeric() || b == b'-');
            if tail >= 10 {
                return Some(prefix.len() + tail);
            }
            return None;
        }
    }
    if let Some(rest) = slice.strip_prefix(b"AIza") {
        let tail = count_while(rest, 0, |b| {
            b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
        });
        return (tail == 35).then_some(b"AIza".len() + tail);
    }
    for prefix in [b"AKIA", b"ASIA"] {
        if let Some(rest) = slice.strip_prefix(prefix) {
            let tail = count_while(rest, 0, |b| b.is_ascii_uppercase() || b.is_ascii_digit());
            let followed_by_alnum = rest.get(tail).is_some_and(|b| b.is_ascii_alphanumeric());
            if tail == 16 && !followed_by_alnum {
                return Some(prefix.len() + tail);
            }
            return None;
        }
    }
    if let Some(rest) = slice.strip_prefix(b"sk-") {
        let sub_len = if rest.starts_with(b"proj-")
            || rest.starts_with(b"live-")
            || rest.starts_with(b"test-")
        {
            5
        } else {
            0
        };
        let tail = count_while(&rest[sub_len..], 0, |b| {
            b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
        });
        return (tail >= 20).then_some(b"sk-".len() + sub_len + tail);
    }
    None
}

pub(crate) fn is_pem_private_key_begin(line: &str) -> bool {
    line.contains("-----BEGIN ") && line.contains("PRIVATE KEY-----")
}

pub(crate) fn is_pem_private_key_end(line: &str) -> bool {
    line.contains("-----END ") && line.contains("PRIVATE KEY-----")
}

pub(crate) fn redact_inline_credentials(body: &str) -> String {
    let bytes = body.as_bytes();
    let mut out = String::new();
    let mut last_copy = 0;
    let mut i = 0;
    while i < bytes.len() {
        let at_boundary = i == 0 || !is_ascii_word(bytes[i - 1]);
        if at_boundary {
            if let Some(len) = match_secret_token(bytes, i) {
                out.push_str(&body[last_copy..i]);
                out.push_str("[redacted secret]");
                i += len;
                last_copy = i;
                continue;
            }
        }
        i += 1;
    }
    if last_copy == 0 {
        body.to_string()
    } else {
        out.push_str(&body[last_copy..]);
        out
    }
}

fn split_eol(line: &str) -> (&str, &str) {
    if let Some(stripped) = line.strip_suffix("\r\n") {
        (stripped, "\r\n")
    } else if let Some(stripped) = line.strip_suffix('\n') {
        (stripped, "\n")
    } else {
        (line, "")
    }
}

fn diff_combined_header_is_secret(line: &str) -> Option<bool> {
    let rest = line
        .strip_prefix("diff --cc ")
        .or_else(|| line.strip_prefix("diff --combined "))?;
    let trimmed = rest.trim_end_matches(['\r', '\n']);
    let unescaped = unescape_git_c_quoted(trimmed);
    // Do NOT strip `a/`/`b/` on combined headers: `diff --cc <rel_path>` has no a/b prefix.
    Some(is_secret_rel_path(&unescaped))
}

fn diff_hunk_prefix_cols(line: &str) -> Option<usize> {
    let at_count = line.bytes().take_while(|&b| b == b'@').count();
    if at_count >= 2 && line.as_bytes().get(at_count) == Some(&b' ') {
        Some(at_count - 1)
    } else {
        None
    }
}

const REDACTED_PRIVATE_KEY: &str = "[redacted private key]";
const REDACTED_POSSIBLE_PRIVATE_KEY: &str = "[redacted possible private key]";
/// Shortest unmarked line treated as a PEM body on its own (PEM wraps at 64 to 76 columns).
const PEM_BODY_MIN_CHARS: usize = 48;
/// Same for a hunk heading, which can be the short last line of a key.
const PEM_HEADING_MIN_CHARS: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PemState {
    Outside,
    PrivateKey,
    OtherBlock,
}

/// PEM state right before `bodies`, inferred from the next marker: a hunk can open in the middle of
/// a block, so an `END` that comes before any `BEGIN` closes a block these lines belong to.
fn pem_state_before(bodies: &[&str]) -> PemState {
    for body in bodies {
        if body.contains("-----BEGIN ") {
            return PemState::Outside;
        }
        if is_pem_private_key_end(body) {
            return PemState::PrivateKey;
        }
        if body.contains("-----END ") {
            return PemState::OtherBlock;
        }
    }
    PemState::Outside
}

/// Base64 text of a line without the quoting, comments, and `\n` escapes source code adds around it.
fn base64_token(line: &str) -> Option<&str> {
    let is_wrapper = |c: char| c.is_whitespace() || "\"'`,;+()|#*\\".contains(c);
    let mut token = line.trim_matches(is_wrapper);
    for escape in ["\\n", "\\r"] {
        token = token.strip_suffix(escape).unwrap_or(token);
    }
    let unpadded = token.trim_end_matches('=');
    let is_base64 = !unpadded.is_empty()
        && token.len() - unpadded.len() <= 2
        && unpadded
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/');
    is_base64.then_some(token)
}

/// Whether an unmarked line looks like a PEM body. Mixed case plus digits leaves out hex digests,
/// paths, and long identifiers.
fn looks_like_pem_body(line: &str, min_chars: usize) -> bool {
    base64_token(line).is_some_and(|token| {
        token.len() >= min_chars
            && token.bytes().filter(u8::is_ascii_digit).count() >= 2
            && token.bytes().any(|b| b.is_ascii_uppercase())
            && token.bytes().any(|b| b.is_ascii_lowercase())
    })
}

/// Placeholder for each hunk line that belongs (or may belong) to a private key.
fn private_key_placeholders(bodies: &[&str]) -> Vec<Option<&'static str>> {
    let mut state = pem_state_before(bodies);
    let mut in_possible_key = false;
    let mut out = Vec::with_capacity(bodies.len());
    for (i, body) in bodies.iter().enumerate() {
        let placeholder = if state == PemState::PrivateKey || is_pem_private_key_begin(body) {
            Some(REDACTED_PRIVATE_KEY)
        } else if state == PemState::Outside
            && (looks_like_pem_body(body, PEM_BODY_MIN_CHARS)
                || (in_possible_key && base64_token(body).is_some()))
        {
            Some(REDACTED_POSSIBLE_PRIVATE_KEY)
        } else {
            None
        };
        in_possible_key = placeholder == Some(REDACTED_POSSIBLE_PRIVATE_KEY);
        out.push(placeholder);

        let closes = if state == PemState::PrivateKey {
            is_pem_private_key_end(body)
        } else {
            body.contains("-----END ")
        };
        if closes {
            state = pem_state_before(&bodies[i + 1..]);
        } else if is_pem_private_key_begin(body) {
            state = PemState::PrivateKey;
        } else if state == PemState::Outside && body.contains("-----BEGIN ") {
            state = PemState::OtherBlock;
        }
    }
    out
}

/// One diff hunk, buffered so its key material can be judged with the lines around it.
#[derive(Default)]
struct DiffHunk<'a> {
    header: Option<&'a str>,
    /// `(diff prefix, body, line ending)`
    lines: Vec<(&'a str, &'a str, &'a str)>,
}

impl DiffHunk<'_> {
    fn flush_into(&mut self, out: &mut String) {
        let bodies: Vec<&str> = self.lines.iter().map(|(_, body, _)| *body).collect();
        if let Some(header) = self.header.take() {
            push_redacted_hunk_header(header, pem_state_before(&bodies), out);
        }
        let placeholders = private_key_placeholders(&bodies);
        let mut last_redacted: Option<(&str, &str)> = None;
        for ((prefix, body, eol), placeholder) in self.lines.drain(..).zip(placeholders) {
            let Some(placeholder) = placeholder else {
                last_redacted = None;
                out.push_str(prefix);
                out.push_str(&redact_inline_credentials(body));
                out.push_str(eol);
                continue;
            };
            // One placeholder per run keeps the diff short and still shows which side changed.
            if last_redacted.replace((prefix, placeholder)) != Some((prefix, placeholder)) {
                out.push_str(prefix);
                out.push_str(placeholder);
                out.push_str(eol);
            }
        }
    }
}

/// Git appends the closest preceding line to `@@ ... @@`, which may itself be part of a key.
fn push_redacted_hunk_header(header: &str, state: PemState, out: &mut String) {
    let at_signs = &header[..header.bytes().take_while(|&b| b == b'@').count()];
    let Some(close) = header[at_signs.len()..].find(at_signs) else {
        out.push_str(header);
        return;
    };
    let (range, rest) = header.split_at(close + 2 * at_signs.len());
    let (heading, eol) = split_eol(rest);
    out.push_str(range);
    let is_key_text = base64_token(heading).is_some_and(|token| {
        state == PemState::PrivateKey
            || token.ends_with('=')
            || looks_like_pem_body(token, PEM_HEADING_MIN_CHARS)
    });
    if is_key_text {
        out.push(' ');
        out.push_str(REDACTED_POSSIBLE_PRIVATE_KEY);
    } else {
        out.push_str(&redact_inline_credentials(heading));
    }
    out.push_str(eol);
}

/// Redacts any diff hunk belonging to secret files (`.env*`, SSH private keys, key/keystore files),
/// as well as PEM private keys (even when a hunk shows only part of one) and common credential
/// tokens in non-secret diffs.
pub fn redact_secret_patch(raw_patch: &str) -> String {
    if raw_patch.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(raw_patch.len());
    let mut current_secret = false;
    let mut in_file_header = false;
    let mut hunk_prefix_cols: usize = 1;
    let mut hunk = DiffHunk::default();

    for line in raw_patch.split_inclusive('\n') {
        let header_secret = if line.starts_with("diff --git ") {
            Some(diff_git_header_is_secret(line))
        } else {
            diff_combined_header_is_secret(line)
        };
        if let Some(is_secret) = header_secret {
            hunk.flush_into(&mut out);
            current_secret = is_secret;
            in_file_header = true;
            hunk_prefix_cols = 1;
            out.push_str(line);
            if current_secret {
                out.push_str("[redacted secret diff]\n");
            }
            continue;
        }
        if current_secret {
            continue;
        }
        if let Some(cols) = diff_hunk_prefix_cols(line) {
            hunk.flush_into(&mut out);
            in_file_header = false;
            hunk_prefix_cols = cols;
            hunk.header = Some(line);
            continue;
        }
        if in_file_header {
            out.push_str(line);
            if diff_sub_header_is_secret(line) {
                current_secret = true;
                out.push_str("[redacted secret diff]\n");
            }
            continue;
        }

        let (no_eol, eol) = split_eol(line);
        let (prefix, body) = if no_eol.len() >= hunk_prefix_cols
            && no_eol.as_bytes()[..hunk_prefix_cols]
                .iter()
                .all(|b| matches!(b, b'+' | b'-' | b' '))
        {
            no_eol.split_at(hunk_prefix_cols)
        } else if no_eol.starts_with('+') || no_eol.starts_with('-') || no_eol.starts_with(' ') {
            (&no_eol[..1], &no_eol[1..])
        } else {
            ("", no_eol)
        };
        hunk.lines.push((prefix, body, eol));
    }
    hunk.flush_into(&mut out);
    out
}

/// Runs `smg.diff({ base?, staged?, path?, patch?, limit? })` defensively in skim-first mode.
pub async fn git_diff(workspace_root: &Path, opts: &GitDiffOptions) -> Result<GitDiffResult> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;

    let base = match opts
        .base
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(r) => Some(validate_git_ref(r)?.to_string()),
        None => None,
    };
    let path_filter = validate_git_path_filter(opts.path.as_deref())?;
    let limit = if opts.limit == 0 {
        DEFAULT_DIFF_LIMIT
    } else {
        opts.limit.min(MAX_DIFF_LIMIT)
    };

    let branch = resolve_branch_and_verify_repo(&canon_root).await?;

    let build_diff_args = |mode_flags: &[&str]| -> Vec<String> {
        let mut args: Vec<String> = vec![
            "diff".into(),
            "--no-textconv".into(),
            "--no-ext-diff".into(),
        ];
        for f in mode_flags {
            args.push((*f).to_string());
        }
        if opts.staged {
            args.push("--cached".into());
        }
        args.push("--end-of-options".into());
        if let Some(ref b) = base {
            args.push(b.clone());
        }
        args.push("--".into());
        if let Some(ref p) = path_filter {
            args.push(p.clone());
        }
        args
    };

    // 1. Per-file status (--name-status)
    let ns_out = run_git_defensive(&canon_root, &build_diff_args(&["--name-status"])).await?;
    if !ns_out.success {
        if let Some(err) = check_git_repo_error(&ns_out.stderr) {
            return Err(err);
        }
        bail!(
            "git diff failed (exit {:?}): {}",
            ns_out.status_code,
            ns_out.stderr.trim()
        );
    }

    // 2. Lines added/removed (--numstat)
    let num_out = run_git_defensive(&canon_root, &build_diff_args(&["--numstat"])).await?;

    let mut files_map: BTreeMap<String, GitDiffFile> = BTreeMap::new();

    for line in ns_out.stdout.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 2 {
            continue;
        }
        let raw_status = cols[0].trim();
        let status = raw_status.chars().next().unwrap_or('M').to_string();
        // On rename (R100\told\tnew), use the destination path
        let file_path = if cols.len() >= 3 && (status == "R" || status == "C") {
            cols[2].replace('\\', "/")
        } else {
            cols[1].replace('\\', "/")
        };
        files_map.insert(
            file_path.clone(),
            GitDiffFile {
                path: file_path,
                status,
                added: 0,
                deleted: 0,
            },
        );
    }

    if num_out.success {
        for line in num_out.stdout.lines() {
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 3 {
                continue;
            }
            let added = cols[0].trim().parse::<usize>().unwrap_or(0);
            let deleted = cols[1].trim().parse::<usize>().unwrap_or(0);
            let raw_path = cols[2].replace('\\', "/");
            // On numstat rename we may see `old => new` or `prefix/{old => new}/suffix`.
            if let Some(entry) = files_map.get_mut(&raw_path) {
                entry.added = added;
                entry.deleted = deleted;
            } else {
                let clean_path = parse_numstat_rename_path(&raw_path);
                if let Some(entry) = files_map.get_mut(&clean_path) {
                    entry.added = added;
                    entry.deleted = deleted;
                }
            }
        }
    }

    // 3. In working-tree mode (no base, no staged), include untracked files (`?`)
    if base.is_none() && !opts.staged {
        let mut st_args = vec![
            "status".into(),
            "--porcelain=v1".into(),
            "--untracked-files=normal".into(),
            "--".into(),
        ];
        if let Some(ref p) = path_filter {
            st_args.push(p.clone());
        }
        let st_out = run_git_defensive(&canon_root, &st_args).await?;
        if st_out.success {
            for line in st_out.stdout.lines() {
                if let Some(rest) = line.strip_prefix("?? ") {
                    let p = unescape_git_c_quoted(rest.trim()).replace('\\', "/");
                    if !p.is_empty()
                        && !p.starts_with(".smgrep/")
                        && p != ".smgrep"
                        && !is_secret_rel_path(&p)
                        && !files_map.contains_key(&p)
                    {
                        files_map.insert(
                            p.clone(),
                            GitDiffFile {
                                path: p,
                                status: "?".into(),
                                added: 0,
                                deleted: 0,
                            },
                        );
                    }
                }
            }
        }
    }

    let mut files: Vec<GitDiffFile> = files_map.into_values().collect();
    files.truncate(limit);
    let clean = files.is_empty();

    // 4. Full patch only when `patch: true`
    let patch = if opts.patch {
        let p_out = run_git_defensive(&canon_root, &build_diff_args(&["--unified=3"])).await?;
        if !p_out.success && !p_out.truncated {
            bail!(
                "git diff --patch failed (exit {:?}): {}",
                p_out.status_code,
                p_out.stderr.trim()
            );
        }
        let mut redacted = redact_secret_patch(&p_out.stdout);
        if p_out.truncated {
            redacted.push_str("\n... (raw git diff capped at 256 KiB)");
        }
        if redacted.trim().is_empty() {
            None
        } else {
            Some(redacted)
        }
    } else {
        None
    };

    Ok(GitDiffResult {
        branch,
        clean,
        files,
        patch,
    })
}

/// Runs `smg.recent({ limit?, path?, files? })` defensively.
pub async fn git_recent(
    workspace_root: &Path,
    opts: &GitRecentOptions,
) -> Result<Vec<GitCommitEntry>> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;

    let path_filter = validate_git_path_filter(opts.path.as_deref())?;
    let limit = if opts.limit == 0 {
        DEFAULT_RECENT_LIMIT
    } else {
        opts.limit.min(MAX_RECENT_LIMIT)
    };

    let _ = resolve_branch_and_verify_repo(&canon_root).await?;

    let mut args: Vec<String> = vec![
        "log".into(),
        "--no-textconv".into(),
        "--no-ext-diff".into(),
        format!("-n{limit}"),
        "--date=short".into(),
        "--format=%x1e%h%x1f%ad%x1f%an%x1f%s".into(),
    ];
    if opts.files {
        args.push("--name-only".into());
    }
    args.push("--end-of-options".into());
    args.push("--".into());
    if let Some(ref p) = path_filter {
        args.push(p.clone());
    }

    let out = run_git_defensive(&canon_root, &args).await?;
    if !out.success {
        let low = out.stderr.to_lowercase();
        if low.contains("does not have any commits yet") || low.contains("bad default revision") {
            return Ok(Vec::new());
        }
        if let Some(err) = check_git_repo_error(&out.stderr) {
            return Err(err);
        }
        bail!(
            "git log failed (exit {:?}): {}",
            out.status_code,
            out.stderr.trim()
        );
    }

    let mut commits = Vec::new();
    for rec in out.stdout.split('\x1e') {
        let rec = rec.trim();
        if rec.is_empty() {
            continue;
        }
        let mut lines = rec.lines();
        let Some(header) = lines.next() else {
            continue;
        };
        let fields: Vec<&str> = header.split('\x1f').collect();
        if fields.len() < 4 {
            continue;
        }
        let mut files = Vec::new();
        if opts.files {
            for fl in lines {
                let fl = fl.trim();
                if !fl.is_empty() {
                    files.push(fl.replace('\\', "/"));
                }
            }
        }
        commits.push(GitCommitEntry {
            hash: fields[0].trim().to_string(),
            date: fields[1].trim().to_string(),
            author: fields[2].trim().to_string(),
            subject: fields[3].trim().to_string(),
            files,
        });
    }

    Ok(commits)
}

#[cfg(test)]
mod tests {
    use super::redact_secret_patch;

    #[test]
    fn redacts_c_quoted_multi_space_renames_and_key_files() {
        let patch = concat!(
            "diff --git \"a/caf\\303\\251/.env\" \"b/caf\\303\\251/.env\"\n",
            "--- \"a/caf\\303\\251/.env\"\n",
            "+++ \"b/caf\\303\\251/.env\"\n",
            "@@ -1 +1 @@\n",
            "+QUOTED_SECRET_1\n",
            "diff --git a/dir one two/.env b/dir one two/.env\n",
            "--- a/dir one two/.env\n",
            "+++ b/dir one two/.env\n",
            "@@ -1 +1 @@\n",
            "+SPACE_SECRET_2\n",
            "diff --git a/notes.txt b/dir one two/.env\n",
            "similarity index 100%\n",
            "rename from notes.txt\n",
            "rename to dir one two/.env\n",
            "@@ -1 +1 @@\n",
            "+RENAME_SECRET_3\n",
            "diff --git a/notes.txt \"b/caf\\303\\251/.env\"\n",
            "rename from notes.txt\n",
            "rename to \"caf\\303\\251/.env\"\n",
            "@@ -1 +1 @@\n",
            "+QUOTED_RENAME_SECRET_4\n",
            "diff --git a/certs/server.pem b/certs/server.pem\n",
            "@@ -1 +1 @@\n",
            "+PEM_SECRET_5\n",
            "diff --git a/secrets/tls.key b/secrets/tls.key\n",
            "@@ -1 +1 @@\n",
            "+KEY_SECRET_6\n",
            "diff --git a/ssh/id_rsa b/ssh/id_rsa\n",
            "@@ -1 +1 @@\n",
            "+SSH_SECRET_7\n",
            "diff --git i/dir one two/.env w/dir one two/.env\n",
            "--- i/dir one two/.env\t\n",
            "+++ w/dir one two/.env\t\n",
            "@@ -1 +1 @@\n",
            "+MNEMONIC_SPACE_SECRET_8\n",
            "diff --git a/.env.example b/.env.example\n",
            "--- a/.env.example\n",
            "+++ b/.env.example\n",
            "@@ -1 +1 @@\n",
            "+API_KEY=your_key_here\n",
        );

        let redacted = redact_secret_patch(patch);
        for leak in [
            "QUOTED_SECRET_1",
            "SPACE_SECRET_2",
            "RENAME_SECRET_3",
            "QUOTED_RENAME_SECRET_4",
            "PEM_SECRET_5",
            "KEY_SECRET_6",
            "SSH_SECRET_7",
            "MNEMONIC_SPACE_SECRET_8",
        ] {
            assert!(
                !redacted.contains(leak),
                "secret leaked ({leak}):\n{redacted}"
            );
        }
        assert!(redacted.contains("API_KEY=your_key_here"));
        assert!(redacted.matches("[redacted secret diff]").count() == 8);
    }

    #[test]
    fn redacts_inline_pem_blocks_and_credential_tokens_in_source_diffs() {
        let sk_tok = format!("{}{}", "sk-proj-", "AbCdEf0123456789_xyz98");
        let ghp_tok = format!("{}{}", "ghp_", "0123456789aBcDeFgHiJ12");
        let aws_tok = format!("{}{}", "AKIA", "0123456789ABCDEF");
        let gcp_tok = format!("{}{}", "AIza", "0123456789abcdefghijklmnopqrstuvwxy");
        let gl_tok = format!("{}{}", "glpat-", "0123456789abcdefghij_-");
        let slack_tok = format!("{}{}", "xoxb-", "1234567890-abcdef");
        let pem_begin = format!("{}RSA PRIVATE KEY-----", "-----BEGIN ");
        let pem_end = format!("{}RSA PRIVATE KEY-----", "-----END ");

        let patch = format!(
            "diff --git a/src/config.rs b/src/config.rs\n\
             --- a/src/config.rs\n\
             +++ b/src/config.rs\n\
             @@ -1,10 +1,11 @@\n\
              pub fn load() {{\n\
             +    let a = \"{sk_tok}\";\n\
             +    let b = \"{ghp_tok}\";\n\
             +    let c = \"{aws_tok}\";\n\
             +    let d = \"{gcp_tok}\";\n\
             +    let e = \"{gl_tok}\";\n\
             +    let f = \"{slack_tok}\";\n\
             +    let k = \"\n\
             +{pem_begin}\n\
             +MIIEpAIBAAKCAQEAtotallyFakeKeyBody\n\
             +{pem_end}\n\
             +    \";\n\
             +    let placeholder = \"API_KEY=your_key_here\";\n\
              }}\n"
        );

        let redacted = redact_secret_patch(&patch);
        for leak in [
            sk_tok.as_str(),
            ghp_tok.as_str(),
            aws_tok.as_str(),
            gcp_tok.as_str(),
            gl_tok.as_str(),
            slack_tok.as_str(),
            "MIIEpAIBAAKCAQEAtotallyFakeKeyBody",
            pem_begin.as_str(),
            pem_end.as_str(),
        ] {
            assert!(
                !redacted.contains(leak),
                "inline secret leaked ({leak}):\n{redacted}"
            );
        }
        assert!(redacted.contains("pub fn load() {"));
        assert!(redacted.contains("let placeholder = \"API_KEY=your_key_here\";"));
        assert_eq!(redacted.matches("[redacted secret]").count(), 6);
        assert_eq!(redacted.matches("[redacted private key]").count(), 1);
    }

    fn fake_key_line(n: usize) -> String {
        format!("MIIEfake{n:02}abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVwxyz0123")
    }

    #[test]
    fn redacts_private_key_body_when_hunk_shows_neither_begin_nor_end() {
        let patch = [
            "diff --git a/src/creds.rs b/src/creds.rs".to_string(),
            "--- a/src/creds.rs".to_string(),
            "+++ b/src/creds.rs".to_string(),
            format!("@@ -12,5 +12,5 @@ {}", fake_key_line(8)),
            format!(" {}", fake_key_line(9)),
            format!("-{}", fake_key_line(10)),
            format!("+{}", fake_key_line(11)),
            format!(" {}", fake_key_line(12)),
            " c2hvcnQrdGFpbA==".to_string(),
        ]
        .join("\n")
            + "\n";

        let redacted = redact_secret_patch(&patch);
        assert!(!redacted.contains("MIIEfake"), "key leaked:\n{redacted}");
        assert!(
            !redacted.contains("c2hvcnQ"),
            "key tail leaked:\n{redacted}"
        );
        assert!(redacted.contains("@@ -12,5 +12,5 @@ [redacted possible private key]\n"));
        assert!(redacted.contains("\n-[redacted possible private key]\n"));
        assert!(redacted.contains("\n+[redacted possible private key]\n"));
    }

    #[test]
    fn redacts_private_key_body_when_hunk_shows_only_the_end_marker() {
        let pem_end = format!("{}RSA PRIVATE KEY-----", "-----END ");
        let patch = format!(
            "diff --git a/src/creds.rs b/src/creds.rs\n\
             --- a/src/creds.rs\n\
             +++ b/src/creds.rs\n\
             @@ -20,5 +20,5 @@\n\
             -shortOldTail\n\
             +shortNewTail\n \
             {pem_end}\n \
             fn after_key() {{}}\n"
        );
        let redacted = redact_secret_patch(&patch);
        assert!(!redacted.contains("Tail"), "key leaked:\n{redacted}");
        assert!(!redacted.contains(&pem_end), "marker leaked:\n{redacted}");
        assert!(redacted.contains("\n-[redacted private key]\n+[redacted private key]\n"));
        assert!(redacted.contains("\n fn after_key() {}\n"), "{redacted}");
    }

    #[test]
    fn unclosed_private_key_block_does_not_swallow_later_hunks() {
        let pem_begin = format!("{}RSA PRIVATE KEY-----", "-----BEGIN ");
        let patch = format!(
            "diff --git a/src/creds.rs b/src/creds.rs\n\
             --- a/src/creds.rs\n\
             +++ b/src/creds.rs\n\
             @@ -1,3 +1,3 @@\n \
             {pem_begin}\n\
             -shortOldBody\n\
             +shortNewBody\n\
             @@ -33,2 +33,2 @@\n\
             -fn tail() -> u8 {{ 1 }}\n\
             +fn tail() -> u8 {{ 2 }}\n"
        );
        let redacted = redact_secret_patch(&patch);
        assert!(!redacted.contains("Body"), "key leaked:\n{redacted}");
        assert!(redacted.contains("\n-fn tail() -> u8 { 1 }\n+fn tail() -> u8 { 2 }\n"));
    }

    #[test]
    fn private_key_heuristic_keeps_hashes_certificates_and_code() {
        let cert_begin = format!("{}CERTIFICATE-----", "-----BEGIN ");
        let cert_end = format!("{}CERTIFICATE-----", "-----END ");
        let kept = [
            "\"06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439\",".to_string(),
            "h1:abcDEF0123456789abcDEF0123456789abcDEF0123456789abcDEF01234=".to_string(),
            "docs/images/benchmark/retrieval/phrases/by/size/and/more/paths".to_string(),
            "assertThatAVeryLongMethodNameStaysReadableInTheRenderedDiff();".to_string(),
            cert_begin,
            fake_key_line(1),
            cert_end,
            "fn after() {}".to_string(),
        ];
        let body: String = kept.iter().map(|l| format!("+{l}\n")).collect();
        let patch = format!(
            "diff --git a/a.rs b/a.rs\n--- a/a.rs\n+++ b/a.rs\n@@ -1,1 +1,9 @@ const HASHES =\n{body}@@ -40 +48 @@ impl PemBlock2 {{\n+x\n"
        );
        assert_eq!(redact_secret_patch(&patch), patch);
    }

    #[test]
    fn p1_28_parse_numstat_rename_handles_braced_mid_path_and_plain() {
        use super::parse_numstat_rename_path;
        assert_eq!(
            parse_numstat_rename_path("src/{old => new}/lib.rs"),
            "src/new/lib.rs"
        );
        assert_eq!(parse_numstat_rename_path("{a.rs => b.rs}"), "b.rs");
        assert_eq!(
            parse_numstat_rename_path("crates/a/{ => sub}/mod.rs"),
            "crates/a/sub/mod.rs"
        );
        assert_eq!(
            parse_numstat_rename_path("old/file.rs => new/file.rs"),
            "new/file.rs"
        );
    }

    #[test]
    fn r4_redacts_combined_and_cc_secret_diffs_and_inline_conflict_credentials() {
        let ghp_tok = format!("{}{}", "ghp_", "0123456789aBcDeFgHiJ12");
        let aws_tok = format!("{}{}", "AKIA", "0123456789ABCDEF");
        let pem_begin = format!("{}RSA PRIVATE KEY-----", "-----BEGIN ");
        let pem_end = format!("{}RSA PRIVATE KEY-----", "-----END ");

        let patch = [
            "diff --cc .env".to_string(),
            "index 1111111,2222222..0000000".to_string(),
            "--- a/.env".to_string(),
            "+++ b/.env".to_string(),
            "@@@ -1,1 -1,1 +1,5 @@@".to_string(),
            "++SECRET_A=ours_secret_value".to_string(),
            " +SECRET_B=theirs_secret_value".to_string(),
            "diff --cc \"caf\\303\\251/.env\"".to_string(),
            "@@@ -1,1 -1,1 +1,2 @@@".to_string(),
            "++QUOTED_CC_SECRET=cafe_secret_value".to_string(),
            "diff --combined dir one two/.env".to_string(),
            "@@@@ -1 -1 -1 +1 @@@@".to_string(),
            "+++COMBINED_SPACE_SECRET=space_secret_value".to_string(),
            "diff --cc src/app.rs".to_string(),
            "index 1111111,2222222..0000000".to_string(),
            "--- a/src/app.rs".to_string(),
            "+++ b/src/app.rs".to_string(),
            "@@@ -1,3 -1,3 +1,12 @@@".to_string(),
            "  pub fn keep_me() {}".to_string(),
            "++<<<<<<< HEAD".to_string(),
            format!("+ let tok = \"{ghp_tok}\";"),
            "++=======".to_string(),
            format!(" +let aws = \"{aws_tok}\";"),
            format!("++{pem_begin}"),
            "++MIIEpAIBAAKCAQEAConflictPemBody".to_string(),
            format!("++{pem_end}"),
            "++>>>>>>> feature".to_string(),
        ]
        .join("\n")
            + "\n";

        let redacted = redact_secret_patch(&patch);
        for leak in [
            "SECRET_A",
            "ours_secret_value",
            "SECRET_B",
            "theirs_secret_value",
            "QUOTED_CC_SECRET",
            "cafe_secret_value",
            "COMBINED_SPACE_SECRET",
            "space_secret_value",
            ghp_tok.as_str(),
            aws_tok.as_str(),
            "MIIEpAIBAAKCAQEAConflictPemBody",
            pem_begin.as_str(),
            pem_end.as_str(),
        ] {
            assert!(
                !redacted.contains(leak),
                "combined diff secret leaked ({leak}):\n{redacted}"
            );
        }
        assert_eq!(redacted.matches("[redacted secret diff]").count(), 3);
        assert_eq!(redacted.matches("[redacted secret]").count(), 2);
        assert_eq!(redacted.matches("[redacted private key]").count(), 1);
        assert!(redacted.contains("  pub fn keep_me() {}"));
        assert!(redacted.contains("+ let tok = \"[redacted secret]\";"));
        assert!(redacted.contains(" +let aws = \"[redacted secret]\";"));
        assert!(redacted.contains("++[redacted private key]"));
    }
}
