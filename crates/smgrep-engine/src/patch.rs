//! Native surgical and symbolic editing in Rust (`smg.patch` and `smg.edit`).
//!
//! Shares the same hardened atomic write pipeline between `smg.patch` and `smg.edit` (via Tree-sitter):
//! - Canonical path validator (`smgrep-core`) + autocorrective suggestions (`suggest.rs`);
//! - Unconditional write block on `.git/**`, `.smgrep/**`, `node_modules/**`, `.venv/**`,
//!   `venv/**`, `.smgrep.toml`, `.smgrepignore`, and secret files (`.env`, `.env.*`
//!   except `.env.example`/`.env.sample`/`.env.template`), regardless of `allow_ignored_read`;
//! - CRLF/LF normalization on match while preserving UTF-8 BOM (`\u{FEFF}`) and original EOL on write;
//! - Atomic write via `NamedTempFile::new_in(parent)` + `sync_all()` (`fsync`) + Unix permission
//!   preservation + safe internal symlink resolution (never replacing a symlink with a plain file);
//! - Anti-TOCTOU SHA-256 verification immediately before `persist`;
//! - Post-edit Tree-sitter syntax validation (`syntax_errors_delta` counting `ERROR`/`MISSING` nodes);
//! - Shared `compute_compact_diff` helper.

use crate::git::{is_pem_private_key_begin, is_pem_private_key_end, redact_inline_credentials};
use crate::ignore_rules::{is_secret_filename, ALWAYS_IGNORED_DIRS};
use crate::language::Language;
use crate::outline::{
    extract_outline_from_str, extract_symbol_byte_span, load_ts_language, resolve_symbol_outline,
};
use crate::suggest::{levenshtein, resolve_workspace_path_with_suggestions};
use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use smgrep_core::{normalize_rel_path, LspEditResult, PatchOptions, PatchResult};
use std::io::Write;
use std::path::Path;
use tempfile::NamedTempFile;
use tree_sitter::{Node, Parser};

const UTF8_BOM: &[u8] = &[0xEF, 0xBB, 0xBF];

/// Internal or dependency directories always blocked from agent writes.
const PROTECTED_WRITE_DIRS: &[&str] = &["node_modules", ".venv", "venv"];

/// Configuration and ignore files always blocked from agent writes to prevent
/// sandbox bypass via `[verify].commands`, `[lsp.*]`, or ignore-rule tampering.
const PROTECTED_CONFIG_FILES: &[&str] = &[
    ".smgrep.toml",
    ".smgrepignore",
    ".ckignore",
    ".osgrepignore",
];

/// Strict write block on internal/dependency directories (`.git/**`, `.smgrep/**`,
/// `node_modules/**`, `.venv/**`, `venv/**`), smgrep/legacy ignore config files
/// (`.smgrep.toml`, `.smgrepignore`, `.ckignore`, `.osgrepignore`), and secret files,
/// enforced unconditionally regardless of `allow_ignored_read`.
pub fn check_path_allowed_for_write(canon_root: &Path, canon_target: &Path) -> Result<()> {
    let rel_path = canon_target
        .strip_prefix(canon_root)
        .unwrap_or(canon_target);
    let rel_display = normalize_rel_path(canon_root, canon_target)?;

    for comp in rel_path.components() {
        let s = comp.as_os_str().to_string_lossy();
        if ALWAYS_IGNORED_DIRS
            .iter()
            .any(|d| s.eq_ignore_ascii_case(d))
            || PROTECTED_WRITE_DIRS
                .iter()
                .any(|d| s.eq_ignore_ascii_case(d))
        {
            bail!("Write blocked on protected internal path ({rel_display})");
        }
    }

    if let Some(fname) = canon_target.file_name().and_then(|s| s.to_str()) {
        if PROTECTED_CONFIG_FILES
            .iter()
            .any(|cfg| fname.eq_ignore_ascii_case(cfg))
        {
            bail!("Write blocked on protected configuration file ({rel_display})");
        }
        if is_secret_filename(fname) {
            bail!("Write blocked on secret file ({rel_display})");
        }
    }

    Ok(())
}

fn push_redacted_hunk_lines(
    all_lines: &[&str],
    start: usize,
    end: usize,
    sign: char,
    max_preview: usize,
    out: &mut Vec<String>,
) {
    let mut in_pem = false;
    for line in &all_lines[..start] {
        if is_pem_private_key_begin(line) {
            if !is_pem_private_key_end(line) {
                in_pem = true;
            }
        } else if in_pem && is_pem_private_key_end(line) {
            in_pem = false;
        }
    }

    let mut emitted_pem = false;
    let mut emitted_count = 0usize;
    let mut remaining = 0usize;
    let mut push_line = |formatted: String| {
        if emitted_count < max_preview {
            out.push(formatted);
            emitted_count += 1;
        } else {
            remaining += 1;
        }
    };

    for line in &all_lines[start..end] {
        if in_pem {
            if !emitted_pem {
                push_line(format!("{sign}[redacted private key]"));
                emitted_pem = true;
            }
            if is_pem_private_key_end(line) {
                in_pem = false;
                emitted_pem = false;
            }
            continue;
        }
        if is_pem_private_key_begin(line) {
            push_line(format!("{sign}[redacted private key]"));
            if !is_pem_private_key_end(line) {
                in_pem = true;
                emitted_pem = true;
            }
            continue;
        }
        push_line(format!("{sign}{}", redact_inline_credentials(line)));
    }
    if remaining > 0 {
        out.push(format!("{sign}... ({remaining} more lines)"));
    }
}

/// Computes a compact unified diff and approximate count of changed lines.
/// Shared across `smg.patch`, `smg.edit`, and `lsp.rs`.
pub fn compute_compact_diff(before: &str, after: &str) -> (usize, String) {
    let b_lines: Vec<&str> = before.lines().collect();
    let a_lines: Vec<&str> = after.lines().collect();

    let mut prefix = 0usize;
    while prefix < b_lines.len() && prefix < a_lines.len() && b_lines[prefix] == a_lines[prefix] {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix < b_lines.len().saturating_sub(prefix)
        && suffix < a_lines.len().saturating_sub(prefix)
        && b_lines[b_lines.len() - 1 - suffix] == a_lines[a_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let b_end = b_lines.len() - suffix;
    let a_end = a_lines.len() - suffix;
    let b_mid = &b_lines[prefix..b_end];
    let a_mid = &a_lines[prefix..a_end];
    let changed = b_mid.len().max(a_mid.len());
    if changed == 0 {
        return (0, String::new());
    }

    let mut out = Vec::new();
    out.push(format!(
        "@@ -{},{} +{},{} @@",
        prefix + 1,
        b_mid.len(),
        prefix + 1,
        a_mid.len()
    ));
    let max_preview = 24usize;
    push_redacted_hunk_lines(&b_lines, prefix, b_end, '-', max_preview, &mut out);
    push_redacted_hunk_lines(&a_lines, prefix, a_end, '+', max_preview, &mut out);
    (changed, out.join("\n"))
}

pub(crate) struct LoadedFile {
    pub(crate) raw_bytes: Vec<u8>,
    pub(crate) raw_sha256: [u8; 32],
    pub(crate) has_bom: bool,
    pub(crate) uses_crlf: bool,
    pub(crate) text_lf: String,
}

pub(crate) fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    let digest = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

pub(crate) fn load_file_preserving_format(path: &Path, rel: &str) -> Result<LoadedFile> {
    let raw =
        std::fs::read(path).with_context(|| format!("Failed to read file '{rel}' for editing"))?;
    let raw_sha256 = sha256_bytes(&raw);
    let has_bom = raw.starts_with(UTF8_BOM);
    let body_bytes = if has_bom {
        &raw[UTF8_BOM.len()..]
    } else {
        &raw
    };
    let text = String::from_utf8(body_bytes.to_vec())
        .with_context(|| format!("File '{rel}' is not valid UTF-8"))?;

    let crlf_count = text.matches("\r\n").count();
    let total_lf = text.bytes().filter(|&b| b == b'\n').count();
    let lone_lf_count = total_lf.saturating_sub(crlf_count);
    let uses_crlf = crlf_count > 0 && crlf_count >= lone_lf_count;

    let text_lf = if crlf_count > 0 {
        text.replace("\r\n", "\n")
    } else {
        text
    };

    Ok(LoadedFile {
        raw_bytes: raw,
        raw_sha256,
        has_bom,
        uses_crlf,
        text_lf,
    })
}

pub(crate) fn encode_preserving_format(text_lf: &str, has_bom: bool, uses_crlf: bool) -> Vec<u8> {
    let final_text = if uses_crlf {
        text_lf.replace('\n', "\r\n")
    } else {
        text_lf.to_string()
    };
    let mut out = Vec::with_capacity(final_text.len() + if has_bom { 3 } else { 0 });
    if has_bom {
        out.extend_from_slice(UTF8_BOM);
    }
    out.extend_from_slice(final_text.as_bytes());
    out
}

/// Counts `ERROR` and `MISSING` nodes in the Tree-sitter AST (0 for languages without a supported grammar).
fn count_syntax_errors(language: Language, source: &str) -> usize {
    if language == Language::Markdown {
        return 0;
    }
    let Some(ts_lang) = load_ts_language(language) else {
        return 0;
    };
    let mut parser = Parser::new();
    if parser.set_language(&ts_lang).is_err() {
        return 0;
    }
    let Some(tree) = parser.parse(source, None) else {
        return 0;
    };
    count_error_nodes(tree.root_node())
}

fn count_error_nodes(node: Node) -> usize {
    let mut count = usize::from(node.is_error() || node.is_missing());
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        count += count_error_nodes(child);
    }
    count
}

/// Performs hardened atomic write via `NamedTempFile::new_in`, `fsync`, Unix permission
/// preservation, and anti-TOCTOU SHA-256 verification immediately before `persist`.
pub(crate) fn commit_atomic_edit<F>(
    canon_target: &Path,
    rel: &str,
    initial_sha256: &[u8; 32],
    final_bytes: &[u8],
    before_persist_hook: F,
) -> Result<()>
where
    F: FnOnce(&Path),
{
    let parent = canon_target
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Invalid parent directory for '{rel}'"))?;

    let orig_perms = std::fs::metadata(canon_target)
        .with_context(|| format!("Failed to read metadata for '{rel}'"))?
        .permissions();

    let mut tmp = NamedTempFile::new_in(parent)
        .with_context(|| format!("Failed to create atomic temp file for '{rel}'"))?;
    tmp.write_all(final_bytes)
        .with_context(|| format!("Failed to write temporary content for '{rel}'"))?;
    tmp.as_file()
        .sync_all()
        .with_context(|| format!("Failed to fsync temporary file for '{rel}'"))?;
    std::fs::set_permissions(tmp.path(), orig_perms)
        .with_context(|| format!("Failed to preserve permissions on '{rel}'"))?;

    // Deterministic hook for anti-TOCTOU tests (no-op in production)
    before_persist_hook(canon_target);

    // Anti-TOCTOU verification immediately before persist
    let current_bytes = std::fs::read(canon_target)
        .with_context(|| format!("Failed to re-read '{rel}' for anti-TOCTOU validation"))?;
    if sha256_bytes(&current_bytes) != *initial_sha256 {
        bail!(
            "Concurrency conflict (anti-TOCTOU): '{rel}' was modified externally during edit. Re-read the file and retry."
        );
    }

    tmp.persist(canon_target)
        .map_err(|e| anyhow::anyhow!("Atomic persist failed for '{rel}': {}", e.error))?;
    Ok(())
}

/// Applies exact atomic replacement of `old_text` with `new_text` in `path`.
pub fn patch_file(
    workspace_root: &Path,
    path: &str,
    old_text: &str,
    new_text: &str,
    opts: &PatchOptions,
) -> Result<PatchResult> {
    patch_file_with_hook(workspace_root, path, old_text, new_text, opts, |_| {})
}

/// Pre-`persist` hook variant used in deterministic anti-TOCTOU protection tests.
pub fn patch_file_with_hook<F>(
    workspace_root: &Path,
    path: &str,
    old_text: &str,
    new_text: &str,
    opts: &PatchOptions,
    before_persist_hook: F,
) -> Result<PatchResult>
where
    F: FnOnce(&Path),
{
    if old_text.is_empty() {
        bail!("oldText cannot be empty in smg.edit(path, {{ oldText, newText }}).");
    }

    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
    // Canonical validator resolves internal symlinks inside workspace and blocks external escapes
    let canon_target = resolve_workspace_path_with_suggestions(&canon_root, path)?;
    check_path_allowed_for_write(&canon_root, &canon_target)?;
    let rel = normalize_rel_path(&canon_root, &canon_target)?;

    let loaded = load_file_preserving_format(&canon_target, &rel)?;
    let old_lf = old_text.replace("\r\n", "\n");
    let new_lf = new_text.replace("\r\n", "\n");

    let mut match_lines: Vec<usize> = Vec::new();
    let mut search_from = 0usize;
    while let Some(pos) = loaded.text_lf[search_from..].find(&old_lf) {
        let abs_pos = search_from + pos;
        let line_no = loaded.text_lf[..abs_pos]
            .bytes()
            .filter(|&b| b == b'\n')
            .count()
            + 1;
        match_lines.push(line_no);
        search_from = abs_pos + old_lf.len();
    }

    if match_lines.is_empty() {
        if let Some((closest_line, text)) = find_closest_line(&loaded.text_lf, &old_lf) {
            let start = closest_line.saturating_sub(3).max(1);
            let end = closest_line + 5;
            bail!(
                "oldText not found in {rel}. Closest line {closest_line}: {text} (use smg.read(\"{rel}\", {start}, {end}))."
            );
        }
        bail!("oldText not found in {rel}. Use smg.read(\"{rel}\", 1, 50) to inspect.");
    }

    if match_lines.len() > 1 && !opts.replace_all {
        let lines_str: Vec<String> = match_lines.iter().map(|n| n.to_string()).collect();
        bail!(
            "oldText matched {} times in {rel} (lines {}). Provide more surrounding context or pass {{ replaceAll: true }}.",
            match_lines.len(),
            lines_str.join(", ")
        );
    }

    let (after_lf, replacements) = if opts.replace_all {
        (loaded.text_lf.replace(&old_lf, &new_lf), match_lines.len())
    } else {
        (loaded.text_lf.replacen(&old_lf, &new_lf, 1), 1)
    };

    let lang = Language::from_path(&canon_target);
    let before_errs = count_syntax_errors(lang, &loaded.text_lf);
    let after_errs = count_syntax_errors(lang, &after_lf);
    let syntax_errors_delta = after_errs.saturating_sub(before_errs);

    let final_bytes = encode_preserving_format(&after_lf, loaded.has_bom, loaded.uses_crlf);
    commit_atomic_edit(
        &canon_target,
        &rel,
        &loaded.raw_sha256,
        &final_bytes,
        before_persist_hook,
    )?;

    let (lines_changed, diff) = compute_compact_diff(&loaded.text_lf, &after_lf);

    Ok(PatchResult {
        ok: true,
        path: rel,
        replacements,
        lines_changed,
        diff,
        syntax_errors_delta,
    })
}

/// Native Rust symbolic editing via Tree-sitter (`smg.edit`), without requiring `serena`.
///
/// Reuses the exact same hardened atomic pipeline as `smg.patch` (`.git/**`/`.smgrep/**`/secret blocks,
/// BOM and EOL preservation, `NamedTempFile::new_in` + `fsync` + permissions, anti-TOCTOU,
/// Tree-sitter syntax validation, and `compute_compact_diff`).
pub fn edit_symbol_native(
    workspace_root: &Path,
    path: &str,
    symbol: &str,
    new_body: &str,
    start_line: Option<usize>,
) -> Result<LspEditResult> {
    let trimmed_sym = symbol.trim();
    if trimmed_sym.is_empty() {
        bail!("symbol cannot be empty in smg.edit().");
    }

    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
    let canon_target = resolve_workspace_path_with_suggestions(&canon_root, path)?;
    check_path_allowed_for_write(&canon_root, &canon_target)?;
    let rel = normalize_rel_path(&canon_root, &canon_target)?;

    let loaded = load_file_preserving_format(&canon_target, &rel)?;
    let lang = Language::from_path(&canon_target);
    let syms = extract_outline_from_str(lang, &loaded.text_lf).with_context(|| {
        format!("Tree-sitter symbolic editing unsupported for '{rel}'. Use smg.edit(\"{rel}\", {{ oldText, newText }}).")
    })?;

    let chosen = resolve_symbol_outline(&canon_root, &rel, &syms, trimmed_sym, start_line)?;

    let new_body_lf = new_body.replace("\r\n", "\n");
    let replacement_trimmed = new_body_lf.trim_end_matches('\n');

    // Prefer exact Tree-sitter byte span so sibling declarations sharing start/end lines survive.
    let after_lf = if let Some((start_b, end_b)) =
        extract_symbol_byte_span(lang, &loaded.text_lf, &chosen)
    {
        let mut rebuilt = String::with_capacity(loaded.text_lf.len() + replacement_trimmed.len());
        rebuilt.push_str(&loaded.text_lf[..start_b]);
        rebuilt.push_str(replacement_trimmed);
        rebuilt.push_str(&loaded.text_lf[end_b..]);
        rebuilt
    } else {
        let had_trailing_nl = loaded.text_lf.ends_with('\n');
        let lines: Vec<&str> = loaded.text_lf.lines().collect();
        let start_idx = chosen.start_line.saturating_sub(1).min(lines.len());
        let end_idx = chosen.end_line.min(lines.len());

        let mut rebuilt: Vec<&str> = Vec::with_capacity(lines.len() + 16);
        rebuilt.extend_from_slice(&lines[..start_idx]);
        if !replacement_trimmed.is_empty() {
            rebuilt.extend(replacement_trimmed.lines());
        }
        if end_idx < lines.len() {
            rebuilt.extend_from_slice(&lines[end_idx..]);
        }

        let mut joined = rebuilt.join("\n");
        if had_trailing_nl && !joined.ends_with('\n') {
            joined.push('\n');
        }
        joined
    };

    let before_errs = count_syntax_errors(lang, &loaded.text_lf);
    let after_errs = count_syntax_errors(lang, &after_lf);
    let syntax_errors_delta = after_errs.saturating_sub(before_errs);

    let final_bytes = encode_preserving_format(&after_lf, loaded.has_bom, loaded.uses_crlf);
    commit_atomic_edit(
        &canon_target,
        &rel,
        &loaded.raw_sha256,
        &final_bytes,
        |_| {},
    )?;

    let (lines_changed, diff) = compute_compact_diff(&loaded.text_lf, &after_lf);

    Ok(LspEditResult {
        ok: true,
        path: rel,
        symbol: trimmed_sym.to_string(),
        lines_changed,
        diff,
        syntax_errors_delta,
    })
}

fn find_closest_line(content: &str, old_text: &str) -> Option<(usize, String)> {
    let needle = old_text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())?
        .to_lowercase();
    let needle_tokens: Vec<&str> = needle
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 2)
        .collect();

    let mut best: Option<(i32, usize, String)> = None;
    for (idx, raw_line) in content.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_lowercase();
        let mut score = 0i32;
        if lower.contains(&needle) || needle.contains(&lower) {
            score += 80;
        }
        for tok in &needle_tokens {
            if lower.contains(tok) {
                score += 20;
            }
        }
        if needle.len() <= 80 && lower.len() <= 80 {
            let dist = levenshtein(&needle, &lower);
            score += (30 - dist as i32).max(0);
        }
        if score >= 20 {
            let replace = match &best {
                None => true,
                Some((best_score, _, _)) => score > *best_score,
            };
            if replace {
                let preview: String = trimmed.chars().take(120).collect();
                best = Some((score, idx + 1, preview));
            }
        }
    }
    best.map(|(_, line, text)| (line, text))
}

#[cfg(test)]
mod p1_19_tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn p1_19_write_guards_are_case_insensitive_and_cover_ignore_files() {
        let dir = TempDir::new().unwrap();
        let root = dir.path().canonicalize().unwrap();

        for blocked in [
            ".GIT/config",
            "NODE_MODULES/pkg/index.js",
            ".SMGREP/manifest.json",
            ".ckignore",
            ".OSGREPIGNORE",
            ".smgrep.toml",
            ".smgrepignore",
        ] {
            let target = root.join(blocked);
            assert!(
                check_path_allowed_for_write(&root, &target).is_err(),
                "expected write blocked for {blocked}"
            );
        }

        // Owner policy: .gitignore stays editable by agents.
        assert!(check_path_allowed_for_write(&root, &root.join(".gitignore")).is_ok());
    }

    #[test]
    fn p1_19_edit_symbol_native_preserves_sibling_symbol_on_same_line() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("shared.ts");
        std::fs::write(&file, "const a = () => 1; const b = () => 2;\n").unwrap();

        let res = edit_symbol_native(dir.path(), "shared.ts", "a", "() => 10", None).unwrap();
        assert!(res.ok);
        let after = std::fs::read_to_string(&file).unwrap();
        assert!(
            after.contains("const b = () => 2;"),
            "sibling symbol destroyed!\n{after}"
        );
    }

    #[test]
    fn compute_compact_diff_redacts_inline_credentials_and_pem_blocks() {
        let old_tokens = [
            "ghp_111111111111111111111111111111111111",
            "github_pat_111111111111111111111111111111",
            "AKIA1234567890ABCDEF",
            "sk-proj-1111111111111111111111111111",
            "AIza12345678901234567890123456789012345",
            "xoxb-111111111111111111",
            "glpat-1111111111111111111111",
        ];
        let new_tokens = [
            "ghp_222222222222222222222222222222222222",
            "github_pat_222222222222222222222222222222",
            "AKIA0987654321FEDCBA",
            "sk-proj-2222222222222222222222222222",
            "AIza54321098765432109876543210987654321",
            "xoxb-222222222222222222",
            "glpat-2222222222222222222222",
        ];
        let before = format!(
            "API_KEY=your_key_here\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
            old_tokens[0],
            old_tokens[1],
            old_tokens[2],
            old_tokens[3],
            old_tokens[4],
            old_tokens[5],
            old_tokens[6],
        );
        let after = format!(
            "API_KEY=your_key_here\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
            new_tokens[0],
            new_tokens[1],
            new_tokens[2],
            new_tokens[3],
            new_tokens[4],
            new_tokens[5],
            new_tokens[6],
        );
        let (changed, diff) = compute_compact_diff(&before, &after);
        assert_eq!(changed, 7);
        for tok in old_tokens.into_iter().chain(new_tokens) {
            assert!(
                !diff.contains(tok),
                "raw secret leaked in diff: {tok}\n{diff}"
            );
        }
        assert_eq!(diff.matches("-[redacted secret]").count(), 7);
        assert_eq!(diff.matches("+[redacted secret]").count(), 7);

        // Placeholder text and ordinary code must stay intact.
        let (_, plain_diff) = compute_compact_diff(
            "API_KEY=your_key_here\nlet a = 1;\n",
            "API_KEY=your_key_here\nlet a = 2;\n",
        );
        assert!(plain_diff.contains("-let a = 1;"));
        assert!(plain_diff.contains("+let a = 2;"));
        assert!(!plain_diff.contains("[redacted"));
        let (_, placeholder_diff) =
            compute_compact_diff("API_KEY=your_key_here\n", "API_KEY=your_key_here_v2\n");
        assert!(placeholder_diff.contains("-API_KEY=your_key_here"));
        assert!(placeholder_diff.contains("+API_KEY=your_key_here_v2"));

        // Full PEM private key block redaction.
        let pem_before = "const k = `\nlet ok = true;\n`;\n";
        let pem_after = "const k = `\n-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAoldbody123456\nSECONDSECRETBODYLINE7890\n-----END RSA PRIVATE KEY-----\n`;\n";
        let (_, pem_diff) = compute_compact_diff(pem_before, pem_after);
        assert!(
            pem_diff.contains("+[redacted private key]"),
            "diff={pem_diff}"
        );
        assert!(!pem_diff.contains("MIIEowIBAAKCAQEAoldbody123456"));
        assert!(!pem_diff.contains("SECONDSECRETBODYLINE7890"));
        assert!(!pem_diff.contains("BEGIN RSA PRIVATE KEY"));
        assert!(!pem_diff.contains("END RSA PRIVATE KEY"));

        // Single-line edit inside an existing PEM private key block.
        let mid_before = "-----BEGIN EC PRIVATE KEY-----\nMHcCAQEEIoldsecretline111111\nKEEPSECRETBODYLINE222222\n-----END EC PRIVATE KEY-----\n";
        let mid_after = "-----BEGIN EC PRIVATE KEY-----\nMHcCAQEEInewsecretline999999\nKEEPSECRETBODYLINE222222\n-----END EC PRIVATE KEY-----\n";
        let (mid_changed, mid_diff) = compute_compact_diff(mid_before, mid_after);
        assert_eq!(mid_changed, 1);
        assert!(
            mid_diff.contains("-[redacted private key]"),
            "diff={mid_diff}"
        );
        assert!(
            mid_diff.contains("+[redacted private key]"),
            "diff={mid_diff}"
        );
        assert!(!mid_diff.contains("MHcCAQEEIoldsecretline111111"));
        assert!(!mid_diff.contains("MHcCAQEEInewsecretline999999"));
    }

    #[test]
    fn patch_file_and_edit_symbol_redact_secrets_in_returned_diff() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("creds.rs");
        let old_secret = "ghp_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let new_secret = "ghp_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let sym_new_secret = "sk-proj-cccccccccccccccccccccccccccc";
        std::fs::write(
            &file,
            format!("pub fn token() -> &'static str {{\n    \"{old_secret}\"\n}}\n"),
        )
        .unwrap();

        let patched = patch_file(
            dir.path(),
            "creds.rs",
            old_secret,
            new_secret,
            &PatchOptions::default(),
        )
        .unwrap();
        assert!(patched.ok);
        assert!(
            patched.diff.contains("[redacted secret]"),
            "diff={}",
            patched.diff
        );
        assert!(!patched.diff.contains(old_secret));
        assert!(!patched.diff.contains(new_secret));
        let on_disk = std::fs::read_to_string(&file).unwrap();
        assert!(on_disk.contains(new_secret));

        let edited = edit_symbol_native(
            dir.path(),
            "creds.rs",
            "token",
            &format!("pub fn token() -> &'static str {{\n    \"{sym_new_secret}\"\n}}"),
            None,
        )
        .unwrap();
        assert!(edited.ok);
        assert!(
            edited.diff.contains("[redacted secret]"),
            "diff={}",
            edited.diff
        );
        assert!(!edited.diff.contains(new_secret));
        assert!(!edited.diff.contains(sym_new_secret));
        let on_disk_after = std::fs::read_to_string(&file).unwrap();
        assert!(on_disk_after.contains(sym_new_secret));
    }
}
