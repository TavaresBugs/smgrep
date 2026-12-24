//! Surgical 1-indexed line-range reader (`smg.read`) with strict path traversal and symlink guards.

use crate::suggest::resolve_workspace_path_with_suggestions;
use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

const BINARY_VISUAL_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "webp", "gif", "bmp", "ico", "tiff", "pdf",
];

const BINARY_AUDIO_EXTENSIONS: &[&str] = &["wav", "mp3", "m4a", "ogg", "flac", "aac", "opus"];

fn has_extension_in(path: &Path, allow: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.trim().to_ascii_lowercase())
        .is_some_and(|ext| allow.contains(&ext.as_str()))
}

fn ensure_readable_text_file(resolved: &Path, display_path: &str) -> Result<()> {
    if has_extension_in(resolved, BINARY_VISUAL_EXTENSIONS) {
        bail!(
            "Cannot read binary/visual file '{display_path}'; inspect the file or matching page directly instead of calling read."
        );
    }
    if has_extension_in(resolved, BINARY_AUDIO_EXTENSIONS) {
        bail!(
            "Cannot read binary/audio file '{display_path}'; play or inspect the matching timestamp range instead of calling read."
        );
    }
    let mut f =
        File::open(resolved).with_context(|| format!("Failed to open file: {display_path}"))?;
    let mut probe = [0u8; 8192];
    let n = f
        .read(&mut probe)
        .with_context(|| format!("Failed to probe file: {display_path}"))?;
    if probe[..n].contains(&0) {
        bail!(
            "Cannot read binary/visual file '{display_path}'; inspect the file or matching page directly instead of calling read."
        );
    }
    Ok(())
}

/// Reads lines `start_line..=end_line` (1-indexed, inclusive) from `path` inside `workspace_root`.
///
/// Blocks any attempt to escape the workspace root (`../`, external absolute paths,
/// or symlinks pointing outside the repository).
pub fn read_lines(
    workspace_root: &Path,
    path: &str,
    start_line: usize,
    end_line: usize,
) -> Result<String> {
    read_lines_with_allow_ignored(
        workspace_root,
        path,
        start_line,
        end_line,
        crate::ignore_rules::allow_ignored_read_from_env(),
    )
}

/// Reads lines `start_line..=end_line` (1-indexed, inclusive) from `path` inside `workspace_root`,
/// applying an explicit `allow_ignored` policy for gitignored non-secret files.
pub fn read_lines_with_allow_ignored(
    workspace_root: &Path,
    path: &str,
    start_line: usize,
    end_line: usize,
    allow_ignored: bool,
) -> Result<String> {
    if start_line == 0 || end_line == 0 {
        bail!("start_line and end_line are 1-indexed and must be >= 1");
    }
    if end_line < start_line {
        bail!("end_line ({end_line}) must be >= start_line ({start_line})");
    }

    let resolved = resolve_workspace_path_with_suggestions(workspace_root, path)?;
    let canon_root = workspace_root.canonicalize()?;
    crate::ignore_rules::check_path_allowed_for_read(&canon_root, &resolved, allow_ignored)?;
    if !resolved.is_file() {
        bail!("Path is not a regular file: {path}");
    }
    ensure_readable_text_file(&resolved, path)?;

    let file = File::open(&resolved).with_context(|| format!("Failed to open file: {path}"))?;
    let mut reader = BufReader::new(file);

    let mut selected = Vec::new();
    let mut raw_buf = Vec::new();
    let mut line_no = 0usize;
    loop {
        raw_buf.clear();
        let n = reader
            .read_until(b'\n', &mut raw_buf)
            .with_context(|| format!("Failed to read line {} of {path}", line_no + 1))?;
        if n == 0 {
            break;
        }
        line_no += 1;
        if line_no < start_line {
            continue;
        }
        if line_no > end_line {
            break;
        }
        while matches!(raw_buf.last(), Some(b'\n' | b'\r')) {
            raw_buf.pop();
        }
        selected.push(String::from_utf8_lossy(&raw_buf).into_owned());
    }

    Ok(selected.join("\n"))
}

/// Default line cap for raw line-range reads (`read` / `smg.read(path, start, end)`).
///
/// Does **not** cap AST symbol reads (`read_symbol` / `smgrep symbol`): symbol reading has no
/// artificial line cap and relies on `SMGREP_MAX_OUTPUT_BYTES` for payload protection.
pub const DEFAULT_READ_MAX_LINES: usize = 150;

/// Result of a bounded line-range read.
#[derive(Debug, Clone)]
pub struct BoundedReadResult {
    pub content: String,
    pub actual_end: usize,
    pub line_count: usize,
    pub truncated: bool,
}

/// Reads lines `start_line..=end_line`, optionally capping the slice to `max_lines`.
pub fn read_lines_bounded(
    workspace_root: &Path,
    path: &str,
    start_line: usize,
    end_line: usize,
    max_lines: Option<usize>,
) -> Result<BoundedReadResult> {
    if start_line == 0 || end_line == 0 {
        bail!("start_line and end_line are 1-indexed and must be >= 1");
    }
    if end_line < start_line {
        bail!("end_line ({end_line}) must be >= start_line ({start_line})");
    }
    let effective_end = match max_lines {
        Some(cap) => end_line.min(start_line.saturating_add(cap.max(1) - 1)),
        None => end_line,
    };
    let content = read_lines(workspace_root, path, start_line, effective_end)?;
    let line_count = content.lines().count();
    let actual_end = if line_count == 0 {
        start_line
    } else {
        start_line + line_count - 1
    };
    let truncated = max_lines.is_some_and(|cap| end_line > effective_end && line_count >= cap);
    Ok(BoundedReadResult {
        content,
        actual_end,
        line_count,
        truncated,
    })
}

/// Reads a single symbol's body via native Tree-sitter outline.
///
/// Has no artificial 150-line cap:
/// - `max_lines: None` returns the full symbol (`start_line..=end_line`).
/// - `max_lines: Some(n)` caps the slice to `n` lines without an upper clamp.
///
/// Payload size protection lives at the byte layer (`SMGREP_MAX_OUTPUT_BYTES` /
/// [`smgrep_core::DEFAULT_MAX_OUTPUT_BYTES`]). When byte truncation occurs, `truncated` is `true`
/// and `end` reports the exact last line included.
pub fn read_symbol(
    workspace_root: &Path,
    path: &str,
    symbol: &str,
    start_line: Option<usize>,
    max_lines: Option<usize>,
) -> Result<smgrep_core::ReadSymbolResult> {
    read_symbol_with_max_bytes(
        workspace_root,
        path,
        symbol,
        start_line,
        max_lines,
        smgrep_core::max_output_bytes_from_env(),
    )
}

/// Reads a single symbol's body with an explicit byte cap on `content`.
///
/// When either `max_lines` or `max_bytes` truncates the body, `truncated` is set to `true` and
/// `end` reflects the exact 1-indexed line where the returned body stopped.
pub fn read_symbol_with_max_bytes(
    workspace_root: &Path,
    path: &str,
    symbol: &str,
    start_line: Option<usize>,
    max_lines: Option<usize>,
    max_bytes: usize,
) -> Result<smgrep_core::ReadSymbolResult> {
    read_symbol_with_options(
        workspace_root,
        path,
        symbol,
        start_line,
        max_lines,
        max_bytes,
        crate::ignore_rules::allow_ignored_read_from_env(),
    )
}

/// Reads a single symbol's body with explicit `max_bytes` and `allow_ignored` overrides.
pub fn read_symbol_with_options(
    workspace_root: &Path,
    path: &str,
    symbol: &str,
    start_line: Option<usize>,
    max_lines: Option<usize>,
    max_bytes: usize,
    allow_ignored: bool,
) -> Result<smgrep_core::ReadSymbolResult> {
    let resolved = resolve_workspace_path_with_suggestions(workspace_root, path)?;
    let canon_root = workspace_root.canonicalize()?;
    crate::ignore_rules::check_path_allowed_for_read(&canon_root, &resolved, allow_ignored)?;
    if !resolved.is_file() {
        bail!("Path is not a regular file: {path}");
    }
    ensure_readable_text_file(&resolved, path)?;
    let rel = smgrep_core::normalize_rel_path(&canon_root, &resolved)?;
    let raw_bytes =
        std::fs::read(&resolved).with_context(|| format!("Failed to read file: {path}"))?;
    let source = String::from_utf8_lossy(&raw_bytes);
    let language = crate::language::Language::from_path(&resolved);
    let syms = crate::outline::extract_outline_from_str(language, &source)
        .with_context(|| format!("Tree-sitter symbol read unsupported for {rel}"))?;
    let chosen =
        crate::outline::resolve_symbol_outline(&canon_root, &rel, &syms, symbol, start_line)?;

    let total_lines = chosen.end_line.saturating_sub(chosen.start_line) + 1;
    let line_capped_end = match max_lines {
        Some(n) => chosen
            .end_line
            .min(chosen.start_line.saturating_add(n.max(1) - 1)),
        None => chosen.end_line,
    };

    let all_lines: Vec<&str> = source.lines().collect();
    let s_idx = chosen.start_line.saturating_sub(1).min(all_lines.len());
    let e_idx = line_capped_end.min(all_lines.len());
    let slice = &all_lines[s_idx..e_idx];

    let mut used_bytes = 0usize;
    let mut kept = 0usize;
    let mut byte_truncated = false;
    for line in slice {
        let sep = usize::from(kept > 0);
        let needed = sep + line.len();
        if used_bytes + needed > max_bytes {
            byte_truncated = true;
            break;
        }
        used_bytes += needed;
        kept += 1;
    }

    let (actual_end, content) = if kept == 0 {
        // First line alone exceeds `max_bytes`: return empty slice anchored at `start_line`
        // (or truncated warning via `truncated = true` and `end = start_line`).
        (chosen.start_line, String::new())
    } else {
        (chosen.start_line + kept - 1, slice[..kept].join("\n"))
    };
    let line_truncated = line_capped_end < chosen.end_line;
    let truncated = line_truncated || byte_truncated;

    Ok(smgrep_core::ReadSymbolResult {
        path: rel,
        symbol: chosen.name,
        kind: chosen.kind,
        start: chosen.start_line,
        end: actual_end,
        total_lines,
        truncated,
        content,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn read_symbol_returns_full_body_without_150_line_cap_and_honors_explicit_max_lines() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("big.ts");
        let mut src = String::from("export function smallFn(a: number) {\n  return a + 1;\n}\n\nexport function hugeFn() {\n");
        for i in 0..180 {
            src.push_str(&format!("  const v{i} = {i};\n"));
        }
        src.push_str("  return 0;\n}\n");
        std::fs::write(&file, src).unwrap();

        let small = read_symbol(dir.path(), "big.ts", "smallFn", None, None).unwrap();
        assert_eq!(small.symbol, "smallFn");
        assert_eq!(small.start, 1);
        assert_eq!(small.end, 3);
        assert!(!small.truncated);
        assert!(small.content.contains("return a + 1;"));

        let huge_full = read_symbol(dir.path(), "big.ts", "hugeFn", None, None).unwrap();
        assert_eq!(huge_full.symbol, "hugeFn");
        assert!(!huge_full.truncated);
        assert_eq!(huge_full.total_lines, 183);
        assert_eq!(huge_full.end - huge_full.start + 1, 183);
        assert!(huge_full.content.contains("const v0 = 0;"));
        assert!(huge_full.content.contains("const v179 = 179;"));

        let huge_explicit = read_symbol(dir.path(), "big.ts", "hugeFn", None, Some(165)).unwrap();
        assert!(huge_explicit.truncated);
        assert_eq!(huge_explicit.end - huge_explicit.start + 1, 165);
    }

    #[test]
    fn read_symbol_1000_line_function_full_and_byte_truncated() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("thousand.rs");
        let mut lines: Vec<String> = (1..120).map(|i| format!("// pad {i}")).collect();
        lines.push("pub fn giant_fn() {".to_string()); // line 120
        for i in 1..999 {
            lines.push(format!("    let x_{i} = {i};")); // lines 121..=1118
        }
        lines.push("}".to_string()); // line 1119
        assert_eq!(lines.len(), 1119);
        std::fs::write(&file, lines.join("\n")).unwrap();

        let full = read_symbol(dir.path(), "thousand.rs", "giant_fn", None, None).unwrap();
        assert_eq!(full.start, 120);
        assert_eq!(full.end, 1119);
        assert_eq!(full.total_lines, 1000);
        assert!(!full.truncated);
        assert!(full.content.starts_with("pub fn giant_fn() {"));
        assert!(full.content.ends_with('}'));

        let limited =
            read_symbol_with_max_bytes(dir.path(), "thousand.rs", "giant_fn", None, None, 200)
                .unwrap();
        assert_eq!(limited.start, 120);
        assert_eq!(limited.total_lines, 1000);
        assert!(limited.truncated);
        assert!(limited.end >= 120 && limited.end < 1119);
        assert!(limited.content.len() <= 200);
        let expected_lines = limited.end - limited.start + 1;
        assert_eq!(limited.content.lines().count(), expected_lines);
        assert!(limited
            .content
            .lines()
            .last()
            .unwrap()
            .contains(&format!("x_{}", limited.end - 120)));
    }

    #[test]
    fn read_symbol_reads_exported_ts_const_object() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("weights.ts");
        std::fs::write(
            &file,
            "export const WEIGHTS = {\n  winRate: 15,\n  profitFactor: 25,\n};\nexport function noop() { return 0; }\n",
        )
        .unwrap();

        let weights = read_symbol(dir.path(), "weights.ts", "WEIGHTS", None, None).unwrap();
        assert_eq!(weights.symbol, "WEIGHTS");
        assert_eq!(weights.kind, "const");
        assert_eq!(weights.start, 1);
        assert_eq!(weights.end, 4);
        assert!(!weights.truncated);
        assert!(weights.content.contains("profitFactor: 25"));

        let bounded = read_lines_bounded(dir.path(), "weights.ts", 1, 500, Some(2)).unwrap();
        assert_eq!(bounded.actual_end, 2);
        assert!(bounded.truncated);
    }

    #[test]
    fn read_lines_blocks_visual_and_binary_files_with_friendly_error() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();

        std::fs::write(
            root.join("diagram.png"),
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
        )
        .unwrap();
        std::fs::write(
            root.join("manual.pdf"),
            b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n",
        )
        .unwrap();
        std::fs::write(root.join("blob.dat"), b"header\x00binary_payload\n").unwrap();

        for name in ["diagram.png", "manual.pdf", "blob.dat"] {
            let err = read_lines(root, name, 1, 10).unwrap_err().to_string();
            assert!(
                err.contains("Cannot read binary/visual file"),
                "unexpected error for {name}: {err}"
            );
            assert!(err.contains(name), "error should mention '{name}': {err}");
        }

        std::fs::write(root.join("call.mp3"), b"ID3\x03\x00\x00").unwrap();
        std::fs::write(root.join("voice.wav"), b"RIFF\x24\x00\x00\x00WAVE").unwrap();
        for name in ["call.mp3", "voice.wav"] {
            let err = read_lines(root, name, 1, 10).unwrap_err().to_string();
            assert!(
                err.contains("Cannot read binary/audio file"),
                "unexpected error for {name}: {err}"
            );
            assert!(err.contains(name), "error should mention '{name}': {err}");
        }
    }

    #[test]
    fn read_lines_and_symbol_with_explicit_allow_ignored_override() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        std::fs::write(root.join(".gitignore"), "ignored.rs\n").unwrap();
        std::fs::write(
            root.join("ignored.rs"),
            "pub fn hidden_helper() -> usize {\n    let a = 1;\n    let b = 2;\n    a + b\n}\n",
        )
        .unwrap();
        std::fs::write(root.join(".env"), "SECRET=1\n").unwrap();

        assert!(read_lines_with_allow_ignored(root, "ignored.rs", 1, 5, false).is_err());
        let ok = read_lines_with_allow_ignored(root, "ignored.rs", 1, 5, true).unwrap();
        assert!(ok.contains("hidden_helper"));
        assert!(read_lines_with_allow_ignored(root, ".env", 1, 5, true).is_err());

        assert!(read_symbol_with_options(
            root,
            "ignored.rs",
            "hidden_helper",
            None,
            None,
            1024,
            false
        )
        .is_err());
        let sym =
            read_symbol_with_options(root, "ignored.rs", "hidden_helper", None, None, 40, true)
                .unwrap();
        assert!(sym.truncated);
        assert!(sym.content.len() <= 40);
    }
}
