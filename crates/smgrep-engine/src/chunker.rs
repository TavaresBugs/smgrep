//! Coherent `mgrep`-style chunker (~65 lines: min=30, target=65, max=100, overlap=10)
//! preserving AST function/class/heading boundaries (Tree-sitter + structural fallback)
//! and symbol metadata for lexical boosts and `--snippet`.

use crate::language::Language;
use crate::outline::extract_outline_from_str;
use serde::{Deserialize, Serialize};
use smgrep_core::SymbolOutline;
use std::collections::BTreeSet;
use std::path::Path;

/// Minimum lines before accepting a chunk closing boundary.
pub const DEFAULT_MIN_CHUNK_LINES: usize = 30;
/// Target lines per chunk (~65 lines `mgrep`-style).
pub const DEFAULT_TARGET_CHUNK_LINES: usize = 65;
/// Maximum lines per chunk before breaking at the boundary closest to target.
pub const DEFAULT_MAX_CHUNK_LINES: usize = 100;
/// Overlapping lines between consecutive chunks of long files.
pub const DEFAULT_OVERLAP_LINES: usize = 10;
/// Safety character cap per chunk (prevents overflow on long minified lines and stays near the
/// physical 2048-token window of `embeddinggemma-2` to avoid silent truncation and vector dilution).
pub const DEFAULT_MAX_CHUNK_CHARS: usize = 8000;
/// Minimum line span for emitting a standalone symbol chunk in `ChunkMode::Ast`.
pub const AST_MIN_STANDALONE_LINES: usize = 10;
/// Maximum line span for emitting a single unsplit symbol chunk in `ChunkMode::Ast`.
///
/// Exists due to the embedder's physical context limit (2048 tokens in `embeddinggemma-2`) and to
/// prevent vector dilution on very large functions. Larger symbols are split in the index while
/// remaining readable in full via `read_symbol` / `smgrep symbol`.
pub const AST_MAX_SYMBOL_LINES: usize = 150;
/// Maximum contiguous leading doc-comment / attribute lines attached to an AST symbol.
const MAX_LEADING_PREAMBLE_LINES: usize = 25;

/// Chunking strategy (`Ast` symbol-aligned default vs opt-out `Lines65` windowing).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChunkMode {
    Lines65,
    #[default]
    Ast,
}

impl ChunkMode {
    /// Reads `SMGREP_CHUNK_MODE` (`"lines65"` / `"lines"` opts back into `Lines65`; default is `Ast`).
    pub fn from_env() -> Self {
        match std::env::var("SMGREP_CHUNK_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("lines65" | "lines") => Self::Lines65,
            _ => Self::Ast,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeChunk {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub symbol: Option<String>,
    pub kind: Option<String>,
    pub signature: Option<String>,
    pub content: String,
}

#[derive(Debug, Clone, Copy)]
pub struct ChunkerConfig {
    pub min_lines: usize,
    pub target_lines: usize,
    pub max_lines: usize,
    pub overlap_lines: usize,
    pub max_chunk_chars: usize,
    pub mode: ChunkMode,
}

impl ChunkerConfig {
    pub fn from_env() -> Self {
        Self {
            mode: ChunkMode::from_env(),
            ..Self::default()
        }
    }
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            min_lines: DEFAULT_MIN_CHUNK_LINES,
            target_lines: DEFAULT_TARGET_CHUNK_LINES,
            max_lines: DEFAULT_MAX_CHUNK_LINES,
            overlap_lines: DEFAULT_OVERLAP_LINES,
            max_chunk_chars: DEFAULT_MAX_CHUNK_CHARS,
            mode: ChunkMode::Ast,
        }
    }
}

/// Splits a file into AST symbol-aligned chunks (default `ChunkMode::Ast`: standalone `10..=150L`
/// symbols, micro definitions grouped, oversized symbols split with parent symbol metadata) or
/// coherent ~65-line windows (`ChunkMode::Lines65` via `SMGREP_CHUNK_MODE=lines65`).
pub fn chunk_file_content(rel_path: &str, source: &str, cfg: ChunkerConfig) -> Vec<CodeChunk> {
    if source.trim().is_empty() {
        return Vec::new();
    }

    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let n = lines.len();
    let max_lines = cfg.max_lines.max(cfg.min_lines).max(1);
    let max_chars = cfg.max_chunk_chars.max(256);

    let lang = Language::from_path(Path::new(rel_path));
    let raw_symbols = extract_outline_from_str(lang, source).unwrap_or_default();
    let has_methods = raw_symbols.iter().any(|s| s.kind == "method");
    let symbols: Vec<SymbolOutline> = raw_symbols
        .into_iter()
        .filter(|s| !(s.kind == "impl" && has_methods))
        .collect();

    // Whole file fits in 1 coherent chunk (<= 100 lines and <= character cap).
    // Applied before `ChunkMode::Ast` so short files keep doc-comments attached to their implementation.
    if n <= max_lines && source.len() <= max_chars {
        let content = lines.join("\n");
        if content.trim().is_empty() {
            return Vec::new();
        }
        let meta = pick_chunk_metadata(&symbols, lang, 1, n);
        return enforce_chunk_caps(
            vec![CodeChunk {
                path: rel_path.to_string(),
                start_line: 1,
                end_line: n,
                symbol: meta.symbol,
                kind: meta.kind,
                signature: meta.signature,
                content,
            }],
            rel_path,
            &lines,
            &symbols,
            lang,
            cfg,
            max_lines,
        );
    }

    let (mut raw_chunks, line_cap) =
        if cfg.mode == ChunkMode::Ast && lang != Language::Markdown && !symbols.is_empty() {
            (
                chunk_file_content_ast(rel_path, &lines, &symbols, lang, cfg),
                AST_MAX_SYMBOL_LINES.max(max_lines),
            )
        } else {
            (
                chunk_lines_range(rel_path, &lines, &symbols, lang, 0, n, cfg, None),
                max_lines,
            )
        };

    if lang == Language::Rust {
        let cfg_test_ranges = find_rust_cfg_test_ranges(&lines);
        if !cfg_test_ranges.is_empty() {
            for ch in &mut raw_chunks {
                if cfg_test_ranges
                    .iter()
                    .any(|&(r_start, r_end)| ch.start_line >= r_start && ch.end_line <= r_end)
                {
                    ch.kind = match ch.kind.take() {
                        Some(k) if k.starts_with("test") => Some(k),
                        Some(k) => Some(format!("test_{k}")),
                        None => Some("test".to_string()),
                    };
                }
            }
        }
    }

    enforce_chunk_caps(raw_chunks, rel_path, &lines, &symbols, lang, cfg, line_cap)
}

/// Splits a single string into UTF-8-safe slices where each slice fits within `max_chars`
/// both by Unicode scalar count and byte length (advancing at least one scalar to guarantee progress).
fn split_utf8_chunks(text: &str, max_chars: usize) -> Vec<String> {
    let limit = max_chars.max(1);
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut bytes = 0usize;
    let mut chars = 0usize;

    for (idx, ch) in text.char_indices() {
        let ch_bytes = ch.len_utf8();
        if chars > 0 && (bytes + ch_bytes > limit || chars + 1 > limit) {
            out.push(text[start..idx].to_string());
            start = idx;
            bytes = 0;
            chars = 0;
        }
        bytes += ch_bytes;
        chars += 1;
    }
    if start < text.len() {
        out.push(text[start..].to_string());
    }
    out
}

/// Reusable final emission guard that enforces `line_cap` and `cfg.max_chunk_chars` on every chunk
/// regardless of whether it came from AST symbol assembly, micro-buffer flushing, or line windowing.
fn enforce_chunk_caps(
    chunks: Vec<CodeChunk>,
    rel_path: &str,
    lines: &[&str],
    symbols: &[SymbolOutline],
    lang: Language,
    cfg: ChunkerConfig,
    line_cap: usize,
) -> Vec<CodeChunk> {
    let max_chars = cfg.max_chunk_chars.max(256);
    let mut out = Vec::with_capacity(chunks.len());

    for ch in chunks {
        let span = ch.end_line.saturating_sub(ch.start_line) + 1;
        let line_bounded = if span > line_cap {
            let override_meta = ch.symbol.as_ref().map(|_| ChunkMeta {
                symbol: ch.symbol.clone(),
                kind: ch.kind.clone(),
                signature: ch.signature.clone(),
            });
            chunk_lines_range(
                rel_path,
                lines,
                symbols,
                lang,
                ch.start_line.saturating_sub(1),
                ch.end_line.min(lines.len()),
                cfg,
                override_meta.as_ref(),
            )
        } else {
            vec![ch]
        };

        for item in line_bounded {
            if item.content.len() <= max_chars && item.content.chars().count() <= max_chars {
                out.push(item);
                continue;
            }
            push_char_bounded_chunk(&mut out, item, max_chars);
        }
    }

    out
}

fn push_char_bounded_chunk(out: &mut Vec<CodeChunk>, item: CodeChunk, max_chars: usize) {
    let item_lines: Vec<&str> = item.content.split('\n').collect();
    let mut buf: Vec<&str> = Vec::new();
    let mut buf_start = item.start_line;
    let mut buf_bytes = 0usize;
    let mut buf_chars = 0usize;

    let flush_buf =
        |out: &mut Vec<CodeChunk>, buf: &mut Vec<&str>, start_line: usize, item: &CodeChunk| {
            if buf.is_empty() {
                return;
            }
            let end_line = start_line + buf.len() - 1;
            let content = buf.join("\n");
            buf.clear();
            if content.trim().is_empty() {
                return;
            }
            out.push(CodeChunk {
                path: item.path.clone(),
                start_line,
                end_line,
                symbol: item.symbol.clone(),
                kind: item.kind.clone(),
                signature: item.signature.clone(),
                content,
            });
        };

    for (offset, &line) in item_lines.iter().enumerate() {
        let line_no = item.start_line + offset;
        let line_bytes = line.len();
        let line_chars = line.chars().count();

        if line_bytes > max_chars || line_chars > max_chars {
            flush_buf(out, &mut buf, buf_start, &item);
            for slice in split_utf8_chunks(line, max_chars) {
                if slice.trim().is_empty() {
                    continue;
                }
                out.push(CodeChunk {
                    path: item.path.clone(),
                    start_line: line_no,
                    end_line: line_no,
                    symbol: item.symbol.clone(),
                    kind: item.kind.clone(),
                    signature: item.signature.clone(),
                    content: slice,
                });
            }
            buf_start = line_no + 1;
            buf_bytes = 0;
            buf_chars = 0;
            continue;
        }

        let sep = usize::from(!buf.is_empty());
        if !buf.is_empty()
            && (buf_bytes + sep + line_bytes > max_chars
                || buf_chars + sep + line_chars > max_chars)
        {
            flush_buf(out, &mut buf, buf_start, &item);
            buf_start = line_no;
            buf_bytes = 0;
            buf_chars = 0;
        }
        if buf.is_empty() {
            buf_start = line_no;
        }
        let sep_now = usize::from(!buf.is_empty());
        buf.push(line);
        buf_bytes += sep_now + line_bytes;
        buf_chars += sep_now + line_chars;
    }

    flush_buf(out, &mut buf, buf_start, &item);
}

fn is_container_kind(kind: &str) -> bool {
    matches!(
        kind,
        "class" | "impl" | "mod" | "module" | "trait" | "namespace"
    )
}

fn slice_char_len(lines: &[&str], start: usize, end: usize) -> usize {
    lines[start..end].iter().map(|l| l.len() + 1).sum()
}

fn is_punctuation_only(text: &str) -> bool {
    !text.chars().any(|c| c.is_alphanumeric())
}

fn try_attach_punctuation_to_prev(
    out: &mut [CodeChunk],
    lines: &[&str],
    start: usize,
    end: usize,
    line_cap: usize,
    max_chars: usize,
) -> bool {
    let Some(prev) = out.last_mut() else {
        return false;
    };
    let prev_start = prev.start_line.saturating_sub(1);
    let prev_end = prev.end_line;
    if start < prev_end || end <= prev_end {
        return false;
    }
    if !lines[prev_end..start].iter().all(|l| l.trim().is_empty()) {
        return false;
    }
    if end - prev_start > line_cap {
        return false;
    }
    if slice_char_len(lines, prev_start, end) > max_chars {
        return false;
    }
    prev.end_line = end;
    prev.content = lines[prev_start..end].join("\n");
    true
}

#[allow(clippy::too_many_arguments)]
fn flush_micro_buffer(
    out: &mut Vec<CodeChunk>,
    rel_path: &str,
    lines: &[&str],
    symbols: &[SymbolOutline],
    lang: Language,
    line_cap: usize,
    max_chars: usize,
    pending: &mut Option<(usize, usize)>,
) {
    let Some((mut start, mut end)) = pending.take() else {
        return;
    };
    while start < end && lines[start].trim().is_empty() {
        start += 1;
    }
    while end > start && lines[end - 1].trim().is_empty() {
        end -= 1;
    }
    if start >= end {
        return;
    }
    let content = lines[start..end].join("\n");
    if content.trim().is_empty() {
        return;
    }
    if is_punctuation_only(&content) && (!out.is_empty() || start > 0) {
        let _ = try_attach_punctuation_to_prev(out, lines, start, end, line_cap, max_chars);
        return;
    }
    let start_line = start + 1;
    let end_line = end;
    let meta = pick_chunk_metadata(symbols, lang, start_line, end_line);
    out.push(CodeChunk {
        path: rel_path.to_string(),
        start_line,
        end_line,
        symbol: meta.symbol,
        kind: meta.kind,
        signature: meta.signature,
        content,
    });
}

fn scan_back_to_opener(
    lines: &[&str],
    idx: usize,
    lower_bound: usize,
    is_opener: impl Fn(&str) -> bool,
    should_abort: impl Fn(&str) -> bool,
) -> Option<usize> {
    let mut j = idx;
    while j > lower_bound {
        j -= 1;
        let t = lines[j].trim();
        if should_abort(t) {
            return None;
        }
        if is_opener(t) {
            return Some(j);
        }
    }
    None
}

/// Walks backwards from `sym_start` (0-based) to attach contiguous leading doc-comments,
/// comments, attributes, and decorators up to `MAX_LEADING_PREAMBLE_LINES` without crossing
/// `floor` or any blank line.
fn attach_leading_preamble_start(
    lines: &[&str],
    sym_start: usize,
    floor: usize,
    lang: Language,
) -> usize {
    let lower_bound = floor.max(sym_start.saturating_sub(MAX_LEADING_PREAMBLE_LINES));
    let mut pos = sym_start;

    while pos > lower_bound {
        let idx = pos - 1;
        let trimmed = lines[idx].trim();
        if trimmed.is_empty() {
            break;
        }

        // Single-line comments / doc-comments (exclude Rust inner module doc-comments `//!`).
        if trimmed.starts_with("//") {
            if trimmed.starts_with("//!") {
                break;
            }
            pos = idx;
            continue;
        }

        // Hash comments for Python / Ruby / Shell (exclude `#!` shebangs).
        if matches!(lang, Language::Python | Language::Ruby | Language::Shell)
            && trimmed.starts_with('#')
        {
            if trimmed.starts_with("#!") {
                break;
            }
            pos = idx;
            continue;
        }

        // Block comments ending with `*/` (exclude Rust inner block doc-comments `/*!`).
        if trimmed.ends_with("*/") {
            if trimmed.starts_with("/*") {
                if trimmed.starts_with("/*!") {
                    break;
                }
                pos = idx;
                continue;
            }
            if trimmed.contains("/*") {
                break;
            }
            if let Some(open_idx) = scan_back_to_opener(
                lines,
                idx,
                lower_bound,
                |t| t.starts_with("/*") && !t.starts_with("/*!"),
                |t| {
                    t.starts_with("/*!")
                        || (!t.starts_with("/*") && t.contains("/*"))
                        || t.ends_with("*/")
                },
            ) {
                pos = open_idx;
                continue;
            }
            break;
        }

        // Rust outer attributes: single-line `#[...]` and multi-line `#[...\n)]` / `#[...\n]`.
        // Exclude Rust inner module attributes `#![...]`.
        if lang == Language::Rust {
            if trimmed.starts_with("#![") {
                break;
            }
            if trimmed.starts_with("#[") {
                pos = idx;
                continue;
            }
            if trimmed.ends_with(']') {
                if let Some(open_idx) = scan_back_to_opener(
                    lines,
                    idx,
                    lower_bound,
                    |t| t.starts_with("#["),
                    |t| t.is_empty() || t.starts_with("#!["),
                ) {
                    pos = open_idx;
                    continue;
                }
                break;
            }
        }

        // Decorators `@decorator` and multi-line `@decorator(...)` for Python/TS/JS/Java/Kotlin.
        if matches!(
            lang,
            Language::Python
                | Language::TypeScript
                | Language::Tsx
                | Language::JavaScript
                | Language::Java
                | Language::Kotlin
        ) {
            if trimmed.starts_with('@') {
                pos = idx;
                continue;
            }
            if trimmed.ends_with(')') {
                if let Some(open_idx) = scan_back_to_opener(
                    lines,
                    idx,
                    lower_bound,
                    |t| t.starts_with('@') && t.matches('(').count() > t.matches(')').count(),
                    str::is_empty,
                ) {
                    pos = open_idx;
                    continue;
                }
                break;
            }
        }

        // C# attributes `[Attr]` and multi-line `[Attr(...)]`.
        if lang == Language::CSharp {
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                pos = idx;
                continue;
            }
            if trimmed.ends_with(']') {
                if let Some(open_idx) = scan_back_to_opener(
                    lines,
                    idx,
                    lower_bound,
                    |t| t.starts_with('['),
                    str::is_empty,
                ) {
                    pos = open_idx;
                    continue;
                }
                break;
            }
        }

        break;
    }

    pos
}

fn is_rust_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn match_rust_cfg_test_attr(s: &str) -> Option<usize> {
    let mut rest = s.strip_prefix('#')?.trim_start();
    rest = rest.strip_prefix('[')?.trim_start();
    rest = rest.strip_prefix("cfg")?.trim_start();
    rest = rest.strip_prefix('(')?.trim_start();
    rest = rest.strip_prefix("test")?.trim_start();
    rest = rest.strip_prefix(')')?.trim_start();
    rest = rest.strip_prefix(']')?;
    Some(s.len() - rest.len())
}

/// Finds 1-based inclusive line ranges `(cfg_line, close_line)` of Rust items guarded by
/// `#[cfg(test)]` that have a braced body (e.g., inline `#[cfg(test)] mod tests { ... }`).
fn find_rust_cfg_test_ranges(lines: &[&str]) -> Vec<(usize, usize)> {
    enum ScanState {
        Scanning,
        WaitingForOpenBrace {
            cfg_line: usize,
            paren_depth: usize,
            bracket_depth: usize,
        },
        InBlock {
            cfg_line: usize,
            brace_depth: usize,
        },
    }

    let mut ranges = Vec::new();
    let mut state = ScanState::Scanning;
    let mut block_comment_depth = 0usize;
    let mut in_string = false;
    let mut in_raw_string: Option<usize> = None;

    for (line_idx, &line) in lines.iter().enumerate() {
        let bytes = line.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;

        while i < len {
            if let Some(hashes) = in_raw_string {
                if bytes[i] == b'"'
                    && i + 1 + hashes <= len
                    && bytes[i + 1..i + 1 + hashes].iter().all(|&b| b == b'#')
                {
                    i += 1 + hashes;
                    in_raw_string = None;
                } else {
                    i += 1;
                }
                continue;
            }

            if in_string {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                } else if bytes[i] == b'"' {
                    in_string = false;
                    i += 1;
                } else {
                    i += 1;
                }
                continue;
            }

            if block_comment_depth > 0 {
                if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    block_comment_depth += 1;
                    i += 2;
                } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    block_comment_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }

            // Line comment skips the remainder of this line.
            if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                break;
            }

            // Block comment start.
            if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_comment_depth = 1;
                i += 2;
                continue;
            }

            // Raw string literal: `r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`.
            if bytes[i] == b'r' {
                let valid_prefix = i == 0
                    || !is_rust_ident_continue(bytes[i - 1])
                    || ((bytes[i - 1] == b'b' || bytes[i - 1] == b'c')
                        && (i == 1 || !is_rust_ident_continue(bytes[i - 2])));
                if valid_prefix {
                    let mut j = i + 1;
                    while j < len && bytes[j] == b'#' {
                        j += 1;
                    }
                    if j < len && bytes[j] == b'"' {
                        in_raw_string = Some(j - (i + 1));
                        i = j + 1;
                        continue;
                    }
                }
            }

            // Normal string literal.
            if bytes[i] == b'"' {
                in_string = true;
                i += 1;
                continue;
            }

            // Char literal vs lifetime (`'{'`, `'}'`, `'\''`, `'\u{7b}'` vs `'a`).
            if bytes[i] == b'\'' {
                let rest = &line[i + 1..];
                if rest.starts_with('\\') {
                    let mut chars = rest.char_indices();
                    chars.next(); // `\`
                    let _ = chars.next(); // escaped char
                    if let Some((close_idx, _)) = chars.take(10).find(|&(_, ch)| ch == '\'') {
                        i += 1 + close_idx + 1;
                        continue;
                    }
                } else {
                    let mut chars = rest.char_indices();
                    if let Some((_, ch)) = chars.next() {
                        if ch != '\'' {
                            if let Some((close_idx, '\'')) = chars.next() {
                                i += 1 + close_idx + 1;
                                continue;
                            }
                        }
                    }
                }
                i += 1;
                continue;
            }

            match state {
                ScanState::Scanning => {
                    if bytes[i] == b'#' {
                        if let Some(consumed) = match_rust_cfg_test_attr(&line[i..]) {
                            state = ScanState::WaitingForOpenBrace {
                                cfg_line: line_idx + 1,
                                paren_depth: 0,
                                bracket_depth: 0,
                            };
                            i += consumed;
                            continue;
                        }
                    }
                }
                ScanState::WaitingForOpenBrace {
                    cfg_line,
                    ref mut paren_depth,
                    ref mut bracket_depth,
                } => match bytes[i] {
                    b'(' => *paren_depth += 1,
                    b')' => *paren_depth = paren_depth.saturating_sub(1),
                    b'[' => *bracket_depth += 1,
                    b']' => *bracket_depth = bracket_depth.saturating_sub(1),
                    b';' if *paren_depth == 0 && *bracket_depth == 0 => {
                        state = ScanState::Scanning;
                    }
                    b'{' if *paren_depth == 0 && *bracket_depth == 0 => {
                        state = ScanState::InBlock {
                            cfg_line,
                            brace_depth: 1,
                        };
                    }
                    _ => {}
                },
                ScanState::InBlock {
                    cfg_line,
                    ref mut brace_depth,
                } => match bytes[i] {
                    b'{' => *brace_depth += 1,
                    b'}' => {
                        *brace_depth -= 1;
                        if *brace_depth == 0 {
                            ranges.push((cfg_line, line_idx + 1));
                            state = ScanState::Scanning;
                        }
                    }
                    _ => {}
                },
            }

            i += 1;
        }
    }

    ranges
}

struct AstSegment<'a> {
    start: usize,
    end: usize,
    body_span: usize,
    sym: Option<&'a SymbolOutline>,
}

fn build_ast_segments<'a>(
    lines: &[&str],
    chosen: &[&'a SymbolOutline],
    lang: Language,
    max_chars: usize,
) -> Vec<AstSegment<'a>> {
    let n = lines.len();
    let mut segments: Vec<AstSegment<'a>> = Vec::new();
    let mut cursor = 0usize;
    for sym in chosen {
        let s = sym.start_line.saturating_sub(1).min(n);
        let e = sym.end_line.min(n).max(s);
        let mut eff_start = if e > s {
            attach_leading_preamble_start(lines, s, cursor, lang)
        } else {
            s
        };
        if ((e - s) <= AST_MAX_SYMBOL_LINES && (e - eff_start) > AST_MAX_SYMBOL_LINES)
            || (slice_char_len(lines, s, e) <= max_chars
                && slice_char_len(lines, eff_start, e) > max_chars)
        {
            eff_start = s;
        }
        if eff_start > cursor {
            segments.push(AstSegment {
                start: cursor,
                end: eff_start,
                body_span: 0,
                sym: None,
            });
        }
        if e > eff_start {
            segments.push(AstSegment {
                start: eff_start,
                end: e,
                body_span: e - s,
                sym: Some(sym),
            });
        }
        cursor = e;
    }
    if cursor < n {
        segments.push(AstSegment {
            start: cursor,
            end: n,
            body_span: 0,
            sym: None,
        });
    }
    segments
}

fn chunk_file_content_ast(
    rel_path: &str,
    lines: &[&str],
    symbols: &[SymbolOutline],
    lang: Language,
    cfg: ChunkerConfig,
) -> Vec<CodeChunk> {
    let n = lines.len();
    let max_chars = cfg.max_chunk_chars.max(256);
    let target_lines = cfg.target_lines.max(AST_MIN_STANDALONE_LINES);

    // Drop container symbols that enclose other extracted symbols so classes/impls do not duplicate methods.
    let mut leaves: Vec<&SymbolOutline> = symbols
        .iter()
        .filter(|sym| {
            if !is_container_kind(&sym.kind) {
                return true;
            }
            !symbols.iter().any(|other| {
                !std::ptr::eq(*sym, other)
                    && other.start_line >= sym.start_line
                    && other.end_line <= sym.end_line
                    && other.end_line.saturating_sub(other.start_line)
                        < sym.end_line.saturating_sub(sym.start_line)
            })
        })
        .collect();
    leaves.sort_by_key(|s| (s.start_line, std::cmp::Reverse(s.end_line)));

    // Keep non-overlapping top symbols (inner helpers stay inside their enclosing <=150L function).
    let mut chosen: Vec<&SymbolOutline> = Vec::new();
    let mut covered_end = 0usize;
    for sym in leaves {
        let s = sym.start_line.clamp(1, n);
        let e = sym.end_line.clamp(s, n);
        if s > covered_end {
            chosen.push(sym);
            covered_end = e;
        }
    }

    if chosen.is_empty() {
        return chunk_lines_range(rel_path, lines, symbols, lang, 0, n, cfg, None);
    }

    let segments = build_ast_segments(lines, &chosen, lang, max_chars);

    let mut chunks = Vec::new();
    let mut pending: Option<(usize, usize)> = None;

    for seg in segments {
        let span = seg.end - seg.start;
        let chars = slice_char_len(lines, seg.start, seg.end);
        if let Some(sym) = seg.sym {
            if seg.body_span >= AST_MIN_STANDALONE_LINES
                && span <= AST_MAX_SYMBOL_LINES
                && chars <= max_chars
            {
                flush_micro_buffer(
                    &mut chunks,
                    rel_path,
                    lines,
                    symbols,
                    lang,
                    AST_MAX_SYMBOL_LINES,
                    max_chars,
                    &mut pending,
                );
                let content = lines[seg.start..seg.end].join("\n");
                if !content.trim().is_empty() {
                    chunks.push(CodeChunk {
                        path: rel_path.to_string(),
                        start_line: seg.start + 1,
                        end_line: seg.end,
                        symbol: Some(sym.name.clone()),
                        kind: Some(sym.kind.clone()),
                        signature: sym.signature.clone(),
                        content,
                    });
                }
                continue;
            }
            if span > AST_MAX_SYMBOL_LINES || chars > max_chars {
                flush_micro_buffer(
                    &mut chunks,
                    rel_path,
                    lines,
                    symbols,
                    lang,
                    AST_MAX_SYMBOL_LINES,
                    max_chars,
                    &mut pending,
                );
                let parent_meta = ChunkMeta {
                    symbol: Some(sym.name.clone()),
                    kind: Some(sym.kind.clone()),
                    signature: sym.signature.clone(),
                };
                chunks.extend(chunk_lines_range(
                    rel_path,
                    lines,
                    symbols,
                    lang,
                    seg.start,
                    seg.end,
                    cfg,
                    Some(&parent_meta),
                ));
                continue;
            }
        }

        // Micro symbol (<10L) or non-symbol gap: pack adjacent items cleanly up to target_lines.
        let is_blank = lines[seg.start..seg.end]
            .iter()
            .all(|l| l.trim().is_empty());
        if is_blank {
            continue;
        }
        if let Some((ps, _pe)) = pending {
            let combined_span = seg.end - ps;
            let combined_chars = slice_char_len(lines, ps, seg.end);
            if combined_span > target_lines || combined_chars > max_chars {
                flush_micro_buffer(
                    &mut chunks,
                    rel_path,
                    lines,
                    symbols,
                    lang,
                    AST_MAX_SYMBOL_LINES,
                    max_chars,
                    &mut pending,
                );
                pending = Some((seg.start, seg.end));
            } else {
                pending = Some((ps, seg.end));
            }
        } else {
            pending = Some((seg.start, seg.end));
        }
    }
    flush_micro_buffer(
        &mut chunks,
        rel_path,
        lines,
        symbols,
        lang,
        AST_MAX_SYMBOL_LINES,
        max_chars,
        &mut pending,
    );

    chunks
}

#[allow(clippy::too_many_arguments)]
fn chunk_lines_range(
    rel_path: &str,
    lines: &[&str],
    symbols: &[SymbolOutline],
    lang: Language,
    range_start: usize,
    range_end: usize,
    cfg: ChunkerConfig,
    override_meta: Option<&ChunkMeta>,
) -> Vec<CodeChunk> {
    let n = range_end.min(lines.len());
    let max_lines = cfg.max_lines.max(cfg.min_lines).max(1);
    let min_lines = cfg.min_lines.min(max_lines).max(1);
    let target_lines = cfg.target_lines.clamp(min_lines, max_lines);
    let overlap_lines = cfg.overlap_lines.min(max_lines.saturating_sub(1));
    let max_chars = cfg.max_chunk_chars.max(256);

    // Collect structural boundaries (0-based): AST symbols + top/low-indentation declarations.
    let mut b_set: BTreeSet<usize> = BTreeSet::new();
    b_set.insert(range_start);
    for sym in symbols {
        let idx = sym.start_line.saturating_sub(1);
        if idx > range_start && idx < n {
            b_set.insert(idx);
        }
    }
    for (idx, line) in lines
        .iter()
        .enumerate()
        .take(n)
        .skip(range_start.saturating_add(1))
    {
        let stripped = line.trim_start();
        let indent = line.len().saturating_sub(stripped.len());
        if indent <= 4 && looks_like_structural_boundary(stripped) {
            b_set.insert(idx);
        }
    }
    let boundaries: Vec<usize> = b_set.into_iter().collect();

    let mut chunks = Vec::new();
    let mut i = range_start;
    while i < n {
        let remaining = n - i;
        let mut end = if remaining <= max_lines {
            n
        } else {
            let ideal = i + target_lines;
            let lo = i + min_lines;
            let hi = (i + max_lines).min(n);

            // Prefer structural (AST/block) boundary within [i + min_lines, i + max_lines] closest to target.
            let best_boundary = boundaries
                .iter()
                .copied()
                .filter(|&b| b >= lo && b <= hi)
                .min_by_key(|&b| b.abs_diff(ideal));

            if let Some(b) = best_boundary {
                b
            } else {
                // Fallback: blank line closest to target within [lo, hi].
                let best_blank = (lo..hi)
                    .filter(|&idx| lines[idx].trim().is_empty())
                    .min_by_key(|&idx| idx.abs_diff(ideal));
                match best_blank {
                    Some(idx) => (idx + 1).min(n),
                    None => ideal.min(n),
                }
            }
        };

        if end <= i {
            end = (i + target_lines).min(n);
        }

        // Ensure slice does not exceed character cap on files with long/minified lines.
        let mut chars = 0usize;
        for (offset, line) in lines[i..end].iter().enumerate() {
            chars += line.len() + 1;
            if chars > max_chars && offset > 0 {
                end = i + offset;
                break;
            }
        }

        let content = lines[i..end].join("\n");
        if !content.trim().is_empty() {
            if !chunks.is_empty() && is_punctuation_only(&content) {
                let mut s = i;
                let mut e = end;
                while s < e && lines[s].trim().is_empty() {
                    s += 1;
                }
                while e > s && lines[e - 1].trim().is_empty() {
                    e -= 1;
                }
                if s < e {
                    let attach_start = s.max(chunks.last().map_or(0, |c: &CodeChunk| c.end_line));
                    let _ = try_attach_punctuation_to_prev(
                        &mut chunks,
                        lines,
                        attach_start,
                        e,
                        max_lines,
                        max_chars,
                    );
                }
            } else {
                let start_line = i + 1;
                let end_line = end;
                let meta = match override_meta {
                    Some(m) => ChunkMeta {
                        symbol: m.symbol.clone(),
                        kind: m.kind.clone(),
                        signature: m.signature.clone(),
                    },
                    None => pick_chunk_metadata(symbols, lang, start_line, end_line),
                };
                chunks.push(CodeChunk {
                    path: rel_path.to_string(),
                    start_line,
                    end_line,
                    symbol: meta.symbol,
                    kind: meta.kind,
                    signature: meta.signature,
                    content,
                });
            }
        }

        if end >= n {
            break;
        }

        let mut next_i = end.saturating_sub(overlap_lines).max(i + 1);
        if let Some(snap) = boundaries
            .iter()
            .copied()
            .find(|&b| b >= next_i && b <= end.min(next_i + 3))
        {
            next_i = snap;
        }
        i = next_i;
    }

    chunks
}

struct ChunkMeta {
    symbol: Option<String>,
    kind: Option<String>,
    signature: Option<String>,
}

fn pick_chunk_metadata(
    symbols: &[SymbolOutline],
    lang: Language,
    start_line: usize,
    end_line: usize,
) -> ChunkMeta {
    // 1. Prefer symbol starting inside the chunk (or with largest line overlap).
    let starting_inside = symbols
        .iter()
        .filter(|s| s.start_line >= start_line && s.start_line <= end_line)
        .max_by_key(|s| {
            let ov_start = s.start_line.max(start_line);
            let ov_end = s.end_line.min(end_line);
            let overlap = ov_end.saturating_sub(ov_start) + 1;
            (overlap, std::cmp::Reverse(s.start_line))
        });

    let chosen = starting_inside.or_else(|| {
        symbols
            .iter()
            .filter(|s| s.start_line <= end_line && s.end_line >= start_line)
            .max_by_key(|s| {
                let ov_start = s.start_line.max(start_line);
                let ov_end = s.end_line.min(end_line);
                ov_end.saturating_sub(ov_start) + 1
            })
    });

    if let Some(sym) = chosen {
        return ChunkMeta {
            symbol: Some(sym.name.clone()),
            kind: Some(sym.kind.clone()),
            signature: sym.signature.clone(),
        };
    }

    ChunkMeta {
        symbol: None,
        kind: if lang == Language::Markdown {
            Some("markdown".to_string())
        } else {
            Some("block".to_string())
        },
        signature: None,
    }
}

fn looks_like_structural_boundary(stripped: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "export ",
        "async function ",
        "function ",
        "class ",
        "interface ",
        "enum ",
        "def ",
        "async def ",
        "pub fn ",
        "pub async fn ",
        "fn ",
        "async fn ",
        "pub struct ",
        "struct ",
        "pub enum ",
        "pub trait ",
        "trait ",
        "impl ",
        "CREATE TABLE ",
        "CREATE INDEX ",
        "CREATE VIEW ",
        "fun ",
        "suspend fun ",
        "inline fun ",
        "private fun ",
        "internal fun ",
        "override fun ",
        "data class ",
        "sealed class ",
        "sealed interface ",
        "enum class ",
        "annotation class ",
        "object ",
        "companion object",
        "typealias ",
        "# ",
        "## ",
        "### ",
        "#### ",
    ];
    if PREFIXES.iter().any(|p| stripped.starts_with(p)) {
        return true;
    }
    if (stripped.starts_with("type ") || stripped.starts_with("pub type "))
        && stripped.contains('=')
    {
        return true;
    }
    if (stripped.starts_with("const ") || stripped.starts_with("let "))
        && (stripped.contains("=>") || stripped.contains("async ("))
    {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_adjacent_small_functions_into_coherent_65_line_chunks() {
        // 24 small functions of ~7 lines each = ~192 lines
        let mut src = String::new();
        for idx in 0..24 {
            src.push_str(&format!(
                "export function handleRule{idx}(price: number): number {{\n  const base = price * 1.{idx};\n  const guard = base > 0 ? base : 0;\n  const delta = guard - 0.5;\n  return Math.max(0, delta);\n}}\n\n"
            ));
        }

        let chunks = chunk_file_content("src/rules.ts", &src, ChunkerConfig::default());
        assert!(
            chunks.len() >= 2 && chunks.len() <= 6,
            "Expected 2..6 coherent chunks (~65 lines), got {}",
            chunks.len()
        );
        for (idx, ch) in chunks.iter().enumerate() {
            let span = ch.end_line - ch.start_line + 1;
            assert!(
                span <= DEFAULT_MAX_CHUNK_LINES,
                "Chunk {idx} exceeded max_lines ({span} > {DEFAULT_MAX_CHUNK_LINES})"
            );
            if idx + 1 < chunks.len() {
                assert!(
                    span >= DEFAULT_MIN_CHUNK_LINES,
                    "Non-final chunk {idx} became micro ({span} < {DEFAULT_MIN_CHUNK_LINES})"
                );
            }
        }
    }

    #[test]
    fn single_file_under_100_lines_stays_coherent_without_micro_splitting() {
        let mut src = String::new();
        for idx in 0..10 {
            src.push_str(&format!(
                "pub fn helper_{idx}(x: i32) -> i32 {{\n    let y = x + {idx};\n    y * 2\n}}\n\n"
            ));
        }
        let chunks = chunk_file_content("src/helpers.rs", &src, ChunkerConfig::default());
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].start_line, 1);
        assert!(chunks[0].symbol.is_some());
    }

    #[test]
    fn kotlin_file_chunks_carry_ast_symbol_metadata() {
        let mut src = String::from("package demo.player\n\nclass RecoveryController {\n");
        for idx in 0..26 {
            src.push_str(&format!(
                "    fun handleDrop{idx}(code: Int): Boolean {{\n        val retry = code > {idx}\n        return retry\n    }}\n\n"
            ));
        }
        src.push_str("}\n");
        let chunks = chunk_file_content(
            "app/src/RecoveryController.kt",
            &src,
            ChunkerConfig::default(),
        );
        assert!(chunks.len() >= 2);
        assert!(chunks
            .iter()
            .any(|c| c.symbol.as_deref() == Some("RecoveryController")
                || c.symbol
                    .as_deref()
                    .is_some_and(|s| s.starts_with("handleDrop"))));
    }

    #[test]
    fn ast_mode_keeps_medium_functions_exact_and_groups_micro_helpers() {
        let mut src = String::from("def tiny_a(x):\n    y = x + 1\n    return y\n\n");
        src.push_str("def tiny_b(x):\n    y = x + 2\n    return y\n\n");
        src.push_str("def alpha(items):\n");
        for i in 0..14 {
            src.push_str(&format!(
                "    v{i} = items[{i}] if len(items) > {i} else 0\n"
            ));
        }
        src.push_str("    return v0\n\n");
        src.push_str("def huge_fn(data):\n");
        for i in 0..168 {
            src.push_str(&format!("    acc{i} = data.get('k{i}', {i})\n"));
        }
        src.push_str("    return acc0\n");

        let cfg = ChunkerConfig {
            mode: ChunkMode::Ast,
            ..ChunkerConfig::default()
        };
        let chunks = chunk_file_content("whisper/demo.py", &src, cfg);
        let alpha = chunks
            .iter()
            .find(|c| c.symbol.as_deref() == Some("alpha"))
            .expect("alpha chunk");
        assert_eq!(alpha.start_line, 9);
        assert_eq!(alpha.end_line, 24);
        assert!(chunks
            .iter()
            .any(|c| c.content.contains("def tiny_a") && c.content.contains("def tiny_b")));
        let huge_slices: Vec<_> = chunks
            .iter()
            .filter(|c| c.symbol.as_deref() == Some("huge_fn"))
            .collect();
        assert!(
            huge_slices.len() >= 2,
            "expected huge_fn split into >=2 slices"
        );
    }

    #[test]
    fn ast_mode_keeps_short_file_with_doc_comment_as_single_chunk() {
        let src = "\
/**
 * Encrypts broker credentials with AES-256-GCM before persisting to disk.
 */
import { createCipheriv } from 'node:crypto';

export function encryptSecret(value: string): string {
  const cipher = createCipheriv('aes-256-gcm', Buffer.alloc(32), Buffer.alloc(12));
  return cipher.update(value, 'utf8', 'hex') + cipher.final('hex');
}

export function decryptSecret(payload: string): string {
  return payload.trim();
}
";
        let cfg = ChunkerConfig {
            mode: ChunkMode::Ast,
            ..ChunkerConfig::default()
        };
        let chunks = chunk_file_content("src/crypto.ts", src, cfg);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[0].end_line, src.lines().count());
        assert!(chunks[0].content.contains("encryptSecret"));
    }

    #[test]
    fn ast_mode_splits_non_symbol_gap_over_150_lines_with_full_coverage() {
        let mut src = String::from("function head() {\n  return 1;\n}\n");
        for i in 0..220 {
            src.push_str(&format!("const row_{i} = {i};\n"));
        }
        src.push_str("function tail() {\n  return 2;\n}\n");

        let cfg = ChunkerConfig {
            mode: ChunkMode::Ast,
            ..ChunkerConfig::default()
        };
        let chunks = chunk_file_content("src/gap.ts", &src, cfg);
        assert!(
            chunks
                .iter()
                .all(|c| c.end_line.saturating_sub(c.start_line) < AST_MAX_SYMBOL_LINES),
            "found chunk > {AST_MAX_SYMBOL_LINES}L"
        );
        assert!(chunks
            .iter()
            .all(|c| c.content.len() <= cfg.max_chunk_chars));

        let mut covered = std::collections::HashSet::new();
        for ch in &chunks {
            for ln in ch.start_line..=ch.end_line {
                covered.insert(ln);
            }
        }
        for (idx, line) in src.lines().enumerate() {
            if !line.trim().is_empty() {
                assert!(covered.contains(&(idx + 1)), "uncovered line {}", idx + 1);
            }
        }
    }

    #[test]
    fn ast_mode_splits_block_and_single_multibyte_line_over_8000_chars() {
        // (b) Multi-line block > 8000 chars with <= 150 lines
        let mut block = String::from("export function anchor() {\n  return 0;\n}\n");
        for i in 0..40 {
            block.push_str(&format!("const s_{i} = '{}';\n", "a".repeat(250)));
        }
        let cfg = ChunkerConfig {
            mode: ChunkMode::Ast,
            ..ChunkerConfig::default()
        };
        let block_chunks = chunk_file_content("src/wide_block.ts", &block, cfg);
        assert!(block_chunks.len() >= 2);
        for ch in &block_chunks {
            assert!(
                ch.content.len() <= cfg.max_chunk_chars
                    && ch.content.chars().count() <= cfg.max_chunk_chars,
                "chunk exceeded max_chunk_chars: bytes={} chars={}",
                ch.content.len(),
                ch.content.chars().count()
            );
        }
        let mut block_cov = std::collections::HashSet::new();
        for ch in &block_chunks {
            for ln in ch.start_line..=ch.end_line {
                block_cov.insert(ln);
            }
        }
        for (idx, line) in block.lines().enumerate() {
            if !line.trim().is_empty() {
                assert!(
                    block_cov.contains(&(idx + 1)),
                    "uncovered block line {}",
                    idx + 1
                );
            }
        }

        // (c) Single line > 8000 chars with multibyte UTF-8 characters (é = 2B, 🚀 = 4B)
        let prefix = "export const blob = '";
        let payload = "é🚀".repeat(2600); // 5200 chars, 15600 bytes
        let single = format!("// header\n{prefix}{payload}';\n// footer\n");
        let single_chunks = chunk_file_content("src/utf8_blob.ts", &single, cfg);
        let line2_chunks: Vec<_> = single_chunks
            .iter()
            .filter(|c| c.start_line == 2 && c.end_line == 2)
            .collect();
        assert!(
            line2_chunks.len() >= 2,
            "expected oversized single line to split into >=2 UTF-8-safe chunks, got {}",
            line2_chunks.len()
        );
        let reassembled: String = line2_chunks.iter().map(|c| c.content.as_str()).collect();
        assert_eq!(reassembled, format!("{prefix}{payload}';"));
        for ch in &single_chunks {
            assert!(
                ch.content.len() <= cfg.max_chunk_chars
                    && ch.content.chars().count() <= cfg.max_chunk_chars
            );
        }
        assert!(single_chunks.iter().any(|c| c.start_line == 1));
        assert!(single_chunks.iter().any(|c| c.end_line == 3));
    }

    #[test]
    fn ast_mode_attaches_leading_doc_comments_and_attrs_without_inner_or_blank_detached() {
        let mut src = String::from(
            "\
//! Inner module doc comment must NOT attach to the first function.
#![allow(dead_code)]

// Standalone file note separated by a blank line must NOT attach.

/// Splits a code file into AST chunks by symbol boundaries.
/// Preserves doc-comments and outer attributes with the symbol.
#[allow(clippy::too_many_arguments)]
#[tool(
    name = \"split_ast\",
    description = \"Splits files into AST chunks\"
)]
pub fn split_ast_symbol(items: &[i32]) -> i32 {
    let mut total = 0;
    for (idx, val) in items.iter().enumerate() {
        if idx % 2 == 0 {
            total += *val;
        } else {
            total -= *val;
        }
    }
    let adjusted = total.saturating_add(1);
    let clamped = adjusted.clamp(-100, 100);
    clamped * 2
}

",
        );

        // Pad file over DEFAULT_MAX_CHUNK_LINES so `ChunkMode::Ast` runs instead of the <=100L single-chunk path.
        for idx in 0..8 {
            src.push_str(&format!(
                "/// Padding helper {idx}.\n#[inline]\npub fn pad_fn_{idx}(x: i32) -> i32 {{\n"
            ));
            for step in 0..10 {
                src.push_str(&format!("    let v{step} = x.wrapping_add({step});\n"));
            }
            src.push_str("    v0 + v9\n}\n\n");
        }

        let cfg = ChunkerConfig {
            mode: ChunkMode::Ast,
            ..ChunkerConfig::default()
        };
        let chunks = chunk_file_content("src/ast_preamble.rs", &src, cfg);

        let target = chunks
            .iter()
            .find(|c| c.symbol.as_deref() == Some("split_ast_symbol"))
            .expect("split_ast_symbol chunk");
        assert!(
            target
                .content
                .contains("/// Splits a code file into AST chunks by symbol boundaries."),
            "doc comment should attach to split_ast_symbol:\n{}",
            target.content
        );
        assert!(
            target
                .content
                .contains("#[allow(clippy::too_many_arguments)]"),
            "single-line outer attr should attach:\n{}",
            target.content
        );
        assert!(
            target.content.contains("#[tool(") && target.content.contains("name = \"split_ast\""),
            "multi-line outer attr should attach:\n{}",
            target.content
        );
        assert!(
            !target.content.contains("//! Inner module doc comment"),
            "inner module doc comment must NOT attach:\n{}",
            target.content
        );
        assert!(
            !target.content.contains("#![allow(dead_code)]"),
            "inner module attr must NOT attach:\n{}",
            target.content
        );
        assert!(
            !target.content.contains("Standalone file note"),
            "blank-separated comment must NOT attach:\n{}",
            target.content
        );

        // No orphan `symbol: None` chunk should hold the attached doc-comment or attributes.
        assert!(
            !chunks.iter().any(|c| c.symbol.is_none()
                && (c.content.contains("Splits a code file into AST chunks")
                    || c.content.contains("#[tool("))),
            "doc-comment/attr leaked into an orphan symbol:None chunk"
        );
    }

    #[test]
    fn rust_cfg_test_module_tags_test_and_helper_chunks_but_not_production() {
        let mut src = String::from(
            "\
#[cfg(test)]
mod external_tests;

",
        );
        for idx in 0..5 {
            src.push_str(&format!(
                "/// Production function {idx}.\npub fn prod_compute_{idx}(input: i32) -> i32 {{\n    let _marker = \"#[cfg(test)]\";\n"
            ));
            for step in 0..12 {
                src.push_str(&format!("    let p{step} = input.wrapping_add({step});\n"));
            }
            src.push_str("    p0 + p11\n}\n\n");
        }

        src.push_str(
            "\
#[cfg(test)]
mod tests {
    use super::*;

    fn test_helper_with_braces(flag: bool) -> &'static str {
        let close_char = '}';
        let open_char = '{';
        let escaped_quote = '\\'';
        let raw = r#\"} still inside {\"#;
        // } comment brace should not terminate mod tests
        /* } block comment brace should not terminate mod tests */
        let _tuple = (open_char, close_char, escaped_quote, raw);
        if flag {
            \"{}\"
        } else {
            \"}{\"
        }
    }

    #[test]
    fn verifies_production_and_helper() {
        let res = prod_compute_0(10);
        let a = test_helper_with_braces(true);
        let b = test_helper_with_braces(false);
        assert!(res > 0);
        assert_eq!(a, \"{}\");
        assert_eq!(b, \"}{\");
        let check_1 = res + 1;
        let check_2 = check_1 + 2;
        let check_3 = check_2 + 3;
        assert!(check_3 > res);
    }
}
",
        );

        let cfg = ChunkerConfig {
            mode: ChunkMode::Ast,
            ..ChunkerConfig::default()
        };
        let chunks = chunk_file_content("src/with_inline_tests.rs", &src, cfg);

        for idx in 0..5 {
            let name = format!("prod_compute_{idx}");
            let prod = chunks
                .iter()
                .find(|c| c.symbol.as_deref() == Some(name.as_str()))
                .unwrap_or_else(|| panic!("missing production chunk {name}"));
            assert!(
                !prod.kind.as_deref().unwrap_or("").starts_with("test"),
                "production chunk {name} must not be tagged as test, got {:?}",
                prod.kind
            );
        }

        let helper = chunks
            .iter()
            .find(|c| c.symbol.as_deref() == Some("test_helper_with_braces"))
            .expect("test_helper_with_braces chunk");
        assert!(
            helper.kind.as_deref().unwrap_or("").starts_with("test"),
            "helper inside #[cfg(test)] should be tagged test_*, got {:?}",
            helper.kind
        );

        let test_fn = chunks
            .iter()
            .find(|c| c.symbol.as_deref() == Some("verifies_production_and_helper"))
            .expect("verifies_production_and_helper chunk");
        assert!(
            test_fn.kind.as_deref().unwrap_or("").starts_with("test"),
            "#[test] fn inside #[cfg(test)] should be tagged test_*, got {:?}",
            test_fn.kind
        );
        assert!(
            test_fn.content.contains("#[test]"),
            "#[test] attribute should stay attached to test function:\n{}",
            test_fn.content
        );
    }

    #[test]
    fn micro_symbol_with_doc_comment_stays_grouped_in_micro_buffer() {
        let mut src = String::new();
        for idx in 0..3 {
            src.push_str(&format!(
                "/// Doc line 1 for micro_helper_{idx}.\n/// Doc line 2 for micro_helper_{idx}.\n/// Doc line 3 for micro_helper_{idx}.\npub fn micro_helper_{idx}(x: i32) -> i32 {{\n    let a = x + {idx};\n    let b = a * 2;\n    let c = b - 1;\n    let d = c + 3;\n    let e = d ^ {idx};\n    e\n}}\n\n"
            ));
        }
        // Push total file past DEFAULT_MAX_CHUNK_LINES (100L) so AST mode runs.
        src.push_str("pub fn large_anchor(v: i32) -> i32 {\n");
        for i in 0..85 {
            src.push_str(&format!("    let x{i} = v.wrapping_add({i});\n"));
        }
        src.push_str("    x0 + x84\n}\n");

        let cfg = ChunkerConfig {
            mode: ChunkMode::Ast,
            ..ChunkerConfig::default()
        };
        let chunks = chunk_file_content("src/micro_docs.rs", &src, cfg);
        let grouped = chunks
            .iter()
            .find(|c| {
                c.content.contains("micro_helper_0")
                    && c.content.contains("micro_helper_1")
                    && c.content.contains("micro_helper_2")
            })
            .expect("all three 7L micro helpers (even with 3L docs each = 10L total) should stay grouped");
        assert!(
            grouped
                .content
                .contains("/// Doc line 1 for micro_helper_0."),
            "leading doc-comment must remain inside the grouped chunk"
        );
        assert!(
            grouped
                .content
                .contains("/// Doc line 1 for micro_helper_2."),
            "leading doc-comment must remain inside the grouped chunk"
        );
    }

    #[test]
    fn p2_46_d5_ast_chunker_drops_orphan_closing_brace_chunks() {
        let mut src = String::from("pub struct Foo;\n\nimpl Foo {\n");
        for idx in 0..8 {
            src.push_str(&format!(
                "    pub fn method_{idx}(&self, x: i32) -> i32 {{\n"
            ));
            for step in 0..12 {
                src.push_str(&format!("        let v{step} = x.wrapping_add({step});\n"));
            }
            src.push_str("        v0 + v11\n    }\n\n");
        }
        src.push_str("}\n");

        assert!(
            src.lines().count() > DEFAULT_MAX_CHUNK_LINES,
            "file must exceed DEFAULT_MAX_CHUNK_LINES to exercise AST chunking"
        );

        let cfg = ChunkerConfig {
            mode: ChunkMode::Ast,
            ..ChunkerConfig::default()
        };
        let chunks = chunk_file_content("src/foo.rs", &src, cfg);
        assert!(chunks.len() >= 8, "expected standalone method chunks");
        for ch in &chunks {
            assert!(
                !is_punctuation_only(&ch.content),
                "emitted orphan punctuation-only chunk at lines {}-{}: {:?}",
                ch.start_line,
                ch.end_line,
                ch.content
            );
        }

        // Standalone tiny JSON file `{}` at line 1 must still emit 1 chunk.
        let json_chunks = chunk_file_content("config.json", "{}", cfg);
        assert_eq!(json_chunks.len(), 1);
        assert_eq!(json_chunks[0].content, "{}");

        // When the preceding symbol is already at AST_MAX_SYMBOL_LINES (150L), a trailing `}`
        // cannot attach without exceeding the cap, so it is dropped without splitting the symbol.
        let mut cap_src = String::from(
            "pub struct Cap;\n\nimpl Cap {\n    pub fn full_cap(&self, x: i32) -> i32 {\n",
        );
        for step in 0..148 {
            cap_src.push_str(&format!("        let v{step} = x.wrapping_add({step});\n"));
        }
        cap_src.push_str("    }\n\n}\n");
        let cap_chunks = chunk_file_content("src/cap.rs", &cap_src, cfg);
        let full_cap_chunks: Vec<_> = cap_chunks
            .iter()
            .filter(|c| c.symbol.as_deref() == Some("full_cap"))
            .collect();
        assert_eq!(
            full_cap_chunks.len(),
            1,
            "150L symbol must not be split by trailing closing brace"
        );
        assert!(
            cap_chunks.iter().all(|c| !is_punctuation_only(&c.content)),
            "must not emit orphan punctuation-only chunk when attachment would exceed line_cap"
        );
    }
}
