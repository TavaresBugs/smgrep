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

    let (raw_chunks, line_cap) =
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

fn flush_micro_buffer(
    out: &mut Vec<CodeChunk>,
    rel_path: &str,
    lines: &[&str],
    symbols: &[SymbolOutline],
    lang: Language,
    pending: &mut Option<(usize, usize)>,
) {
    let Some((start, end)) = pending.take() else {
        return;
    };
    let content = lines[start..end].join("\n");
    if content.trim().is_empty() {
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

    struct Segment<'a> {
        start: usize,
        end: usize,
        sym: Option<&'a SymbolOutline>,
    }

    let mut segments: Vec<Segment<'_>> = Vec::new();
    let mut cursor = 0usize;
    for sym in chosen {
        let s = sym.start_line.saturating_sub(1).min(n);
        let e = sym.end_line.min(n).max(s);
        if s > cursor {
            segments.push(Segment {
                start: cursor,
                end: s,
                sym: None,
            });
        }
        if e > s {
            segments.push(Segment {
                start: s,
                end: e,
                sym: Some(sym),
            });
        }
        cursor = e;
    }
    if cursor < n {
        segments.push(Segment {
            start: cursor,
            end: n,
            sym: None,
        });
    }

    let mut chunks = Vec::new();
    let mut pending: Option<(usize, usize)> = None;

    for seg in segments {
        let span = seg.end - seg.start;
        let chars = slice_char_len(lines, seg.start, seg.end);
        if let Some(sym) = seg.sym {
            if (AST_MIN_STANDALONE_LINES..=AST_MAX_SYMBOL_LINES).contains(&span)
                && chars <= max_chars
            {
                flush_micro_buffer(&mut chunks, rel_path, lines, symbols, lang, &mut pending);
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
                flush_micro_buffer(&mut chunks, rel_path, lines, symbols, lang, &mut pending);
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
                flush_micro_buffer(&mut chunks, rel_path, lines, symbols, lang, &mut pending);
                pending = Some((seg.start, seg.end));
            } else {
                pending = Some((ps, seg.end));
            }
        } else {
            pending = Some((seg.start, seg.end));
        }
    }
    flush_micro_buffer(&mut chunks, rel_path, lines, symbols, lang, &mut pending);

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
}
