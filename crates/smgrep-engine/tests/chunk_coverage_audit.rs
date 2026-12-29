//! Static coverage audit: every non-blank line of the repository must land in some chunk.
//!
//!    cargo test -p smgrep-engine --test chunk_coverage_audit -- --nocapture
//!    SMGREP_AUDIT_ROOT=/path/to/repo cargo test -p smgrep-engine --test chunk_coverage_audit -- --nocapture

use smgrep_core::{normalize_rel_path, SymbolOutline};
use smgrep_engine::brief::{EXCERPT_LINES, MIN_WINDOW_LINES};
use smgrep_engine::chunker::{
    chunk_file_content, ChunkerConfig, AST_MAX_SYMBOL_LINES, DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_MAX_CHUNK_LINES,
};
use smgrep_engine::ignore_rules::build_walker;
use smgrep_engine::language::Language;
use smgrep_engine::outline::extract_outline_from_str;
use std::fs;
use std::path::{Path, PathBuf};

/// Mirrors `store.rs:822` (`size_bytes > 2 * 1024 * 1024`).
const MAX_INDEXABLE_FILE_BYTES: u64 = 2 * 1024 * 1024;
/// Mirrors `embedder/llama_server.rs:272` (`max_doc_toks * 3`).
const EMBED_CHARS_PER_TOKEN: usize = 3;

#[derive(Default)]
struct DiscoveryStats {
    discovered: usize,
    skipped_empty: Vec<String>,
    skipped_over_2mb: Vec<(String, u64)>,
    skipped_binary: Vec<String>,
    skipped_non_utf8: Vec<String>,
    indexable: Vec<(String, String)>,
}

#[derive(Default)]
struct ChunkAudit {
    files_indexed: usize,
    total_chunks: usize,
    total_chunk_lines: usize,
    total_non_blank_lines: usize,
    uncovered_non_blank_lines: usize,
    uncovered_examples: Vec<String>,
    chunks_over_max_lines: usize,
    chunks_over_ast_max_lines: usize,
    chunks_over_max_chars: usize,
    oversized_chunk_examples: Vec<String>,
    // Truncation pressure across models
    chunks_truncated_embed_512t: usize,  // ~1536 chars (512t)
    chunks_truncated_embed_2048t: usize, // ~6144 chars (embeddinggemma-2 2048t)
    // Non-container symbol integrity (Code vs Markdown strictly separated)
    code_symbols_total: usize,
    code_symbols_whole: usize,
    code_symbols_split_oversized: usize,
    code_symbols_cut_under_limit: usize,
    code_cut_all: Vec<String>,
    md_symbols_total: usize,
    md_symbols_cut_under_limit: usize,
    // Doc/attribute detachment on whole code symbols
    symbols_with_leading_doc: usize,
    symbols_doc_detached: usize,
    doc_detached_examples: Vec<String>,
    // Display-layer (`brief.rs`) truncation pressure on whole code symbols
    whole_code_over_excerpt_50: usize,
    whole_code_over_min_window_65: usize,
}

fn is_container_kind(kind: &str) -> bool {
    matches!(
        kind,
        "class" | "impl" | "mod" | "module" | "trait" | "namespace"
    )
}

fn leading_doc_start_line(lines: &[&str], sym_start_line: usize) -> Option<usize> {
    if sym_start_line <= 1 || sym_start_line > lines.len() {
        return None;
    }
    let mut idx = sym_start_line - 2;
    let mut found: Option<usize> = None;
    let mut in_block_comment = false;

    loop {
        let trimmed = lines[idx].trim();
        if trimmed.is_empty() {
            break;
        }
        let is_doc_or_attr = if in_block_comment {
            if trimmed.starts_with("/**") || trimmed.starts_with("/*") {
                in_block_comment = false;
            }
            true
        } else if trimmed.starts_with("///")
            || trimmed.starts_with("//!")
            || trimmed.starts_with("#[")
            || trimmed.starts_with('@')
        {
            true
        } else if trimmed.ends_with("*/") {
            if !trimmed.starts_with("/*") {
                in_block_comment = true;
            }
            true
        } else {
            false
        };

        if !is_doc_or_attr {
            break;
        }
        found = Some(idx + 1);
        if idx == 0 {
            break;
        }
        idx -= 1;
    }
    found
}

fn discover_files(root: &Path) -> DiscoveryStats {
    let canon_root = root.canonicalize().expect("canonicalize audit root");
    let walker = build_walker(&canon_root, &canon_root).build();
    let mut stats = DiscoveryStats::default();
    let mut pairs: Vec<(String, PathBuf)> = Vec::new();

    for dent in walker.flatten() {
        let Some(ft) = dent.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        if let Ok(rel) = normalize_rel_path(&canon_root, dent.path()) {
            if !rel.is_empty() {
                pairs.push((rel, dent.path().to_path_buf()));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.cmp(&b.0));

    for (rel, abs) in pairs {
        stats.discovered += 1;
        let Ok(meta) = fs::metadata(&abs) else {
            continue;
        };
        let size = meta.len();
        if size == 0 {
            stats.skipped_empty.push(rel);
            continue;
        }
        if size > MAX_INDEXABLE_FILE_BYTES {
            stats.skipped_over_2mb.push((rel, size));
            continue;
        }
        let Ok(bytes) = fs::read(&abs) else {
            continue;
        };
        if bytes.iter().take(8192).any(|&b| b == 0) {
            stats.skipped_binary.push(rel);
            continue;
        }
        match String::from_utf8(bytes) {
            Ok(content) => stats.indexable.push((rel, content)),
            Err(_) => stats.skipped_non_utf8.push(rel),
        }
    }
    stats
}

fn audit_chunks(files: &[(String, String)]) -> ChunkAudit {
    let cfg = ChunkerConfig::default();
    let mut report = ChunkAudit::default();

    let embed_512_chars = 512 * EMBED_CHARS_PER_TOKEN;
    let embed_2048_chars = 2048 * EMBED_CHARS_PER_TOKEN;

    for (rel, source) in files {
        let lines: Vec<&str> = source.lines().collect();
        if lines.is_empty() || source.trim().is_empty() {
            continue;
        }
        report.files_indexed += 1;
        let chunks = chunk_file_content(rel, source, cfg);
        let n = lines.len();

        let mut covered = vec![false; n];
        for ch in &chunks {
            report.total_chunks += 1;
            let span = ch.end_line.saturating_sub(ch.start_line) + 1;
            report.total_chunk_lines += span;
            let chars = ch.content.chars().count();

            if span > DEFAULT_MAX_CHUNK_LINES {
                report.chunks_over_max_lines += 1;
            }
            if span > AST_MAX_SYMBOL_LINES {
                report.chunks_over_ast_max_lines += 1;
                report.oversized_chunk_examples.push(format!(
                    "{rel}:{}-{} ({span}L, {chars} chars, sym={:?})",
                    ch.start_line, ch.end_line, ch.symbol
                ));
            }
            if chars > DEFAULT_MAX_CHUNK_CHARS {
                report.chunks_over_max_chars += 1;
                report.oversized_chunk_examples.push(format!(
                    "{rel}:{}-{} ({span}L, {chars} chars > {DEFAULT_MAX_CHUNK_CHARS}, sym={:?})",
                    ch.start_line, ch.end_line, ch.symbol
                ));
            }
            if chars > embed_512_chars {
                report.chunks_truncated_embed_512t += 1;
            }
            if chars > embed_2048_chars {
                report.chunks_truncated_embed_2048t += 1;
            }

            let lo = ch.start_line.saturating_sub(1).min(n);
            let hi = ch.end_line.min(n);
            for slot in &mut covered[lo..hi] {
                *slot = true;
            }
        }

        for (idx, line) in lines.iter().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            report.total_non_blank_lines += 1;
            if !covered[idx] {
                report.uncovered_non_blank_lines += 1;
                if report.uncovered_examples.len() < 20 {
                    report.uncovered_examples.push(format!(
                        "{rel}:{} -> {}",
                        idx + 1,
                        line.trim().chars().take(60).collect::<String>()
                    ));
                }
            }
        }

        let lang = Language::from_path(Path::new(rel));
        let is_md = lang == Language::Markdown;
        let symbols: Vec<SymbolOutline> = extract_outline_from_str(lang, source)
            .unwrap_or_default()
            .into_iter()
            .filter(|s| !is_container_kind(&s.kind))
            .collect();

        for sym in &symbols {
            let sym_span = sym.end_line.saturating_sub(sym.start_line) + 1;
            let containing = chunks
                .iter()
                .find(|ch| ch.start_line <= sym.start_line && ch.end_line >= sym.end_line);

            if is_md {
                report.md_symbols_total += 1;
                if containing.is_none() && sym_span <= AST_MAX_SYMBOL_LINES {
                    report.md_symbols_cut_under_limit += 1;
                }
                continue;
            }

            report.code_symbols_total += 1;
            match containing {
                Some(ch) => {
                    report.code_symbols_whole += 1;
                    if sym_span > EXCERPT_LINES {
                        report.whole_code_over_excerpt_50 += 1;
                    }
                    if sym_span > MIN_WINDOW_LINES {
                        report.whole_code_over_min_window_65 += 1;
                    }
                    if let Some(doc_start) = leading_doc_start_line(&lines, sym.start_line) {
                        report.symbols_with_leading_doc += 1;
                        if ch.start_line > doc_start {
                            report.symbols_doc_detached += 1;
                            if report.doc_detached_examples.len() < 15 {
                                report.doc_detached_examples.push(format!(
                                    "{rel}:{} {} (doc {doc_start}-{}, chunk {}-{})",
                                    sym.start_line,
                                    sym.name,
                                    sym.start_line - 1,
                                    ch.start_line,
                                    ch.end_line
                                ));
                            }
                        }
                    }
                }
                None if sym_span > AST_MAX_SYMBOL_LINES => {
                    report.code_symbols_split_oversized += 1;
                }
                None => {
                    report.code_symbols_cut_under_limit += 1;
                    // Record EVERY cut code symbol (no truncation to 10)
                    report.code_cut_all.push(format!(
                        "{rel}:{}-{} {} ({}, {sym_span}L)",
                        sym.start_line, sym.end_line, sym.name, sym.kind
                    ));
                }
            }
        }
    }

    report
}

fn pct(part: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        (part as f64) * 100.0 / (total as f64)
    }
}

fn print_static_report(r: &ChunkAudit) {
    let avg_lines = if r.total_chunks == 0 {
        0.0
    } else {
        r.total_chunk_lines as f64 / r.total_chunks as f64
    };
    println!("\n=== Static Chunk Coverage Audit ===");
    println!(
        "Files indexed: {} | Chunks: {} (avg {:.1}L/chunk)",
        r.files_indexed, r.total_chunks, avg_lines
    );
    println!(
        "Non-blank line coverage: {}/{} ({:.2}%) | Uncovered: {}",
        r.total_non_blank_lines - r.uncovered_non_blank_lines,
        r.total_non_blank_lines,
        pct(
            r.total_non_blank_lines - r.uncovered_non_blank_lines,
            r.total_non_blank_lines
        ),
        r.uncovered_non_blank_lines
    );
    println!(
        "Chunks >{}L: {} | >{}L (AST max): {} | >{} chars: {}",
        DEFAULT_MAX_CHUNK_LINES,
        r.chunks_over_max_lines,
        AST_MAX_SYMBOL_LINES,
        r.chunks_over_ast_max_lines,
        DEFAULT_MAX_CHUNK_CHARS,
        r.chunks_over_max_chars
    );
    println!(
        "Silent truncation exposure: Embed 512t (>1536c): {}/{} ({:.1}%) | Embed 2048t (>6144c): {} ({:.1}%)",
        r.chunks_truncated_embed_512t,
        r.total_chunks,
        pct(r.chunks_truncated_embed_512t, r.total_chunks),
        r.chunks_truncated_embed_2048t,
        pct(r.chunks_truncated_embed_2048t, r.total_chunks)
    );
    println!(
        "Code symbols (non-container, excl. Markdown): {} total | Whole: {} ({:.1}%) | Split (>150L): {} ({:.1}%) | Cut (<=150L): {} ({:.1}%)",
        r.code_symbols_total,
        r.code_symbols_whole,
        pct(r.code_symbols_whole, r.code_symbols_total),
        r.code_symbols_split_oversized,
        pct(r.code_symbols_split_oversized, r.code_symbols_total),
        r.code_symbols_cut_under_limit,
        pct(r.code_symbols_cut_under_limit, r.code_symbols_total)
    );
    println!(
        "Markdown headings: {} total | Cut (<=150L): {}",
        r.md_symbols_total, r.md_symbols_cut_under_limit
    );
    println!(
        "Doc/attr detachment on whole code symbols: {}/{} ({:.1}%)",
        r.symbols_doc_detached,
        r.symbols_with_leading_doc,
        pct(r.symbols_doc_detached, r.symbols_with_leading_doc)
    );
    println!(
        "Display pressure (brief.rs) on whole code symbols: >{}L: {} ({:.1}%) | >{}L: {} ({:.1}%)",
        EXCERPT_LINES,
        r.whole_code_over_excerpt_50,
        pct(r.whole_code_over_excerpt_50, r.code_symbols_whole),
        MIN_WINDOW_LINES,
        r.whole_code_over_min_window_65,
        pct(r.whole_code_over_min_window_65, r.code_symbols_whole)
    );

    if !r.code_cut_all.is_empty() {
        println!(
            "  [!] ALL <=150L CODE symbols cut across chunks ({}):",
            r.code_cut_all.len()
        );
        for ex in &r.code_cut_all {
            println!("      - {ex}");
        }
    }
    if !r.oversized_chunk_examples.is_empty() {
        println!("  [!] ALL oversized chunks (>150L or >8000 chars):");
        for ex in &r.oversized_chunk_examples {
            println!("      - {ex}");
        }
    }
    if !r.uncovered_examples.is_empty() {
        println!("  [!] Sample uncovered non-blank lines:");
        for ex in &r.uncovered_examples {
            println!("      - {ex}");
        }
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn every_non_blank_line_lands_in_a_chunk() {
    let root = std::env::var("SMGREP_AUDIT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| workspace_root());
    let disc = discover_files(&root);

    println!("=== Discovery Audit ({}) ===", root.display());
    println!(
        "Walked: {} | Indexable UTF-8: {} | Empty: {} | >2MiB: {} | Binary: {} | Non-UTF8: {}",
        disc.discovered,
        disc.indexable.len(),
        disc.skipped_empty.len(),
        disc.skipped_over_2mb.len(),
        disc.skipped_binary.len(),
        disc.skipped_non_utf8.len()
    );
    for (rel, sz) in &disc.skipped_over_2mb {
        println!(
            "  [skipped >2MiB] {rel} ({:.2} MiB)",
            *sz as f64 / 1_048_576.0
        );
    }

    let audit = audit_chunks(&disc.indexable);
    print_static_report(&audit);
    assert_eq!(
        audit.uncovered_non_blank_lines, 0,
        "chunking dropped {} non-blank lines",
        audit.uncovered_non_blank_lines
    );
}
