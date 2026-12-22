//! Technical coverage audit & end-to-end Stage 0 -> Stage 4 loss funnel for SMGrep.
//!
//! Drop into `crates/smgrep-engine/tests/chunk_coverage_audit.rs`.
//!
//! 1) Static coverage + embedder/reranker truncation audit (Code vs Markdown separated, all cuts listed):
//!    cargo test -p smgrep-engine --test chunk_coverage_audit audit_chunk_coverage_ast_vs_lines65 -- --nocapture
//!    SMGREP_AUDIT_ROOT=/tmp/bench_whisper cargo test -p smgrep-engine --test chunk_coverage_audit audit_chunk_coverage_ast_vs_lines65 -- --nocapture
//!
//! 2) End-to-end Stage 0 -> Stage 4 loss funnel over a REAL indexed repository + queries.json:
//!    SMGREP_FUNNEL_ROOT=/tmp/bench_whisper \
//!    SMGREP_FUNNEL_QUERIES=benchmarks/queries.json \
//!    SMGREP_FUNNEL_OUT=/tmp/smgrep_funnel_report.json \
//!    cargo test -p smgrep-engine --test chunk_coverage_audit audit_end_to_end_loss_funnel -- --nocapture
//!
//! Optional env vars for Test 2:
//!   SMGREP_FUNNEL_RERANK=1   -> enable Qwen3 rerank on the dense pass (matches `smgrep "..." --rerank`)
//!   SMGREP_FUNNEL_INDEX=1    -> build/update the index first if not ready

use serde::{Deserialize, Serialize};
use smgrep_core::{normalize_rel_path, SearchHit, SearchMode, SearchOptions, SymbolOutline};
use smgrep_engine::brief::{
    render_brief_with_root, DescriptionHits, EXCERPT_LINES, HITS_PER_SEARCH, MAX_DESCRIPTIONS,
    MIN_WINDOW_LINES,
};
use smgrep_engine::chunker::{
    chunk_file_content, ChunkMode, ChunkerConfig, CodeChunk, AST_MAX_SYMBOL_LINES,
    DEFAULT_MAX_CHUNK_CHARS, DEFAULT_MAX_CHUNK_LINES,
};
use smgrep_engine::embedder::create_embedder;
use smgrep_engine::ignore_rules::build_walker;
use smgrep_engine::language::Language;
use smgrep_engine::models::resolve_model_spec;
use smgrep_engine::outline::extract_outline_from_str;
use smgrep_engine::reranker::{QwenLlamaReranker, Reranker};
use smgrep_engine::store::IndexOptions;
use smgrep_engine::LocalEngine;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

/// Mirrors `reranker.rs:32` (`const RERANK_MAX_DOC_CHARS: usize = 1500;`, private).
const RERANK_MAX_DOC_CHARS: usize = 1500;
/// Mirrors `search.rs:182` (max 2 chunks per file entering Qwen3 rerank slice).
const RERANK_MAX_CHUNKS_PER_FILE: usize = 2;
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
struct ModeAudit {
    mode_name: &'static str,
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
    chunks_truncated_reranker_1500: usize,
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

fn most_specific_enclosing_symbol(
    syms: &[SymbolOutline],
    start: usize,
    end: usize,
) -> Option<&SymbolOutline> {
    let mut best_containing: Option<&SymbolOutline> = None;
    for s in syms {
        if s.start_line <= start && s.end_line >= end {
            let span = s.end_line.saturating_sub(s.start_line);
            let better =
                best_containing.is_none_or(|b| span < b.end_line.saturating_sub(b.start_line));
            if better {
                best_containing = Some(s);
            }
        }
    }
    if best_containing.is_some() {
        return best_containing;
    }
    syms.iter()
        .filter(|s| s.start_line <= end && s.end_line >= start)
        .max_by_key(|s| {
            let ov_lo = s.start_line.max(start);
            let ov_hi = s.end_line.min(end);
            let overlap = ov_hi.saturating_sub(ov_lo) + 1;
            let span = s.end_line.saturating_sub(s.start_line) + 1;
            (overlap, std::cmp::Reverse(span))
        })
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

fn audit_mode(files: &[(String, String)], mode: ChunkMode, mode_name: &'static str) -> ModeAudit {
    let cfg = ChunkerConfig {
        mode,
        ..ChunkerConfig::default()
    };
    let mut report = ModeAudit {
        mode_name,
        ..ModeAudit::default()
    };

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
            if chars > RERANK_MAX_DOC_CHARS {
                report.chunks_truncated_reranker_1500 += 1;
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

fn print_static_report(r: &ModeAudit) {
    let avg_lines = if r.total_chunks == 0 {
        0.0
    } else {
        r.total_chunk_lines as f64 / r.total_chunks as f64
    };
    println!("\n=== Static Chunk Coverage Audit: {} ===", r.mode_name);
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
        "Silent truncation exposure: Reranker (>1500c): {}/{} ({:.1}%) | Embed 512t (>1536c): {} ({:.1}%) | Embed 2048t (>6144c): {} ({:.1}%)",
        r.chunks_truncated_reranker_1500,
        r.total_chunks,
        pct(r.chunks_truncated_reranker_1500, r.total_chunks),
        r.chunks_truncated_embed_512t,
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
fn audit_chunk_coverage_ast_vs_lines65() {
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

    let ast = audit_mode(&disc.indexable, ChunkMode::Ast, "ChunkMode::Ast (default)");
    let lines65 = audit_mode(&disc.indexable, ChunkMode::Lines65, "ChunkMode::Lines65");

    print_static_report(&ast);
    print_static_report(&lines65);

    assert_eq!(
        ast.uncovered_non_blank_lines, 0,
        "ChunkMode::Ast dropped {} non-blank lines",
        ast.uncovered_non_blank_lines
    );
    assert_eq!(
        lines65.uncovered_non_blank_lines, 0,
        "ChunkMode::Lines65 dropped {} non-blank lines",
        lines65.uncovered_non_blank_lines
    );
}

// ============================================================================
// END-TO-END LOSS FUNNEL (Stage 0 -> Stage 4) OVER REAL INDEX + queries.json
// ============================================================================

#[derive(Debug, Deserialize)]
struct QueriesFile {
    #[serde(default)]
    corpus: String,
    #[serde(default)]
    commit: String,
    queries: Vec<QuerySpec>,
}

#[derive(Debug, Deserialize)]
struct QuerySpec {
    id: String,
    #[serde(default)]
    category: String,
    #[serde(default)]
    lang: String,
    query: String,
    #[serde(default)]
    descriptions: Vec<String>,
    #[serde(default)]
    expected_files: Vec<String>,
    #[serde(default, alias = "critical_spans")]
    critical_lines: BTreeMap<String, Vec<[usize; 2]>>,
}

#[derive(Debug, Serialize)]
struct FunnelReport {
    repo_root: String,
    queries_path: String,
    corpus: String,
    commit: String,
    indexed_model: String,
    embedder_max_tokens: usize,
    embedder_max_doc_chars: usize,
    chunk_mode: String,
    rerank_enabled: bool,
    total_queries: usize,
    stage_summary: StageSummary,
    death_stage_counts: BTreeMap<String, usize>,
    per_query: Vec<QueryFunnelTrace>,
}

#[derive(Debug, Default, Serialize)]
struct StageSummary {
    repo_commit: String,
    stage0_discovered: usize,
    stage1a_chunk_cov_ge50: usize,
    stage1a_chunk_cov_ge95: usize,
    stage1b_embed_visible_ge50: usize,
    stage1b_embed_visible_ge95: usize,
    stage2_retrieval_top40_ge50: usize,
    stage2_retrieval_top40_ge95: usize,
    stage3_rerank_visible_ge50: usize,
    stage3_rerank_visible_ge95: usize,
    stage4_brief_stdout_ge50: usize,
    stage4_brief_stdout_ge95: usize,
    stage4_all_spans_ge50_count: usize,
    stage4_mean_span_cov_avg: f64,
    missing_critical_files_total: usize,
    avg_distinct_files: f64,
    min_distinct_files: usize,
    avg_printed_lines: f64,
    avg_brief_chars: f64,
    brief_chars_p95: f64,
    top5_hits_total: usize,
    top5_hits_in_sliced_symbol: usize,
    top5_hits_in_sliced_symbol_pct: f64,
    duplicate_sliced_symbol_occurrences: usize,
    duplicate_sliced_symbol_queries: usize,
    latency_ms_avg: f64,
    latency_ms_p50: f64,
    latency_ms_p95: f64,
    non_code_top5_queries: usize,
    vendor_top5_queries: usize,
}

#[derive(Debug, Serialize)]
struct QueryFunnelTrace {
    id: String,
    category: String,
    lang: String,
    query: String,
    death_stage: String,
    stage0_all_files_discovered: bool,
    stage1a_under_50: bool,
    stage1a_best_chunk_cov: f64,
    stage1b_embed_visible_cov: f64,
    stage2_sem_rank: Option<usize>,
    stage2_hybrid_rank: Option<usize>,
    stage2_best_top40_cov: f64,
    stage3_entered_2_per_file_cap: bool,
    stage3_rerank_1500c_visible_cov: f64,
    stage4_brief_stdout_cov: f64,
    stage4_all_spans_ge50: bool,
    stage4_mean_span_cov: f64,
    missing_critical_files: usize,
    stage4_printed_lines: usize,
    stage4_brief_chars: usize,
    stage4_budget_truncated_blocks: usize,
    stage4_cap_omitted_blocks: usize,
    latency_ms: f64,
    stage4_printed_files: Vec<String>,
    stage4_printed_spans: Vec<String>,
    span_details: Vec<SpanTrace>,
}

#[derive(Debug, Serialize)]
struct SpanTrace {
    file: String,
    crit_start: usize,
    crit_end: usize,
    discovered: bool,
    stage1a_chunk_cov: f64,
    stage1b_embed_visible_cov: f64,
    stage2_top40_cov: f64,
    stage3_rerank_visible_cov: f64,
    stage4_stdout_cov: f64,
}

/// Computes the last 1-based line number of `ch` that fits inside `max_chars` characters
/// (modeling silent prefix truncation by the embedder or reranker).
fn visible_end_line_within_chars(ch: &CodeChunk, header_chars: usize, max_chars: usize) -> usize {
    if max_chars <= header_chars {
        return 0;
    }
    let budget = max_chars - header_chars;
    let mut used = 0usize;
    let mut visible_lines = 0usize;
    for line in ch.content.lines() {
        let add = line.chars().count() + 1;
        if used + add > budget {
            // Partial first line still counts if we have remaining budget > 0
            if visible_lines == 0 && budget > 0 {
                visible_lines = 1;
            }
            break;
        }
        used += add;
        visible_lines += 1;
    }
    if visible_lines == 0 {
        0
    } else {
        ch.start_line + visible_lines - 1
    }
}

fn span_overlap_ratio(lo: usize, hi: usize, crit_start: usize, crit_end: usize) -> f64 {
    if lo == 0 || hi < lo || crit_end < crit_start {
        return 0.0;
    }
    let ov_lo = lo.max(crit_start);
    let ov_hi = hi.min(crit_end);
    if ov_hi < ov_lo {
        return 0.0;
    }
    let total = (crit_end - crit_start + 1) as f64;
    let covered = (ov_hi - ov_lo + 1) as f64;
    (covered / total).clamp(0.0, 1.0)
}

/// Parses the actual code blocks rendered by `render_brief_with_root` (before `# More candidates`)
/// into `(normalized_rel_path -> set of actually printed 1-based line numbers)`, printed file list,
/// exact header spans (`"path:start-end"`), and total numbered code lines printed.
fn parse_brief_printed_lines(
    brief_stdout: &str,
) -> (
    HashMap<String, HashSet<usize>>,
    Vec<String>,
    Vec<String>,
    usize,
) {
    let mut printed: HashMap<String, HashSet<usize>> = HashMap::new();
    let mut files_order: Vec<String> = Vec::new();
    let mut spans_order: Vec<String> = Vec::new();
    let mut printed_line_count = 0usize;
    let mut current_file: Option<String> = None;

    for line in brief_stdout.lines() {
        if line.starts_with("# More candidates, code not shown") {
            break;
        }
        // Header format from brief.rs: `./path/to/file.py:12-65 (54L) ...`
        if let Some(rest) = line.strip_prefix("./") {
            if let Some((path_part, after_colon)) = rest.split_once(':') {
                if let Some(range_tok) = after_colon
                    .split_whitespace()
                    .next()
                    .filter(|tok| tok.contains('-'))
                {
                    let norm = path_part.replace('\\', "/");
                    if !files_order.contains(&norm) {
                        files_order.push(norm.clone());
                    }
                    spans_order.push(format!("{norm}:{range_tok}"));
                    current_file = Some(norm);
                    continue;
                }
            }
        }
        // Numbered code line: `  42 | def foo():`
        if let Some(file) = current_file.as_ref() {
            if let Some((num_str, _)) = line.split_once(" | ") {
                if let Ok(line_no) = num_str.trim().parse::<usize>() {
                    printed.entry(file.clone()).or_default().insert(line_no);
                    printed_line_count += 1;
                }
            }
        }
    }
    (printed, files_order, spans_order, printed_line_count)
}

fn is_non_code_top5_file(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let base = lower.rsplit('/').next().unwrap_or(&lower);
    if base == "license" || base.starts_with("license.") {
        return true;
    }
    [".md", ".json", ".lock", ".toml", ".yaml", ".yml"]
        .iter()
        .any(|ext| lower.ends_with(ext))
}

fn resolve_repo_commit(repo_root: &Path, fallback: &str) -> String {
    Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            if fallback.trim().is_empty() {
                "unknown".to_string()
            } else {
                fallback.trim().to_string()
            }
        })
}

fn is_vendor_top5_file(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    lower.starts_with("vendor/") || lower.contains("/vendor/")
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() as f64)).ceil().max(1.0) as usize - 1;
    let val = sorted[idx.min(sorted.len() - 1)];
    (val * 100.0).round() / 100.0
}

fn validate_queries_preflight(repo_root: &Path, queries: &[QuerySpec]) {
    let mut cache: HashMap<String, Option<(usize, HashSet<usize>)>> = HashMap::new();
    let mut errors: Vec<String> = Vec::new();

    for q in queries {
        let mut spans: Vec<(String, usize, usize)> = Vec::new();
        for (raw_file, ranges) in &q.critical_lines {
            let f = norm_query_path(raw_file);
            for [s, e] in ranges {
                spans.push((f.clone(), *s, *e));
            }
        }
        if spans.is_empty() {
            for raw_file in &q.expected_files {
                spans.push((norm_query_path(raw_file), 1, 1));
            }
        }
        if spans.is_empty() {
            errors.push(format!("{}: no critical_lines or expected_files", q.id));
            continue;
        }
        for (file, cs, ce) in spans {
            let entry = cache.entry(file.clone()).or_insert_with(|| {
                let abs = repo_root.join(&file);
                if !abs.is_file() {
                    return None;
                }
                let raw = fs::read_to_string(&abs).ok()?;
                let mut total = 0usize;
                let mut non_blank = HashSet::new();
                for (i, line) in raw.lines().enumerate() {
                    total = i + 1;
                    if !line.trim().is_empty() {
                        non_blank.insert(i + 1);
                    }
                }
                Some((total, non_blank))
            });
            let Some((total_lines, non_blank)) = entry else {
                errors.push(format!(
                    "{}: file '{}' does not exist (or is unreadable UTF-8) in {}",
                    q.id,
                    file,
                    repo_root.display()
                ));
                continue;
            };
            if cs == 0 || ce < cs || ce > *total_lines {
                errors.push(format!(
                    "{}: span '{}:{}-{}' out of range (file has {} lines)",
                    q.id, file, cs, ce, total_lines
                ));
                continue;
            }
            let nb_in_span = (cs..=ce).filter(|ln| non_blank.contains(ln)).count();
            if nb_in_span == 0 {
                errors.push(format!(
                    "{}: span '{}:{}-{}' contains 0 non-blank lines",
                    q.id, file, cs, ce
                ));
            }
        }
    }

    assert!(
        errors.is_empty(),
        "Pre-flight critical_span validation failed ({} errors):\n  - {}",
        errors.len(),
        errors.join("\n  - ")
    );
}

/// Computes Stage 4 printed coverage using non-blank lines in `[crit_start..=crit_end]`
/// as denominator, matching `brief.rs::excerpt` which skips blank lines.
fn printed_lines_coverage(
    printed: &HashMap<String, HashSet<usize>>,
    non_blank_by_file: &HashMap<String, HashSet<usize>>,
    file: &str,
    crit_start: usize,
    crit_end: usize,
) -> f64 {
    let Some(lines_set) = printed.get(file) else {
        return 0.0;
    };
    if let Some(non_blank) = non_blank_by_file.get(file) {
        let mut total = 0usize;
        let mut hit = 0usize;
        for ln in crit_start..=crit_end {
            if non_blank.contains(&ln) {
                total += 1;
                if lines_set.contains(&ln) {
                    hit += 1;
                }
            }
        }
        if total > 0 {
            return (hit as f64) / (total as f64);
        }
    }
    let total = (crit_end.saturating_sub(crit_start) + 1).max(1);
    let hit = (crit_start..=crit_end)
        .filter(|ln| lines_set.contains(ln))
        .count();
    (hit as f64) / (total as f64)
}

fn norm_query_path(p: &str) -> String {
    p.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_string()
}

fn hit_to_chunk_approx(hit: &SearchHit) -> CodeChunk {
    CodeChunk {
        path: norm_query_path(&hit.path),
        start_line: hit.start_line,
        end_line: hit.end_line,
        symbol: hit.symbol.clone(),
        kind: hit.kind.clone(),
        signature: hit.signature.clone(),
        content: hit.content.clone().unwrap_or_default(),
    }
}

#[test]
fn audit_end_to_end_loss_funnel() {
    let Ok(repo_root_str) =
        std::env::var("SMGREP_FUNNEL_REPO").or_else(|_| std::env::var("SMGREP_FUNNEL_ROOT"))
    else {
        println!(
            "Skipping end-to-end funnel: set SMGREP_FUNNEL_REPO (or SMGREP_FUNNEL_ROOT)=/path/to/indexed/repo \
             (and optionally SMGREP_FUNNEL_QUERIES, SMGREP_FUNNEL_OUT, SMGREP_FUNNEL_RERANK=1)"
        );
        return;
    };
    let repo_root = PathBuf::from(&repo_root_str);
    let queries_path = std::env::var("SMGREP_FUNNEL_QUERIES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| workspace_root().join("benchmarks/queries.json"));
    let out_path = std::env::var("SMGREP_FUNNEL_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/smgrep_funnel_report.json"));
    let enable_rerank = matches!(
        std::env::var("SMGREP_FUNNEL_RERANK").ok().as_deref(),
        Some("1" | "true" | "TRUE")
    );
    let auto_index = matches!(
        std::env::var("SMGREP_FUNNEL_INDEX").ok().as_deref(),
        Some("1" | "true" | "TRUE")
    );
    let use_multi_desc = matches!(
        std::env::var("SMGREP_FUNNEL_MULTI_DESC").ok().as_deref(),
        Some("1" | "true" | "TRUE")
    );

    let q_raw = fs::read_to_string(&queries_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", queries_path.display()));
    let q_file: QueriesFile = serde_json::from_str(&q_raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", queries_path.display()));

    // Fail fast before running queries if any critical_span is missing, out of range, or blank-only.
    validate_queries_preflight(&repo_root, &q_file.queries);
    let repo_commit = resolve_repo_commit(&repo_root, &q_file.commit);

    let engine = LocalEngine::new(&repo_root)
        .unwrap_or_else(|e| panic!("LocalEngine::new({}): {e}", repo_root.display()));

    if auto_index {
        engine
            .index_auto_sync(None, &IndexOptions::default())
            .expect("index_auto_sync failed");
    }

    let status = engine.status_sync().expect("status_sync failed");
    assert!(
        status.ready,
        "Repository {} is not indexed yet. Run `smgrep index` there or pass SMGREP_FUNNEL_INDEX=1.",
        repo_root.display()
    );

    let model_max_tokens = resolve_model_spec(&status.model)
        .map(|s| s.max_tokens)
        .unwrap_or(2048);
    let embedder_max_doc_chars = model_max_tokens
        .saturating_mul(EMBED_CHARS_PER_TOKEN)
        .max(512);

    // Stage 0 + Stage 1 ground truth from real filesystem & active ChunkerConfig
    let disc = discover_files(&repo_root);
    let chunk_cfg = ChunkerConfig::from_env();
    let mut chunks_by_file: HashMap<String, Vec<CodeChunk>> = HashMap::new();
    let mut non_blank_by_file: HashMap<String, HashSet<usize>> = HashMap::new();
    let mut symbols_by_file: HashMap<String, Vec<SymbolOutline>> = HashMap::new();
    for (rel, content) in &disc.indexable {
        let norm = norm_query_path(rel);
        let non_blank: HashSet<usize> = content
            .lines()
            .enumerate()
            .filter_map(|(i, l)| (!l.trim().is_empty()).then_some(i + 1))
            .collect();
        let chunks = chunk_file_content(&norm, content, chunk_cfg);
        let lang = Language::from_path(Path::new(&norm));
        if lang != Language::Markdown && lang != Language::Unknown {
            if let Ok(syms) = extract_outline_from_str(lang, content) {
                let non_containers: Vec<SymbolOutline> = syms
                    .into_iter()
                    .filter(|s| !is_container_kind(&s.kind) && s.end_line >= s.start_line)
                    .collect();
                symbols_by_file.insert(norm.clone(), non_containers);
            }
        }
        non_blank_by_file.insert(norm.clone(), non_blank);
        chunks_by_file.insert(norm, chunks);
    }

    let mut embedder = create_embedder(&status.model)
        .unwrap_or_else(|e| panic!("create_embedder({}): {e}", status.model));
    let mut reranker: Option<QwenLlamaReranker> = if enable_rerank {
        match QwenLlamaReranker::new() {
            Ok(rr) => Some(rr),
            Err(err) => {
                eprintln!(
                    "warning: Qwen3 reranker unavailable ({err}); falling back without rerank"
                );
                None
            }
        }
    } else {
        None
    };

    let mut summary = StageSummary {
        repo_commit: repo_commit.clone(),
        min_distinct_files: usize::MAX,
        ..StageSummary::default()
    };
    let mut death_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut per_query: Vec<QueryFunnelTrace> = Vec::with_capacity(q_file.queries.len());
    let mut total_brief_chars = 0usize;
    let mut brief_chars_samples: Vec<f64> = Vec::with_capacity(q_file.queries.len());
    let mut total_distinct_files = 0usize;
    let mut total_printed_lines = 0usize;
    let mut total_mean_span_cov = 0.0f64;
    let mut latencies_ms: Vec<f64> = Vec::with_capacity(q_file.queries.len());

    for q in &q_file.queries {
        // Build critical spans list; fallback to expected_files (whole file) if critical_lines empty
        let mut spans: Vec<(String, usize, usize)> = Vec::new();
        for (raw_file, ranges) in &q.critical_lines {
            let f = norm_query_path(raw_file);
            for [s, e] in ranges {
                spans.push((f.clone(), *s, *e));
            }
        }
        if spans.is_empty() {
            for raw_file in &q.expected_files {
                spans.push((norm_query_path(raw_file), 1, 1));
            }
        }

        // Stage 2: run real `LocalEngine::search_with_backends` (Sem + Hybrid, HITS_PER_SEARCH = 40)
        // mirroring `crates/smgrep-cli/src/main.rs::search_brief` (1..=MAX_DESCRIPTIONS).
        let q_started = Instant::now();
        let active_descs: Vec<String> = if use_multi_desc && !q.descriptions.is_empty() {
            q.descriptions
                .iter()
                .take(MAX_DESCRIPTIONS)
                .cloned()
                .collect()
        } else {
            vec![q.query.clone()]
        };
        let mut sem_hits: Vec<SearchHit> = Vec::new();
        let mut hyb_hits: Vec<SearchHit> = Vec::new();
        let mut desc: Vec<DescriptionHits> = Vec::with_capacity(active_descs.len());
        let mut rerank_slice: Vec<CodeChunk> = Vec::new();

        for text in active_descs {
            let sem_opts = SearchOptions {
                mode: SearchMode::Sem,
                rerank: enable_rerank,
                content: true,
                limit: HITS_PER_SEARCH,
                ..SearchOptions::default()
            };
            let hyb_opts = SearchOptions {
                mode: SearchMode::Hybrid,
                rerank: false,
                content: true,
                limit: HITS_PER_SEARCH,
                ..SearchOptions::default()
            };
            let (s_hits, h_hits) = engine
                .search_brief_pair_with_backends(
                    &text,
                    &sem_opts,
                    &hyb_opts,
                    embedder.as_mut(),
                    reranker.as_mut().map(|r| r as &mut dyn Reranker),
                )
                .unwrap_or_else(|e| panic!("paired search failed for {}: {e}", q.id));

            // Stage 3: replicate exact `search.rs:178-193` 2-chunks-per-file cap on dense candidates
            let mut per_file_cnt: HashMap<String, usize> = HashMap::new();
            for h in &s_hits {
                let p = norm_query_path(&h.path);
                let cnt = per_file_cnt.entry(p).or_insert(0);
                if *cnt >= RERANK_MAX_CHUNKS_PER_FILE {
                    continue;
                }
                *cnt += 1;
                rerank_slice.push(hit_to_chunk_approx(h));
            }
            sem_hits.extend(s_hits.iter().cloned());
            hyb_hits.extend(h_hits.iter().cloned());
            desc.push(DescriptionHits {
                text,
                searches: vec![s_hits, h_hits],
            });
        }

        // Stage 4: render exact `smgrep "..."` stdout via `render_brief_with_root`
        let brief_out = render_brief_with_root(engine.root(), &desc);
        let q_latency_ms = q_started.elapsed().as_secs_f64() * 1000.0;
        latencies_ms.push(q_latency_ms);
        let brief_chars = brief_out.chars().count();
        let code_only = brief_out
            .split("# More candidates, code not shown")
            .next()
            .unwrap_or(&brief_out);
        let budget_truncated_blocks = code_only.matches("omitted — budget)").count();
        let cap_omitted_blocks = code_only.matches(" omitted)").count();
        total_brief_chars += brief_chars;
        brief_chars_samples.push(brief_chars as f64);
        let (printed_lines, printed_files, printed_spans, printed_line_count) =
            parse_brief_printed_lines(&brief_out);
        let mut sliced_counts_in_query: HashMap<(&str, usize, usize), usize> = HashMap::new();
        for span_str in &printed_spans {
            summary.top5_hits_total += 1;
            let Some((file_part, range_part)) = span_str.rsplit_once(':') else {
                continue;
            };
            let Some((s_str, e_str)) = range_part.split_once('-') else {
                continue;
            };
            let (Ok(b_start), Ok(b_end)) = (s_str.parse::<usize>(), e_str.parse::<usize>()) else {
                continue;
            };
            let Some(syms) = symbols_by_file.get(file_part) else {
                continue;
            };
            let best_sym = most_specific_enclosing_symbol(syms, b_start, b_end);
            if let Some(sym) = best_sym {
                let sym_len = sym.end_line.saturating_sub(sym.start_line) + 1;
                if sym_len > AST_MAX_SYMBOL_LINES {
                    summary.top5_hits_in_sliced_symbol += 1;
                    *sliced_counts_in_query
                        .entry((file_part, sym.start_line, sym.end_line))
                        .or_insert(0) += 1;
                }
            }
        }
        let mut query_has_dup_sliced = false;
        for &count in sliced_counts_in_query.values() {
            if count >= 2 {
                summary.duplicate_sliced_symbol_occurrences += count - 1;
                query_has_dup_sliced = true;
            }
        }
        if query_has_dup_sliced {
            summary.duplicate_sliced_symbol_queries += 1;
        }
        total_distinct_files += printed_files.len();
        summary.min_distinct_files = summary.min_distinct_files.min(printed_files.len());
        total_printed_lines += printed_line_count;
        if printed_files.iter().any(|f| is_non_code_top5_file(f)) {
            summary.non_code_top5_queries += 1;
        }
        if printed_files.iter().any(|f| is_vendor_top5_file(f)) {
            summary.vendor_top5_queries += 1;
        }

        let mut all_discovered = true;
        let mut best_s1a = 0.0f64;
        let mut best_s1b = 0.0f64;
        let mut best_s2 = 0.0f64;
        let mut best_s3 = 0.0f64;
        let mut best_s4 = 0.0f64;
        let mut all_spans_ge50 = !spans.is_empty();
        let mut sum_s4 = 0.0f64;
        let mut entered_cap_any = false;
        let mut sem_rank: Option<usize> = None;
        let mut hyb_rank: Option<usize> = None;
        let mut span_details = Vec::with_capacity(spans.len());

        for (file, cs, ce) in &spans {
            let file_chunks = chunks_by_file.get(file);
            let discovered = file_chunks.is_some();
            if !discovered {
                all_discovered = false;
            }

            // Stage 1a & 1b: best single chunk coverage + embedder-visible prefix coverage
            let mut s1a = 0.0f64;
            let mut s1b = 0.0f64;
            if let Some(chunks) = file_chunks {
                for ch in chunks {
                    let cov = span_overlap_ratio(ch.start_line, ch.end_line, *cs, *ce);
                    if cov > s1a {
                        s1a = cov;
                    }
                    let vis_end = visible_end_line_within_chars(ch, 0, embedder_max_doc_chars);
                    let emb_cov = span_overlap_ratio(ch.start_line, vis_end, *cs, *ce);
                    if emb_cov > s1b {
                        s1b = emb_cov;
                    }
                }
            }

            // Stage 2: best coverage among Top-40 (Sem + Hybrid)
            let mut s2 = 0.0f64;
            for (idx, h) in sem_hits.iter().enumerate() {
                if norm_query_path(&h.path) == *file {
                    let cov = span_overlap_ratio(h.start_line, h.end_line, *cs, *ce);
                    if cov > s2 {
                        s2 = cov;
                    }
                    if cov >= 0.5 && sem_rank.is_none() {
                        sem_rank = Some(idx + 1);
                    }
                }
            }
            for (idx, h) in hyb_hits.iter().enumerate() {
                if norm_query_path(&h.path) == *file {
                    let cov = span_overlap_ratio(h.start_line, h.end_line, *cs, *ce);
                    if cov > s2 {
                        s2 = cov;
                    }
                    if cov >= 0.5 && hyb_rank.is_none() {
                        hyb_rank = Some(idx + 1);
                    }
                }
            }

            // Stage 3: reranker cap (2/file) + 1500 char prefix (`File: <path>\n<body>`)
            let mut s3 = 0.0f64;
            for ch in &rerank_slice {
                if ch.path == *file {
                    let raw_cov = span_overlap_ratio(ch.start_line, ch.end_line, *cs, *ce);
                    if raw_cov >= 0.5 {
                        entered_cap_any = true;
                    }
                    let header_chars = "File: ".len() + ch.path.chars().count() + 1;
                    let vis_end =
                        visible_end_line_within_chars(ch, header_chars, RERANK_MAX_DOC_CHARS);
                    let rr_cov = span_overlap_ratio(ch.start_line, vis_end, *cs, *ce);
                    if rr_cov > s3 {
                        s3 = rr_cov;
                    }
                }
            }

            // Stage 4: exact printed stdout coverage
            let s4 = printed_lines_coverage(&printed_lines, &non_blank_by_file, file, *cs, *ce);

            best_s1a = best_s1a.max(s1a);
            best_s1b = best_s1b.max(s1b);
            best_s2 = best_s2.max(s2);
            best_s3 = best_s3.max(s3);
            best_s4 = best_s4.max(s4);
            sum_s4 += s4;
            if s4 < 0.50 {
                all_spans_ge50 = false;
            }

            span_details.push(SpanTrace {
                file: file.clone(),
                crit_start: *cs,
                crit_end: *ce,
                discovered,
                stage1a_chunk_cov: (s1a * 1000.0).round() / 1000.0,
                stage1b_embed_visible_cov: (s1b * 1000.0).round() / 1000.0,
                stage2_top40_cov: (s2 * 1000.0).round() / 1000.0,
                stage3_rerank_visible_cov: (s3 * 1000.0).round() / 1000.0,
                stage4_stdout_cov: (s4 * 1000.0).round() / 1000.0,
            });
        }

        let mean_span_cov = if spans.is_empty() {
            0.0
        } else {
            sum_s4 / (spans.len() as f64)
        };
        total_mean_span_cov += mean_span_cov;

        let distinct_crit_files: HashSet<&str> = spans.iter().map(|(f, _, _)| f.as_str()).collect();
        let printed_files_set: HashSet<&str> = printed_files.iter().map(String::as_str).collect();
        let missing_critical_files = distinct_crit_files
            .iter()
            .filter(|&&f| !printed_files_set.contains(f))
            .count();
        summary.missing_critical_files_total += missing_critical_files;

        if all_discovered {
            summary.stage0_discovered += 1;
        }
        if best_s1a >= 0.50 {
            summary.stage1a_chunk_cov_ge50 += 1;
        }
        if best_s1a >= 0.95 {
            summary.stage1a_chunk_cov_ge95 += 1;
        }
        if best_s1b >= 0.50 {
            summary.stage1b_embed_visible_ge50 += 1;
        }
        if best_s1b >= 0.95 {
            summary.stage1b_embed_visible_ge95 += 1;
        }
        if best_s2 >= 0.50 {
            summary.stage2_retrieval_top40_ge50 += 1;
        }
        if best_s2 >= 0.95 {
            summary.stage2_retrieval_top40_ge95 += 1;
        }
        if best_s3 >= 0.50 {
            summary.stage3_rerank_visible_ge50 += 1;
        }
        if best_s3 >= 0.95 {
            summary.stage3_rerank_visible_ge95 += 1;
        }
        if best_s4 >= 0.50 {
            summary.stage4_brief_stdout_ge50 += 1;
        }
        if best_s4 >= 0.95 {
            summary.stage4_brief_stdout_ge95 += 1;
        }
        if all_spans_ge50 {
            summary.stage4_all_spans_ge50_count += 1;
        }

        let any_expected_file_printed = spans
            .iter()
            .any(|(f, _, _)| printed_files_set.contains(f.as_str()));
        let stage1a_under_50 = best_s1a < 0.50;
        let death_stage = if best_s4 >= 0.95 {
            "survived_ge95"
        } else if best_s4 >= 0.50 {
            "partial_50_to_94_brief"
        } else if !all_discovered {
            "died_stage0_discovery"
        } else if stage1a_under_50 {
            if any_expected_file_printed && best_s4 < best_s1a {
                "died_stage4_wrong_chunk_or_excerpt"
            } else if any_expected_file_printed {
                "died_stage1a_chunker_unrecovered"
            } else {
                "died_stage1a_chunker"
            }
        } else if best_s1b < 0.50 {
            "died_stage1b_embedder_trunc"
        } else if best_s2 < 0.50 {
            "died_stage2_retrieval_top40"
        } else if enable_rerank && best_s3 < 0.50 {
            "died_stage3_reranker_blind"
        } else if any_expected_file_printed {
            "died_stage4_wrong_chunk_or_excerpt"
        } else {
            "died_stage4_file_displaced"
        };

        *death_counts.entry(death_stage.to_string()).or_insert(0) += 1;

        per_query.push(QueryFunnelTrace {
            id: q.id.clone(),
            category: q.category.clone(),
            lang: q.lang.clone(),
            query: q.query.clone(),
            death_stage: death_stage.to_string(),
            stage0_all_files_discovered: all_discovered,
            stage1a_under_50,
            stage1a_best_chunk_cov: (best_s1a * 1000.0).round() / 1000.0,
            stage1b_embed_visible_cov: (best_s1b * 1000.0).round() / 1000.0,
            stage2_sem_rank: sem_rank,
            stage2_hybrid_rank: hyb_rank,
            stage2_best_top40_cov: (best_s2 * 1000.0).round() / 1000.0,
            stage3_entered_2_per_file_cap: entered_cap_any,
            stage3_rerank_1500c_visible_cov: (best_s3 * 1000.0).round() / 1000.0,
            stage4_brief_stdout_cov: (best_s4 * 1000.0).round() / 1000.0,
            stage4_all_spans_ge50: all_spans_ge50,
            stage4_mean_span_cov: (mean_span_cov * 1000.0).round() / 1000.0,
            missing_critical_files,
            stage4_printed_lines: printed_line_count,
            stage4_brief_chars: brief_chars,
            stage4_budget_truncated_blocks: budget_truncated_blocks,
            stage4_cap_omitted_blocks: cap_omitted_blocks,
            latency_ms: (q_latency_ms * 100.0).round() / 100.0,
            stage4_printed_files: printed_files,
            stage4_printed_spans: printed_spans,
            span_details,
        });
    }

    let nq = q_file.queries.len();
    if nq == 0 {
        summary.min_distinct_files = 0;
    } else {
        summary.avg_brief_chars = (total_brief_chars as f64) / (nq as f64);
        brief_chars_samples.sort_by(f64::total_cmp);
        summary.brief_chars_p95 = percentile_sorted(&brief_chars_samples, 95.0);
        summary.top5_hits_in_sliced_symbol_pct =
            (pct(summary.top5_hits_in_sliced_symbol, summary.top5_hits_total) * 100.0).round()
                / 100.0;
        summary.avg_distinct_files =
            ((total_distinct_files as f64) / (nq as f64) * 100.0).round() / 100.0;
        summary.avg_printed_lines =
            ((total_printed_lines as f64) / (nq as f64) * 10.0).round() / 10.0;
        summary.stage4_mean_span_cov_avg =
            ((total_mean_span_cov / (nq as f64)) * 1000.0).round() / 1000.0;
        let lat_sum: f64 = latencies_ms.iter().sum();
        summary.latency_ms_avg = ((lat_sum / (nq as f64)) * 100.0).round() / 100.0;
        latencies_ms.sort_by(f64::total_cmp);
        summary.latency_ms_p50 = percentile_sorted(&latencies_ms, 50.0);
        summary.latency_ms_p95 = percentile_sorted(&latencies_ms, 95.0);
    }

    println!("\n=== End-to-End Loss Funnel ({nq} queries) ===");
    println!(
        "Repo: {} ({}) | Model: {} ({}t / ~{} chars) | ChunkMode: {:?} | Rerank: {}",
        repo_root.display(),
        &repo_commit[..repo_commit.len().min(12)],
        status.model,
        model_max_tokens,
        embedder_max_doc_chars,
        chunk_cfg.mode,
        enable_rerank
    );
    println!(
        "Stage 0  Discovery:              {:3}/{nq} ({:5.1}%)",
        summary.stage0_discovered,
        pct(summary.stage0_discovered, nq)
    );
    println!(
        "Stage 1a Chunker (>=50% / >=95%): {:3} ({:5.1}%) / {:3} ({:5.1}%)",
        summary.stage1a_chunk_cov_ge50,
        pct(summary.stage1a_chunk_cov_ge50, nq),
        summary.stage1a_chunk_cov_ge95,
        pct(summary.stage1a_chunk_cov_ge95, nq)
    );
    println!(
        "Stage 1b Embedder Visible:        {:3} ({:5.1}%) / {:3} ({:5.1}%)",
        summary.stage1b_embed_visible_ge50,
        pct(summary.stage1b_embed_visible_ge50, nq),
        summary.stage1b_embed_visible_ge95,
        pct(summary.stage1b_embed_visible_ge95, nq)
    );
    println!(
        "Stage 2  Retrieval Top-40:        {:3} ({:5.1}%) / {:3} ({:5.1}%)",
        summary.stage2_retrieval_top40_ge50,
        pct(summary.stage2_retrieval_top40_ge50, nq),
        summary.stage2_retrieval_top40_ge95,
        pct(summary.stage2_retrieval_top40_ge95, nq)
    );
    println!(
        "Stage 3  Reranker (2/file+1500c): {:3} ({:5.1}%) / {:3} ({:5.1}%)",
        summary.stage3_rerank_visible_ge50,
        pct(summary.stage3_rerank_visible_ge50, nq),
        summary.stage3_rerank_visible_ge95,
        pct(summary.stage3_rerank_visible_ge95, nq)
    );
    println!(
        "Stage 4  Brief stdout (>=50/95%): {:3} ({:5.1}%) / {:3} ({:5.1}%) | all_spans>=50%: {:3} ({:5.1}%)",
        summary.stage4_brief_stdout_ge50,
        pct(summary.stage4_brief_stdout_ge50, nq),
        summary.stage4_brief_stdout_ge95,
        pct(summary.stage4_brief_stdout_ge95, nq),
        summary.stage4_all_spans_ge50_count,
        pct(summary.stage4_all_spans_ge50_count, nq)
    );
    println!(
        "Budget & Latency: files avg {:.2} (min {}) | lines avg {:.1} | chars avg {:.0} (p95 {:.0}) | non_code_top5: {} | vendor_top5: {} | latency avg/p50/p95: {:.1}/{:.1}/{:.1} ms",
        summary.avg_distinct_files,
        summary.min_distinct_files,
        summary.avg_printed_lines,
        summary.avg_brief_chars,
        summary.brief_chars_p95,
        summary.non_code_top5_queries,
        summary.vendor_top5_queries,
        summary.latency_ms_avg,
        summary.latency_ms_p50,
        summary.latency_ms_p95
    );
    println!(
        "Sliced >{}L symbols in top-5: {}/{} ({:.2}%) | Duplicate chunks in same >{}L symbol: {} occurrences ({} queries)",
        AST_MAX_SYMBOL_LINES,
        summary.top5_hits_in_sliced_symbol,
        summary.top5_hits_total,
        summary.top5_hits_in_sliced_symbol_pct,
        AST_MAX_SYMBOL_LINES,
        summary.duplicate_sliced_symbol_occurrences,
        summary.duplicate_sliced_symbol_queries
    );
    println!("\nDeath-stage breakdown:");
    for (stage, count) in &death_counts {
        println!("  {stage:<34} {:3} ({:5.1}%)", count, pct(*count, nq));
    }

    let report = FunnelReport {
        repo_root: repo_root.display().to_string(),
        queries_path: queries_path.display().to_string(),
        corpus: q_file.corpus,
        commit: repo_commit,
        indexed_model: status.model,
        embedder_max_tokens: model_max_tokens,
        embedder_max_doc_chars,
        chunk_mode: format!("{:?}", chunk_cfg.mode),
        rerank_enabled: enable_rerank,
        total_queries: nq,
        stage_summary: summary,
        death_stage_counts: death_counts,
        per_query,
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize funnel report");
    fs::write(&out_path, json)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
    println!("\nAuditable JSON report written to: {}", out_path.display());
}
