//! Default terminal output of `smgrep "<description>" ["<another part>" ...]`: the code of the best
//! files, then one line for each of the next, so an agent can answer without a second search.
//!
//! Pure functions over ranked hits: no model, index or daemon access here.

use crate::language::Language;
use crate::outline::extract_outline_from_str;
use smgrep_core::{
    format_search_hit_header, format_visual_hit_header, path_search_tier,
    resolve_workspace_path_checked, SearchHit, SymbolOutline,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::path::Path;

/// Descriptions used from one command; the rest are ignored with a warning.
pub const MAX_DESCRIPTIONS: usize = 4;
/// Hits asked from each search (dense and hybrid) of each description.
pub const HITS_PER_SEARCH: usize = 40;
/// Default intra-file hit cap requested by `search_brief` per pass.
pub const BRIEF_HITS_PER_FILE: usize = 8;
/// Files whose code is printed.
pub const CODE_FILES: usize = 5;
/// Files listed in one line after those.
pub const LISTED_FILES: usize = 10;
/// Longest excerpt of one file (standalone fallback / test constant), in lines.
pub const EXCERPT_LINES: usize = 50;
/// Default line cap for displayed code blocks 3..5 (variant C: meets avg_chars and mcf bounds).
pub const TAIL_EXCERPT_LINES: usize = 30;
/// Full chunk line cap for the top `MIN_WINDOW_TOP_N` displayed code blocks.
///
/// Search-layer display budget (distinct from the embedder chunk limit in `chunker.rs`): keeps
/// the best hits readable without letting one oversized symbol crowd out the remaining top-5 files.
pub const TOP_FULL_EXCERPT_LINES: usize = 150;
/// Total characters of code printed across the brief output.
///
/// Protects top-5 candidate diversity and keeps shell search results compact for agent context
/// windows. Use `smgrep symbol` / `read_symbol` to read a full oversized symbol without this cap.
pub const MAX_CODE_CHARS: usize = 16_000;

/// Files each description puts in front, so one part of a question cannot crowd out another.
const LEADS_PER_DESCRIPTION: usize = 2;
/// Smaller than the usual 60: with lists this short, the first ranks should count for more.
const RRF_K: f32 = 8.0;
/// Dense semantic search (`searches[0]`) is weighted above hybrid (`searches[1]`) so BM25 noise
/// does not bury cross-language PT->EN hits when no reranker is active.
const SEM_SEARCH_WEIGHT: f32 = 1.6;
const HYBRID_SEARCH_WEIGHT: f32 = 1.0;
const RERANKED_SEM_WEIGHT: f32 = 4.0;
const RERANKED_HYBRID_WEIGHT: f32 = 0.4;
const COMPACT_TYPE_PENALTY: f32 = 1.55;
/// Minimum displayed window (in lines) for top-ranked hits (provisional default, pending 2nd-repo validation).
pub const MIN_WINDOW_LINES: usize = 65;
/// Only the top-N displayed code hits receive `minWin65` expansion to bound fixed payload (`B_top5`).
pub const MIN_WINDOW_TOP_N: usize = 2;
const MAX_LINE_CHARS: usize = 200;
const MAX_SIGNATURE_CHARS: usize = 110;
/// Maximum line gap between two chunks of the same file to fuse them into one continuous block.
const ADJACENT_MERGE_MAX_GAP: usize = 15;
/// Minimum RRF score ratio relative to a file's primary chunk for a non-adjacent 2nd chunk
/// (unless it outranks the next unseen file or is a protected top-1 anchor).
const SECOND_CHUNK_RRF_RATIO: f32 = 0.60;
/// Minimum distinct files preserved in code blocks when enough candidate files exist.
const MIN_DISTINCT_CODE_FILES: usize = 3;
/// Upper bound on lines rendered for a single fused adjacent block (2 chunks + gap).
const FUSED_EXCERPT_LINES: usize = EXCERPT_LINES * 2 + ADJACENT_MERGE_MAX_GAP;
/// Maximum unshown non-container functions listed per shown file in `# Other functions in shown files`.
const MAX_OTHER_FUNCTIONS_PER_FILE: usize = 30;

const CHECK_NOTE: &str = "Check: ranking is a guess. For each part of the question, the code above must do it itself, \
not only call or mention it. If not, open the candidate that does, or search the name being called.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BriefMergeConfig {
    max_chunks_per_file: usize,
    keep_top1_anchor: bool,
    code_files: usize,
    tail_excerpt_lines: usize,
    tail_excerpt_explicit: bool,
}

impl Default for BriefMergeConfig {
    fn default() -> Self {
        Self {
            max_chunks_per_file: 2,
            keep_top1_anchor: false,
            code_files: CODE_FILES,
            tail_excerpt_lines: TAIL_EXCERPT_LINES,
            tail_excerpt_explicit: false,
        }
    }
}

fn parse_max_chunks_per_file(val: Option<&str>) -> usize {
    val.and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 2))
        .unwrap_or(2)
}

fn parse_code_files(val: Option<&str>) -> usize {
    val.and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, CODE_FILES))
        .unwrap_or(CODE_FILES)
}

fn parse_tail_excerpt_lines(val: Option<&str>) -> usize {
    val.and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(10, TOP_FULL_EXCERPT_LINES))
        .unwrap_or(TAIL_EXCERPT_LINES)
}

fn parse_keep_top1_anchor(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

impl BriefMergeConfig {
    fn from_env() -> Self {
        let max_chunks = std::env::var("SMGREP_BRIEF_MAX_CHUNKS_PER_FILE").ok();
        let keep_anchor = std::env::var("SMGREP_BRIEF_KEEP_TOP1_ANCHOR").ok();
        let code_files = std::env::var("SMGREP_BRIEF_CODE_FILES").ok();
        let tail_lines = std::env::var("SMGREP_BRIEF_TAIL_EXCERPT_LINES").ok();
        Self {
            max_chunks_per_file: parse_max_chunks_per_file(max_chunks.as_deref()),
            keep_top1_anchor: parse_keep_top1_anchor(keep_anchor.as_deref()),
            code_files: parse_code_files(code_files.as_deref()),
            tail_excerpt_lines: parse_tail_excerpt_lines(tail_lines.as_deref()),
            tail_excerpt_explicit: tail_lines
                .as_deref()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .is_some(),
        }
    }

    fn is_single_per_file(self) -> bool {
        self.max_chunks_per_file == 1 && !self.keep_top1_anchor
    }
}

fn effective_tail_excerpt_lines(cfg: BriefMergeConfig, shown: usize, used: usize) -> usize {
    if cfg.tail_excerpt_explicit {
        return cfg.tail_excerpt_lines;
    }
    let remaining_blocks = cfg.code_files.saturating_sub(shown).max(1);
    let remaining_chars = MAX_CODE_CHARS.saturating_sub(used);
    let share = remaining_chars / remaining_blocks;
    (share / 40).clamp(cfg.tail_excerpt_lines, 100)
}

/// The searches run for one description, each best first.
#[derive(Debug, Clone, Default)]
pub struct DescriptionHits {
    pub text: String,
    pub searches: Vec<Vec<SearchHit>>,
    pub reranked: bool,
}

type HitKey<'a> = (&'a str, usize, usize);

/// How much a path is pushed down: docs and data the most, then tests, code not at all.
fn path_penalty(path: &str) -> f32 {
    const TEXT_DATA: &[&str] = &[
        ".properties",
        ".yml",
        ".yaml",
        ".lock",
        ".txt",
        ".http",
        ".po",
    ];
    let lower = path.to_ascii_lowercase();
    match path_search_tier(&lower) {
        2 => 2.5,
        _ if TEXT_DATA.iter().any(|ext| lower.ends_with(ext)) => 2.5,
        1 => 1.6,
        _ => 1.0,
    }
}

/// The best hit of each file, best file first. Ties keep a fixed order.
fn best_per_file<'a>(
    scores: &HashMap<HitKey<'a>, f32>,
    hits: &HashMap<HitKey<'a>, &'a SearchHit>,
) -> Vec<&'a SearchHit> {
    let mut keys: Vec<_> = scores.iter().collect();
    keys.sort_by(|a, b| b.1.total_cmp(a.1).then_with(|| a.0.cmp(b.0)));
    let mut seen = HashSet::new();
    keys.into_iter()
        .filter(|(key, _)| seen.insert(key.0))
        .map(|(key, _)| hits[key])
        .collect()
}

struct ScoredHits<'a> {
    hits: HashMap<HitKey<'a>, &'a SearchHit>,
    total: HashMap<HitKey<'a>, f32>,
    leads: HashSet<&'a str>,
    top1_anchors: HashSet<HitKey<'a>>,
}

fn is_compact_type_declaration(hit: &SearchHit) -> bool {
    matches!(
        hit.kind.as_deref(),
        Some("struct" | "enum" | "interface" | "type" | "type_alias")
    ) && hit.end_line.saturating_sub(hit.start_line) < 25
}

fn query_mentions_type_or_symbol(query: &str, symbol: Option<&str>) -> bool {
    let sym_lower = symbol.map(str::to_ascii_lowercase);
    query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .any(|tok| {
            let lo = tok.to_ascii_lowercase();
            matches!(
                lo.as_str(),
                "struct"
                    | "enum"
                    | "interface"
                    | "type"
                    | "schema"
                    | "fields"
                    | "field"
                    | "definition"
                    | "model"
                    | "payload"
                    | "dto"
                    | "tipo"
                    | "campo"
                    | "campos"
            ) || sym_lower
                .as_deref()
                .is_some_and(|s| s.len() >= 3 && lo == s)
        })
}

fn score_descriptions(descriptions: &[DescriptionHits]) -> ScoredHits<'_> {
    let mut hits: HashMap<HitKey, &SearchHit> = HashMap::new();
    let mut total: HashMap<HitKey, f32> = HashMap::new();
    let mut leads: HashSet<&str> = HashSet::new();
    let mut top1_anchors: HashSet<HitKey> = HashSet::new();
    for description in descriptions {
        let mut own: HashMap<HitKey, f32> = HashMap::new();
        let (sem_w, hyb_w) = if description.reranked {
            (RERANKED_SEM_WEIGHT, RERANKED_HYBRID_WEIGHT)
        } else {
            (SEM_SEARCH_WEIGHT, HYBRID_SEARCH_WEIGHT)
        };
        for (search_idx, search) in description.searches.iter().enumerate() {
            let weight = if search_idx == 0 { sem_w } else { hyb_w };
            if search_idx <= 1 {
                if let Some(first) = search.first() {
                    top1_anchors.insert((first.path.as_str(), first.start_line, first.end_line));
                }
            }
            for (rank, hit) in search.iter().enumerate() {
                let key = (hit.path.as_str(), hit.start_line, hit.end_line);
                let type_penalty = if is_compact_type_declaration(hit)
                    && !query_mentions_type_or_symbol(&description.text, hit.symbol.as_deref())
                {
                    COMPACT_TYPE_PENALTY
                } else {
                    1.0
                };
                let score =
                    weight / ((RRF_K + rank as f32) * path_penalty(&hit.path) * type_penalty);
                hits.entry(key).or_insert(hit);
                *own.entry(key).or_insert(0.0) += score;
                *total.entry(key).or_insert(0.0) += score;
            }
        }
        if descriptions.len() > 1 {
            let best = best_per_file(&own, &hits);
            leads.extend(
                best.iter()
                    .take(LEADS_PER_DESCRIPTION)
                    .map(|h| h.path.as_str()),
            );
        }
    }
    ScoredHits {
        hits,
        total,
        leads,
        top1_anchors,
    }
}

fn is_visual_hit(hit: &SearchHit) -> bool {
    format_visual_hit_header(
        &hit.path,
        hit.start_line,
        hit.symbol.as_deref(),
        hit.signature.as_deref(),
        hit.kind.as_deref(),
        hit.score,
        hit.match_pct,
    )
    .is_some()
}

fn hit_bounds(hit: &SearchHit) -> (usize, usize) {
    let lo = hit.start_line.max(1);
    let hi = hit.end_line.max(lo);
    (lo, hi)
}

fn chunk_gap(a: &SearchHit, b: &SearchHit) -> usize {
    let (a_lo, a_hi) = hit_bounds(a);
    let (b_lo, b_hi) = hit_bounds(b);
    if a_lo <= b_lo {
        b_lo.saturating_sub(a_hi.saturating_add(1))
    } else {
        a_lo.saturating_sub(b_hi.saturating_add(1))
    }
}

fn can_fuse_adjacent(a: &SearchHit, b: &SearchHit) -> bool {
    if chunk_gap(a, b) > ADJACENT_MERGE_MAX_GAP {
        return false;
    }
    let distinct_symbols = match (a.symbol.as_deref(), b.symbol.as_deref()) {
        (Some(sa), Some(sb)) => !sa.is_empty() && !sb.is_empty() && sa != sb,
        _ => false,
    };
    if distinct_symbols {
        let (a_lo, a_hi) = hit_bounds(a);
        let (b_lo, b_hi) = hit_bounds(b);
        let merged_len = a_hi.max(b_hi).saturating_sub(a_lo.min(b_lo)) + 1;
        if merged_len > FUSED_EXCERPT_LINES {
            return false;
        }
    }
    true
}

fn hit_contains(outer: &SearchHit, inner: &SearchHit) -> bool {
    let (o_lo, o_hi) = hit_bounds(outer);
    let (i_lo, i_hi) = hit_bounds(inner);
    o_lo <= i_lo && i_hi <= o_hi
}

enum PlannedEntry<'a> {
    Visual(&'a SearchHit),
    Single(&'a SearchHit),
    Fused {
        primary: &'a SearchHit,
        secondary: &'a SearchHit,
    },
}

struct BriefPlan<'a> {
    entries: Vec<PlannedEntry<'a>>,
    overflow: Vec<&'a SearchHit>,
}

fn select_brief_plan(descriptions: &[DescriptionHits], cfg: BriefMergeConfig) -> BriefPlan<'_> {
    let scored = score_descriptions(descriptions);
    let mut ranked: Vec<(HitKey, f32, &SearchHit)> = scored
        .total
        .iter()
        .map(|(&key, &score)| (key, score, scored.hits[&key]))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.sort_by_key(|(key, _, _)| !scored.leads.contains(key.0));

    // Primary (best RRF) hit per file and count of distinct code candidate files.
    let mut primary_by_file: HashMap<&str, (HitKey, f32, &SearchHit)> = HashMap::new();
    let mut file_order: Vec<&str> = Vec::new();
    for &(key, score, hit) in &ranked {
        if !primary_by_file.contains_key(key.0) {
            primary_by_file.insert(key.0, (key, score, hit));
            file_order.push(key.0);
        }
    }
    let distinct_code_avail = file_order
        .iter()
        .filter(|&&path| {
            let h = primary_by_file[path].2;
            !is_visual_hit(h) && h.content.is_some()
        })
        .count();
    let min_distinct = distinct_code_avail
        .min(MIN_DISTINCT_CODE_FILES)
        .min(cfg.code_files);

    // Best displaced top-1 anchor (Rank #1 in sem or hybrid) per file when flag is enabled.
    let mut displaced_anchor: HashMap<&str, (HitKey, f32, &SearchHit)> = HashMap::new();
    if cfg.keep_top1_anchor {
        for &(key, score, hit) in &ranked {
            if !scored.top1_anchors.contains(&key) || is_visual_hit(hit) || hit.content.is_none() {
                continue;
            }
            let (p_key, _, p_hit) = primary_by_file[key.0];
            if key == p_key || hit_contains(p_hit, hit) {
                continue;
            }
            displaced_anchor.entry(key.0).or_insert((key, score, hit));
        }
    }

    let mut entries: Vec<PlannedEntry> = Vec::new();
    let mut code_slots = 0usize;
    let mut distinct_code_files = 0usize;
    let mut primary_entry_idx: HashMap<&str, usize> = HashMap::new();
    let mut seen_files: HashSet<&str> = HashSet::new();
    let mut file_has_fused: HashSet<&str> = HashSet::new();
    let mut file_has_disjoint_second: HashSet<&str> = HashSet::new();
    let mut reserved_anchors: Vec<(HitKey, f32, &SearchHit)> = Vec::new();
    let mut reserved_anchor_keys: HashSet<HitKey> = HashSet::new();

    for &(key, score, hit) in &ranked {
        let path = key.0;

        if is_visual_hit(hit) {
            if seen_files.insert(path) && code_slots < cfg.code_files {
                entries.push(PlannedEntry::Visual(hit));
            }
            continue;
        }

        let is_primary = primary_by_file[path].0 == key;

        if is_primary {
            if !seen_files.insert(path) {
                continue;
            }
            if hit.content.is_none() {
                continue;
            }
            if code_slots + reserved_anchors.len() >= cfg.code_files {
                continue;
            }
            let idx = entries.len();
            entries.push(PlannedEntry::Single(hit));
            primary_entry_idx.insert(path, idx);
            code_slots += 1;
            distinct_code_files += 1;

            // If this file has a displaced top-1 anchor, either fuse it immediately (0 extra slots)
            // or reserve a slot for it while preserving diversity.
            if let Some(&(a_key, a_score, a_hit)) = displaced_anchor.get(path) {
                if can_fuse_adjacent(hit, a_hit) {
                    entries[idx] = PlannedEntry::Fused {
                        primary: hit,
                        secondary: a_hit,
                    };
                    file_has_fused.insert(path);
                    file_has_disjoint_second.insert(path);
                } else {
                    let used_after = code_slots + reserved_anchors.len() + 1;
                    let slots_left_after = cfg.code_files.saturating_sub(used_after);
                    let distinct_needed = min_distinct.saturating_sub(distinct_code_files);
                    if used_after <= cfg.code_files && slots_left_after >= distinct_needed {
                        reserved_anchors.push((a_key, a_score, a_hit));
                        reserved_anchor_keys.insert(a_key);
                        file_has_disjoint_second.insert(path);
                    }
                }
            }
            continue;
        }

        // Secondary chunk of a file already selected for code output.
        let Some(&p_idx) = primary_entry_idx.get(path) else {
            continue;
        };
        if hit.content.is_none() {
            continue;
        }
        let (_, p_score, p_hit) = primary_by_file[path];
        if hit_contains(p_hit, hit) {
            continue;
        }

        // Reserved disjoint top-1 anchor reaching its natural RRF position.
        if reserved_anchor_keys.remove(&key) {
            reserved_anchors.retain(|(k, _, _)| *k != key);
            entries.push(PlannedEntry::Single(hit));
            code_slots += 1;
            continue;
        }

        if cfg.max_chunks_per_file < 2 {
            continue;
        }

        let is_adjacent = can_fuse_adjacent(p_hit, hit);
        let slots_open = code_slots + reserved_anchors.len() < cfg.code_files;

        if is_adjacent {
            // Adjacent fusion consumes 0 extra slots: admit if ahead of remaining code slots
            // or competitive relative to the file's primary RRF.
            if !file_has_fused.contains(path)
                && (slots_open || score >= p_score * SECOND_CHUNK_RRF_RATIO)
            {
                entries[p_idx] = PlannedEntry::Fused {
                    primary: p_hit,
                    secondary: hit,
                };
                file_has_fused.insert(path);
            }
            continue;
        }

        if file_has_disjoint_second.contains(path) || file_has_fused.contains(path) {
            continue;
        }

        // Disjoint 2nd chunk: check slot budget, file diversity, and RRF competitiveness.
        if !slots_open {
            continue;
        }
        let used_after = code_slots + reserved_anchors.len() + 1;
        let slots_left_after = cfg.code_files.saturating_sub(used_after);
        let distinct_needed = min_distinct.saturating_sub(distinct_code_files);
        if slots_left_after < distinct_needed {
            continue;
        }

        let next_unseen_score = file_order
            .iter()
            .filter(|&&p| !seen_files.contains(p))
            .map(|&p| primary_by_file[p])
            .find(|(_, _, h)| !is_visual_hit(h) && h.content.is_some())
            .map(|(_, s, _)| s)
            .unwrap_or(0.0);
        let competitive = score >= p_score * SECOND_CHUNK_RRF_RATIO || score > next_unseen_score;
        if competitive {
            entries.push(PlannedEntry::Single(hit));
            code_slots += 1;
            file_has_disjoint_second.insert(path);
        }
    }

    // Flush any remaining reserved disjoint top-1 anchors that had lower RRF than later files
    // (e.g. hybrid #1 when sem weight pushed 3-4 other files ahead of 0.125).
    for (_, _, a_hit) in reserved_anchors {
        if code_slots < cfg.code_files {
            entries.push(PlannedEntry::Single(a_hit));
            code_slots += 1;
        }
    }

    // Remaining files (1 hit per file) for overflow slots / `# More candidates`.
    let mut listed_seen: HashSet<&str> = primary_entry_idx.keys().copied().collect();
    for entry in &entries {
        if let PlannedEntry::Visual(h) = entry {
            listed_seen.insert(h.path.as_str());
        }
    }
    let overflow: Vec<&SearchHit> = file_order
        .into_iter()
        .filter(|path| listed_seen.insert(path))
        .map(|path| primary_by_file[path].2)
        .collect();

    BriefPlan { entries, overflow }
}

fn merge_hits_with_config(
    descriptions: &[DescriptionHits],
    cfg: BriefMergeConfig,
) -> Vec<&SearchHit> {
    if cfg.is_single_per_file() {
        let scored = score_descriptions(descriptions);
        let mut merged = best_per_file(&scored.total, &scored.hits);
        merged.sort_by_key(|hit| !scored.leads.contains(hit.path.as_str()));
        return merged;
    }

    let plan = select_brief_plan(descriptions, cfg);
    let mut out: Vec<&SearchHit> = Vec::with_capacity(plan.entries.len() + plan.overflow.len());
    for entry in plan.entries {
        match entry {
            PlannedEntry::Visual(h) | PlannedEntry::Single(h) => out.push(h),
            PlannedEntry::Fused { primary, secondary } => {
                out.push(primary);
                out.push(secondary);
            }
        }
    }
    out.extend(plan.overflow);
    out
}

/// Merges every search of every description into one list (up to 2 chunks per file by default,
/// with `SMGREP_BRIEF_MAX_CHUNKS_PER_FILE=1` rollback and optional `SMGREP_BRIEF_KEEP_TOP1_ANCHOR=1`).
pub fn merge_hits(descriptions: &[DescriptionHits]) -> Vec<&SearchHit> {
    merge_hits_with_config(descriptions, BriefMergeConfig::from_env())
}

/// The first 5 letters of each word worth matching, so "answers" also finds "answered".
fn word_stems(descriptions: &[DescriptionHits]) -> HashSet<String> {
    const STOP: &str = "the and for that this with from what when where which does how are was not into onto its \
        their they them who only can cannot has have had out off over under before after one two same any all \
        como onde quando para pelo pela com sem por que uma uns umas mais entre sobre antes depois fora foi nao \
        arquivo codigo funcao";
    let stem = |word: &str| word.chars().take(5).collect::<String>().to_lowercase();
    let stop: HashSet<String> = STOP.split_whitespace().map(stem).collect();
    descriptions
        .iter()
        .flat_map(|d| d.text.split(|c: char| !c.is_alphabetic()))
        .filter(|word| word.chars().count() >= 3)
        .map(stem)
        .filter(|word| !stop.contains(word))
        .collect()
}

/// Imports, comments, annotations and blank lines at the top of a hit say nothing about what it does.
fn is_preamble(line: &str) -> bool {
    let t = line.trim_start();
    t.is_empty()
        || ["import ", "package ", "//", "/*", "*", "@"]
            .iter()
            .any(|prefix| t.starts_with(prefix))
}

fn is_declaration(line: &str) -> bool {
    const WORDS: &[&str] = &[
        "public",
        "private",
        "protected",
        "internal",
        "static",
        "final",
        "abstract",
        "record",
        "enum",
        "export",
        "async",
        "function",
        "class",
        "struct",
        "trait",
        "impl",
        "def",
        "fn",
        "pub",
        "func",
        "fun",
        "interface",
        "type",
        "const",
    ];
    let t = line.trim_start();
    let first = t
        .split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or_default();
    WORDS.contains(&first) && t.contains(['(', '{', '=', ':'])
}

fn clip(text: &str, max_chars: usize) -> &str {
    text.char_indices()
        .nth(max_chars)
        .map_or(text, |(end, _)| &text[..end])
}

/// The part of a hit to print: all of it when short, else its `max_lines` lines with the most query words.
#[cfg(test)]
fn excerpt(
    hit: &SearchHit,
    stems: &HashSet<String>,
    max_lines: usize,
) -> Option<(usize, usize, String)> {
    let (start, end, text, _) = excerpt_with_budget(hit, stems, max_lines, false, MAX_CODE_CHARS)?;
    Some((start, end, text))
}

fn format_omitted_note(
    omitted: usize,
    budget: bool,
    path: &str,
    from_line: usize,
    to_line: usize,
) -> String {
    let noun = if omitted == 1 { "line" } else { "lines" };
    let display_path = if path.starts_with("./") {
        path.to_string()
    } else {
        format!("./{path}")
    };
    let range = if to_line > from_line {
        format!("{from_line}-{to_line}")
    } else {
        format!("{from_line}")
    };
    if budget {
        format!("... ({omitted} {noun} omitted — budget) continues at {display_path}:{range}\n")
    } else {
        format!("... ({omitted} {noun} omitted — continues at {display_path}:{range})\n")
    }
}

fn is_container_kind(kind: &str) -> bool {
    matches!(
        kind,
        "class" | "impl" | "mod" | "module" | "trait" | "namespace"
    )
}

fn covered_fraction(lo: usize, hi: usize, printed: &[(usize, usize)]) -> f64 {
    if hi < lo {
        return 0.0;
    }
    let total = hi - lo + 1;
    let mut cov = 0usize;
    for ln in lo..=hi {
        if printed.iter().any(|&(a, b)| ln >= a && ln <= b) {
            cov += 1;
        }
    }
    cov as f64 / total as f64
}

/// Per-file Tree-sitter outline cache shared across header annotation and
/// `# Other functions in shown files` so each shown file is parsed at most once.
#[derive(Default)]
struct OutlineCache {
    entries: HashMap<String, Option<Vec<SymbolOutline>>>,
}

impl OutlineCache {
    fn get(&mut self, root: &Path, rel: &str) -> Option<&[SymbolOutline]> {
        if !self.entries.contains_key(rel) {
            let parsed = (|| {
                let lang = Language::from_path(Path::new(rel));
                if lang == Language::Markdown || lang == Language::Unknown {
                    return None;
                }
                let abs = resolve_workspace_path_checked(root, rel).ok()?;
                let text = std::fs::read_to_string(abs).ok()?;
                extract_outline_from_str(lang, &text).ok()
            })();
            self.entries.insert(rel.to_string(), parsed);
        }
        self.entries.get(rel).and_then(|opt| opt.as_deref())
    }
}

/// Returns the most specific non-container AST symbol covering `start..=end`.
///
/// Filters out containers (`class`, `impl`, `mod`, `module`, `trait`, `namespace`) so a short
/// method inside a large container never produces a false truncation warning. Prefers the
/// smallest symbol that fully contains `start..=end`; otherwise falls back to the best
/// overlapping symbol only when it covers more than half of the displayed block (e.g. a chunk
/// with leading doc comments attached before the symbol signature).
fn most_specific_enclosing_symbol(
    syms: &[SymbolOutline],
    start: usize,
    end: usize,
) -> Option<&SymbolOutline> {
    let mut best_containing: Option<&SymbolOutline> = None;
    for s in syms {
        if is_container_kind(&s.kind) || s.end_line < s.start_line {
            continue;
        }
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

    let block_len = end.saturating_sub(start) + 1;
    syms.iter()
        .filter(|s| !is_container_kind(&s.kind) && s.end_line >= s.start_line)
        .filter(|s| s.start_line <= end && s.end_line >= start)
        .filter_map(|s| {
            let ov_lo = s.start_line.max(start);
            let ov_hi = s.end_line.min(end);
            let overlap = ov_hi.saturating_sub(ov_lo) + 1;
            // Require strict majority overlap so a block spanning two small functions doesn't
            // falsely blame either function.
            if overlap * 2 > block_len {
                let span = s.end_line.saturating_sub(s.start_line) + 1;
                Some((s, overlap, span))
            } else {
                None
            }
        })
        .max_by_key(|&(_, overlap, span)| (overlap, std::cmp::Reverse(span)))
        .map(|(s, _, _)| s)
}

#[derive(Debug, Clone)]
struct PartialSymbolInfo {
    name: String,
    sym_start: usize,
    sym_end: usize,
}

impl PartialSymbolInfo {
    fn total_lines(&self) -> usize {
        self.sym_end.saturating_sub(self.sym_start) + 1
    }

    fn format_annotation(&self, shown_start: usize, shown_end: usize) -> String {
        format!(
            " [full symbol: {} lines {}-{} ({}L; shown {shown_start}-{shown_end})]",
            self.name,
            self.sym_start,
            self.sym_end,
            self.total_lines()
        )
    }
}

fn find_partial_symbol_for_block(
    root: Option<&Path>,
    cache: &mut OutlineCache,
    path: &str,
    start: usize,
    end: usize,
) -> Option<PartialSymbolInfo> {
    let r = root?;
    let syms = cache.get(r, path)?;
    let sym = most_specific_enclosing_symbol(syms, start, end)?;
    if sym.name.trim().is_empty() {
        return None;
    }
    let shown_lo = start.max(sym.start_line);
    let shown_hi = end.min(sym.end_line);
    if shown_lo > sym.start_line || shown_hi < sym.end_line {
        Some(PartialSymbolInfo {
            name: sym.name.clone(),
            sym_start: sym.start_line,
            sym_end: sym.end_line,
        })
    } else {
        None
    }
}

struct RenderedBlock {
    header: String,
    body: String,
    extra_ranges: Vec<(usize, usize)>,
}

impl RenderedBlock {
    fn into_string(self) -> String {
        if self.extra_ranges.is_empty() {
            format!("{}\n{}", self.header, self.body)
        } else {
            let extras = self
                .extra_ranges
                .iter()
                .map(|&(s, e)| {
                    if e > s {
                        format!("{s}-{e}")
                    } else {
                        format!("{s}")
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("{} [match extra: {extras}]\n{}", self.header, self.body)
        }
    }
}

fn format_other_functions_section(
    root: &Path,
    file_order: &[&str],
    printed_ranges: &HashMap<&str, Vec<(usize, usize)>>,
    outline_cache: &mut OutlineCache,
) -> String {
    let mut sections: Vec<String> = Vec::new();
    for &rel in file_order {
        let Some(syms) = outline_cache.get(root, rel) else {
            continue;
        };
        let ranges = printed_ranges.get(rel).map(Vec::as_slice).unwrap_or(&[]);
        let mut others: Vec<_> = syms
            .iter()
            .filter(|s| !is_container_kind(&s.kind) && s.end_line >= s.start_line)
            .filter(|s| covered_fraction(s.start_line, s.end_line, ranges) < 0.50)
            .collect();
        others.sort_by_key(|s| (s.start_line, s.end_line));
        if others.is_empty() {
            continue;
        }
        let omitted = others.len().saturating_sub(MAX_OTHER_FUNCTIONS_PER_FILE);
        others.truncate(MAX_OTHER_FUNCTIONS_PER_FILE);
        let mut block = format!("{rel}:\n");
        for s in others {
            let _ = writeln!(block, "  {}  {}-{}", s.name, s.start_line, s.end_line);
        }
        if omitted > 0 {
            let _ = writeln!(block, "  ... ({omitted} more)");
        }
        sections.push(block);
    }
    if sections.is_empty() {
        return String::new();
    }
    format!("# Other functions in shown files\n{}", sections.join(""))
}

/// Renders an excerpt with optional preamble preservation (`keep_preamble`) and end-truncation
/// when the rendered body exceeds `max_chars` (preserving at least the leading line whenever
/// `max_chars > 0`, and appending an omitted-line marker).
fn excerpt_with_budget(
    hit: &SearchHit,
    stems: &HashSet<String>,
    max_lines: usize,
    keep_preamble: bool,
    max_chars: usize,
) -> Option<(usize, usize, String, usize)> {
    let lines: Vec<&str> = hit.content.as_deref()?.lines().collect();
    let first = if keep_preamble {
        0
    } else {
        let skipped = lines.iter().take_while(|l| is_preamble(l)).count();
        // Nothing but preamble, such as a file of constants in comments: show it as it is.
        if skipped == lines.len() {
            0
        } else {
            skipped
        }
    };
    let body = &lines[first..];
    if body.is_empty() {
        return None;
    }
    let len = body.len().min(max_lines);
    let best = if keep_preamble {
        0
    } else {
        let scores: Vec<usize> = body
            .iter()
            .map(|line| {
                let lower = line.to_lowercase();
                stems.iter().filter(|s| lower.contains(s.as_str())).count()
            })
            .collect();
        let mut sum: usize = scores[..len].iter().sum();
        let (mut best, mut best_sum) = (0, sum);
        for start in 1..=body.len() - len {
            sum = sum + scores[start + len - 1] - scores[start - 1];
            if sum > best_sum {
                (best, best_sum) = (start, sum);
            }
        }
        best
    };
    let start_line = hit.start_line.max(1) + first + best;
    let slice_end_line = start_line + len - 1;
    let max_width = slice_end_line.to_string().len();

    let mut formatted: Vec<(usize, String)> = Vec::with_capacity(len);
    for (offset, line) in body[best..best + len].iter().enumerate() {
        if !line.trim().is_empty() {
            let mut rendered = String::new();
            let _ = writeln!(
                rendered,
                "{:>max_width$} | {}",
                start_line + offset,
                clip(line.trim_end(), MAX_LINE_CHARS)
            );
            formatted.push((start_line + offset, rendered));
        }
    }
    if formatted.is_empty() {
        return None;
    }

    let full_chars: usize = formatted.iter().map(|(_, s)| s.chars().count()).sum();
    let cap_omitted = if keep_preamble {
        body.len().saturating_sub(first + best + len)
    } else {
        body.len().saturating_sub(best + len)
    };

    if full_chars <= max_chars {
        let mut text = String::with_capacity(full_chars + 48);
        for (_, s) in &formatted {
            text.push_str(s);
        }
        if cap_omitted > 0 {
            let note = format_omitted_note(
                cap_omitted,
                false,
                &hit.path,
                slice_end_line + 1,
                slice_end_line + cap_omitted,
            );
            text.push_str(&note);
        }
        return Some((start_line, slice_end_line, text, full_chars));
    }

    if max_chars == 0 {
        return None;
    }

    // Budget exceeded: truncate from the end while keeping the prefix intact.
    let mut kept = 0usize;
    let mut acc_chars = 0usize;
    for (_, s) in &formatted {
        let c = s.chars().count();
        if acc_chars + c > max_chars {
            break;
        }
        acc_chars += c;
        kept += 1;
    }
    if kept == 0 {
        return None;
    }
    let last_line = formatted[kept - 1].0;
    let budget_omitted = slice_end_line.saturating_sub(last_line) + cap_omitted;
    let mut text = String::with_capacity(acc_chars + 48);
    for (_, s) in &formatted[..kept] {
        text.push_str(s);
    }
    if budget_omitted > 0 {
        let note = format_omitted_note(
            budget_omitted,
            true,
            &hit.path,
            last_line + 1,
            last_line + budget_omitted,
        );
        text.push_str(&note);
    }
    Some((start_line, last_line, text, acc_chars))
}

fn one_line(hit: &SearchHit) -> String {
    let mut signatures: Vec<&str> = hit
        .content
        .as_deref()
        .unwrap_or_default()
        .lines()
        .filter(|line| is_declaration(line))
        .take(2)
        .map(|line| clip(line.trim(), MAX_SIGNATURE_CHARS))
        .collect();
    if signatures.is_empty() {
        let known = hit.signature.as_deref().or(hit.symbol.as_deref());
        signatures.extend(
            known
                .and_then(|s| s.lines().next())
                .map(|s| clip(s.trim(), MAX_SIGNATURE_CHARS)),
        );
    }
    let display_path = if hit.path.starts_with("./") {
        hit.path.clone()
    } else {
        format!("./{}", hit.path)
    };
    let len_tag = if hit.start_line > 0 && hit.end_line >= hit.start_line {
        format!(" ({}L)", hit.end_line.saturating_sub(hit.start_line) + 1)
    } else {
        String::new()
    };
    let sym_tag = hit
        .symbol
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| format!(" [{s}]"))
        .unwrap_or_default();
    let header = format!(
        "{display_path}:{}-{}{len_tag}{sym_tag}",
        hit.start_line, hit.end_line
    );
    if signatures.is_empty() {
        header
    } else {
        format!("{header}  {}", signatures.join(" | "))
    }
}

/// Computes a forward-biased minimum display window (`min_lines`) clamped to `1..=file_len`.
///
/// Provisional default (`25%` up / `75%` down, shifting overflow to the opposite side when clamped);
/// exact ratio is pending out-of-sample 2nd-repo validation.
pub fn compute_min_window(
    lo: usize,
    hi: usize,
    file_len: usize,
    min_lines: usize,
) -> (usize, usize) {
    if file_len == 0 {
        let s = lo.max(1);
        return (s, hi.max(s));
    }
    let orig_lo = lo.clamp(1, file_len);
    let orig_hi = hi.clamp(orig_lo, file_len);
    let cur = orig_hi - orig_lo + 1;
    if cur >= min_lines {
        return (orig_lo, orig_hi);
    }
    if file_len <= min_lines {
        return (1, file_len);
    }
    let need = min_lines - cur;
    let up = need / 4;
    let mut dn = need - up;
    let mut new_lo = if orig_lo > up {
        orig_lo - up
    } else {
        dn += up - (orig_lo - 1);
        1
    };
    let mut new_hi = orig_hi.saturating_add(dn);
    if new_hi > file_len {
        let overflow = new_hi - file_len;
        new_lo = new_lo.saturating_sub(overflow).max(1);
        new_hi = file_len;
    }
    (new_lo, new_hi)
}

/// Expands a short hit up to `MIN_WINDOW_LINES` using `compute_min_window` and returns
/// `(expanded_hit, orig_start_line, orig_end_line)` so the original match anchor can be preserved.
fn expand_min_window(root: &Path, hit: &SearchHit) -> Option<(SearchHit, usize, usize)> {
    let abs = resolve_workspace_path_checked(root, &hit.path).ok()?;
    let source = std::fs::read_to_string(&abs).ok()?;
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return None;
    }
    let orig_lo = hit.start_line.clamp(1, lines.len());
    let orig_hi = hit.end_line.clamp(orig_lo, lines.len());
    let (new_lo, new_hi) = compute_min_window(orig_lo, orig_hi, lines.len(), MIN_WINDOW_LINES);
    if new_lo == orig_lo && new_hi == orig_hi {
        return None;
    }
    let mut expanded = hit.clone();
    expanded.start_line = new_lo;
    expanded.end_line = new_hi;
    expanded.content = Some(lines[new_lo - 1..new_hi].join("\n"));
    Some((expanded, orig_lo, orig_hi))
}

/// Fuses two adjacent/overlapping hits of the same file into a single continuous `SearchHit`,
/// reading the combined span from `root` when available or stitching their contents with aligned
/// line numbers otherwise. When `v0_window` is provided, guarantees the merged span is a superset
/// of `v0_window` (clamping only the extension beyond `v0_window` if needed to stay within
/// `FUSED_EXCERPT_LINES`).
/// Returns `(fused_hit, extra_omitted_lines)`.
fn fuse_adjacent_hits(
    root: Option<&Path>,
    primary: &SearchHit,
    secondary: &SearchHit,
    v0_window: Option<(usize, usize)>,
) -> (SearchHit, usize) {
    let (p_lo, p_hi) = hit_bounds(primary);
    let (s_lo, s_hi) = hit_bounds(secondary);
    let mut merged_lo = p_lo.min(s_lo);
    let mut merged_hi = p_hi.max(s_hi);
    let mut pre_omitted = 0usize;

    if let Some((v0_lo, v0_hi)) = v0_window {
        merged_lo = merged_lo.min(v0_lo);
        merged_hi = merged_hi.max(v0_hi);
        let full_len = merged_hi.saturating_sub(merged_lo) + 1;
        let v0_len = v0_hi.saturating_sub(v0_lo) + 1;
        if full_len > FUSED_EXCERPT_LINES && v0_len <= FUSED_EXCERPT_LINES && merged_lo < v0_lo {
            let extra = FUSED_EXCERPT_LINES - v0_len;
            let want_up = v0_lo.saturating_sub(merged_lo);
            let want_dn = merged_hi.saturating_sub(v0_hi);
            let up = want_up.min(extra / 2);
            let dn = want_dn.min(extra - up);
            let up = want_up.min(extra - dn);
            merged_lo = v0_lo.saturating_sub(up);
            merged_hi = v0_hi.saturating_add(dn);
            pre_omitted = full_len.saturating_sub(merged_hi.saturating_sub(merged_lo) + 1);
        }
    }

    let mut fused = primary.clone();
    if fused.symbol.is_none() {
        fused.symbol = secondary.symbol.clone();
    }

    if let Some(r) = root {
        if let Ok(abs) = resolve_workspace_path_checked(r, &primary.path) {
            if let Ok(source) = std::fs::read_to_string(&abs) {
                let lines: Vec<&str> = source.lines().collect();
                if !lines.is_empty() {
                    let lo = merged_lo.clamp(1, lines.len());
                    let hi = merged_hi.clamp(lo, lines.len());
                    fused.start_line = lo;
                    fused.end_line = hi;
                    fused.content = Some(lines[lo - 1..hi].join("\n"));
                    return (fused, pre_omitted);
                }
            }
        }
    }

    let (first, second) = if p_lo <= s_lo {
        (primary, secondary)
    } else {
        (secondary, primary)
    };
    let (Some(first_src), Some(second_src)) = (first.content.as_deref(), second.content.as_deref())
    else {
        return (fused, pre_omitted);
    };
    let first_lo = first.start_line.max(1);
    let second_lo = second.start_line.max(1);
    let first_lines: Vec<&str> = first_src.lines().collect();
    let second_lines: Vec<&str> = second_src.lines().collect();
    if first_lines.is_empty() {
        fused.start_line = second_lo;
        fused.end_line = second.end_line.max(second_lo);
        fused.content = Some(second_src.to_string());
        return (fused, pre_omitted);
    }
    let first_actual_hi = first_lo + first_lines.len().saturating_sub(1);
    let mut combined: Vec<&str> = first_lines;
    if second_lo <= first_actual_hi {
        let overlap = first_actual_hi - second_lo + 1;
        if overlap < second_lines.len() {
            combined.extend_from_slice(&second_lines[overlap..]);
        }
    } else {
        let gap = second_lo - first_actual_hi - 1;
        combined.extend(std::iter::repeat_n("", gap));
        combined.extend_from_slice(&second_lines);
    }
    fused.start_line = first_lo;
    fused.end_line = first_lo + combined.len().saturating_sub(1);
    fused.content = Some(combined.join("\n"));
    (fused, pre_omitted)
}

/// Renders the merged hits. Hits need `content`; those without it (images, audio) are only listed.
pub fn render_brief(descriptions: &[DescriptionHits]) -> String {
    render_brief_inner(None, descriptions, BriefMergeConfig::from_env())
}

/// Renders the merged hits, expanding only the top-`MIN_WINDOW_TOP_N` short hits to `MIN_WINDOW_LINES`
/// (provisional forward-biased default) and preserving the original match anchor when `root` is provided.
pub fn render_brief_with_root(root: &Path, descriptions: &[DescriptionHits]) -> String {
    render_brief_inner(Some(root), descriptions, BriefMergeConfig::from_env())
}

fn try_render_code_hit(
    root: Option<&Path>,
    hit: &SearchHit,
    stems: &HashSet<String>,
    shown: usize,
    used: usize,
    base_max_lines: usize,
    is_fused: bool,
) -> Option<(usize, usize, String, String, usize)> {
    let is_top_block = shown < MIN_WINDOW_TOP_N;
    let expanded = if is_top_block && !is_fused {
        root.and_then(|r| expand_min_window(r, hit))
    } else {
        None
    };
    let (active, anchor, max_lines) = match expanded.as_ref() {
        Some((exp, orig_lo, orig_hi)) => (exp, Some((*orig_lo, *orig_hi)), TOP_FULL_EXCERPT_LINES),
        None if is_fused => (hit, None, FUSED_EXCERPT_LINES),
        None if is_top_block => (hit, None, TOP_FULL_EXCERPT_LINES),
        None => (hit, None, base_max_lines),
    };
    let remaining = MAX_CODE_CHARS.saturating_sub(used);
    let (start, end, text, size) =
        excerpt_with_budget(active, stems, max_lines, is_top_block, remaining)?;
    let mut header = format_search_hit_header(
        &active.path,
        start,
        end,
        active.symbol.as_deref(),
        active.score,
        active.match_pct,
    );
    if let Some((orig_lo, orig_hi)) = anchor {
        let _ = write!(header, " [anchor {orig_lo}-{orig_hi}]");
    }
    Some((start, end, header, format!("{text}\n"), size))
}

fn render_brief_inner(
    root: Option<&Path>,
    descriptions: &[DescriptionHits],
    cfg: BriefMergeConfig,
) -> String {
    let mut outline_cache = OutlineCache::default();
    if cfg.is_single_per_file() {
        let merged = merge_hits_with_config(descriptions, cfg);
        if merged.is_empty() {
            return "No results. Try other words, or `smgrep -r` with a name or literal text.\n"
                .into();
        }
        let stems = word_stems(descriptions);
        let (mut code, mut listed) = (String::new(), String::new());
        let (mut shown, mut used) = (0, 0);
        let mut file_order: Vec<&str> = Vec::new();
        let mut printed_ranges: HashMap<&str, Vec<(usize, usize)>> = HashMap::new();
        for hit in merged.into_iter().take(cfg.code_files + LISTED_FILES) {
            if let Some(header) = format_visual_hit_header(
                &hit.path,
                hit.start_line,
                hit.symbol.as_deref(),
                hit.signature.as_deref(),
                hit.kind.as_deref(),
                hit.score,
                hit.match_pct,
            ) {
                let _ = writeln!(listed, "{header}");
                continue;
            }
            if shown < cfg.code_files {
                if let Some((start, end, mut header, body, size)) = try_render_code_hit(
                    root,
                    hit,
                    &stems,
                    shown,
                    used,
                    effective_tail_excerpt_lines(cfg, shown, used),
                    false,
                ) {
                    if let Some(partial) = find_partial_symbol_for_block(
                        root,
                        &mut outline_cache,
                        &hit.path,
                        start,
                        end,
                    ) {
                        header.push_str(&partial.format_annotation(start, end));
                    }
                    let _ = write!(code, "{header}\n{body}");
                    if !file_order.contains(&hit.path.as_str()) {
                        file_order.push(hit.path.as_str());
                    }
                    printed_ranges
                        .entry(hit.path.as_str())
                        .or_default()
                        .push((start, end));
                    shown += 1;
                    used += size;
                    continue;
                }
            }
            let _ = writeln!(listed, "{}", one_line(hit));
        }
        if !listed.is_empty() {
            let _ = writeln!(code, "# More candidates, code not shown\n{listed}");
        }
        if let Some(r) = root {
            let others =
                format_other_functions_section(r, &file_order, &printed_ranges, &mut outline_cache);
            if !others.is_empty() {
                let _ = writeln!(code, "{others}");
            }
        }
        let _ = writeln!(code, "{CHECK_NOTE}");
        return code;
    }

    let plan = select_brief_plan(descriptions, cfg);
    if plan.entries.is_empty() && plan.overflow.is_empty() {
        return "No results. Try other words, or `smgrep -r` with a name or literal text.\n".into();
    }
    let stems = word_stems(descriptions);
    let mut blocks: Vec<RenderedBlock> = Vec::new();
    let mut partial_sliced_blocks: Vec<(&str, usize, usize, usize)> = Vec::new();
    let mut listed = String::new();
    let (mut shown, mut used, mut listed_count) = (0usize, 0usize, 0usize);
    let mut shown_file_order: Vec<&str> = Vec::new();
    let mut printed_ranges: HashMap<&str, Vec<(usize, usize)>> = HashMap::new();

    for entry in plan.entries {
        match entry {
            PlannedEntry::Visual(hit) => {
                if listed_count < LISTED_FILES {
                    if let Some(header) = format_visual_hit_header(
                        &hit.path,
                        hit.start_line,
                        hit.symbol.as_deref(),
                        hit.signature.as_deref(),
                        hit.kind.as_deref(),
                        hit.score,
                        hit.match_pct,
                    ) {
                        let _ = writeln!(listed, "{header}");
                        listed_count += 1;
                    }
                }
            }
            PlannedEntry::Single(hit) => {
                let (h_lo, h_hi) = hit_bounds(hit);
                let already_covered = printed_ranges
                    .get(hit.path.as_str())
                    .is_some_and(|rs| rs.iter().any(|&(lo, hi)| lo <= h_lo && h_hi <= hi));
                if already_covered {
                    continue;
                }
                // Anti-peso-morto: do not emit a 2nd code block for another chunk inside an
                // already-shown partial >150L symbol; record the extra match lines in the 1st header.
                let dup_block_idx = partial_sliced_blocks
                    .iter()
                    .find(|&&(p, sym_lo, sym_hi, _)| {
                        p == hit.path.as_str() && sym_lo <= h_lo && h_hi <= sym_hi
                    })
                    .map(|&(_, _, _, idx)| idx)
                    .or_else(|| {
                        let r = root?;
                        let syms = outline_cache.get(r, &hit.path)?;
                        let sym = most_specific_enclosing_symbol(syms, h_lo, h_hi)?;
                        partial_sliced_blocks
                            .iter()
                            .find(|&&(p, sym_lo, sym_hi, _)| {
                                p == hit.path.as_str()
                                    && sym_lo == sym.start_line
                                    && sym_hi == sym.end_line
                            })
                            .map(|&(_, _, _, idx)| idx)
                    });
                if let Some(idx) = dup_block_idx {
                    blocks[idx].extra_ranges.push((h_lo, h_hi));
                    continue;
                }
                if shown < cfg.code_files {
                    if let Some((start, end, mut header, body, size)) = try_render_code_hit(
                        root,
                        hit,
                        &stems,
                        shown,
                        used,
                        effective_tail_excerpt_lines(cfg, shown, used),
                        false,
                    ) {
                        let block_idx = blocks.len();
                        if let Some(partial) = find_partial_symbol_for_block(
                            root,
                            &mut outline_cache,
                            &hit.path,
                            start,
                            end,
                        ) {
                            header.push_str(&partial.format_annotation(start, end));
                            if partial.total_lines() > TOP_FULL_EXCERPT_LINES {
                                partial_sliced_blocks.push((
                                    hit.path.as_str(),
                                    partial.sym_start,
                                    partial.sym_end,
                                    block_idx,
                                ));
                            }
                        }
                        blocks.push(RenderedBlock {
                            header,
                            body,
                            extra_ranges: Vec::new(),
                        });
                        if !shown_file_order.contains(&hit.path.as_str()) {
                            shown_file_order.push(hit.path.as_str());
                        }
                        printed_ranges
                            .entry(hit.path.as_str())
                            .or_default()
                            .push((start, end));
                        shown += 1;
                        used += size;
                        continue;
                    }
                }
                if listed_count < LISTED_FILES {
                    let _ = writeln!(listed, "{}", one_line(hit));
                    listed_count += 1;
                }
            }
            PlannedEntry::Fused { primary, secondary } => {
                if shown < cfg.code_files {
                    let v0_rendered = try_render_code_hit(
                        root,
                        primary,
                        &stems,
                        shown,
                        used,
                        effective_tail_excerpt_lines(cfg, shown, used),
                        false,
                    );
                    let v0_window = v0_rendered.as_ref().map(|&(s, e, _, _, _)| (s, e));
                    let (fused, pre_omitted) =
                        fuse_adjacent_hits(root, primary, secondary, v0_window);
                    let fused_rendered = try_render_code_hit(
                        root,
                        &fused,
                        &stems,
                        shown,
                        used,
                        FUSED_EXCERPT_LINES,
                        true,
                    )
                    .map(|(s, e, hdr, mut body, sz)| {
                        if pre_omitted > 0 && !body.contains("omitted") {
                            let note = format_omitted_note(
                                pre_omitted,
                                false,
                                &fused.path,
                                e + 1,
                                e + pre_omitted,
                            );
                            let trimmed = body.trim_end_matches('\n');
                            body = format!("{trimmed}\n{note}\n");
                        }
                        (s, e, hdr, body, sz)
                    });
                    let rendered = match (fused_rendered, v0_rendered) {
                        (Some(f), Some(v0)) if f.0 <= v0.0 && f.1 >= v0.1 => Some(f),
                        (_, Some(v0)) => Some(v0),
                        (Some(f), None) => Some(f),
                        (None, None) => None,
                    };
                    if let Some((start, end, mut header, body, size)) = rendered {
                        let block_idx = blocks.len();
                        if let Some(partial) = find_partial_symbol_for_block(
                            root,
                            &mut outline_cache,
                            &primary.path,
                            start,
                            end,
                        ) {
                            header.push_str(&partial.format_annotation(start, end));
                            if partial.total_lines() > TOP_FULL_EXCERPT_LINES {
                                partial_sliced_blocks.push((
                                    primary.path.as_str(),
                                    partial.sym_start,
                                    partial.sym_end,
                                    block_idx,
                                ));
                            }
                        }
                        blocks.push(RenderedBlock {
                            header,
                            body,
                            extra_ranges: Vec::new(),
                        });
                        if !shown_file_order.contains(&primary.path.as_str()) {
                            shown_file_order.push(primary.path.as_str());
                        }
                        printed_ranges
                            .entry(primary.path.as_str())
                            .or_default()
                            .push((start, end));
                        shown += 1;
                        used += size;
                        continue;
                    }
                }
                if listed_count < LISTED_FILES {
                    let _ = writeln!(listed, "{}", one_line(primary));
                    listed_count += 1;
                }
            }
        }
    }

    for hit in plan.overflow {
        if let Some(header) = format_visual_hit_header(
            &hit.path,
            hit.start_line,
            hit.symbol.as_deref(),
            hit.signature.as_deref(),
            hit.kind.as_deref(),
            hit.score,
            hit.match_pct,
        ) {
            if listed_count < LISTED_FILES {
                let _ = writeln!(listed, "{header}");
                listed_count += 1;
            }
            continue;
        }
        if shown < cfg.code_files {
            if let Some((start, end, mut header, body, size)) = try_render_code_hit(
                root,
                hit,
                &stems,
                shown,
                used,
                effective_tail_excerpt_lines(cfg, shown, used),
                false,
            ) {
                let block_idx = blocks.len();
                if let Some(partial) =
                    find_partial_symbol_for_block(root, &mut outline_cache, &hit.path, start, end)
                {
                    header.push_str(&partial.format_annotation(start, end));
                    if partial.total_lines() > TOP_FULL_EXCERPT_LINES {
                        partial_sliced_blocks.push((
                            hit.path.as_str(),
                            partial.sym_start,
                            partial.sym_end,
                            block_idx,
                        ));
                    }
                }
                blocks.push(RenderedBlock {
                    header,
                    body,
                    extra_ranges: Vec::new(),
                });
                if !shown_file_order.contains(&hit.path.as_str()) {
                    shown_file_order.push(hit.path.as_str());
                }
                printed_ranges
                    .entry(hit.path.as_str())
                    .or_default()
                    .push((start, end));
                shown += 1;
                used += size;
                continue;
            }
        }
        if listed_count < LISTED_FILES {
            let _ = writeln!(listed, "{}", one_line(hit));
            listed_count += 1;
        } else {
            break;
        }
    }

    let mut code = String::new();
    for block in blocks {
        code.push_str(&block.into_string());
    }
    if !listed.is_empty() {
        let _ = writeln!(code, "# More candidates, code not shown\n{listed}");
    }
    if let Some(r) = root {
        let others = format_other_functions_section(
            r,
            &shown_file_order,
            &printed_ranges,
            &mut outline_cache,
        );
        if !others.is_empty() {
            let _ = writeln!(code, "{others}");
        }
    }
    let _ = writeln!(code, "{CHECK_NOTE}");
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(path: &str, start_line: usize, content: &str) -> SearchHit {
        SearchHit {
            path: path.into(),
            start_line,
            end_line: start_line + content.lines().count().max(1) - 1,
            symbol: None,
            kind: None,
            signature: None,
            score: 0.1,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(content.into()),
        }
    }

    fn asked(text: &str, searches: Vec<Vec<SearchHit>>) -> DescriptionHits {
        DescriptionHits {
            text: text.into(),
            searches,
            reranked: false,
        }
    }

    fn asked_reranked(text: &str, searches: Vec<Vec<SearchHit>>) -> DescriptionHits {
        DescriptionHits {
            text: text.into(),
            searches,
            reranked: true,
        }
    }

    fn paths<'a>(hits: &[&'a SearchHit]) -> Vec<&'a str> {
        hits.iter().map(|h| h.path.as_str()).collect()
    }

    #[test]
    fn one_hit_per_file_and_agreement_between_searches_wins() {
        let a = || hit("src/a.rs", 1, "fn a() {}");
        let b = || hit("src/b.rs", 1, "fn b() {}");
        let found = [asked(
            "x",
            vec![
                vec![a(), b(), hit("src/a.rs", 80, "fn a2() {}")],
                vec![b(), hit("src/c.rs", 1, "fn c() {}")],
            ],
        )];
        // Rollback override (1 chunk/file): strictly one hit per file.
        let v0 = merge_hits_with_config(
            &found,
            BriefMergeConfig {
                max_chunks_per_file: 1,
                keep_top1_anchor: false,
                ..BriefMergeConfig::default()
            },
        );
        assert_eq!(paths(&v0), ["src/b.rs", "src/a.rs", "src/c.rs"]);
        assert_eq!(v0[1].start_line, 1);

        // Default V1 (2 chunks/file): competitive 2nd chunk in a.rs is included as well.
        let v1 = merge_hits_with_config(&found, BriefMergeConfig::default());
        assert_eq!(paths(&v1), ["src/b.rs", "src/a.rs", "src/a.rs", "src/c.rs"]);
        assert_eq!(v1[1].start_line, 1);
        assert_eq!(v1[2].start_line, 80);
    }

    #[test]
    fn docs_data_and_tests_rank_below_code_of_a_close_rank() {
        let found = [asked(
            "x",
            vec![vec![
                hit("docs/guide.md", 1, "# guide"),
                hit("i18n/messages.properties", 1, "a=b"),
                hit("tests/a_test.rs", 1, "fn t() {}"),
                hit("src/a.rs", 1, "fn a() {}"),
            ]],
        )];
        assert_eq!(
            paths(&merge_hits(&found)),
            [
                "src/a.rs",
                "tests/a_test.rs",
                "docs/guide.md",
                "i18n/messages.properties"
            ]
        );

        let extra = [asked(
            "x",
            vec![vec![
                hit("LICENSE", 1, "MIT License"),
                hit("MANIFEST.in", 1, "include README.md"),
                hit("pyproject.toml", 1, "[project]"),
                hit("setup.cfg", 1, "[flake8]"),
                hit("pytest.ini", 1, "[pytest]"),
                hit("src/core.py", 1, "def run(): pass"),
            ]],
        )];
        let ordered = paths(&merge_hits(&extra));
        assert_eq!(ordered[0], "src/core.py");
        assert!((path_penalty("pyproject.toml") - 1.6).abs() < 1e-6);
        assert!((path_penalty("setup.cfg") - 1.6).abs() < 1e-6);
        assert!((path_penalty("pytest.ini") - 1.6).abs() < 1e-6);
        assert!((path_penalty("LICENSE") - 2.5).abs() < 1e-6);
        assert!((path_penalty("MANIFEST.in") - 2.5).abs() < 1e-6);
        assert!((path_penalty("Dockerfile") - 1.0).abs() < 1e-6);
        assert!((path_penalty("Makefile") - 1.0).abs() < 1e-6);
    }

    #[test]
    fn every_description_keeps_its_best_files_in_front() {
        let many: Vec<_> = (0..8)
            .map(|i| hit(&format!("src/first{i}.rs"), 1, "fn f() {}"))
            .collect();
        let found = [
            asked("first", vec![many.clone(), many]),
            asked(
                "second",
                vec![vec![
                    hit("src/second0.rs", 1, "fn s() {}"),
                    hit("src/second1.rs", 1, "fn s() {}"),
                ]],
            ),
        ];
        let merged = merge_hits(&found);
        let front: HashSet<_> = paths(&merged).into_iter().take(4).collect();
        for path in [
            "src/first0.rs",
            "src/first1.rs",
            "src/second0.rs",
            "src/second1.rs",
        ] {
            assert!(front.contains(path), "{path} missing from {front:?}");
        }
    }

    #[test]
    fn long_hits_show_the_lines_about_the_question_with_their_numbers() {
        let mut lines = vec!["import x;".to_string(), String::new()];
        lines.extend((0..120).map(|i| format!("    step({i});")));
        lines[90] = "    retry_request(answered);".into();
        let found = hit("src/a.rs", 10, &lines.join("\n"));
        let stems = word_stems(&[asked("where are requests retried", vec![])]);
        let (start, end, text) = excerpt(&found, &stems, EXCERPT_LINES).unwrap();
        assert_eq!(end - start + 1, EXCERPT_LINES);
        assert!(
            text.contains("100 |     retry_request(answered);"),
            "{text}"
        );
        assert!(!text.contains("import x"));
    }

    #[test]
    fn output_lists_files_past_the_code_and_respects_the_limits() {
        let found: Vec<_> = (0..30)
            .map(|i| {
                hit(
                    &format!("src/f{i:02}.rs"),
                    1,
                    &format!("pub fn f{i}() {{\n}}"),
                )
            })
            .collect();
        let out = render_brief(&[asked("x", vec![found])]);
        assert_eq!(out.matches(") (90.0%)\n").count(), CODE_FILES);
        assert!(out.contains("./src/f00.rs:1-2 (2L) (90.0%)\n1 | pub fn f0() {"));
        assert!(!out.contains("```"));
        assert!(
            out.contains("# More candidates, code not shown\n./src/f05.rs:1-2 (2L)  pub fn f5() {")
        );
        assert_eq!(out.matches(".rs:").count(), CODE_FILES + LISTED_FILES);
        assert!(out.trim_end().ends_with(CHECK_NOTE));

        let wide = vec!["é".repeat(500); EXCERPT_LINES].join("\n");
        let wide: Vec<_> = (0..5)
            .map(|i| hit(&format!("src/w{i}.rs"), 1, &wide))
            .collect();
        let out = render_brief(&[asked("x", vec![wide])]);
        let code_section = out
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        // Block 0 fits fully (~10k chars); block 1 is end-truncated instead of dropped to listed-only.
        assert!(code_section.matches(") (90.0%)\n").count() >= 2, "{out}");
        assert!(code_section.contains("omitted — budget)"), "{out}");
        assert!(code_section.matches('é').count() <= MAX_CODE_CHARS);
    }

    #[test]
    fn media_is_listed_and_no_hits_point_to_exact_search() {
        let mut image = hit("assets/flow.png", 1, "");
        image.kind = Some("visual:image".into());
        image.signature = Some("800x600".into());
        image.content = None;
        let out = render_brief(&[asked("x", vec![vec![image]])]);
        assert!(out.contains("./assets/flow.png [visual 800x600] (90.0%)"));
        assert!(!out.contains("```"));
        assert!(render_brief(&[asked("x", vec![vec![]])]).contains("smgrep -r"));
    }

    #[test]
    fn compute_min_window_handles_all_clamp_edges() {
        // Middle: forward-biased (need=55 => up=13, down=42)
        assert_eq!(compute_min_window(50, 59, 200, 65), (37, 101));
        // Clamped at top: overflow shifted downward
        assert_eq!(compute_min_window(1, 10, 200, 65), (1, 65));
        assert_eq!(compute_min_window(5, 14, 200, 65), (1, 65));
        // Clamped at bottom: overflow shifted upward
        assert_eq!(compute_min_window(195, 200, 200, 65), (136, 200));
        assert_eq!(compute_min_window(185, 194, 200, 65), (136, 200));
        // File shorter than target window
        assert_eq!(compute_min_window(10, 20, 40, 65), (1, 40));
        // Already >= min_lines: unchanged
        assert_eq!(compute_min_window(10, 80, 200, 65), (10, 80));
        // Zero start line and empty file
        assert_eq!(compute_min_window(0, 0, 200, 65), (1, 65));
        assert_eq!(compute_min_window(0, 0, 0, 65), (1, 1));
    }

    #[test]
    fn render_brief_with_root_expands_only_top_two_and_marks_anchor() {
        let dir = std::env::temp_dir().join(format!("smgrep-brief-mw65-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let make_src = |tag: &str| {
            (1..=120)
                .map(|i| format!("let {tag}_{i} = {i};"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        std::fs::write(dir.join("a.rs"), make_src("a")).unwrap();
        std::fs::write(dir.join("b.rs"), make_src("b")).unwrap();
        std::fs::write(dir.join("c.rs"), make_src("c")).unwrap();

        let make_hit = |name: &str, lo: usize, hi: usize| SearchHit {
            path: name.into(),
            start_line: lo,
            end_line: hi,
            symbol: None,
            kind: None,
            signature: None,
            score: 0.1,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(
                (lo..=hi)
                    .map(|i| format!("let x_{i} = {i};"))
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
        };
        let out = render_brief_with_root(
            &dir,
            &[asked(
                "x",
                vec![vec![
                    make_hit("a.rs", 1, 10),
                    make_hit("b.rs", 115, 120),
                    make_hit("c.rs", 10, 19),
                ]],
            )],
        );
        assert!(
            out.contains("./a.rs:1-65 (65L) (90.0%) [anchor 1-10]"),
            "{out}"
        );
        assert!(
            out.contains("./b.rs:56-120 (65L) (90.0%) [anchor 115-120]"),
            "{out}"
        );
        assert!(out.contains("./c.rs:10-19 (10L) (90.0%)\n"), "{out}");
        assert!(!out.contains("[anchor 10-19]"), "{out}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn env_flag_parsers_clamp_and_default_cleanly() {
        assert_eq!(BriefMergeConfig::default().max_chunks_per_file, 2);
        assert!(!BriefMergeConfig::default().keep_top1_anchor);

        assert_eq!(parse_max_chunks_per_file(None), 2);
        assert_eq!(parse_max_chunks_per_file(Some("")), 2);
        assert_eq!(parse_max_chunks_per_file(Some("invalid")), 2);
        assert_eq!(parse_max_chunks_per_file(Some("0")), 1);
        assert_eq!(parse_max_chunks_per_file(Some("1")), 1);
        assert_eq!(parse_max_chunks_per_file(Some("2")), 2);
        assert_eq!(parse_max_chunks_per_file(Some("7")), 2);

        assert!(!parse_keep_top1_anchor(None));
        assert!(!parse_keep_top1_anchor(Some("0")));
        assert!(!parse_keep_top1_anchor(Some("false")));
        assert!(parse_keep_top1_anchor(Some("1")));
        assert!(parse_keep_top1_anchor(Some("true")));
        assert!(parse_keep_top1_anchor(Some("TRUE")));
    }

    #[test]
    fn q18_q32_sem_top1_anchor_is_dropped_in_default_and_kept_with_flags() {
        let chunk_a = hit(
            "whisper/model.py",
            62,
            "def sinusoids(length, channels):\n    pass",
        );
        let chunk_b = hit("whisper/model.py", 183, "class AudioEncoder:\n    pass");
        let other1 = hit("whisper/decoding.py", 10, "def decode():\n    pass");
        let other2 = hit("whisper/audio.py", 10, "def load_audio():\n    pass");
        let other3 = hit("whisper/timing.py", 10, "def dtw():\n    pass");
        let other4 = hit("whisper/transcribe.py", 10, "def transcribe():\n    pass");

        // Case q18/q32: chunk A is #1 in sem and absent in hybrid;
        // chunk B (same file) is #2 in sem and #1 in hybrid -> B wins combined RRF.
        let found = [asked(
            "sinusoidal positional embeddings",
            vec![
                vec![
                    chunk_a.clone(),
                    chunk_b.clone(),
                    other1.clone(),
                    other2.clone(),
                    other3.clone(),
                ],
                vec![chunk_b.clone(), other1.clone(), other4.clone()],
            ],
        )];

        // Rollback override (1 / 0): only chunk B appears, chunk A is dropped.
        let v0_cfg = BriefMergeConfig {
            max_chunks_per_file: 1,
            keep_top1_anchor: false,
            ..BriefMergeConfig::default()
        };
        let v0_merged = merge_hits_with_config(&found, v0_cfg);
        assert_eq!(
            v0_merged
                .iter()
                .filter(|h| h.path == "whisper/model.py")
                .map(|h| h.start_line)
                .collect::<Vec<_>>(),
            vec![183]
        );
        let v0_out = render_brief_inner(None, &found, v0_cfg);
        assert!(v0_out.contains("183 | class AudioEncoder:"), "{v0_out}");
        assert!(!v0_out.contains("62 | def sinusoids"), "{v0_out}");

        // Default V1 (2 / 0): both B and A appear.
        let v1_cfg = BriefMergeConfig::default();
        assert_eq!(v1_cfg.max_chunks_per_file, 2);
        assert!(!v1_cfg.keep_top1_anchor);
        let v1_out = render_brief_inner(None, &found, v1_cfg);
        assert!(v1_out.contains("183 | class AudioEncoder:"), "{v1_out}");
        assert!(v1_out.contains("62 | def sinusoids"), "{v1_out}");

        // Isolated KEEP_TOP1_ANCHOR (1 / 1): A is preserved even with max_chunks_per_file=1.
        let anchor_only_cfg = BriefMergeConfig {
            max_chunks_per_file: 1,
            keep_top1_anchor: true,
            ..BriefMergeConfig::default()
        };
        let anchor_out = render_brief_inner(None, &found, anchor_only_cfg);
        assert!(
            anchor_out.contains("183 | class AudioEncoder:"),
            "{anchor_out}"
        );
        assert!(anchor_out.contains("62 | def sinusoids"), "{anchor_out}");

        // V2 (2 / 1): both B and A appear.
        let v2_cfg = BriefMergeConfig {
            max_chunks_per_file: 2,
            keep_top1_anchor: true,
            ..BriefMergeConfig::default()
        };
        let v2_out = render_brief_inner(None, &found, v2_cfg);
        assert!(v2_out.contains("183 | class AudioEncoder:"), "{v2_out}");
        assert!(v2_out.contains("62 | def sinusoids"), "{v2_out}");

        // Hybrid #1 anchor case (q16/q57): hybrid #1 alone (0.125) loses RRF rank to sem #1..#5
        // (0.200..0.133), so V1 drops it while V2 preserves it via top-1 anchor reservation.
        let hyb_anchor = hit("whisper/model.py", 331, "def currency_rule():\n    pass");
        let found_hyb = [asked(
            "currency numbers",
            vec![
                vec![
                    chunk_b.clone(),
                    other1.clone(),
                    other2.clone(),
                    other3.clone(),
                    other4.clone(),
                ],
                vec![hyb_anchor.clone(), chunk_b.clone()],
            ],
        )];
        let v1_hyb = render_brief_inner(None, &found_hyb, v1_cfg);
        assert!(
            !v1_hyb.contains("331 | def currency_rule"),
            "V1 should not evict 5 higher-RRF files for 0.125 hybrid-only chunk:\n{v1_hyb}"
        );
        let v2_hyb = render_brief_inner(None, &found_hyb, v2_cfg);
        assert!(
            v2_hyb.contains("331 | def currency_rule"),
            "V2 must preserve displaced hybrid #1 anchor:\n{v2_hyb}"
        );
    }

    #[test]
    fn adjacent_chunks_within_15_lines_fuse_without_spending_second_slot() {
        let dir = std::env::temp_dir().join(format!("smgrep-brief-fuse-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let make_src = |tag: &str| {
            (1..=120)
                .map(|i| format!("let {tag}_{i} = {i};"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        for name in ["a.rs", "b.rs", "c.rs", "d.rs", "e.rs"] {
            std::fs::write(dir.join(name), make_src(&name[..1])).unwrap();
        }
        let make_hit = |name: &str, lo: usize, hi: usize| SearchHit {
            path: name.into(),
            start_line: lo,
            end_line: hi,
            symbol: None,
            kind: None,
            signature: None,
            score: 0.1,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(
                (lo..=hi)
                    .map(|i| format!("let {}_{i} = {i};", &name[..1]))
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
        };

        // Gap between 10..=20 and 36..=45 is exactly 15 lines (lines 21..=35).
        assert_eq!(
            chunk_gap(&make_hit("a.rs", 10, 20), &make_hit("a.rs", 36, 45)),
            15
        );
        // Gap between 10..=20 and 37..=45 is 16 lines -> must NOT fuse.
        assert_eq!(
            chunk_gap(&make_hit("a.rs", 10, 20), &make_hit("a.rs", 37, 45)),
            16
        );

        let v1_cfg = BriefMergeConfig {
            max_chunks_per_file: 2,
            keep_top1_anchor: false,
            ..BriefMergeConfig::default()
        };

        // Adjacent (gap=15): fuses into ONE continuous block including real gap line 28 from disk,
        // and consumes only 1 slot so all 5 distinct files are printed as code blocks.
        let found_adj = [asked(
            "x",
            vec![vec![
                make_hit("a.rs", 10, 20),
                make_hit("a.rs", 36, 45),
                make_hit("b.rs", 1, 10),
                make_hit("c.rs", 1, 10),
                make_hit("d.rs", 1, 10),
                make_hit("e.rs", 1, 10),
            ]],
        )];
        let out_adj = render_brief_inner(Some(&dir), &found_adj, v1_cfg);
        let code_section = out_adj
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        assert_eq!(
            code_section.matches("./a.rs:").count(),
            1,
            "adjacent chunks must fuse into 1 block:\n{code_section}"
        );
        assert!(
            code_section.contains("28 | let a_28 = 28;"),
            "fused block must read continuous gap lines from root:\n{code_section}"
        );
        assert!(
            code_section.contains("45 | let a_45 = 45;"),
            "fused block must cover secondary chunk:\n{code_section}"
        );
        for f in ["./a.rs:", "./b.rs:", "./c.rs:", "./d.rs:", "./e.rs:"] {
            assert!(
                code_section.contains(f),
                "fusing must not consume a 2nd slot; missing {f}:\n{code_section}"
            );
        }

        // Non-adjacent (gap=16): stays 2 separate blocks, consuming 2 slots (4 distinct files).
        let found_disjoint = [asked(
            "x",
            vec![vec![
                make_hit("a.rs", 10, 20),
                make_hit("a.rs", 37, 45),
                make_hit("b.rs", 1, 10),
                make_hit("c.rs", 1, 10),
                make_hit("d.rs", 1, 10),
                make_hit("e.rs", 1, 10),
            ]],
        )];
        let out_disjoint = render_brief_inner(None, &found_disjoint, v1_cfg);
        let code_disjoint = out_disjoint
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        assert_eq!(
            code_disjoint.matches("./a.rs:").count(),
            2,
            "gap=16 chunks should remain 2 blocks:\n{code_disjoint}"
        );
        assert!(!code_disjoint.contains("./e.rs:"), "{code_disjoint}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn two_per_file_and_fused_blocks_respect_max_code_chars_budget() {
        let v2_cfg = BriefMergeConfig {
            max_chunks_per_file: 2,
            keep_top1_anchor: true,
            ..BriefMergeConfig::default()
        };
        let wide_block = vec!["é".repeat(500); EXCERPT_LINES].join("\n");
        let found = [asked(
            "x",
            vec![vec![
                hit("src/w0.rs", 1, &wide_block),
                hit("src/w0.rs", 200, &wide_block),
                hit("src/w1.rs", 1, &wide_block),
                hit("src/w1.rs", 200, &wide_block),
                hit("src/w2.rs", 1, &wide_block),
            ]],
        )];
        let out = render_brief_inner(None, &found, v2_cfg);
        let code_section = out
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        assert!(code_section.matches(") (90.0%)\n").count() >= 2, "{out}");
        assert!(code_section.contains("omitted — budget)"), "{out}");
        assert!(code_section.matches('é').count() <= MAX_CODE_CHARS);

        // Also test fused adjacent wide blocks: total printed code chars must stay <= MAX_CODE_CHARS.
        let half_wide = vec!["x".repeat(200); 48].join("\n");
        let found_fused = [asked(
            "x",
            vec![vec![
                hit("src/f0.rs", 1, &half_wide),
                hit("src/f0.rs", 55, &half_wide),
                hit("src/f1.rs", 1, &half_wide),
            ]],
        )];
        let out_fused = render_brief_inner(None, &found_fused, v2_cfg);
        let code_fused = out_fused
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        let rendered_code_chars: usize = code_fused
            .lines()
            .filter(|l| l.contains(" | "))
            .map(|l| l.chars().count() + 1)
            .sum();
        assert!(
            rendered_code_chars <= MAX_CODE_CHARS,
            "rendered_code_chars={rendered_code_chars} exceeded {MAX_CODE_CHARS}"
        );
    }

    #[test]
    fn two_per_file_preserves_minimum_file_diversity() {
        let v1_cfg = BriefMergeConfig {
            max_chunks_per_file: 2,
            keep_top1_anchor: false,
            ..BriefMergeConfig::default()
        };
        let found = [asked(
            "x",
            vec![vec![
                hit("src/a.rs", 1, "fn a1() {}"),
                hit("src/a.rs", 80, "fn a2() {}"),
                hit("src/a.rs", 160, "fn a3() {}"),
                hit("src/b.rs", 1, "fn b1() {}"),
                hit("src/b.rs", 80, "fn b2() {}"),
                hit("src/b.rs", 160, "fn b3() {}"),
                hit("src/c.rs", 1, "fn c1() {}"),
                hit("src/d.rs", 1, "fn d1() {}"),
            ]],
        )];
        let out = render_brief_inner(None, &found, v1_cfg);
        let code_section = out
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        assert_eq!(code_section.matches("./src/a.rs:").count(), 2);
        assert_eq!(code_section.matches("./src/b.rs:").count(), 2);
        assert_eq!(code_section.matches("./src/c.rs:").count(), 1);
        assert_eq!(code_section.matches(") (90.0%)\n").count(), CODE_FILES);
    }

    #[test]
    fn adjacent_downstream_merge_never_shrinks_v0_min_window() {
        let dir =
            std::env::temp_dir().join(format!("smgrep-brief-nonshrink-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = (1..=200)
            .map(|i| format!("let line_{i} = {i};"))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(dir.join("a.rs"), &src).unwrap();

        let make_hit = |lo: usize, hi: usize| SearchHit {
            path: "a.rs".into(),
            start_line: lo,
            end_line: hi,
            symbol: None,
            kind: None,
            signature: None,
            score: 0.1,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(
                (lo..=hi)
                    .map(|i| format!("let line_{i} = {i};"))
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
        };

        // Primary 83..=105 (23L) expands upward to 73..=137 under V0 minWin65.
        // Adjacent downstream chunk 108..=145 (gap=2) must NOT lose lines 73..=82 in V1.
        let found = [asked(
            "dtw alignment",
            vec![vec![make_hit(83, 105), make_hit(108, 145)]],
        )];
        let v0_out = render_brief_inner(
            Some(&dir),
            &found,
            BriefMergeConfig {
                max_chunks_per_file: 1,
                keep_top1_anchor: false,
                ..BriefMergeConfig::default()
            },
        );
        let v1_out = render_brief_inner(Some(&dir), &found, BriefMergeConfig::default());

        let parse_span = |out: &str| -> (usize, usize) {
            let hdr = out
                .lines()
                .find(|l| l.starts_with("./a.rs:"))
                .expect("a.rs header");
            let range = hdr
                .strip_prefix("./a.rs:")
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap();
            let (s, e) = range.split_once('-').unwrap();
            (s.parse().unwrap(), e.parse().unwrap())
        };

        let (v0_lo, v0_hi) = parse_span(&v0_out);
        let (v1_lo, v1_hi) = parse_span(&v1_out);
        assert_eq!((v0_lo, v0_hi), (73, 137), "{v0_out}");
        assert!(
            v1_lo <= v0_lo && v1_hi >= v0_hi,
            "V1 span ({v1_lo}-{v1_hi}) must be a superset of V0 span ({v0_lo}-{v0_hi}):\n{v1_out}"
        );
        assert_eq!((v1_lo, v1_hi), (73, 145), "{v1_out}");
        assert!(v1_out.contains("73 | let line_73 = 73;"), "{v1_out}");
        assert!(v1_out.contains("145 | let line_145 = 145;"), "{v1_out}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn top_two_blocks_show_full_chunk_up_to_150_lines_and_keep_doc_comments() {
        let make_doc_chunk = |n: usize| -> String {
            let mut lines = vec![
                "/// Doc comment explaining invariant.".to_string(),
                "#[inline]".to_string(),
                "pub fn sample() {".to_string(),
            ];
            for i in 4..n {
                lines.push(format!("    let step_{i} = {i};"));
            }
            lines.push("}".to_string());
            lines.join("\n")
        };

        // Verify 64, 65, 126, and 151 lines in top-2 slots (plus doc comment preservation).
        for (len, expect_start, expect_end, expect_omitted) in [
            (64, 1, 64, None),
            (65, 1, 65, None),
            (126, 1, 126, None),
            (
                151,
                1,
                150,
                Some("... (1 line omitted — continues at ./src/mod.rs:151)"),
            ),
        ] {
            let src = make_doc_chunk(len);
            let out = render_brief_inner(
                None,
                &[asked("step_120", vec![vec![hit("src/mod.rs", 1, &src)]])],
                BriefMergeConfig::default(),
            );
            assert!(
                out.contains(&format!("./src/mod.rs:{expect_start}-{expect_end}")),
                "len={len}:\n{out}"
            );
            assert!(
                out.contains("1 | /// Doc comment explaining invariant."),
                "len={len} lost doc comment:\n{out}"
            );
            assert!(
                out.contains("2 | #[inline]"),
                "len={len} lost attribute:\n{out}"
            );
            match expect_omitted {
                Some(note) => assert!(out.contains(note), "len={len} missing '{note}':\n{out}"),
                None => assert!(
                    !out.contains("omitted"),
                    "len={len} unexpectedly omitted:\n{out}"
                ),
            }
        }
    }

    #[test]
    fn budget_overflow_truncates_tail_with_omitted_note_and_never_drops_to_listed_only() {
        let make_wide = |lines: usize, fill: char| {
            (1..=lines)
                .map(|i| format!("let v_{i:03} = '{}';", fill.to_string().repeat(180)))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let found = [asked(
            "x",
            vec![vec![
                hit("src/first.rs", 1, &make_wide(60, 'a')),
                hit("src/second.rs", 1, &make_wide(60, 'b')),
                hit("src/third.rs", 1, &make_wide(10, 'c')),
            ]],
        )];
        let out = render_brief_inner(None, &found, BriefMergeConfig::default());
        let code_section = out
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        assert!(code_section.contains("./src/first.rs:1-60"), "{out}");
        assert!(
            code_section.contains("./src/second.rs:1-"),
            "second block must remain in code section, not listed-only:\n{out}"
        );
        assert!(
            code_section.contains("omitted — budget)"),
            "truncated block must indicate omitted lines:\n{out}"
        );
        assert!(
            !out.contains("# More candidates, code not shown\n./src/second.rs:"),
            "second block must not become listed-only:\n{out}"
        );
    }

    #[test]
    fn fused_top_block_keeps_preamble_respects_115_line_cap_and_handles_budget() {
        let dir =
            std::env::temp_dir().join(format!("smgrep-brief-fused-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut lines = vec![
            "/// Header doc comment for fused primary.".to_string(),
            "#[allow(dead_code)]".to_string(),
        ];
        for i in 3..=160 {
            lines.push(format!("let f_{i:03} = {i};"));
        }
        std::fs::write(dir.join("f.rs"), lines.join("\n")).unwrap();
        let mk = |lo: usize, hi: usize| SearchHit {
            path: "f.rs".into(),
            start_line: lo,
            end_line: hi,
            symbol: None,
            kind: None,
            signature: None,
            score: 0.1,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(lines[lo - 1..hi].join("\n")),
        };
        // Primary 1..=60 + adjacent secondary 66..=130 (gap=5) => merged 1..=130 (> FUSED_EXCERPT_LINES=115).
        let out = render_brief_inner(
            Some(&dir),
            &[asked("f_125", vec![vec![mk(1, 60), mk(66, 130)]])],
            BriefMergeConfig::default(),
        );
        assert!(out.contains("./f.rs:1-115 (115L)"), "{out}");
        assert!(
            out.contains("1 | /// Header doc comment for fused primary."),
            "{out}"
        );
        assert!(
            out.contains("... (15 lines omitted — continues at ./f.rs:116-130)"),
            "{out}"
        );

        // Budget overflow on fused block still truncates the tail with omitted marker.
        let wide_lines: Vec<String> = (1..=60)
            .map(|i| format!("/// line {i} {}", "z".repeat(180)))
            .collect();
        let wide_dir =
            std::env::temp_dir().join(format!("smgrep-brief-fused-bud-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&wide_dir);
        std::fs::create_dir_all(&wide_dir).unwrap();
        std::fs::write(wide_dir.join("w.rs"), wide_lines.join("\n")).unwrap();
        let mk_w = |lo: usize, hi: usize| SearchHit {
            path: "w.rs".into(),
            start_line: lo,
            end_line: hi,
            symbol: None,
            kind: None,
            signature: None,
            score: 0.1,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(wide_lines[lo - 1..hi].join("\n")),
        };
        let out_b = render_brief_inner(
            Some(&wide_dir),
            &[asked(
                "x",
                vec![vec![
                    mk_w(1, 45),
                    mk_w(48, 60),
                    hit("other.rs", 1, &wide_lines.join("\n")),
                ]],
            )],
            BriefMergeConfig::default(),
        );
        assert!(
            out_b.contains("omitted — budget) continues at ./other.rs:"),
            "{out_b}"
        );
        assert!(out_b.contains("1 | /// line 1 "), "{out_b}");

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&wide_dir);
    }

    #[test]
    fn other_functions_section_lists_unshown_capped_at_30_without_shrinking_code() {
        let dir =
            std::env::temp_dir().join(format!("smgrep-brief-other-fns-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut src = String::from("pub fn shown_fn() {\n");
        for i in 0..70 {
            src.push_str(&format!("    let x_{i} = {i};\n"));
        }
        src.push_str("}\n\n");
        for i in 1..=35 {
            src.push_str(&format!(
                "pub fn helper_{i:02}() {{\n    let v = {i};\n}}\n\n"
            ));
        }
        std::fs::write(dir.join("lib.rs"), &src).unwrap();

        let shown_body: String = src.lines().take(72).collect::<Vec<_>>().join("\n");
        let h = SearchHit {
            path: "lib.rs".into(),
            start_line: 1,
            end_line: 72,
            symbol: Some("shown_fn".into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(shown_body),
        };
        let out = render_brief_with_root(&dir, &[asked("shown_fn", vec![vec![h]])]);
        let _ = std::fs::remove_dir_all(&dir);

        assert!(out.contains("1 | pub fn shown_fn() {"), "{out}");
        assert!(
            out.contains("# Other functions in shown files\nlib.rs:\n"),
            "{out}"
        );
        assert!(!out.contains("  shown_fn  "), "{out}");
        assert!(out.contains("  helper_01  "), "{out}");
        assert!(out.contains("  helper_30  "), "{out}");
        assert!(!out.contains("  helper_31  "), "{out}");
        assert!(out.contains("  ... (5 more)"), "{out}");
        assert!(out.trim_end().ends_with(CHECK_NOTE), "{out}");
    }

    #[test]
    fn code_files_and_tail_excerpt_env_parsers_work() {
        assert_eq!(parse_code_files(None), CODE_FILES);
        assert_eq!(parse_code_files(Some("4")), 4);
        assert_eq!(parse_code_files(Some("0")), 1);
        assert_eq!(parse_code_files(Some("99")), CODE_FILES);

        assert_eq!(parse_tail_excerpt_lines(None), TAIL_EXCERPT_LINES);
        assert_eq!(parse_tail_excerpt_lines(Some("50")), 50);
        assert_eq!(parse_tail_excerpt_lines(Some("30")), 30);
        assert_eq!(parse_tail_excerpt_lines(Some("3")), 10);
        assert_eq!(
            parse_tail_excerpt_lines(Some("999")),
            TOP_FULL_EXCERPT_LINES
        );
    }

    fn make_1000_line_rs_file() -> (std::path::PathBuf, Vec<String>) {
        let dir = std::env::temp_dir().join(format!(
            "smgrep-brief-1000l-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut lines: Vec<String> = (1..120).map(|i| format!("// header line {i}")).collect();
        lines.push("pub fn giant_fn() {".to_string()); // line 120
        for i in 1..999 {
            lines.push(format!("    let step_{i} = {i};")); // lines 121..=1118
        }
        lines.push("}".to_string()); // line 1119
        assert_eq!(lines.len(), 1119);
        std::fs::write(dir.join("giant.rs"), lines.join("\n")).unwrap();
        (dir, lines)
    }

    fn hit_slice(path: &str, lines: &[String], lo: usize, hi: usize) -> SearchHit {
        SearchHit {
            path: path.into(),
            start_line: lo,
            end_line: hi,
            symbol: Some("giant_fn".into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(lines[lo - 1..hi].join("\n")),
        }
    }

    #[test]
    fn thousand_line_function_reports_same_ast_boundary_at_start_middle_and_end() {
        let (dir, lines) = make_1000_line_rs_file();
        for (lo, hi) in [(120, 219), (500, 599), (1020, 1119)] {
            let h = hit_slice("giant.rs", &lines, lo, hi);
            let out = render_brief_with_root(&dir, &[asked("giant_fn", vec![vec![h]])]);
            let expected =
                format!("[full symbol: giant_fn lines 120-1119 (1000L; shown {lo}-{hi})]");
            assert!(
                out.contains(&expected),
                "range {lo}-{hi} missing '{expected}':\n{out}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn complete_80_line_function_emits_no_truncation_warning() {
        let dir = std::env::temp_dir().join(format!(
            "smgrep-brief-80l-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut lines: Vec<String> = (1..10).map(|i| format!("// pad {i}")).collect();
        lines.push("pub fn complete_fn() {".to_string()); // line 10
        for i in 1..79 {
            lines.push(format!("    let v_{i} = {i};")); // lines 11..=88
        }
        lines.push("}".to_string()); // line 89
        assert_eq!(lines.len(), 89);
        std::fs::write(dir.join("ok.rs"), lines.join("\n")).unwrap();

        let h = SearchHit {
            path: "ok.rs".into(),
            start_line: 10,
            end_line: 89,
            symbol: Some("complete_fn".into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(lines[9..89].join("\n")),
        };
        let out = render_brief_with_root(&dir, &[asked("complete_fn", vec![vec![h]])]);
        let _ = std::fs::remove_dir_all(&dir);

        assert!(out.contains("./ok.rs:10-89 (80L)"), "{out}");
        assert!(
            !out.contains("full symbol:"),
            "complete 80L function must not emit truncation warning:\n{out}"
        );
    }

    #[test]
    fn short_method_inside_large_container_does_not_trigger_false_positive() {
        let dir = std::env::temp_dir().join(format!(
            "smgrep-brief-container-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut lines = vec!["pub struct Big;".to_string(), "impl Big {".to_string()];
        // Pad ~750 lines inside the impl container before the target 40-line method.
        for i in 0..75 {
            lines.push(format!("    pub fn filler_{i}() {{"));
            for j in 0..8 {
                lines.push(format!("        let _f = {j};"));
            }
            lines.push("    }".to_string());
        }
        let m_start = lines.len() + 1;
        lines.push("    pub fn target_method(&self) {".to_string());
        for j in 1..39 {
            lines.push(format!("        let _t_{j} = {j};"));
        }
        lines.push("    }".to_string());
        let m_end = lines.len();
        assert_eq!(m_end - m_start + 1, 40);
        lines.push("}".to_string());
        assert!(lines.len() >= 790);
        std::fs::write(dir.join("big.rs"), lines.join("\n")).unwrap();

        let h = SearchHit {
            path: "big.rs".into(),
            start_line: m_start,
            end_line: m_end,
            symbol: Some("target_method".into()),
            kind: Some("method".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(lines[m_start - 1..m_end].join("\n")),
        };
        let out = render_brief_with_root(&dir, &[asked("target_method", vec![vec![h]])]);
        let _ = std::fs::remove_dir_all(&dir);

        assert!(
            !out.contains("full symbol:"),
            "40L method inside large impl must not trigger container cut warning:\n{out}"
        );
    }

    #[test]
    fn two_hits_inside_same_1000_line_function_emit_only_one_code_block() {
        let (dir, lines) = make_1000_line_rs_file();
        let h1 = hit_slice("giant.rs", &lines, 120, 219);
        let h2 = hit_slice("giant.rs", &lines, 500, 599);
        let other = hit("other.rs", 1, "pub fn other() { let x = 1; }");
        std::fs::write(dir.join("other.rs"), "pub fn other() { let x = 1; }\n").unwrap();

        let out = render_brief_with_root(&dir, &[asked("giant_fn", vec![vec![h1, h2, other]])]);
        let _ = std::fs::remove_dir_all(&dir);

        let code_section = out
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        assert_eq!(
            code_section.matches("./giant.rs:").count(),
            1,
            "must emit only 1 code block for same >150L function:\n{code_section}"
        );
        assert!(
            code_section.contains("[match extra: 500-599]"),
            "must note extra match range in first block header:\n{code_section}"
        );
        assert!(
            code_section.contains("./other.rs:"),
            "other file must still be shown:\n{code_section}"
        );
    }

    #[test]
    fn thousand_line_function_top1_respects_max_code_chars_and_keeps_other_files() {
        let (dir, lines) = make_1000_line_rs_file();
        let h1 = hit_slice("giant.rs", &lines, 120, 269); // 150 lines
        let mut search = vec![h1];
        for idx in 2..=5 {
            let name = format!("f{idx}.rs");
            let body = format!("pub fn fn_{idx}() {{\n    let v = {idx};\n}}\n");
            std::fs::write(dir.join(&name), &body).unwrap();
            search.push(hit(&name, 1, body.trim_end()));
        }
        let out = render_brief_with_root(&dir, &[asked("giant_fn", vec![search])]);
        let _ = std::fs::remove_dir_all(&dir);

        let code_section = out
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        let rendered_code_chars: usize = code_section
            .lines()
            .filter(|l| l.contains(" | "))
            .map(|l| l.chars().count() + 1)
            .sum();
        assert!(
            rendered_code_chars <= MAX_CODE_CHARS,
            "rendered_code_chars={rendered_code_chars} exceeded MAX_CODE_CHARS={MAX_CODE_CHARS}"
        );
        for idx in 2..=5 {
            assert!(
                code_section.contains(&format!("./f{idx}.rs:")),
                "expected file f{idx}.rs to remain visible:\n{code_section}"
            );
        }
    }

    #[test]
    fn distinct_large_adjacent_symbols_do_not_fuse_and_render_separate_blocks() {
        let dir = std::env::temp_dir().join(format!(
            "smgrep-brief-distinct-large-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut lines: Vec<String> = Vec::with_capacity(213);
        lines.push("pub fn compute_invoice_ledger_totals() {".to_string()); // line 1
        for i in 2..=111 {
            lines.push(format!("    let ledger_step_{i} = {i};"));
        }
        lines.push("}".to_string()); // line 112
        lines.push(String::new()); // line 113 (gap = 1)
        lines.push("pub fn format_receipt_summary_rows() {".to_string()); // line 114
        for i in 115..=212 {
            lines.push(format!("    let receipt_step_{i} = {i};"));
        }
        lines.push("}".to_string()); // line 213
        assert_eq!(lines.len(), 213);
        std::fs::write(dir.join("pipeline.rs"), lines.join("\n")).unwrap();

        let mk = |sym: &str, lo: usize, hi: usize| SearchHit {
            path: "pipeline.rs".into(),
            start_line: lo,
            end_line: hi,
            symbol: Some(sym.into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(lines[lo - 1..hi].join("\n")),
        };

        let h_ledger = mk("compute_invoice_ledger_totals", 1, 112);
        let h_receipt = mk("format_receipt_summary_rows", 114, 213);
        assert_eq!(chunk_gap(&h_receipt, &h_ledger), 1);
        assert!(!can_fuse_adjacent(&h_receipt, &h_ledger));
        assert!(!can_fuse_adjacent(&h_ledger, &h_receipt));

        let found = [asked(
            "compute monthly ledger totals and format receipt rows",
            vec![vec![h_receipt, h_ledger]],
        )];
        let plan = select_brief_plan(&found, BriefMergeConfig::default());
        assert_eq!(plan.entries.len(), 2);
        assert!(
            plan.entries
                .iter()
                .all(|e| matches!(e, PlannedEntry::Single(_))),
            "distinct large adjacent symbols must stay separate Single entries"
        );

        let out = render_brief_with_root(&dir, &found);
        let _ = std::fs::remove_dir_all(&dir);

        let code_section = out
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        assert_eq!(
            code_section.matches("./pipeline.rs:").count(),
            2,
            "expected two separate blocks with own headers:\n{code_section}"
        );
        assert!(
            code_section.contains("./pipeline.rs:114-213 (100L)"),
            "{code_section}"
        );
        assert!(
            code_section.contains("./pipeline.rs:1-112 (112L)"),
            "{code_section}"
        );
        assert!(
            code_section.contains("1 | pub fn compute_invoice_ledger_totals() {"),
            "{code_section}"
        );
        assert!(
            code_section.contains("114 | pub fn format_receipt_summary_rows() {"),
            "{code_section}"
        );
    }

    #[test]
    fn distinct_short_adjacent_symbols_within_fused_cap_still_fuse() {
        let dir = std::env::temp_dir().join(format!(
            "smgrep-brief-distinct-short-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut lines: Vec<String> = Vec::with_capacity(60);
        lines.push("pub fn short_alpha() {".to_string()); // line 1
        for i in 2..=29 {
            lines.push(format!("    let alpha_{i} = {i};"));
        }
        lines.push("}".to_string()); // line 30
        lines.push(String::new()); // line 31 (gap = 1)
        lines.push("pub fn short_beta() {".to_string()); // line 32
        for i in 33..=59 {
            lines.push(format!("    let beta_{i} = {i};"));
        }
        lines.push("}".to_string()); // line 60
        assert_eq!(lines.len(), 60);
        std::fs::write(dir.join("short.rs"), lines.join("\n")).unwrap();

        let mk = |sym: &str, lo: usize, hi: usize| SearchHit {
            path: "short.rs".into(),
            start_line: lo,
            end_line: hi,
            symbol: Some(sym.into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(lines[lo - 1..hi].join("\n")),
        };

        let h_alpha = mk("short_alpha", 1, 30);
        let h_beta = mk("short_beta", 32, 60);
        assert_eq!(chunk_gap(&h_alpha, &h_beta), 1);
        assert!(can_fuse_adjacent(&h_alpha, &h_beta));

        let found = [asked("short alpha beta", vec![vec![h_alpha, h_beta]])];
        let plan = select_brief_plan(&found, BriefMergeConfig::default());
        assert_eq!(plan.entries.len(), 1);
        assert!(
            matches!(plan.entries[0], PlannedEntry::Fused { .. }),
            "distinct short adjacent symbols within FUSED_EXCERPT_LINES must fuse"
        );

        let out = render_brief_with_root(&dir, &found);
        let _ = std::fs::remove_dir_all(&dir);

        let code_section = out
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        assert_eq!(
            code_section.matches("./short.rs:").count(),
            1,
            "expected one fused block:\n{code_section}"
        );
        assert!(
            code_section.contains("1 | pub fn short_alpha() {"),
            "{code_section}"
        );
        assert!(
            code_section.contains("32 | pub fn short_beta() {"),
            "{code_section}"
        );
        assert!(code_section.contains("60 | }"), "{code_section}");
    }

    #[test]
    fn d3_reranked_sem_top1_is_not_overridden_by_unreranked_hybrid_top1() {
        let fn_target = hit(
            "src/redact.rs",
            10,
            "pub fn redact_secret_patch() {\n    // target\n}",
        );
        let rival_fn = hit(
            "src/rival.rs",
            10,
            "pub fn rival_handler() {\n    // rival\n}",
        );
        let sem = vec![fn_target.clone(), rival_fn.clone()];
        let mut hybrid = vec![rival_fn.clone()];
        for i in 0..=10 {
            hybrid.push(hit(
                &format!("src/other_{i}.rs"),
                1,
                &format!("pub fn other_{i}() {{}}"),
            ));
        }
        hybrid.push(fn_target.clone());

        let found = [asked_reranked(
            "how secret patches are redacted",
            vec![sem, hybrid],
        )];
        let merged = merge_hits(&found);
        assert_eq!(
            merged[0].path,
            "src/redact.rs",
            "reranked sem #1 must stay ahead of unreranked hybrid #1, got: {:?}",
            paths(&merged)
        );
    }

    #[test]
    fn d3_compact_struct_yields_to_executable_function_unless_type_queried() {
        let struct_body = (1..=15)
            .map(|i| format!("    field_{i}: String,"))
            .collect::<Vec<_>>()
            .join("\n");
        let struct_hit = SearchHit {
            path: "src/patch.rs".into(),
            start_line: 103,
            end_line: 117,
            symbol: Some("StagedRenameFile".into()),
            kind: Some("struct".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(struct_body),
        };
        let fn_body = (1..=60)
            .map(|i| format!("    let step_{i} = {i};"))
            .collect::<Vec<_>>()
            .join("\n");
        let fn_hit = SearchHit {
            path: "src/patch.rs".into(),
            start_line: 203,
            end_line: 262,
            symbol: Some("apply_edit".into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.85,
            match_pct: Some(85.0),
            snippet: None,
            content: Some(fn_body),
        };

        let behavioral = [asked(
            "how multi-file rename rolls back writes",
            vec![vec![struct_hit.clone(), fn_hit.clone()]],
        )];
        let merged_beh = merge_hits(&behavioral);
        let syms_beh: Vec<_> = merged_beh.iter().map(|h| h.symbol.as_deref()).collect();
        assert_eq!(
            syms_beh[0],
            Some("apply_edit"),
            "executable function should outrank compact struct on behavioral query, got: {syms_beh:?}"
        );
        assert_eq!(syms_beh[1], Some("StagedRenameFile"));

        let type_query = [asked(
            "StagedRenameFile struct fields",
            vec![vec![struct_hit, fn_hit]],
        )];
        let merged_type = merge_hits(&type_query);
        let syms_type: Vec<_> = merged_type.iter().map(|h| h.symbol.as_deref()).collect();
        assert_eq!(
            syms_type[0],
            Some("StagedRenameFile"),
            "compact struct should stay ahead when query asks for struct/type/symbol, got: {syms_type:?}"
        );
        assert_eq!(syms_type[1], Some("apply_edit"));
    }

    #[test]
    fn d4_tail_blocks_expand_with_headroom_and_stay_capped_when_tight() {
        let short_body = (1..=5)
            .map(|i| format!("let s_{i} = {i};"))
            .collect::<Vec<_>>()
            .join("\n");
        let long_body = (1..=85)
            .map(|i| format!("let tail_line_{i} = {i};"))
            .collect::<Vec<_>>()
            .join("\n");

        let found = [asked(
            "tail block headroom",
            vec![vec![
                hit("src/b1.rs", 1, &short_body),
                hit("src/b2.rs", 1, &short_body),
                hit("src/b3.rs", 1, &long_body),
            ]],
        )];
        let cfg = BriefMergeConfig::default();
        assert!(!cfg.tail_excerpt_explicit);
        let out = render_brief_inner(None, &found, cfg);
        assert!(
            out.contains("./src/b3.rs:1-85 (85L)"),
            "expected b3.rs to render all 85 lines when headroom is plentiful:\n{out}"
        );
        assert!(
            out.contains("85 | let tail_line_85 = 85;"),
            "expected line 85 of b3.rs to be rendered:\n{out}"
        );
        assert!(
            !out.contains("omitted"),
            "expected no omitted note for b3.rs when headroom is plentiful:\n{out}"
        );

        let tight_cap = effective_tail_excerpt_lines(cfg, 2, 12_500);
        assert!(
            tight_cap <= 35,
            "expected tight headroom cap <= 35, got {tight_cap}"
        );

        let explicit_cfg = BriefMergeConfig {
            tail_excerpt_explicit: true,
            tail_excerpt_lines: 30,
            ..BriefMergeConfig::default()
        };
        assert_eq!(effective_tail_excerpt_lines(explicit_cfg, 2, 200), 30);
    }

    #[test]
    fn p2_46_d6_keep_top1_anchor_preserves_adjacent_fusion_when_reserving_displaced_anchor() {
        let make_span_hit = |path: &str, sym: &str, kind: &str, lo: usize, hi: usize| SearchHit {
            path: path.into(),
            start_line: lo,
            end_line: hi,
            symbol: Some(sym.into()),
            kind: Some(kind.into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(
                (lo..=hi)
                    .map(|ln| format!("// {sym} line {ln}"))
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
        };

        let redact_patch = make_span_hit("src/git.rs", "redact_secret_patch", "function", 574, 648);
        let redact_creds = make_span_hit(
            "src/git.rs",
            "redact_inline_credentials",
            "function",
            538,
            572,
        );
        let git_output = make_span_hit("src/git.rs", "GitOutput", "struct", 13, 40);
        let rival1 = make_span_hit("src/rival1.rs", "rival_one", "function", 1, 30);
        let rival2 = make_span_hit("src/rival2.rs", "rival_two", "function", 1, 30);
        let rival3 = make_span_hit("src/rival3.rs", "rival_three", "function", 1, 30);

        let found = [asked(
            "how secret patches and inline credentials are redacted",
            vec![
                vec![
                    redact_patch.clone(),
                    redact_creds.clone(),
                    rival1.clone(),
                    rival2.clone(),
                    rival3.clone(),
                ],
                vec![
                    git_output.clone(),
                    rival1.clone(),
                    rival2.clone(),
                    rival3.clone(),
                    redact_patch.clone(),
                ],
            ],
        )];

        let cfg = BriefMergeConfig {
            keep_top1_anchor: true,
            ..BriefMergeConfig::default()
        };
        let plan = select_brief_plan(&found, cfg);

        let fused_git = plan.entries.iter().find_map(|entry| match entry {
            PlannedEntry::Fused { primary, secondary } if primary.path == "src/git.rs" => Some((
                primary.start_line.min(secondary.start_line),
                primary.end_line.max(secondary.end_line),
            )),
            _ => None,
        });
        assert_eq!(
            fused_git,
            Some((538, 648)),
            "expected PlannedEntry::Fused covering 538-648 on src/git.rs when keep_top1_anchor=true reserves displaced anchor"
        );

        let has_git_output = plan.entries.iter().any(|entry| match entry {
            PlannedEntry::Single(h) => {
                h.path == "src/git.rs" && h.symbol.as_deref() == Some("GitOutput")
            }
            _ => false,
        });
        assert!(
            has_git_output,
            "expected displaced top1 anchor GitOutput (13-40) to be preserved when slot budget allows"
        );
    }
}
