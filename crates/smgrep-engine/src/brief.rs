//! Default terminal output of `smgrep "<description>" ["<another part>" ...]`: the code of the best
//! files, then one line for each of the next, so an agent can answer without a second search.
//!
//! Pure functions over ranked hits: no model, index or daemon access here.

use crate::language::Language;
use crate::outline::extract_outline_from_str;
use smgrep_core::{
    format_search_hit_header, format_visual_hit_header, path_search_tier,
    resolve_workspace_path_checked, SearchHit, SearchMode, SearchOptions, SymbolOutline,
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
/// Public constant retained for API compatibility, `parse_tail_excerpt_lines` clamping, and the
/// `v0` primary-hit window bound for top fused blocks in `prepare_block`.
///
/// Whole-symbol and stitched `P2b` allocation is governed by `MAX_CODE_CHARS`; removing the
/// remaining `150L` bound on the fused `v0` window is deferred to a follow-up PR.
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
/// Upper bound for fusing two adjacent chunks of **distinct** symbols (anti-Frankenstein guard).
/// Same-symbol adjacent fusion is uncapped here and bounded only by `MAX_CODE_CHARS`.
const DISTINCT_SYMBOL_FUSE_MAX_LINES: usize = EXCERPT_LINES * 2 + ADJACENT_MERGE_MAX_GAP;
/// Small line gap below which stitched multi-window slices inside one symbol merge cleanly.
const STITCH_MERGE_GAP_LINES: usize = 5;
/// Minimum uncovered lines required to harvest an overlapping same-symbol slice (avoids 1-4L bleed).
const MIN_UNCOVERED_EXTRA_LINES: usize = 5;
/// Maximum disjoint extra slices harvested into an already-selected incomplete symbol block.
const MAX_HARVESTED_EXTRA_SLICES: usize = 2;
/// Maximum unshown non-container functions listed per shown file in `# Other functions in shown files`.
const MAX_OTHER_FUNCTIONS_PER_FILE: usize = 30;
/// Top ranked chunks inspected by optional `SMGREP_EXP_LEFTOVER_FILL`.
const LEFTOVER_FILL_TOP_K: usize = 5;
/// Maximum whole extra functions appended by optional `SMGREP_EXP_LEFTOVER_FILL`.
const LEFTOVER_FILL_MAX_EXTRAS: usize = 2;

const CHECK_NOTE: &str = "Check: ranking is a guess. For each part of the question, the code above must do it itself, \
not only call or mention it. If not, open the candidate that does, or search the name being called.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BriefMergeConfig {
    max_chunks_per_file: usize,
    keep_top1_anchor: bool,
    code_files: usize,
    tail_excerpt_lines: usize,
    tail_excerpt_explicit: bool,
    exp_leftover_fill: bool,
}

impl Default for BriefMergeConfig {
    fn default() -> Self {
        Self {
            max_chunks_per_file: 2,
            keep_top1_anchor: false,
            code_files: CODE_FILES,
            tail_excerpt_lines: TAIL_EXCERPT_LINES,
            tail_excerpt_explicit: false,
            exp_leftover_fill: false,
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
        let exp_leftover_fill = std::env::var("SMGREP_EXP_LEFTOVER_FILL").ok();
        Self {
            max_chunks_per_file: parse_max_chunks_per_file(max_chunks.as_deref()),
            keep_top1_anchor: parse_keep_top1_anchor(keep_anchor.as_deref()),
            code_files: parse_code_files(code_files.as_deref()),
            tail_excerpt_lines: parse_tail_excerpt_lines(tail_lines.as_deref()),
            tail_excerpt_explicit: tail_lines
                .as_deref()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .is_some(),
            exp_leftover_fill: parse_keep_top1_anchor(exp_leftover_fill.as_deref()),
        }
    }

    fn is_single_per_file(self) -> bool {
        self.max_chunks_per_file == 1 && !self.keep_top1_anchor
    }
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
        if merged_len > DISTINCT_SYMBOL_FUSE_MAX_LINES {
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

fn rank_scored_hits<'a>(scored: &ScoredHits<'a>) -> Vec<(HitKey<'a>, f32, &'a SearchHit)> {
    let mut ranked: Vec<(HitKey, f32, &SearchHit)> = scored
        .total
        .iter()
        .map(|(&key, &score)| (key, score, scored.hits[&key]))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.sort_by_key(|(key, _, _)| !scored.leads.contains(key.0));
    ranked
}

fn select_brief_plan(descriptions: &[DescriptionHits], cfg: BriefMergeConfig) -> BriefPlan<'_> {
    let scored = score_descriptions(descriptions);
    let ranked = rank_scored_hits(&scored);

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

        if file_has_disjoint_second.contains(path) {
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

/// Per-file line cache so each shown file is read from disk at most once per brief render.
#[derive(Default)]
struct FileLinesCache {
    entries: HashMap<String, Option<Vec<String>>>,
}

impl FileLinesCache {
    fn get(&mut self, root: &Path, rel: &str) -> Option<&[String]> {
        if !self.entries.contains_key(rel) {
            let parsed = resolve_workspace_path_checked(root, rel)
                .ok()
                .and_then(|abs| std::fs::read_to_string(abs).ok())
                .map(|s| s.lines().map(str::to_string).collect::<Vec<_>>());
            self.entries.insert(rel.to_string(), parsed);
        }
        self.entries.get(rel).and_then(Option::as_deref)
    }

    fn get_cached(&self, rel: &str) -> Option<&[String]> {
        self.entries.get(rel).and_then(Option::as_deref)
    }
}

/// Per-file Tree-sitter outline cache shared across pre-render symbol lookup, header annotation,
/// and `# Other functions in shown files` so each shown file is parsed at most once.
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

    fn get_with_lines(
        &mut self,
        root: &Path,
        rel: &str,
        lines_cache: &mut FileLinesCache,
    ) -> Option<&[SymbolOutline]> {
        if !self.entries.contains_key(rel) {
            let parsed = (|| {
                let lang = Language::from_path(Path::new(rel));
                if lang == Language::Markdown || lang == Language::Unknown {
                    return None;
                }
                let lines = lines_cache.get(root, rel)?;
                let text = lines.join("\n");
                extract_outline_from_str(lang, &text).ok()
            })();
            self.entries.insert(rel.to_string(), parsed);
        }
        self.entries.get(rel).and_then(|opt| opt.as_deref())
    }

    fn get_cached(&self, rel: &str) -> Option<&[SymbolOutline]> {
        self.entries.get(rel).and_then(Option::as_deref)
    }
}

/// Returns the most specific non-container AST symbol covering `start..=end`.
///
/// Filters out containers (`class`, `impl`, `mod`, `module`, `trait`, `namespace`) so a short
/// method inside a large container never produces a false truncation warning. Prefers the
/// smallest symbol that fully contains `start..=end`; otherwise falls back to the best
/// overlapping symbol when it covers more than half of the displayed block (e.g. a chunk
/// with leading doc comments attached before the symbol signature), or finally to a unique
/// boundary-truncated symbol with at least 10 lines and >= 25% overlap using pure AST geometry.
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
    let overlapping: Vec<(&SymbolOutline, usize)> = syms
        .iter()
        .filter(|s| !is_container_kind(&s.kind) && s.end_line >= s.start_line)
        .filter(|s| s.start_line <= end && s.end_line >= start)
        .map(|s| {
            let ov_lo = s.start_line.max(start);
            let ov_hi = s.end_line.min(end);
            let overlap = ov_hi.saturating_sub(ov_lo) + 1;
            (s, overlap)
        })
        .collect();

    if let Some((sym, _, _)) = overlapping
        .iter()
        .filter_map(|&(s, overlap)| {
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
    {
        return Some(sym);
    }

    // Step 3: pure AST geometry for misaligned boundary-sliced chunks (never `hit.symbol`).
    let max_overlap = overlapping.iter().map(|&(_, ov)| ov).max()?;
    let mut top = overlapping.iter().filter(|&&(_, ov)| ov == max_overlap);
    let &(best_sym, best_ov) = top.next()?;
    if top.next().is_some() {
        return None;
    }
    let is_truncated = best_sym.start_line < start || best_sym.end_line > end;
    if is_truncated && best_ov >= 10 && best_ov * 4 >= block_len {
        Some(best_sym)
    } else {
        None
    }
}

#[derive(Debug, Clone)]
struct PartialSymbolInfo {
    name: String,
    kind: String,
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

    fn format_annotation_windows(&self, windows: &[(usize, usize)]) -> String {
        if windows.len() <= 1 {
            let (s, e) = windows
                .first()
                .copied()
                .unwrap_or((self.sym_start, self.sym_end));
            return self.format_annotation(s, e);
        }
        let shown = windows
            .iter()
            .map(|&(s, e)| format!("{s}-{e}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            " [full symbol: {} lines {}-{} ({}L; shown {shown})]",
            self.name,
            self.sym_start,
            self.sym_end,
            self.total_lines()
        )
    }

    fn is_fully_covered_by(&self, windows: &[(usize, usize)]) -> bool {
        let mut cur = self.sym_start;
        for &(lo, hi) in windows {
            if hi < cur {
                continue;
            }
            if lo > cur {
                return false;
            }
            cur = hi.saturating_add(1);
            if cur > self.sym_end {
                return true;
            }
        }
        cur > self.sym_end
    }
}

fn find_enclosing_symbol(
    root: Option<&Path>,
    cache: &mut OutlineCache,
    lines_cache: &mut FileLinesCache,
    path: &str,
    start: usize,
    end: usize,
) -> Option<PartialSymbolInfo> {
    let r = root?;
    let syms = cache.get_with_lines(r, path, lines_cache)?;
    let sym = most_specific_enclosing_symbol(syms, start, end)?;
    if sym.name.trim().is_empty() {
        return None;
    }
    Some(PartialSymbolInfo {
        name: sym.name.clone(),
        kind: sym.kind.clone(),
        sym_start: sym.start_line,
        sym_end: sym.end_line,
    })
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
/// of `v0_window` without applying an artificial line cap.
fn fuse_adjacent_hits(
    root: Option<&Path>,
    primary: &SearchHit,
    secondary: &SearchHit,
    v0_window: Option<(usize, usize)>,
) -> SearchHit {
    let (p_lo, p_hi) = hit_bounds(primary);
    let (s_lo, s_hi) = hit_bounds(secondary);
    let mut merged_lo = p_lo.min(s_lo);
    let mut merged_hi = p_hi.max(s_hi);

    if let Some((v0_lo, v0_hi)) = v0_window {
        merged_lo = merged_lo.min(v0_lo);
        merged_hi = merged_hi.max(v0_hi);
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
                    return fused;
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
        return fused;
    };
    let first_lo = first.start_line.max(1);
    let second_lo = second.start_line.max(1);
    let first_lines: Vec<&str> = first_src.lines().collect();
    let second_lines: Vec<&str> = second_src.lines().collect();
    if first_lines.is_empty() {
        fused.start_line = second_lo;
        fused.end_line = second.end_line.max(second_lo);
        fused.content = Some(second_src.to_string());
        return fused;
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
    fused
}

/// Optional rendering constraints for [`render_brief_with_options`] and [`execute_brief_search`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BriefRenderOptions {
    /// Optional hard UTF-8 byte cap on the complete rendered output.
    ///
    /// When `None`, output matches [`render_brief_with_root`]. When `Some(cap)`, the standard
    /// brief output is returned verbatim whenever it already fits (`<= cap`); trimming or P2b
    /// re-allocation runs only when the output exceeds `cap`.
    pub max_output_bytes: Option<usize>,
}

/// Builds the paired `Sem` + `Hybrid` search options used by brief search.
pub fn build_brief_pair_options(base_opts: &SearchOptions) -> (SearchOptions, SearchOptions) {
    let brief_per_file = if base_opts.per_file == 0 {
        BRIEF_HITS_PER_FILE
    } else {
        base_opts.per_file
    };
    let sem_opts = SearchOptions {
        mode: SearchMode::Sem,
        // Rerank only the primary dense pass (`SEM_SEARCH_WEIGHT = 1.6`); hybrid stays fast
        // for lexical recall without invoking Qwen3 twice per description.
        rerank: base_opts.rerank,
        content: true,
        per_file: brief_per_file,
        limit: HITS_PER_SEARCH,
        ..base_opts.clone()
    };
    let hyb_opts = SearchOptions {
        mode: SearchMode::Hybrid,
        rerank: false,
        content: true,
        per_file: brief_per_file,
        limit: HITS_PER_SEARCH,
        ..base_opts.clone()
    };
    (sem_opts, hyb_opts)
}

/// Shared brief execution path for both `smgrep "..."` and flagless MCP/CLI `cli search`.
pub async fn execute_brief_search<F, Fut>(
    root: &Path,
    queries: &[String],
    base_opts: &SearchOptions,
    render_opts: BriefRenderOptions,
    mut fetch_pair: F,
) -> anyhow::Result<String>
where
    F: FnMut(String, SearchOptions, SearchOptions) -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<(Vec<SearchHit>, Vec<SearchHit>)>>,
{
    let capped_queries = if queries.len() > MAX_DESCRIPTIONS {
        &queries[..MAX_DESCRIPTIONS]
    } else {
        queries
    };
    let (sem_opts, hyb_opts) = build_brief_pair_options(base_opts);
    let mut found = Vec::with_capacity(capped_queries.len());
    for text in capped_queries {
        let (sem_hits, hyb_hits) =
            fetch_pair(text.clone(), sem_opts.clone(), hyb_opts.clone()).await?;
        found.push(DescriptionHits {
            text: text.clone(),
            searches: vec![sem_hits, hyb_hits],
            reranked: sem_opts.rerank,
        });
    }
    Ok(render_brief_with_options(Some(root), &found, render_opts))
}

/// Renders the merged hits. Hits need `content`; those without it (images, audio) are only listed.
pub fn render_brief(descriptions: &[DescriptionHits]) -> String {
    render_brief_with_options(None, descriptions, BriefRenderOptions::default())
}

/// Renders the merged hits, expanding only the top-`MIN_WINDOW_TOP_N` short hits to `MIN_WINDOW_LINES`
/// (provisional forward-biased default) and preserving the original match anchor when `root` is provided.
pub fn render_brief_with_root(root: &Path, descriptions: &[DescriptionHits]) -> String {
    render_brief_with_options(Some(root), descriptions, BriefRenderOptions::default())
}

/// Renders the merged hits with optional hard UTF-8 byte capping (exact fast-path when within cap).
pub fn render_brief_with_options(
    root: Option<&Path>,
    descriptions: &[DescriptionHits],
    opts: BriefRenderOptions,
) -> String {
    render_brief_inner_with_options(root, descriptions, BriefMergeConfig::from_env(), opts)
}

fn merge_windows(mut windows: Vec<(usize, usize)>, max_gap: usize) -> Vec<(usize, usize)> {
    windows.retain(|&(lo, hi)| lo > 0 && hi >= lo);
    if windows.is_empty() {
        return windows;
    }
    windows.sort_by_key(|&(lo, hi)| (lo, hi));
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(windows.len());
    for (lo, hi) in windows {
        if let Some(last) = merged.last_mut() {
            if lo <= last.1.saturating_add(max_gap).saturating_add(1) {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        merged.push((lo, hi));
    }
    merged
}

fn range_covered_by_windows(lo: usize, hi: usize, windows: &[(usize, usize)]) -> bool {
    let mut cur = lo;
    for &(w_lo, w_hi) in windows {
        if w_hi < cur {
            continue;
        }
        if w_lo > cur {
            return false;
        }
        cur = w_hi.saturating_add(1);
        if cur > hi {
            return true;
        }
    }
    cur > hi
}

type LineWindow = (usize, usize);
type FormattedWindows = (usize, usize, String, usize, Vec<LineWindow>);

fn format_windows_with_budget(
    path: &str,
    file_lines: &[String],
    raw_windows: &[LineWindow],
    max_chars: usize,
) -> Option<FormattedWindows> {
    if file_lines.is_empty() {
        return None;
    }
    let clamped: Vec<(usize, usize)> = raw_windows
        .iter()
        .filter_map(|&(lo, hi)| {
            let c_lo = lo.clamp(1, file_lines.len());
            let c_hi = hi.clamp(1, file_lines.len());
            (c_hi >= c_lo).then_some((c_lo, c_hi))
        })
        .collect();
    let windows = merge_windows(clamped, 0);
    let first_start = windows.first()?.0;
    let final_end = windows.last()?.1;
    let max_width = final_end.to_string().len();

    let mut out = String::new();
    let mut acc_chars = 0usize;
    let mut rendered_windows: Vec<(usize, usize)> = Vec::new();
    let mut last_rendered_line: Option<usize> = None;
    let mut prev_win_end: Option<usize> = None;
    let mut budget_cut = false;

    for &(w_lo, w_hi) in &windows {
        let mut formatted: Vec<(usize, String)> = Vec::new();
        for ln in w_lo..=w_hi {
            let text = &file_lines[ln - 1];
            if !text.trim().is_empty() {
                let mut rendered = String::new();
                let _ = writeln!(
                    rendered,
                    "{:>max_width$} | {}",
                    ln,
                    clip(text.trim_end(), MAX_LINE_CHARS)
                );
                formatted.push((ln, rendered));
            }
        }
        if formatted.is_empty() {
            continue;
        }

        let mut kept = 0usize;
        let mut win_chars = 0usize;
        for (_, s) in &formatted {
            let c = s.chars().count();
            if acc_chars + win_chars + c > max_chars {
                budget_cut = true;
                break;
            }
            win_chars += c;
            kept += 1;
        }
        if kept == 0 {
            if rendered_windows.is_empty() {
                return None;
            }
            budget_cut = true;
            break;
        }

        if let Some(p_end) = prev_win_end {
            if w_lo > p_end.saturating_add(1) {
                let g_lo = p_end + 1;
                let g_hi = w_lo - 1;
                let gap = g_hi - g_lo + 1;
                let noun = if gap == 1 { "line" } else { "lines" };
                let _ = writeln!(out, "... ({gap} {noun} omitted: lines {g_lo}-{g_hi})");
            }
        }
        for (_, s) in &formatted[..kept] {
            out.push_str(s);
        }
        acc_chars += win_chars;
        let win_end_rendered = if kept == formatted.len() {
            w_hi
        } else {
            formatted[kept - 1].0
        };
        rendered_windows.push((w_lo, win_end_rendered));
        last_rendered_line = Some(win_end_rendered);
        prev_win_end = Some(win_end_rendered);

        if budget_cut {
            break;
        }
    }

    let last_line = last_rendered_line?;
    let header_end = if budget_cut { last_line } else { final_end };
    if budget_cut && final_end > header_end {
        let omitted = final_end - header_end;
        out.push_str(&format_omitted_note(
            omitted,
            true,
            path,
            header_end + 1,
            final_end,
        ));
    }
    Some((first_start, header_end, out, acc_chars, rendered_windows))
}

fn measure_single_chars(
    hit: &SearchHit,
    stems: &HashSet<String>,
    max_lines: usize,
    keep_preamble: bool,
) -> usize {
    excerpt_with_budget(hit, stems, max_lines, keep_preamble, usize::MAX)
        .map(|(_, _, _, sz)| sz)
        .unwrap_or(0)
}

fn measure_windows_chars(
    file_lines: &[String],
    windows: &[(usize, usize)],
    width_ref_end: usize,
) -> usize {
    if file_lines.is_empty() || windows.is_empty() {
        return 0;
    }
    let final_end = width_ref_end
        .max(windows.last().unwrap().1)
        .min(file_lines.len());
    let max_width = final_end.to_string().len();
    let mut total = 0usize;
    for &(w_lo, w_hi) in windows {
        let lo = w_lo.clamp(1, file_lines.len());
        let hi = w_hi.clamp(1, file_lines.len());
        for ln in lo..=hi {
            let text = &file_lines[ln - 1];
            if !text.trim().is_empty() {
                total += max_width + 3 + clip(text.trim_end(), MAX_LINE_CHARS).chars().count() + 1;
            }
        }
    }
    total
}

#[derive(Clone)]
struct PlannedCodeBlock<'a> {
    path: &'a str,
    primary_hit: &'a SearchHit,
    secondary_hit: Option<&'a SearchHit>,
    is_fused: bool,
    enclosing: Option<PartialSymbolInfo>,
    extra_match_ranges: Vec<(usize, usize)>,
}

impl<'a> PlannedCodeBlock<'a> {
    fn covers_range(&self, lo: usize, hi: usize) -> bool {
        let (b_lo, b_hi) = self.base_span();
        b_lo <= lo && hi <= b_hi
    }

    fn has_same_enclosing(&self, sym: &PartialSymbolInfo) -> bool {
        self.enclosing
            .as_ref()
            .is_some_and(|e| e.sym_start == sym.sym_start && e.sym_end == sym.sym_end)
    }

    fn needs_more_of_symbol(&self) -> bool {
        let Some(ref sym) = self.enclosing else {
            return false;
        };
        let (b_lo, b_hi) = self.base_span();
        !(b_lo <= sym.sym_start && sym.sym_end <= b_hi)
    }

    fn base_span(&self) -> (usize, usize) {
        let (p_lo, p_hi) = hit_bounds(self.primary_hit);
        if let Some(sec) = self.secondary_hit {
            let (s_lo, s_hi) = hit_bounds(sec);
            (p_lo.min(s_lo), p_hi.max(s_hi))
        } else {
            (p_lo, p_hi)
        }
    }

    fn push_extra_range(&mut self, lo: usize, hi: usize) {
        if !self.extra_match_ranges.contains(&(lo, hi)) {
            self.extra_match_ranges.push((lo, hi));
        }
    }

    fn push_extra_uncovered(&mut self, h_lo: usize, h_hi: usize) {
        let lo = match self.enclosing.as_ref() {
            Some(sym) if h_lo < sym.sym_start && sym.sym_start - h_lo > 10 => sym.sym_start,
            _ => h_lo,
        };
        let hi = match self.enclosing.as_ref() {
            Some(sym) if h_hi > sym.sym_end && h_hi - sym.sym_end > 10 => sym.sym_end,
            _ => h_hi,
        };
        if hi < lo {
            return;
        }
        let mut covered = Vec::with_capacity(1 + self.extra_match_ranges.len());
        covered.push(self.base_span());
        covered.extend(self.extra_match_ranges.iter().copied());
        for (u_lo, u_hi) in subtract_covered_ranges((lo, hi), &covered) {
            if u_hi - u_lo + 1 < MIN_UNCOVERED_EXTRA_LINES {
                continue;
            }
            if self.extra_match_ranges.len() >= MAX_HARVESTED_EXTRA_SLICES {
                break;
            }
            self.push_extra_range(u_lo, u_hi);
        }
    }
}

struct PreparedBlock<'a> {
    pb: PlannedCodeBlock<'a>,
    base_hit: SearchHit,
    base_lines: usize,
    base_keep_preamble: bool,
    anchor: Option<(usize, usize)>,
    is_stitched: bool,
    open_span: Option<(usize, usize)>,
    extras_clamped: Vec<(usize, usize)>,
    matched_cost: usize,
    floor_cap: usize,
    whole_hit: Option<SearchHit>,
    whole_cost: Option<usize>,
}

impl<'a> PreparedBlock<'a> {
    fn unit_spec(&self, max_code_chars: usize) -> (bool, usize) {
        if let (Some(_), Some(wc)) = (&self.whole_hit, self.whole_cost) {
            if wc <= max_code_chars {
                return (true, wc);
            }
        }
        (false, self.matched_cost)
    }
}

fn subtract_covered_ranges(
    candidate: (usize, usize),
    covered: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    let (mut cur, cand_hi) = candidate;
    if cur == 0 || cand_hi < cur {
        return Vec::new();
    }
    let merged = merge_windows(covered.to_vec(), 0);
    let mut out = Vec::new();
    for (c_lo, c_hi) in merged {
        if c_hi < cur {
            continue;
        }
        if c_lo > cand_hi {
            break;
        }
        if c_lo > cur {
            out.push((cur, c_lo - 1));
        }
        if c_hi >= cand_hi {
            return out;
        }
        cur = c_hi.saturating_add(1);
    }
    if cur <= cand_hi {
        out.push((cur, cand_hi));
    }
    out
}

fn fit_stitched_windows_to_budget(
    file_lines: &[String],
    open_span: (usize, usize),
    extras: &[(usize, usize)],
    min_open: usize,
    budget: usize,
) -> Vec<(usize, usize)> {
    let mut full_raw = Vec::with_capacity(1 + extras.len());
    full_raw.push(open_span);
    full_raw.extend_from_slice(extras);
    let full = merge_windows(full_raw, STITCH_MERGE_GAP_LINES);
    let full_ref_end = full.last().map_or(0, |w| w.1);
    if measure_windows_chars(file_lines, &full, full_ref_end) <= budget {
        return full;
    }

    let (open_lo, open_hi) = open_span;
    let lo_hi = open_hi.min(open_lo.saturating_add(min_open.saturating_sub(1)));
    let make_merged = |end_hi: usize| {
        let mut raw = Vec::with_capacity(1 + extras.len());
        raw.push((open_lo, end_hi));
        raw.extend_from_slice(extras);
        merge_windows(raw, STITCH_MERGE_GAP_LINES)
    };
    let cand_min = make_merged(lo_hi);
    let min_ref_end = cand_min.last().map_or(0, |w| w.1);
    if measure_windows_chars(file_lines, &cand_min, min_ref_end) > budget {
        return cand_min;
    }

    let mut best = cand_min;
    let mut lo = lo_hi;
    let mut hi = open_hi;
    while lo <= hi {
        let mid = (lo + hi) / 2;
        let m = make_merged(mid);
        let ref_end = m.last().map_or(0, |w| w.1);
        if measure_windows_chars(file_lines, &m, ref_end) <= budget {
            best = m;
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    best
}

fn prepare_block<'a>(
    root: Option<&Path>,
    lines_cache: &mut FileLinesCache,
    pb: PlannedCodeBlock<'a>,
    idx: usize,
    cfg: BriefMergeConfig,
    stems: &HashSet<String>,
    max_code_chars: usize,
) -> PreparedBlock<'a> {
    let is_top_block = idx < MIN_WINDOW_TOP_N;
    let tail_cap_explicit = cfg.tail_excerpt_explicit && !is_top_block;
    let floor_cap = if is_top_block {
        MIN_WINDOW_LINES
    } else {
        cfg.tail_excerpt_lines
    };

    let (base_hit, base_keep_preamble, anchor) = if pb.is_fused {
        let secondary = pb.secondary_hit.unwrap();
        let v0_max_lines = if is_top_block {
            TOP_FULL_EXCERPT_LINES
        } else if tail_cap_explicit {
            cfg.tail_excerpt_lines
        } else {
            pb.primary_hit
                .content
                .as_deref()
                .map(|c| c.lines().count())
                .unwrap_or(cfg.tail_excerpt_lines)
        };
        let v0_hit = if is_top_block {
            root.and_then(|r| expand_min_window(r, pb.primary_hit))
        } else {
            None
        };
        let v0_active = v0_hit.as_ref().map(|(h, _, _)| h).unwrap_or(pb.primary_hit);
        let v0_window =
            excerpt_with_budget(v0_active, stems, v0_max_lines, is_top_block, max_code_chars)
                .map(|(s, e, _, _)| (s, e));
        let fused = fuse_adjacent_hits(root, pb.primary_hit, secondary, v0_window);
        (fused, true, None)
    } else if tail_cap_explicit {
        (pb.primary_hit.clone(), false, None)
    } else if pb.enclosing.is_none() && is_top_block {
        match root.and_then(|r| expand_min_window(r, pb.primary_hit)) {
            Some((exp, orig_lo, orig_hi)) => (exp, true, Some((orig_lo, orig_hi))),
            None => (pb.primary_hit.clone(), true, None),
        }
    } else {
        (pb.primary_hit.clone(), is_top_block, None)
    };

    let (b_lo, b_hi) = hit_bounds(&base_hit);
    let raw_base_lines = base_hit
        .content
        .as_deref()
        .map(|c| c.lines().count())
        .unwrap_or(0);
    let base_lines = if tail_cap_explicit {
        raw_base_lines.min(cfg.tail_excerpt_lines)
    } else {
        raw_base_lines
    };
    let file_lines = root.and_then(|r| lines_cache.get(r, pb.path));

    let mut is_stitched = false;
    let mut open_span = None;
    let mut matched_windows = None;
    let mut extras_clamped = Vec::new();
    if !tail_cap_explicit && !pb.extra_match_ranges.is_empty() {
        if let Some(fl) = file_lines.filter(|l| !l.is_empty()) {
            let open_lo_raw = match pb.enclosing.as_ref() {
                Some(sym) if b_lo < sym.sym_start && sym.sym_start - b_lo > 10 => sym.sym_start,
                _ => b_lo,
            };
            let open_lo = open_lo_raw.clamp(1, fl.len());
            let open_hi = b_hi.clamp(open_lo, fl.len());
            let ospan = (open_lo, open_hi);
            let clamped: Vec<(usize, usize)> = pb
                .extra_match_ranges
                .iter()
                .filter_map(|&(lo, hi)| {
                    let c_lo = lo.clamp(1, fl.len());
                    let c_hi = hi.clamp(1, fl.len());
                    (c_hi >= c_lo).then_some((c_lo, c_hi))
                })
                .collect();
            let mut raw = Vec::with_capacity(1 + clamped.len());
            raw.push(ospan);
            raw.extend_from_slice(&clamped);
            let merged = merge_windows(raw, STITCH_MERGE_GAP_LINES);
            let total_win: usize = merged.iter().map(|&(a, b)| b - a + 1).sum();
            if merged.len() > 1 || total_win > base_lines {
                is_stitched = true;
                open_span = Some(ospan);
                extras_clamped = clamped;
                matched_windows = Some(merged);
            }
        }
    }

    let matched_cost = if is_stitched {
        match (file_lines, matched_windows.as_deref()) {
            (Some(fl), Some(wins)) => {
                let ref_end = wins.last().map_or(0, |w| w.1);
                measure_windows_chars(fl, wins, ref_end)
            }
            _ => 0,
        }
    } else {
        measure_single_chars(&base_hit, stems, base_lines.max(1), base_keep_preamble)
    };

    let mut whole_hit = None;
    let mut whole_cost = None;
    if !tail_cap_explicit {
        if let (Some(sym), Some(fl)) = (pb.enclosing.as_ref(), file_lines.filter(|l| !l.is_empty()))
        {
            if !(b_lo <= sym.sym_start && sym.sym_end <= b_hi) {
                let lead_lo = if b_lo < sym.sym_start && sym.sym_start - b_lo <= 10 {
                    b_lo
                } else {
                    sym.sym_start
                };
                let trail_hi = if b_hi > sym.sym_end && b_hi - sym.sym_end <= 10 {
                    b_hi
                } else {
                    sym.sym_end
                };
                let t_lo = lead_lo.clamp(1, fl.len());
                let t_hi = trail_hi.clamp(t_lo, fl.len());
                let span = t_hi - t_lo + 1;
                let mut wh = pb.primary_hit.clone();
                wh.start_line = t_lo;
                wh.end_line = t_hi;
                wh.symbol = Some(sym.name.clone());
                wh.content = Some(fl[t_lo - 1..t_hi].join("\n"));
                let wc = measure_single_chars(&wh, stems, span, true);
                whole_hit = Some(wh);
                whole_cost = Some(wc);
            }
        }
    }

    PreparedBlock {
        pb,
        base_hit,
        base_lines,
        base_keep_preamble,
        anchor,
        is_stitched,
        open_span,
        extras_clamped,
        matched_cost,
        floor_cap,
        whole_hit,
        whole_cost,
    }
}

fn matched_ranges_in_symbol(
    pb: &PlannedCodeBlock<'_>,
    s_lo: usize,
    s_hi: usize,
) -> Vec<(usize, usize)> {
    let mut spans = Vec::with_capacity(2 + pb.extra_match_ranges.len());
    let mut push_clamped = |(lo, hi): (usize, usize)| {
        let c_lo = lo.max(s_lo);
        let c_hi = hi.min(s_hi);
        if c_hi >= c_lo {
            spans.push((c_lo, c_hi));
        }
    };
    push_clamped(hit_bounds(pb.primary_hit));
    if let Some(sec) = pb.secondary_hit {
        push_clamped(hit_bounds(sec));
    }
    for &extra in &pb.extra_match_ranges {
        push_clamped(extra);
    }
    merge_windows(spans, 0)
}

fn format_line_ranges(ranges: &[(usize, usize)]) -> String {
    ranges
        .iter()
        .map(|&(lo, hi)| {
            if lo == hi {
                lo.to_string()
            } else {
                format!("{lo}-{hi}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn demoted_ref_line(pb: &PlannedCodeBlock<'_>, file_lines: Option<&[String]>) -> String {
    if let Some(ref sym) = pb.enclosing {
        let (s_lo, s_hi) = (sym.sym_start, sym.sym_end);
        let display_path = if pb.path.starts_with("./") {
            pb.path.to_string()
        } else {
            format!("./{}", pb.path)
        };
        let mut hdr = format!(
            "{display_path}:{s_lo}-{s_hi} ({}L) [{}]",
            s_hi.saturating_sub(s_lo) + 1,
            sym.name
        );
        let m_ranges = matched_ranges_in_symbol(pb, s_lo, s_hi);
        if !m_ranges.is_empty() && !range_covered_by_windows(s_lo, s_hi, &m_ranges) {
            let _ = write!(hdr, " [matched {}]", format_line_ranges(&m_ranges));
        }
        let sig = file_lines.and_then(|fl| {
            (s_lo >= 1 && s_lo <= fl.len()).then(|| clip(fl[s_lo - 1].trim(), MAX_SIGNATURE_CHARS))
        });
        return match sig {
            Some(s) => format!("{hdr}  {s}"),
            None => hdr,
        };
    }
    let (b_lo, b_hi) = pb.base_span();
    let mut fake = pb.primary_hit.clone();
    fake.start_line = b_lo;
    fake.end_line = b_hi;
    one_line(&fake)
}

const FORWARDER_MAX_LINES: usize = 30;

fn contains_whole_word(text: &str, word: &str) -> bool {
    let wb = word.as_bytes();
    let tb = text.as_bytes();
    if wb.is_empty() || tb.len() < wb.len() {
        return false;
    }
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = 0;
    while let Some(pos) = text[start..].find(word) {
        let abs = start + pos;
        let before_ok = abs == 0 || !is_ident(tb[abs - 1]);
        let end = abs + wb.len();
        let after_ok = end == tb.len() || !is_ident(tb[end]);
        if before_ok && after_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn is_test_path(path: &str) -> bool {
    let norm = path.replace('\\', "/");
    let parts: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
    let Some((file_name, dirs)) = parts.split_last() else {
        return false;
    };
    if dirs
        .iter()
        .any(|seg| matches!(*seg, "tests" | "test" | "__tests__"))
    {
        return true;
    }
    let stem = file_name
        .rsplit_once('.')
        .map_or(*file_name, |(base, _)| base);
    matches!(stem, "test" | "tests")
        || stem.ends_with("_test")
        || stem.ends_with("_tests")
        || stem.ends_with(".test")
        || stem.ends_with(".spec")
}

fn is_test_symbol_name(name: &str) -> bool {
    name.starts_with("test_") || name.ends_with("_test")
}

fn is_skip_forwarder_caller(name: &str) -> bool {
    matches!(
        name,
        "default"
            | "drop"
            | "fmt"
            | "clone"
            | "eq"
            | "ne"
            | "cmp"
            | "partial_cmp"
            | "hash"
            | "from"
            | "try_from"
            | "into"
            | "try_into"
            | "deref"
            | "as_ref"
            | "as_mut"
    )
}

fn is_generic_forwarder_callee(name: &str) -> bool {
    matches!(
        name,
        "new"
            | "default"
            | "from"
            | "try_from"
            | "into"
            | "try_into"
            | "fmt"
            | "drop"
            | "clone"
            | "load"
            | "store"
            | "lock"
            | "join"
            | "wait"
            | "get"
            | "set"
            | "len"
            | "is_empty"
            | "push"
            | "pop"
            | "insert"
            | "remove"
            | "clear"
            | "open"
            | "close"
            | "read"
            | "write"
            | "flush"
            | "run"
            | "call"
            | "build"
            | "parse"
            | "init"
            | "next"
            | "iter"
            | "ok"
            | "err"
            | "some"
            | "none"
            | "start"
            | "stop"
            | "send"
            | "recv"
    )
}

fn match_rust_char_literal(chars: &[char], start: usize) -> Option<usize> {
    if chars.get(start) != Some(&'\'') {
        return None;
    }
    let next = *chars.get(start + 1)?;
    if next == '\\' {
        let esc = *chars.get(start + 2)?;
        if esc == 'u' && chars.get(start + 3) == Some(&'{') {
            let mut j = start + 4;
            while j < chars.len() && chars[j] != '}' {
                if !chars[j].is_ascii_hexdigit() && chars[j] != '_' {
                    return None;
                }
                j += 1;
            }
            if chars.get(j) == Some(&'}') && chars.get(j + 1) == Some(&'\'') {
                return Some(j + 2);
            }
            return None;
        }
        if esc == 'x' {
            if chars.get(start + 5) == Some(&'\'') {
                return Some(start + 6);
            }
            return None;
        }
        if chars.get(start + 3) == Some(&'\'') {
            return Some(start + 4);
        }
        return None;
    }
    if next != '\'' && chars.get(start + 2) == Some(&'\'') {
        return Some(start + 3);
    }
    None
}

fn strip_comments_and_strings(text: &str, is_python: bool, is_rust: bool) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if !is_python && ch == '/' && chars.get(i + 1) == Some(&'*') {
            i += 2;
            while i < chars.len() {
                if chars[i] == '*' && chars.get(i + 1) == Some(&'/') {
                    i += 2;
                    break;
                }
                if chars[i] == '\n' {
                    out.push('\n');
                }
                i += 1;
            }
            out.push(' ');
            continue;
        }
        if (!is_python && ch == '/' && chars.get(i + 1) == Some(&'/')) || (is_python && ch == '#') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if is_python
            && (ch == '"' || ch == '\'')
            && chars.get(i + 1) == Some(&ch)
            && chars.get(i + 2) == Some(&ch)
        {
            let q = ch;
            i += 3;
            while i < chars.len() {
                if chars[i] == '\\' {
                    i += 2;
                    continue;
                }
                if chars[i] == q && chars.get(i + 1) == Some(&q) && chars.get(i + 2) == Some(&q) {
                    i += 3;
                    break;
                }
                if chars[i] == '\n' {
                    out.push('\n');
                }
                i += 1;
            }
            out.push_str("\"\"");
            continue;
        }
        if ch == '"' {
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' {
                    i += 2;
                    continue;
                }
                if chars[i] == '"' {
                    i += 1;
                    break;
                }
                if chars[i] == '\n' {
                    out.push('\n');
                }
                i += 1;
            }
            out.push_str("\"\"");
            continue;
        }
        if ch == '\'' {
            if is_rust {
                if let Some(end) = match_rust_char_literal(&chars, i) {
                    out.push_str("''");
                    i = end;
                    continue;
                }
                out.push('\'');
                i += 1;
                continue;
            }
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' {
                    i += 2;
                    continue;
                }
                if chars[i] == '\'' {
                    i += 1;
                    break;
                }
                if chars[i] == '\n' {
                    out.push('\n');
                }
                i += 1;
            }
            out.push_str("\"\"");
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

fn cfg_test_mod_ranges(file_lines: &[String]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut idx = 0usize;
    while idx < file_lines.len() {
        let trimmed = file_lines[idx].trim_start();
        if !trimmed.starts_with("#[cfg(test)]") {
            idx += 1;
            continue;
        }
        let look_end = (idx + 4).min(file_lines.len());
        let mut mod_line_idx: Option<usize> = None;
        for (offset, line) in file_lines[idx..look_end].iter().enumerate() {
            let clean = strip_comments_and_strings(line, false, true);
            if contains_whole_word(&clean, "mod") {
                mod_line_idx = Some(idx + offset);
                break;
            }
            if offset > 0 && contains_whole_word(&clean, "fn") {
                break;
            }
        }
        let Some(start_scan) = mod_line_idx else {
            idx += 1;
            continue;
        };
        let mut depth = 0i32;
        let mut opened = false;
        let mut is_external_decl = false;
        let mut end_line = file_lines.len();
        for (li, line) in file_lines.iter().enumerate().skip(start_scan) {
            let clean = strip_comments_and_strings(line, false, true);
            for ch in clean.chars() {
                if !opened && ch == ';' {
                    is_external_decl = true;
                    break;
                }
                if ch == '{' {
                    depth += 1;
                    opened = true;
                } else if ch == '}' && opened {
                    depth -= 1;
                    if depth == 0 {
                        end_line = li + 1;
                        break;
                    }
                }
            }
            if is_external_decl || (opened && depth == 0) {
                break;
            }
        }
        if opened {
            ranges.push((idx + 1, end_line));
            idx = end_line;
        } else {
            idx += 1;
        }
    }
    ranges
}

fn line_in_cfg_test_mod(line: usize, ranges: &[(usize, usize)]) -> bool {
    ranges.iter().any(|&(lo, hi)| line >= lo && line <= hi)
}

fn is_test_attr_line(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with("#[") && (t.contains("test]") || t.contains("::test(") || t.contains("cfg(test)"))
}

fn has_test_attr(sym_lines: &[&str], file_lines: Option<&[String]>, sym_start_line: usize) -> bool {
    if let Some(fl) = file_lines {
        if sym_start_line > 1 && !fl.is_empty() {
            let hi = (sym_start_line - 1).min(fl.len());
            let lo = hi.saturating_sub(3);
            if fl[lo..hi].iter().any(|l| is_test_attr_line(l)) {
                return true;
            }
        }
    }
    for line in sym_lines {
        let t = line.trim_start();
        if t.is_empty() || t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') {
            continue;
        }
        if t.starts_with("#[") {
            if is_test_attr_line(t) {
                return true;
            }
            continue;
        }
        if t.starts_with('@') {
            continue;
        }
        break;
    }
    false
}

fn skip_leading_attrs(text: &str) -> &str {
    let mut s = text;
    loop {
        s = s.trim_start();
        if s.starts_with("#[") || s.starts_with("#![") {
            let start = s.find('[').unwrap();
            let mut depth = 0usize;
            let mut end = None;
            for (i, ch) in s[start..].char_indices() {
                if ch == '[' {
                    depth += 1;
                } else if ch == ']' {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(start + i + 1);
                        break;
                    }
                }
            }
            if let Some(e) = end {
                s = &s[e..];
                continue;
            }
            return "";
        }
        if s.starts_with('@') {
            if let Some(nl) = s.find('\n') {
                s = &s[nl + 1..];
                continue;
            }
            return "";
        }
        break;
    }
    s
}

fn match_balanced(s: &str, open_idx: usize, open_ch: char, close_ch: char) -> Option<usize> {
    let mut depth = 0usize;
    for (rel, ch) in s[open_idx..].char_indices() {
        if ch == open_ch {
            depth += 1;
        } else if ch == close_ch {
            depth -= 1;
            if depth == 0 {
                return Some(open_idx + rel);
            }
        }
    }
    None
}

fn extract_fn_body(text: &str, is_python: bool, sym_kind: Option<&str>) -> Option<String> {
    let s = skip_leading_attrs(text);
    let header_end = s.find(['(', '{']).unwrap_or(s.len());
    let decl = &s[..header_end];
    const NON_FN_KWS: &[&str] = &[
        "struct",
        "enum",
        "const",
        "type",
        "trait",
        "impl",
        "class",
        "interface",
        "mod",
    ];
    if NON_FN_KWS.iter().any(|kw| contains_whole_word(decl, kw)) {
        return None;
    }
    let has_fn_kw = ["fn", "def", "func", "function"]
        .iter()
        .any(|kw| contains_whole_word(decl, kw));
    if sym_kind.is_none() && !has_fn_kw {
        return None;
    }
    let open_paren = s.find('(')?;
    let mut close_paren = match_balanced(s, open_paren, '(', ')')?;
    if is_python {
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut brace_depth = 0usize;
        for (rel, ch) in s[close_paren + 1..].char_indices() {
            match ch {
                '(' => paren_depth += 1,
                ')' => paren_depth = paren_depth.saturating_sub(1),
                '[' => bracket_depth += 1,
                ']' => bracket_depth = bracket_depth.saturating_sub(1),
                '{' => brace_depth += 1,
                '}' => brace_depth = brace_depth.saturating_sub(1),
                ':' if paren_depth == 0 && bracket_depth == 0 && brace_depth == 0 => {
                    return Some(s[close_paren + 1 + rel + 1..].to_string());
                }
                _ => {}
            }
        }
        return None;
    }
    if contains_whole_word(decl, "func") {
        let after = s[close_paren + 1..].trim_start();
        if let Some(next_open_rel) = after.find('(') {
            let next_brace_rel = after.find('{').unwrap_or(usize::MAX);
            if next_open_rel < next_brace_rel {
                let offset = s.len() - after.len() + next_open_rel;
                close_paren = match_balanced(s, offset, '(', ')')?;
            }
        }
    }
    let mut p_depth = 0usize;
    let mut open_brace = None;
    for (rel, ch) in s[close_paren + 1..].char_indices() {
        match ch {
            '(' => p_depth += 1,
            ')' => p_depth = p_depth.saturating_sub(1),
            '{' if p_depth == 0 => {
                open_brace = Some(close_paren + 1 + rel);
                break;
            }
            _ => {}
        }
    }
    let brace = open_brace?;
    let rbrace = s.rfind('}')?;
    if rbrace <= brace {
        return None;
    }
    Some(s[brace + 1..rbrace].to_string())
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn strip_leading_kw<'a>(s: &'a str, kw: &str) -> &'a str {
    let trimmed = s.trim_start();
    if let Some(rest) = trimmed.strip_prefix(kw) {
        if rest.starts_with(char::is_whitespace) {
            return rest.trim_start();
        }
    }
    trimmed
}

fn skip_turbofish(s: &str) -> &str {
    let trimmed = s.trim_start();
    if let Some(after) = trimmed.strip_prefix("::") {
        let after_ws = after.trim_start();
        if after_ws.starts_with('<') {
            if let Some(end) = match_balanced(after_ws, 0, '<', '>') {
                return &after_ws[end + 1..];
            }
        }
    }
    s
}

fn args_have_call_or_macro(args: &str) -> bool {
    let bytes = args.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if is_ident_start(bytes[i]) {
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let mut rest = args[i..].trim_start();
            if let Some(after_bang) = rest.strip_prefix('!') {
                let after_ws = after_bang.trim_start();
                if after_ws.starts_with(['(', '[', '{']) {
                    return true;
                }
            }
            rest = skip_turbofish(rest).trim_start();
            if rest.starts_with('(') {
                return true;
            }
        } else {
            i += 1;
        }
    }
    false
}

fn parse_single_call_body(body: &str, sym_name: Option<&str>) -> Option<(String, String)> {
    let mut s = body.trim();
    if let Some(stripped) = s.strip_suffix(';') {
        s = stripped.trim();
    }
    if s.is_empty() || s.contains(';') {
        return None;
    }
    s = strip_leading_kw(s, "return");
    s = strip_leading_kw(s, "await");

    let bytes = s.as_bytes();
    if bytes.is_empty() || !is_ident_start(bytes[0]) {
        return None;
    }
    let mut pos = 0usize;
    let mut parts: Vec<&str> = Vec::new();
    let mut seps: Vec<&str> = Vec::new();
    let mut is_method = false;

    while pos < bytes.len() && is_ident_cont(bytes[pos]) {
        pos += 1;
    }
    parts.push(&s[..pos]);

    loop {
        let ws_end = s[pos..]
            .find(|c: char| !c.is_whitespace())
            .map_or(s.len(), |rel| pos + rel);
        let tail = &s[ws_end..];
        let sep = if let Some(after_colons) = tail.strip_prefix("::") {
            if after_colons.trim_start().starts_with('<') {
                break;
            }
            "::"
        } else if tail.starts_with('.') {
            is_method = true;
            "."
        } else {
            break;
        };
        let after_sep = ws_end + sep.len();
        let id_start = s[after_sep..]
            .find(|c: char| !c.is_whitespace())
            .map_or(s.len(), |rel| after_sep + rel);
        if id_start >= bytes.len() || !is_ident_start(bytes[id_start]) {
            return None;
        }
        let mut id_end = id_start;
        while id_end < bytes.len() && is_ident_cont(bytes[id_end]) {
            id_end += 1;
        }
        seps.push(sep);
        parts.push(&s[id_start..id_end]);
        pos = id_end;
    }

    let after_chain = skip_turbofish(&s[pos..]).trim_start();
    if !after_chain.starts_with('(') {
        return None;
    }
    let close_idx = match_balanced(after_chain, 0, '(', ')')?;
    let args = &after_chain[1..close_idx];
    let mut tail = after_chain[close_idx + 1..].trim();
    while !tail.is_empty() {
        if let Some(rest) = tail.strip_prefix('?') {
            tail = rest.trim_start();
            continue;
        }
        if let Some(after_dot) = tail.strip_prefix('.') {
            let after_ws = after_dot.trim_start();
            if let Some(rest) = after_ws.strip_prefix("await") {
                if rest.is_empty() || !is_ident_cont(rest.as_bytes()[0]) {
                    tail = rest.trim_start();
                    continue;
                }
            }
        }
        return None;
    }

    const CONTROL_FLOW: &[&str] = &[
        "if", "else", "for", "while", "loop", "match", "switch", "try", "catch", "except",
    ];
    if CONTROL_FLOW.iter().any(|kw| contains_whole_word(args, kw)) {
        return None;
    }
    if args_have_call_or_macro(args) {
        return None;
    }

    let target = *parts.last()?;
    if is_generic_forwarder_callee(target) {
        return None;
    }
    let display = if sym_name == Some(target) {
        if !is_method || (parts.len() == 2 && matches!(parts[0], "self" | "this" | "Self")) {
            return None;
        }
        let mut chain = String::from(parts[0]);
        for (sep, part) in seps.iter().zip(parts.iter().skip(1)) {
            chain.push_str(sep);
            chain.push_str(part);
        }
        chain
    } else {
        target.to_string()
    };
    Some((target.to_string(), display))
}

fn detect_possible_forwarder(
    path: &str,
    lines: &[&str],
    sym_name: Option<&str>,
    sym_kind: Option<&str>,
    file_lines: Option<&[String]>,
    sym_start_line: usize,
    known_project_symbols: &HashSet<&str>,
) -> Option<String> {
    if is_test_path(path)
        || !matches!(sym_kind, None | Some("function") | Some("method"))
        || lines.is_empty()
        || lines.len() > FORWARDER_MAX_LINES
    {
        return None;
    }
    if sym_name.is_some_and(|n| is_test_symbol_name(n) || is_skip_forwarder_caller(n)) {
        return None;
    }
    if has_test_attr(lines, file_lines, sym_start_line) {
        return None;
    }
    if let Some(fl) = file_lines {
        let ranges = cfg_test_mod_ranges(fl);
        if line_in_cfg_test_mod(sym_start_line, &ranges) {
            return None;
        }
    }
    let lang = Language::from_path(Path::new(path));
    let is_python = lang == Language::Python;
    let is_rust = lang == Language::Rust;
    let raw = lines.join("\n");
    let stripped = strip_comments_and_strings(&raw, is_python, is_rust);
    let body = extract_fn_body(&stripped, is_python, sym_kind)?;
    let (callee_ident, display) = parse_single_call_body(&body, sym_name)?;
    if !known_project_symbols.contains(callee_ident.as_str()) {
        return None;
    }
    Some(display)
}

struct RenderedBriefBlocks {
    blocks: Vec<RenderedBlock>,
    shown_file_order: Vec<String>,
    printed_ranges: HashMap<String, Vec<LineWindow>>,
    demoted_refs: Vec<String>,
    used_code_chars: usize,
    had_budget_truncation: bool,
}

#[allow(clippy::too_many_arguments)]
fn render_planned_blocks(
    root: Option<&Path>,
    selected: Vec<PlannedCodeBlock<'_>>,
    cfg: BriefMergeConfig,
    stems: &HashSet<String>,
    query_project_symbols: &HashSet<&str>,
    outline_cache: &mut OutlineCache,
    lines_cache: &mut FileLinesCache,
    max_code_chars: usize,
) -> RenderedBriefBlocks {
    let preps: Vec<PreparedBlock<'_>> = selected
        .into_iter()
        .enumerate()
        .map(|(idx, pb)| prepare_block(root, lines_cache, pb, idx, cfg, stems, max_code_chars))
        .collect();
    let n = preps.len();
    let mut admitted = vec![false; n];
    let mut use_whole = vec![false; n];
    let mut budgets = vec![0usize; n];
    let mut rem = max_code_chars;
    let mut had_budget_truncation = false;

    // P2b whole-or-reference allocation in rank order:
    // B1 enters whole only when whole(B1) + unit(B2) fits in max_code_chars; otherwise B1 falls back
    // to its matched/stitched windows if that lets B2 enter cleanly.
    for i in 0..n {
        let (uw, ucost) = preps[i].unit_spec(max_code_chars);
        if i == 0 && n >= 2 && uw {
            let (_, ucost1) = preps[1].unit_spec(max_code_chars);
            if ucost.saturating_add(ucost1) <= max_code_chars {
                admitted[0] = true;
                use_whole[0] = true;
                budgets[0] = ucost;
                rem = rem.saturating_sub(ucost);
                continue;
            }
            if preps[0].matched_cost.saturating_add(ucost1) <= max_code_chars {
                admitted[0] = true;
                use_whole[0] = false;
                budgets[0] = preps[0].matched_cost;
                rem = rem.saturating_sub(preps[0].matched_cost);
                continue;
            }
        }
        if ucost <= rem {
            admitted[i] = true;
            use_whole[i] = uw;
            budgets[i] = ucost;
            rem = rem.saturating_sub(ucost);
        } else if i == 0 {
            admitted[0] = true;
            use_whole[0] = false;
            budgets[0] = rem;
            rem = 0;
            had_budget_truncation = true;
        }
    }

    struct PendingHeaderSuffix {
        path: String,
        symbol: Option<(PartialSymbolInfo, Vec<(usize, usize)>)>,
        forwarder: Option<String>,
    }
    let mut blocks: Vec<RenderedBlock> = Vec::new();
    let mut pending_suffixes: Vec<PendingHeaderSuffix> = Vec::new();
    let mut shown_file_order: Vec<String> = Vec::new();
    let mut printed_ranges: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    let mut demoted_refs: Vec<String> = Vec::new();
    let mut used_code_chars = 0usize;

    for (idx, prep) in preps.into_iter().enumerate() {
        let file_lines = root.and_then(|r| lines_cache.get(r, prep.pb.path));
        if !admitted[idx] {
            demoted_refs.push(demoted_ref_line(&prep.pb, file_lines));
            continue;
        }
        let budget = budgets[idx];
        let mut expanded_anchor: Option<(usize, usize)> = None;
        let rendered = if use_whole[idx] {
            prep.whole_hit.as_ref().and_then(|wh| {
                let span = wh.end_line.saturating_sub(wh.start_line) + 1;
                excerpt_with_budget(wh, stems, span, true, budget).map(
                    |(s, e, body, body_chars)| {
                        let hdr = format_search_hit_header(
                            &wh.path,
                            s,
                            e,
                            wh.symbol.as_deref(),
                            wh.score,
                            wh.match_pct,
                        );
                        (s, e, hdr, body, body_chars, vec![(s, e)])
                    },
                )
            })
        } else if prep.is_stitched {
            match (file_lines, prep.open_span) {
                (Some(fl), Some(open_span)) => {
                    let min_open = (open_span.1 - open_span.0 + 1).min(prep.floor_cap);
                    let wins = fit_stitched_windows_to_budget(
                        fl,
                        open_span,
                        &prep.extras_clamped,
                        min_open,
                        budget,
                    );
                    format_windows_with_budget(prep.pb.path, fl, &wins, budget).map(
                        |(s, e, body, body_chars, rwins)| {
                            let sym_name = prep
                                .pb
                                .enclosing
                                .as_ref()
                                .map(|sym| sym.name.as_str())
                                .or(prep.pb.primary_hit.symbol.as_deref());
                            let hdr = format_search_hit_header(
                                prep.pb.path,
                                s,
                                e,
                                sym_name,
                                prep.pb.primary_hit.score,
                                prep.pb.primary_hit.match_pct,
                            );
                            (s, e, hdr, body, body_chars, rwins)
                        },
                    )
                }
                _ => None,
            }
        } else {
            expanded_anchor = prep.anchor;
            excerpt_with_budget(
                &prep.base_hit,
                stems,
                prep.base_lines.max(1),
                prep.base_keep_preamble,
                budget,
            )
            .map(|(s, e, body, body_chars)| {
                let mut hdr = format_search_hit_header(
                    &prep.base_hit.path,
                    s,
                    e,
                    prep.base_hit.symbol.as_deref(),
                    prep.base_hit.score,
                    prep.base_hit.match_pct,
                );
                if let Some((orig_lo, orig_hi)) = expanded_anchor {
                    let _ = write!(hdr, " [anchor {orig_lo}-{orig_hi}]");
                }
                (s, e, hdr, body, body_chars, vec![(s, e)])
            })
        };

        let Some((start, end, header, mut body, body_chars, rendered_windows)) = rendered else {
            demoted_refs.push(demoted_ref_line(&prep.pb, file_lines));
            continue;
        };
        used_code_chars = used_code_chars.saturating_add(body_chars);
        if !body.ends_with("\n\n") {
            if !body.ends_with('\n') {
                body.push('\n');
            }
            body.push('\n');
        }

        let pb = prep.pb;
        // Annotate partial enclosing symbol only if rendered windows do not cover it whole
        // (and reject pure expand_min_window spillover whose original match did not touch `sym`).
        let sym_info = pb.enclosing.or_else(|| {
            let r = root?;
            let syms = outline_cache.get_with_lines(r, pb.path, lines_cache)?;
            let sym = most_specific_enclosing_symbol(syms, start, end)?;
            if sym.name.trim().is_empty() {
                return None;
            }
            if let Some((orig_lo, orig_hi)) = expanded_anchor {
                if sym.end_line < orig_lo || sym.start_line > orig_hi {
                    return None;
                }
            }
            Some(PartialSymbolInfo {
                name: sym.name.clone(),
                kind: sym.kind.clone(),
                sym_start: sym.start_line,
                sym_end: sym.end_line,
            })
        });

        // Neutral forwarder hint without altering ranking: single-call delegation to a known project symbol.
        if let Some(r) = root {
            let _ = lines_cache.get(r, pb.path);
            let _ = outline_cache.get_with_lines(r, pb.path, lines_cache);
        }
        let cached_file_lines = lines_cache.get_cached(pb.path);
        let cfg_ranges = cached_file_lines
            .map(cfg_test_mod_ranges)
            .unwrap_or_default();
        let mut known_syms: HashSet<&str> = query_project_symbols.clone();
        if !is_test_path(pb.path) {
            if let Some(file_syms) = outline_cache.get_cached(pb.path) {
                for s in file_syms {
                    if matches!(s.kind.as_str(), "function" | "method")
                        && !s.name.trim().is_empty()
                        && !is_test_symbol_name(&s.name)
                        && !line_in_cfg_test_mod(s.start_line, &cfg_ranges)
                    {
                        known_syms.insert(s.name.as_str());
                    }
                }
            }
        }
        let forwarder_target = if let (Some(sym), Some(fl)) = (sym_info.as_ref(), cached_file_lines)
        {
            if !fl.is_empty() {
                let s_lo = sym.sym_start.clamp(1, fl.len());
                let s_hi = sym.sym_end.clamp(s_lo, fl.len());
                let sym_lines: Vec<&str> = fl[s_lo - 1..s_hi].iter().map(String::as_str).collect();
                detect_possible_forwarder(
                    pb.path,
                    &sym_lines,
                    Some(sym.name.as_str()),
                    Some(sym.kind.as_str()),
                    Some(fl),
                    s_lo,
                    &known_syms,
                )
            } else {
                None
            }
        } else {
            pb.primary_hit.content.as_deref().and_then(|c| {
                let hit_lines: Vec<&str> = c.lines().collect();
                detect_possible_forwarder(
                    pb.path,
                    &hit_lines,
                    pb.primary_hit.symbol.as_deref(),
                    pb.primary_hit.kind.as_deref(),
                    cached_file_lines,
                    pb.primary_hit.start_line,
                    &known_syms,
                )
            })
        };
        // Only emit [match extra: ...] for extra hit slices NOT already covered by rendered windows
        // (or by a fully shown enclosing symbol whose chunk only included a leading doc comment).
        let full_sym_shown = sym_info
            .as_ref()
            .is_some_and(|s| s.is_fully_covered_by(&rendered_windows));
        let uncovered_extras: Vec<(usize, usize)> = pb
            .extra_match_ranges
            .into_iter()
            .filter(|&(lo, hi)| {
                if range_covered_by_windows(lo, hi, &rendered_windows) {
                    return false;
                }
                if full_sym_shown {
                    if let Some(ref sym) = sym_info {
                        if lo >= sym.sym_start.saturating_sub(10) && hi <= sym.sym_end {
                            return false;
                        }
                    }
                }
                true
            })
            .collect();

        blocks.push(RenderedBlock {
            header,
            body,
            extra_ranges: uncovered_extras,
        });
        pending_suffixes.push(PendingHeaderSuffix {
            path: pb.path.to_string(),
            symbol: sym_info.map(|s| (s, rendered_windows.clone())),
            forwarder: forwarder_target,
        });
        if !shown_file_order.iter().any(|p| p == pb.path) {
            shown_file_order.push(pb.path.to_string());
        }
        printed_ranges
            .entry(pb.path.to_string())
            .or_default()
            .extend(rendered_windows);
    }

    // Append `[full symbol: ...]` (unless already covered across all blocks of this file)
    // before `[possible forwarder -> calls ...]`, preserving exact suffix ordering.
    for (block, suffix) in blocks.iter_mut().zip(pending_suffixes) {
        if let Some((sym, rwins)) = suffix.symbol {
            let file_wins = printed_ranges
                .get(&suffix.path)
                .map(|w| merge_windows(w.clone(), 0))
                .unwrap_or_default();
            if !sym.is_fully_covered_by(&rwins) && !sym.is_fully_covered_by(&file_wins) {
                block
                    .header
                    .push_str(&sym.format_annotation_windows(&rwins));
            }
        }
        if let Some(target) = suffix.forwarder {
            let _ = write!(block.header, " [possible forwarder -> calls {target}]");
        }
    }

    RenderedBriefBlocks {
        blocks,
        shown_file_order,
        printed_ranges,
        demoted_refs,
        used_code_chars,
        had_budget_truncation,
    }
}

#[allow(clippy::too_many_arguments)]
fn append_leftover_functions(
    root: &Path,
    descriptions: &[DescriptionHits],
    stems: &HashSet<String>,
    outline_cache: &mut OutlineCache,
    lines_cache: &mut FileLinesCache,
    mut block_strs: Vec<String>,
    all_listed: &[String],
    shown_file_order: &[String],
    mut printed_ranges: HashMap<String, Vec<LineWindow>>,
    mut standard: String,
    mut cur_used_chars: usize,
    max_output_bytes: Option<usize>,
) -> String {
    let scored = score_descriptions(descriptions);
    let ranked = rank_scored_hits(&scored);
    let shown_refs: Vec<&str> = shown_file_order.iter().map(String::as_str).collect();
    let mut extras_added = 0usize;
    let mut seen_symbols: HashSet<(String, usize, usize)> = HashSet::new();

    for (_, _, hit) in ranked.into_iter().take(LEFTOVER_FILL_TOP_K) {
        if extras_added >= LEFTOVER_FILL_MAX_EXTRAS {
            break;
        }
        if is_visual_hit(hit) || hit.content.is_none() {
            continue;
        }
        if !shown_file_order.iter().any(|p| p == hit.path.as_str()) {
            continue;
        }
        let (h_lo, h_hi) = hit_bounds(hit);
        let Some(sym) = find_enclosing_symbol(
            Some(root),
            outline_cache,
            lines_cache,
            &hit.path,
            h_lo,
            h_hi,
        ) else {
            continue;
        };
        if !matches!(sym.kind.as_str(), "function" | "method") {
            continue;
        }
        let existing_ranges = printed_ranges
            .get(hit.path.as_str())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if covered_fraction(sym.sym_start, sym.sym_end, existing_ranges) >= 0.50 {
            continue;
        }
        let sym_key = (hit.path.clone(), sym.sym_start, sym.sym_end);
        if seen_symbols.contains(&sym_key) {
            continue;
        }
        let Some(fl) = lines_cache.get(root, &hit.path).filter(|l| !l.is_empty()) else {
            continue;
        };
        let t_lo = sym.sym_start.clamp(1, fl.len());
        let t_hi = sym.sym_end.clamp(t_lo, fl.len());
        let span = t_hi - t_lo + 1;
        let mut wh = hit.clone();
        wh.start_line = t_lo;
        wh.end_line = t_hi;
        wh.symbol = Some(sym.name.clone());
        wh.content = Some(fl[t_lo - 1..t_hi].join("\n"));

        let wc = measure_single_chars(&wh, stems, span, true);
        if wc == 0 || cur_used_chars.saturating_add(wc) > MAX_CODE_CHARS {
            continue;
        }
        let remaining_chars = MAX_CODE_CHARS.saturating_sub(cur_used_chars);
        let Some((s, e, mut body, body_chars)) =
            excerpt_with_budget(&wh, stems, span, true, remaining_chars)
        else {
            continue;
        };
        if s > t_lo || e < t_hi {
            continue;
        }
        if !body.ends_with("\n\n") {
            if !body.ends_with('\n') {
                body.push('\n');
            }
            body.push('\n');
        }
        let header =
            format_search_hit_header(&wh.path, s, e, wh.symbol.as_deref(), wh.score, wh.match_pct);
        let rendered_block = RenderedBlock {
            header,
            body,
            extra_ranges: Vec::new(),
        }
        .into_string();

        let mut cand_blocks = block_strs.clone();
        cand_blocks.push(rendered_block);
        let mut cand_printed = printed_ranges.clone();
        cand_printed
            .entry(hit.path.clone())
            .or_default()
            .push((s, e));
        let cand_printed_refs: HashMap<&str, Vec<(usize, usize)>> = cand_printed
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let cand_others =
            format_other_functions_section(root, &shown_refs, &cand_printed_refs, outline_cache);
        let cand_standard = assemble_brief_standard(&cand_blocks, all_listed, &cand_others);
        if max_output_bytes.is_some_and(|cap| cand_standard.len() > cap) {
            continue;
        }

        seen_symbols.insert(sym_key);
        block_strs = cand_blocks;
        printed_ranges = cand_printed;
        standard = cand_standard;
        cur_used_chars = cur_used_chars.saturating_add(body_chars);
        extras_added += 1;
    }

    standard
}

fn try_push_single<'a>(
    root: Option<&Path>,
    max_code_files: usize,
    hit: &'a SearchHit,
    selected: &mut Vec<PlannedCodeBlock<'a>>,
    outline_cache: &mut OutlineCache,
    lines_cache: &mut FileLinesCache,
) -> bool {
    let (h_lo, h_hi) = hit_bounds(hit);
    if selected
        .iter()
        .any(|b| b.path == hit.path.as_str() && b.covers_range(h_lo, h_hi))
    {
        return true;
    }
    let enclosing = find_enclosing_symbol(root, outline_cache, lines_cache, &hit.path, h_lo, h_hi);
    if let Some(ref sym) = enclosing {
        if let Some(existing) = selected
            .iter_mut()
            .find(|b| b.path == hit.path.as_str() && b.has_same_enclosing(sym))
        {
            existing.push_extra_uncovered(h_lo, h_hi);
            return true;
        }
    }
    if selected.len() < max_code_files {
        selected.push(PlannedCodeBlock {
            path: hit.path.as_str(),
            primary_hit: hit,
            secondary_hit: None,
            is_fused: false,
            enclosing,
            extra_match_ranges: Vec::new(),
        });
        return true;
    }
    false
}

fn harvest_extra_symbol_slices(
    root: Option<&Path>,
    descriptions: &[DescriptionHits],
    selected: &mut [PlannedCodeBlock<'_>],
    outline_cache: &mut OutlineCache,
    lines_cache: &mut FileLinesCache,
) {
    if root.is_none() || !selected.iter().any(|b| b.needs_more_of_symbol()) {
        return;
    }
    let scored = score_descriptions(descriptions);
    let ranked = rank_scored_hits(&scored);

    for (_, _, hit) in ranked {
        if is_visual_hit(hit) || hit.content.is_none() {
            continue;
        }
        let path = hit.path.as_str();
        let (h_lo, h_hi) = hit_bounds(hit);
        if selected
            .iter()
            .any(|b| b.path == path && b.covers_range(h_lo, h_hi))
        {
            continue;
        }
        let target_idx = selected
            .iter()
            .position(|b| {
                b.path == path
                    && b.needs_more_of_symbol()
                    && b.enclosing
                        .as_ref()
                        .is_some_and(|sym| sym.sym_start <= h_lo && h_hi <= sym.sym_end)
            })
            .or_else(|| {
                let hit_sym =
                    find_enclosing_symbol(root, outline_cache, lines_cache, path, h_lo, h_hi)?;
                selected.iter().position(|b| {
                    b.path == path && b.needs_more_of_symbol() && b.has_same_enclosing(&hit_sym)
                })
            });
        let Some(idx) = target_idx else {
            continue;
        };
        selected[idx].push_extra_uncovered(h_lo, h_hi);
    }
}

fn truncate_utf8_bytes(out: &mut String, max_bytes: usize) {
    if out.len() <= max_bytes {
        return;
    }
    let mut cut = max_bytes;
    while cut > 0 && !out.is_char_boundary(cut) {
        cut -= 1;
    }
    out.truncate(cut);
}

fn assemble_brief_standard(block_strs: &[String], all_listed: &[String], others: &str) -> String {
    let mut code = String::new();
    for block in block_strs {
        code.push_str(block);
    }
    if !all_listed.is_empty() {
        let mut listed = String::new();
        for line in all_listed {
            let _ = writeln!(listed, "{line}");
        }
        let _ = writeln!(code, "# More candidates, code not shown\n{listed}");
    }
    if !others.is_empty() {
        let _ = writeln!(code, "{others}");
    }
    let _ = writeln!(code, "{CHECK_NOTE}");
    code
}

fn assemble_brief_bounded(
    block_strs: &[String],
    all_listed: &[String],
    others: &str,
    cap: usize,
    reserve_check: usize,
) -> String {
    let body_cap = cap.saturating_sub(reserve_check);
    let mut out = String::new();
    let mut emitted_blocks = 0usize;

    for block in block_strs {
        if out.len() + block.len() <= body_cap {
            out.push_str(block);
            emitted_blocks += 1;
        } else {
            break;
        }
    }

    if emitted_blocks == 0 && !block_strs.is_empty() {
        let first = &block_strs[0];
        let marker = "... (truncated to byte limit)\n\n";
        let mut lines = first.lines();
        if let Some(header) = lines.next() {
            if header.len() + 1 + marker.len() <= body_cap {
                out.push_str(header);
                out.push('\n');
                for line in lines {
                    if out.len() + line.len() + 1 + marker.len() <= body_cap {
                        out.push_str(line);
                        out.push('\n');
                    } else {
                        break;
                    }
                }
                out.push_str(marker);
            } else {
                out.push_str(first);
                truncate_utf8_bytes(&mut out, body_cap);
            }
        }
    }

    if !all_listed.is_empty() {
        let hdr = "# More candidates, code not shown\n";
        let mut started = false;
        for line in all_listed {
            let extra = if started {
                line.len() + 2
            } else {
                hdr.len() + line.len() + 2
            };
            if out.len() + extra > body_cap {
                break;
            }
            if !started {
                out.push_str(hdr);
                started = true;
            }
            out.push_str(line);
            out.push('\n');
        }
        if started {
            out.push('\n');
        }
    }

    if let Some(rest) = others.strip_prefix("# Other functions in shown files\n") {
        let sec_hdr = "# Other functions in shown files\n";
        let mut sec_started = false;
        let mut pending_file: Option<&str> = None;
        let mut file_started = false;
        for line in rest.lines() {
            if !line.starts_with(' ') && line.ends_with(':') {
                pending_file = Some(line);
                file_started = false;
                continue;
            }
            if line.is_empty() {
                continue;
            }
            let prefix_len = (if sec_started { 0 } else { sec_hdr.len() })
                + (if file_started {
                    0
                } else {
                    pending_file.map_or(0, |f| f.len() + 1)
                });
            if out.len() + prefix_len + line.len() + 2 > body_cap {
                break;
            }
            if !sec_started {
                out.push_str(sec_hdr);
                sec_started = true;
            }
            if !file_started {
                if let Some(f) = pending_file {
                    out.push_str(f);
                    out.push('\n');
                    file_started = true;
                }
            }
            out.push_str(line);
            out.push('\n');
        }
        if sec_started {
            out.push('\n');
        }
    }

    if reserve_check > 0 && out.len() + CHECK_NOTE.len() < cap {
        let _ = writeln!(out, "{CHECK_NOTE}");
    }
    truncate_utf8_bytes(&mut out, cap);
    out
}

#[cfg(test)]
fn render_brief_inner(
    root: Option<&Path>,
    descriptions: &[DescriptionHits],
    cfg: BriefMergeConfig,
) -> String {
    render_brief_inner_with_options(root, descriptions, cfg, BriefRenderOptions::default())
}

fn render_brief_inner_with_options(
    root: Option<&Path>,
    descriptions: &[DescriptionHits],
    cfg: BriefMergeConfig,
    opts: BriefRenderOptions,
) -> String {
    let mut outline_cache = OutlineCache::default();
    let mut lines_cache = FileLinesCache::default();
    let stems = word_stems(descriptions);
    let mut selected: Vec<PlannedCodeBlock<'_>> = Vec::new();
    let mut listed_lines: Vec<String> = Vec::new();
    let mut listed_count = 0usize;

    if cfg.is_single_per_file() {
        let merged = merge_hits_with_config(descriptions, cfg);
        if merged.is_empty() {
            return "No results. Try other words, or `smgrep -r` with a name or literal text.\n"
                .into();
        }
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
                listed_lines.push(header);
                continue;
            }
            if !try_push_single(
                root,
                cfg.code_files,
                hit,
                &mut selected,
                &mut outline_cache,
                &mut lines_cache,
            ) {
                listed_lines.push(one_line(hit));
            }
        }
    } else {
        let plan = select_brief_plan(descriptions, cfg);
        if plan.entries.is_empty() && plan.overflow.is_empty() {
            return "No results. Try other words, or `smgrep -r` with a name or literal text.\n"
                .into();
        }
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
                            listed_lines.push(header);
                            listed_count += 1;
                        }
                    }
                }
                PlannedEntry::Single(hit) => {
                    if !try_push_single(
                        root,
                        cfg.code_files,
                        hit,
                        &mut selected,
                        &mut outline_cache,
                        &mut lines_cache,
                    ) && listed_count < LISTED_FILES
                    {
                        listed_lines.push(one_line(hit));
                        listed_count += 1;
                    }
                }
                PlannedEntry::Fused { primary, secondary } => {
                    if selected.len() < cfg.code_files {
                        let (p_lo, p_hi) = hit_bounds(primary);
                        let (s_lo, s_hi) = hit_bounds(secondary);
                        let enclosing = find_enclosing_symbol(
                            root,
                            &mut outline_cache,
                            &mut lines_cache,
                            &primary.path,
                            p_lo.min(s_lo),
                            p_hi.max(s_hi),
                        );
                        selected.push(PlannedCodeBlock {
                            path: primary.path.as_str(),
                            primary_hit: primary,
                            secondary_hit: Some(secondary),
                            is_fused: true,
                            enclosing,
                            extra_match_ranges: Vec::new(),
                        });
                    } else if listed_count < LISTED_FILES {
                        listed_lines.push(one_line(primary));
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
                    listed_lines.push(header);
                    listed_count += 1;
                }
                continue;
            }
            if !try_push_single(
                root,
                cfg.code_files,
                hit,
                &mut selected,
                &mut outline_cache,
                &mut lines_cache,
            ) {
                if listed_count < LISTED_FILES {
                    listed_lines.push(one_line(hit));
                    listed_count += 1;
                } else {
                    break;
                }
            }
        }
    }

    if !cfg.is_single_per_file() {
        harvest_extra_symbol_slices(
            root,
            descriptions,
            &mut selected,
            &mut outline_cache,
            &mut lines_cache,
        );
    }

    let query_project_symbols: HashSet<&str> = descriptions
        .iter()
        .flat_map(|d| d.searches.iter())
        .flat_map(|hits| hits.iter())
        .filter(|h| !is_test_path(&h.path))
        .filter(|h| matches!(h.kind.as_deref(), Some("function" | "method")))
        .filter_map(|h| h.symbol.as_deref())
        .filter(|s| !s.trim().is_empty() && !is_test_symbol_name(s))
        .collect();

    let selected_backup = opts.max_output_bytes.map(|_| selected.clone());
    let render_pass = |sel: Vec<PlannedCodeBlock<'_>>,
                       budget: usize,
                       outline_cache: &mut OutlineCache,
                       lines_cache: &mut FileLinesCache| {
        let rendered = render_planned_blocks(
            root,
            sel,
            cfg,
            &stems,
            &query_project_symbols,
            outline_cache,
            lines_cache,
            budget,
        );
        let block_strs: Vec<String> = rendered
            .blocks
            .into_iter()
            .map(RenderedBlock::into_string)
            .collect();
        let keep_overflow = LISTED_FILES.saturating_sub(rendered.demoted_refs.len());
        let mut all_listed = rendered.demoted_refs;
        all_listed.extend(listed_lines.iter().take(keep_overflow).cloned());
        let others = if let Some(r) = root {
            let shown_refs: Vec<&str> = rendered
                .shown_file_order
                .iter()
                .map(String::as_str)
                .collect();
            let printed_refs: HashMap<&str, Vec<(usize, usize)>> = rendered
                .printed_ranges
                .iter()
                .map(|(k, v)| (k.as_str(), v.clone()))
                .collect();
            format_other_functions_section(r, &shown_refs, &printed_refs, outline_cache)
        } else {
            String::new()
        };
        (
            block_strs,
            all_listed,
            others,
            rendered.shown_file_order,
            rendered.printed_ranges,
            rendered.used_code_chars,
            rendered.had_budget_truncation,
        )
    };

    let (
        block_strs,
        all_listed,
        others,
        shown_file_order,
        printed_ranges,
        used_code_chars,
        had_budget_truncation,
    ) = render_pass(
        selected,
        MAX_CODE_CHARS,
        &mut outline_cache,
        &mut lines_cache,
    );
    let mut standard = assemble_brief_standard(&block_strs, &all_listed, &others);
    if opts
        .max_output_bytes
        .is_none_or(|cap| standard.len() <= cap)
    {
        if cfg.exp_leftover_fill
            && !cfg.is_single_per_file()
            && !had_budget_truncation
            && used_code_chars < MAX_CODE_CHARS
            && !shown_file_order.is_empty()
        {
            if let Some(r) = root {
                standard = append_leftover_functions(
                    r,
                    descriptions,
                    &stems,
                    &mut outline_cache,
                    &mut lines_cache,
                    block_strs,
                    &all_listed,
                    &shown_file_order,
                    printed_ranges,
                    standard,
                    used_code_chars,
                    opts.max_output_bytes,
                );
            }
        }
        return standard;
    }
    let Some(cap) = opts.max_output_bytes else {
        return standard;
    };

    let reserve_check = if cap >= CHECK_NOTE.len() + 256 {
        CHECK_NOTE.len() + 1
    } else {
        0
    };
    let body_cap = cap.saturating_sub(reserve_check);
    let std_blocks_bytes: usize = block_strs.iter().map(String::len).sum();
    if std_blocks_bytes <= body_cap {
        return assemble_brief_bounded(&block_strs, &all_listed, &others, cap, reserve_check);
    }

    let selected_backup = selected_backup.unwrap_or_default();
    let overhead = if cap <= 1200 {
        reserve_check + 200
    } else {
        (cap / 6).clamp(600, 1800)
    };
    let mut code_budget = cap.saturating_sub(overhead).clamp(200, MAX_CODE_CHARS);
    let mut final_pass = (block_strs, all_listed, others);
    for attempt in 0..3 {
        let pass = render_pass(
            selected_backup.clone(),
            code_budget,
            &mut outline_cache,
            &mut lines_cache,
        );
        let pass_blocks_bytes: usize = pass.0.iter().map(String::len).sum();
        final_pass = (pass.0, pass.1, pass.2);
        if pass_blocks_bytes <= body_cap || code_budget <= 128 || attempt == 2 {
            break;
        }
        let excess = pass_blocks_bytes
            .saturating_sub(body_cap)
            .saturating_add(256);
        code_budget = code_budget.saturating_sub(excess).max(128);
    }

    assemble_brief_bounded(
        &final_pass.0,
        &final_pass.1,
        &final_pass.2,
        cap,
        reserve_check,
    )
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
        // Block 0 fits fully (~10k chars); blocks 1..4 are demoted to # More candidates (whole-or-ref).
        assert_eq!(code_section.matches(") (90.0%)\n").count(), 1, "{out}");
        assert!(
            out.contains("# More candidates, code not shown\n./src/w1.rs:"),
            "{out}"
        );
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
        // Block 0 fits whole (~10k chars); remaining blocks are demoted cleanly to # More candidates.
        assert_eq!(code_section.matches(") (90.0%)\n").count(), 1, "{out}");
        assert!(
            out.contains("# More candidates, code not shown\n./src/w0.rs:"),
            "{out}"
        );
        assert!(code_section.matches('é').count() <= MAX_CODE_CHARS);

        // Fused adjacent wide block > MAX_CODE_CHARS as top-1 truncates with omitted marker.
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
        assert!(
            code_fused.contains("omitted — budget)"),
            "oversized top-1 fused block must truncate with omitted marker:\n{out_fused}"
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

        // Verify 64, 65, 126, and 151 lines in top-2 slots render in full with doc comments.
        for (len, expect_start, expect_end) in
            [(64, 1, 64), (65, 1, 65), (126, 1, 126), (151, 1, 151)]
        {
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
            assert!(
                !out.contains("omitted"),
                "len={len} unexpectedly omitted:\n{out}"
            );
        }
    }

    #[test]
    fn budget_overflow_demotes_tail_blocks_whole_or_ref_and_truncates_oversized_top1() {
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
            code_section.contains("./src/third.rs:1-10"),
            "third block that fits in remaining budget must render whole:\n{out}"
        );
        assert!(
            out.contains("# More candidates, code not shown\n./src/second.rs:1-60 (60L)"),
            "second block that does not fit whole must demote to reference:\n{out}"
        );

        let giant = [asked(
            "x",
            vec![vec![hit("src/giant.rs", 1, &make_wide(100, 'z'))]],
        )];
        let out_g = render_brief_inner(None, &giant, BriefMergeConfig::default());
        assert!(
            out_g.contains("./src/giant.rs:1-") && out_g.contains("omitted — budget)"),
            "oversized top-1 must truncate with omitted marker instead of demoting:\n{out_g}"
        );
    }

    #[test]
    fn fused_top_block_keeps_preamble_uncapped_and_handles_budget() {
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
        // Primary 1..=60 + adjacent secondary 66..=130 (gap=5) => merged 1..=130 renders whole.
        let out = render_brief_inner(
            Some(&dir),
            &[asked("f_125", vec![vec![mk(1, 60), mk(66, 130)]])],
            BriefMergeConfig::default(),
        );
        assert!(out.contains("./f.rs:1-130 (130L)"), "{out}");
        assert!(
            out.contains("1 | /// Header doc comment for fused primary."),
            "{out}"
        );
        assert!(!out.contains("omitted"), "{out}");

        // Budget overflow on fused block > 16k still truncates top-1 and demotes other.rs.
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
            out_b.contains("# More candidates, code not shown\n./other.rs:1-60 (60L)"),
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
            "must emit only 1 code block for same giant function:\n{code_section}"
        );
        assert!(
            code_section.contains("... (280 lines omitted: lines 220-499)"),
            "stitched giant hits must bridge with explicit gap marker:\n{code_section}"
        );
        assert!(
            code_section.contains("./other.rs:"),
            "other file must still be shown:\n{code_section}"
        );
        assert!(
            code_section.contains("[full symbol: giant_fn lines 120-1119"),
            "partial stitched giant must still emit [full symbol:]:\n{code_section}"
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

        let explicit_cfg = BriefMergeConfig {
            tail_excerpt_explicit: true,
            tail_excerpt_lines: 30,
            ..BriefMergeConfig::default()
        };
        let out_exp = render_brief_inner(None, &found, explicit_cfg);
        assert!(
            out_exp.contains("./src/b3.rs:") && out_exp.contains("(30L)"),
            "explicit tail_excerpt_lines=30 must cap b3.rs:\n{out_exp}"
        );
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

    fn make_temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "smgrep-brief-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_rust_fn_file(
        prefix_lines: usize,
        fn_name: &str,
        total_fn_lines: usize,
        body_marker: Option<(usize, &str)>,
    ) -> Vec<String> {
        let mut lines = Vec::new();
        for i in 1..=prefix_lines {
            lines.push(format!("// pad {i}"));
        }
        lines.push(format!("pub fn {fn_name}() {{"));
        let body_count = total_fn_lines.saturating_sub(2);
        for i in 1..=body_count {
            if let Some((offset, marker)) = body_marker {
                if i == offset {
                    lines.push(format!("    let {marker} = {i};"));
                    continue;
                }
            }
            lines.push(format!("    let s_{i} = {i};"));
        }
        lines.push("}".to_string());
        lines
    }

    fn assert_header_matches_lines_and_omissions(output: &str, files: &HashMap<&str, Vec<String>>) {
        let code_sec = output
            .split("# More candidates, code not shown")
            .next()
            .unwrap()
            .split("# Other functions in shown files")
            .next()
            .unwrap();
        let mut cur_path: Option<String> = None;
        let mut h_start = 0usize;
        let mut h_end = 0usize;
        let mut printed: Vec<usize> = Vec::new();
        let mut internal_omitted: Vec<(usize, usize)> = Vec::new();
        let mut trailing_omitted: Option<(usize, usize, usize)> = None;

        let flush = |path: &str,
                     hs: usize,
                     he: usize,
                     printed: &[usize],
                     internal: &[(usize, usize)],
                     trailing: Option<(usize, usize, usize)>| {
            let file_lines = files
                .get(path)
                .unwrap_or_else(|| panic!("missing fixture file '{path}'"));
            assert!(
                !printed.is_empty(),
                "block {path}:{hs}-{he} printed 0 lines"
            );
            for pair in printed.windows(2) {
                assert!(
                    pair[0] < pair[1],
                    "block {path}:{hs}-{he} line numbers not strictly ascending: {printed:?}"
                );
            }
            assert!(
                printed[0] >= hs && *printed.last().unwrap() <= he,
                "block {path}:{hs}-{he} printed outside header range: {printed:?}"
            );
            for ln in hs..=he {
                let text = file_lines.get(ln - 1).map(String::as_str).unwrap_or("");
                if text.trim().is_empty() {
                    continue;
                }
                let in_printed = printed.binary_search(&ln).is_ok();
                let in_gap = internal.iter().any(|&(a, b)| ln >= a && ln <= b);
                assert!(
                    in_printed ^ in_gap,
                    "block {path}:{hs}-{he} line {ln} ('{text}') invariant broken: in_printed={in_printed}, in_gap={in_gap}"
                );
            }
            if let Some((cnt, t_lo, t_hi)) = trailing {
                assert_eq!(
                    t_lo,
                    he + 1,
                    "block {path}:{hs}-{he} trailing omission must start at {}, got {t_lo}",
                    he + 1
                );
                assert_eq!(
                    cnt,
                    t_hi - t_lo + 1,
                    "block {path}:{hs}-{he} trailing omission count mismatch: {cnt} vs {t_lo}-{t_hi}"
                );
            }
        };

        for line in code_sec.lines() {
            let s = line.trim();
            if s.starts_with("./") && s.contains(':') && s.contains("L)") {
                if let Some(p) = cur_path.take() {
                    flush(
                        &p,
                        h_start,
                        h_end,
                        &printed,
                        &internal_omitted,
                        trailing_omitted,
                    );
                }
                let after_dot = s.strip_prefix("./").unwrap();
                let (path_part, rest) = after_dot.split_once(':').unwrap();
                let (range_part, rest2) = rest.split_once(' ').unwrap();
                let (s_str, e_str) = range_part.split_once('-').unwrap();
                h_start = s_str.parse().unwrap();
                h_end = e_str.parse().unwrap();
                let len_tok = rest2.strip_prefix('(').unwrap().split_once("L)").unwrap().0;
                let h_len: usize = len_tok.parse().unwrap();
                assert_eq!(
                    h_len,
                    h_end - h_start + 1,
                    "header span mismatch on line: {s}"
                );
                cur_path = Some(path_part.to_string());
                printed.clear();
                internal_omitted.clear();
                trailing_omitted = None;
                continue;
            }
            if cur_path.is_none() {
                continue;
            }
            if let Some((num_part, _)) = line.split_once(" | ") {
                if let Ok(ln) = num_part.trim().parse::<usize>() {
                    printed.push(ln);
                    continue;
                }
            }
            if s.starts_with("... (") {
                let inner = s.strip_prefix("... (").unwrap();
                let cnt: usize = inner.split_once(' ').unwrap().0.parse().unwrap();
                if let Some((_, r_str)) = s.split_once(": lines ") {
                    let (a_str, b_str) = r_str.trim_end_matches(')').split_once('-').unwrap();
                    let a: usize = a_str.parse().unwrap();
                    let b: usize = b_str.parse().unwrap();
                    assert_eq!(cnt, b - a + 1, "internal gap count mismatch: {s}");
                    internal_omitted.push((a, b));
                } else if let Some((_, tail_ref)) = s.split_once("continues at ./") {
                    let (_, r_str) = tail_ref.split_once(':').unwrap();
                    let r_clean = r_str.trim_end_matches(')');
                    let (a, b) = if let Some((a_s, b_s)) = r_clean.split_once('-') {
                        (
                            a_s.parse::<usize>()
                                .unwrap_or_else(|e| panic!("bad tail start in '{s}': {e}")),
                            b_s.parse::<usize>()
                                .unwrap_or_else(|e| panic!("bad tail end in '{s}': {e}")),
                        )
                    } else {
                        let single = r_clean
                            .parse::<usize>()
                            .unwrap_or_else(|e| panic!("bad tail line in '{s}': {e}"));
                        (single, single)
                    };
                    trailing_omitted = Some((cnt, a, b));
                }
            }
        }
        if let Some(p) = cur_path.take() {
            flush(
                &p,
                h_start,
                h_end,
                &printed,
                &internal_omitted,
                trailing_omitted,
            );
        }
    }

    #[test]
    fn twopass_expands_154l_and_176l_sliced_symbols_before_printing() {
        let dir = make_temp_dir("twopass-expand");
        let f154 = make_rust_fn_file(9, "chunk_ast_like", 154, Some((150, "tail_done_154")));
        let f176 = make_rust_fn_file(9, "rename_with_rollback", 176, Some((150, "rollback_loop")));
        let f240 = make_rust_fn_file(9, "giant_rollback_fn", 240, Some((210, "rollback_240")));
        let sib = make_rust_fn_file(0, "short_helper", 10, None);

        std::fs::write(dir.join("c154.rs"), f154.join("\n")).unwrap();
        std::fs::write(dir.join("r176.rs"), f176.join("\n")).unwrap();
        std::fs::write(dir.join("g240.rs"), f240.join("\n")).unwrap();
        std::fs::write(dir.join("sib.rs"), sib.join("\n")).unwrap();

        let slice = |path: &str, sym: &str, lines: &[String], lo: usize, hi: usize| SearchHit {
            path: path.into(),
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

        // Fixture 1: 154L function from 50L head slice.
        let out_154 = render_brief_with_root(
            &dir,
            &[asked(
                "chunk_ast_like",
                vec![vec![
                    slice("c154.rs", "chunk_ast_like", &f154, 10, 59),
                    slice("sib.rs", "short_helper", &sib, 1, 10),
                ]],
            )],
        );
        assert!(
            out_154.contains("./c154.rs:10-163 (154L)"),
            "154L fn must expand in full from 50L slice:\n{out_154}"
        );
        assert!(
            out_154.contains("tail_done_154"),
            "154L tail marker missing:\n{out_154}"
        );
        assert!(
            !out_154.contains("full symbol:"),
            "154L complete fn must not emit truncation warning:\n{out_154}"
        );

        // Fixture 2: 176L function with head + rollback slices.
        let out_176 = render_brief_with_root(
            &dir,
            &[asked(
                "rename_with_rollback",
                vec![vec![
                    slice("r176.rs", "rename_with_rollback", &f176, 10, 73),
                    slice("sib.rs", "short_helper", &sib, 1, 10),
                    slice("r176.rs", "rename_with_rollback", &f176, 121, 185),
                ]],
            )],
        );
        assert!(
            out_176.contains("./r176.rs:10-185 (176L)"),
            "176L fn must expand in full:\n{out_176}"
        );
        assert!(
            out_176.contains("rollback_loop"),
            "176L rollback marker missing:\n{out_176}"
        );
        assert!(
            !out_176.contains("[match extra:"),
            "176L fully shown fn must not emit [match extra:]:\n{out_176}"
        );

        // Fixture 3: 240L function expands in full when whole_cost <= MAX_CODE_CHARS.
        let out_240 = render_brief_with_root(
            &dir,
            &[asked(
                "giant_rollback_fn",
                vec![vec![
                    slice("g240.rs", "giant_rollback_fn", &f240, 10, 64),
                    slice("sib.rs", "short_helper", &sib, 1, 10),
                    slice("g240.rs", "giant_rollback_fn", &f240, 180, 239),
                ]],
            )],
        );
        let code_240 = out_240
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        assert_eq!(
            code_240.matches("./g240.rs:").count(),
            1,
            "240L fn must emit exactly 1 block:\n{code_240}"
        );
        assert!(
            code_240.contains("./g240.rs:10-249 (240L)"),
            "240L fn fitting in budget must expand whole:\n{code_240}"
        );
        assert!(
            code_240.contains("rollback_240"),
            "240L rollback marker missing:\n{code_240}"
        );
        assert!(
            !code_240.contains("full symbol:") && !code_240.contains("[match extra:"),
            "fully expanded 240L fn must not emit partial tags:\n{code_240}"
        );

        // Fixture 4: >16k dense 240L function falls back to stitched windows with gap marker.
        let pad = "p".repeat(65);
        let mut d240: Vec<String> = (1..=9).map(|i| format!("// pad {i}")).collect();
        d240.push("pub fn dense_240() {".to_string());
        for i in 1..=238 {
            if i == 210 {
                d240.push(format!("    let dense_rb_{pad} = {i};"));
            } else {
                d240.push(format!("    let d_{i:03} = \"{pad}_{i:03}\";"));
            }
        }
        d240.push("}".to_string());
        std::fs::write(dir.join("d240.rs"), d240.join("\n")).unwrap();
        let out_d240 = render_brief_with_root(
            &dir,
            &[asked(
                "dense_240",
                vec![vec![
                    slice("d240.rs", "dense_240", &d240, 10, 64),
                    slice("sib.rs", "short_helper", &sib, 1, 10),
                    slice("d240.rs", "dense_240", &d240, 180, 239),
                ]],
            )],
        );
        assert!(
            out_d240.contains("... (115 lines omitted: lines 65-179)")
                && out_d240.contains("dense_rb_"),
            "dense >16k fn must fall back to stitched windows:\n{out_d240}"
        );

        let mut files = HashMap::new();
        files.insert("c154.rs", f154);
        files.insert("r176.rs", f176);
        files.insert("g240.rs", f240);
        files.insert("d240.rs", d240);
        files.insert("sib.rs", sib);
        assert_header_matches_lines_and_omissions(&out_154, &files);
        assert_header_matches_lines_and_omissions(&out_176, &files);
        assert_header_matches_lines_and_omissions(&out_240, &files);
        assert_header_matches_lines_and_omissions(&out_d240, &files);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn twopass_redistributes_tail_surplus_above_100l_without_cap() {
        let dir = make_temp_dir("twopass-tail-110");
        let b1 = make_rust_fn_file(0, "fn_b1", 64, None);
        let b2 = make_rust_fn_file(0, "fn_b2", 65, None);
        let b3 = make_rust_fn_file(0, "fn_b3_98", 98, Some((95, "b3_end_98")));
        let b4 = make_rust_fn_file(0, "fn_b4_110", 110, Some((107, "b4_end_110")));
        let b5 = make_rust_fn_file(0, "fn_b5_16", 16, None);

        for (name, lines) in [
            ("b1.rs", &b1),
            ("b2.rs", &b2),
            ("b3.rs", &b3),
            ("b4.rs", &b4),
            ("b5.rs", &b5),
        ] {
            std::fs::write(dir.join(name), lines.join("\n")).unwrap();
        }

        let mk = |name: &str, sym: &str, lines: &[String]| SearchHit {
            path: name.into(),
            start_line: 1,
            end_line: lines.len(),
            symbol: Some(sym.into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(lines.join("\n")),
        };
        let found = [asked(
            "tail surplus",
            vec![vec![
                mk("b1.rs", "fn_b1", &b1),
                mk("b2.rs", "fn_b2", &b2),
                mk("b3.rs", "fn_b3_98", &b3),
                mk("b4.rs", "fn_b4_110", &b4),
                mk("b5.rs", "fn_b5_16", &b5),
            ]],
        )];

        let out = render_brief_with_root(&dir, &found);
        assert!(
            out.contains("./b3.rs:1-98 (98L)") && out.contains("b3_end_98"),
            "B3 must print all 98L:\n{out}"
        );
        assert!(
            out.contains("./b4.rs:1-110 (110L)") && out.contains("b4_end_110"),
            "B4 must print all 110L without 100L cap:\n{out}"
        );
        assert!(
            !out.contains("omitted"),
            "no lines should be omitted when total fits inside MAX_CODE_CHARS:\n{out}"
        );

        let explicit_cfg = BriefMergeConfig {
            tail_excerpt_explicit: true,
            tail_excerpt_lines: 30,
            ..BriefMergeConfig::default()
        };
        let out_exp = render_brief_inner(Some(&dir), &found, explicit_cfg);
        assert!(
            out_exp.contains("(30L) [fn_b3_98]") && out_exp.contains("(30L) [fn_b4_110]"),
            "explicit tail_excerpt_lines=30 must still cap B3-B5:\n{out_exp}"
        );

        let mut files = HashMap::new();
        files.insert("b1.rs", b1);
        files.insert("b2.rs", b2);
        files.insert("b3.rs", b3);
        files.insert("b4.rs", b4);
        files.insert("b5.rs", b5);
        assert_header_matches_lines_and_omissions(&out, &files);
        assert_header_matches_lines_and_omissions(&out_exp, &files);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn header_interval_matches_printed_lines_and_declared_omissions_invariant() {
        let dir = make_temp_dir("header-invariant");
        let (giant_dir, giant_lines) = make_1000_line_rs_file();
        let h_giant = hit_slice("giant.rs", &giant_lines, 120, 269);
        let out_giant =
            render_brief_with_root(&giant_dir, &[asked("giant_fn", vec![vec![h_giant]])]);
        let mut g_files = HashMap::new();
        g_files.insert("giant.rs", giant_lines);
        assert_header_matches_lines_and_omissions(&out_giant, &g_files);

        // Tight budget truncation check: 5 x 140L long lines > MAX_CODE_CHARS.
        let mut tight_owned: Vec<(String, Vec<String>)> = Vec::new();
        let mut hits = Vec::new();
        let long_pad = "x".repeat(90);
        for i in 1..=5 {
            let fname = format!("t{i}.rs");
            let mut lines = vec![format!("pub fn tight_{i}() {{")];
            for j in 1..=138 {
                lines.push(format!("    let v_{j} = \"{long_pad}_{j}\";"));
            }
            lines.push("}".to_string());
            std::fs::write(dir.join(&fname), lines.join("\n")).unwrap();
            hits.push(SearchHit {
                path: fname.clone(),
                start_line: 1,
                end_line: lines.len(),
                symbol: Some(format!("tight_{i}")),
                kind: Some("function".into()),
                signature: None,
                score: 0.9,
                match_pct: Some(90.0),
                snippet: None,
                content: Some(lines.join("\n")),
            });
            tight_owned.push((fname, lines));
        }
        let tight_files: HashMap<&str, Vec<String>> = tight_owned
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let out_tight = render_brief_with_root(&dir, &[asked("tight", vec![hits])]);
        assert_header_matches_lines_and_omissions(&out_tight, &tight_files);

        let _ = std::fs::remove_dir_all(&giant_dir);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn forwarder_hint_flags_single_call_project_wrapper_without_changing_rank() {
        let dir = make_temp_dir("forwarder-single-call");
        let patch_rs = [
            "pub fn patch_file(path: &str, old: &str, new: &str) -> bool {",
            "    patch_file_with_hook(",
            "        path,",
            "        old,",
            "        new,",
            "        None,",
            "    )",
            "}",
            "",
            "pub fn patch_file_with_hook(",
            "    path: &str,",
            "    old: &str,",
            "    new: &str,",
            "    hook: Option<&str>,",
            ") -> bool {",
            "    if hook.is_some() {",
            "        return false;",
            "    }",
            "    old != new && !path.is_empty()",
            "}",
        ]
        .join("\n");
        let mcp_rs = [
            "async fn lsp_refs(&self, root: &str, path: &str, sym: &str) -> bool {",
            "    self.daemon",
            "        .lsp_refs(root, path, sym)",
            "        .await",
            "}",
            "",
            "async fn inner_placeholder(&self) -> bool {",
            "    if true {",
            "        return false;",
            "    }",
            "    true",
            "}",
        ]
        .join("\n");
        let engine_lib = [
            "pub fn regex_sync(&self, pattern: &str) -> bool {",
            "    regex_search::regex_search(pattern)",
            "}",
        ]
        .join("\n");
        let regex_rs = [
            "pub fn regex_search(pattern: &str) -> bool {",
            "    if pattern.is_empty() {",
            "        return false;",
            "    }",
            "    true",
            "}",
        ]
        .join("\n");
        let py_src = [
            "def wrapper(x):",
            "    return real_worker(x)",
            "",
            "def real_worker(x):",
            "    if x:",
            "        return x",
            "    return 0",
        ]
        .join("\n");
        let ts_src = [
            "export async function runWrap(x: string) {",
            "    return await realWorker(x);",
            "}",
            "",
            "export async function realWorker(x: string) {",
            "    if (x.length === 0) {",
            "        return '';",
            "    }",
            "    return x;",
            "}",
        ]
        .join("\n");
        std::fs::write(dir.join("patch.rs"), &patch_rs).unwrap();
        std::fs::write(dir.join("mcp.rs"), &mcp_rs).unwrap();
        std::fs::write(dir.join("lib.rs"), &engine_lib).unwrap();
        std::fs::write(dir.join("regex.rs"), &regex_rs).unwrap();
        std::fs::write(dir.join("wrap.py"), &py_src).unwrap();
        std::fs::write(dir.join("wrap.ts"), &ts_src).unwrap();

        let mk = |path: &str, sym: &str, kind: &str, text: &str, lo: usize, hi: usize, sc: f32| {
            let content = text
                .lines()
                .skip(lo - 1)
                .take(hi - lo + 1)
                .collect::<Vec<_>>()
                .join("\n");
            SearchHit {
                path: path.into(),
                start_line: lo,
                end_line: hi,
                symbol: Some(sym.into()),
                kind: Some(kind.into()),
                signature: None,
                score: sc,
                match_pct: Some(sc * 100.0),
                snippet: None,
                content: Some(content),
            }
        };

        let out = render_brief_with_root(
            &dir,
            &[asked(
                "delegate",
                vec![vec![
                    mk("patch.rs", "patch_file", "function", &patch_rs, 1, 8, 0.99),
                    mk("mcp.rs", "lsp_refs", "method", &mcp_rs, 1, 5, 0.98),
                    mk("lib.rs", "regex_sync", "method", &engine_lib, 1, 3, 0.97),
                    mk("wrap.py", "wrapper", "function", &py_src, 1, 2, 0.96),
                    mk("wrap.ts", "runWrap", "function", &ts_src, 1, 3, 0.95),
                    mk(
                        "regex.rs",
                        "regex_search",
                        "function",
                        &regex_rs,
                        1,
                        6,
                        0.50,
                    ),
                ]],
            )],
        );
        let _ = std::fs::remove_dir_all(&dir);

        let p_patch = out.find("./patch.rs:").expect("patch.rs rendered");
        let p_mcp = out.find("./mcp.rs:").expect("mcp.rs rendered");
        let p_lib = out.find("./lib.rs:").expect("lib.rs rendered");
        let p_py = out.find("./wrap.py:").expect("wrap.py rendered");
        let p_ts = out.find("./wrap.ts:").expect("wrap.ts rendered");
        assert!(
            p_patch < p_mcp && p_mcp < p_lib && p_lib < p_py && p_py < p_ts,
            "forwarder hint must not alter ranking:\n{out}"
        );
        assert!(
            out.contains("[possible forwarder -> calls patch_file_with_hook]"),
            "same-file Rust single-call wrapper must be flagged:\n{out}"
        );
        assert!(
            out.contains("[possible forwarder -> calls self.daemon.lsp_refs]"),
            "multi-line delegate-field same-name wrapper must normalize chain:\n{out}"
        );
        assert!(
            out.contains("[possible forwarder -> calls regex_search]"),
            "cross-file single-call wrapper targeting hit symbol must be flagged:\n{out}"
        );
        assert!(
            out.contains("[possible forwarder -> calls real_worker]"),
            "same-file Python single-call wrapper must be flagged:\n{out}"
        );
        assert!(
            out.contains("[possible forwarder -> calls realWorker]"),
            "same-file TypeScript async single-call wrapper must be flagged:\n{out}"
        );
    }

    #[test]
    fn forwarder_hint_skips_stdlib_tests_multicall_recursion_and_non_project_targets() {
        let known_all: HashSet<&str> = [
            "load",
            "new",
            "lock",
            "join",
            "is_secret_filename",
            "search_direct",
            "default_diag_limit",
            "helper_a",
            "helper_b",
            "foo",
            "bar",
            "rec",
            "real_fn",
            "lsp_refs",
            "inner_test_target",
        ]
        .into_iter()
        .collect();

        let check_skipped = |label: &str,
                             path: &str,
                             sym: &str,
                             kind: &str,
                             src: &str,
                             fl: Option<&[String]>,
                             start_line: usize| {
            let lines: Vec<&str> = src.lines().collect();
            let got = detect_possible_forwarder(
                path,
                &lines,
                Some(sym),
                Some(kind),
                fl,
                start_line,
                &known_all,
            );
            assert!(
                got.is_none(),
                "{label} must NOT be flagged as forwarder, got {got:?} for:\n{src}"
            );
        };

        check_skipped(
            "is_running -> is_some",
            "crates/smgrep-engine/src/watch.rs",
            "is_running",
            "method",
            "pub fn is_running(&self) -> bool {\n    self.debouncer.is_some()\n}",
            None,
            1,
        );
        check_skipped(
            "embedder_loads_total -> load (even when load is in known symbols)",
            "crates/smgrep-engine/src/daemon/pool.rs",
            "embedder_loads_total",
            "method",
            "pub fn embedder_loads_total(&self) -> u64 {\n    self.embedder_loads_total.load(Ordering::SeqCst)\n}",
            None,
            1,
        );
        check_skipped(
            "DiagOptions::default",
            "crates/smgrep-core/src/lib.rs",
            "default",
            "method",
            "fn default() -> Self {\n    Self { limit: default_diag_limit() }\n}",
            None,
            1,
        );
        for (name, body) in [
            ("new", "Widget::new(x)"),
            ("to_path_buf", "self.root.to_path_buf()"),
            ("lock", "self.mu.lock()"),
            ("join", "self.root.join(rel)"),
            ("var", "std::env::var(\"X\")"),
        ] {
            let src = format!("pub fn wrap_{name}(&self) {{\n    {body}\n}}");
            check_skipped(
                &format!("generic callee {name}"),
                "src/lib.rs",
                &format!("wrap_{name}"),
                "method",
                &src,
                None,
                1,
            );
        }
        check_skipped(
            "#[test] attribute inside slice",
            "src/lib.rs",
            "checks_behavior",
            "function",
            "#[test]\nfn checks_behavior() {\n    real_fn()\n}",
            None,
            1,
        );
        let tokio_fl: Vec<String> = [
            "#[tokio::test]",
            "async fn checks_async() {",
            "    real_fn().await",
            "}",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        check_skipped(
            "#[tokio::test] attribute immediately above start line",
            "src/lib.rs",
            "checks_async",
            "function",
            "async fn checks_async() {\n    real_fn().await\n}",
            Some(&tokio_fl),
            2,
        );
        let cfg_mod_fl: Vec<String> = [
            "pub fn real_fn() {}",
            "#[cfg(test)]",
            "mod tests {",
            "    fn local_helper() {",
            "        real_fn()",
            "    }",
            "}",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        check_skipped(
            "inside #[cfg(test)] mod tests",
            "src/lib.rs",
            "local_helper",
            "function",
            "    fn local_helper() {\n        real_fn()\n    }",
            Some(&cfg_mod_fl),
            4,
        );
        check_skipped(
            "tests/foo.rs path",
            "crates/smgrep-engine/tests/foo.rs",
            "wrap_real",
            "function",
            "fn wrap_real() {\n    real_fn()\n}",
            None,
            1,
        );
        check_skipped(
            "src/tests.rs path",
            "crates/smgrep-sandbox/src/tests.rs",
            "wrap_real",
            "function",
            "fn wrap_real() {\n    real_fn()\n}",
            None,
            1,
        );
        check_skipped(
            "test_ prefix name",
            "src/lib.rs",
            "test_wrap_real",
            "function",
            "fn test_wrap_real() {\n    real_fn()\n}",
            None,
            1,
        );
        check_skipped(
            "multi-call is_secret_rel_path",
            "crates/smgrep-engine/src/git.rs",
            "is_secret_rel_path",
            "function",
            "pub fn is_secret_rel_path(rel_path: &str) -> bool {\n    let fname = rel_path.rsplit('/').next().unwrap_or(rel_path);\n    is_secret_filename(fname)\n}",
            None,
            1,
        );
        check_skipped(
            "multi-call mcp:search",
            "crates/smgrep-mcp/src/lib.rs",
            "search",
            "method",
            "async fn search(&self, req: SearchReq) -> bool {\n    let res = self.runner.search_direct(req).await;\n    render_tool_result(res)\n}",
            None,
            1,
        );
        check_skipped(
            "nested call foo(bar())",
            "src/lib.rs",
            "wrap_nested",
            "function",
            "fn wrap_nested() {\n    foo(bar())\n}",
            None,
            1,
        );
        check_skipped(
            "direct recursion fn rec",
            "src/lib.rs",
            "rec",
            "function",
            "fn rec(n: usize) {\n    rec(n)\n}",
            None,
            1,
        );
        check_skipped(
            "direct self recursion self.rec",
            "src/lib.rs",
            "rec",
            "method",
            "fn rec(&self) {\n    self.rec()\n}",
            None,
            1,
        );
        check_skipped(
            "non-project callee external_lib_call",
            "src/lib.rs",
            "call_ext",
            "function",
            "fn call_ext(x: usize) {\n    external_lib_call(x)\n}",
            None,
            1,
        );
        check_skipped(
            "branching fn",
            "src/lib.rs",
            "check_branch",
            "function",
            "pub fn check_branch(x: bool) -> usize {\n    if x {\n        helper_a()\n    } else {\n        helper_b()\n    }\n}",
            None,
            1,
        );
        let long_fn = make_rust_fn_file(0, "long_delegator", 31, None).join("\n");
        check_skipped(
            ">30L fn",
            "src/lib.rs",
            "long_delegator",
            "function",
            &long_fn,
            None,
            1,
        );
        check_skipped(
            "struct definition",
            "src/lib.rs",
            "DirectSearchOpts",
            "struct",
            "pub struct DirectSearchOpts {\n    pub query: String,\n}",
            None,
            1,
        );
        // Also ensure Rust lifetimes do not break string stripping on a genuine single-call wrapper.
        let lifetime_src =
            "pub fn wrap_life<'a>(x: &'a str) -> &'a str {\n    real_fn(x)\n}".to_string();
        let life_lines: Vec<&str> = lifetime_src.lines().collect();
        assert_eq!(
            detect_possible_forwarder(
                "src/lib.rs",
                &life_lines,
                Some("wrap_life"),
                Some("function"),
                None,
                1,
                &known_all,
            )
            .as_deref(),
            Some("real_fn"),
            "Rust lifetime annotations must not confuse string stripping"
        );
    }

    #[test]
    fn forwarder_hint_repo_wide_precision_and_zero_test_or_stdlib_hits() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if !repo_root.join("crates").is_dir() {
            return;
        }

        fn collect_files(dir: &Path, exts: &[&str], out: &mut Vec<std::path::PathBuf>) {
            let Ok(rd) = std::fs::read_dir(dir) else {
                return;
            };
            let mut entries: Vec<_> = rd.flatten().collect();
            entries.sort_by_key(|e| e.file_name());
            for entry in entries {
                let p = entry.path();
                if p.is_dir() {
                    let name = entry.file_name();
                    if matches!(
                        name.to_str(),
                        Some(".git" | "target" | ".smgrep" | "node_modules" | ".closeout")
                    ) {
                        continue;
                    }
                    collect_files(&p, exts, out);
                } else if p
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| exts.contains(&e))
                {
                    out.push(p);
                }
            }
        }

        let mut files = Vec::new();
        collect_files(&repo_root.join("crates"), &["rs"], &mut files);
        collect_files(&repo_root.join("benchmarks"), &["py"], &mut files);
        collect_files(&repo_root.join("scripts"), &["py"], &mut files);

        struct RepoSym {
            rel: String,
            name: String,
            kind: String,
            start_line: usize,
            end_line: usize,
            is_test: bool,
        }

        let mut file_lines_map: HashMap<String, Vec<String>> = HashMap::new();
        let mut all_syms: Vec<RepoSym> = Vec::new();
        let mut same_file_prod_names: HashMap<String, HashSet<String>> = HashMap::new();
        let mut all_prod_names: HashSet<String> = HashSet::new();

        for abs in files {
            let rel = abs
                .strip_prefix(&repo_root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let lang = Language::from_path(&abs);
            let Ok(text) = std::fs::read_to_string(&abs) else {
                continue;
            };
            let Ok(outline) = extract_outline_from_str(lang, &text) else {
                continue;
            };
            let fl: Vec<String> = text.lines().map(str::to_string).collect();
            let cfg_ranges = cfg_test_mod_ranges(&fl);
            for s in outline {
                if !matches!(s.kind.as_str(), "function" | "method") {
                    continue;
                }
                let s_lo = s.start_line.clamp(1, fl.len().max(1));
                let s_hi = s.end_line.clamp(s_lo, fl.len().max(1));
                let slice: Vec<&str> = if fl.is_empty() {
                    Vec::new()
                } else {
                    fl[s_lo - 1..s_hi].iter().map(String::as_str).collect()
                };
                let is_test = is_test_path(&rel)
                    || is_test_symbol_name(&s.name)
                    || line_in_cfg_test_mod(s.start_line, &cfg_ranges)
                    || has_test_attr(&slice, Some(&fl), s.start_line);
                if !is_test {
                    same_file_prod_names
                        .entry(rel.clone())
                        .or_default()
                        .insert(s.name.clone());
                    all_prod_names.insert(s.name.clone());
                }
                all_syms.push(RepoSym {
                    rel: rel.clone(),
                    name: s.name,
                    kind: s.kind,
                    start_line: s.start_line,
                    end_line: s.end_line,
                    is_test,
                });
            }
            file_lines_map.insert(rel, fl);
        }

        let all_prod_refs: HashSet<&str> = all_prod_names.iter().map(String::as_str).collect();
        let forbidden_targets: HashSet<&str> = [
            "new",
            "to_path_buf",
            "lock",
            "join",
            "is_some",
            "load",
            "var",
            "is_some_and",
        ]
        .into_iter()
        .collect();

        let mut same_file_hits: Vec<(String, usize, usize, String, String, bool)> = Vec::new();
        let mut all_proj_hits: Vec<(String, usize, usize, String, String, bool)> = Vec::new();

        for sym in &all_syms {
            let fl = &file_lines_map[&sym.rel];
            if fl.is_empty() {
                continue;
            }
            let s_lo = sym.start_line.clamp(1, fl.len());
            let s_hi = sym.end_line.clamp(s_lo, fl.len());
            let slice: Vec<&str> = fl[s_lo - 1..s_hi].iter().map(String::as_str).collect();
            let sf_refs: HashSet<&str> = same_file_prod_names
                .get(&sym.rel)
                .map(|set| set.iter().map(String::as_str).collect())
                .unwrap_or_default();

            if let Some(target) = detect_possible_forwarder(
                &sym.rel,
                &slice,
                Some(sym.name.as_str()),
                Some(sym.kind.as_str()),
                Some(fl),
                s_lo,
                &sf_refs,
            ) {
                same_file_hits.push((
                    sym.rel.clone(),
                    sym.start_line,
                    sym.end_line,
                    sym.name.clone(),
                    target,
                    sym.is_test,
                ));
            }
            if let Some(target) = detect_possible_forwarder(
                &sym.rel,
                &slice,
                Some(sym.name.as_str()),
                Some(sym.kind.as_str()),
                Some(fl),
                s_lo,
                &all_prod_refs,
            ) {
                all_proj_hits.push((
                    sym.rel.clone(),
                    sym.start_line,
                    sym.end_line,
                    sym.name.clone(),
                    target,
                    sym.is_test,
                ));
            }
        }

        let total = all_syms.len();
        assert!(total > 1000, "expected full repo scan, got {total} symbols");

        let sf_ratio = same_file_hits.len() as f64 / total as f64;
        let all_ratio = all_proj_hits.len() as f64 / total as f64;
        println!(
            "repo_wide_forwarder_audit: total={total} same_file={}/{total} ({:.2}%) all_project={}/{total} ({:.2}%)",
            same_file_hits.len(),
            sf_ratio * 100.0,
            all_proj_hits.len(),
            all_ratio * 100.0
        );
        for (rel, lo, hi, name, target, _) in &all_proj_hits {
            println!("  ALL {rel}:{lo}-{hi} {name} -> {target}");
        }

        let test_hits = all_proj_hits.iter().filter(|h| h.5).count();
        assert_eq!(test_hits, 0, "test functions must never be flagged");
        for (rel, lo, _, name, target, _) in &all_proj_hits {
            let leaf = target.rsplit(['.', ':']).next().unwrap_or(target.as_str());
            assert!(
                !forbidden_targets.contains(leaf),
                "forbidden stdlib target {target:?} flagged on {rel}:{lo} {name}"
            );
            assert!(
                !(rel.ends_with("watch.rs") && name == "is_running"),
                "watch.rs::is_running must not be flagged"
            );
            assert!(
                !(rel.ends_with("pool.rs") && name == "embedder_loads_total"),
                "pool.rs::embedder_loads_total must not be flagged"
            );
            assert!(
                !(rel.ends_with("smgrep-core/src/lib.rs") && name == "default"),
                "smgrep-core/src/lib.rs::default must not be flagged"
            );
        }
        assert!(
            all_ratio <= 0.05,
            "all-project forwarder ratio {all_ratio:.4} exceeds 5.0% ({}/{total})",
            all_proj_hits.len()
        );
        assert!(
            sf_ratio <= 0.04,
            "same-file forwarder ratio {sf_ratio:.4} exceeds 4.0% ({}/{total})",
            same_file_hits.len()
        );
    }

    #[test]
    fn misaligned_chunk_detects_truncated_enclosing_symbol_via_geometry_and_clamps_lead_lo() {
        let dir = make_temp_dir("misaligned-geom");
        let mut lines: Vec<String> = Vec::new();
        // lines 1..=25: prev_fn (25L; chunk 17..=76 sees 9L tail 17..=25)
        lines.push("pub fn prev_fn() {".to_string());
        for i in 2..=24 {
            lines.push(format!("    let p_{i} = {i};"));
        }
        lines.push("}".to_string());
        // line 26: blank
        lines.push(String::new());
        // lines 27..=34: tiny_helper_a (8L)
        lines.push("fn tiny_helper_a() {".to_string());
        for i in 1..=6 {
            lines.push(format!("    let a_{i} = {i};"));
        }
        lines.push("}".to_string());
        // line 35: blank
        lines.push(String::new());
        // lines 36..=43: tiny_helper_b (8L)
        lines.push("fn tiny_helper_b() {".to_string());
        for i in 1..=6 {
            lines.push(format!("    let b_{i} = {i};"));
        }
        lines.push("}".to_string());
        // lines 44..=56: comments/padding (13L)
        for i in 44..=56 {
            lines.push(format!("// preamble comment {i}"));
        }
        assert_eq!(lines.len(), 56);
        // lines 57..=197: target_141l_fn (141L; chunk 17..=76 sees 20L head 57..=76)
        lines.push("pub fn target_141l_fn() {".to_string()); // line 57
        for i in 1..=139 {
            if i == 138 {
                lines.push("    let target_141l_tail = 195;".to_string()); // line 195
            } else {
                lines.push(format!("    let t_{i} = {i};"));
            }
        }
        lines.push("}".to_string()); // line 197
        assert_eq!(lines.len(), 197);
        // lines 198..=245: trailing comments/helpers past sym_end
        lines.push(String::new()); // line 198
        for i in 199..=245 {
            lines.push(format!("// trailing noise {i}"));
        }
        assert_eq!(lines.len(), 245);

        let src = lines.join("\n");
        std::fs::write(dir.join("misaligned.rs"), &src).unwrap();

        let syms = extract_outline_from_str(Language::Rust, &src).unwrap();
        let detected = most_specific_enclosing_symbol(&syms, 17, 76)
            .expect("expected Step 3 geometry to detect target_141l_fn");
        assert_eq!(detected.name, "target_141l_fn");
        assert_eq!((detected.start_line, detected.end_line), (57, 197));

        let misaligned_hit = SearchHit {
            path: "misaligned.rs".into(),
            start_line: 17,
            end_line: 76,
            symbol: Some("tiny_helper_b".into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(lines[16..76].join("\n")),
        };
        let out =
            render_brief_with_root(&dir, &[asked("target_141l_fn", vec![vec![misaligned_hit]])]);
        let code_sec = out
            .split("# More candidates, code not shown")
            .next()
            .unwrap()
            .split("# Other functions in shown files")
            .next()
            .unwrap();
        assert!(
            code_sec.contains("./misaligned.rs:57-197 (141L) [target_141l_fn]"),
            "expected clean expansion at sym_start=57 with enclosing symbol name:\n{code_sec}"
        );
        assert!(
            code_sec.contains("57 | pub fn target_141l_fn() {"),
            "missing line 57:\n{code_sec}"
        );
        assert!(
            code_sec.contains("target_141l_tail"),
            "missing tail marker:\n{code_sec}"
        );
        assert!(
            !code_sec
                .lines()
                .any(|l| l.trim_start().starts_with("17 | "))
                && !code_sec.contains("tiny_helper_a"),
            "unrelated leading lines must be dropped:\n{code_sec}"
        );
        assert!(
            !code_sec.contains("[full symbol:"),
            "fully expanded function must not emit [full symbol:]:\n{code_sec}"
        );

        let mut files = HashMap::new();
        files.insert("misaligned.rs", lines.clone());
        assert_header_matches_lines_and_omissions(&out, &files);

        // Symmetric trailing clamp check: truncated chunk 100..=240 (43L past sym_end=197) clamps target_hi to 197.
        let trailing_hit = SearchHit {
            path: "misaligned.rs".into(),
            start_line: 100,
            end_line: 240,
            symbol: Some("target_141l_fn".into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(lines[99..240].join("\n")),
        };
        let out_trail =
            render_brief_with_root(&dir, &[asked("target_141l_fn", vec![vec![trailing_hit]])]);
        let code_trail = out_trail
            .split("# More candidates, code not shown")
            .next()
            .unwrap()
            .split("# Other functions in shown files")
            .next()
            .unwrap();
        assert!(
            code_trail.contains("./misaligned.rs:57-197 (141L) [target_141l_fn]"),
            "expected trailing clamp to sym_end=197:\n{code_trail}"
        );
        assert!(
            !code_trail.contains("trailing noise"),
            "unrelated trailing lines past sym_end + 10 must be dropped:\n{code_trail}"
        );
        assert_header_matches_lines_and_omissions(&out_trail, &files);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunk_spanning_complete_small_functions_or_tied_overlaps_returns_no_enclosing_symbol() {
        // Subcase A: two complete small functions inside 1..=60 (28L and 25L).
        let mut lines_a = vec!["// line 1".to_string()];
        lines_a.push("pub fn first_small() {".to_string()); // line 2
        for i in 1..=26 {
            lines_a.push(format!("    let f_{i} = {i};"));
        }
        lines_a.push("}".to_string()); // line 29 (28L)
        lines_a.push(String::new()); // line 30
        lines_a.push("pub fn second_small() {".to_string()); // line 31
        for i in 1..=23 {
            lines_a.push(format!("    let s_{i} = {i};"));
        }
        lines_a.push("}".to_string()); // line 55 (25L)
        for i in 56..=60 {
            lines_a.push(format!("// pad {i}"));
        }
        let syms_a = extract_outline_from_str(Language::Rust, &lines_a.join("\n")).unwrap();
        assert!(
            most_specific_enclosing_symbol(&syms_a, 1, 60).is_none(),
            "chunk spanning two complete small functions must return None"
        );

        // Subcase B: complete function (22L) overlaps more than truncated function (18L) in 1..=60.
        let mut lines_b = vec!["// line 1".to_string()];
        lines_b.push("pub fn complete_mid() {".to_string()); // line 2
        for i in 1..=20 {
            lines_b.push(format!("    let c_{i} = {i};"));
        }
        lines_b.push("}".to_string()); // line 23 (22L)
        for i in 24..=42 {
            lines_b.push(format!("// pad {i}"));
        }
        lines_b.push("pub fn trunc_tail() {".to_string()); // line 43
        for i in 1..=36 {
            lines_b.push(format!("    let t_{i} = {i};"));
        }
        lines_b.push("}".to_string()); // line 80 (overlap 43..=60 = 18L)
        let syms_b = extract_outline_from_str(Language::Rust, &lines_b.join("\n")).unwrap();
        assert!(
            most_specific_enclosing_symbol(&syms_b, 1, 60).is_none(),
            "truncated candidate smaller than overlapping complete function must return None"
        );

        // Subcase C: tie between two truncated functions (20L tail + 20L head in 11..=70).
        let mut lines_c = vec!["pub fn trunc_top() {".to_string()]; // line 1
        for i in 1..=28 {
            lines_c.push(format!("    let a_{i} = {i};"));
        }
        lines_c.push("}".to_string()); // line 30 (overlap 11..=30 = 20L)
        for i in 31..=50 {
            lines_c.push(format!("// pad {i}"));
        }
        lines_c.push("pub fn trunc_bot() {".to_string()); // line 51
        for i in 1..=48 {
            lines_c.push(format!("    let b_{i} = {i};"));
        }
        lines_c.push("}".to_string()); // line 100 (overlap 51..=70 = 20L)
        let syms_c = extract_outline_from_str(Language::Rust, &lines_c.join("\n")).unwrap();
        assert!(
            most_specific_enclosing_symbol(&syms_c, 11, 70).is_none(),
            "tied truncated overlaps must return None"
        );
    }

    #[test]
    fn inner_nested_hit_symbol_does_not_override_outer_enclosing_symbol_expansion() {
        let dir = make_temp_dir("nested-outer");
        let mut lines: Vec<String> = Vec::new();
        // lines 1..=56: pad comments + small helpers
        for i in 1..=56 {
            lines.push(format!("// leading pad {i}"));
        }
        assert_eq!(lines.len(), 56);
        // lines 57..=197: outer_pipeline (141L) containing nested inner_step (lines 62..=70, 9L)
        lines.push("pub fn outer_pipeline() {".to_string()); // line 57
        for i in 58..=61 {
            lines.push(format!("    let pre_{i} = {i};"));
        }
        lines.push("    fn inner_step() {".to_string()); // line 62
        for i in 63..=69 {
            lines.push(format!("        let in_{i} = {i};"));
        }
        lines.push("    }".to_string()); // line 70
        for i in 71..=196 {
            if i == 195 {
                lines.push("    let outer_done_marker = 195;".to_string()); // line 195
            } else {
                lines.push(format!("    let step_{i} = {i};"));
            }
        }
        lines.push("}".to_string()); // line 197
        assert_eq!(lines.len(), 197);

        std::fs::write(dir.join("nested.rs"), lines.join("\n")).unwrap();
        let mut files = HashMap::new();
        files.insert("nested.rs", lines.clone());

        // Subcase 1: chunk 57..=116 contained inside outer_pipeline with misleading inner_step label.
        let h_contained = SearchHit {
            path: "nested.rs".into(),
            start_line: 57,
            end_line: 116,
            symbol: Some("inner_step".into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(lines[56..116].join("\n")),
        };
        let out_contained =
            render_brief_with_root(&dir, &[asked("outer_pipeline", vec![vec![h_contained]])]);
        assert!(
            out_contained.contains("./nested.rs:57-197 (141L) [outer_pipeline]"),
            "expected outer_pipeline expansion and header label:\n{out_contained}"
        );
        assert!(
            out_contained.contains("outer_done_marker"),
            "missing outer tail marker:\n{out_contained}"
        );
        assert!(
            !out_contained.contains("[full symbol:"),
            "fully expanded outer_pipeline must not emit [full symbol:]:\n{out_contained}"
        );
        assert_header_matches_lines_and_omissions(&out_contained, &files);

        // Subcase 2: misaligned chunk 17..=76 starting 40L before outer_pipeline with inner_step label.
        let h_misaligned = SearchHit {
            path: "nested.rs".into(),
            start_line: 17,
            end_line: 76,
            symbol: Some("inner_step".into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(lines[16..76].join("\n")),
        };
        let out_misaligned =
            render_brief_with_root(&dir, &[asked("outer_pipeline", vec![vec![h_misaligned]])]);
        let code_misaligned = out_misaligned
            .split("# More candidates, code not shown")
            .next()
            .unwrap()
            .split("# Other functions in shown files")
            .next()
            .unwrap();
        assert!(
            code_misaligned.contains("./nested.rs:57-197 (141L) [outer_pipeline]"),
            "misaligned chunk with inner_step label must expand outer_pipeline from line 57:\n{code_misaligned}"
        );
        assert!(
            code_misaligned.contains("outer_done_marker"),
            "missing outer tail marker in misaligned case:\n{code_misaligned}"
        );
        assert!(
            !code_misaligned
                .lines()
                .any(|l| l.trim_start().starts_with("17 | ")),
            "unrelated leading pad lines must be dropped:\n{code_misaligned}"
        );
        assert_header_matches_lines_and_omissions(&out_misaligned, &files);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fused_oversized_symbol_harvests_late_rank_slice_and_renders_stitched_within_150l() {
        let dir = make_temp_dir("fused-harvest-stitch");
        let mut big_lines: Vec<String> = (1..=9).map(|i| format!("// header pad {i}")).collect();
        big_lines.push("pub fn giant_pipeline() {".to_string()); // line 10
        for body_idx in 1..=258 {
            if body_idx == 5 {
                big_lines.push("    let open_stage_marker = 5;".to_string()); // line 15
            } else if body_idx == 225 {
                big_lines.push("    let late_rollback_marker = 225;".to_string());
            // line 235
            } else {
                big_lines.push(format!("    let step_{body_idx} = {body_idx};"));
            }
        }
        big_lines.push("}".to_string()); // line 269 (260L total)
        assert_eq!(big_lines.len(), 269);
        std::fs::write(dir.join("big.rs"), big_lines.join("\n")).unwrap();

        let mut files: HashMap<&str, Vec<String>> = HashMap::new();
        files.insert("big.rs", big_lines.clone());
        let mut extra_owned: Vec<(String, Vec<String>)> = Vec::new();
        for name in ["f2.rs", "f3.rs", "f4.rs", "f5.rs"] {
            let fn_name = name.trim_end_matches(".rs");
            let fl = make_rust_fn_file(0, fn_name, 12, None);
            std::fs::write(dir.join(name), fl.join("\n")).unwrap();
            extra_owned.push((name.to_string(), fl));
        }
        for (name, fl) in &extra_owned {
            files.insert(name.as_str(), fl.clone());
        }

        let big_slice = |lo: usize, hi: usize| SearchHit {
            path: "big.rs".into(),
            start_line: lo,
            end_line: hi,
            symbol: Some("giant_pipeline".into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(big_lines[lo - 1..hi].join("\n")),
        };
        let short_hit = |name: &str| {
            let fl = &files[name];
            SearchHit {
                path: name.into(),
                start_line: 1,
                end_line: fl.len(),
                symbol: Some(name.trim_end_matches(".rs").into()),
                kind: Some("function".into()),
                signature: None,
                score: 0.8,
                match_pct: Some(80.0),
                snippet: None,
                content: Some(fl.join("\n")),
            }
        };

        // Rank #1 + #2 fuse (10..=129); #3..#6 fill all 5 slots; #7 is disjoint late slice (210..=269).
        let search = vec![
            big_slice(10, 69),
            big_slice(70, 129),
            short_hit("f2.rs"),
            short_hit("f3.rs"),
            short_hit("f4.rs"),
            short_hit("f5.rs"),
            big_slice(210, 269),
        ];
        let out = render_brief_with_root(&dir, &[asked("giant_pipeline rollback", vec![search])]);
        let code_sec = out
            .split("# More candidates, code not shown")
            .next()
            .unwrap()
            .split("# Other functions in shown files")
            .next()
            .unwrap();

        let p_big = code_sec.find("./big.rs:").expect("missing big.rs");
        let p_f2 = code_sec.find("./f2.rs:").expect("missing f2.rs");
        let p_f3 = code_sec.find("./f3.rs:").expect("missing f3.rs");
        let p_f4 = code_sec.find("./f4.rs:").expect("missing f4.rs");
        let p_f5 = code_sec.find("./f5.rs:").expect("missing f5.rs");
        assert!(
            p_big < p_f2 && p_f2 < p_f3 && p_f3 < p_f4 && p_f4 < p_f5,
            "selection order must remain unchanged:\n{code_sec}"
        );
        assert_eq!(
            code_sec.matches("./big.rs:").count(),
            1,
            "stitched fused block must emit ./big.rs: exactly once:\n{code_sec}"
        );
        assert!(
            code_sec.contains("open_stage_marker"),
            "opening marker missing:\n{code_sec}"
        );
        assert!(
            code_sec.contains("late_rollback_marker"),
            "late rollback marker missing:\n{code_sec}"
        );
        let big_block = &code_sec[p_big..p_f2];
        let big_header = big_block.lines().next().unwrap();
        assert!(
            big_header.contains("./big.rs:9-269 (261L) [giant_pipeline]"),
            "expected whole expansion (with 1-line lead_lo pad) when whole_cost + B2 <= 16k: {big_header}"
        );
        assert!(
            !big_header.contains("[full symbol:") && !big_header.contains("[match extra:"),
            "fully shown 260L block must not emit partial tags: {big_header}"
        );

        assert_header_matches_lines_and_omissions(&out, &files);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fused_stitched_b1_protects_b2_and_preserves_invariants_under_max_code_chars() {
        let make_padded_fn = |prefix: usize, name: &str, total: usize, pad_len: usize| {
            let mut lines: Vec<String> = (1..=prefix).map(|i| format!("// pad {i}")).collect();
            lines.push(format!("pub fn {name}() {{"));
            let pad = "p".repeat(pad_len);
            for i in 1..=total.saturating_sub(2) {
                lines.push(format!("    let v_{i:03} = \"{pad}_{i:03}\";"));
            }
            lines.push("}".to_string());
            lines
        };

        let count_block_lines = |code_sec: &str, name: &str| -> usize {
            let needle = format!("./{name}:");
            let start = code_sec
                .find(&needle)
                .unwrap_or_else(|| panic!("missing block {needle}:\n{code_sec}"));
            let rest = &code_sec[start + needle.len()..];
            let end = rest.find("\n./").unwrap_or(rest.len());
            rest[..end].lines().filter(|l| l.contains(" | ")).count()
        };

        for (tag, big_pad, expect_internal_gap) in [("tight", 78, false), ("moderate", 30, true)] {
            let dir = make_temp_dir(&format!("fused-budget-{tag}"));
            let big = make_padded_fn(9, "wide_giant", 260, big_pad);
            let b2 = make_padded_fn(0, "fn_b2", 80, 21);
            let b3 = make_padded_fn(0, "fn_b3", 50, 21);
            let b4 = make_padded_fn(0, "fn_b4", 50, 21);
            let b5 = make_padded_fn(0, "fn_b5", 50, 21);

            let mut files: HashMap<&str, Vec<String>> = HashMap::new();
            for (name, lines) in [
                ("big.rs", &big),
                ("b2.rs", &b2),
                ("b3.rs", &b3),
                ("b4.rs", &b4),
                ("b5.rs", &b5),
            ] {
                std::fs::write(dir.join(name), lines.join("\n")).unwrap();
                files.insert(name, lines.clone());
            }

            let big_slice = |lo: usize, hi: usize| SearchHit {
                path: "big.rs".into(),
                start_line: lo,
                end_line: hi,
                symbol: Some("wide_giant".into()),
                kind: Some("function".into()),
                signature: None,
                score: 0.9,
                match_pct: Some(90.0),
                snippet: None,
                content: Some(big[lo - 1..hi].join("\n")),
            };
            let full_hit = |name: &str, sym: &str, lines: &[String]| SearchHit {
                path: name.into(),
                start_line: 1,
                end_line: lines.len(),
                symbol: Some(sym.into()),
                kind: Some("function".into()),
                signature: None,
                score: 0.8,
                match_pct: Some(80.0),
                snippet: None,
                content: Some(lines.join("\n")),
            };

            let search = vec![
                big_slice(10, 69),
                big_slice(70, 129),
                full_hit("b2.rs", "fn_b2", &b2),
                full_hit("b3.rs", "fn_b3", &b3),
                full_hit("b4.rs", "fn_b4", &b4),
                full_hit("b5.rs", "fn_b5", &b5),
                big_slice(210, 269),
            ];
            let out = render_brief_with_root(&dir, &[asked("wide_giant", vec![search])]);
            let code_sec = out
                .split("# More candidates, code not shown")
                .next()
                .unwrap()
                .split("# Other functions in shown files")
                .next()
                .unwrap();

            let rendered_code_chars: usize = code_sec
                .lines()
                .filter(|l| l.contains(" | "))
                .map(|l| l.chars().count() + 1)
                .sum();
            assert!(
                rendered_code_chars <= MAX_CODE_CHARS,
                "scenario={tag}: rendered_code_chars={rendered_code_chars} exceeded MAX_CODE_CHARS={MAX_CODE_CHARS}"
            );

            if expect_internal_gap {
                let l2 = count_block_lines(code_sec, "b2.rs");
                assert_eq!(l2, 80, "scenario={tag}: B2 must be shown whole (80L)");
                assert!(
                    code_sec.contains("lines omitted: lines "),
                    "scenario={tag}: expected internal gap marker in stitched B1:\n{code_sec}"
                );
            } else {
                // Tight >16k stitched B1 keeps top-1 stitched within budget and demotes B2 cleanly.
                assert!(
                    code_sec.contains("lines omitted: lines ")
                        && out.contains("# More candidates, code not shown\n./b2.rs:"),
                    "scenario={tag}: expected stitched B1 and demoted B2:\n{out}"
                );
            }
            assert_header_matches_lines_and_omissions(&out, &files);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn expand_min_window_spillover_does_not_emit_neighbor_full_symbol_tag() {
        let dir = make_temp_dir("issue19-spillover");
        let mut lines: Vec<String> = Vec::new();
        // lines 1..=26: comments/constants so 27..=41 is not majority-contained in 1..=46
        for i in 1..=26 {
            lines.push(format!("// preamble line {i}"));
        }
        // lines 27..=41: helper_a (15L, complete inside 1..=46)
        lines.push("fn helper_a() {".to_string());
        for i in 1..=13 {
            lines.push(format!("    let h_{i} = {i};"));
        }
        lines.push("}".to_string());
        // lines 42..=46: trailing comments before neighbor function
        for i in 42..=46 {
            lines.push(format!("// gap line {i}"));
        }
        assert_eq!(lines.len(), 46);
        // lines 47..=188: big_neighbor_b (142L)
        lines.push("pub fn big_neighbor_b() {".to_string());
        for i in 1..=140 {
            lines.push(format!("    let b_{i} = {i};"));
        }
        lines.push("}".to_string());
        assert_eq!(lines.len(), 188);

        let src = lines.join("\n");
        std::fs::write(dir.join("spill.rs"), &src).unwrap();

        let hit_a = SearchHit {
            path: "spill.rs".into(),
            start_line: 1,
            end_line: 46,
            symbol: Some("helper_a".into()),
            kind: Some("function".into()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: Some(lines[0..46].join("\n")),
        };
        let out = render_brief_with_root(&dir, &[asked("helper_a", vec![vec![hit_a]])]);
        let code_sec = out
            .split("# More candidates, code not shown")
            .next()
            .unwrap()
            .split("# Other functions in shown files")
            .next()
            .unwrap();
        assert!(
            code_sec.contains("[anchor 1-46]"),
            "expected expand_min_window anchor 1-46:\n{code_sec}"
        );
        assert!(
            !code_sec.contains("[full symbol:"),
            "expand_min_window spillover into big_neighbor_b must not emit [full symbol:]:\n{code_sec}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cross_block_already_shown_symbol_suppresses_duplicate_full_symbol_tag() {
        let dir = make_temp_dir("issue19-cross-block");
        let mut lines: Vec<String> = Vec::new();
        for i in 1..=26 {
            lines.push(format!("// preamble line {i}"));
        }
        lines.push("fn helper_a() {".to_string());
        for i in 1..=13 {
            lines.push(format!("    let h_{i} = {i};"));
        }
        lines.push("}".to_string());
        for i in 42..=46 {
            lines.push(format!("// gap line {i}"));
        }
        // lines 47..=160: main_worker_b (114L <= WHOLE_SYMBOL_MAX_LINES)
        lines.push("pub fn main_worker_b() {".to_string());
        for i in 1..=112 {
            lines.push(format!("    let w_{i} = {i};"));
        }
        lines.push("}".to_string());
        assert_eq!(lines.len(), 160);
        std::fs::write(dir.join("cross.rs"), lines.join("\n")).unwrap();

        let make_hit =
            |path: &str, lo: usize, hi: usize, sym: &str, score: f32, src: &[String]| SearchHit {
                path: path.into(),
                start_line: lo,
                end_line: hi,
                symbol: Some(sym.into()),
                kind: Some("function".into()),
                signature: None,
                score,
                match_pct: Some(score * 100.0),
                snippet: None,
                content: Some(src[lo - 1..hi].join("\n")),
            };
        fn make_blk<'a>(
            h: &'a SearchHit,
            enclosing: Option<PartialSymbolInfo>,
        ) -> PlannedCodeBlock<'a> {
            PlannedCodeBlock {
                path: h.path.as_str(),
                primary_hit: h,
                secondary_hit: None,
                is_fused: false,
                enclosing,
                extra_match_ranges: Vec::new(),
            }
        }
        let partial_hit = make_hit("cross.rs", 1, 65, "helper_a", 0.9, &lines);
        let full_hit = make_hit("cross.rs", 47, 160, "main_worker_b", 0.95, &lines);
        let cfg = BriefMergeConfig::from_env();
        let stems = HashSet::new();
        let known_syms = HashSet::new();

        for full_first in [true, false] {
            let mut outline_cache = OutlineCache::default();
            let mut lines_cache = FileLinesCache::default();
            let p_blk = make_blk(&partial_hit, None);
            let f_blk = make_blk(
                &full_hit,
                Some(PartialSymbolInfo {
                    name: "main_worker_b".into(),
                    kind: "function".into(),
                    sym_start: 47,
                    sym_end: 160,
                }),
            );
            let selected = if full_first {
                vec![f_blk, p_blk]
            } else {
                vec![p_blk, f_blk]
            };
            let blocks = render_planned_blocks(
                Some(&dir),
                selected,
                cfg,
                &stems,
                &known_syms,
                &mut outline_cache,
                &mut lines_cache,
                MAX_CODE_CHARS,
            )
            .blocks;
            assert_eq!(blocks.len(), 2);
            for b in &blocks {
                assert!(
                    !b.header.contains("[full symbol:"),
                    "full_first={full_first}: duplicate [full symbol:]: {}",
                    b.header
                );
            }
        }

        // Negative control: a single truncated block of a >16k symbol MUST still emit [full symbol:].
        let pad = "q".repeat(65);
        let mut big_lines: Vec<String> = vec!["pub fn huge_fn() {".into()];
        big_lines.extend((1..=258).map(|i| format!("    let x_{i:03} = \"{pad}_{i:03}\";")));
        big_lines.push("}".into());
        assert_eq!(big_lines.len(), 260);
        std::fs::write(dir.join("huge.rs"), big_lines.join("\n")).unwrap();
        let huge_hit = make_hit("huge.rs", 1, 65, "huge_fn", 0.9, &big_lines);
        let mut outline_cache = OutlineCache::default();
        let mut lines_cache = FileLinesCache::default();
        let blocks = render_planned_blocks(
            Some(&dir),
            vec![make_blk(&huge_hit, None)],
            cfg,
            &stems,
            &known_syms,
            &mut outline_cache,
            &mut lines_cache,
            MAX_CODE_CHARS,
        )
        .blocks;
        assert_eq!(blocks.len(), 1);
        assert!(
            blocks[0]
                .header
                .contains("[full symbol: huge_fn lines 1-260 (260L;"),
            "expected [full symbol:] for truncated >16k 260L fn: {}",
            blocks[0].header
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn overlapping_third_slice_of_oversized_symbol_harvests_uncovered_portion() {
        let pad = "v".repeat(65);
        let lines: Vec<String> = (1..=600)
            .map(|i| {
                if i == 332 {
                    "pub fn migrate() {".to_string()
                } else if i == 520 {
                    "pub fn create_db() {".to_string()
                } else if i == 516 || i == 580 {
                    "}".to_string()
                } else if (333..516).contains(&i) || (521..580).contains(&i) {
                    format!("    let value_{i} = \"{pad}_{i}\";")
                } else {
                    format!("// filler {i}")
                }
            })
            .collect();
        let make_hit = |a: usize, b: usize| {
            let mut h = hit("p.rs", a, &lines[a - 1..b].join("\n"));
            h.symbol = Some("migrate".into());
            h.kind = Some("function".into());
            h
        };
        let run = |tag: &str, ranges: &[(usize, usize)]| {
            let dir = make_temp_dir(tag);
            let src = lines.join("\n");
            std::fs::write(dir.join("p.rs"), &src).unwrap();
            let hits: Vec<SearchHit> = ranges.iter().map(|&(a, b)| make_hit(a, b)).collect();
            let out =
                render_brief_with_root(&dir, &[asked("probe query", vec![hits.clone(), hits])]);
            let mut files: HashMap<&str, Vec<String>> = HashMap::new();
            files.insert("p.rs", lines.clone());
            assert_header_matches_lines_and_omissions(&out, &files);
            let _ = std::fs::remove_dir_all(&dir);
            out
        };
        let count_lines = |sec: &str| sec.lines().filter(|l| l.contains(" | ")).count();

        let out_ov = run("issue22-ov", &[(377, 466), (457, 517), (322, 386)]);
        let code_ov = out_ov.split("# Other functions").next().unwrap();
        let shown_ov = count_lines(code_ov);
        assert!(
            shown_ov > 141,
            "expected overlapping 3rd slice to expand past base fused 141L, got {shown_ov}L:\n{code_ov}"
        );
        assert!(
            code_ov.contains("332 | pub fn migrate() {"),
            "expected opening of migrate() from uncovered prefix 322-376:\n{code_ov}"
        );

        let out_ctrl = run("issue22-ctrl", &[(377, 466), (457, 517), (322, 370)]);
        let code_ctrl = out_ctrl.split("# Other functions").next().unwrap();
        assert!(
            code_ctrl.contains("... (6 lines omitted: lines 371-376)"),
            "expected disjoint control gap marker:\n{code_ctrl}"
        );

        // Edge: tiny 2-line bleed (515..=519) or fully-contained slice (390..=450) stays at base fused 141L.
        let out_noise = run(
            "issue22-noise",
            &[(377, 466), (457, 517), (390, 450), (515, 519)],
        );
        let code_noise = out_noise.split("# Other functions").next().unwrap();
        assert_eq!(count_lines(code_noise), 141);
    }

    fn make_sim_fn(name: &str, total: usize, dense: bool, marker_at: Option<usize>) -> Vec<String> {
        let mut lines = Vec::with_capacity(total);
        lines.push(format!("pub fn {name}() {{"));
        for i in 2..total {
            if marker_at == Some(i) {
                lines.push(format!("    let crit_{i} = finish({i});"));
            } else if dense {
                lines.push(format!(
                    "    let stage_val_{i:03} = compute_step_{i:03}({i:03});"
                ));
            } else {
                lines.push(format!("    let x = f({i:03});"));
            }
        }
        lines.push("}".to_string());
        lines
    }

    fn sim_hit(
        path: &str,
        lines: &[String],
        lo: usize,
        hi: usize,
        sym: &str,
        score: f32,
    ) -> SearchHit {
        SearchHit {
            path: path.into(),
            start_line: lo,
            end_line: hi,
            symbol: Some(sym.into()),
            kind: Some("function".into()),
            signature: (lo == 1).then(|| lines[0].clone()),
            score,
            match_pct: Some(score * 100.0),
            snippet: None,
            content: Some(lines[lo - 1..hi].join("\n")),
        }
    }

    #[test]
    fn p2b_fused_block_expands_whole_symbol_when_budget_allows() {
        let dir = make_temp_dir("p2b-fused-178l");
        let lines = make_sim_fn("fused_target_fn", 178, false, Some(170));
        std::fs::write(dir.join("ft.rs"), lines.join("\n") + "\n").unwrap();
        let search = vec![
            sim_hit("ft.rs", &lines, 1, 60, "fused_target_fn", 0.95),
            sim_hit("ft.rs", &lines, 61, 120, "fused_target_fn", 0.92),
        ];
        let out = render_brief_with_root(&dir, &[asked("fused_target_fn", vec![search])]);
        let mut files = HashMap::new();
        files.insert("ft.rs", lines);
        assert!(
            out.contains("./ft.rs:1-178 (178L) [fused_target_fn]"),
            "{out}"
        );
        assert!(out.contains("crit_170"), "{out}");
        assert!(!out.contains("[full symbol:"), "{out}");
        assert_header_matches_lines_and_omissions(&out, &files);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn p2b_synthetic_s1_s2_s3_s4_parity_and_documented_limitations() {
        let run_vs_b2 = |tag: &str, dense: bool, target_b1: bool| -> String {
            let dir = make_temp_dir(tag);
            let b1_n = if target_b1 {
                "right_giant_handler"
            } else {
                "wrong_giant_handler"
            };
            let b2_n = if target_b1 {
                "other_target_worker"
            } else {
                "right_target_worker"
            };
            let b1 = make_sim_fn(b1_n, 500, dense, target_b1.then_some(480));
            let b2 = make_sim_fn(b2_n, 100, true, (!target_b1).then_some(90));
            let (s3, s4, s5) = (
                make_sim_fn("sibling_three", 60, false, None),
                make_sim_fn("sibling_four", 60, false, None),
                make_sim_fn("sibling_five", 60, false, None),
            );
            std::fs::create_dir_all(dir.join("src")).unwrap();
            let mut files = HashMap::new();
            for (p, l) in [
                ("src/b1_giant.rs", &b1),
                ("src/b2_worker.rs", &b2),
                ("src/s3.rs", &s3),
                ("src/s4.rs", &s4),
                ("src/s5.rs", &s5),
            ] {
                std::fs::write(dir.join(p), l.join("\n") + "\n").unwrap();
                files.insert(p, l.clone());
            }
            let s = vec![
                sim_hit("src/b1_giant.rs", &b1, 1, 60, b1_n, 0.99),
                sim_hit("src/b1_giant.rs", &b1, 61, 120, b1_n, 0.97),
                sim_hit("src/b2_worker.rs", &b2, 1, 60, b2_n, 0.95),
                sim_hit("src/s3.rs", &s3, 1, 60, "sibling_three", 0.91),
                sim_hit("src/s4.rs", &s4, 1, 60, "sibling_four", 0.89),
                sim_hit("src/s5.rs", &s5, 1, 60, "sibling_five", 0.87),
            ];
            let out =
                render_brief_with_root(&dir, &[asked("worker target logic", vec![s.clone(), s])]);
            assert_header_matches_lines_and_omissions(&out, &files);
            let _ = std::fs::remove_dir_all(&dir);
            out
        };

        // S1 & S1b: single 500L function (fits whole when concise; stitches 240L when dense).
        for (tag, dense, exp_len, needle) in [
            ("p2b-s1", false, 13255, "./src/pipeline.rs:1-500 (500L)"),
            ("p2b-s1b", true, 13133, "crit_480"),
        ] {
            let dir = make_temp_dir(tag);
            let lines = make_sim_fn("run_full_pipeline", 500, dense, Some(480));
            std::fs::create_dir_all(dir.join("src")).unwrap();
            std::fs::write(dir.join("src/pipeline.rs"), lines.join("\n") + "\n").unwrap();
            let s = vec![
                sim_hit("src/pipeline.rs", &lines, 1, 60, "run_full_pipeline", 0.95),
                sim_hit(
                    "src/pipeline.rs",
                    &lines,
                    61,
                    120,
                    "run_full_pipeline",
                    0.92,
                ),
                sim_hit(
                    "src/pipeline.rs",
                    &lines,
                    240,
                    299,
                    "run_full_pipeline",
                    0.89,
                ),
                sim_hit(
                    "src/pipeline.rs",
                    &lines,
                    441,
                    500,
                    "run_full_pipeline",
                    0.86,
                ),
            ];
            let out = render_brief_with_root(
                &dir,
                &[asked(
                    "run full pipeline stages to completion",
                    vec![s.clone(), s],
                )],
            );
            assert_eq!(out.len(), exp_len, "{tag}:\n{out}");
            assert!(out.contains(needle), "{tag}:\n{out}");
            let mut files = HashMap::new();
            files.insert("src/pipeline.rs", lines);
            assert_header_matches_lines_and_omissions(&out, &files);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // S2 & S2b: wrong 500L B1 yields so right 100L B2 renders whole.
        let s2 = run_vs_b2("p2b-s2", false, false);
        assert_eq!(s2.len(), 13418);
        assert!(s2.contains("./src/b2_worker.rs:1-100 (100L) [right_target_worker]"));
        let s2b = run_vs_b2("p2b-s2b", true, false);
        assert_eq!(s2b.len(), 15196);
        assert!(s2b.contains("./src/b2_worker.rs:1-100 (100L) [right_target_worker]"));

        // S3 (documented limitation): right 500L B1 yields to 1-120 when B2 competes.
        let s3 = run_vs_b2("p2b-s3", false, true);
        assert_eq!(s3.len(), 13435);
        assert!(s3.contains("./src/b1_giant.rs:1-120 (120L) [right_giant_handler]"));
    }

    #[test]
    fn p2b_synthetic_s4_documents_b3_demotion_limitation() {
        // S4 (documented limitation): target B3 behind big B1+B2 demotes to # More candidates.
        let dir = make_temp_dir("p2b-s4");
        let (b1, b2, b3, s4, s5) = (
            make_sim_fn("big_first", 250, false, None),
            make_sim_fn("big_second", 250, false, None),
            make_sim_fn("right_third", 100, true, Some(90)),
            make_sim_fn("sibling_four", 60, false, None),
            make_sim_fn("sibling_five", 60, false, None),
        );
        std::fs::create_dir_all(dir.join("src")).unwrap();
        let mut files = HashMap::new();
        for (p, l) in [
            ("src/big1.rs", &b1),
            ("src/big2.rs", &b2),
            ("src/right3.rs", &b3),
            ("src/s4.rs", &s4),
            ("src/s5.rs", &s5),
        ] {
            std::fs::write(dir.join(p), l.join("\n") + "\n").unwrap();
            files.insert(p, l.clone());
        }
        let s = vec![
            sim_hit("src/big1.rs", &b1, 1, 60, "big_first", 0.99),
            sim_hit("src/big1.rs", &b1, 61, 120, "big_first", 0.97),
            sim_hit("src/big2.rs", &b2, 1, 60, "big_second", 0.95),
            sim_hit("src/big2.rs", &b2, 61, 120, "big_second", 0.93),
            sim_hit("src/right3.rs", &b3, 1, 60, "right_third", 0.91),
            sim_hit("src/s4.rs", &s4, 1, 60, "sibling_four", 0.89),
            sim_hit("src/s5.rs", &s5, 1, 60, "sibling_five", 0.87),
        ];
        let out_s4 =
            render_brief_with_root(&dir, &[asked("third target logic", vec![s.clone(), s])]);
        assert_eq!(out_s4.len(), 16439);
        assert!(out_s4.contains(
            "# More candidates, code not shown\n./src/right3.rs:1-100 (100L) [right_third] [matched 1-60]"
        ));
        assert_header_matches_lines_and_omissions(&out_s4, &files);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn issue25_demoted_ref_line_includes_clamped_matched_ranges() {
        let sym = PartialSymbolInfo {
            name: "handle".to_string(),
            kind: "function".to_string(),
            sym_start: 50,
            sym_end: 200,
        };
        let mut fl = vec![String::new(); 220];
        fl[49] = "pub fn handle(req: Req) -> Res {".to_string();

        let h_single = SearchHit {
            path: "src/svc.rs".to_string(),
            start_line: 30,
            end_line: 90,
            symbol: Some("handle".to_string()),
            kind: Some("function".to_string()),
            signature: None,
            score: 0.9,
            match_pct: Some(90.0),
            snippet: None,
            content: None,
        };
        let pb_single = PlannedCodeBlock {
            path: "src/svc.rs",
            primary_hit: &h_single,
            secondary_hit: None,
            is_fused: false,
            enclosing: Some(sym.clone()),
            extra_match_ranges: Vec::new(),
        };
        assert_eq!(
            demoted_ref_line(&pb_single, Some(&fl)),
            "./src/svc.rs:50-200 (151L) [handle] [matched 50-90]  pub fn handle(req: Req) -> Res {"
        );

        let mut pb_multi = pb_single;
        pb_multi.extra_match_ranges = vec![(140, 230)];
        assert_eq!(
            demoted_ref_line(&pb_multi, Some(&fl)),
            "./src/svc.rs:50-200 (151L) [handle] [matched 50-90, 140-200]  pub fn handle(req: Req) -> Res {"
        );

        let h_full = SearchHit {
            start_line: 50,
            end_line: 200,
            ..h_single
        };
        let pb_full = PlannedCodeBlock {
            path: "src/svc.rs",
            primary_hit: &h_full,
            secondary_hit: None,
            is_fused: false,
            enclosing: Some(sym),
            extra_match_ranges: Vec::new(),
        };
        assert_eq!(
            demoted_ref_line(&pb_full, Some(&fl)),
            "./src/svc.rs:50-200 (151L) [handle]  pub fn handle(req: Req) -> Res {"
        );
    }

    #[test]
    fn issue22_fused_primary_still_allows_disjoint_second_block_order_independently() {
        let make_hit = |path: &str, sym: &str, lo: usize, hi: usize, score: f32| SearchHit {
            path: path.into(),
            start_line: lo,
            end_line: hi,
            symbol: Some(sym.into()),
            kind: Some("function".into()),
            signature: None,
            score,
            match_pct: Some(score * 100.0),
            snippet: None,
            content: Some(
                (lo..=hi)
                    .map(|ln| format!("fn {sym}_line_{ln}() {{}}"))
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
        };

        let primary = make_hit("src/target.rs", "primary_helper", 10, 30, 0.99);
        let adjacent = make_hit("src/target.rs", "adjacent_helper", 32, 50, 0.95);
        let disjoint = make_hit("src/target.rs", "real_target", 200, 240, 0.91);
        let disjoint_third = make_hit("src/target.rs", "extra_fourth_chunk", 400, 430, 0.70);
        let r1 = make_hit("src/r1.rs", "rival_one", 1, 20, 0.88);
        let r2 = make_hit("src/r2.rs", "rival_two", 1, 20, 0.84);
        let r3 = make_hit("src/r3.rs", "rival_three", 1, 20, 0.80);
        let r4 = make_hit("src/r4.rs", "rival_four", 1, 20, 0.65);

        let assert_plan_has_fused_and_single = |label: &str, order: Vec<SearchHit>| {
            let found = [asked("real target logic", vec![order.clone(), order])];
            let plan = select_brief_plan(&found, BriefMergeConfig::default());
            let has_fused = plan.entries.iter().any(|entry| match entry {
                PlannedEntry::Fused { primary, secondary } => {
                    primary.path == "src/target.rs"
                        && primary.start_line.min(secondary.start_line) == 10
                        && primary.end_line.max(secondary.end_line) == 50
                }
                _ => false,
            });
            let has_real_target = plan.entries.iter().any(|entry| match entry {
                PlannedEntry::Single(h) => {
                    h.path == "src/target.rs"
                        && h.symbol.as_deref() == Some("real_target")
                        && h.start_line == 200
                        && h.end_line == 240
                }
                _ => false,
            });
            let has_fourth = plan.entries.iter().any(|entry| match entry {
                PlannedEntry::Single(h) => h.symbol.as_deref() == Some("extra_fourth_chunk"),
                PlannedEntry::Fused { primary, secondary } => {
                    primary.symbol.as_deref() == Some("extra_fourth_chunk")
                        || secondary.symbol.as_deref() == Some("extra_fourth_chunk")
                }
                PlannedEntry::Visual(_) => false,
            });
            let distinct_files: HashSet<&str> = plan
                .entries
                .iter()
                .map(|entry| match entry {
                    PlannedEntry::Visual(h) | PlannedEntry::Single(h) => h.path.as_str(),
                    PlannedEntry::Fused { primary, .. } => primary.path.as_str(),
                })
                .collect();
            assert!(
                has_fused,
                "{label}: expected fused entry covering 10-50 on src/target.rs"
            );
            assert!(
                has_real_target,
                "{label}: expected disjoint Single entry for real_target (200-240) on src/target.rs"
            );
            assert!(
                !has_fourth,
                "{label}: second disjoint chunk extra_fourth_chunk (400-430) must stay capped"
            );
            assert_eq!(plan.entries.len(), 5, "{label}: expected 5 total entries");
            assert_eq!(
                distinct_files.len(),
                4,
                "{label}: expected 4 distinct files (target, r1, r2, r3)"
            );
            found
        };

        // Case A: P -> A -> D (previously blocked by file_has_fused).
        let found_pad = assert_plan_has_fused_and_single(
            "P->A->D",
            vec![
                primary.clone(),
                adjacent.clone(),
                disjoint.clone(),
                r1.clone(),
                r2.clone(),
                r3.clone(),
                disjoint_third.clone(),
                r4.clone(),
            ],
        );
        let rendered = render_brief_inner(None, &found_pad, BriefMergeConfig::default());
        let code_section = rendered
            .split("# More candidates, code not shown")
            .next()
            .unwrap();
        assert!(
            code_section.contains("10-50"),
            "expected fused range 10-50 in code section:\n{code_section}"
        );
        assert!(
            code_section.contains("200-240") && code_section.contains("[real_target]"),
            "expected real_target (200-240) in code section:\n{code_section}"
        );

        // Case B: P -> D -> A (order-symmetry check).
        let _ = assert_plan_has_fused_and_single(
            "P->D->A",
            vec![primary, disjoint, adjacent, r1, r2, r3, disjoint_third, r4],
        );
    }

    #[test]
    fn render_brief_with_options_fast_path_and_byte_caps() {
        let dir = std::env::temp_dir().join(format!("smgrep-brief-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();

        let small_src = "pub fn alpha(x: i32) -> i32 {\n    x + 1\n}\n";
        std::fs::write(dir.join("src/small.rs"), small_src).unwrap();
        let small_desc = vec![asked(
            "alpha increment",
            vec![vec![SearchHit {
                symbol: Some("alpha".into()),
                kind: Some("function".into()),
                ..hit("src/small.rs", 1, small_src)
            }]],
        )];
        let std_out = render_brief_with_root(&dir, &small_desc);
        let none_out =
            render_brief_with_options(Some(&dir), &small_desc, BriefRenderOptions::default());
        let cap24_out = render_brief_with_options(
            Some(&dir),
            &small_desc,
            BriefRenderOptions {
                max_output_bytes: Some(24_576),
            },
        );
        assert_eq!(std_out, none_out);
        assert_eq!(std_out, cap24_out);

        let mut big_descs = Vec::new();
        let mut hits = Vec::new();
        for idx in 0..5 {
            let rel = format!("src/big_{idx}.rs");
            let mut lines = vec![format!("pub fn worker_{idx}() {{")];
            for ln in 1..=90 {
                lines.push(format!(
                    "    let val_{ln:02} = \"payload_{idx}_{ln:02}_é_{}\";",
                    "x".repeat(120)
                ));
            }
            lines.push("}".into());
            let content = lines.join("\n");
            std::fs::write(dir.join(&rel), &content).unwrap();
            hits.push(SearchHit {
                symbol: Some(format!("worker_{idx}")),
                kind: Some("function".into()),
                score: 0.1 + idx as f32 * 0.05,
                ..hit(&rel, 1, &content)
            });
        }
        big_descs.push(asked("worker payload", vec![hits]));
        let full_big = render_brief_with_root(&dir, &big_descs);
        assert!(
            full_big.len() > 9_500,
            "expected oversized fixture > 9500 bytes, got {}",
            full_big.len()
        );

        let capped_9500 = render_brief_with_options(
            Some(&dir),
            &big_descs,
            BriefRenderOptions {
                max_output_bytes: Some(9_500),
            },
        );
        assert!(
            capped_9500.len() <= 9_500,
            "9500 cap exceeded: {}",
            capped_9500.len()
        );
        assert!(capped_9500.contains("src/big_0.rs:"));
        assert!(capped_9500.contains("Check: ranking is a guess."));

        let capped_1500 = render_brief_with_options(
            Some(&dir),
            &big_descs,
            BriefRenderOptions {
                max_output_bytes: Some(1_500),
            },
        );
        assert!(
            capped_1500.len() <= 1_500,
            "1500 cap exceeded: {}",
            capped_1500.len()
        );
        assert!(capped_1500.contains("src/big_0.rs:"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn make_leftover_fixture(tag: &str) -> (std::path::PathBuf, Vec<DescriptionHits>) {
        let dir = std::env::temp_dir().join(format!(
            "smgrep-brief-leftover-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();

        let make_fn = |name: &str, body: &str| {
            format!("pub fn {name}(x: i32) -> i32 {{\n    let v = {body};\n    v + x\n}}\n")
        };
        let f_a = [
            make_fn("fn_a1", "x + 1"),
            "\n".repeat(40),
            make_fn("fn_a2", "x + 2"),
            "\n".repeat(40),
            make_fn("fn_a3", "x + 3"),
            "\n".repeat(40),
            make_fn("fn_a4", "x + 4"),
            "\n".repeat(40),
            make_fn("fn_a5", "x + 5"),
        ]
        .join("");
        let f_b = make_fn("fn_b1", "x * 2");
        let f_c = make_fn("fn_c1", "x * 3");
        let f_d = make_fn("fn_d1", "x * 4");
        let f_e = make_fn("fn_e1", "x * 5");

        std::fs::write(dir.join("src/a.rs"), &f_a).unwrap();
        std::fs::write(dir.join("src/b.rs"), &f_b).unwrap();
        std::fs::write(dir.join("src/c.rs"), &f_c).unwrap();
        std::fs::write(dir.join("src/d.rs"), &f_d).unwrap();
        std::fs::write(dir.join("src/e.rs"), &f_e).unwrap();

        let slice_of = |path: &str, src: &str, name: &str| {
            let lines: Vec<&str> = src.lines().collect();
            let start = lines
                .iter()
                .position(|l| l.contains(&format!("pub fn {name}(")))
                .unwrap()
                + 1;
            let content = lines[start - 1..start + 3].join("\n");
            SearchHit {
                symbol: Some(name.into()),
                kind: Some("function".into()),
                score: 0.2,
                ..hit(path, start, &content)
            }
        };

        // Top 5 ranked chunks: a1 (1), a2 (2), a3 (3, 3rd chunk in shown file!), a4 (4, 4th chunk!), b1 (5).
        // Rank 6: a5 (must NOT be added because rank > 5).
        // c1, d1, e1 appear after top 5.
        let descs = vec![asked(
            "leftover functions",
            vec![vec![
                slice_of("src/a.rs", &f_a, "fn_a1"),
                slice_of("src/a.rs", &f_a, "fn_a2"),
                slice_of("src/a.rs", &f_a, "fn_a3"),
                slice_of("src/a.rs", &f_a, "fn_a4"),
                slice_of("src/b.rs", &f_b, "fn_b1"),
                slice_of("src/a.rs", &f_a, "fn_a5"),
                slice_of("src/c.rs", &f_c, "fn_c1"),
                slice_of("src/d.rs", &f_d, "fn_d1"),
                slice_of("src/e.rs", &f_e, "fn_e1"),
            ]],
        )];
        (dir, descs)
    }

    #[test]
    fn exp_leftover_fill_off_matches_default_identically() {
        let (dir, descs) = make_leftover_fixture("off");
        let default_out = render_brief_inner_with_options(
            Some(&dir),
            &descs,
            BriefMergeConfig::default(),
            BriefRenderOptions::default(),
        );
        let explicit_off = render_brief_inner_with_options(
            Some(&dir),
            &descs,
            BriefMergeConfig {
                exp_leftover_fill: false,
                ..BriefMergeConfig::default()
            },
            BriefRenderOptions::default(),
        );
        assert_eq!(default_out, explicit_off);
        let code_sec = default_out
            .split("# More candidates")
            .next()
            .unwrap()
            .split("# Other functions")
            .next()
            .unwrap();
        assert!(!code_sec.contains("pub fn fn_a3("));
        assert!(!code_sec.contains("pub fn fn_a4("));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exp_leftover_fill_appends_whole_functions_without_altering_normal_blocks_and_updates_other_functions(
    ) {
        let (dir, descs) = make_leftover_fixture("on");
        let off_out = render_brief_inner_with_options(
            Some(&dir),
            &descs,
            BriefMergeConfig::default(),
            BriefRenderOptions::default(),
        );
        let on_out = render_brief_inner_with_options(
            Some(&dir),
            &descs,
            BriefMergeConfig {
                exp_leftover_fill: true,
                ..BriefMergeConfig::default()
            },
            BriefRenderOptions::default(),
        );

        let split_code_prefix = |s: &str| {
            s.split("# More candidates")
                .next()
                .unwrap()
                .split("# Other functions")
                .next()
                .unwrap()
                .split("Check: ranking is a guess.")
                .next()
                .unwrap()
                .to_string()
        };
        let off_code = split_code_prefix(&off_out);
        let on_code = split_code_prefix(&on_out);

        assert!(
            on_code.starts_with(&off_code),
            "normal code blocks must remain byte-for-byte intact:\nOFF:\n{off_code}\nON:\n{on_code}"
        );
        let extra = &on_code[off_code.len()..];
        assert!(
            extra.contains("pub fn fn_a3(") && extra.contains("v + x"),
            "expected whole fn_a3 appended:\n{extra}"
        );
        assert!(
            extra.contains("pub fn fn_a4(") && extra.contains("v + x"),
            "expected whole fn_a4 appended:\n{extra}"
        );
        assert!(
            !on_code.contains("pub fn fn_a5("),
            "rank > 5 fn_a5 must NOT be appended:\n{on_code}"
        );

        let on_others = on_out
            .split("# Other functions in shown files")
            .nth(1)
            .unwrap_or("");
        assert!(
            !on_others.contains("fn_a3"),
            "fn_a3 still in Other functions:\n{on_others}"
        );
        assert!(
            !on_others.contains("fn_a4"),
            "fn_a4 still in Other functions:\n{on_others}"
        );
        assert!(
            on_others.contains("fn_a5"),
            "fn_a5 should remain in Other functions:\n{on_others}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exp_leftover_fill_skips_when_reallocated_or_capped_by_max_output_bytes() {
        let (dir, descs) = make_leftover_fixture("cap");
        let off_std = render_brief_inner_with_options(
            Some(&dir),
            &descs,
            BriefMergeConfig::default(),
            BriefRenderOptions::default(),
        );
        let on_std = render_brief_inner_with_options(
            Some(&dir),
            &descs,
            BriefMergeConfig {
                exp_leftover_fill: true,
                ..BriefMergeConfig::default()
            },
            BriefRenderOptions::default(),
        );
        assert!(on_std.len() > off_std.len());

        // Case (a): cap smaller than standard output -> reallocation/cut triggered -> add nothing.
        let tight_cap = off_std.len().saturating_sub(100);
        let off_tight = render_brief_inner_with_options(
            Some(&dir),
            &descs,
            BriefMergeConfig::default(),
            BriefRenderOptions {
                max_output_bytes: Some(tight_cap),
            },
        );
        let on_tight = render_brief_inner_with_options(
            Some(&dir),
            &descs,
            BriefMergeConfig {
                exp_leftover_fill: true,
                ..BriefMergeConfig::default()
            },
            BriefRenderOptions {
                max_output_bytes: Some(tight_cap),
            },
        );
        assert_eq!(off_tight, on_tight);
        assert!(on_tight.len() <= tight_cap);

        // Case (b): standard output fits, but adding extras would exceed cap -> skip extras.
        let fit_std_only = off_std.len();
        let on_fit_only = render_brief_inner_with_options(
            Some(&dir),
            &descs,
            BriefMergeConfig {
                exp_leftover_fill: true,
                ..BriefMergeConfig::default()
            },
            BriefRenderOptions {
                max_output_bytes: Some(fit_std_only),
            },
        );
        assert_eq!(off_std, on_fit_only);
        assert!(on_fit_only.len() <= fit_std_only);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
