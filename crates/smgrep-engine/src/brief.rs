//! Default terminal output of `smgrep "<description>" ["<another part>" ...]`: the code of the best
//! files, then one line for each of the next, so an agent can answer without a second search.
//!
//! Pure functions over ranked hits: no model, index or daemon access here.

use crate::language::Language;
use crate::outline::extract_outline_from_str;
use smgrep_core::{
    format_search_hit_header, format_visual_hit_header, path_search_tier,
    resolve_workspace_path_checked, SearchHit,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::path::Path;

/// Descriptions used from one command; the rest are ignored with a warning.
pub const MAX_DESCRIPTIONS: usize = 4;
/// Hits asked from each search (dense and hybrid) of each description.
pub const HITS_PER_SEARCH: usize = 40;
/// Files whose code is printed.
pub const CODE_FILES: usize = 5;
/// Files listed in one line after those.
pub const LISTED_FILES: usize = 10;
/// Longest excerpt of one file, in lines.
pub const EXCERPT_LINES: usize = 50;
/// Total characters of code printed.
pub const MAX_CODE_CHARS: usize = 16_000;

/// Files each description puts in front, so one part of a question cannot crowd out another.
const LEADS_PER_DESCRIPTION: usize = 2;
/// Smaller than the usual 60: with lists this short, the first ranks should count for more.
const RRF_K: f32 = 8.0;
/// Dense semantic search (`searches[0]`) is weighted above hybrid (`searches[1]`) so BM25 noise
/// does not bury cross-language PT->EN hits when no reranker is active.
const SEM_SEARCH_WEIGHT: f32 = 1.6;
const HYBRID_SEARCH_WEIGHT: f32 = 1.0;
/// Maximum symbol span expanded at display time when a chunk cuts across an AST boundary.
const AST_EXPAND_MAX_LINES: usize = 150;
const MAX_LINE_CHARS: usize = 200;
const MAX_SIGNATURE_CHARS: usize = 110;

const CHECK_NOTE: &str = "Check: ranking is a guess. For each part of the question, the code above must do it itself, \
not only call or mention it. If not, open the candidate that does, or search the name being called.";

/// The searches run for one description, each best first.
#[derive(Debug, Clone, Default)]
pub struct DescriptionHits {
    pub text: String,
    pub searches: Vec<Vec<SearchHit>>,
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

/// Merges every search of every description into one list with a single hit per file.
pub fn merge_hits(descriptions: &[DescriptionHits]) -> Vec<&SearchHit> {
    let mut hits: HashMap<HitKey, &SearchHit> = HashMap::new();
    let mut total: HashMap<HitKey, f32> = HashMap::new();
    let mut leads: HashSet<&str> = HashSet::new();
    for description in descriptions {
        let mut own: HashMap<HitKey, f32> = HashMap::new();
        for (search_idx, search) in description.searches.iter().enumerate() {
            let weight = if search_idx == 0 {
                SEM_SEARCH_WEIGHT
            } else {
                HYBRID_SEARCH_WEIGHT
            };
            for (rank, hit) in search.iter().enumerate() {
                let key = (hit.path.as_str(), hit.start_line, hit.end_line);
                let score = weight / ((RRF_K + rank as f32) * path_penalty(&hit.path));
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
    let mut merged = best_per_file(&total, &hits);
    merged.sort_by_key(|hit| !leads.contains(hit.path.as_str()));
    merged
}

/// The first 5 letters of each word worth matching, so "answers" also finds "answered".
fn word_stems(descriptions: &[DescriptionHits]) -> HashSet<String> {
    const STOP: &str = "the and for that this with from what when where which does how are was not into onto its \
        their they them who only can cannot has have had out off over under before after one two same any all";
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

/// The part of a hit to print: all of it when short, else its `EXCERPT_LINES` lines with the most query words.
fn excerpt(hit: &SearchHit, stems: &HashSet<String>) -> Option<(usize, usize, String)> {
    let lines: Vec<&str> = hit.content.as_deref()?.lines().collect();
    let skipped = lines.iter().take_while(|l| is_preamble(l)).count();
    // Nothing but preamble, such as a file of constants in comments: show it as it is.
    let first = if skipped == lines.len() { 0 } else { skipped };
    let body = &lines[first..];
    if body.is_empty() {
        return None;
    }
    let len = body.len().min(EXCERPT_LINES);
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
    let start_line = hit.start_line.max(1) + first + best;
    let end_line = start_line + len - 1;
    let max_width = end_line.to_string().len();
    let mut text = String::new();
    for (offset, line) in body[best..best + len].iter().enumerate() {
        if !line.trim().is_empty() {
            let _ = writeln!(
                text,
                "{:>max_width$} | {}",
                start_line + offset,
                clip(line.trim_end(), MAX_LINE_CHARS)
            );
        }
    }
    Some((start_line, end_line, text))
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

/// Expands a hit whose range cuts across an enclosing AST symbol boundary (up to `AST_EXPAND_MAX_LINES`),
/// mirroring `s3_expand_cut` without requiring re-indexing.
fn expand_hit_ast(root: &Path, hit: &SearchHit) -> Option<SearchHit> {
    let abs = resolve_workspace_path_checked(root, &hit.path).ok()?;
    let source = std::fs::read_to_string(&abs).ok()?;
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return None;
    }
    let lang = Language::from_path(&abs);
    if lang == Language::Markdown {
        return None;
    }
    let symbols = extract_outline_from_str(lang, &source).ok()?;
    let orig_lo = hit.start_line.clamp(1, lines.len());
    let orig_hi = hit.end_line.clamp(orig_lo, lines.len());
    let (mut new_lo, mut new_hi) = (orig_lo, orig_hi);
    for sym in symbols {
        let s = sym.start_line.clamp(1, lines.len());
        let e = sym.end_line.clamp(s, lines.len());
        if e - s + 1 > AST_EXPAND_MAX_LINES {
            continue;
        }
        if s < new_lo && new_lo <= e && new_hi.max(e) - s < AST_EXPAND_MAX_LINES {
            new_lo = s;
        }
        if s <= new_hi && new_hi < e && e - new_lo.min(s) < AST_EXPAND_MAX_LINES {
            new_hi = e;
        }
    }
    if new_lo == orig_lo && new_hi == orig_hi {
        return None;
    }
    let mut expanded = hit.clone();
    expanded.start_line = new_lo;
    expanded.end_line = new_hi;
    expanded.content = Some(lines[new_lo - 1..new_hi].join("\n"));
    Some(expanded)
}

/// Renders the merged hits. Hits need `content`; those without it (images, audio) are only listed.
pub fn render_brief(descriptions: &[DescriptionHits]) -> String {
    render_brief_inner(None, descriptions)
}

/// Renders the merged hits, expanding cut code chunks to enclosing AST symbol boundaries (`<=150L`)
/// when `root` is provided.
pub fn render_brief_with_root(root: &Path, descriptions: &[DescriptionHits]) -> String {
    render_brief_inner(Some(root), descriptions)
}

fn render_brief_inner(root: Option<&Path>, descriptions: &[DescriptionHits]) -> String {
    let merged = merge_hits(descriptions);
    if merged.is_empty() {
        return "No results. Try other words, or `smgrep -r` with a name or literal text.\n".into();
    }
    let stems = word_stems(descriptions);
    let (mut code, mut listed) = (String::new(), String::new());
    let (mut shown, mut used) = (0, 0);
    for hit in merged.into_iter().take(CODE_FILES + LISTED_FILES) {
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
        if shown < CODE_FILES {
            let expanded = root.and_then(|r| expand_hit_ast(r, hit));
            let active = expanded.as_ref().unwrap_or(hit);
            if let Some((start, end, text)) = excerpt(active, &stems) {
                let size = text.chars().count();
                if used + size <= MAX_CODE_CHARS {
                    let header = format_search_hit_header(
                        &active.path,
                        start,
                        end,
                        active.symbol.as_deref(),
                        active.score,
                        active.match_pct,
                    );
                    let _ = writeln!(code, "{header}\n{text}");
                    shown += 1;
                    used += size;
                    continue;
                }
            }
        }
        let _ = writeln!(listed, "{}", one_line(hit));
    }
    if !listed.is_empty() {
        let _ = writeln!(code, "# More candidates, code not shown\n{listed}");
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
        let merged = merge_hits(&found);
        assert_eq!(paths(&merged), ["src/b.rs", "src/a.rs", "src/c.rs"]);
        assert_eq!(merged[1].start_line, 1);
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
        let (start, end, text) = excerpt(&found, &stems).unwrap();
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
        assert_eq!(out.matches(") (90.0%)\n").count(), 1);
        assert!(out.matches('é').count() <= MAX_CODE_CHARS);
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
    fn expand_hit_ast_completes_cut_symbol_boundary() {
        let dir = std::env::temp_dir().join(format!("smgrep-brief-exp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = (1..=30)
            .map(|i| match i {
                1..=4 => format!("// header {i}"),
                5 => "pub fn alpha(x: i32) -> i32 {".into(),
                6..=24 => format!("    let v{i} = x + {i};"),
                25 => "    v24\n}".into(),
                _ => format!("// tail {i}"),
            })
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(dir.join("demo.rs"), &src).unwrap();
        let mut cut = hit("demo.rs", 1, "slice");
        cut.end_line = 12;
        let expanded = expand_hit_ast(&dir, &cut).expect("should expand cut fn alpha");
        assert_eq!(expanded.start_line, 1);
        assert_eq!(expanded.end_line, 26);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
