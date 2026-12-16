//! Deterministic lexical/regex search (`smg.regex`) using `grep-searcher` and `grep-regex` (ripgrep core).

use crate::ignore_rules::build_fast_regex_walker;
use anyhow::{Context, Result};
use globset::{Glob, GlobMatcher};
use grep_regex::RegexMatcherBuilder;
use grep_searcher::sinks::UTF8;
use grep_searcher::{BinaryDetection, SearcherBuilder};
use ignore::WalkState;
use smgrep_core::{
    normalize_rel_path, resolve_workspace_path, RegexContextLine, RegexMatch, RegexOptions,
};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const MAX_SNIPPET_CHARS: usize = 240;

#[derive(Clone, Copy)]
struct FileRegexCtx<'a> {
    canon_root: &'a Path,
    matcher: &'a grep_regex::RegexMatcher,
    glob_matcher: Option<&'a GlobMatcher>,
    opts: &'a RegexOptions,
    limit: usize,
    shared_count: Option<&'a AtomicUsize>,
}

fn search_single_file(
    ctx: FileRegexCtx<'_>,
    file_path: &Path,
    searcher: &mut grep_searcher::Searcher,
    out: &mut Vec<RegexMatch>,
) -> bool {
    let mut rel_cached: Option<String> = None;
    if let Some(gm) = ctx.glob_matcher {
        let Ok(rel) = normalize_rel_path(ctx.canon_root, file_path) else {
            return true;
        };
        if rel.is_empty() || !gm.is_match(&rel) {
            return true;
        }
        rel_cached = Some(rel);
    }

    let need_context =
        !ctx.opts.files_with_matches && (ctx.opts.before_context > 0 || ctx.opts.after_context > 0);
    let start_idx = out.len();
    let _ = searcher.search_path(
        ctx.matcher,
        file_path,
        UTF8(|line_num, line| {
            if let Some(cnt) = ctx.shared_count {
                if cnt.load(Ordering::Relaxed) >= ctx.limit {
                    return Ok(false);
                }
            } else if out.len() >= ctx.limit {
                return Ok(false);
            }

            let rel = match rel_cached.as_ref() {
                Some(r) => r.clone(),
                None => match normalize_rel_path(ctx.canon_root, file_path) {
                    Ok(r) if !r.is_empty() => {
                        rel_cached = Some(r.clone());
                        r
                    }
                    _ => return Ok(false),
                },
            };

            let col = match grep_matcher::Matcher::find(ctx.matcher, line.as_bytes()) {
                Ok(Some(m)) => line[..m.start()].chars().count() + 1,
                _ => 1,
            };

            let trimmed = line.trim();
            let snippet = truncate_snippet(trimmed, MAX_SNIPPET_CHARS);

            out.push(RegexMatch {
                path: rel,
                line: line_num as usize,
                column: col,
                text: snippet,
                before: Vec::new(),
                after: Vec::new(),
            });

            if let Some(cnt) = ctx.shared_count {
                let prev = cnt.fetch_add(1, Ordering::Relaxed);
                if ctx.opts.files_with_matches || prev + 1 >= ctx.limit {
                    return Ok(false);
                }
                return Ok(true);
            }
            if ctx.opts.files_with_matches {
                return Ok(false);
            }
            Ok(out.len() < ctx.limit)
        }),
    );

    if need_context && out.len() > start_idx {
        if let Ok(bytes) = fs::read(file_path) {
            let text = String::from_utf8_lossy(&bytes);
            let lines: Vec<&str> = text.lines().collect();
            for m in &mut out[start_idx..] {
                let idx0 = m.line.saturating_sub(1);
                let b_start = idx0.saturating_sub(ctx.opts.before_context);
                for i in b_start..idx0 {
                    if let Some(raw) = lines.get(i) {
                        m.before.push(RegexContextLine {
                            line: i + 1,
                            text: truncate_snippet(raw.trim_end(), MAX_SNIPPET_CHARS),
                        });
                    }
                }
                let a_end = (idx0 + 1 + ctx.opts.after_context).min(lines.len());
                for i in (idx0 + 1)..a_end {
                    if let Some(raw) = lines.get(i) {
                        m.after.push(RegexContextLine {
                            line: i + 1,
                            text: truncate_snippet(raw.trim_end(), MAX_SNIPPET_CHARS),
                        });
                    }
                }
            }
        }
    }

    if let Some(cnt) = ctx.shared_count {
        cnt.load(Ordering::Relaxed) < ctx.limit
    } else {
        out.len() < ctx.limit
    }
}

pub fn regex_search(
    workspace_root: &Path,
    pattern: &str,
    opts: &RegexOptions,
) -> Result<Vec<RegexMatch>> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;

    let search_root = match opts.path.as_deref() {
        Some(rel) if !rel.is_empty() && rel != "." => resolve_workspace_path(&canon_root, rel)?,
        _ => canon_root.clone(),
    };

    let matcher = RegexMatcherBuilder::new()
        .case_insensitive(opts.case_insensitive)
        .word(opts.word_regexp)
        .fixed_strings(opts.fixed_strings)
        .build(pattern)
        .with_context(|| format!("Invalid regex pattern: {pattern}"))?;

    let glob_matcher: Option<GlobMatcher> = match opts.glob.as_deref() {
        Some(g) if !g.is_empty() => Some(
            Glob::new(g)
                .context("Invalid glob pattern")?
                .compile_matcher(),
        ),
        _ => None,
    };

    let limit = if opts.limit == 0 { 20 } else { opts.limit };

    if search_root.is_file() {
        let mut searcher = SearcherBuilder::new()
            .binary_detection(BinaryDetection::quit(b'\x00'))
            .line_number(true)
            .build();
        let mut matches = Vec::new();
        let ctx = FileRegexCtx {
            canon_root: &canon_root,
            matcher: &matcher,
            glob_matcher: glob_matcher.as_ref(),
            opts,
            limit,
            shared_count: None,
        };
        let _ = search_single_file(ctx, &search_root, &mut searcher, &mut matches);
        return Ok(matches);
    }

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4);
    let mut wb = build_fast_regex_walker(&canon_root, &search_root);
    wb.threads(threads);

    let shared_count = AtomicUsize::new(0);
    let collected: Mutex<Vec<RegexMatch>> = Mutex::new(Vec::new());

    wb.build_parallel().run(|| {
        let mut searcher = SearcherBuilder::new()
            .binary_detection(BinaryDetection::quit(b'\x00'))
            .line_number(true)
            .build();
        let ctx = FileRegexCtx {
            canon_root: &canon_root,
            matcher: &matcher,
            glob_matcher: glob_matcher.as_ref(),
            opts,
            limit,
            shared_count: Some(&shared_count),
        };
        let count_ref = &shared_count;
        let collected_ref = &collected;
        let mut local_hits: Vec<RegexMatch> = Vec::new();

        Box::new(move |dent_res| {
            if count_ref.load(Ordering::Relaxed) >= limit {
                return WalkState::Quit;
            }
            let Ok(dent) = dent_res else {
                return WalkState::Continue;
            };
            let Some(ft) = dent.file_type() else {
                return WalkState::Continue;
            };
            if !ft.is_file() {
                return WalkState::Continue;
            }
            local_hits.clear();
            let keep_going = search_single_file(ctx, dent.path(), &mut searcher, &mut local_hits);
            if !local_hits.is_empty() {
                if let Ok(mut guard) = collected_ref.lock() {
                    guard.append(&mut local_hits);
                }
            }
            if !keep_going {
                WalkState::Quit
            } else {
                WalkState::Continue
            }
        })
    });

    let mut matches = collected.into_inner().unwrap_or_default();
    matches.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.line.cmp(&b.line)));
    matches.truncate(limit);
    Ok(matches)
}

fn truncate_snippet(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}
