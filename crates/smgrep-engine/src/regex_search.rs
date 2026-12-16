//! Busca lexical / regex determinística (`code.regex`) usando `grep-searcher` e `grep-regex` (motor do ripgrep).

use crate::ignore_rules::build_walker;
use anyhow::{Context, Result};
use smgrep_core::{normalize_rel_path, resolve_workspace_path, RegexMatch, RegexOptions};
use globset::{Glob, GlobMatcher};
use grep_regex::RegexMatcherBuilder;
use grep_searcher::sinks::UTF8;
use grep_searcher::{BinaryDetection, SearcherBuilder};
use std::path::Path;

const MAX_SNIPPET_CHARS: usize = 240;

pub fn regex_search(
    workspace_root: &Path,
    pattern: &str,
    opts: &RegexOptions,
) -> Result<Vec<RegexMatch>> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Workspace inválido: {}", workspace_root.display()))?;

    let search_root = match opts.path.as_deref() {
        Some(rel) if !rel.is_empty() && rel != "." => resolve_workspace_path(&canon_root, rel)?,
        _ => canon_root.clone(),
    };

    let matcher = RegexMatcherBuilder::new()
        .case_insensitive(opts.case_insensitive)
        .build(pattern)
        .with_context(|| format!("Padrão regex inválido: {pattern}"))?;

    let glob_matcher: Option<GlobMatcher> = match opts.glob.as_deref() {
        Some(g) if !g.is_empty() => Some(Glob::new(g).context("Glob inválido")?.compile_matcher()),
        _ => None,
    };

    let limit = if opts.limit == 0 { 20 } else { opts.limit };
    let mut searcher = SearcherBuilder::new()
        .binary_detection(BinaryDetection::quit(b'\x00'))
        .line_number(true)
        .build();

    let mut matches = Vec::new();
    let walker = build_walker(&canon_root, &search_root).build();

    for dent in walker.flatten() {
        if matches.len() >= limit {
            break;
        }
        let Some(ft) = dent.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }

        let file_path = dent.path();
        let rel = match normalize_rel_path(&canon_root, file_path) {
            Ok(r) if !r.is_empty() => r,
            _ => continue,
        };

        if let Some(ref gm) = glob_matcher {
            if !gm.is_match(&rel) {
                continue;
            }
        }

        let _ = searcher.search_path(
            &matcher,
            file_path,
            UTF8(|line_num, line| {
                if matches.len() >= limit {
                    return Ok(false);
                }

                let col = match grep_matcher::Matcher::find(&matcher, line.as_bytes()) {
                    Ok(Some(m)) => line[..m.start()].chars().count() + 1,
                    _ => 1,
                };

                let trimmed = line.trim();
                let snippet = truncate_snippet(trimmed, MAX_SNIPPET_CHARS);

                matches.push(RegexMatch {
                    path: rel.clone(),
                    line: line_num as usize,
                    column: col,
                    text: snippet,
                });

                Ok(matches.len() < limit)
            }),
        );
    }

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
