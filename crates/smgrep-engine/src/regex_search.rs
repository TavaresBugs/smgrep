//! Deterministic lexical/regex search (`smg.regex`) using `grep-searcher` and `grep-regex` (ripgrep core),
//! enhanced with production-first hygiene ranking, definition prioritization, and enclosing Tree-sitter AST bounds.

use crate::ignore_rules::{
    allow_ignored_read_from_env, build_fast_regex_walker, check_path_allowed_for_read,
};
use crate::language::Language;
use crate::outline::{extract_outline_from_str, load_ts_language};
use anyhow::{Context, Result};
use globset::{Glob, GlobMatcher};
use grep_regex::RegexMatcherBuilder;
use grep_searcher::sinks::UTF8;
use grep_searcher::{BinaryDetection, SearcherBuilder};
use ignore::WalkState;
use smgrep_core::{
    normalize_rel_path, path_search_tier, resolve_workspace_path_checked, RegexContextLine,
    RegexMatch, RegexOptions, SymbolOutline, WorkspacePathError,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const MAX_SNIPPET_CHARS: usize = 240;
const MAX_AST_ENRICH_FILES: usize = 30;
const MAX_REGEX_AUX_READ_BYTES: u64 = 2 * 1024 * 1024;

fn read_file_bounded(path: &Path, max_bytes: u64) -> Option<Vec<u8>> {
    let meta = fs::metadata(path).ok()?;
    if meta.len() > max_bytes {
        return None;
    }
    let file = fs::File::open(path).ok()?;
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .ok()?;
    if buf.len() as u64 > max_bytes {
        return None;
    }
    Some(buf)
}

#[derive(Clone, Copy)]
struct FileRegexCtx<'a> {
    canon_root: &'a Path,
    matcher: &'a grep_regex::RegexMatcher,
    glob_matcher: Option<&'a GlobMatcher>,
    opts: &'a RegexOptions,
    per_file_cap: usize,
    prod_target: usize,
    collect_cap: usize,
    prod_count: Option<&'a AtomicUsize>,
    total_count: Option<&'a AtomicUsize>,
}

fn search_single_file(
    ctx: FileRegexCtx<'_>,
    file_path: &Path,
    searcher: &mut grep_searcher::Searcher,
    out: &mut Vec<RegexMatch>,
) -> bool {
    let mut rel_cached: Option<String> = None;
    let mut tier_cached: Option<u8> = None;

    if let Some(gm) = ctx.glob_matcher {
        let Ok(rel) = normalize_rel_path(ctx.canon_root, file_path) else {
            return true;
        };
        if rel.is_empty() || !gm.is_match(&rel) {
            return true;
        }
        let tier = path_search_tier(&rel);
        if let (Some(pc), Some(tc)) = (ctx.prod_count, ctx.total_count) {
            if tc.load(Ordering::Relaxed) >= ctx.collect_cap {
                return false;
            }
            if pc.load(Ordering::Relaxed) >= ctx.prod_target {
                return tier == 0;
            }
        }
        rel_cached = Some(rel);
        tier_cached = Some(tier);
    }

    let need_context =
        !ctx.opts.files_with_matches && (ctx.opts.before_context > 0 || ctx.opts.after_context > 0);
    let start_idx = out.len();
    let _ = searcher.search_path(
        ctx.matcher,
        file_path,
        UTF8(|line_num, line| {
            if let (Some(pc), Some(tc)) = (ctx.prod_count, ctx.total_count) {
                if tc.load(Ordering::Relaxed) >= ctx.collect_cap
                    || pc.load(Ordering::Relaxed) >= ctx.prod_target
                {
                    return Ok(false);
                }
            }
            if out.len().saturating_sub(start_idx) >= ctx.per_file_cap {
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
            let tier = *tier_cached.get_or_insert_with(|| path_search_tier(&rel));
            if let Some(pc) = ctx.prod_count {
                if tier > 0 && pc.load(Ordering::Relaxed) >= ctx.prod_target {
                    return Ok(false);
                }
            }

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
                ..Default::default()
            });

            if let (Some(pc), Some(tc)) = (ctx.prod_count, ctx.total_count) {
                let tot = tc.fetch_add(1, Ordering::Relaxed) + 1;
                let prod = if tier == 0 {
                    pc.fetch_add(1, Ordering::Relaxed) + 1
                } else {
                    pc.load(Ordering::Relaxed)
                };
                if ctx.opts.files_with_matches || tot >= ctx.collect_cap || prod >= ctx.prod_target
                {
                    return Ok(false);
                }
                return Ok(true);
            }
            if ctx.opts.files_with_matches {
                return Ok(false);
            }
            Ok(out.len().saturating_sub(start_idx) < ctx.per_file_cap)
        }),
    );

    if need_context && out.len() > start_idx {
        if let Some(bytes) = read_file_bounded(file_path, MAX_REGEX_AUX_READ_BYTES) {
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

    if let (Some(pc), Some(tc)) = (ctx.prod_count, ctx.total_count) {
        tc.load(Ordering::Relaxed) < ctx.collect_cap && pc.load(Ordering::Relaxed) < ctx.prod_target
    } else {
        out.len() < ctx.per_file_cap
    }
}

/// Finds the narrowest enclosing AST outline symbol for a 1-indexed line.
fn enclosing_symbol_for_line(outlines: &[SymbolOutline], line: usize) -> Option<&SymbolOutline> {
    outlines
        .iter()
        .filter(|sym| sym.start_line <= line && line <= sym.end_line)
        .min_by_key(|sym| {
            (
                sym.end_line.saturating_sub(sym.start_line),
                if sym.start_line == line { 0u8 } else { 1u8 },
                sym.start_line,
            )
        })
}

/// Enriches candidate matches with enclosing Tree-sitter AST symbols and prioritizes
/// source files over tests/docs and definition files before call sites.
fn enrich_and_rank_matches(
    canon_root: &Path,
    matches: &mut Vec<RegexMatch>,
    limit: usize,
    files_only: bool,
) {
    if matches.is_empty() {
        return;
    }

    // Group cleanly by hygiene tier first (`0` source, `1` tests/fixtures, `2` docs/data).
    matches.sort_by(|a, b| {
        path_search_tier(&a.path)
            .cmp(&path_search_tier(&b.path))
            .then_with(|| a.path.cmp(&b.path))
            .then_with(|| a.line.cmp(&b.line))
    });

    if files_only {
        matches.truncate(limit);
        return;
    }

    let mut outlines_by_path: HashMap<String, Vec<SymbolOutline>> = HashMap::new();
    let mut visited: HashSet<String> = HashSet::new();
    for m in matches.iter() {
        if !visited.insert(m.path.clone()) {
            continue;
        }
        if visited.len() > MAX_AST_ENRICH_FILES {
            break;
        }
        let abs = canon_root.join(&m.path);
        let lang = Language::from_path(&abs);
        if load_ts_language(lang).is_none() {
            continue;
        }
        let Some(bytes) = read_file_bounded(&abs, MAX_REGEX_AUX_READ_BYTES) else {
            continue;
        };
        let src = String::from_utf8_lossy(&bytes);
        if let Ok(syms) = extract_outline_from_str(lang, &src) {
            if !syms.is_empty() {
                outlines_by_path.insert(m.path.clone(), syms);
            }
        }
    }

    let mut decl_files: HashSet<String> = HashSet::new();
    for m in matches.iter_mut() {
        let Some(syms) = outlines_by_path.get(&m.path) else {
            continue;
        };
        if let Some(sym) = enclosing_symbol_for_line(syms, m.line) {
            if sym.start_line == m.line {
                decl_files.insert(m.path.clone());
            }
            m.symbol = Some(sym.name.clone());
            m.symbol_kind = Some(sym.kind.clone());
            m.symbol_range = Some([sym.start_line, sym.end_line]);
        }
    }

    matches.sort_by(|a, b| {
        let a_tier = path_search_tier(&a.path);
        let b_tier = path_search_tier(&b.path);
        let a_decl = u8::from(!decl_files.contains(&a.path));
        let b_decl = u8::from(!decl_files.contains(&b.path));
        a_tier
            .cmp(&b_tier)
            .then_with(|| a_decl.cmp(&b_decl))
            .then_with(|| a.path.cmp(&b.path))
            .then_with(|| a.line.cmp(&b.line))
    });
    matches.truncate(limit);
}

fn resolve_regex_targets(
    canon_root: &Path,
    opts: &RegexOptions,
    allow_ignored: bool,
) -> Result<Vec<PathBuf>> {
    let rels = opts.effective_paths();
    if rels.is_empty() {
        return Ok(vec![canon_root.to_path_buf()]);
    }
    let mut targets = Vec::with_capacity(rels.len());
    let mut seen = HashSet::with_capacity(rels.len());
    let mut first_missing: Option<WorkspacePathError> = None;
    for rel in rels {
        match resolve_workspace_path_checked(canon_root, &rel) {
            Ok(resolved) => {
                if resolved != canon_root {
                    check_path_allowed_for_read(canon_root, &resolved, allow_ignored)?;
                }
                if seen.insert(resolved.clone()) {
                    targets.push(resolved);
                }
            }
            Err(err @ WorkspacePathError::NotFound { .. }) => {
                if first_missing.is_none() {
                    first_missing = Some(err);
                }
            }
            Err(fatal) => return Err(fatal.into()),
        }
    }
    if targets.is_empty() {
        if let Some(err) = first_missing {
            return Err(err.into());
        }
    }
    Ok(targets)
}

pub fn regex_search(
    workspace_root: &Path,
    pattern: &str,
    opts: &RegexOptions,
) -> Result<Vec<RegexMatch>> {
    regex_search_with_allow_ignored(workspace_root, pattern, opts, allow_ignored_read_from_env())
}

pub fn regex_search_with_allow_ignored(
    workspace_root: &Path,
    pattern: &str,
    opts: &RegexOptions,
    allow_ignored: bool,
) -> Result<Vec<RegexMatch>> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;

    let targets = resolve_regex_targets(&canon_root, opts, allow_ignored)?;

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

    if targets.iter().all(|p| p.is_file()) {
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
            per_file_cap: limit,
            prod_target: limit,
            collect_cap: limit,
            prod_count: None,
            total_count: None,
        };
        for file_target in &targets {
            let _ = search_single_file(ctx, file_target, &mut searcher, &mut matches);
        }
        enrich_and_rank_matches(&canon_root, &mut matches, limit, opts.files_with_matches);
        return Ok(matches);
    }

    let prod_target = if opts.files_with_matches {
        (limit * 2).clamp(20, 80)
    } else {
        (limit * 3).clamp(30, 120)
    };
    let collect_cap = if opts.files_with_matches {
        (limit * 4).clamp(40, 160)
    } else {
        (limit * 6).clamp(80, 240)
    };

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4);
    let mut wb = build_fast_regex_walker(&canon_root, &targets[0]);
    for extra in &targets[1..] {
        wb.add(extra);
    }
    wb.threads(threads);

    let prod_count = AtomicUsize::new(0);
    let total_count = AtomicUsize::new(0);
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
            per_file_cap: limit,
            prod_target,
            collect_cap,
            prod_count: Some(&prod_count),
            total_count: Some(&total_count),
        };
        let prod_ref = &prod_count;
        let total_ref = &total_count;
        let collected_ref = &collected;
        let mut local_hits: Vec<RegexMatch> = Vec::new();

        Box::new(move |dent_res| {
            if total_ref.load(Ordering::Relaxed) >= collect_cap
                || prod_ref.load(Ordering::Relaxed) >= prod_target
            {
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
    enrich_and_rank_matches(&canon_root, &mut matches, limit, opts.files_with_matches);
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

#[cfg(test)]
mod tests {
    use super::{read_file_bounded, regex_search, regex_search_with_allow_ignored};
    use smgrep_core::RegexOptions;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn prioritizes_source_and_definitions_above_tests_and_annotates_ast_symbols() {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::create_dir_all(dir.path().join("tests")).unwrap();

        fs::write(
            dir.path().join("src/use_it.ts"),
            "export function runFlow() {\n  return computeTokenHash('abc');\n}\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("src/ids.ts"),
            "export function computeTokenHash(raw: string): string {\n  return raw.trim();\n}\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("tests/ids.test.ts"),
            "describe('computeTokenHash', () => {\n  it('works', () => computeTokenHash('x'));\n});\n",
        )
        .unwrap();

        let matches = regex_search(
            dir.path(),
            "computeTokenHash",
            &RegexOptions {
                limit: 3,
                ..RegexOptions::default()
            },
        )
        .unwrap();

        assert_eq!(matches.len(), 3);
        assert_eq!(matches[0].path, "src/ids.ts");
        assert_eq!(matches[0].symbol.as_deref(), Some("computeTokenHash"));
        assert_eq!(matches[0].symbol_kind.as_deref(), Some("function"));
        assert_eq!(matches[0].symbol_range, Some([1, 3]));
        assert_eq!(matches[1].path, "src/use_it.ts");
        assert_eq!(matches[1].symbol.as_deref(), Some("runFlow"));
        assert_eq!(matches[1].symbol_range, Some([1, 3]));
        assert_eq!(matches[2].path, "tests/ids.test.ts");
    }

    #[test]
    fn supports_multiple_explicit_files_and_directories() {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("pkg_a")).unwrap();
        fs::create_dir_all(dir.path().join("pkg_b")).unwrap();
        fs::create_dir_all(dir.path().join("pkg_c")).unwrap();

        fs::write(dir.path().join("pkg_a/one.ts"), "const needle = 1;\n").unwrap();
        fs::write(dir.path().join("pkg_a/two.ts"), "const needle = 2;\n").unwrap();
        fs::write(dir.path().join("pkg_b/three.ts"), "const needle = 3;\n").unwrap();
        fs::write(dir.path().join("pkg_c/ignored.ts"), "const needle = 4;\n").unwrap();

        let file_matches = regex_search(
            dir.path(),
            "needle",
            &RegexOptions {
                paths: vec!["pkg_a/one.ts".into(), "pkg_b/three.ts".into()],
                ..RegexOptions::default()
            },
        )
        .unwrap();
        let file_paths: Vec<&str> = file_matches.iter().map(|m| m.path.as_str()).collect();
        assert_eq!(file_paths, vec!["pkg_a/one.ts", "pkg_b/three.ts"]);

        let dir_matches = regex_search(
            dir.path(),
            "needle",
            &RegexOptions {
                paths: vec!["pkg_a".into(), "pkg_b".into()],
                ..RegexOptions::default()
            },
        )
        .unwrap();
        assert_eq!(dir_matches.len(), 3);
        assert!(dir_matches.iter().all(|m| !m.path.starts_with("pkg_c/")));

        // Partial missing paths in multi-path filters preserve existing directories
        let partial_missing = regex_search(
            dir.path(),
            "needle",
            &RegexOptions {
                paths: vec!["pkg_a".into(), "missing_pkg".into()],
                ..RegexOptions::default()
            },
        )
        .unwrap();
        assert_eq!(partial_missing.len(), 2);

        // If all targets are missing, still fail explicitly
        let all_missing = regex_search(
            dir.path(),
            "needle",
            &RegexOptions {
                paths: vec!["missing_a".into(), "missing_b".into()],
                ..RegexOptions::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(all_missing.contains("File not found: missing_a."));

        // Security boundary escapes always fail immediately even beside valid targets
        let escape_err = regex_search(
            dir.path(),
            "needle",
            &RegexOptions {
                paths: vec!["pkg_a".into(), "../outside".into()],
                ..RegexOptions::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert_eq!(escape_err, smgrep_core::WORKSPACE_ESCAPE_ERR);
    }

    #[test]
    fn blocks_explicit_and_walked_secrets_internal_dirs_and_ignored_files() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("certs")).unwrap();
        fs::create_dir_all(root.join("secrets")).unwrap();
        fs::create_dir_all(root.join(".git")).unwrap();
        fs::create_dir_all(root.join(".smgrep")).unwrap();

        fs::write(root.join(".gitignore"), "ignored_secret.txt\n").unwrap();
        fs::write(root.join(".env"), "NEEDLE=secret_env\n").unwrap();
        fs::write(root.join(".env.local"), "NEEDLE=secret_env_local\n").unwrap();
        fs::write(root.join(".env.example"), "NEEDLE=safe_template\n").unwrap();
        fs::write(root.join("certs/server.pem"), "NEEDLE=secret_pem\n").unwrap();
        fs::write(root.join("secrets/id_rsa"), "NEEDLE=secret_ssh\n").unwrap();
        fs::write(root.join(".git/config"), "NEEDLE=secret_git\n").unwrap();
        fs::write(
            root.join(".smgrep/manifest.json"),
            "{\"k\":\"NEEDLE=secret_smgrep\"}\n",
        )
        .unwrap();
        fs::write(root.join("ignored_secret.txt"), "NEEDLE=secret_ignored\n").unwrap();
        fs::write(
            root.join("src/app.rs"),
            "pub const NEEDLE: &str = \"public_ok\";\n",
        )
        .unwrap();

        #[cfg(unix)]
        std::os::unix::fs::symlink(root.join(".env"), root.join("innocent.txt")).unwrap();

        for blocked in [
            vec![".env"],
            vec![".env.local"],
            vec!["certs/server.pem"],
            vec!["secrets/id_rsa"],
            vec![".git/config"],
            vec![".git"],
            vec![".smgrep/manifest.json"],
            vec![".smgrep"],
            vec!["ignored_secret.txt"],
            vec!["src", ".env"],
            #[cfg(unix)]
            vec!["innocent.txt"],
        ] {
            let err = regex_search(
                root,
                "NEEDLE",
                &RegexOptions {
                    paths: blocked.into_iter().map(String::from).collect(),
                    ..RegexOptions::default()
                },
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("Access denied"),
                "expected Access denied, got: {err}"
            );
        }

        let walked = regex_search(root, "NEEDLE", &RegexOptions::default()).unwrap();
        let walked_paths: Vec<&str> = walked.iter().map(|m| m.path.as_str()).collect();
        assert_eq!(walked_paths, vec!["src/app.rs"]);

        let example = regex_search(
            root,
            "NEEDLE",
            &RegexOptions {
                paths: vec![".env.example".into()],
                ..RegexOptions::default()
            },
        )
        .unwrap();
        assert_eq!(example.len(), 1);
        assert_eq!(example[0].path, ".env.example");
        assert!(example[0].text.contains("safe_template"));
    }

    #[test]
    fn read_file_bounded_rejects_oversized_and_allows_within_cap() {
        let dir = TempDir::new().unwrap();
        let small = dir.path().join("small.txt");
        let exact = dir.path().join("exact.txt");
        let big = dir.path().join("big.txt");
        fs::write(&small, b"hello").unwrap();
        fs::write(&exact, vec![b'a'; 16]).unwrap();
        fs::write(&big, vec![b'b'; 17]).unwrap();

        assert_eq!(
            read_file_bounded(&small, 16).as_deref(),
            Some(&b"hello"[..])
        );
        assert_eq!(read_file_bounded(&exact, 16).map(|b| b.len()), Some(16));
        assert!(
            read_file_bounded(&big, 16).is_none(),
            "expected None when file exceeds max_bytes"
        );
    }

    #[test]
    fn regex_search_with_allow_ignored_toggles_gitignored_while_blocking_secrets() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::write(root.join(".gitignore"), "ignored_notes.txt\n").unwrap();
        fs::write(root.join("ignored_notes.txt"), "NEEDLE=from_ignored\n").unwrap();
        fs::write(root.join(".env"), "NEEDLE=from_env\n").unwrap();

        let opts_ignored = RegexOptions {
            paths: vec!["ignored_notes.txt".into()],
            ..RegexOptions::default()
        };
        let denied = regex_search_with_allow_ignored(root, "NEEDLE", &opts_ignored, false);
        assert!(denied.is_err());

        let allowed = regex_search_with_allow_ignored(root, "NEEDLE", &opts_ignored, true)
            .expect("allow_ignored=true should read explicit gitignored non-secret file");
        assert_eq!(allowed.len(), 1);
        assert_eq!(allowed[0].path, "ignored_notes.txt");

        let opts_env = RegexOptions {
            paths: vec![".env".into()],
            ..RegexOptions::default()
        };
        assert!(regex_search_with_allow_ignored(root, "NEEDLE", &opts_env, false).is_err());
        assert!(regex_search_with_allow_ignored(root, "NEEDLE", &opts_env, true).is_err());
    }
}
