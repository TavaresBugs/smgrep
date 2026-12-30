//! Search/grep cascade heuristics (`<= 150L` symbol inlining, `0`-hit semantic fallback, and lookup).

use super::{
    format_numbered_lines, render, resolve_target_root, DirectGrepOpts, DirectSearchOpts, FlatHit,
    FlatMatch, FlatStatus, FlatSym, JsLookupOpts, SandboxBackend, SandboxRunner,
};
use anyhow::Result;
use smgrep_core::{
    FilesOptions, PathFilter, ReadSymbolResult, RegexContextLine, RegexMatch, RegexOptions,
    SearchHit, SearchMode, SearchOptions, SymbolOutline,
};
use std::collections::{HashMap, HashSet};
use std::path::Path;

const DEFAULT_SMART_INLINE_MAX_LINES: usize = 150;
const SMART_INLINE_BROAD_SWEEP_MAX_LINES: usize = 40;
const SMART_INLINE_FOCUSED_MAX_SYMBOLS: usize = 4;
const SMART_INLINE_MAX_CANDIDATES: usize = 8;
const SMART_INLINE_BUDGET_SAFETY_MARGIN: usize = 256;

fn merged_grep_paths(path: Option<&str>, paths: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for raw in path.into_iter().chain(paths.iter().map(String::as_str)) {
        for part in raw.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() || trimmed == "." {
                continue;
            }
            if !out.iter().any(|existing| existing == trimmed) {
                out.push(trimmed.to_string());
            }
        }
    }
    out
}

fn dedup_rel_paths(paths: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for p in paths {
        let clean = p.strip_prefix("./").unwrap_or(&p).to_string();
        if !clean.is_empty() && seen.insert(clean.clone()) {
            out.push(clean);
        }
    }
    out
}

impl SandboxRunner {
    /// Executes declarative semantic/hybrid/lexical search directly via backend without spawning QuickJS.
    pub async fn search_direct(&self, opts: DirectSearchOpts) -> Result<String> {
        self.search_direct_with_budget(opts, self.config.max_output_bytes)
            .await
    }

    pub(crate) async fn search_direct_with_budget(
        &self,
        opts: DirectSearchOpts,
        max_output_bytes: usize,
    ) -> Result<String> {
        let trimmed = opts.query.trim();
        if trimmed.is_empty() {
            anyhow::bail!("search: `query` cannot be empty");
        }
        let root = resolve_target_root(
            &self.default_root,
            &self.config.allowed_roots,
            opts.root.as_deref(),
        )?;

        if opts.lookup {
            let flat = execute_lookup(
                self.backend.as_ref(),
                &root,
                trimmed,
                JsLookupOpts {
                    limit: opts.limit,
                    path: opts.path,
                    root: None,
                },
            )
            .await?;
            let val = if opts.files_only {
                serde_json::to_value(dedup_rel_paths(flat.into_iter().map(|h| h.path)))?
            } else {
                serde_json::to_value(flat)?
            };
            return Ok(render::render_compact_output(&val, &[], max_output_bytes));
        }

        let default_opts = SearchOptions::default();
        let search_opts = SearchOptions {
            path: opts.path.clone(),
            mode: opts.mode,
            per_file: opts.per_file.unwrap_or(default_opts.per_file),
            content: opts.content && !opts.files_only,
            snippet_lines: if opts.files_only || opts.content {
                None
            } else {
                opts.snippet_lines.filter(|&n| n > 0)
            },
            strict: opts.strict,
            limit: opts.limit.unwrap_or(8).clamp(1, 50),
            ..default_opts
        };

        let inline_max = if opts.files_only {
            0
        } else {
            opts.inline_max_lines
                .unwrap_or(DEFAULT_SMART_INLINE_MAX_LINES)
        };
        let val = match self.backend.search(&root, trimmed, search_opts).await {
            Ok(mut hits) => {
                if opts.files_only {
                    serde_json::to_value(dedup_rel_paths(hits.into_iter().map(|h| h.path)))?
                } else {
                    if !opts.content && inline_max > 0 {
                        self.promote_short_search_hits(
                            &root,
                            &mut hits,
                            inline_max,
                            max_output_bytes,
                        )
                        .await;
                    }
                    serde_json::to_value(hits_to_flat(hits))?
                }
            }
            Err(err)
                if opts.mode == SearchMode::Hybrid && !opts.strict && is_unindexed_error(&err) =>
            {
                let flat = execute_lookup(
                    self.backend.as_ref(),
                    &root,
                    trimmed,
                    JsLookupOpts {
                        limit: opts.limit,
                        path: opts.path,
                        root: None,
                    },
                )
                .await?;
                if opts.files_only {
                    serde_json::to_value(dedup_rel_paths(flat.into_iter().map(|h| h.path)))?
                } else {
                    let budget = max_output_bytes.saturating_sub(UNINDEXED_NOTE.len());
                    let body =
                        render::render_compact_output(&serde_json::to_value(flat)?, &[], budget);
                    return Ok(format!("{UNINDEXED_NOTE}{body}"));
                }
            }
            Err(err) => return Err(err),
        };
        Ok(render::render_compact_output(&val, &[], max_output_bytes))
    }

    /// Executes filtered `grep-searcher` regex/literal search (or filtered file listing when `pattern` is omitted)
    /// directly via backend without spawning QuickJS.
    pub async fn grep_direct(&self, opts: DirectGrepOpts) -> Result<String> {
        self.grep_direct_with_budget(opts, self.config.max_output_bytes)
            .await
    }

    pub(crate) async fn grep_direct_with_budget(
        &self,
        opts: DirectGrepOpts,
        max_output_bytes: usize,
    ) -> Result<String> {
        let root = resolve_target_root(
            &self.default_root,
            &self.config.allowed_roots,
            opts.root.as_deref(),
        )?;
        let pattern = opts
            .pattern
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let merged_paths = merged_grep_paths(opts.path.as_deref(), &opts.paths);
        let (rx_path, rx_paths) = match merged_paths.len() {
            0 => (None, Vec::new()),
            1 => (Some(merged_paths[0].clone()), Vec::new()),
            _ => (None, merged_paths),
        };

        let val = if let Some(pat) = pattern {
            let ctx = opts.context.unwrap_or(0).min(5);
            let rx_opts = RegexOptions {
                path: rx_path,
                paths: rx_paths,
                glob: opts.glob.clone(),
                case_insensitive: opts.case_insensitive,
                word_regexp: opts.word,
                fixed_strings: opts.fixed,
                files_with_matches: opts.files_only,
                before_context: ctx,
                after_context: ctx,
                limit: opts.limit.unwrap_or(20).clamp(1, 200),
            };
            let mut matches = self.backend.regex(&root, pat, rx_opts).await?;
            if opts.files_only {
                let paths: Vec<String> = matches.into_iter().map(|m| m.path).collect();
                serde_json::to_value(paths)?
            } else if matches.is_empty() {
                if let Some(hint_output) = self
                    .regex_zero_hit_fallback(&root, pat, &opts, max_output_bytes)
                    .await
                {
                    return Ok(hint_output);
                }
                serde_json::to_value(Vec::<FlatMatch>::new())?
            } else {
                let inline_max = opts
                    .inline_max_lines
                    .unwrap_or(DEFAULT_SMART_INLINE_MAX_LINES);
                if ctx == 0 && inline_max >= 2 {
                    self.inline_short_regex_symbols(
                        &root,
                        &mut matches,
                        inline_max,
                        max_output_bytes,
                    )
                    .await;
                }
                let flat: Vec<FlatMatch> = matches.into_iter().map(match_to_flat).collect();
                serde_json::to_value(flat)?
            }
        } else {
            let entries = self
                .backend
                .files(
                    &root,
                    FilesOptions {
                        glob: opts.glob,
                        path: rx_path.or_else(|| rx_paths.into_iter().next()),
                        limit: opts.limit.unwrap_or(60).clamp(1, 200),
                    },
                )
                .await?;
            let paths: Vec<String> = entries.into_iter().map(|e| e.path).collect();
            serde_json::to_value(paths)?
        };
        Ok(render::render_compact_output(&val, &[], max_output_bytes))
    }
}

pub(crate) const MAX_OUTLINE_BATCH_PATHS: usize = 25;

pub(crate) async fn execute_outline_flat(
    backend: &dyn SandboxBackend,
    root: &Path,
    paths: &[String],
) -> Result<Vec<FlatSym>> {
    let (flat, _) = execute_outline_flat_with_warning(backend, root, paths).await?;
    Ok(flat)
}

pub(crate) async fn execute_outline_flat_with_warning(
    backend: &dyn SandboxBackend,
    root: &Path,
    paths: &[String],
) -> Result<(Vec<FlatSym>, Option<String>)> {
    let mut flat = Vec::new();
    for p in paths.iter().take(MAX_OUTLINE_BATCH_PATHS) {
        let syms = backend.outline(root, p).await?;
        flat.extend(syms.into_iter().map(|s| FlatSym {
            path: Some(p.clone()),
            kind: s.kind,
            name: s.name,
            start: s.start_line,
            end: s.end_line,
            sig: s.signature,
        }));
    }
    let warning = if paths.len() > MAX_OUTLINE_BATCH_PATHS {
        let omitted = paths.len() - MAX_OUTLINE_BATCH_PATHS;
        Some(format!(
            "outline: truncated to first {MAX_OUTLINE_BATCH_PATHS} paths ({omitted} omitted)"
        ))
    } else {
        None
    };
    Ok((flat, warning))
}

pub(crate) async fn execute_bounded_read(
    backend: &dyn SandboxBackend,
    root: &Path,
    path: &str,
    start: usize,
    end: usize,
) -> Result<String> {
    let max_lines = smgrep_engine::read::DEFAULT_READ_MAX_LINES;
    let capped_end = end.min(start.saturating_add(max_lines - 1));
    let probe_eof = end == capped_end && capped_end == start.saturating_add(max_lines - 1);
    let request_end = if probe_eof {
        capped_end.saturating_add(1)
    } else {
        capped_end
    };
    let raw = backend.read(root, path, start, request_end).await?;
    let all_lines: Vec<&str> = if raw.is_empty() {
        Vec::new()
    } else {
        raw.split('\n').collect()
    };
    let (has_more, line_count, display_raw) = if all_lines.len() > max_lines {
        (true, max_lines, all_lines[..max_lines].join("\n"))
    } else {
        (false, all_lines.len(), raw)
    };
    let actual_end = if line_count == 0 {
        start
    } else {
        start + line_count - 1
    };
    let truncated_note = if end > capped_end && (has_more || line_count >= max_lines) {
        format!(
            " (truncated to {max_lines} lines; pass smaller range; next line {})",
            actual_end + 1
        )
    } else if has_more {
        format!(
            " (truncated to {max_lines} lines; more lines after {actual_end}; next line {})",
            actual_end + 1
        )
    } else {
        String::new()
    };
    let header = format!("{path}:{start}-{actual_end}{truncated_note}");
    if display_raw.is_empty() {
        return Ok(format!("{header}\n(empty)"));
    }
    let inferred = render::fence_lang_from_path(path);
    let lang = if inferred.is_empty() {
        "text"
    } else {
        inferred
    };
    Ok(format!(
        "{header}\n{}",
        render::fence_block(lang, &format_numbered_lines(&display_raw, start))
    ))
}

pub(crate) async fn execute_read_symbols(
    backend: &dyn SandboxBackend,
    root: &Path,
    path: &str,
    symbols: &[String],
    start_line: Option<usize>,
    max_lines: Option<usize>,
) -> Result<Vec<ReadSymbolResult>> {
    let (results, errs) =
        execute_read_symbols_partial(backend, root, path, symbols, start_line, max_lines).await?;
    if !errs.is_empty() && results.is_empty() {
        anyhow::bail!("{}", errs[0]);
    }
    if !errs.is_empty() {
        anyhow::bail!("{}", errs.join("; "));
    }
    Ok(results)
}

pub(crate) async fn execute_read_symbols_partial(
    backend: &dyn SandboxBackend,
    root: &Path,
    path: &str,
    symbols: &[String],
    start_line: Option<usize>,
    max_lines: Option<usize>,
) -> Result<(Vec<ReadSymbolResult>, Vec<String>)> {
    execute_read_symbols_partial_with_budget(
        backend,
        root,
        path,
        symbols,
        start_line,
        max_lines,
        smgrep_core::max_output_bytes_from_env(),
    )
    .await
}

pub(crate) async fn execute_read_symbols_partial_with_budget(
    backend: &dyn SandboxBackend,
    root: &Path,
    path: &str,
    symbols: &[String],
    start_line: Option<usize>,
    max_lines: Option<usize>,
    byte_budget: usize,
) -> Result<(Vec<ReadSymbolResult>, Vec<String>)> {
    let mut results = Vec::with_capacity(symbols.len());
    let mut errs = Vec::new();
    let hint = if symbols.len() == 1 { start_line } else { None };
    let mut used_bytes = 0usize;
    for (idx, sym) in symbols.iter().enumerate() {
        match backend.read_symbol(root, path, sym, hint, max_lines).await {
            Ok(mut res) => {
                res.content = format_numbered_lines(&res.content, res.start);
                used_bytes = used_bytes.saturating_add(res.content.len().saturating_add(96));
                results.push(res);
                if used_bytes >= byte_budget && idx + 1 < symbols.len() {
                    let skipped = symbols[idx + 1..].join(", ");
                    errs.push(format!(
                        "Stopped symbol batch after {}/{} symbols: output budget ({byte_budget} bytes) reached; skipped: {skipped}",
                        results.len(),
                        symbols.len()
                    ));
                    break;
                }
            }
            Err(err) => {
                let msg = err.to_string();
                if msg.contains("Access denied:")
                    || msg.contains("Workspace escape")
                    || msg.starts_with("Invalid workspace")
                {
                    return Err(err);
                }
                errs.push(format!("{path}:{sym}: {msg}"));
            }
        }
    }
    Ok((results, errs))
}

pub(crate) async fn execute_status_flat(
    backend: &dyn SandboxBackend,
    root: &Path,
) -> Result<FlatStatus> {
    let st = backend.status(root).await?;
    let size_mb = ((st.index_size_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0;
    Ok(FlatStatus {
        ready: st.ready,
        model: st.model,
        dims: st.dimensions,
        files: st.indexed_files,
        chunks: st.indexed_chunks,
        size_mb,
        stale_files: st.stale_files,
        unsupported_model: st.unsupported_model,
    })
}

pub(super) fn match_to_flat(m: RegexMatch) -> FlatMatch {
    FlatMatch {
        path: m.path,
        line: m.line,
        col: m.column,
        text: m.text,
        symbol: m.symbol,
        symbol_kind: m.symbol_kind,
        symbol_range: m.symbol_range,
        before: m.before,
        after: m.after,
    }
}

/// Converts a regex/literal pattern into clean query terms for semantic/BM25 fallback on `0` hits.
fn build_semantic_fallback_query(pattern: &str) -> Option<String> {
    let mut tokens: Vec<&str> = Vec::new();
    for tok in pattern.split(|c: char| !c.is_alphanumeric() && c != '_') {
        let trimmed = tok.trim();
        if trimmed.len() >= 3 && !tokens.contains(&trimmed) {
            tokens.push(trimmed);
            if tokens.len() >= 8 {
                break;
            }
        }
    }
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" "))
    }
}

fn is_container_symbol_kind(kind: &str) -> bool {
    matches!(
        kind,
        "class" | "impl" | "mod" | "module" | "trait" | "namespace"
    )
}

/// Expands cut non-container AST symbols crossing chunk edges up to `max_lines` without reordering hits.
fn compute_expanded_symbol_bounds(
    orig_start: usize,
    orig_end: usize,
    symbols: &[SymbolOutline],
    max_lines: usize,
) -> (usize, usize) {
    if orig_start == 0 || orig_end < orig_start || max_lines == 0 {
        return (orig_start, orig_end);
    }
    let (mut ns, mut ne) = (orig_start, orig_end);
    for sym in symbols {
        if is_container_symbol_kind(&sym.kind) {
            continue;
        }
        let ss = sym.start_line;
        let se = sym.end_line;
        if ss == 0 || se < ss || se - ss >= max_lines {
            continue;
        }
        if ss <= ne && se >= ns {
            let cuts_end = ss >= orig_start && ss <= orig_end && se > ne;
            let cuts_start = se >= orig_start && se <= orig_end && ss < ns;
            if cuts_end || cuts_start {
                let cand_s = ns.min(ss);
                let cand_e = ne.max(se);
                if cand_e - cand_s < max_lines {
                    ns = cand_s;
                    ne = cand_e;
                }
            }
        }
    }
    (ns, ne)
}

impl SandboxRunner {
    /// Expands chunk borders to avoid cutting non-container AST symbols (`<= max_lines`)
    /// and cascade-fills top ranked search hits into leftover `max_output_bytes` slack.
    async fn promote_short_search_hits(
        &self,
        root: &Path,
        hits: &mut [SearchHit],
        max_lines: usize,
        max_output_bytes: usize,
    ) {
        let mut unique_paths: Vec<String> = Vec::new();
        for hit in hits.iter().take(SMART_INLINE_MAX_CANDIDATES) {
            if hit.content.is_some()
                || hit.start_line == 0
                || hit.end_line < hit.start_line
                || hit
                    .kind
                    .as_deref()
                    .is_some_and(|k| k.starts_with("visual:") || k.starts_with("audio:"))
            {
                continue;
            }
            if !unique_paths.iter().any(|p| p == &hit.path) {
                unique_paths.push(hit.path.clone());
            }
        }
        let mut outline_cache: HashMap<String, Vec<SymbolOutline>> =
            HashMap::with_capacity(unique_paths.len());
        let mut join_set = tokio::task::JoinSet::new();
        for path in unique_paths {
            let backend = self.backend.clone();
            let root_buf = root.to_path_buf();
            join_set.spawn(async move {
                let syms = backend.outline(&root_buf, &path).await.unwrap_or_default();
                (path, syms)
            });
        }
        while let Some(res) = join_set.join_next().await {
            if let Ok((path, syms)) = res {
                outline_cache.insert(path, syms);
            }
        }
        for hit in hits.iter_mut().take(SMART_INLINE_MAX_CANDIDATES) {
            if hit.content.is_some()
                || hit.start_line == 0
                || hit.end_line < hit.start_line
                || hit
                    .kind
                    .as_deref()
                    .is_some_and(|k| k.starts_with("visual:") || k.starts_with("audio:"))
            {
                continue;
            }
            if let Some(syms) = outline_cache.get(&hit.path) {
                let (ns, ne) =
                    compute_expanded_symbol_bounds(hit.start_line, hit.end_line, syms, max_lines);
                hit.start_line = ns;
                hit.end_line = ne;
            }
        }

        let Ok(base_val) = serde_json::to_value(hits_to_flat(hits.to_vec())) else {
            return;
        };
        let base_bytes = render::measure_compact_output_bytes(&base_val);
        let mut remaining = max_output_bytes
            .saturating_sub(base_bytes)
            .saturating_sub(SMART_INLINE_BUDGET_SAFETY_MARGIN);
        if remaining < 80 {
            return;
        }

        let mut expanded = 0usize;
        for hit in hits.iter_mut() {
            if expanded >= SMART_INLINE_MAX_CANDIDATES || remaining < 80 {
                break;
            }
            if hit.content.is_some()
                || hit.start_line == 0
                || hit.end_line < hit.start_line
                || hit
                    .kind
                    .as_deref()
                    .is_some_and(|k| k.starts_with("visual:") || k.starts_with("audio:"))
            {
                continue;
            }
            let span = hit.end_line - hit.start_line + 1;
            if span > max_lines {
                continue;
            }
            let Ok(code) = self
                .backend
                .read(root, &hit.path, hit.start_line, hit.end_line)
                .await
            else {
                continue;
            };
            let trimmed = code.trim_end_matches(['\n', '\r']);
            if trimmed.is_empty() {
                continue;
            }
            let formatted_len = smgrep_core::format_numbered_lines(trimmed, hit.start_line).len();
            let old_snippet_len = hit.snippet.as_ref().map_or(0, |s| s.trim_end().len());
            let delta_bytes = formatted_len.saturating_sub(old_snippet_len) + 16;
            if delta_bytes > remaining {
                continue;
            }
            remaining = remaining.saturating_sub(delta_bytes);
            hit.content = Some(trimmed.to_string());
            expanded += 1;
        }
    }

    /// Cascade-fills enclosing AST symbols (`2..=max_lines`) into leftover `max_output_bytes` slack
    /// for top definitions or focused source matches (`<= 4` prod symbols) without truncating later matches.
    async fn inline_short_regex_symbols(
        &self,
        root: &Path,
        matches: &mut [RegexMatch],
        max_lines: usize,
        max_output_bytes: usize,
    ) {
        let mut unique_prod_symbols: HashSet<(&str, usize, usize)> = HashSet::new();
        for m in matches.iter() {
            if smgrep_core::path_search_tier(&m.path) == 0 {
                if let Some([s, e]) = m.symbol_range {
                    if s > 0 && e >= s {
                        unique_prod_symbols.insert((m.path.as_str(), s, e));
                    }
                }
            }
        }
        let focused_source = !unique_prod_symbols.is_empty()
            && unique_prod_symbols.len() <= SMART_INLINE_FOCUSED_MAX_SYMBOLS;

        let flat_base: Vec<FlatMatch> = matches.iter().cloned().map(match_to_flat).collect();
        let Ok(base_val) = serde_json::to_value(flat_base) else {
            return;
        };
        let base_bytes = render::measure_compact_output_bytes(&base_val);
        let mut remaining = max_output_bytes
            .saturating_sub(base_bytes)
            .saturating_sub(SMART_INLINE_BUDGET_SAFETY_MARGIN);
        if remaining < 80 {
            return;
        }

        let mut expanded_symbols: HashSet<(String, usize, usize)> = HashSet::new();
        for m in matches.iter_mut() {
            if expanded_symbols.len() >= SMART_INLINE_MAX_CANDIDATES || remaining < 80 {
                break;
            }
            let Some([s, e]) = m.symbol_range else {
                continue;
            };
            if s == 0 || e <= s || m.line < s || m.line > e {
                continue;
            }
            let span = e - s + 1;
            let tier = smgrep_core::path_search_tier(&m.path);
            let is_definition = m.line == s;
            let is_focused_prod = focused_source && tier == 0;
            if !is_definition && !is_focused_prod {
                continue;
            }
            let allowed_span =
                if focused_source || (is_definition && tier == 0 && expanded_symbols.is_empty()) {
                    max_lines
                } else {
                    max_lines.min(SMART_INLINE_BROAD_SWEEP_MAX_LINES)
                };
            if span > allowed_span {
                continue;
            }
            let key = (m.path.clone(), s, e);
            if expanded_symbols.contains(&key) {
                continue;
            }

            let Ok(raw) = self.backend.read(root, &m.path, s, e).await else {
                continue;
            };
            let lines: Vec<&str> = raw.split('\n').collect();
            if lines.len() != span {
                continue;
            }
            let delta_bytes = raw
                .len()
                .saturating_sub(m.text.len())
                .saturating_add(span * 8);
            if delta_bytes > remaining {
                continue;
            }

            for (offset, text) in lines.iter().enumerate() {
                let line_no = s + offset;
                let clean = text.trim_end().to_string();
                if line_no < m.line {
                    m.before.push(RegexContextLine {
                        line: line_no,
                        text: clean,
                    });
                } else if line_no > m.line {
                    m.after.push(RegexContextLine {
                        line: line_no,
                        text: clean,
                    });
                }
            }
            remaining = remaining.saturating_sub(delta_bytes);
            expanded_symbols.insert(key);
        }
    }

    async fn regex_zero_hit_fallback(
        &self,
        root: &Path,
        pattern: &str,
        opts: &DirectGrepOpts,
        max_output_bytes: usize,
    ) -> Option<String> {
        let fallback_query = build_semantic_fallback_query(pattern)?;
        let path_filter =
            PathFilter::from_vec(merged_grep_paths(opts.path.as_deref(), &opts.paths));

        let search_opts = SearchOptions {
            limit: if opts.glob.is_some() { 10 } else { 3 },
            content: false,
            mode: SearchMode::Hybrid,
            path: path_filter,
            per_file: 1,
            strict: false,
            snippet_lines: None,
            snippet_terms: Vec::new(),
        };

        let mut hits = self
            .backend
            .search(root, &fallback_query, search_opts)
            .await
            .ok()?;

        if let Some(ref g) = opts.glob {
            if let Ok(gm) = globset::Glob::new(g).map(|compiled| compiled.compile_matcher()) {
                hits.retain(|h| gm.is_match(&h.path));
            }
        }
        hits.truncate(3);
        if hits.is_empty() {
            return None;
        }

        let flat = hits_to_flat(hits);
        let val = serde_json::to_value(flat).ok()?;
        let body = render::render_compact_output(&val, &[], max_output_bytes.saturating_sub(140));
        if body.is_empty() || body == "(empty)" {
            return None;
        }
        let note = format!(
            "(0 exact matches for `{pattern}`; closest indexed hints for `{fallback_query}` — verify before citing)\n{body}"
        );
        Some(render::enforce_byte_budget(note, max_output_bytes))
    }
}

pub(super) fn apply_hover_enrichment(hit: &mut FlatHit, hover_raw: &str) {
    let trimmed = hover_raw.trim();
    if trimmed.is_empty() {
        return;
    }
    let (h_sig, h_doc) = if let Some((s, d)) = trimmed.split_once("\n---\n") {
        (s.trim(), d.trim())
    } else if let Some(d) = trimmed.strip_prefix("DOC:") {
        ("", d.trim())
    } else {
        (trimmed, "")
    };

    if hit.sig.is_none() && !h_sig.is_empty() {
        hit.sig = Some(h_sig.to_string());
    }
    if hit.snippet.is_none() {
        let extra = match (h_sig.is_empty(), h_doc.is_empty()) {
            (false, false) if hit.sig.as_deref() != Some(h_sig) => format!("{h_sig}\n{h_doc}"),
            (_, false) => h_doc.to_string(),
            (false, true) if hit.sig.as_deref() != Some(h_sig) => h_sig.to_string(),
            _ => String::new(),
        };
        if !extra.is_empty() {
            hit.snippet = Some(extra);
        }
    }
}

pub(super) fn hits_to_flat(hits: Vec<SearchHit>) -> Vec<FlatHit> {
    hits.into_iter()
        .map(|h| {
            let start = h.start_line;
            FlatHit {
                path: h.path,
                start,
                end: h.end_line,
                symbol: h.symbol,
                kind: h.kind,
                sig: h.signature,
                score: h.score,
                match_pct: h.match_pct,
                snippet: h.snippet,
                content: h.content.map(|c| format_numbered_lines(&c, start)),
            }
        })
        .collect()
}

fn escape_regex_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        if matches!(
            ch,
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '^' | '$' | '|'
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

pub(super) fn is_lookup_stopword(lower: &str) -> bool {
    matches!(
        lower,
        "how"
            | "what"
            | "where"
            | "when"
            | "which"
            | "does"
            | "from"
            | "with"
            | "into"
            | "that"
            | "this"
            | "find"
            | "check"
            | "show"
            | "list"
            | "read"
            | "edit"
            | "file"
            | "files"
            | "line"
            | "lines"
            | "code"
            | "func"
            | "function"
            | "method"
            | "class"
            | "struct"
            | "symbol"
            | "como"
            | "onde"
            | "para"
            | "funcao"
            | "arquivo"
            | "arquivos"
            | "codigo"
    )
}

pub(super) fn extract_lookup_candidates(query: &str) -> (Vec<String>, Vec<String>) {
    let mut idents: Vec<String> = Vec::new();
    let mut keywords: Vec<String> = Vec::new();

    for raw in query.split(|c: char| !c.is_alphanumeric() && c != '_' && c != ':' && c != '.') {
        let leaf = raw
            .rsplit("::")
            .next()
            .unwrap_or(raw)
            .rsplit('.')
            .next()
            .unwrap_or(raw)
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
        if leaf.len() < 3 {
            continue;
        }
        let lower = leaf.to_ascii_lowercase();
        if is_lookup_stopword(&lower) {
            continue;
        }
        let looks_ident = leaf.contains('_')
            || (leaf.chars().any(|c| c.is_ascii_uppercase())
                && leaf.chars().any(|c| c.is_ascii_lowercase()))
            || !query.trim().contains(' ');
        if looks_ident && !idents.contains(&leaf.to_string()) {
            idents.push(leaf.to_string());
        }
        if !keywords.contains(&leaf.to_string()) {
            keywords.push(leaf.to_string());
        }
    }

    idents.sort_by_key(|s| std::cmp::Reverse((usize::from(s.contains('_')), s.len())));
    idents.truncate(2);
    keywords.sort_by_key(|s| std::cmp::Reverse(s.len()));
    keywords.truncate(3);
    (idents, keywords)
}

fn single_positive_path(filter: Option<&PathFilter>) -> Option<String> {
    let patterns = filter?.to_patterns();
    if patterns.len() != 1 {
        return None;
    }
    let pat = patterns[0].trim();
    if pat.is_empty() || pat.starts_with('!') {
        return None;
    }
    Some(pat.to_string())
}

fn hits_overlap(a: &FlatHit, b: &FlatHit) -> bool {
    if a.path != b.path {
        return false;
    }
    let ov_start = a.start.max(b.start);
    let ov_end = a.end.min(b.end);
    ov_end >= ov_start && (ov_end - ov_start + 1) * 2 >= (b.end.saturating_sub(b.start) + 1)
}

async fn resolve_match_to_hit(
    backend: &dyn SandboxBackend,
    root: &Path,
    m: &RegexMatch,
) -> Option<FlatHit> {
    if let Ok(syms) = backend.outline(root, &m.path).await {
        let best_sym = syms
            .iter()
            .filter(|s| s.start_line <= m.line && m.line <= s.end_line)
            .min_by_key(|s| s.end_line.saturating_sub(s.start_line))
            .or_else(|| {
                syms.iter()
                    .filter(|s| s.start_line.abs_diff(m.line) <= 2)
                    .min_by_key(|s| s.start_line.abs_diff(m.line))
            });
        if let Some(sym) = best_sym {
            let sym_span = sym.end_line.saturating_sub(sym.start_line) + 1;
            if sym_span > 120 && m.line >= sym.start_line + 100 {
                let start = m.line.saturating_sub(20).max(sym.start_line);
                let end = (start + 119).min(sym.end_line);
                if let Ok(text) = backend.read(root, &m.path, start, end).await {
                    let count = text.lines().count().max(1);
                    return Some(FlatHit {
                        path: m.path.clone(),
                        start,
                        end: start + count - 1,
                        symbol: Some(sym.name.clone()),
                        kind: Some(sym.kind.clone()),
                        sig: sym.signature.clone(),
                        score: 1.0,
                        match_pct: None,
                        snippet: None,
                        content: Some(format_numbered_lines(&text, start)),
                    });
                }
            }
            if let Ok(res) = backend
                .read_symbol(root, &m.path, &sym.name, Some(sym.start_line), Some(120))
                .await
            {
                return Some(FlatHit {
                    path: res.path,
                    start: res.start,
                    end: res.end,
                    symbol: Some(res.symbol),
                    kind: Some(res.kind),
                    sig: sym.signature.clone(),
                    score: 1.0,
                    match_pct: None,
                    snippet: None,
                    content: Some(format_numbered_lines(&res.content, res.start)),
                });
            }
        }
    }

    let start = m.line.saturating_sub(2).max(1);
    let end = m.line.saturating_add(25);
    let text = backend.read(root, &m.path, start, end).await.ok()?;
    let line_count = text.lines().count().max(1);
    Some(FlatHit {
        path: m.path.clone(),
        start,
        end: start + line_count - 1,
        symbol: None,
        kind: None,
        sig: None,
        score: 0.9,
        match_pct: None,
        snippet: None,
        content: Some(format_numbered_lines(&text, start)),
    })
}

/// Without an index a search falls back to words. Said first, so the answer is not taken for a
/// search by meaning.
pub(super) const UNINDEXED_NOTE: &str = "No index here: these are matches of single words, not a search by meaning. Run `smgrep index` at the root of the project.\n";

pub(super) fn is_unindexed_error(err: &anyhow::Error) -> bool {
    let low = err.to_string().to_lowercase();
    low.contains("not yet indexed") || low.contains("no semantic index")
}

/// Resolves exact symbol declarations and semantic behavior in a single call, returning
/// line-numbered code blocks with automatic declaration/regex fallback when unindexed.
pub(super) async fn execute_lookup(
    backend: &dyn SandboxBackend,
    root: &Path,
    query: &str,
    opts: JsLookupOpts,
) -> Result<Vec<FlatHit>> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        anyhow::bail!("smg.lookup(query, opts?): `query` cannot be empty");
    }
    let limit = opts.limit.unwrap_or(4).clamp(1, 10);
    let regex_path = single_positive_path(opts.path.as_ref());
    let (idents, keywords) = extract_lookup_candidates(trimmed);

    let search_opts = SearchOptions {
        content: true,
        snippet_lines: None,
        per_file: 2,
        limit,
        path: opts.path,
        ..SearchOptions::default()
    };

    let decl_pat = (!idents.is_empty()).then(|| {
        let joined = idents
            .iter()
            .map(|id| escape_regex_literal(id))
            .collect::<Vec<_>>()
            .join("|");
        format!(
            r"(?m)^[\t ]*(?:pub(?:\([^)]*\))?\s+)?(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:unsafe\s+)?(?:fn|struct|enum|trait|impl\b[^\n{{]*\b|type|const|static|mod|function|class|interface|def|func)\s+[A-Za-z0-9_]*(?:{joined})"
        )
    });

    let search_fut = backend.search(root, trimmed, search_opts);
    let decl_fut = async {
        match decl_pat {
            Some(ref pat) => {
                backend
                    .regex(
                        root,
                        pat,
                        RegexOptions {
                            path: regex_path.clone(),
                            limit: limit.max(6),
                            ..RegexOptions::default()
                        },
                    )
                    .await
            }
            None => Ok(Vec::new()),
        }
    };

    let (search_res, decl_res) = tokio::join!(search_fut, decl_fut);
    let mut decl_matches = decl_res.unwrap_or_default();

    let is_unindexed = matches!(&search_res, Err(e) if is_unindexed_error(e));

    if is_unindexed && decl_matches.is_empty() && !keywords.is_empty() {
        let fallback_pat = keywords
            .iter()
            .map(|k| escape_regex_literal(k))
            .collect::<Vec<_>>()
            .join("|");
        decl_matches = backend
            .regex(
                root,
                &fallback_pat,
                RegexOptions {
                    path: regex_path,
                    case_insensitive: true,
                    limit: limit.saturating_mul(2),
                    ..RegexOptions::default()
                },
            )
            .await
            .unwrap_or_default();
    }

    let mut out: Vec<FlatHit> = Vec::new();
    let mut seen_locs: Vec<(String, usize)> = Vec::new();
    for m in decl_matches {
        if out.len() >= limit.min(3) {
            break;
        }
        if seen_locs
            .iter()
            .any(|(p, ln)| p == &m.path && ln.abs_diff(m.line) <= 5)
        {
            continue;
        }
        if let Some(hit) = resolve_match_to_hit(backend, root, &m).await {
            seen_locs.push((hit.path.clone(), hit.start));
            out.push(hit);
        }
    }

    match search_res {
        Ok(hits) => {
            for hit in hits_to_flat(hits) {
                if out.len() >= limit {
                    break;
                }
                if !out.iter().any(|existing| hits_overlap(existing, &hit)) {
                    out.push(hit);
                }
            }
            Ok(out)
        }
        Err(_err) if !out.is_empty() && is_unindexed => Ok(out),
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod expand_cut_tests {
    use super::compute_expanded_symbol_bounds;
    use smgrep_core::SymbolOutline;

    fn sym(name: &str, kind: &str, start_line: usize, end_line: usize) -> SymbolOutline {
        SymbolOutline {
            name: name.into(),
            kind: kind.into(),
            start_line,
            end_line,
            signature: None,
        }
    }

    #[test]
    fn expands_cut_functions_skips_containers_and_respects_max_lines() {
        let syms = vec![
            sym("BigClass", "class", 1, 320),
            sym("top_fn", "function", 163, 210),
            sym("bottom_fn", "function", 245, 276),
            sym("giant_fn", "function", 250, 420),
        ];
        assert_eq!(
            compute_expanded_symbol_bounds(196, 261, &syms, 150),
            (163, 276)
        );

        let over_budget = vec![
            sym("top_wide", "function", 100, 200),
            sym("bot_wide", "function", 250, 280),
        ];
        assert_eq!(
            compute_expanded_symbol_bounds(196, 261, &over_budget, 150),
            (196, 280)
        );

        let only_container_and_giant = vec![
            sym("HugeModule", "module", 1, 400),
            sym("giant", "function", 10, 210),
        ];
        assert_eq!(
            compute_expanded_symbol_bounds(40, 100, &only_container_and_giant, 150),
            (40, 100)
        );
    }
}

#[cfg(test)]
mod ux_tests {
    use super::{execute_bounded_read, execute_read_symbols_partial_with_budget, SandboxBackend};
    use anyhow::Result;
    use async_trait::async_trait;
    use smgrep_core::{
        DiagOptions, DiagnosticItem, FileEntry, FilesOptions, GitCommitEntry, GitDiffOptions,
        GitDiffResult, GitRecentOptions, IndexStatus, LspEditResult, LspRenameResult, PatchOptions,
        PatchResult, ReadSymbolResult, RegexMatch, RegexOptions, SearchHit, SearchOptions,
        SymbolOutline,
    };
    use smgrep_engine::repo_map::{RepoMapOptions, RepoMapResult};
    use smgrep_engine::verify::{VerifyOptions, VerifyResult};
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingMockBackend {
        total_lines: usize,
        read_calls: AtomicUsize,
        read_symbol_calls: AtomicUsize,
        symbol_payload_bytes: usize,
    }

    impl CountingMockBackend {
        fn new(total_lines: usize, symbol_payload_bytes: usize) -> Self {
            Self {
                total_lines,
                read_calls: AtomicUsize::new(0),
                read_symbol_calls: AtomicUsize::new(0),
                symbol_payload_bytes,
            }
        }
    }

    #[async_trait]
    impl SandboxBackend for CountingMockBackend {
        async fn search(&self, _: &Path, _: &str, _: SearchOptions) -> Result<Vec<SearchHit>> {
            Ok(Vec::new())
        }
        async fn regex(&self, _: &Path, _: &str, _: RegexOptions) -> Result<Vec<RegexMatch>> {
            Ok(Vec::new())
        }
        async fn files(&self, _: &Path, _: FilesOptions) -> Result<Vec<FileEntry>> {
            Ok(Vec::new())
        }
        async fn outline(&self, _: &Path, _: &str) -> Result<Vec<SymbolOutline>> {
            Ok(Vec::new())
        }
        async fn read(
            &self,
            _: &Path,
            _: &str,
            start_line: usize,
            end_line: usize,
        ) -> Result<String> {
            self.read_calls.fetch_add(1, Ordering::SeqCst);
            if start_line > self.total_lines {
                return Ok(String::new());
            }
            let hi = end_line.min(self.total_lines);
            let lines: Vec<String> = (start_line..=hi).map(|n| format!("line {n}")).collect();
            Ok(lines.join("\n"))
        }
        async fn read_symbol(
            &self,
            _: &Path,
            path: &str,
            symbol: &str,
            _: Option<usize>,
            _: Option<usize>,
        ) -> Result<ReadSymbolResult> {
            self.read_symbol_calls.fetch_add(1, Ordering::SeqCst);
            let payload = "x".repeat(self.symbol_payload_bytes);
            Ok(ReadSymbolResult {
                path: path.to_string(),
                symbol: symbol.to_string(),
                kind: "function".to_string(),
                start: 1,
                end: 1,
                total_lines: 1,
                truncated: false,
                content: payload,
            })
        }
        async fn status(&self, _: &Path) -> Result<IndexStatus> {
            unimplemented!()
        }
        async fn lsp_refs(&self, _: &Path, _: &str, _: &str, _: usize) -> Result<Vec<RegexMatch>> {
            Ok(Vec::new())
        }
        async fn lsp_def(&self, _: &Path, _: &str, _: &str) -> Result<Vec<SearchHit>> {
            Ok(Vec::new())
        }
        async fn edit_symbol(
            &self,
            _: &Path,
            _: &str,
            _: &str,
            _: &str,
            _: Option<usize>,
        ) -> Result<LspEditResult> {
            unimplemented!()
        }
        async fn lsp_diag(
            &self,
            _: &Path,
            _: Vec<String>,
            _: DiagOptions,
        ) -> Result<Vec<DiagnosticItem>> {
            Ok(Vec::new())
        }
        async fn lsp_rename(
            &self,
            _: &Path,
            _: &str,
            _: &str,
            _: &str,
            _: Option<usize>,
        ) -> Result<LspRenameResult> {
            unimplemented!()
        }
        async fn lsp_hover(&self, _: &Path, _: &str, _: &str) -> Result<Option<String>> {
            Ok(None)
        }
        async fn repo_map(&self, _: &Path, _: RepoMapOptions) -> Result<RepoMapResult> {
            unimplemented!()
        }
        async fn verify(&self, _: &Path, _: VerifyOptions) -> Result<VerifyResult> {
            unimplemented!()
        }
        async fn patch(
            &self,
            _: &Path,
            _: &str,
            _: &str,
            _: &str,
            _: PatchOptions,
        ) -> Result<PatchResult> {
            unimplemented!()
        }
        async fn git_diff(&self, _: &Path, _: GitDiffOptions) -> Result<GitDiffResult> {
            unimplemented!()
        }
        async fn git_recent(&self, _: &Path, _: GitRecentOptions) -> Result<Vec<GitCommitEntry>> {
            Ok(Vec::new())
        }
    }

    #[tokio::test]
    async fn execute_bounded_read_probes_eof_in_single_rpc() {
        let backend = CountingMockBackend::new(200, 0);
        let out = execute_bounded_read(&backend, Path::new("."), "src/big.rs", 1, 150)
            .await
            .unwrap();
        assert_eq!(
            backend.read_calls.load(Ordering::SeqCst),
            1,
            "expected single-RPC EOF probe"
        );
        assert!(
            out.contains("more lines after 150; next line 151"),
            "missing truncation hint: {out}"
        );
        assert!(
            !out.contains("151 | "),
            "probe line 151 must not be rendered in body"
        );
    }

    #[tokio::test]
    async fn execute_read_symbols_partial_with_budget_stops_early_and_warns() {
        let backend = CountingMockBackend::new(10, 6 * 1024);
        let syms: Vec<String> = (1..=6).map(|i| format!("sym{i}")).collect();
        let (results, warnings) = execute_read_symbols_partial_with_budget(
            &backend,
            Path::new("."),
            "src/mod.rs",
            &syms,
            None,
            None,
            10_240,
        )
        .await
        .unwrap();

        assert_eq!(
            backend.read_symbol_calls.load(Ordering::SeqCst),
            2,
            "expected budget stop after 2 read_symbol calls"
        );
        assert_eq!(results.len(), 2);
        assert_eq!(warnings.len(), 1);
        assert!(
            warnings[0].contains("Stopped symbol batch after 2/6 symbols"),
            "unexpected warning: {}",
            warnings[0]
        );
        assert!(
            warnings[0].contains("sym3, sym4, sym5, sym6"),
            "warning must name skipped symbols: {}",
            warnings[0]
        );
    }
}
