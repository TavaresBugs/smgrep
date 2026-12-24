//! Hybrid search pipeline (Arroy vector + Tantivy BM25 + RRF + optional ONNX FP16 reranker +
//! post-rerank hygiene + `% match` scoring + centered anchor `--snippet`).

use crate::chunker::CodeChunk;
use crate::embedder::Embedder;
use crate::reranker::{
    calibrate_stage1_rrf_pct, fuse_and_calibrate_rerank, rrf_fusion, z_normalize, Reranker,
    DEFAULT_RRF_K, DEFAULT_STRICT_THRESHOLD,
};
use crate::store::{HybridStore, IndexManifest, INDEX_DIR_NAME};
use anyhow::{bail, Context, Result};
use smgrep_core::{SearchHit, SearchMode, SearchOptions};
use std::collections::{HashMap, HashSet};
use std::path::Path;

struct SearchScope {
    allowed_ids: Option<HashSet<u32>>,
    explicit_docs_scope: bool,
    explicit_data_scope: bool,
}

fn open_validated_store(workspace_root: &Path, embedder: &dyn Embedder) -> Result<HybridStore> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
    let index_dir = canon_root.join(INDEX_DIR_NAME);

    let Some(manifest) = IndexManifest::load(&index_dir)? else {
        bail!(
            "Workspace not yet indexed at {}. Run `smgrep index` first.",
            index_dir.display()
        );
    };

    if manifest.model_id != embedder.model_id() || manifest.dimensions != embedder.dimensions() {
        bail!(
            "Model mismatch during search: index uses '{}' ({}d), but active embedder is '{}' ({}d). Use the same model or reindex with `smgrep index --switch-model`.",
            manifest.model_id,
            manifest.dimensions,
            embedder.model_id(),
            embedder.dimensions()
        );
    }

    HybridStore::open(&index_dir)
}

fn resolve_search_scope(store: &HybridStore, opts: &SearchOptions) -> Result<Option<SearchScope>> {
    let path_patterns: Vec<String> = opts
        .path
        .as_ref()
        .map(|p| p.to_patterns())
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let allowed_ids = if !path_patterns.is_empty() {
        let ids = store.chunk_ids_matching_filters(&path_patterns)?;
        if ids.is_empty() {
            return Ok(None);
        }
        Some(ids)
    } else {
        None
    };

    let explicit_docs_scope = path_patterns.iter().any(|p| {
        if p.starts_with('!') {
            return false;
        }
        let norm = normalize_filter_prefix(p).to_ascii_lowercase();
        norm.starts_with("docs") || norm.ends_with(".md")
    });
    let explicit_data_scope = path_patterns.iter().any(|p| {
        if p.starts_with('!') {
            return false;
        }
        let norm = normalize_filter_prefix(p).to_ascii_lowercase();
        norm.ends_with(".json")
            || norm.ends_with(".jsonl")
            || norm.ends_with(".tsv")
            || norm.ends_with(".csv")
    });

    Ok(Some(SearchScope {
        allowed_ids,
        explicit_docs_scope,
        explicit_data_scope,
    }))
}

#[allow(clippy::too_many_arguments)]
fn build_candidates_from_hits(
    store: &HybridStore,
    query: &str,
    scope: &SearchScope,
    mode: SearchMode,
    vector_hits: &[(u32, f32)],
    bm25_hits: &[(u32, f32)],
    bm25_hit_ids: &HashSet<u32>,
    pre_filter_cap: usize,
) -> Result<Vec<(CodeChunk, f32)>> {
    let fused = rrf_fusion(vector_hits, bm25_hits, DEFAULT_RRF_K);
    if fused.is_empty() {
        return Ok(Vec::new());
    }

    let mut candidates: Vec<(CodeChunk, f32)> = Vec::new();
    for cand in fused {
        let Some(chunk) = store.get_chunk(cand.chunk_id)? else {
            continue;
        };
        let sym_mult = symbol_match_multiplier(query, &chunk);
        let micro_mult = micro_chunk_multiplier(&chunk, sym_mult > 1.0);
        let hygiene = hygiene_multiplier(
            &chunk,
            query,
            scope.explicit_docs_scope,
            scope.explicit_data_scope,
        );
        let visual_rrf_mult =
            visual_rrf_multiplier(&chunk, bm25_hit_ids.contains(&cand.chunk_id), mode);
        let adjusted = cand.rrf_score * visual_rrf_mult * hygiene * sym_mult * micro_mult;
        candidates.push((chunk, adjusted));
        if candidates.len() >= pre_filter_cap {
            break;
        }
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(candidates)
}

fn collect_hybrid_candidates(
    store: &HybridStore,
    query: &str,
    scope: &SearchScope,
    opts: &SearchOptions,
    retrieve_k: usize,
    pre_filter_cap: usize,
    embedder: &mut dyn Embedder,
) -> Result<Vec<(CodeChunk, f32)>> {
    if query.trim().is_empty() {
        return Ok(Vec::new());
    }
    let vector_hits = if opts.mode != SearchMode::Lex {
        let query_vec = embedder.embed_query(query)?;
        store.vector_search_filtered(&query_vec, retrieve_k, scope.allowed_ids.as_ref())?
    } else {
        Vec::new()
    };
    let mut bm25_hit_ids: HashSet<u32> = HashSet::new();
    let bm25_hits = if opts.mode != SearchMode::Sem {
        let hits = store.bm25_search_filtered(query, retrieve_k, scope.allowed_ids.as_ref())?;
        for &(id, _) in &hits {
            bm25_hit_ids.insert(id);
        }
        hits
    } else {
        Vec::new()
    };
    build_candidates_from_hits(
        store,
        query,
        scope,
        opts.mode,
        &vector_hits,
        &bm25_hits,
        &bm25_hit_ids,
        pre_filter_cap,
    )
}

fn stage1_fallback(candidates: Vec<(CodeChunk, f32)>) -> Vec<(CodeChunk, f32, f32)> {
    let raw_rrf: Vec<f32> = candidates.iter().map(|(_, s)| *s).collect();
    let z_rrf = z_normalize(&raw_rrf);
    candidates
        .into_iter()
        .zip(z_rrf)
        .map(|((ch, s), z)| (ch, s, calibrate_stage1_rrf_pct(z)))
        .collect()
}

fn rerank_and_calibrate(
    candidates: Vec<(CodeChunk, f32)>,
    query: &str,
    scope: &SearchScope,
    opts: &SearchOptions,
    rerank_top: usize,
    per_file: usize,
    reranker: Option<&mut dyn Reranker>,
) -> Result<Vec<(CodeChunk, f32, f32)>> {
    if !opts.rerank {
        return Ok(stage1_fallback(candidates));
    }

    let Some(rr) = reranker else {
        tracing::warn!("rerank requested, but no reranker backend is available; falling back to stage-1 scores");
        return Ok(stage1_fallback(candidates));
    };
    let mut rr_per_file: HashMap<String, usize> = HashMap::new();
    let mut slice: Vec<(CodeChunk, f32)> = Vec::with_capacity(rerank_top);
    let rr_cap = per_file.max(5);
    for (ch, sc) in &candidates {
        let cnt = rr_per_file.entry(ch.path.clone()).or_insert(0);
        if *cnt >= rr_cap {
            continue;
        }
        *cnt += 1;
        slice.push((ch.clone(), *sc));
        if slice.len() >= rerank_top {
            break;
        }
    }
    let docs: Vec<String> = slice
        .iter()
        .map(|(ch, _)| format_reranker_doc(ch))
        .collect();
    let rrf_scores: Vec<f32> = slice.iter().map(|(_, s)| *s).collect();
    let rerank_raw = match rr.rerank(query, &docs) {
        Ok(scores) => scores,
        Err(err) => {
            tracing::warn!("reranker failed ({err}); falling back to stage-1 scores");
            return Ok(stage1_fallback(candidates));
        }
    };
    let calibrated = fuse_and_calibrate_rerank(&rerank_raw, &rrf_scores);

    let mut ranked: Vec<(CodeChunk, f32, f32)> = calibrated
        .into_iter()
        .filter_map(|(idx, score, pct)| slice.get(idx).map(|(ch, _)| (ch.clone(), score, pct)))
        .collect();

    for (chunk, score, match_pct) in &mut ranked {
        let post_mult = post_rerank_multiplier(
            chunk,
            query,
            scope.explicit_docs_scope,
            scope.explicit_data_scope,
        );
        if (post_mult - 1.0).abs() > f32::EPSILON {
            *match_pct = (*match_pct * post_mult).clamp(0.0, 100.0);
            *score *= post_mult;
        }
    }
    ranked.sort_by(|a, b| b.2.total_cmp(&a.2));
    Ok(ranked)
}

fn materialize_search_hits(
    ranked: Vec<(CodeChunk, f32, f32)>,
    query: &str,
    opts: &SearchOptions,
    limit: usize,
    per_file: usize,
) -> Vec<SearchHit> {
    let strict_cutoff_pct = DEFAULT_STRICT_THRESHOLD * 100.0;
    let mut per_file_counts: HashMap<String, usize> = HashMap::new();
    let mut deduped: Vec<(CodeChunk, f32, f32)> = Vec::with_capacity(limit);

    for (chunk, score, match_pct) in ranked {
        let count = per_file_counts.entry(chunk.path.clone()).or_insert(0);
        if *count >= per_file {
            continue;
        }
        *count += 1;
        deduped.push((chunk, score, match_pct));
        if deduped.len() >= limit {
            break;
        }
    }

    let final_items: Vec<(CodeChunk, f32, f32)> = if opts.strict {
        let kept: Vec<_> = deduped
            .iter()
            .filter(|(_, _, pct)| *pct >= strict_cutoff_pct)
            .cloned()
            .collect();
        if kept.is_empty() {
            deduped.into_iter().take(1).collect()
        } else {
            kept
        }
    } else {
        deduped
    };

    let mut hits = Vec::with_capacity(final_items.len());
    for (chunk, score, match_pct) in final_items {
        let is_media = is_non_text_media_kind(chunk.kind.as_deref());
        let snippet = if is_media {
            None
        } else {
            opts.snippet_lines.and_then(|n| {
                if n == 0 {
                    None
                } else {
                    Some(extract_centered_snippet(
                        &chunk.content,
                        chunk.start_line,
                        chunk.signature.as_deref(),
                        query,
                        &opts.snippet_terms,
                        n,
                    ))
                }
            })
        };

        hits.push(SearchHit {
            path: chunk.path,
            start_line: chunk.start_line,
            end_line: chunk.end_line,
            symbol: chunk.symbol,
            kind: chunk.kind,
            signature: chunk.signature,
            score: (score * 10_000.0).round() / 10_000.0,
            match_pct: Some(match_pct),
            snippet,
            content: if opts.content && !is_media {
                Some(chunk.content)
            } else {
                None
            },
        });
    }
    hits
}

fn search_limits(opts: &SearchOptions) -> (usize, usize, usize, usize, usize) {
    let limit = if opts.limit == 0 { 8 } else { opts.limit };
    let per_file = if opts.per_file == 0 {
        if limit <= 8 {
            1
        } else {
            5
        }
    } else {
        opts.per_file
    };
    let rerank_top = if opts.rerank_top == 0 {
        40
    } else {
        opts.rerank_top
    };
    let retrieve_k = (limit * 6).max(rerank_top * 4).max(150);
    let pre_filter_cap = retrieve_k.max(250);
    (limit, per_file, rerank_top, retrieve_k, pre_filter_cap)
}

/// Runs hybrid search (`vector` + `BM25` via RRF `k = 60`), applying pre-Top-40
/// docs/data/tests hygiene penalties, optional cross-encoder reranking,
/// post-rerank calibration, `per_file`/`--strict`/`limit`, and centered `--snippet N`.
pub fn hybrid_search(
    workspace_root: &Path,
    query: &str,
    opts: &SearchOptions,
    embedder: &mut dyn Embedder,
    reranker: Option<&mut dyn Reranker>,
) -> Result<Vec<SearchHit>> {
    let store = open_validated_store(workspace_root, embedder)?;
    let (limit, per_file, rerank_top, retrieve_k, pre_filter_cap) = search_limits(opts);

    let Some(scope) = resolve_search_scope(&store, opts)? else {
        return Ok(Vec::new());
    };
    let candidates = collect_hybrid_candidates(
        &store,
        query,
        &scope,
        opts,
        retrieve_k,
        pre_filter_cap,
        embedder,
    )?;
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let ranked = rerank_and_calibrate(
        candidates, query, &scope, opts, rerank_top, per_file, reranker,
    )?;
    Ok(materialize_search_hits(
        ranked, query, opts, limit, per_file,
    ))
}

/// Runs the paired `Sem` + `Hybrid` searches used by `search_brief` while computing the
/// query embedding and dense vector scan **once** per description (using `max(retrieve_k)`
/// and slicing per pass for exact ranking/score equivalence).
pub fn hybrid_search_pair_with_backends(
    workspace_root: &Path,
    query: &str,
    sem_opts: &SearchOptions,
    hybrid_opts: &SearchOptions,
    embedder: &mut dyn Embedder,
    reranker: Option<&mut dyn Reranker>,
) -> Result<(Vec<SearchHit>, Vec<SearchHit>)> {
    if query.trim().is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let store = open_validated_store(workspace_root, embedder)?;
    let (sem_limit, sem_per_file, sem_rerank_top, sem_retrieve_k, sem_cap) =
        search_limits(sem_opts);
    let (hyb_limit, hyb_per_file, hyb_rerank_top, hyb_retrieve_k, hyb_cap) =
        search_limits(hybrid_opts);

    let Some(sem_scope) = resolve_search_scope(&store, sem_opts)? else {
        return Ok((Vec::new(), Vec::new()));
    };
    let same_filter = sem_opts.path == hybrid_opts.path;
    let hyb_scope_opt = if same_filter {
        None
    } else {
        resolve_search_scope(&store, hybrid_opts)?
    };
    let hyb_scope = if same_filter {
        &sem_scope
    } else if let Some(ref s) = hyb_scope_opt {
        s
    } else {
        // Hybrid scope is empty; still compute the dense `Sem` pass cleanly.
        let query_vec = embedder.embed_query(query)?;
        let sem_vec = store.vector_search_filtered(
            &query_vec,
            sem_retrieve_k,
            sem_scope.allowed_ids.as_ref(),
        )?;
        let sem_cands = build_candidates_from_hits(
            &store,
            query,
            &sem_scope,
            SearchMode::Sem,
            &sem_vec,
            &[],
            &HashSet::new(),
            sem_cap,
        )?;
        let sem_hits = if sem_cands.is_empty() {
            Vec::new()
        } else {
            let ranked = rerank_and_calibrate(
                sem_cands,
                query,
                &sem_scope,
                sem_opts,
                sem_rerank_top,
                sem_per_file,
                reranker,
            )?;
            materialize_search_hits(ranked, query, sem_opts, sem_limit, sem_per_file)
        };
        return Ok((sem_hits, Vec::new()));
    };

    let query_vec = embedder.embed_query(query)?;
    let max_retrieve_k = sem_retrieve_k.max(hyb_retrieve_k);
    let (sem_vec_owned, hyb_vec_owned);
    let (sem_vec, hyb_vec) = if same_filter {
        sem_vec_owned = store.vector_search_filtered(
            &query_vec,
            max_retrieve_k,
            sem_scope.allowed_ids.as_ref(),
        )?;
        let s_end = sem_retrieve_k.min(sem_vec_owned.len());
        let h_end = hyb_retrieve_k.min(sem_vec_owned.len());
        (&sem_vec_owned[..s_end], &sem_vec_owned[..h_end])
    } else {
        sem_vec_owned = store.vector_search_filtered(
            &query_vec,
            sem_retrieve_k,
            sem_scope.allowed_ids.as_ref(),
        )?;
        hyb_vec_owned = store.vector_search_filtered(
            &query_vec,
            hyb_retrieve_k,
            hyb_scope.allowed_ids.as_ref(),
        )?;
        (sem_vec_owned.as_slice(), hyb_vec_owned.as_slice())
    };

    let empty_ids = HashSet::new();
    let sem_cands = build_candidates_from_hits(
        &store,
        query,
        &sem_scope,
        SearchMode::Sem,
        sem_vec,
        &[],
        &empty_ids,
        sem_cap,
    )?;
    let sem_hits = if sem_cands.is_empty() {
        Vec::new()
    } else {
        let ranked = rerank_and_calibrate(
            sem_cands,
            query,
            &sem_scope,
            sem_opts,
            sem_rerank_top,
            sem_per_file,
            reranker,
        )?;
        materialize_search_hits(ranked, query, sem_opts, sem_limit, sem_per_file)
    };

    let bm25_hits =
        store.bm25_search_filtered(query, hyb_retrieve_k, hyb_scope.allowed_ids.as_ref())?;
    let bm25_hit_ids: HashSet<u32> = bm25_hits.iter().map(|&(id, _)| id).collect();
    let hyb_cands = build_candidates_from_hits(
        &store,
        query,
        hyb_scope,
        SearchMode::Hybrid,
        hyb_vec,
        &bm25_hits,
        &bm25_hit_ids,
        hyb_cap,
    )?;
    let hyb_hits = if hyb_cands.is_empty() {
        Vec::new()
    } else {
        let ranked = rerank_and_calibrate(
            hyb_cands,
            query,
            hyb_scope,
            hybrid_opts,
            hyb_rerank_top,
            hyb_per_file,
            None,
        )?;
        materialize_search_hits(ranked, query, hybrid_opts, hyb_limit, hyb_per_file)
    };

    Ok((sem_hits, hyb_hits))
}

/// Unified hygiene (pre-Top-40 and post-rerank) preventing docs (`.md`), data files,
/// or test blocks/files (`tests/`, `e2e/`, `*.test.*`, `*.spec.*`, `#[cfg(test)]`) from crowding out source code.
pub fn hygiene_multiplier(
    ch: &CodeChunk,
    query: &str,
    explicit_docs_scope: bool,
    explicit_data_scope: bool,
) -> f32 {
    let lower_path = ch.path.to_ascii_lowercase();
    let is_markdown = lower_path.ends_with(".md")
        || matches!(
            ch.kind.as_deref(),
            Some("h1" | "h2" | "h3" | "h4" | "h5" | "h6")
        );
    if is_markdown && !explicit_docs_scope {
        return 0.55;
    }

    let is_boilerplate = smgrep_core::is_boilerplate_rel_path(&lower_path);
    if is_boilerplate && !explicit_docs_scope && !explicit_data_scope {
        return 0.45;
    }

    let is_data = smgrep_core::is_data_rel_path(&lower_path);
    if is_data && !explicit_data_scope {
        return 0.45;
    }

    if !query_mentions_test(query) && is_test_chunk(ch, &lower_path) {
        return 0.45;
    }

    1.0
}

pub fn post_rerank_multiplier(
    ch: &CodeChunk,
    query: &str,
    explicit_docs_scope: bool,
    explicit_data_scope: bool,
) -> f32 {
    hygiene_multiplier(ch, query, explicit_docs_scope, explicit_data_scope)
}

fn query_mentions_test(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    lower
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|tok| {
            matches!(
                tok,
                "test"
                    | "tests"
                    | "testing"
                    | "teste"
                    | "testes"
                    | "spec"
                    | "specs"
                    | "unit"
                    | "mock"
            )
        })
}

fn is_test_chunk(ch: &CodeChunk, lower_path: &str) -> bool {
    if smgrep_core::is_test_rel_path(lower_path) {
        return true;
    }
    if ch
        .kind
        .as_deref()
        .is_some_and(|k| k == "test" || k.starts_with("test_"))
    {
        return true;
    }
    has_leading_test_marker(&ch.content)
}

fn matches_bracket_test_attr(trimmed: &str, prefix: &str) -> bool {
    trimmed.strip_prefix(prefix).is_some_and(|rest| {
        rest.starts_with(']') || rest.starts_with('(') || rest.starts_with(char::is_whitespace)
    })
}

fn is_test_header_attr(trimmed: &str) -> bool {
    trimmed.starts_with("#[cfg(test)]")
        || trimmed.starts_with("#[test]")
        || matches_bracket_test_attr(trimmed, "#[tokio::test")
        || matches_bracket_test_attr(trimmed, "#[async_std::test")
        || matches_bracket_test_attr(trimmed, "#[actix_rt::test")
        || matches_bracket_test_attr(trimmed, "#[rstest")
        || matches_bracket_test_attr(trimmed, "#[test_case")
        || trimmed.starts_with("@pytest.mark")
        || trimmed.starts_with("@unittest.")
        || trimmed.strip_prefix("@Test").is_some_and(|rest| {
            rest.is_empty() || rest.starts_with('(') || rest.starts_with(char::is_whitespace)
        })
        || matches_bracket_test_attr(trimmed, "[Fact")
        || matches_bracket_test_attr(trimmed, "[Theory")
        || matches_bracket_test_attr(trimmed, "[Test")
}

fn has_leading_test_marker(content: &str) -> bool {
    let mut in_block_comment = false;
    let mut attr_bracket_depth = 0usize;
    let mut decorator_paren_depth = 0usize;

    for line in content.lines() {
        let mut rest = line;
        loop {
            if in_block_comment {
                if let Some(end) = rest.find("*/") {
                    in_block_comment = false;
                    rest = &rest[end + 2..];
                } else {
                    rest = "";
                    break;
                }
            } else {
                rest = rest.trim_start();
                if let Some(after) = rest.strip_prefix("/*") {
                    in_block_comment = true;
                    rest = after;
                } else {
                    break;
                }
            }
        }

        let trimmed = rest.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with("--")
            || (trimmed.starts_with('#') && !trimmed.starts_with("#["))
        {
            continue;
        }

        if attr_bracket_depth > 0 {
            for ch in trimmed.chars() {
                match ch {
                    '[' => attr_bracket_depth += 1,
                    ']' => attr_bracket_depth = attr_bracket_depth.saturating_sub(1),
                    _ => {}
                }
            }
            continue;
        }

        if decorator_paren_depth > 0 {
            for ch in trimmed.chars() {
                match ch {
                    '(' => decorator_paren_depth += 1,
                    ')' => decorator_paren_depth = decorator_paren_depth.saturating_sub(1),
                    _ => {}
                }
            }
            continue;
        }

        if trimmed.starts_with("#[") || trimmed.starts_with('[') {
            if is_test_header_attr(trimmed) {
                return true;
            }
            let opens = trimmed.matches('[').count();
            let closes = trimmed.matches(']').count();
            attr_bracket_depth = opens.saturating_sub(closes);
            continue;
        }

        if trimmed.starts_with('@') {
            if is_test_header_attr(trimmed) {
                return true;
            }
            let opens = trimmed.matches('(').count();
            let closes = trimmed.matches(')').count();
            decorator_paren_depth = opens.saturating_sub(closes);
            continue;
        }

        return false;
    }

    false
}

/// Formats a chunk with `File: {rel_path}\n{body}` header for the `Qwen3-Reranker-0.6B-Q8_0` cross-encoder.
pub fn format_reranker_doc(ch: &CodeChunk) -> String {
    let body = truncate_utf8(&ch.content, 4096);
    format!("File: {}\n{}", ch.path, body)
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn normalize_filter_prefix(raw: &str) -> String {
    raw.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_string()
}

fn is_non_text_media_kind(kind: Option<&str>) -> bool {
    crate::visual::is_visual_kind(kind) || crate::audio::is_audio_kind(kind)
}

/// Balances hybrid RRF scores for visual/audio chunks (which have empty text bodies and lack BM25 hits)
/// against dual-channel code chunks without altering pure semantic (`--sem`) or lexical hits.
pub fn visual_rrf_multiplier(ch: &CodeChunk, has_bm25_hit: bool, mode: SearchMode) -> f32 {
    if mode != SearchMode::Sem && is_non_text_media_kind(ch.kind.as_deref()) && !has_bm25_hit {
        1.95
    } else {
        1.0
    }
}

/// Attenuates 1-3 line micro-chunks (e.g. standalone `const`, `pub mod`) and
/// mid-file 4-6 line symbol-less glue gaps (`symbol.is_none()` with `start_line > 1`,
/// e.g. closing braces or attributes between items) so they do not outrank full
/// functions unless the query explicitly names the symbol. Whole 4-6 line files
/// starting at line 1 (e.g. `Dockerfile` or tiny `Cargo.toml`) are preserved.
pub fn micro_chunk_multiplier(ch: &CodeChunk, exact_symbol_match: bool) -> f32 {
    if exact_symbol_match || is_non_text_media_kind(ch.kind.as_deref()) {
        return 1.0;
    }
    let line_span = ch.end_line.saturating_sub(ch.start_line) + 1;
    if line_span < 4 {
        return 0.55;
    }
    if ch.symbol.is_none() && line_span <= 6 && ch.start_line > 1 {
        return 0.55;
    }
    1.0
}

/// Applies a subtle tie-breaker (`1.12`) only when an exact technical query identifier (>= 6 chars)
/// matches the AST `symbol` literally, keeping common natural-language words from distorting RRF.
fn symbol_match_multiplier(query: &str, ch: &CodeChunk) -> f32 {
    let is_code_symbol = matches!(
        ch.kind.as_deref(),
        Some(
            "function"
                | "method"
                | "test_function"
                | "test_method"
                | "struct"
                | "class"
                | "trait"
                | "impl"
                | "interface"
                | "enum"
        )
    );
    if !is_code_symbol {
        return 1.0;
    }

    let Some(ref sym) = ch.symbol else {
        return 1.0;
    };
    let sym_lower = sym.to_ascii_lowercase();
    if sym_lower.len() < 6 {
        return 1.0;
    }

    let exact = query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|t| t.len() >= 6 && t.to_ascii_lowercase() == sym_lower);
    if exact {
        1.12
    } else {
        1.0
    }
}

/// Expands query tokens (camelCase, snake_case, letter/digit boundaries) for line scoring.
fn expand_query_tokens(query: &str, extra_terms: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |tok: String| {
        if tok.len() >= 2 && !out.contains(&tok) {
            out.push(tok);
        }
    };

    for src in std::iter::once(query).chain(extra_terms.iter().map(String::as_str)) {
        for raw in src.split(|c: char| !c.is_alphanumeric() && c != '_') {
            if raw.len() < 2 {
                continue;
            }
            push_unique(raw.to_ascii_lowercase());
            for part in raw.split('_') {
                if part.len() < 2 {
                    continue;
                }
                push_unique(part.to_ascii_lowercase());
                let chars: Vec<char> = part.chars().collect();
                let mut start = 0;
                for i in 1..chars.len() {
                    let prev = chars[i - 1];
                    let curr = chars[i];
                    let boundary = (prev.is_lowercase() && curr.is_uppercase())
                        || (prev.is_ascii_alphabetic() && curr.is_ascii_digit())
                        || (prev.is_ascii_digit() && curr.is_ascii_alphabetic());
                    if boundary {
                        let seg: String = chars[start..i].iter().collect();
                        push_unique(seg.to_ascii_lowercase());
                        start = i;
                    }
                }
                if start > 0 && start < chars.len() {
                    let seg: String = chars[start..].iter().collect();
                    push_unique(seg.to_ascii_lowercase());
                }
            }
        }
    }
    out
}

fn is_trivial_or_comment_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return true;
    }
    // Isolated braces/delimiters (e.g. `}`, `{`, `});`, `},`, `);`, `];`)
    if t.chars().all(|c| {
        matches!(
            c,
            '{' | '}' | '(' | ')' | '[' | ']' | ';' | ',' | ' ' | '\t'
        )
    }) {
        return true;
    }
    // Standalone comments (preserves Markdown headings `# ` / `## `)
    if t.starts_with("//")
        || t.starts_with("/*")
        || t.starts_with('*')
        || t.starts_with("*/")
        || t.starts_with("--")
        || t.starts_with("<!--")
    {
        return true;
    }
    false
}

fn is_declaration_line(line: &str) -> bool {
    let t = line.trim();
    if is_trivial_or_comment_line(t) {
        return false;
    }
    const PREFIXES: &[&str] = &[
        "pub ",
        "pub(",
        "async fn ",
        "fn ",
        "struct ",
        "enum ",
        "trait ",
        "impl ",
        "impl<",
        "mod ",
        "const ",
        "static ",
        "type ",
        "class ",
        "def ",
        "async def ",
        "function ",
        "async function ",
        "export ",
        "interface ",
        "# ",
        "## ",
        "### ",
        "#### ",
    ];
    PREFIXES.iter().any(|p| t.starts_with(p))
}

/// Extracts a snippet centered on the most relevant region of a chunk:
/// 1 clean anchor line (signature/declaration — never an isolated `}` or comment) +
/// `...` (when separated) + sliding window of `window_lines` around peak relevance.
pub fn extract_centered_snippet(
    content: &str,
    chunk_start_line: usize,
    signature: Option<&str>,
    query: &str,
    extra_terms: &[String],
    window_lines: usize,
) -> String {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return String::new();
    }
    let n = window_lines.max(1).min(lines.len());
    let tokens = expand_query_tokens(query, extra_terms);

    let line_scores: Vec<f32> = lines
        .iter()
        .map(|line| {
            let lower = line.to_ascii_lowercase();
            if is_trivial_or_comment_line(&lower) {
                return 0.0;
            }
            let mut score = 0.0f32;
            for tok in &tokens {
                if lower.contains(tok.as_str()) {
                    score += if tok.len() >= 6 { 2.0 } else { 1.0 };
                }
            }
            score
        })
        .collect();

    let mut best_start = 0usize;
    let mut best_sum = -1.0f32;
    let mut running = 0.0f32;
    for i in 0..lines.len() {
        running += line_scores[i];
        if i >= n {
            running -= line_scores[i - n];
        }
        if i + 1 >= n {
            let win_start = i + 1 - n;
            if running > best_sum {
                best_sum = running;
                best_start = win_start;
            }
        }
    }
    let win_end = (best_start + n).min(lines.len());

    // Select clean anchor strictly BEFORE the window:
    // 1) line matching `signature` (when non-trivial);
    // 2) first real declaration line (`fn`/`pub`/`struct`/`impl`/`class`/`def`/heading);
    // 3) never use isolated braces (`}`, `{`), blank lines, or standalone comments.
    let clean_sig = signature
        .map(str::trim)
        .filter(|s| !is_trivial_or_comment_line(s));

    let anchor_in_prefix: Option<(usize, &str)> = if best_start > 0 {
        let prefix = &lines[..best_start];
        let by_sig = clean_sig.and_then(|sig| {
            let sig_head = sig.lines().next().unwrap_or(sig).trim();
            prefix
                .iter()
                .enumerate()
                .find(|(_, l)| !is_trivial_or_comment_line(l) && l.trim().contains(sig_head))
                .map(|(i, l)| (i, l.trim_end()))
        });
        by_sig.or_else(|| {
            prefix
                .iter()
                .enumerate()
                .find(|(_, l)| is_declaration_line(l))
                .map(|(i, l)| (i, l.trim_end()))
        })
    } else {
        None
    };

    let max_line_no = chunk_start_line + lines.len();
    let width = max_line_no.to_string().len().max(3);

    let mut out_lines: Vec<String> = Vec::with_capacity(n + 2);
    if let Some((anchor_idx, anchor_text)) = anchor_in_prefix {
        out_lines.push(format!(
            "  {:>width$} | {}",
            chunk_start_line + anchor_idx,
            anchor_text,
            width = width
        ));
        if best_start > anchor_idx + 1 {
            out_lines.push("  ...".to_string());
        }
    } else if best_start > 0 {
        // If chunk metadata has a clean signature (even if chunk starts on `}`), display without fake line number
        if let Some(sig) = clean_sig {
            let sig_line = sig.lines().next().unwrap_or(sig).trim();
            let win_already_has_sig = lines[best_start..win_end]
                .iter()
                .any(|l| l.trim().contains(sig_line));
            if !win_already_has_sig {
                out_lines.push(format!("  {:>width$} | {}", "", sig_line, width = width));
                out_lines.push("  ...".to_string());
            }
        }
    }

    for (offset, line) in lines[best_start..win_end].iter().enumerate() {
        let line_no = chunk_start_line + best_start + offset;
        out_lines.push(format!(
            "  {:>width$} | {}",
            line_no,
            line.trim_end(),
            width = width
        ));
    }

    out_lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_chunk(
        path: &str,
        kind: &str,
        start: usize,
        end: usize,
        symbol: Option<&str>,
        content: &str,
    ) -> CodeChunk {
        CodeChunk {
            path: path.to_string(),
            start_line: start,
            end_line: end,
            symbol: symbol.map(str::to_string),
            kind: Some(kind.to_string()),
            signature: Some("pub async fn evict_if_idle(&self) -> bool {".to_string()),
            content: content.to_string(),
        }
    }

    #[test]
    fn micro_chunks_are_attenuated_unless_exact_symbol_match() {
        let micro = dummy_chunk(
            "crates/smgrep-engine/src/daemon.rs",
            "const",
            33,
            33,
            Some("DEFAULT_PORT"),
            "const DEFAULT_PORT: u16 = 8080;",
        );
        assert!((micro_chunk_multiplier(&micro, false) - 0.55).abs() < 1e-6);
        assert!((micro_chunk_multiplier(&micro, true) - 1.0).abs() < 1e-6);

        let full_fn = dummy_chunk(
            "crates/smgrep-engine/src/daemon.rs",
            "function",
            10,
            25,
            Some("hybrid_search"),
            "fn hybrid_search() {}",
        );
        assert!((micro_chunk_multiplier(&full_fn, false) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn post_rerank_penalty_keeps_code_above_markdown_and_tests() {
        let md = dummy_chunk(
            "README.md",
            "h2",
            5,
            14,
            Some("Features"),
            "## Features\n...",
        );
        let rs = dummy_chunk(
            "crates/smgrep-engine/src/store.rs",
            "function",
            100,
            150,
            Some("expand_identifier_tokens"),
            "pub fn expand_identifier_tokens() {}",
        );
        let test_fn = dummy_chunk(
            "src/watch/mod.rs",
            "function",
            334,
            349,
            Some("test_file_watcher"),
            "#[test]\nfn test_file_watcher() {}",
        );
        let e2e_spec = dummy_chunk(
            "apps/web/e2e/import.spec.ts",
            "function",
            1,
            40,
            Some("importFlow"),
            "test('import flow', () => {})",
        );

        let q = "como identificadores em camelCase são expandidos";
        let md_mult = post_rerank_multiplier(&md, q, false, false);
        let rs_mult = post_rerank_multiplier(&rs, q, false, false);
        let test_mult = post_rerank_multiplier(&test_fn, q, false, false);
        let spec_mult = post_rerank_multiplier(&e2e_spec, q, false, false);

        assert!((md_mult - 0.55).abs() < 1e-6);
        assert!((rs_mult - 1.0).abs() < 1e-6);
        assert!((test_mult - 0.45).abs() < 1e-6);
        assert!((spec_mult - 0.45).abs() < 1e-6);
        // Even if README or test has 84% raw vs store.rs 50% raw, store.rs wins after penalty!
        assert!(50.0 * rs_mult > 84.0 * md_mult);
        assert!(50.0 * rs_mult > 84.0 * test_mult);
        // If query explicitly asks for tests, do not penalize test blocks/specs
        assert!(
            (post_rerank_multiplier(&test_fn, "unit test file watcher", false, false) - 1.0).abs()
                < 1e-6
        );
        assert!(
            (post_rerank_multiplier(&e2e_spec, "e2e spec import", false, false) - 1.0).abs() < 1e-6
        );
    }

    #[test]
    fn hygiene_multiplier_penalizes_boilerplate_and_keeps_configs_and_build_files() {
        let q = "audio decoding loop";
        for path in ["LICENSE", "LICENSE.txt", "COPYING", "NOTICE", "MANIFEST.in"] {
            let ch = dummy_chunk(path, "block", 1, 20, None, "text");
            assert!(
                (hygiene_multiplier(&ch, q, false, false) - 0.45).abs() < 1e-6,
                "expected 0.45 for {path}"
            );
        }
        for path in [
            "pyproject.toml",
            "setup.cfg",
            "pytest.ini",
            "Dockerfile",
            "Makefile",
        ] {
            let ch = dummy_chunk(path, "block", 1, 20, None, "key = value");
            assert!(
                (hygiene_multiplier(&ch, q, false, false) - 1.0).abs() < 1e-6,
                "expected 1.0 (not hidden) for {path}"
            );
        }
    }

    #[test]
    fn centered_snippet_anchors_signature_and_focuses_query_peak() {
        let body = [
            "pub async fn evict_if_idle(&self) -> bool {",
            "    let guard = self.proc.lock().await;",
            "    let a = 1;",
            "    let b = 2;",
            "    let c = 3;",
            "    let d = 4;",
            "    let e = 5;",
            "    let should_evict = proc.last_used.elapsed() >= max_idle;",
            "    if should_evict {",
            "        if let Some(mut p) = guard.take() { p.shutdown().await; }",
            "    }",
            "    should_evict",
            "}",
        ]
        .join("\n");

        let snippet = extract_centered_snippet(
            &body,
            342,
            Some("pub async fn evict_if_idle(&self) -> bool {"),
            "evict idle shutdown max_idle",
            &[],
            4,
        );

        assert!(
            snippet.contains("342 | pub async fn evict_if_idle"),
            "snippet:\n{snippet}"
        );
        assert!(snippet.contains("  ..."), "expected ellipsis:\n{snippet}");
        assert!(
            snippet.contains("349 |     let should_evict"),
            "snippet:\n{snippet}"
        );
    }

    #[test]
    fn centered_snippet_never_uses_isolated_brace_as_anchor() {
        let body = [
            "    }",
            "    // standalone comment",
            "    let x = 1;",
            "    let y = 2;",
            "    let z = 3;",
            "    for file in &files {",
            "        store.check_file_needs_reindex(&file.path);",
            "    }",
        ]
        .join("\n");

        let snippet = extract_centered_snippet(
            &body,
            269,
            None,
            "file watcher reindex synchronized",
            &[],
            3,
        );
        assert!(
            !snippet.contains("269 |"),
            "must not use isolated `}}` as anchor:\n{snippet}"
        );
        assert!(
            snippet.contains("check_file_needs_reindex"),
            "expected focus on relevance peak:\n{snippet}"
        );
    }

    #[test]
    fn visual_chunks_get_fair_rrf_and_no_micro_penalty() {
        let img = dummy_chunk(
            "assets/diagram.png",
            "visual:image",
            1,
            1,
            Some("1120x487"),
            "",
        );
        let pdf = dummy_chunk(
            "docs/arch.pdf",
            "visual:pdf_page",
            2,
            3,
            Some("page 2/3"),
            "",
        );
        let code = dummy_chunk(
            "src/search.rs",
            "function",
            10,
            40,
            Some("hybrid_search"),
            "fn hybrid_search() {}",
        );

        assert!((micro_chunk_multiplier(&img, false) - 1.0).abs() < 1e-6);
        assert!((micro_chunk_multiplier(&pdf, false) - 1.0).abs() < 1e-6);

        assert!((visual_rrf_multiplier(&img, false, SearchMode::Hybrid) - 1.95).abs() < 1e-6);
        assert!((visual_rrf_multiplier(&pdf, false, SearchMode::Hybrid) - 1.95).abs() < 1e-6);
        assert!((visual_rrf_multiplier(&img, true, SearchMode::Hybrid) - 1.0).abs() < 1e-6);
        assert!((visual_rrf_multiplier(&img, false, SearchMode::Sem) - 1.0).abs() < 1e-6);
        assert!((visual_rrf_multiplier(&code, false, SearchMode::Hybrid) - 1.0).abs() < 1e-6);

        let audio = dummy_chunk("calls/reuniao.mp3", "audio:clip", 30, 60, Some("30-60"), "");
        assert!((micro_chunk_multiplier(&audio, false) - 1.0).abs() < 1e-6);
        assert!((visual_rrf_multiplier(&audio, false, SearchMode::Hybrid) - 1.95).abs() < 1e-6);
        assert!((visual_rrf_multiplier(&audio, false, SearchMode::Sem) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn hygiene_multiplier_penalizes_ipynb_and_data_files_unless_scoped() {
        let nb = dummy_chunk(
            "notebooks/LibriSpeech.ipynb",
            "chunk",
            1,
            40,
            None,
            "\"cell_type\": \"code\"",
        );
        let src = dummy_chunk(
            "whisper/timing.py",
            "function",
            10,
            30,
            Some("split_tokens"),
            "def split_tokens(): pass",
        );

        assert!((hygiene_multiplier(&nb, "punctuation", false, false) - 0.45).abs() < 1e-6);
        assert!((hygiene_multiplier(&nb, "notebook", false, true) - 1.0).abs() < 1e-6);
        assert!((hygiene_multiplier(&src, "punctuation", false, false) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn hybrid_search_pair_matches_separate_calls_and_embeds_once() {
        use crate::store::{index_workspace, IndexOptions};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct CountingEmbedder {
            dims: usize,
            query_calls: Arc<AtomicUsize>,
        }
        impl CountingEmbedder {
            fn vec_for(&self, text: &str) -> Vec<f32> {
                let mut v = vec![0.0f32; self.dims];
                for tok in text
                    .to_ascii_lowercase()
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|t| !t.is_empty())
                {
                    let mut h = 2166136261u32;
                    for b in tok.bytes() {
                        h ^= b as u32;
                        h = h.wrapping_mul(16777619);
                    }
                    v[(h as usize) % self.dims] += 1.0;
                }
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 0.0 {
                    for x in &mut v {
                        *x /= norm;
                    }
                } else {
                    v[0] = 1.0;
                }
                v
            }
        }
        impl Embedder for CountingEmbedder {
            fn model_id(&self) -> &str {
                "counting-test"
            }
            fn dimensions(&self) -> usize {
                self.dims
            }
            fn embed_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
                Ok(texts.iter().map(|t| self.vec_for(t)).collect())
            }
            fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
                self.query_calls.fetch_add(1, Ordering::Relaxed);
                Ok(self.vec_for(query))
            }
        }

        let dir = tempfile::TempDir::new().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/auth.rs"),
            "pub fn verify_session_token(tok: &str) -> bool { !tok.is_empty() }\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/cache.rs"),
            "pub fn evict_expired_entries(now: u64) -> usize { now as usize }\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/retry.rs"),
            "pub fn retry_request_with_backoff(attempt: u32) -> u32 { attempt * 2 }\n",
        )
        .unwrap();

        let calls = Arc::new(AtomicUsize::new(0));
        let mut emb = CountingEmbedder {
            dims: 32,
            query_calls: Arc::clone(&calls),
        };
        index_workspace(root, &mut emb, &IndexOptions::default()).unwrap();

        let sem_opts = SearchOptions {
            mode: SearchMode::Sem,
            content: true,
            limit: 10,
            ..SearchOptions::default()
        };
        let hyb_opts = SearchOptions {
            mode: SearchMode::Hybrid,
            content: true,
            limit: 40,
            ..SearchOptions::default()
        };

        calls.store(0, Ordering::Relaxed);
        let sep_sem =
            hybrid_search(root, "verify session token", &sem_opts, &mut emb, None).unwrap();
        let sep_hyb =
            hybrid_search(root, "verify session token", &hyb_opts, &mut emb, None).unwrap();
        assert_eq!(
            calls.load(Ordering::Relaxed),
            2,
            "separate calls embed twice"
        );

        calls.store(0, Ordering::Relaxed);
        let (pair_sem, pair_hyb) = hybrid_search_pair_with_backends(
            root,
            "verify session token",
            &sem_opts,
            &hyb_opts,
            &mut emb,
            None,
        )
        .unwrap();
        assert_eq!(
            calls.load(Ordering::Relaxed),
            1,
            "paired search must embed exactly once"
        );

        let assert_eq_hits = |a: &[SearchHit], b: &[SearchHit]| {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b.iter()) {
                assert_eq!(x.path, y.path);
                assert_eq!(x.start_line, y.start_line);
                assert_eq!(x.end_line, y.end_line);
                assert!((x.score - y.score).abs() < 1e-6);
                assert_eq!(x.match_pct, y.match_pct);
            }
        };
        assert_eq_hits(&sep_sem, &pair_sem);
        assert_eq_hits(&sep_hyb, &pair_hyb);
    }

    #[test]
    fn hygiene_multiplier_penalizes_inline_test_kinds_and_async_test_attrs() {
        let cases = [
            (
                "kind=test_function",
                dummy_chunk(
                    "src/service.rs",
                    "test_function",
                    10,
                    25,
                    Some("verifies_auth_flow"),
                    "async fn verifies_auth_flow() { assert!(true); }",
                ),
            ),
            (
                "kind=test",
                dummy_chunk(
                    "src/service.rs",
                    "test",
                    30,
                    45,
                    Some("verifies_cache_eviction"),
                    "fn verifies_cache_eviction() { assert!(true); }",
                ),
            ),
            (
                "#[tokio::test]",
                dummy_chunk(
                    "src/worker.rs",
                    "function",
                    50,
                    70,
                    Some("handles_shutdown"),
                    "#[tokio::test]\nasync fn handles_shutdown() { assert!(true); }",
                ),
            ),
            (
                "#[tokio::test(flavor = \"multi_thread\")]",
                dummy_chunk(
                    "src/worker.rs",
                    "function",
                    80,
                    105,
                    Some("handles_concurrent_jobs"),
                    "#[tokio::test(flavor = \"multi_thread\")]\nasync fn handles_concurrent_jobs() {}",
                ),
            ),
            (
                "#[rstest]",
                dummy_chunk(
                    "src/parser.rs",
                    "function",
                    110,
                    125,
                    Some("parses_edge_cases"),
                    "#[rstest]\nfn parses_edge_cases() {}",
                ),
            ),
        ];

        for (label, ch) in &cases {
            assert!(
                (hygiene_multiplier(ch, "authentication worker shutdown", false, false) - 0.45)
                    .abs()
                    < 1e-6,
                "expected 0.45 penalty for {label} on normal query"
            );
            assert!(
                (hygiene_multiplier(ch, "test authentication worker", false, false) - 1.0).abs()
                    < 1e-6,
                "expected 1.0 for {label} when query mentions 'test'"
            );
            assert!(
                (hygiene_multiplier(ch, "unit authentication worker", false, false) - 1.0).abs()
                    < 1e-6,
                "expected 1.0 for {label} when query mentions 'unit'"
            );
        }
    }

    #[test]
    fn exact_symbol_match_spares_micro_chunk_and_boosts_test_symbols() {
        let micro_helper = dummy_chunk(
            "crates/smgrep-engine/src/http.rs",
            "function",
            10,
            12,
            Some("parse_header"),
            "fn parse_header(s: &str) -> &str {\n    s.trim()\n}",
        );

        let exact_sym = symbol_match_multiplier("parse_header", &micro_helper);
        assert!((exact_sym - 1.12).abs() < 1e-6);
        assert!((micro_chunk_multiplier(&micro_helper, exact_sym > 1.0) - 1.0).abs() < 1e-6);

        let miss_sym = symbol_match_multiplier("parse request body", &micro_helper);
        assert!((miss_sym - 1.0).abs() < 1e-6);
        assert!((micro_chunk_multiplier(&micro_helper, miss_sym > 1.0) - 0.55).abs() < 1e-6);

        let test_fn = dummy_chunk(
            "crates/smgrep-engine/src/auth.rs",
            "test_function",
            40,
            55,
            Some("verify_session_timeout"),
            "#[tokio::test]\nasync fn verify_session_timeout() {}",
        );
        assert!((symbol_match_multiplier("verify_session_timeout", &test_fn) - 1.12).abs() < 1e-6);

        let test_method = dummy_chunk(
            "crates/smgrep-engine/src/auth.rs",
            "test_method",
            60,
            75,
            Some("checks_retry_backoff"),
            "fn checks_retry_backoff(&self) {}",
        );
        assert!(
            (symbol_match_multiplier("checks_retry_backoff", &test_method) - 1.12).abs() < 1e-6
        );
    }

    #[test]
    fn mid_file_tiny_symbol_less_glue_chunks_are_attenuated() {
        let mid_file_glue = dummy_chunk(
            "crates/smgrep-mcp/src/lib.rs",
            "block",
            853,
            856,
            None,
            "}\n\n#[tool_handler(router = self.tool_router)]\nimpl ServerHandler for SmgrepMcp {",
        );
        assert!((micro_chunk_multiplier(&mid_file_glue, false) - 0.55).abs() < 1e-6);

        let whole_small_file = dummy_chunk(
            "Dockerfile",
            "block",
            1,
            5,
            None,
            "FROM rust:1.85-slim\nWORKDIR /app\nCOPY . .\nRUN cargo build --release\nCMD [\"./target/release/smgrep\"]",
        );
        assert!((micro_chunk_multiplier(&whole_small_file, false) - 1.0).abs() < 1e-6);

        let named_fn = dummy_chunk(
            "crates/smgrep-engine/src/search.rs",
            "function",
            50,
            54,
            Some("helper"),
            "fn helper(x: usize) -> usize {\n    let y = x + 1;\n    let z = y * 2;\n    z\n}",
        );
        assert!((micro_chunk_multiplier(&named_fn, false) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn d1_rerank_respects_per_file_and_allows_five_chunks_per_file() {
        struct RecordingReranker {
            last_doc_count: usize,
        }
        impl Reranker for RecordingReranker {
            fn rerank(&mut self, _query: &str, documents: &[String]) -> Result<Vec<(usize, f32)>> {
                self.last_doc_count = documents.len();
                Ok(documents
                    .iter()
                    .enumerate()
                    .map(|(idx, doc)| {
                        let logit = if doc.contains("chunk_4") { 6.0 } else { -1.0 };
                        (idx, logit)
                    })
                    .collect())
            }
        }

        let candidates: Vec<(CodeChunk, f32)> = (0..6)
            .map(|i| {
                let start = i * 20 + 1;
                let end = start + 15;
                let sym = format!("chunk_{i}");
                let body = format!("pub fn {sym}() -> usize {{\n    let x = {i};\n    x + 1\n}}");
                let chunk = dummy_chunk("src/big.rs", "function", start, end, Some(&sym), &body);
                (chunk, 1.0 - (i as f32) * 0.05)
            })
            .collect();

        let scope = SearchScope {
            allowed_ids: None,
            explicit_docs_scope: false,
            explicit_data_scope: false,
        };
        let opts = SearchOptions {
            rerank: true,
            ..SearchOptions::default()
        };

        let mut rr = RecordingReranker { last_doc_count: 0 };
        let ranked_default_floor = rerank_and_calibrate(
            candidates.clone(),
            "chunk_4 helper",
            &scope,
            &opts,
            40,
            1,
            Some(&mut rr),
        )
        .unwrap();
        assert_eq!(rr.last_doc_count, 5);
        assert_eq!(ranked_default_floor[0].0.symbol.as_deref(), Some("chunk_4"));

        let ranked_high_cap = rerank_and_calibrate(
            candidates,
            "chunk_4 helper",
            &scope,
            &opts,
            40,
            8,
            Some(&mut rr),
        )
        .unwrap();
        assert_eq!(rr.last_doc_count, 6);
        assert_eq!(ranked_high_cap[0].0.symbol.as_deref(), Some("chunk_4"));
    }

    #[test]
    fn d1_search_limits_allows_five_per_file_for_large_limits() {
        let small = search_limits(&SearchOptions {
            limit: 8,
            per_file: 0,
            ..SearchOptions::default()
        });
        assert_eq!(small.1, 1);

        let large = search_limits(&SearchOptions {
            limit: 40,
            per_file: 0,
            ..SearchOptions::default()
        });
        assert_eq!(large.1, 5);

        let explicit = search_limits(&SearchOptions {
            limit: 40,
            per_file: 12,
            ..SearchOptions::default()
        });
        assert_eq!(explicit.1, 12);
    }

    #[test]
    fn p2_45_is_test_chunk_spares_prod_test_prefix_and_short_rust_inline_tests() {
        let q = "database connection parsing shutdown";

        // Negative cases: MUST NOT be penalized (1.0).
        let short_rust_prod_with_inline_tests = dummy_chunk(
            "src/parser.rs",
            "function",
            1,
            40,
            Some("parse"),
            "pub fn parse() -> i32 {\n    1\n}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn parse_works() {\n        assert_eq!(super::parse(), 1);\n    }\n}",
        );
        let mut prod_rust_test_prefix = dummy_chunk(
            "src/db.rs",
            "function",
            10,
            25,
            Some("test_connection"),
            "pub fn test_connection() -> bool {\n    true\n}",
        );
        prod_rust_test_prefix.signature = Some("pub fn test_connection() -> bool".to_string());

        let mut prod_py_class_with_test_method = dummy_chunk(
            "src/db.py",
            "class",
            1,
            30,
            Some("DbClient"),
            "class DbClient:\n    def test_connection(self):\n        return True\n",
        );
        prod_py_class_with_test_method.signature = Some("def test_connection(self):".to_string());

        let prod_py_test_prefix_fn = dummy_chunk(
            "src/db.py",
            "method",
            5,
            15,
            Some("test_connection"),
            "def test_connection(self):\n    return True\n",
        );

        let literal_cfg_test_ref = dummy_chunk(
            "src/search.rs",
            "function",
            50,
            80,
            Some("has_marker"),
            "fn has_marker(head: &str) -> bool {\n    head.contains(\"#[cfg(test)]\")\n}",
        );

        let non_test_decorators = dummy_chunk(
            "src/helper.java",
            "class",
            1,
            20,
            Some("Helper"),
            "@TestingHelper\npublic class Helper {}",
        );
        let non_test_csharp_attr = dummy_chunk(
            "src/Helper.cs",
            "class",
            1,
            20,
            Some("Helper"),
            "[TestHelper]\npublic class Helper {}",
        );

        for (label, ch) in [
            (
                "<=100L rust prod with inline cfg(test)",
                &short_rust_prod_with_inline_tests,
            ),
            ("src/db.rs pub fn test_connection", &prod_rust_test_prefix),
            (
                "src/db.py class DbClient with test_connection",
                &prod_py_class_with_test_method,
            ),
            ("src/db.py def test_connection", &prod_py_test_prefix_fn),
            ("src/search.rs literal #[cfg(test)]", &literal_cfg_test_ref),
            ("@TestingHelper decorator", &non_test_decorators),
            ("[TestHelper] attribute", &non_test_csharp_attr),
        ] {
            assert!(
                (hygiene_multiplier(ch, q, false, false) - 1.0).abs() < 1e-6,
                "expected 1.0 (not penalized) for {label}"
            );
        }

        // Positive cases: MUST be penalized (0.45).
        let leading_tokio_test = dummy_chunk(
            "src/worker.rs",
            "function",
            50,
            70,
            Some("handles_shutdown"),
            "#[tokio::test]\nasync fn handles_shutdown() {}",
        );
        let leading_cfg_test = dummy_chunk(
            "src/lib.rs",
            "mod",
            100,
            140,
            Some("tests"),
            "#[cfg(test)]\nmod tests {\n    #[test]\n    fn it_works() {}\n}",
        );
        let leading_allow_then_test = dummy_chunk(
            "src/lib.rs",
            "function",
            110,
            125,
            Some("foo"),
            "/* block comment\n * before attrs\n */\n// line comment\n#[allow(dead_code)]\n#[test]\nfn foo() {}",
        );
        let leading_pytest_mark = dummy_chunk(
            "src/worker.py",
            "function",
            40,
            60,
            Some("test_x"),
            "# comment\n@pytest.mark.asyncio\ndef test_x():\n    assert True\n",
        );
        let leading_junit_test = dummy_chunk(
            "src/Worker.java",
            "method",
            20,
            35,
            Some("checksShutdown"),
            "/* comment */ @Test\npublic void checksShutdown() {}",
        );
        let leading_xunit_fact = dummy_chunk(
            "src/Worker.cs",
            "method",
            20,
            35,
            Some("ChecksShutdown"),
            "[Fact]\npublic void ChecksShutdown() {}",
        );

        for (label, ch) in [
            ("leading #[tokio::test]", &leading_tokio_test),
            ("leading #[cfg(test)]", &leading_cfg_test),
            (
                "leading #[allow(dead_code)] + #[test]",
                &leading_allow_then_test,
            ),
            ("leading @pytest.mark.asyncio", &leading_pytest_mark),
            ("leading @Test", &leading_junit_test),
            ("leading [Fact]", &leading_xunit_fact),
        ] {
            assert!(
                (hygiene_multiplier(ch, q, false, false) - 0.45).abs() < 1e-6,
                "expected 0.45 penalty for {label}"
            );
        }
    }
}
