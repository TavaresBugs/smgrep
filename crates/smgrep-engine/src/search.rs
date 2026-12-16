//! Pipeline de busca híbrida (Arroy vetorial + Tantivy BM25 + RRF + Reranker ONNX INT8 +
//! penalidade pós-rerank + calibração `% match` + recorte sensível + Marcha 2 multi-query).

use crate::chunker::CodeChunk;
use crate::embedder::Embedder;
use crate::reranker::{
    calibrate_stage1_rrf_pct, fuse_and_calibrate_rerank, rrf_fusion, z_normalize, Reranker,
    DEFAULT_RRF_K, DEFAULT_STRICT_THRESHOLD,
};
use crate::store::{HybridStore, IndexManifest, INDEX_DIR_NAME};
use anyhow::{bail, Context, Result};
use smgrep_core::{SearchHit, SearchOptions};
use std::collections::HashMap;
use std::path::Path;

/// Executa busca híbrida (Marcha 1) com cross-encoder ONNX INT8 opcional, penalidade pós-rerank
/// para docs/dados/testes e recorte centrado `--snippet N`.
pub fn hybrid_search(
    workspace_root: &Path,
    query: &str,
    opts: &SearchOptions,
    embedder: &mut dyn Embedder,
    reranker: Option<&mut dyn Reranker>,
) -> Result<Vec<SearchHit>> {
    let weighted = vec![(query.to_string(), 1.0f32)];
    hybrid_search_multi(
        workspace_root,
        query,
        &weighted,
        query,
        None,
        None,
        opts,
        embedder,
        reranker,
    )
}

/// Executa busca híbrida ponderada:
/// - Combina busca vetorial e BM25 via RRF ponderado (`k = 60`), aplicando higiene pré-Top-40
///   (`.md` 0.55, dados 0.45, testes 0.45 e `per_file_candidates = 2`).
/// - Opcionalmente reordena os top candidatos com `jina-reranker-v2-base-multilingual` ONNX FP16.
/// - Reaplica `post_rerank_multiplier` (`.md` 0.55, dados 0.45, testes 0.45) após calibração.
/// - Aplica `per_file`, `--strict`, `limit` e `--snippet N` (âncora limpa + janela deslizante).
#[allow(clippy::too_many_arguments)]
pub fn hybrid_search_multi(
    workspace_root: &Path,
    orig_query: &str,
    weighted_queries: &[(String, f32)],
    rerank_query: &str,
    extra_path: Option<&str>,
    regex_hint: Option<&str>,
    opts: &SearchOptions,
    embedder: &mut dyn Embedder,
    reranker: Option<&mut dyn Reranker>,
) -> Result<Vec<SearchHit>> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Workspace inválido: {}", workspace_root.display()))?;
    let index_dir = canon_root.join(INDEX_DIR_NAME);

    let Some(manifest) = IndexManifest::load(&index_dir)? else {
        bail!(
            "Workspace ainda não indexado em {}. Execute `smgrep index` primeiro.",
            index_dir.display()
        );
    };

    if manifest.model_id != embedder.model_id() || manifest.dimensions != embedder.dimensions() {
        bail!(
            "Mismatch de modelo na busca: índice usa '{}' ({}d), mas o embedder ativo é '{}' ({}d). Use o mesmo modelo ou reindexe com `smgrep index --switch-model`.",
            manifest.model_id,
            manifest.dimensions,
            embedder.model_id(),
            embedder.dimensions()
        );
    }

    let store = HybridStore::open(&index_dir)?;
    let limit = if opts.limit == 0 { 8 } else { opts.limit };
    let per_file = if opts.per_file == 0 {
        if limit <= 8 {
            1
        } else {
            2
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

    // 1. Pré-filtro opcional por `path` (usuário + hint opcional do Planner quando usuário não passou filtro)
    let mut path_patterns: Vec<String> = opts
        .path
        .as_ref()
        .map(|p| p.to_patterns())
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if path_patterns.is_empty() {
        if let Some(ep) = extra_path.map(str::trim).filter(|s| !s.is_empty()) {
            // Aceita apenas filtros negativos seguros do Planner (ex.: "!docs/") para não mutilar recall
            if ep.starts_with('!') {
                path_patterns.push(ep.to_string());
            }
        }
    }

    let allowed_ids = if !path_patterns.is_empty() {
        let ids = store.chunk_ids_matching_filters(&path_patterns)?;
        if ids.is_empty() {
            return Ok(Vec::new());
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

    // 2. Recuperação híbrida multi-query + fusão RRF ponderada
    let mut combined_scores: HashMap<u32, f32> = HashMap::new();
    for (q_text, weight) in weighted_queries {
        if q_text.trim().is_empty() || *weight <= 0.0 {
            continue;
        }
        let query_vec = embedder.embed_query(q_text)?;
        let vector_hits =
            store.vector_search_filtered(&query_vec, retrieve_k, allowed_ids.as_ref())?;
        let bm25_hits = store.bm25_search_filtered(q_text, retrieve_k, allowed_ids.as_ref())?;
        let fused = rrf_fusion(&vector_hits, &bm25_hits, DEFAULT_RRF_K);
        for cand in fused {
            *combined_scores.entry(cand.chunk_id).or_insert(0.0) += cand.rrf_score * *weight;
        }
    }

    if combined_scores.is_empty() {
        return Ok(Vec::new());
    }

    let mut fused_sorted: Vec<(u32, f32)> = combined_scores.into_iter().collect();
    fused_sorted.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Termos combinados para match de símbolo e recorte `--snippet`
    let combined_query_for_sym = weighted_queries
        .iter()
        .map(|(q, _)| q.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let regex_hint_lower = regex_hint
        .map(str::trim)
        .filter(|s| s.len() >= 3)
        .map(|s| s.to_ascii_lowercase());

    // 3. Carrega metadados dos candidatos + higiene pré-Top-40 (.md=0.55, testes=0.45, dados=0.45)
    let mut candidates: Vec<(CodeChunk, f32)> = Vec::new();
    for (chunk_id, rrf_score) in fused_sorted {
        let Some(chunk) = store.get_chunk(chunk_id)? else {
            continue;
        };
        let sym_mult = symbol_match_multiplier(&combined_query_for_sym, &chunk);
        let micro_mult = micro_chunk_multiplier(&chunk, sym_mult >= 1.75);
        let regex_boost = if let Some(ref rh) = regex_hint_lower {
            let in_sym = chunk
                .symbol
                .as_deref()
                .map(|s| s.to_ascii_lowercase().contains(rh.as_str()))
                .unwrap_or(false);
            let in_content = chunk.content.to_ascii_lowercase().contains(rh.as_str());
            if in_sym {
                1.25
            } else if in_content {
                1.12
            } else {
                1.0
            }
        } else {
            1.0
        };
        let hygiene =
            hygiene_multiplier(&chunk, orig_query, explicit_docs_scope, explicit_data_scope);
        let adjusted = rrf_score * hygiene * sym_mult * micro_mult * regex_boost;
        candidates.push((chunk, adjusted));
        if candidates.len() >= pre_filter_cap {
            break;
        }
    }

    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    // 4. Reranking neural ONNX FP16 opcional (lazy) com per_file_candidates=2 antes de fechar Top-40 + calibração
    let mut ranked: Vec<(CodeChunk, f32, f32)> = if opts.rerank {
        let Some(rr) = reranker else {
            bail!("--rerank solicitado, mas nenhum Reranker foi fornecido");
        };
        let mut rr_per_file: HashMap<String, usize> = HashMap::new();
        let mut slice: Vec<(CodeChunk, f32)> = Vec::with_capacity(rerank_top);
        for (ch, sc) in &candidates {
            let cnt = rr_per_file.entry(ch.path.clone()).or_insert(0);
            if *cnt >= 2 {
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
        let rerank_raw = rr.rerank(rerank_query, &docs)?;
        let calibrated = fuse_and_calibrate_rerank(&rerank_raw, &rrf_scores);

        calibrated
            .into_iter()
            .filter_map(|(idx, score, pct)| slice.get(idx).map(|(ch, _)| (ch.clone(), score, pct)))
            .collect()
    } else {
        let raw_rrf: Vec<f32> = candidates.iter().map(|(_, s)| *s).collect();
        let z_rrf = z_normalize(&raw_rrf);
        candidates
            .into_iter()
            .zip(z_rrf)
            .map(|((ch, s), z)| (ch, s, calibrate_stage1_rrf_pct(z)))
            .collect()
    };

    // 5. Penalidade pós-reranker para .md (0.55), dados (0.45) e testes (0.45) + reordenação final
    if opts.rerank {
        for (chunk, score, match_pct) in &mut ranked {
            let post_mult =
                post_rerank_multiplier(chunk, orig_query, explicit_docs_scope, explicit_data_scope);
            if (post_mult - 1.0).abs() > f32::EPSILON {
                *match_pct = (*match_pct * post_mult).clamp(0.0, 100.0);
                *score *= post_mult;
            }
        }
        ranked.sort_by(|a, b| b.2.total_cmp(&a.2));
    }

    // 6. Aplica cap `per_file` + corte `--strict` opcional (mantendo ao menos 1 hit) + `limit` + `--snippet`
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

    // Termos extras para centrar a janela do `--snippet`: termos explícitos + subqueries + regex_hint
    let mut snippet_extra = opts.snippet_terms.clone();
    for (q, _) in weighted_queries {
        if q != orig_query {
            snippet_extra.push(q.clone());
        }
    }
    if let Some(rh) = regex_hint.map(str::trim).filter(|s| !s.is_empty()) {
        snippet_extra.push(rh.to_string());
    }

    let mut hits = Vec::with_capacity(final_items.len());
    for (chunk, score, match_pct) in final_items {
        let snippet = opts.snippet_lines.and_then(|n| {
            if n == 0 {
                None
            } else {
                Some(extract_centered_snippet(
                    &chunk.content,
                    chunk.start_line,
                    chunk.signature.as_deref(),
                    orig_query,
                    &snippet_extra,
                    n,
                ))
            }
        });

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
            content: if opts.content {
                Some(chunk.content)
            } else {
                None
            },
        });
    }

    Ok(hits)
}

/// Higiene unificada (pré-Top-40 e pós-rerank) para evitar que documentação (`.md`), dados
/// ou blocos/arquivos de teste (`tests/`, `e2e/`, `*.test.*`, `*.spec.*`, `#[cfg(test)]`) sufoquem código real.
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

    let is_data = lower_path.ends_with(".json")
        || lower_path.ends_with(".jsonl")
        || lower_path.ends_with(".tsv")
        || lower_path.ends_with(".csv");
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
    if lower_path.starts_with("tests/")
        || lower_path.starts_with("e2e/")
        || lower_path.contains("/tests/")
        || lower_path.contains("/test/")
        || lower_path.contains("/e2e/")
        || lower_path.contains("_test.")
        || lower_path.contains(".test.")
        || lower_path.contains(".spec.")
    {
        return true;
    }
    if let Some(ref sym) = ch.symbol {
        if sym.to_ascii_lowercase().starts_with("test_") {
            return true;
        }
    }
    if let Some(ref sig) = ch.signature {
        let s = sig.to_ascii_lowercase();
        if s.contains("fn test_") || s.contains("def test_") {
            return true;
        }
    }
    let head = truncate_utf8(&ch.content, 400);
    head.contains("#[cfg(test)]") || head.contains("#[test]") || head.contains("fn test_")
}

/// Formata um chunk com cabeçalho `File: {rel_path}\n{body}` para o cross-encoder `jina-reranker-v2`.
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

/// Atenua micro-chunks de 1–3 linhas (ex.: `const`, `pub mod`, declarações soltas)
/// para evitar que vençam funções reais — exceto quando há match exato de símbolo na query.
pub fn micro_chunk_multiplier(ch: &CodeChunk, exact_symbol_match: bool) -> f32 {
    if exact_symbol_match {
        return 1.0;
    }
    let line_span = ch.end_line.saturating_sub(ch.start_line) + 1;
    if line_span < 4 {
        0.55
    } else {
        1.0
    }
}

/// Aplica desempate sutil (`1.12`) apenas quando um identificador técnico exato da query (>= 6 chars)
/// bate literalmente no `symbol` AST, evitando que palavras comuns de frases naturais distorçam o RRF.
fn symbol_match_multiplier(query: &str, ch: &CodeChunk) -> f32 {
    let is_code_symbol = matches!(
        ch.kind.as_deref(),
        Some("function" | "method" | "struct" | "class" | "trait" | "impl" | "interface" | "enum")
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

/// Expande tokens de query (camelCase, snake_case, fronteiras letra↔número) para pontuação de linhas.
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
    // Chaves/delimitadores isolados (ex.: `}`, `{`, `});`, `},`, `);`, `];`)
    if t.chars().all(|c| {
        matches!(
            c,
            '{' | '}' | '(' | ')' | '[' | ']' | ';' | ',' | ' ' | '\t'
        )
    }) {
        return true;
    }
    // Comentários soltos (preserva headings Markdown `# ` / `## `)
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

/// Extrai recorte centrado na parte mais sensível do chunk:
/// 1 linha âncora limpa (assinatura/declaração real — nunca `}` solto nem comentário) +
/// `...` (se distante) + janela deslizante de `window_lines` centrada no pico de relevância.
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

    // Seleciona âncora limpa estritamente ANTES da janela:
    // 1) linha que bate com `signature` (se assinatura não for trivial);
    // 2) primeira linha de declaração real (`fn`/`pub`/`struct`/`impl`/`class`/`def`/heading);
    // 3) nunca usa chaves isoladas (`}`, `{`), linhas em branco ou comentários soltos.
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
        // Se há assinatura limpa no metadado do chunk (mesmo que o chunk comece em `}`), exibe sem número falso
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
            Some("Recursos"),
            "## Recursos\n...",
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
        // Mesmo que README ou teste tenham 84% bruto vs store.rs 50% bruto, após penalidade store.rs vence!
        assert!(50.0 * rs_mult > 84.0 * md_mult);
        assert!(50.0 * rs_mult > 84.0 * test_mult);
        // Se a query pede teste explicitamente, não penaliza bloco/spec de teste
        assert!(
            (post_rerank_multiplier(&test_fn, "unit test file watcher", false, false) - 1.0).abs()
                < 1e-6
        );
        assert!(
            (post_rerank_multiplier(&e2e_spec, "e2e spec import", false, false) - 1.0).abs() < 1e-6
        );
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
        assert!(
            snippet.contains("  ..."),
            "deveria conter ellipsis:\n{snippet}"
        );
        assert!(
            snippet.contains("349 |     let should_evict"),
            "snippet:\n{snippet}"
        );
    }

    #[test]
    fn centered_snippet_never_uses_isolated_brace_as_anchor() {
        let body = [
            "    }",
            "    // comentario solto",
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
            "não pode usar `}}` solto como âncora:\n{snippet}"
        );
        assert!(
            snippet.contains("check_file_needs_reindex"),
            "deveria focar no pico:\n{snippet}"
        );
    }
}
