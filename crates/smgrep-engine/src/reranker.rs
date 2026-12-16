//! Fusão híbrida RRF (Reciprocal Rank Fusion), Reranker neural cross-encoder ONNX FP16
//! (`jinaai/jina-reranker-v2-base-multilingual` direto via `ort` com CUDA EP / fallback CPU)
//! e calibração contrastiva de `% match`.

use crate::embedder::{build_ort_session_with_ep, file_sha256_hex};
use anyhow::{anyhow, bail, Context, Result};
use hf_hub::api::sync::ApiBuilder;
use hf_hub::{Repo, RepoType};
use ort::session::Session;
use ort::value::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

pub const DEFAULT_RRF_K: f32 = 60.0;
pub const RERANK_WEIGHT: f32 = 1.0;
pub const RRF_WEIGHT: f32 = 0.0;

/// Parâmetros da calibração contrastiva para `jina-reranker-v2` (logits crus).
pub const CALIBRATION_SIGMOID_A: f32 = 1.677;
pub const CALIBRATION_SIGMOID_B: f32 = 1.766;
pub const DEFAULT_STRICT_THRESHOLD: f32 = 0.48;

const JINA_RERANK_REPO: &str = "jinaai/jina-reranker-v2-base-multilingual";
const JINA_CACHE_DIR: &str = "jina_reranker_v2_fp16";
pub const JINA_FP16_SHA256: &str =
    "4ad94bcc1d7313ec5f76e18de8ffa7469e3f34b76810b8fd7206619b9cde1bc4";
const RERANK_BATCH_SIZE: usize = 8;
const MAX_LEN_CUDA: usize = 512;
const MAX_LEN_CPU: usize = 256;

#[derive(Debug, Clone)]
pub struct FusedCandidate {
    pub chunk_id: u32,
    pub rrf_score: f32,
}

/// Combina listas ordenadas de busca vetorial e BM25 usando Reciprocal Rank Fusion.
pub fn rrf_fusion(
    vector_hits: &[(u32, f32)],
    bm25_hits: &[(u32, f32)],
    k: f32,
) -> Vec<FusedCandidate> {
    let mut scores: HashMap<u32, f32> = HashMap::new();

    for (rank, (chunk_id, _)) in vector_hits.iter().enumerate() {
        *scores.entry(*chunk_id).or_insert(0.0) += 1.0 / (k + rank as f32 + 1.0);
    }
    for (rank, (chunk_id, _)) in bm25_hits.iter().enumerate() {
        *scores.entry(*chunk_id).or_insert(0.0) += 1.0 / (k + rank as f32 + 1.0);
    }

    let mut fused: Vec<FusedCandidate> = scores
        .into_iter()
        .map(|(chunk_id, rrf_score)| FusedCandidate {
            chunk_id,
            rrf_score,
        })
        .collect();

    fused.sort_by(|a, b| {
        b.rrf_score
            .partial_cmp(&a.rrf_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.chunk_id.cmp(&b.chunk_id))
    });
    fused
}

/// Sigmoid estável numericamente.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

/// Converte o logit bruto do `jina-reranker-v2` em `% match` calibrado (`0.0..=100.0`).
pub fn calibrate_match_pct(raw_logit: f32) -> f32 {
    let pct = 100.0 * sigmoid(CALIBRATION_SIGMOID_A * raw_logit + CALIBRATION_SIGMOID_B);
    (pct * 100.0).round() / 100.0
}

/// Converte `z_rrf` (modo 1-shot sem reranker) em `% match` realista (`0.0..=100.0`).
pub fn calibrate_stage1_rrf_pct(z_rrf: f32) -> f32 {
    let pct = 100.0 * sigmoid(1.25 * z_rrf - 0.45);
    (pct * 100.0).round() / 100.0
}

/// Normaliza um slice de scores via z-score por query.
pub fn z_normalize(values: &[f32]) -> Vec<f32> {
    if values.is_empty() {
        return Vec::new();
    }
    let n = values.len() as f32;
    let mean = values.iter().copied().sum::<f32>() / n;
    let var = values
        .iter()
        .map(|v| {
            let d = *v - mean;
            d * d
        })
        .sum::<f32>()
        / n;
    let std = var.sqrt();
    if std < 1e-6 {
        vec![0.0; values.len()]
    } else {
        values.iter().map(|v| (*v - mean) / std).collect()
    }
}

/// Calibração contrastiva pura do `jina-reranker-v2` (`p = sigmoid(1.677 * logit + 1.766)`),
/// preservando o RRF apenas como desempate em logits praticamente idênticos (`< 1e-4`).
/// Retorna `(idx_original, calibrated_prob, match_pct)` ordenado de forma decrescente.
pub fn fuse_and_calibrate_rerank(
    rerank_scores: &[(usize, f32)],
    rrf_scores: &[f32],
) -> Vec<(usize, f32, f32)> {
    if rerank_scores.is_empty() {
        return Vec::new();
    }

    let mut out: Vec<(usize, f32, f32, f32)> = rerank_scores
        .iter()
        .map(|&(idx, logit)| {
            let prob = sigmoid(CALIBRATION_SIGMOID_A * logit + CALIBRATION_SIGMOID_B);
            let pct = calibrate_match_pct(logit);
            let tie_rrf = rrf_scores.get(idx).copied().unwrap_or(0.0);
            (idx, prob, pct, tie_rrf)
        })
        .collect();

    out.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.3.total_cmp(&a.3))
            .then_with(|| a.0.cmp(&b.0))
    });

    out.into_iter()
        .map(|(idx, prob, pct, _)| (idx, prob, pct))
        .collect()
}

/// Alias compatível para callers legados que esperam `(idx, score)`.
pub fn blend_rerank_scores(
    rerank_scores: &[(usize, f32)],
    rrf_scores: &[f32],
) -> Vec<(usize, f32)> {
    fuse_and_calibrate_rerank(rerank_scores, rrf_scores)
        .into_iter()
        .map(|(idx, s, _)| (idx, s))
        .collect()
}

/// Interface de cross-encoder reranker (permite mock determinístico em testes).
pub trait Reranker: Send + Sync {
    fn rerank(&mut self, query: &str, documents: &[String]) -> Result<Vec<(usize, f32)>>;
}

/// Reranker neural ONNX local padrão (`jinaai/jina-reranker-v2-base-multilingual` FP16) via `ort` direto.
/// Usa CUDA EP automaticamente quando compilado com `--features cuda` (max_len=512), com fallback CPU (max_len=256).
pub struct NeuralReranker {
    session: Session,
    tokenizer: Tokenizer,
    requires_token_type_ids: bool,
    pad_token_id: i64,
    max_length: usize,
}

impl NeuralReranker {
    pub fn new() -> Result<Self> {
        let (model_path, tokenizer_path) = resolve_reranker_files()?;
        let (session, using_cuda) = build_ort_session_with_ep(&model_path)?;
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
            anyhow!(
                "Erro ao carregar tokenizer do reranker em {}: {e}",
                tokenizer_path.display()
            )
        })?;
        let requires_token_type_ids = session
            .inputs()
            .iter()
            .any(|input| input.name() == "token_type_ids");
        let pad_token_id = tokenizer
            .token_to_id("<pad>")
            .or_else(|| tokenizer.token_to_id("[PAD]"))
            .unwrap_or(1) as i64;
        let max_length = if using_cuda {
            MAX_LEN_CUDA
        } else {
            MAX_LEN_CPU
        };

        Ok(Self {
            session,
            tokenizer,
            requires_token_type_ids,
            pad_token_id,
            max_length,
        })
    }

    fn score_batch(&mut self, query: &str, docs: &[String]) -> Result<Vec<f32>> {
        let mut encodings = Vec::with_capacity(docs.len());
        for doc in docs {
            let enc = self
                .tokenizer
                .encode((query, doc.as_str()), true)
                .map_err(|e| anyhow!("Falha ao tokenizar par do reranker: {e}"))?;
            encodings.push(enc);
        }

        let seq_len = encodings
            .iter()
            .map(tokenizers::Encoding::len)
            .max()
            .unwrap_or(1)
            .min(self.max_length)
            .max(1);

        let batch = encodings.len();
        let mut input_ids = vec![self.pad_token_id; batch * seq_len];
        let mut attention_mask = vec![0i64; batch * seq_len];
        let mut token_types = if self.requires_token_type_ids {
            Some(vec![0i64; batch * seq_len])
        } else {
            None
        };

        for (row, enc) in encodings.iter().enumerate() {
            let ids = enc.get_ids();
            let mask = enc.get_attention_mask();
            let types = enc.get_type_ids();
            let take = ids.len().min(seq_len);
            let offset = row * seq_len;
            for col in 0..take {
                input_ids[offset + col] = ids[col] as i64;
                attention_mask[offset + col] = mask[col] as i64;
                if let Some(ref mut tt) = token_types {
                    tt[offset + col] = types.get(col).copied().unwrap_or(0) as i64;
                }
            }
        }

        let ids_val = Value::from_array(([batch, seq_len], input_ids))
            .map_err(|e| anyhow!("Erro ao construir tensor input_ids do reranker: {e}"))?;
        let mask_val = Value::from_array(([batch, seq_len], attention_mask))
            .map_err(|e| anyhow!("Erro ao construir tensor attention_mask do reranker: {e}"))?;

        let outputs = if let Some(tt_vec) = token_types {
            let tt_val = Value::from_array(([batch, seq_len], tt_vec))
                .map_err(|e| anyhow!("Erro ao construir tensor token_type_ids do reranker: {e}"))?;
            self.session
                .run(ort::inputs![
                    "input_ids" => ids_val,
                    "attention_mask" => mask_val,
                    "token_type_ids" => tt_val
                ])
                .map_err(|e| anyhow!("Falha na inferência ONNX do reranker: {e}"))?
        } else {
            self.session
                .run(ort::inputs![
                    "input_ids" => ids_val,
                    "attention_mask" => mask_val
                ])
                .map_err(|e| anyhow!("Falha na inferência ONNX do reranker: {e}"))?
        };

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Falha ao extrair logits do reranker: {e}"))?;

        let cols = if shape.len() >= 2 {
            shape[shape.len() - 1] as usize
        } else {
            1
        };

        let mut logits = Vec::with_capacity(batch);
        for row in 0..batch {
            let raw = if cols >= 2 {
                data[row * cols + (cols - 1)]
            } else {
                data[row]
            };
            logits.push(if raw.is_finite() { raw } else { -30.0 });
        }
        Ok(logits)
    }
}

fn resolve_reranker_files() -> Result<(PathBuf, PathBuf)> {
    // 1. Diretório explícito via env `SMGREP_RERANKER_DIR`
    if let Ok(dir) = std::env::var("SMGREP_RERANKER_DIR") {
        let dir_p = PathBuf::from(dir.trim());
        if let Some(pair) = find_model_and_tokenizer(&dir_p) {
            return Ok(pair);
        }
    }

    // 2. Cache local materializado `~/.cache/smgrep/jina_reranker_v2_fp16/`
    if let Ok(home) = std::env::var("HOME") {
        let cache_dir = PathBuf::from(&home)
            .join(".cache")
            .join("smgrep")
            .join(JINA_CACHE_DIR);
        if let Some(pair) = find_model_and_tokenizer(&cache_dir) {
            return Ok(pair);
        }
    }

    // 3. Fallback via hf-hub (`jinaai/jina-reranker-v2-base-multilingual`) com materialização local
    let api = ApiBuilder::new()
        .with_progress(false)
        .build()
        .context("Falha ao inicializar cliente hf-hub para reranker")?;
    let repo = api.repo(Repo::new(JINA_RERANK_REPO.to_string(), RepoType::Model));
    let model_path = match repo.get("onnx/model_fp16.onnx") {
        Ok(p) => {
            let sha = file_sha256_hex(&p)?;
            if sha != JINA_FP16_SHA256 {
                bail!(
                    "SHA256 inválido para onnx/model_fp16.onnx ({JINA_RERANK_REPO}): esperado {JINA_FP16_SHA256}, obtido {sha}"
                );
            }
            p
        }
        Err(_) => repo.get("onnx/model.onnx").with_context(|| {
            format!(
                "Falha ao obter modelo ONNX do reranker ({JINA_RERANK_REPO}). Defina SMGREP_RERANKER_DIR ou coloque model_fp16.onnx + tokenizer.json + config.json em ~/.cache/smgrep/{JINA_CACHE_DIR}/"
            )
        })?,
    };
    let tokenizer_path = repo
        .get("tokenizer.json")
        .with_context(|| format!("Falha ao baixar tokenizer.json de {JINA_RERANK_REPO}"))?;
    let config_path = repo.get("config.json").ok();

    if let Ok(home) = std::env::var("HOME") {
        let cache_dir = PathBuf::from(home)
            .join(".cache")
            .join("smgrep")
            .join(JINA_CACHE_DIR);
        if let Some(pair) = materialize_reranker_dir(
            &cache_dir,
            &model_path,
            &tokenizer_path,
            config_path.as_deref(),
        ) {
            return Ok(pair);
        }
    }

    Ok((model_path, tokenizer_path))
}

fn materialize_reranker_dir(
    cache_dir: &Path,
    model_src: &Path,
    tok_src: &Path,
    cfg_src: Option<&Path>,
) -> Option<(PathBuf, PathBuf)> {
    std::fs::create_dir_all(cache_dir).ok()?;
    let model_dst = cache_dir.join("model_fp16.onnx");
    let tok_dst = cache_dir.join("tokenizer.json");
    if !model_dst.is_file() {
        std::fs::copy(model_src, &model_dst).ok()?;
    }
    if !tok_dst.is_file() {
        std::fs::copy(tok_src, &tok_dst).ok()?;
    }
    if let Some(cfg) = cfg_src {
        let cfg_dst = cache_dir.join("config.json");
        if !cfg_dst.is_file() {
            let _ = std::fs::copy(cfg, &cfg_dst);
        }
    }
    Some((model_dst, tok_dst))
}

fn find_model_and_tokenizer(dir: &Path) -> Option<(PathBuf, PathBuf)> {
    let tok = dir.join("tokenizer.json");
    if !tok.is_file() {
        return None;
    }
    for name in [
        "model_fp16.onnx",
        "model.onnx",
        "model_quantized.onnx",
        "model_int8.onnx",
    ] {
        let m = dir.join(name);
        if m.is_file() {
            return Some((m, tok));
        }
    }
    None
}

impl Reranker for NeuralReranker {
    fn rerank(&mut self, query: &str, documents: &[String]) -> Result<Vec<(usize, f32)>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }

        let mut results = Vec::with_capacity(documents.len());
        for (chunk_idx, batch_docs) in documents.chunks(RERANK_BATCH_SIZE).enumerate() {
            let base_idx = chunk_idx * RERANK_BATCH_SIZE;
            let logits = self.score_batch(query, batch_docs)?;
            for (offset, logit) in logits.into_iter().enumerate() {
                results.push((base_idx + offset, logit));
            }
        }

        results.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        Ok(results)
    }
}

/// Reranker determinístico por sobreposição lexical para testes offline (sem download de modelo).
#[derive(Debug, Default)]
pub struct MockReranker;

impl Reranker for MockReranker {
    fn rerank(&mut self, query: &str, documents: &[String]) -> Result<Vec<(usize, f32)>> {
        let q_tokens: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|t| t.len() >= 2)
            .map(|t| t.to_ascii_lowercase())
            .collect();

        let mut scored: Vec<(usize, f32)> = documents
            .iter()
            .enumerate()
            .map(|(idx, doc)| {
                let lower = doc.to_ascii_lowercase();
                let hits = q_tokens
                    .iter()
                    .filter(|t| lower.contains(t.as_str()))
                    .count() as f32;
                let denom = (q_tokens.len().max(1)) as f32;
                let logit = (hits / denom) * 4.0 - 2.5;
                (idx, logit)
            })
            .collect();

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        Ok(scored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contrastive_calibration_separates_hits_from_noise() {
        let rerank = vec![(0, 0.25), (1, -0.218), (2, -1.769), (3, -2.9)];
        let rrf = vec![0.09, 0.06, 0.03, 0.02];
        let calibrated = fuse_and_calibrate_rerank(&rerank, &rrf);

        assert_eq!(calibrated.len(), 4);
        assert_eq!(calibrated[0].0, 0);
        assert!(
            calibrated[0].2 > 80.0,
            "Top hit deveria ser >80%, veio {}",
            calibrated[0].2
        );
        assert!(
            calibrated[1].2 > 75.0,
            "Positivo mediano jina-v2 (-0.218) deveria ficar ~80%, veio {}",
            calibrated[1].2
        );
        assert!(
            calibrated[2].2 < 30.0,
            "Negativo mediano jina-v2 (-1.769) deveria ficar ~23%, veio {}",
            calibrated[2].2
        );
        assert!(
            calibrated[3].2 < 10.0,
            "Ruído forte deveria ficar <10%, veio {}",
            calibrated[3].2
        );
        for w in calibrated.windows(2) {
            assert!(w[0].2 >= w[1].2);
        }
    }

    #[test]
    fn calibrate_match_pct_matches_jina_fp16_formula() {
        // logit = -0.218 => sigmoid(1.677 * -0.218 + 1.766) * 100 ≈ 80.22%
        let pos = calibrate_match_pct(-0.218);
        assert!((pos - 80.22).abs() < 0.2, "pos={pos}");
        // logit = -1.769 => sigmoid(1.677 * -1.769 + 1.766) * 100 ≈ 23.14%
        let neg = calibrate_match_pct(-1.769);
        assert!((neg - 23.14).abs() < 0.2, "neg={neg}");
    }

    #[test]
    fn sort_is_total_order_even_on_clustered_and_saturated_logits() {
        // Garante que logits muito próximos ou saturados nunca quebrem a transitividade do sort
        let mut rerank = Vec::new();
        let mut rrf = Vec::new();
        for i in 0..40 {
            let logit = 2.5 + ((i % 7) as f32) * 1e-5;
            rerank.push((i, logit));
            rrf.push(0.03 - (i as f32) * 0.0001);
        }
        let res = fuse_and_calibrate_rerank(&rerank, &rrf);
        assert_eq!(res.len(), 40);
    }
}
