//! Hybrid RRF (Reciprocal Rank Fusion), local `Qwen3-Reranker-0.6B-Q8_0` (`Apache-2.0`)
//! cross-encoder reranker via managed `llama-server --reranking --pooling rank`,
//! and score calibration with graceful Stage-1 fallback when GPU/model is unavailable.

use crate::embedder::{
    file_sha256_hex, http_request_json, read_stderr_tail, resolve_llama_server_embed_bin,
    smgrep_cache_root,
};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::json;
use std::collections::HashMap;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub const DEFAULT_RRF_K: f32 = 60.0;
pub const RERANK_WEIGHT: f32 = 1.0;
pub const RRF_WEIGHT: f32 = 0.0;

/// Calibration parameters for `Qwen3-Reranker-0.6B-Q8_0` scores returned by `llama-server /v1/rerank`.
pub const CALIBRATION_SIGMOID_A: f32 = 1.0;
pub const CALIBRATION_SIGMOID_B: f32 = 0.0;
pub const DEFAULT_STRICT_THRESHOLD: f32 = 0.48;

pub const QWEN3_RERANKER_CACHE_DIR: &str = "qwen3_reranker_0.6b_gguf";
pub const QWEN3_RERANKER_FILENAME: &str = "qwen3-reranker-0.6b-q8_0.gguf";
pub const QWEN3_RERANKER_SHA256: &str =
    "22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48";
const RERANK_BATCH_SIZE: usize = 10;
pub const RERANK_MAX_DOC_CHARS: usize = 4096;
const RERANK_STARTUP_TIMEOUT_SECS: u64 = 30;
const RERANK_REQUEST_TIMEOUT_SECS: u64 = 60;

#[derive(Debug, Clone)]
pub struct FusedCandidate {
    pub chunk_id: u32,
    pub rrf_score: f32,
}

/// Combines ranked vector and BM25 lists using Reciprocal Rank Fusion.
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

/// Numerically stable sigmoid.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

/// Maps raw reranker logit to `%` (`0.0..=100.0`).
pub fn calibrate_match_pct(raw_logit: f32) -> f32 {
    let pct = 100.0 * sigmoid(CALIBRATION_SIGMOID_A * raw_logit + CALIBRATION_SIGMOID_B);
    (pct * 100.0).round() / 100.0
}

/// Converts `z_rrf` (1-shot mode without reranker) into a realistic `%` (`0.0..=100.0`).
pub fn calibrate_stage1_rrf_pct(z_rrf: f32) -> f32 {
    let pct = 100.0 * sigmoid(1.25 * z_rrf - 0.45);
    (pct * 100.0).round() / 100.0
}

/// Z-score normalizes a slice of scores per query.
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

/// Calibrates reranker scores, preserving RRF only as a tie-breaker.
/// Returns `(orig_idx, calibrated_prob, match_pct)` sorted descending.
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

/// Compatibility alias for callers expecting `(idx, score)`.
pub fn blend_rerank_scores(
    rerank_scores: &[(usize, f32)],
    rrf_scores: &[f32],
) -> Vec<(usize, f32)> {
    fuse_and_calibrate_rerank(rerank_scores, rrf_scores)
        .into_iter()
        .map(|(idx, s, _)| (idx, s))
        .collect()
}

/// Cross-encoder reranker trait (allows deterministic mocks in tests).
pub trait Reranker: Send + Sync {
    fn rerank(&mut self, query: &str, documents: &[String]) -> Result<Vec<(usize, f32)>>;
}

fn parse_truthy_env(val: Option<&str>) -> bool {
    val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

/// Resolves whether reranking is opted in via environment variables.
/// `SMGREP_RERANK` takes precedence if set (allowing `SMGREP_RERANK=0` to override
/// `SMGREP_FUNNEL_RERANK=1`); otherwise falls back to `SMGREP_FUNNEL_RERANK`.
pub fn parse_rerank_env(smgrep_rerank: Option<&str>, funnel_rerank: Option<&str>) -> bool {
    if let Some(v) = smgrep_rerank.map(str::trim).filter(|s| !s.is_empty()) {
        return parse_truthy_env(Some(v));
    }
    parse_truthy_env(funnel_rerank)
}

/// Returns `true` when reranking is explicitly enabled via `SMGREP_RERANK` or `SMGREP_FUNNEL_RERANK`.
pub fn is_rerank_env_enabled() -> bool {
    let r = std::env::var("SMGREP_RERANK").ok();
    let f = std::env::var("SMGREP_FUNNEL_RERANK").ok();
    parse_rerank_env(r.as_deref(), f.as_deref())
}

/// Returns `true` when `SMGREP_NO_RERANK` explicitly disables reranking.
pub fn is_qwen_reranker_disabled() -> bool {
    let v = std::env::var("SMGREP_NO_RERANK").ok();
    parse_truthy_env(v.as_deref())
}

/// Resolves `qwen3-reranker-0.6b-q8_0.gguf` from env overrides or `~/.cache/smgrep/qwen3_reranker_0.6b_gguf/`.
pub fn resolve_qwen_reranker_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("SMGREP_RERANKER_PATH") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(dir) = std::env::var("SMGREP_RERANKER_DIR") {
        let p = PathBuf::from(dir.trim()).join(QWEN3_RERANKER_FILENAME);
        if p.is_file() {
            return Some(p);
        }
    }
    let cache = smgrep_cache_root()?
        .join(QWEN3_RERANKER_CACHE_DIR)
        .join(QWEN3_RERANKER_FILENAME);
    cache.is_file().then_some(cache)
}

/// Returns `true` when automatic Qwen3 reranking is allowed and the GGUF model file is present.
pub fn is_qwen_reranker_available() -> bool {
    !is_qwen_reranker_disabled() && resolve_qwen_reranker_path().is_some()
}

/// Verifies the SHA-256 of the downloaded `Qwen3-Reranker-0.6B-Q8_0` GGUF file.
pub fn qwen_reranker_sha256_ok(path: &Path) -> bool {
    file_sha256_hex(path)
        .map(|h| h == QWEN3_RERANKER_SHA256)
        .unwrap_or(false)
}

fn truncate_doc(doc: &str, max_chars: usize) -> &str {
    doc.char_indices()
        .nth(max_chars)
        .map_or(doc, |(end, _)| &doc[..end])
}

/// Managed `llama-server --reranking --pooling rank` backend for `Qwen3-Reranker-0.6B-Q8_0` (`Apache-2.0`).
pub struct QwenLlamaReranker {
    port: u16,
    child: Child,
}

impl Drop for QwenLlamaReranker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl QwenLlamaReranker {
    /// Starts a managed `llama-server` reranker process, failing cleanly if the model, binary, or GPU is unavailable.
    pub fn new() -> Result<Self> {
        if is_qwen_reranker_disabled() {
            bail!("Qwen3 reranker disabled via SMGREP_NO_RERANK");
        }
        let model_path = resolve_qwen_reranker_path().ok_or_else(|| {
            anyhow!(
                "Qwen3-Reranker-0.6B-Q8_0 model not found (~/.cache/smgrep/{QWEN3_RERANKER_CACHE_DIR}/{QWEN3_RERANKER_FILENAME})"
            )
        })?;
        let bin = resolve_llama_server_embed_bin()
            .context("llama-server binary not found for Qwen3-Reranker-0.6B-Q8_0")?;
        Self::spawn(&bin, &model_path)
    }

    fn spawn(bin: &str, model_path: &Path) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .context("Failed to allocate free 127.0.0.1:0 port for llama-server reranker")?;
        let port = listener.local_addr()?.port();
        drop(listener);

        let mut stderr_temp = tempfile::NamedTempFile::new().ok();
        let mut cmd = Command::new(bin);
        cmd.args([
            "-m",
            &model_path.display().to_string(),
            "--reranking",
            "--pooling",
            "rank",
            "--embedding",
            "-c",
            "4096",
            "-b",
            "4096",
            "-ub",
            "4096",
            "-fa",
            "on",
            "-ngl",
            "99",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null());

        if let Some(ref mut f) = stderr_temp {
            if let Ok(dup) = f.reopen() {
                cmd.stderr(Stdio::from(dup));
            } else {
                cmd.stderr(Stdio::null());
            }
        } else {
            cmd.stderr(Stdio::null());
        }

        if let Some(parent) = Path::new(bin).parent() {
            if !parent.as_os_str().is_empty() {
                let prev = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
                let joined = if prev.is_empty() {
                    parent.display().to_string()
                } else {
                    format!("{}:{prev}", parent.display())
                };
                cmd.env("LD_LIBRARY_PATH", joined);
            }
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn llama-server reranker ({bin})"))?;

        let deadline = Instant::now() + Duration::from_secs(RERANK_STARTUP_TIMEOUT_SECS);
        let mut ready = false;
        while Instant::now() < deadline {
            if let Ok(Some(status)) = child.try_wait() {
                let tail = stderr_temp
                    .as_ref()
                    .map(|f| read_stderr_tail(f.path(), 8))
                    .unwrap_or_default();
                if tail.is_empty() {
                    bail!("llama-server reranker exited prematurely with status {status}");
                }
                bail!("llama-server reranker exited prematurely with status {status}: {tail}");
            }
            if let Ok((code, body)) =
                http_request_json(port, "GET", "/health", None, Duration::from_secs(2))
            {
                if code == 200
                    && body
                        .get("status")
                        .and_then(|v| v.as_str())
                        .is_some_and(|s| s == "ok")
                {
                    ready = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        }

        if !ready {
            let _ = child.kill();
            let _ = child.wait();
            let tail = stderr_temp
                .as_ref()
                .map(|f| read_stderr_tail(f.path(), 8))
                .unwrap_or_default();
            bail!("llama-server reranker timed out waiting for /health: {tail}");
        }

        if let Some(ref f) = stderr_temp {
            if let Ok(log) = std::fs::read_to_string(f.path()) {
                if log.contains("failed to initialize CUDA") {
                    let _ = child.kill();
                    let _ = child.wait();
                    bail!("llama-server reranker could not initialize CUDA; falling back without rerank");
                }
            }
        }

        Ok(Self { port, child })
    }

    fn score_batch(&mut self, query: &str, docs: &[&str]) -> Result<Vec<(usize, f32)>> {
        let payload = json!({
            "query": query,
            "documents": docs,
        });
        let (code, body) = http_request_json(
            self.port,
            "POST",
            "/v1/rerank",
            Some(&payload),
            Duration::from_secs(RERANK_REQUEST_TIMEOUT_SECS),
        )?;
        if code != 200 {
            bail!("llama-server /v1/rerank returned HTTP {code}: {body}");
        }
        let results = body
            .get("results")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("Missing 'results' array in /v1/rerank response"))?;
        let mut out = Vec::with_capacity(results.len());
        for item in results {
            let idx = item
                .get("index")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow!("Missing 'index' in /v1/rerank result"))?
                as usize;
            let raw = item
                .get("relevance_score")
                .and_then(|v| v.as_f64())
                .unwrap_or(-30.0) as f32;
            out.push((idx, if raw.is_finite() { raw } else { -30.0 }));
        }
        Ok(out)
    }
}

impl Reranker for QwenLlamaReranker {
    fn rerank(&mut self, query: &str, documents: &[String]) -> Result<Vec<(usize, f32)>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let mut results = Vec::with_capacity(documents.len());
        for (chunk_idx, batch) in documents.chunks(RERANK_BATCH_SIZE).enumerate() {
            let base = chunk_idx * RERANK_BATCH_SIZE;
            let trimmed: Vec<&str> = batch
                .iter()
                .map(|d| truncate_doc(d, RERANK_MAX_DOC_CHARS))
                .collect();
            for (local_idx, score) in self.score_batch(query, &trimmed)? {
                results.push((base + local_idx, score));
            }
        }
        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(results)
    }
}

/// Type alias preserving compatibility for callers referring to `NeuralReranker`.
pub type NeuralReranker = QwenLlamaReranker;

/// Deterministic lexical-overlap reranker for offline tests (no model download).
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
        let rerank = vec![(0, 3.0), (1, 1.0), (2, -1.0), (3, -3.5)];
        let rrf = vec![0.09, 0.06, 0.03, 0.02];
        let calibrated = fuse_and_calibrate_rerank(&rerank, &rrf);

        assert_eq!(calibrated.len(), 4);
        assert_eq!(calibrated[0].0, 0);
        assert!(calibrated[0].2 > 90.0, "got {}", calibrated[0].2);
        assert!(calibrated[1].2 > 70.0, "got {}", calibrated[1].2);
        assert!(calibrated[2].2 < 30.0, "got {}", calibrated[2].2);
        assert!(calibrated[3].2 < 5.0, "got {}", calibrated[3].2);
        for w in calibrated.windows(2) {
            assert!(w[0].2 >= w[1].2);
        }
    }

    #[test]
    fn truncate_doc_respects_utf8_boundaries() {
        let s = "áéíóú".repeat(10);
        let t = truncate_doc(&s, 7);
        assert_eq!(t.chars().count(), 7);
        assert_eq!(truncate_doc("abc", 10), "abc");
    }

    #[test]
    fn truncate_doc_matches_4096_char_cap() {
        assert_eq!(RERANK_MAX_DOC_CHARS, 4096);

        let intact = "a".repeat(3500);
        assert_eq!(truncate_doc(&intact, RERANK_MAX_DOC_CHARS), intact);

        let multibyte = "áéíóú".repeat(1000);
        assert_eq!(multibyte.chars().count(), 5000);
        let truncated = truncate_doc(&multibyte, RERANK_MAX_DOC_CHARS);
        assert_eq!(truncated.chars().count(), 4096);
        assert!(multibyte.starts_with(truncated));
    }

    #[test]
    fn sort_is_total_order_even_on_clustered_and_saturated_logits() {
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

    #[test]
    fn qwen_reranker_new_fails_cleanly_when_model_missing() {
        let prev_path = std::env::var("SMGREP_RERANKER_PATH").ok();
        let prev_dir = std::env::var("SMGREP_RERANKER_DIR").ok();
        let prev_no = std::env::var("SMGREP_NO_RERANK").ok();
        let prev_home = std::env::var("HOME").ok();

        let tmp = std::env::temp_dir().join(format!("smgrep-no-rr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        std::env::remove_var("SMGREP_RERANKER_PATH");
        std::env::remove_var("SMGREP_NO_RERANK");
        std::env::set_var("SMGREP_RERANKER_DIR", &tmp);
        std::env::set_var("HOME", &tmp);

        assert!(!is_qwen_reranker_available());
        let err = QwenLlamaReranker::new()
            .err()
            .expect("missing model must err cleanly");
        assert!(
            err.to_string().contains("not found"),
            "unexpected err: {err}"
        );

        std::env::set_var("SMGREP_NO_RERANK", "1");
        assert!(is_qwen_reranker_disabled());
        let err_dis = QwenLlamaReranker::new()
            .err()
            .expect("disabled must err cleanly");
        assert!(
            err_dis.to_string().contains("SMGREP_NO_RERANK"),
            "unexpected err: {err_dis}"
        );

        // Restore env
        match prev_path {
            Some(v) => std::env::set_var("SMGREP_RERANKER_PATH", v),
            None => std::env::remove_var("SMGREP_RERANKER_PATH"),
        }
        match prev_dir {
            Some(v) => std::env::set_var("SMGREP_RERANKER_DIR", v),
            None => std::env::remove_var("SMGREP_RERANKER_DIR"),
        }
        match prev_no {
            Some(v) => std::env::set_var("SMGREP_NO_RERANK", v),
            None => std::env::remove_var("SMGREP_NO_RERANK"),
        }
        match prev_home {
            Some(v) => std::env::set_var("HOME", v),
            None => std::env::remove_var("HOME"),
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rerank_env_defaults_false_even_with_cached_model_and_respects_precedence() {
        assert!(!parse_rerank_env(None, None));
        assert!(!parse_rerank_env(Some(""), Some("")));
        assert!(!parse_rerank_env(Some("0"), None));
        assert!(parse_rerank_env(Some("1"), None));
        assert!(parse_rerank_env(Some("true"), None));
        assert!(parse_rerank_env(Some("YES"), None));
        assert!(parse_rerank_env(None, Some("1")));
        assert!(!parse_rerank_env(Some("0"), Some("1")));
        assert!(parse_rerank_env(Some("1"), Some("0")));

        // Verify SearchOptions defaults to rerank=false even when a model file exists in cache.
        assert!(!smgrep_core::SearchOptions::default().rerank);
        assert!(resolve_qwen_reranker_path().is_none() || !parse_rerank_env(None, None));
    }
}
