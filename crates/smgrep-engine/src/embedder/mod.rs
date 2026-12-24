//! Local embedding providers:
//! - `LlamaServerEmbedder` (`embeddinggemma-2-q8-768`, `nemotron-3.5-embed-q6-1024`, `qwen3-emb-0.6b-gguf`)
//! - `FastEmbedProvider` (`bge-small`, `nomic-v1.5`, `jina-code`, `minilm`, `bge-small-q`)
//! - `MockEmbedder` deterministic hasher for offline tests

mod llama_server;
mod mock;
mod onnx;
#[cfg(test)]
mod tests;

pub use llama_server::{
    check_llama_server_capabilities, floor_char_boundary_utf8, inspect_mmproj_status_for_model,
    inspect_nemotron_mmproj_status, llama_server_embed_args, llama_server_embed_args_for,
    parse_llama_server_capabilities, resolve_gemma2_mmproj_path, resolve_llama_server_embed_bin,
    resolve_nemotron_mmproj_path, LlamaServerCapabilities, LlamaServerEmbedder, MmprojCacheStatus,
    QWEN3_GGUF_SHA256,
};
pub(crate) use llama_server::{http_request_json, read_stderr_tail};
pub use mock::MockEmbedder;
pub use onnx::FastEmbedProvider;

use crate::models::{resolve_model_spec, ModelProvider};
use anyhow::{bail, Result};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Input item for multimodal visual embedding (`image/png` data URL + deterministic offline descriptor).
#[derive(Debug, Clone)]
pub struct VisualEmbedRequest {
    pub descriptor: String,
    pub data_url: String,
}

/// Input item for multimodal audio embedding (`16 kHz` mono WAV base64 + deterministic offline descriptor).
#[derive(Debug, Clone)]
pub struct AudioEmbedRequest {
    pub descriptor: String,
    pub wav_base64: String,
}

/// Unified embedding interface (allows deterministic mock injection in tests).
pub trait Embedder: Send + Sync {
    fn model_id(&self) -> &str;
    fn dimensions(&self) -> usize;
    fn embed_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    fn embed_query(&mut self, query: &str) -> Result<Vec<f32>>;

    /// Whether this embedder supports indexing visual items (`image` / `pdf` pages).
    fn supports_visual(&self) -> bool {
        false
    }

    /// Embeds visual items (`data:image/png;base64,...`) into the same vector space (`dimensions()`).
    fn embed_visual_items(&mut self, _items: &[VisualEmbedRequest]) -> Result<Vec<Vec<f32>>> {
        bail!(
            "Visual indexing is not supported by embedding model '{}'",
            self.model_id()
        )
    }

    /// Whether this embedder supports indexing audio clips (`audio:clip` 16 kHz mono WAV).
    fn supports_audio(&self) -> bool {
        false
    }

    /// Embeds base64-encoded 16 kHz mono WAV clips into the same vector space (`dimensions()`).
    fn embed_audio_items(&mut self, _items: &[AudioEmbedRequest]) -> Result<Vec<Vec<f32>>> {
        bail!(
            "Audio indexing is not supported by embedding model '{}'",
            self.model_id()
        )
    }
}

/// Zero-cost stub embedder used in `--lex` (BM25-only) search mode to avoid
/// initializing `llama-server` or ONNX models on lexical-only queries.
pub struct LexOnlyEmbedder {
    model_id: String,
    dimensions: usize,
}

impl LexOnlyEmbedder {
    pub fn new(model_id: impl Into<String>, dimensions: usize) -> Self {
        Self {
            model_id: model_id.into(),
            dimensions,
        }
    }
}

impl Embedder for LexOnlyEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn embed_documents(&mut self, _texts: &[String]) -> Result<Vec<Vec<f32>>> {
        bail!("LexOnlyEmbedder cannot embed documents")
    }

    fn embed_query(&mut self, _query: &str) -> Result<Vec<f32>> {
        bail!("LexOnlyEmbedder cannot embed queries")
    }
}

/// Builds the real embedder for the requested preset/model id.
pub fn create_embedder(model_id: &str) -> Result<Box<dyn Embedder>> {
    let spec = resolve_model_spec(model_id)?;
    match spec.provider {
        ModelProvider::LlamaServerGguf => Ok(Box::new(LlamaServerEmbedder::new(spec)?)),
        ModelProvider::FastEmbed => Ok(Box::new(FastEmbedProvider::new(spec)?)),
    }
}

pub(super) fn l2_normalize(slice: &[f32], target_dim: usize) -> Result<Vec<f32>> {
    if target_dim == 0 {
        bail!("Embedding target dimension must be greater than 0");
    }
    if slice.len() < target_dim {
        bail!(
            "Embedding dimension mismatch: expected at least {target_dim} dims, got {}",
            slice.len()
        );
    }
    let truncated = &slice[..target_dim];
    if truncated.iter().any(|v| !v.is_finite()) {
        bail!("Embedding vector contains non-finite value (NaN or infinity)");
    }
    let norm = truncated.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        bail!("Embedding vector has invalid zero or non-finite L2 norm ({norm})");
    }
    Ok(truncated.iter().map(|v| v / norm).collect())
}

/// Resolves the user home directory cross-platform (`HOME`, falling back to `USERPROFILE` on Windows).
pub fn resolve_user_home_dir() -> Option<PathBuf> {
    for var in ["HOME", "USERPROFILE"] {
        if let Some(val) = std::env::var_os(var) {
            let trimmed = val.to_string_lossy().trim().to_string();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

/// Base cache directory for SMGrep (`<home>/.cache/smgrep`), using `HOME` or `USERPROFILE`.
pub fn smgrep_cache_root() -> Option<PathBuf> {
    resolve_user_home_dir().map(|home| home.join(".cache").join("smgrep"))
}

pub fn file_sha256_hex(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}
