//! Curated catalog of supported EmbeddingGemma 2 GGUF presets via `llama-server`.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub const DEFAULT_MODEL_ID: &str = "embeddinggemma-2-q8-768";

pub const GEMMA2_CACHE_DIR: &str = "embeddinggemma_2_gguf";
pub const GEMMA2_STAGING_CACHE_DIR: &str = "gemma2_exp";
pub const GEMMA2_GGUF_REPO: &str = "unsloth/embeddinggemma-2-GGUF";
pub const GEMMA2_GGUF_REVISION: &str = "031f0d4b35536f69ab3509d4893c923264fcf253";
pub const GEMMA2_Q8_0_FILENAME: &str = "embeddinggemma-2-Q8_0.gguf";
pub const GEMMA2_Q8_0_SHA256: &str =
    "6f1bd4ac6c5df7444f9cca7ca36cafe6cfa34cd6f49fefb1e0b4be8143aed8bc";
pub const GEMMA2_Q8_0_URL: &str =
    "https://huggingface.co/unsloth/embeddinggemma-2-GGUF/resolve/031f0d4b35536f69ab3509d4893c923264fcf253/embeddinggemma-2-Q8_0.gguf";
pub const GEMMA2_MMPROJ_FILENAME: &str = "mmproj-BF16.gguf";
pub const GEMMA2_MMPROJ_SHA256: &str =
    "995aaa56e88b9b631f651861d659b728a625ccc02a238be37cff56cf11dc0032";
pub const GEMMA2_MMPROJ_URL: &str =
    "https://huggingface.co/unsloth/embeddinggemma-2-GGUF/resolve/031f0d4b35536f69ab3509d4893c923264fcf253/mmproj-BF16.gguf";

pub const GEMMA2_TOKENIZER_REPO: &str = "google/embeddinggemma-2";
pub const GEMMA2_TOKENIZER_REVISION: &str = "f9972ac22e696a105c482202646979e33e4b5a1e";
pub const GEMMA2_TOKENIZER_SHA256: &str =
    "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4";
pub const GEMMA2_TOKENIZER_URL: &str =
    "https://huggingface.co/google/embeddinggemma-2/resolve/f9972ac22e696a105c482202646979e33e4b5a1e/tokenizer.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlamaGgufConfig {
    pub cache_dir: &'static str,
    pub gguf_filename: &'static str,
    pub gguf_revision: Option<&'static str>,
    pub gguf_pinned_url: Option<&'static str>,
    pub tokenizer_repo: &'static str,
    pub tokenizer_revision: Option<&'static str>,
    pub tokenizer_pinned_url: Option<&'static str>,
    pub tokenizer_sha256: Option<&'static str>,
    pub expected_sha256: Option<&'static str>,
    pub pooling: &'static str,
    pub flash_attn: Option<&'static str>,
    pub ubatch_size: usize,
    pub ctx_size: usize,
    pub parallel_slots: usize,
    pub batch_token_budget: usize,
    pub max_batch_size: usize,
}

pub fn llama_gguf_config(model_id: &str) -> Option<LlamaGgufConfig> {
    match model_id {
        "embeddinggemma-2-q8-768" | "embeddinggemma-2-q8-512" | "embeddinggemma-2-q8-256" => {
            Some(LlamaGgufConfig {
                cache_dir: GEMMA2_CACHE_DIR,
                gguf_filename: GEMMA2_Q8_0_FILENAME,
                gguf_revision: Some(GEMMA2_GGUF_REVISION),
                gguf_pinned_url: Some(GEMMA2_Q8_0_URL),
                tokenizer_repo: GEMMA2_TOKENIZER_REPO,
                tokenizer_revision: Some(GEMMA2_TOKENIZER_REVISION),
                tokenizer_pinned_url: Some(GEMMA2_TOKENIZER_URL),
                tokenizer_sha256: Some(GEMMA2_TOKENIZER_SHA256),
                expected_sha256: Some(GEMMA2_Q8_0_SHA256),
                pooling: "mean",
                flash_attn: Some("on"),
                ubatch_size: 2048,
                ctx_size: 8192,
                parallel_slots: 4,
                batch_token_budget: 4096,
                max_batch_size: 32,
            })
        }
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelProvider {
    /// GGUF provider via managed `llama-server` child process (`--embedding`).
    LlamaServerGguf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: &'static str,
    pub hf_repo: &'static str,
    pub provider: ModelProvider,
    pub dimensions: usize,
    pub max_tokens: usize,
    pub query_prefix: &'static str,
    pub doc_prefix: &'static str,
    pub description: &'static str,
}

pub const MODEL_CATALOG: &[ModelSpec] = &[
    ModelSpec {
        id: "embeddinggemma-2-q8-768",
        hf_repo: GEMMA2_GGUF_REPO,
        provider: ModelProvider::LlamaServerGguf,
        dimensions: 768,
        max_tokens: 2048,
        query_prefix: "task: code retrieval | query: ",
        doc_prefix: "title: none | text: ",
        description: "Default preset: EmbeddingGemma 2 Q8_0 GGUF (768d, 2048t / 8k ctx, mean pooling, Apache-2.0)",
    },
    ModelSpec {
        id: "embeddinggemma-2-q8-512",
        hf_repo: GEMMA2_GGUF_REPO,
        provider: ModelProvider::LlamaServerGguf,
        dimensions: 512,
        max_tokens: 2048,
        query_prefix: "task: code retrieval | query: ",
        doc_prefix: "title: none | text: ",
        description: "Compact GPU preset: EmbeddingGemma 2 Q8_0 GGUF (512d MRL + L2 renorm, Apache-2.0)",
    },
    ModelSpec {
        id: "embeddinggemma-2-q8-256",
        hf_repo: GEMMA2_GGUF_REPO,
        provider: ModelProvider::LlamaServerGguf,
        dimensions: 256,
        max_tokens: 2048,
        query_prefix: "task: code retrieval | query: ",
        doc_prefix: "title: none | text: ",
        description: "Ultra-compact GPU preset: EmbeddingGemma 2 Q8_0 GGUF (256d MRL + L2 renorm, -56% index disk, Apache-2.0)",
    },
];

pub fn resolve_model_spec(id: &str) -> Result<&'static ModelSpec> {
    let key = id.trim().to_ascii_lowercase();
    if let Some(spec) = MODEL_CATALOG
        .iter()
        .find(|m| m.id == key || m.hf_repo.eq_ignore_ascii_case(&key))
    {
        return Ok(spec);
    }
    let available: Vec<&str> = MODEL_CATALOG.iter().map(|m| m.id).collect();
    bail!(
        "Unknown model: '{id}'. Available models: {}. If your index was built with '{id}' (e.g. before v2.0.0), run `smgrep index --switch-model` to rebuild it with '{DEFAULT_MODEL_ID}'.",
        available.join(", ")
    )
}
