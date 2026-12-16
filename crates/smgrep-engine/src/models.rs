//! Curated catalog of supported embedding models (GGUF via llama-server, local ONNX, and FastEmbed).

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
pub const DEFAULT_MODEL_ID: &str = "qwen3-emb-0.6b-gguf";
#[cfg(not(feature = "cuda"))]
pub const DEFAULT_MODEL_ID: &str = "mxbai-xsmall";

pub const NEMOTRON_35_EMBED_DEFAULT_ID: &str = "nemotron-3.5-embed-q6-1024";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlamaGgufConfig {
    pub cache_dir: &'static str,
    pub gguf_filename: &'static str,
    pub tokenizer_repo: &'static str,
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
        "qwen3-emb-0.6b-gguf" => Some(LlamaGgufConfig {
            cache_dir: "qwen3_embedding_0.6b_gguf",
            gguf_filename: "Qwen3-Embedding-0.6B-Q8_0.gguf",
            tokenizer_repo: "Qwen/Qwen3-Embedding-0.6B",
            expected_sha256: Some(
                "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
            ),
            pooling: "last",
            flash_attn: None,
            ubatch_size: 512,
            ctx_size: 2048,
            parallel_slots: 1,
            batch_token_budget: 1800,
            max_batch_size: 16,
        }),
        "nemotron-3.5-embed-q8-2048"
        | "nemotron-3.5-embed-q8-1024"
        | "nemotron-3.5-embed-q8-512" => Some(LlamaGgufConfig {
            cache_dir: "nemotron_3_5_exp/embed",
            gguf_filename: "Nemotron-3.5-Embed-1B-Q8_0.gguf",
            tokenizer_repo: "nvidia/Nemotron-3.5-Embed-1B-BF16",
            expected_sha256: None,
            pooling: "mean",
            flash_attn: Some("on"),
            ubatch_size: 2048,
            ctx_size: 4096,
            parallel_slots: 4,
            batch_token_budget: 4096,
            max_batch_size: 32,
        }),
        "nemotron-3.5-embed-q6-1024" | "nemotron-3.5-embed-q6-512" => Some(LlamaGgufConfig {
            cache_dir: "nemotron_3_5_exp/embed",
            gguf_filename: "Nemotron-3.5-Embed-1B-Q6_K.gguf",
            tokenizer_repo: "nvidia/Nemotron-3.5-Embed-1B-BF16",
            expected_sha256: None,
            pooling: "mean",
            flash_attn: Some("on"),
            ubatch_size: 2048,
            ctx_size: 4096,
            parallel_slots: 4,
            batch_token_budget: 4096,
            max_batch_size: 32,
        }),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelProvider {
    /// GGUF provider via managed `llama-server` child process (`--embedding --pooling last`).
    LlamaServerGguf,
    /// Direct ONNX provider (`ort` + `tokenizers`) for `mixedbread-ai/mxbai-embed-xsmall-v1`.
    MixedbreadOnnx,
    /// Provider via `fastembed::TextEmbedding`.
    FastEmbed,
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
        id: "qwen3-emb-0.6b-gguf",
        hf_repo: "Qwen/Qwen3-Embedding-0.6B-GGUF",
        provider: ModelProvider::LlamaServerGguf,
        dimensions: 1024,
        max_tokens: 512,
        query_prefix: "Instruct: Given a code search query, retrieve relevant source code snippets\nQuery: ",
        doc_prefix: "",
        description: "Default GPU preset: Qwen3-Embedding-0.6B Q8_0 GGUF (1024d, multilingual PT/EN via llama-server)",
    },
    ModelSpec {
        id: "mxbai-xsmall",
        hf_repo: "mixedbread-ai/mxbai-embed-xsmall-v1",
        provider: ModelProvider::MixedbreadOnnx,
        dimensions: 384,
        max_tokens: 4096,
        query_prefix: "Represent this sentence for searching relevant passages: ",
        doc_prefix: "",
        description: "Portable CPU preset (22.7M params, 384d, 4k context)",
    },
    ModelSpec {
        id: "bge-small",
        hf_repo: "BAAI/bge-small-en-v1.5",
        provider: ModelProvider::FastEmbed,
        dimensions: 384,
        max_tokens: 512,
        query_prefix: "Represent this sentence for searching relevant passages: ",
        doc_prefix: "",
        description: "BGE Small EN v1.5 (384d, fast and balanced)",
    },
    ModelSpec {
        id: "nomic-v1.5",
        hf_repo: "nomic-ai/nomic-embed-text-v1.5",
        provider: ModelProvider::FastEmbed,
        dimensions: 768,
        max_tokens: 8192,
        query_prefix: "search_query: ",
        doc_prefix: "search_document: ",
        description: "Nomic Embed Text v1.5 (768d, long 8k context for docs and code)",
    },
    ModelSpec {
        id: "jina-code",
        hf_repo: "jinaai/jina-embeddings-v2-base-code",
        provider: ModelProvider::FastEmbed,
        dimensions: 768,
        max_tokens: 8192,
        query_prefix: "",
        doc_prefix: "",
        description: "Jina Embeddings v2 Base Code (768d, code-specialized)",
    },
    // Additional ONNX / FastEmbed models
    ModelSpec {
        id: "bge-small-q",
        hf_repo: "BAAI/bge-small-en-v1.5",
        provider: ModelProvider::FastEmbed,
        dimensions: 384,
        max_tokens: 512,
        query_prefix: "Represent this sentence for searching relevant passages: ",
        doc_prefix: "",
        description: "Quantized BGE Small EN v1.5 (384d, lower CPU latency)",
    },
    ModelSpec {
        id: "minilm",
        hf_repo: "sentence-transformers/all-MiniLM-L6-v2",
        provider: ModelProvider::FastEmbed,
        dimensions: 384,
        max_tokens: 256,
        query_prefix: "",
        doc_prefix: "",
        description: "All-MiniLM-L6-v2 (384d, ultra-lightweight)",
    },
    // Experimental NVIDIA Nemotron-3.5-Embed-1B presets (behind `--profile nemotron-3.5` or explicit `--model`)
    ModelSpec {
        id: "nemotron-3.5-embed-q8-2048",
        hf_repo: "maternion/Nemotron-3.5-Embed-1B-GGUF",
        provider: ModelProvider::LlamaServerGguf,
        dimensions: 2048,
        max_tokens: 512,
        query_prefix: "query: ",
        doc_prefix: "passage: ",
        description: "Experimental Nemotron-3.5-Embed-1B Q8_0 GGUF (2048d full, mean pooling via llama-server)",
    },
    ModelSpec {
        id: "nemotron-3.5-embed-q8-1024",
        hf_repo: "maternion/Nemotron-3.5-Embed-1B-GGUF",
        provider: ModelProvider::LlamaServerGguf,
        dimensions: 1024,
        max_tokens: 512,
        query_prefix: "query: ",
        doc_prefix: "passage: ",
        description: "Experimental Nemotron-3.5-Embed-1B Q8_0 GGUF (1024d Matryoshka + L2 renorm)",
    },
    ModelSpec {
        id: "nemotron-3.5-embed-q8-512",
        hf_repo: "maternion/Nemotron-3.5-Embed-1B-GGUF",
        provider: ModelProvider::LlamaServerGguf,
        dimensions: 512,
        max_tokens: 512,
        query_prefix: "query: ",
        doc_prefix: "passage: ",
        description: "Experimental Nemotron-3.5-Embed-1B Q8_0 GGUF (512d Matryoshka + L2 renorm)",
    },
    ModelSpec {
        id: "nemotron-3.5-embed-q6-1024",
        hf_repo: "maternion/Nemotron-3.5-Embed-1B-GGUF",
        provider: ModelProvider::LlamaServerGguf,
        dimensions: 1024,
        max_tokens: 512,
        query_prefix: "query: ",
        doc_prefix: "passage: ",
        description: "Experimental Nemotron-3.5-Embed-1B Q6_K GGUF (1024d Matryoshka + L2 renorm)",
    },
    ModelSpec {
        id: "nemotron-3.5-embed-q6-512",
        hf_repo: "maternion/Nemotron-3.5-Embed-1B-GGUF",
        provider: ModelProvider::LlamaServerGguf,
        dimensions: 512,
        max_tokens: 512,
        query_prefix: "query: ",
        doc_prefix: "passage: ",
        description: "Experimental Nemotron-3.5-Embed-1B Q6_K GGUF (512d Matryoshka + L2 renorm)",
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
        "Unknown model: '{id}'. Available models: {}",
        available.join(", ")
    )
}
