//! Curated catalog of supported embedding models (GGUF via llama-server, local ONNX, and FastEmbed).

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
pub const DEFAULT_MODEL_ID: &str = "qwen3-emb-0.6b-gguf";
#[cfg(not(feature = "cuda"))]
pub const DEFAULT_MODEL_ID: &str = "mxbai-xsmall";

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
