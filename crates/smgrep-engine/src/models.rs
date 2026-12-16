//! Catálogo curado de modelos de embedding suportados (GGUF via llama-server, ONNX local e FastEmbed).

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub const DEFAULT_MODEL_ID: &str = "qwen3-emb-0.6b-gguf";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelProvider {
    /// Provider GGUF via processo filho `llama-server` (`--embedding --pooling last`).
    LlamaServerGguf,
    /// Provider ONNX direto (`ort` + `tokenizers`) para `mixedbread-ai/mxbai-embed-xsmall-v1`.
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
        description: "Preset leve alternativo para CPU-only (22.7M params, 384d, 4k contexto)",
    },
    ModelSpec {
        id: "bge-small",
        hf_repo: "BAAI/bge-small-en-v1.5",
        provider: ModelProvider::FastEmbed,
        dimensions: 384,
        max_tokens: 512,
        query_prefix: "Represent this sentence for searching relevant passages: ",
        doc_prefix: "",
        description: "BGE Small EN v1.5 (384d, rápido e equilibrado)",
    },
    ModelSpec {
        id: "nomic-v1.5",
        hf_repo: "nomic-ai/nomic-embed-text-v1.5",
        provider: ModelProvider::FastEmbed,
        dimensions: 768,
        max_tokens: 8192,
        query_prefix: "search_query: ",
        doc_prefix: "search_document: ",
        description: "Nomic Embed Text v1.5 (768d, janela longa 8k para docs e código)",
    },
    ModelSpec {
        id: "jina-code",
        hf_repo: "jinaai/jina-embeddings-v2-base-code",
        provider: ModelProvider::FastEmbed,
        dimensions: 768,
        max_tokens: 8192,
        query_prefix: "",
        doc_prefix: "",
        description: "Jina Embeddings v2 Base Code (768d, especializado em código-fonte)",
    },
    // Modelos adicionais ONNX / FastEmbed
    ModelSpec {
        id: "bge-small-q",
        hf_repo: "BAAI/bge-small-en-v1.5",
        provider: ModelProvider::FastEmbed,
        dimensions: 384,
        max_tokens: 512,
        query_prefix: "Represent this sentence for searching relevant passages: ",
        doc_prefix: "",
        description: "BGE Small EN v1.5 quantizado (384d, menor latência em CPU)",
    },
    ModelSpec {
        id: "minilm",
        hf_repo: "sentence-transformers/all-MiniLM-L6-v2",
        provider: ModelProvider::FastEmbed,
        dimensions: 384,
        max_tokens: 256,
        query_prefix: "",
        doc_prefix: "",
        description: "All-MiniLM-L6-v2 (384d, ultraleve)",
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
        "Modelo desconhecido: '{id}'. Modelos disponíveis: {}",
        available.join(", ")
    )
}
