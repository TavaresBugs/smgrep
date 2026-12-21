//! Local FastEmbed ONNX provider (`FastEmbedProvider`).

use super::Embedder;
use crate::models::ModelSpec;
use anyhow::{anyhow, Context, Result};
use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};

/// Provider via `fastembed::TextEmbedding` for `bge-small`, `nomic-v1.5`, `jina-code`, etc.
pub struct FastEmbedProvider {
    inner: TextEmbedding,
    spec: &'static ModelSpec,
}

impl FastEmbedProvider {
    pub fn new(spec: &'static ModelSpec) -> Result<Self> {
        let model_enum = match spec.id {
            "bge-small" => EmbeddingModel::BGESmallENV15,
            "bge-small-q" => EmbeddingModel::BGESmallENV15Q,
            "nomic-v1.5" => EmbeddingModel::NomicEmbedTextV15,
            "jina-code" => EmbeddingModel::JinaEmbeddingsV2BaseCode,
            "minilm" => EmbeddingModel::AllMiniLML6V2,
            other => anyhow::bail!("Unmapped FastEmbed model: {other}"),
        };

        let opts = InitOptions::new(model_enum).with_show_download_progress(false);
        let inner = TextEmbedding::try_new(opts)
            .with_context(|| format!("Failed to initialize FastEmbed model '{}'", spec.id))?;

        Ok(Self { inner, spec })
    }
}

impl Embedder for FastEmbedProvider {
    fn model_id(&self) -> &str {
        self.spec.id
    }

    fn dimensions(&self) -> usize {
        self.spec.dimensions
    }

    fn embed_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let prepared: Vec<String> = if self.spec.doc_prefix.is_empty() {
            texts.to_vec()
        } else {
            texts
                .iter()
                .map(|t| format!("{}{t}", self.spec.doc_prefix))
                .collect()
        };
        let batch_size = if self.spec.dimensions >= 768 { 8 } else { 16 };
        self.inner.embed(prepared, Some(batch_size))
    }

    fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        let text = format!("{}{query}", self.spec.query_prefix);
        let mut res = self.inner.embed(vec![text], None)?;
        res.pop()
            .ok_or_else(|| anyhow!("FastEmbed returned no vector for query"))
    }
}
