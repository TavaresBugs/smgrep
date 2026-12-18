//! Deterministic offline FNV-1a hash embedder used by unit and integration tests.

use super::{AudioEmbedRequest, Embedder, VisualEmbedRequest};
use anyhow::Result;

/// Lightweight deterministic embedder (bag-of-tokens hashing) for 100% offline tests.
pub struct MockEmbedder {
    model: String,
    dims: usize,
}

impl MockEmbedder {
    pub fn new(model: impl Into<String>, dims: usize) -> Self {
        Self {
            model: model.into(),
            dims,
        }
    }

    fn hash_embed(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dims];
        for token in text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| t.len() >= 2)
        {
            let lower = token.to_ascii_lowercase();
            let mut h: u64 = 14695981039346656037;
            for b in lower.as_bytes() {
                h ^= u64::from(*b);
                h = h.wrapping_mul(1099511628211);
            }
            let bucket = (h as usize) % self.dims;
            vec[bucket] += 1.0;
        }
        let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut vec {
                *v /= norm;
            }
        } else if !vec.is_empty() {
            vec[0] = 1.0;
        }
        vec
    }
}

impl Embedder for MockEmbedder {
    fn model_id(&self) -> &str {
        &self.model
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn embed_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.hash_embed(t)).collect())
    }

    fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        Ok(self.hash_embed(query))
    }

    fn supports_visual(&self) -> bool {
        true
    }

    fn embed_visual_items(&mut self, items: &[VisualEmbedRequest]) -> Result<Vec<Vec<f32>>> {
        Ok(items
            .iter()
            .map(|item| self.hash_embed(&item.descriptor))
            .collect())
    }

    fn supports_audio(&self) -> bool {
        true
    }

    fn embed_audio_items(&mut self, items: &[AudioEmbedRequest]) -> Result<Vec<Vec<f32>>> {
        Ok(items
            .iter()
            .map(|item| self.hash_embed(&item.descriptor))
            .collect())
    }
}
