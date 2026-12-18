//! Local ONNX Runtime embedders (`MixedbreadOnnxEmbedder` and `FastEmbedProvider`).

use super::{l2_normalize, Embedder};
use crate::models::ModelSpec;
use anyhow::{anyhow, Context, Result};
use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};
use hf_hub::api::sync::ApiBuilder;
use hf_hub::{Repo, RepoType};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Value;
use tokenizers::Tokenizer;

const MXBAI_ONNX_FILE: &str = "onnx/model_quantized.onnx";
const MXBAI_TOKENIZER_FILE: &str = "tokenizer.json";

/// Direct ONNX provider for `mixedbread-ai/mxbai-embed-xsmall-v1` (384 dims, 4096 tokens).
/// Uses `.map_err(|e| anyhow!("{e}"))` for clean compatibility with `ort 2.0.0-rc.13` (`!Sync`).
pub struct MixedbreadOnnxEmbedder {
    session: Session,
    tokenizer: Tokenizer,
    spec: &'static ModelSpec,
    requires_token_type_ids: bool,
}

impl MixedbreadOnnxEmbedder {
    pub fn new(spec: &'static ModelSpec) -> Result<Self> {
        let api = ApiBuilder::new()
            .with_progress(false)
            .build()
            .context("Failed to initialize hf-hub client")?;

        let repo = api.repo(Repo::new(spec.hf_repo.to_string(), RepoType::Model));
        let model_path = repo.get(MXBAI_ONNX_FILE).with_context(|| {
            format!("Failed to download {MXBAI_ONNX_FILE} from {}", spec.hf_repo)
        })?;
        let tokenizer_path = repo.get(MXBAI_TOKENIZER_FILE).with_context(|| {
            format!(
                "Failed to download {MXBAI_TOKENIZER_FILE} from {}",
                spec.hf_repo
            )
        })?;

        let session = build_ort_session(&model_path)?;
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow!("Failed to load tokenizer for {}: {e}", spec.hf_repo))?;

        let requires_token_type_ids = session
            .inputs()
            .iter()
            .any(|input| input.name() == "token_type_ids");

        Ok(Self {
            session,
            tokenizer,
            spec,
            requires_token_type_ids,
        })
    }

    fn embed_batch_raw(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let mut encodings = Vec::with_capacity(texts.len());
        for text in texts {
            let enc = self
                .tokenizer
                .encode(text.as_str(), true)
                .map_err(|e| anyhow!("Tokenizer failed: {e}"))?;
            encodings.push(enc);
        }

        let seq_len = encodings
            .iter()
            .map(tokenizers::Encoding::len)
            .max()
            .unwrap_or(1)
            .min(self.spec.max_tokens)
            .max(1);

        let batch = encodings.len();
        let mut input_ids = vec![0i64; batch * seq_len];
        let mut attention_mask = vec![0i64; batch * seq_len];
        let mut token_types = if self.requires_token_type_ids {
            Some(vec![0i64; batch * seq_len])
        } else {
            None
        };

        for (row, enc) in encodings.iter().enumerate() {
            let ids = enc.get_ids();
            let mask = enc.get_attention_mask();
            let type_ids = enc.get_type_ids();
            let len = ids.len().min(seq_len);
            let offset = row * seq_len;

            for i in 0..len {
                input_ids[offset + i] = ids[i] as i64;
                attention_mask[offset + i] = mask[i] as i64;
            }
            if let Some(ref mut tt) = token_types {
                if !type_ids.is_empty() {
                    for i in 0..len {
                        tt[offset + i] = type_ids[i] as i64;
                    }
                }
            }
        }

        let ids_val = Value::from_array(([batch, seq_len], input_ids))
            .map_err(|e| anyhow!("Failed to build input_ids tensor: {e}"))?;
        let mask_val = Value::from_array(([batch, seq_len], attention_mask))
            .map_err(|e| anyhow!("Failed to build attention_mask tensor: {e}"))?;

        let outputs = if let Some(tt) = token_types {
            let tt_val = Value::from_array(([batch, seq_len], tt))
                .map_err(|e| anyhow!("Failed to build token_type_ids tensor: {e}"))?;
            self.session
                .run(ort::inputs![ids_val, mask_val, tt_val])
                .map_err(|e| anyhow!("ONNX inference error ({}): {e}", self.spec.id))?
        } else {
            self.session
                .run(ort::inputs![ids_val, mask_val])
                .map_err(|e| anyhow!("ONNX inference error ({}): {e}", self.spec.id))?
        };

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Failed to extract output tensor: {e}"))?;

        let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let out_dim = self.spec.dimensions;

        let mut results = Vec::with_capacity(batch);
        match dims.as_slice() {
            [b, d] => {
                for row in 0..*b {
                    let start = row * d;
                    let slice = &data[start..start + (*d).min(out_dim)];
                    results.push(l2_normalize(slice, out_dim));
                }
            }
            [b, s, d] => {
                // CLS pooling (token 0 of each sequence)
                for row in 0..*b {
                    let start = row * s * d;
                    let slice = &data[start..start + (*d).min(out_dim)];
                    results.push(l2_normalize(slice, out_dim));
                }
            }
            other => anyhow::bail!("Unexpected embedding tensor shape: {other:?}"),
        }

        Ok(results)
    }
}

impl Embedder for MixedbreadOnnxEmbedder {
    fn model_id(&self) -> &str {
        self.spec.id
    }

    fn dimensions(&self) -> usize {
        self.spec.dimensions
    }

    fn embed_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut all = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(16) {
            let prepared: Vec<String> = if self.spec.doc_prefix.is_empty() {
                chunk.to_vec()
            } else {
                chunk
                    .iter()
                    .map(|t| format!("{}{t}", self.spec.doc_prefix))
                    .collect()
            };
            all.extend(self.embed_batch_raw(&prepared)?);
        }
        Ok(all)
    }

    fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        let text = format!("{}{query}", self.spec.query_prefix);
        let mut res = self.embed_batch_raw(&[text])?;
        res.pop()
            .ok_or_else(|| anyhow!("Embedder returned no vector for query"))
    }
}

/// Builds an `ort::Session`, trying CUDA EP when built with `--features cuda`
/// and safely falling back to CPU if no CUDA GPU/driver is available at runtime.
pub(crate) fn build_ort_session_with_ep(model_path: &std::path::Path) -> Result<(Session, bool)> {
    let threads = num_cpus::get().max(1);

    #[cfg(feature = "cuda")]
    {
        use ort::ep::CUDA;
        let cuda_attempt = Session::builder()
            .map_err(|e| anyhow!("{e}"))
            .and_then(|b| {
                b.with_execution_providers([CUDA::default().build()])
                    .map_err(|e| anyhow!("{e}"))
            })
            .and_then(|b| {
                b.with_optimization_level(GraphOptimizationLevel::Level3)
                    .map_err(|e| anyhow!("{e}"))
            })
            .and_then(|b| b.with_intra_threads(threads).map_err(|e| anyhow!("{e}")))
            .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| anyhow!("{e}")));

        match cuda_attempt {
            Ok(session) => {
                tracing::info!("ONNX Runtime initialized with CUDA Execution Provider");
                return Ok((session, true));
            }
            Err(err) => {
                tracing::warn!(
                    "CUDA Execution Provider unavailable at runtime ({err}); falling back to CPU"
                );
            }
        }
    }

    tracing::debug!(
        "Initializing ONNX Runtime on CPU ({threads} threads) for {}",
        model_path.display()
    );
    let session = Session::builder()
        .map_err(|e| anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("{e}"))?
        .with_intra_threads(threads)
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_file(model_path)
        .map_err(|e| anyhow!("{e}"))?;
    Ok((session, false))
}

fn build_ort_session(model_path: &std::path::Path) -> Result<Session> {
    Ok(build_ort_session_with_ep(model_path)?.0)
}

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
