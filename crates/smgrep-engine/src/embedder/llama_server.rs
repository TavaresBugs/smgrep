//! Managed `llama-server --embedding` backend and GGUF / mmproj model resolution.

use super::{
    file_sha256_hex, l2_normalize, smgrep_cache_root, AudioEmbedRequest, Embedder,
    VisualEmbedRequest,
};
use crate::models::{
    llama_gguf_config, LlamaGgufConfig, ModelSpec, GEMMA2_CACHE_DIR, GEMMA2_GGUF_REPO,
    GEMMA2_GGUF_REVISION, GEMMA2_MMPROJ_FILENAME, GEMMA2_MMPROJ_SHA256, GEMMA2_MMPROJ_URL,
    GEMMA2_STAGING_CACHE_DIR, NEMOTRON_CACHE_DIR, NEMOTRON_GGUF_REPO, NEMOTRON_GGUF_REVISION,
    NEMOTRON_MMPROJ_FILENAME, NEMOTRON_MMPROJ_SHA256, NEMOTRON_MMPROJ_URL,
};
use anyhow::{anyhow, bail, Context, Result};
use hf_hub::api::sync::ApiBuilder;
use hf_hub::{Repo, RepoType};
use serde_json::{json, Value as JsonValue};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;

const QWEN3_GGUF_CACHE_DIR: &str = "qwen3_embedding_0.6b_gguf";
const QWEN3_GGUF_FILENAME: &str = "Qwen3-Embedding-0.6B-Q8_0.gguf";
const QWEN3_TOKENIZER_REPO: &str = "Qwen/Qwen3-Embedding-0.6B";
pub const QWEN3_GGUF_SHA256: &str =
    "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439";
const QWEN3_MAX_DOC_TOKENS: usize = 500;
const QWEN3_BATCH_TOKEN_BUDGET: usize = 1800;
const QWEN3_MAX_BATCH_SIZE: usize = 16;

struct LlamaServerProcess {
    port: u16,
    child: Child,
}

impl Drop for LlamaServerProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl LlamaServerProcess {
    fn spawn(
        bin: &str,
        gguf_path: &Path,
        gguf_cfg: &LlamaGgufConfig,
        spec: &'static ModelSpec,
        mmproj_path: Option<&Path>,
    ) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .context("Failed to allocate free 127.0.0.1:0 port for llama-server embedder")?;
        let port = listener.local_addr()?.port();
        drop(listener);

        let args = llama_server_embed_args_for(gguf_path, port, gguf_cfg, mmproj_path);
        let mut stderr_temp = tempfile::NamedTempFile::new().ok();
        let mut cmd = Command::new(bin);
        cmd.args(&args).stdin(Stdio::null()).stdout(Stdio::null());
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
            .with_context(|| format!("Failed to spawn llama-server embedder child ({bin})"))?;

        let deadline = Instant::now() + Duration::from_secs(60);
        let mut ready = false;
        while Instant::now() < deadline {
            if let Ok(Some(status)) = child.try_wait() {
                let tail = stderr_temp
                    .as_ref()
                    .map(|f| read_stderr_tail(f.path(), 8))
                    .unwrap_or_default();
                if tail.is_empty() {
                    bail!("llama-server embedder exited prematurely with status {status}");
                }
                bail!("llama-server embedder exited prematurely with status {status}: {tail}");
            }
            if let Ok((code, body)) =
                http_request_json(port, "GET", "/health", None, Duration::from_secs(2))
            {
                if code == 200
                    && body
                        .get("status")
                        .and_then(|v| v.as_str())
                        .map(|s| s == "ok")
                        .unwrap_or(false)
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
            if tail.is_empty() {
                bail!("Timed out waiting for llama-server embedder /health on 127.0.0.1:{port}");
            }
            bail!(
                "Timed out waiting for llama-server embedder /health on 127.0.0.1:{port}: {tail}"
            );
        }

        tracing::info!(
            "LlamaServerEmbedder active on 127.0.0.1:{} (model={}, pooling={}, dims={}, mmproj={}, bin={})",
            port,
            gguf_path.display(),
            gguf_cfg.pooling,
            spec.dimensions,
            mmproj_path.is_some(),
            bin
        );
        let _ = request_embeddings_on_port(port, spec, &[format!("{}warmup", spec.query_prefix)]);
        Ok(Self { port, child })
    }
}

/// Embedding provider backed by a managed `llama-server` child process
/// supporting causal (`--pooling last`, e.g. Qwen3-Embedding-0.6B) and bidirectional mean-pooled
/// (`--pooling mean`, e.g. Nemotron-3.5-Embed-1B) GGUF models on an ephemeral `127.0.0.1:0` port.
pub struct LlamaServerEmbedder {
    spec: &'static ModelSpec,
    gguf_cfg: LlamaGgufConfig,
    gguf_path: PathBuf,
    bin: String,
    default_mmproj: Option<PathBuf>,
    server: Option<LlamaServerProcess>,
    tokenizer: Option<Tokenizer>,
}

impl LlamaServerEmbedder {
    pub fn new(spec: &'static ModelSpec) -> Result<Self> {
        let env_mmproj = std::env::var("SMGREP_EMBED_MMPROJ")
            .ok()
            .map(|s| PathBuf::from(s.trim().to_string()))
            .filter(|p| p.is_file());
        Self::new_with_mmproj(spec, env_mmproj.as_deref())
    }

    /// Spawns `llama-server` with an optional `--mmproj` projector for multimodal visual indexing.
    pub fn new_with_mmproj(spec: &'static ModelSpec, mmproj_path: Option<&Path>) -> Result<Self> {
        let gguf_cfg = llama_gguf_config(spec.id).unwrap_or(LlamaGgufConfig {
            cache_dir: QWEN3_GGUF_CACHE_DIR,
            gguf_filename: QWEN3_GGUF_FILENAME,
            gguf_revision: None,
            gguf_pinned_url: None,
            tokenizer_repo: QWEN3_TOKENIZER_REPO,
            tokenizer_revision: None,
            tokenizer_pinned_url: None,
            tokenizer_sha256: None,
            expected_sha256: Some(QWEN3_GGUF_SHA256),
            pooling: "last",
            flash_attn: None,
            ubatch_size: 512,
            ctx_size: 2048,
            parallel_slots: 1,
            batch_token_budget: QWEN3_BATCH_TOKEN_BUDGET,
            max_batch_size: QWEN3_MAX_BATCH_SIZE,
        });
        let (gguf_path, tokenizer_path) = resolve_gguf_and_tokenizer(spec, &gguf_cfg)?;
        let bin = resolve_llama_server_embed_bin()?;
        let srv = LlamaServerProcess::spawn(&bin, &gguf_path, &gguf_cfg, spec, mmproj_path)?;
        let tokenizer = tokenizer_path.and_then(|p| Tokenizer::from_file(&p).ok());

        Ok(Self {
            spec,
            gguf_cfg,
            gguf_path,
            bin,
            default_mmproj: mmproj_path.map(Path::to_path_buf),
            server: Some(srv),
            tokenizer,
        })
    }

    fn ensure_server_port(&mut self) -> Result<u16> {
        if let Some(ref srv) = self.server {
            return Ok(srv.port);
        }
        let srv = LlamaServerProcess::spawn(
            &self.bin,
            &self.gguf_path,
            &self.gguf_cfg,
            self.spec,
            self.default_mmproj.as_deref(),
        )?;
        let port = srv.port;
        self.server = Some(srv);
        Ok(port)
    }

    fn max_doc_tokens(&self) -> usize {
        if self.spec.id == "qwen3-emb-0.6b-gguf" {
            QWEN3_MAX_DOC_TOKENS
        } else {
            // Reserve headroom for BOS/EOS special tokens & BPE decode roundtrip inside `-ub`.
            let safe_ub = self.gguf_cfg.ubatch_size.saturating_sub(16).max(1);
            self.spec.max_tokens.min(safe_ub)
        }
    }

    fn prepare_doc_text(&self, text: &str) -> (String, usize) {
        let max_doc_toks = self.max_doc_tokens();
        let full = self.prefixed_clipped_doc(text, max_doc_toks);
        if let Some(ref tok) = self.tokenizer {
            if let Ok(enc) = tok.encode(full.as_str(), false) {
                return self.finalize_prepared_encoding(full, &enc, max_doc_toks, tok);
            }
        }
        let est = (full.len() / 3).clamp(1, max_doc_toks);
        (full, est)
    }

    fn prefixed_clipped_doc(&self, text: &str, max_doc_toks: usize) -> String {
        let mut full = if self.spec.doc_prefix.is_empty()
            || (self.spec.id.starts_with("embeddinggemma-2") && text.starts_with("title: "))
        {
            text.to_string()
        } else {
            format!("{}{text}", self.spec.doc_prefix)
        };
        // Pre-clip ultra-long strings before BPE tokenization (even 1 char/tok cannot exceed ~5x max tokens)
        let max_scan_bytes = max_doc_toks.saturating_mul(5).max(1024);
        let end = floor_char_boundary_utf8(&full, max_scan_bytes);
        full.truncate(end);
        full
    }

    fn finalize_prepared_encoding(
        &self,
        full: String,
        enc: &tokenizers::Encoding,
        max_doc_toks: usize,
        tok: &Tokenizer,
    ) -> (String, usize) {
        let len = enc.len();
        if len <= max_doc_toks {
            return (full, len.max(1));
        }
        if let Ok(decoded) = tok.decode(&enc.get_ids()[..max_doc_toks], false) {
            return (decoded, max_doc_toks);
        }
        let max_chars = max_doc_toks.saturating_mul(3).max(512);
        let end = floor_char_boundary_utf8(&full, max_chars);
        let est = (end / 3).clamp(1, max_doc_toks);
        (full[..end].to_string(), est)
    }

    fn prepare_docs_batch(&self, texts: &[String]) -> Vec<(String, usize)> {
        let max_doc_toks = self.max_doc_tokens();
        let Some(ref tok) = self.tokenizer else {
            return texts
                .iter()
                .map(|t| {
                    let s = self.prefixed_clipped_doc(t, max_doc_toks);
                    let est = (s.len() / 3).clamp(1, max_doc_toks);
                    (s, est)
                })
                .collect();
        };

        let mut out = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(256) {
            let clipped: Vec<String> = chunk
                .iter()
                .map(|t| self.prefixed_clipped_doc(t, max_doc_toks))
                .collect();
            let refs: Vec<&str> = clipped.iter().map(String::as_str).collect();
            match tok.encode_batch(refs, false) {
                Ok(encs) => {
                    for (full, enc) in clipped.into_iter().zip(encs.iter()) {
                        out.push(self.finalize_prepared_encoding(full, enc, max_doc_toks, tok));
                    }
                }
                Err(_) => {
                    for t in chunk {
                        out.push(self.prepare_doc_text(t));
                    }
                }
            }
        }
        out
    }

    /// Embeds a text or multimodal (`image_url` + `text`) item using the active `llama-server`.
    pub fn embed_multimodal_item(
        &mut self,
        text: &str,
        image_data_url: Option<&str>,
    ) -> Result<Vec<f32>> {
        let port = self.ensure_server_port()?;
        embed_multimodal_on_port(port, self.spec, Some(text), image_data_url)
    }
}

pub(super) fn multimodal_embedding_input(
    text: Option<&str>,
    image_data_url: Option<&str>,
) -> JsonValue {
    match image_data_url {
        Some(url) => {
            let mut parts = vec![json!({"type": "image_url", "image_url": {"url": url}})];
            if let Some(t) = text.filter(|s| !s.is_empty()) {
                parts.push(json!({"type": "text", "text": t}));
            }
            json!([{"content": parts}])
        }
        None => json!([text.unwrap_or_default()]),
    }
}

pub(super) fn multimodal_audio_input(wav_base64: &str) -> JsonValue {
    json!([{
        "content": [
            {"type": "input_audio", "input_audio": {"data": wav_base64, "format": "wav"}}
        ]
    }])
}

fn post_embedding_input_on_port(
    port: u16,
    spec: &ModelSpec,
    input: &JsonValue,
) -> Result<Vec<f32>> {
    let payload = json!({
        "model": spec.id,
        "input": input,
    });
    let (code, body) = http_request_json(
        port,
        "POST",
        "/v1/embeddings",
        Some(&payload),
        Duration::from_secs(120),
    )?;
    if code != 200 {
        bail!("llama-server /v1/embeddings returned HTTP {code}: {body}");
    }
    let mut res = parse_embeddings_json(&body, spec.dimensions, 1)?;
    res.pop()
        .ok_or_else(|| anyhow!("LlamaServerEmbedder returned empty multimodal embedding"))
}

fn embed_multimodal_on_port(
    port: u16,
    spec: &ModelSpec,
    text: Option<&str>,
    image_data_url: Option<&str>,
) -> Result<Vec<f32>> {
    let input = multimodal_embedding_input(text, image_data_url);
    post_embedding_input_on_port(port, spec, &input)
}

fn request_embeddings_on_port_classified(
    port: u16,
    spec: &ModelSpec,
    inputs: &[String],
) -> std::result::Result<Vec<Vec<f32>>, EmbedBatchError> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    let payload = json!({
        "model": spec.id,
        "input": inputs,
    });
    let (code, body) = http_request_json(
        port,
        "POST",
        "/v1/embeddings",
        Some(&payload),
        Duration::from_secs(120),
    )
    .map_err(EmbedBatchError::Fatal)?;
    if code != 200 {
        let body_str = body.to_string();
        let err = anyhow!("llama-server /v1/embeddings returned HTTP {code}: {body_str}");
        return if is_splittable_embed_http_error(code, &body_str) {
            Err(EmbedBatchError::Splittable(err))
        } else {
            Err(EmbedBatchError::Fatal(err))
        };
    }
    parse_embeddings_json(&body, spec.dimensions, inputs.len()).map_err(EmbedBatchError::Fatal)
}

fn request_embeddings_on_port(
    port: u16,
    spec: &ModelSpec,
    inputs: &[String],
) -> Result<Vec<Vec<f32>>> {
    request_embeddings_on_port_classified(port, spec, inputs).map_err(|e| match e {
        EmbedBatchError::Splittable(err) | EmbedBatchError::Fatal(err) => err,
    })
}

#[derive(Debug)]
pub(super) enum EmbedBatchError {
    Splittable(anyhow::Error),
    Fatal(anyhow::Error),
}

pub(super) fn is_splittable_embed_http_error(code: u16, body: &str) -> bool {
    if code == 400 || code == 413 {
        return true;
    }
    if code == 500 {
        let lower = body.to_ascii_lowercase();
        return lower.contains("too large")
            || lower.contains("ubatch")
            || lower.contains("n_batch")
            || lower.contains("context")
            || lower.contains("exceeds")
            || lower.contains("tokens");
    }
    false
}

pub(super) fn request_embeddings_resilient_with<F>(
    inputs: &[String],
    call: &mut F,
) -> Result<Vec<Vec<f32>>>
where
    F: FnMut(&[String]) -> std::result::Result<Vec<Vec<f32>>, EmbedBatchError>,
{
    match call(inputs) {
        Ok(v) => Ok(v),
        Err(EmbedBatchError::Splittable(err)) if inputs.len() > 1 => {
            tracing::warn!(
                "Batch of {} failed ({err}); splitting in half",
                inputs.len()
            );
            let mid = inputs.len() / 2;
            let mut left = request_embeddings_resilient_with(&inputs[..mid], call)?;
            let right = request_embeddings_resilient_with(&inputs[mid..], call)?;
            left.extend(right);
            Ok(left)
        }
        Err(EmbedBatchError::Splittable(err)) | Err(EmbedBatchError::Fatal(err)) => Err(err),
    }
}

fn request_embeddings_resilient_on_port(
    port: u16,
    spec: &ModelSpec,
    inputs: &[String],
) -> Result<Vec<Vec<f32>>> {
    request_embeddings_resilient_with(inputs, &mut |batch| {
        request_embeddings_on_port_classified(port, spec, batch)
    })
}

impl LlamaServerEmbedder {
    fn embed_mmproj_items<T, F>(
        &mut self,
        modality_label: &str,
        items: &[T],
        make_input: F,
    ) -> Result<Vec<Vec<f32>>>
    where
        F: Fn(&T) -> JsonValue,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mmproj_path = resolve_mmproj_for_model(self.spec.id)?;
        // Release text-only llama-server VRAM before spawning the temporary mmproj worker.
        self.server.take();

        let vis_srv = LlamaServerProcess::spawn(
            &self.bin,
            &self.gguf_path,
            &self.gguf_cfg,
            self.spec,
            Some(&mmproj_path),
        )?;
        let port = vis_srv.port;
        let t_vis = Instant::now();
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let input = make_input(item);
            out.push(post_embedding_input_on_port(port, self.spec, &input)?);
        }
        tracing::info!(
            "LlamaServerEmbedder embedded {} {modality_label} item(s) with mmproj in {}ms (unloading mmproj worker)",
            items.len(),
            t_vis.elapsed().as_millis()
        );
        // `vis_srv` drops right here, immediately unloading `--mmproj` from VRAM.
        Ok(out)
    }
}

impl Embedder for LlamaServerEmbedder {
    fn model_id(&self) -> &str {
        self.spec.id
    }

    fn dimensions(&self) -> usize {
        self.spec.dimensions
    }

    fn supports_visual(&self) -> bool {
        self.spec.id.starts_with("nemotron-3.5-embed")
            || self.spec.id.starts_with("embeddinggemma-2")
    }

    fn embed_visual_items(&mut self, items: &[VisualEmbedRequest]) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if !self.supports_visual() {
            bail!(
                "Visual indexing via mmproj is supported only by embeddinggemma-2 or nemotron-3.5-embed presets (active: {})",
                self.spec.id
            );
        }
        let doc_prefix = self.spec.doc_prefix;
        let gemma2 = self.spec.id.starts_with("embeddinggemma-2");
        // EmbeddingGemma 2 specifies passing images without any text prefix.
        let visual_text = if gemma2 { None } else { Some(doc_prefix) };
        self.embed_mmproj_items("visual", items, |item| {
            multimodal_embedding_input(visual_text, Some(&item.data_url))
        })
    }

    fn supports_audio(&self) -> bool {
        self.spec.id.starts_with("embeddinggemma-2")
    }

    fn embed_audio_items(&mut self, items: &[AudioEmbedRequest]) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if !self.supports_audio() {
            bail!(
                "Audio indexing via mmproj is supported only by embeddinggemma-2 presets (active: {})",
                self.spec.id
            );
        }
        self.embed_mmproj_items("audio", items, |item| {
            multimodal_audio_input(&item.wav_base64)
        })
    }

    fn embed_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let port = self.ensure_server_port()?;
        let spec = self.spec;
        let t_prep = Instant::now();
        let prepared = self.prepare_docs_batch(texts);
        let prep_ms = t_prep.elapsed().as_millis();
        let lengths: Vec<usize> = prepared.iter().map(|(_, l)| *l).collect();
        let total_tokens: usize = lengths.iter().sum();
        let batches = pack_ubatch_indices(
            &lengths,
            self.gguf_cfg.max_batch_size,
            self.gguf_cfg.batch_token_budget,
        );
        let num_batches = batches.len();

        let t_http = Instant::now();
        let workers = self.gguf_cfg.parallel_slots.clamp(1, 8).min(batches.len());
        let mut out = vec![Vec::new(); texts.len()];

        if workers <= 1 {
            for batch in batches {
                let batch_texts: Vec<String> =
                    batch.iter().map(|&idx| prepared[idx].0.clone()).collect();
                let vecs = request_embeddings_resilient_on_port(port, spec, &batch_texts)?;
                if vecs.len() != batch.len() {
                    bail!(
                        "Vector count ({}) mismatched batch size ({})",
                        vecs.len(),
                        batch.len()
                    );
                }
                for (orig_idx, vec) in batch.into_iter().zip(vecs) {
                    out[orig_idx] = vec;
                }
            }
        } else {
            type WorkerBatchOut = Result<Vec<(usize, Vec<f32>)>>;
            let next_idx = std::sync::atomic::AtomicUsize::new(0);
            let mut results: Vec<WorkerBatchOut> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    handles.push(s.spawn(|| -> WorkerBatchOut {
                        let mut local = Vec::new();
                        loop {
                            let b_idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if b_idx >= batches.len() {
                                break;
                            }
                            let batch = &batches[b_idx];
                            let batch_texts: Vec<String> =
                                batch.iter().map(|&idx| prepared[idx].0.clone()).collect();
                            let vecs =
                                request_embeddings_resilient_on_port(port, spec, &batch_texts)?;
                            if vecs.len() != batch.len() {
                                bail!(
                                    "Vector count ({}) mismatched batch size ({})",
                                    vecs.len(),
                                    batch.len()
                                );
                            }
                            for (&orig_idx, vec) in batch.iter().zip(vecs) {
                                local.push((orig_idx, vec));
                            }
                        }
                        Ok(local)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err(anyhow!("Embedding worker thread panicked")))
                    })
                    .collect()
            });
            for res in results.drain(..) {
                for (orig_idx, vec) in res? {
                    out[orig_idx] = vec;
                }
            }
        }

        let http_ms = t_http.elapsed().as_millis();
        tracing::info!(
            "LlamaServerEmbedder embedded {} chunks ({} tokens, {} batches, workers={}): prep={}ms http={}ms",
            texts.len(),
            total_tokens,
            num_batches,
            workers,
            prep_ms,
            http_ms
        );
        Ok(out)
    }

    fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        let port = self.ensure_server_port()?;
        let prompt = format!("{}{query}", self.spec.query_prefix);
        let mut res = request_embeddings_on_port(port, self.spec, &[prompt])?;
        res.pop()
            .ok_or_else(|| anyhow!("LlamaServerEmbedder returned no vector for query"))
    }
}

pub fn llama_server_embed_args_for(
    gguf_path: &Path,
    port: u16,
    cfg: &LlamaGgufConfig,
    mmproj_path: Option<&Path>,
) -> Vec<String> {
    let ctx_size = if mmproj_path.is_some() {
        cfg.ctx_size.max(8192)
    } else {
        cfg.ctx_size
    };
    let ngl = std::env::var("SMGREP_LLAMA_NGL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "99".to_string());
    let mut args = vec![
        "-m".to_string(),
        gguf_path.display().to_string(),
        "--embedding".to_string(),
        "--pooling".to_string(),
        cfg.pooling.to_string(),
        "-ngl".to_string(),
        ngl,
        "-c".to_string(),
        ctx_size.to_string(),
        "-b".to_string(),
        ctx_size.max(cfg.ubatch_size).to_string(),
        "-ub".to_string(),
        cfg.ubatch_size.to_string(),
        "--parallel".to_string(),
        cfg.parallel_slots.max(1).to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "--log-disable".to_string(),
    ];
    if let Some(fa) = cfg.flash_attn {
        args.push("-fa".to_string());
        args.push(fa.to_string());
    }
    if let Some(mm) = mmproj_path {
        args.push("-mm".to_string());
        args.push(mm.display().to_string());
    }
    args
}

pub fn llama_server_embed_args(gguf_path: &Path, port: u16) -> Vec<String> {
    let qwen_cfg = llama_gguf_config("qwen3-emb-0.6b-gguf").expect("qwen3 preset exists");
    llama_server_embed_args_for(gguf_path, port, &qwen_cfg, None)
}

pub(super) fn pack_ubatch_indices(
    lengths: &[usize],
    max_batch: usize,
    max_tokens_sum: usize,
) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&i| (lengths[i], i));

    let mut batches = Vec::new();
    let mut cur = Vec::new();
    let mut sum = 0usize;

    for idx in order {
        let len = lengths[idx].clamp(1, max_tokens_sum.max(1));
        if !cur.is_empty() && (cur.len() >= max_batch || sum + len > max_tokens_sum) {
            batches.push(cur);
            cur = Vec::new();
            sum = 0;
        }
        cur.push(idx);
        sum += len;
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    batches
}

pub(super) fn parse_embeddings_json(
    body: &JsonValue,
    target_dim: usize,
    expected_len: usize,
) -> Result<Vec<Vec<f32>>> {
    let items = body
        .get("data")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("/v1/embeddings response missing 'data' array"))?;

    let mut indexed: Vec<(usize, Vec<f32>)> = Vec::with_capacity(items.len());
    for (fallback_idx, item) in items.iter().enumerate() {
        let idx = item
            .get("index")
            .and_then(|v| v.as_u64())
            .map(|u| u as usize)
            .unwrap_or(fallback_idx);
        let raw_arr = item
            .get("embedding")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("/v1/embeddings item missing 'embedding' array"))?;
        let mut raw_f32: Vec<f32> = Vec::with_capacity(raw_arr.len());
        for v in raw_arr {
            let n = v
                .as_f64()
                .ok_or_else(|| anyhow!("non-numeric embedding value"))? as f32;
            if !n.is_finite() {
                bail!("non-finite embedding value");
            }
            raw_f32.push(n);
        }
        indexed.push((idx, l2_normalize(&raw_f32, target_dim)?));
    }
    indexed.sort_by_key(|(idx, _)| *idx);
    if indexed.len() != expected_len {
        bail!(
            "Expected {} embedding(s), got {}",
            expected_len,
            indexed.len()
        );
    }
    Ok(indexed.into_iter().map(|(_, v)| v).collect())
}

pub fn floor_char_boundary_utf8(s: &str, max_bytes: usize) -> usize {
    if s.len() <= max_bytes {
        return s.len();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlamaServerCapabilities {
    pub pooling_mean: bool,
    pub flash_attn: bool,
    pub mmproj: bool,
    pub reranking: bool,
}

pub(crate) fn read_stderr_tail(path: &Path, max_lines: usize) -> String {
    let Ok(bytes) = std::fs::read(path) else {
        return String::new();
    };
    let tail_slice = if bytes.len() > 2048 {
        &bytes[bytes.len() - 2048..]
    } else {
        &bytes
    };
    let text = String::from_utf8_lossy(tail_slice);
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let keep = lines.len().saturating_sub(max_lines);
    lines[keep..].join(" | ")
}

fn llama_server_bin_name() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

pub fn parse_llama_server_capabilities(help_text: &str) -> LlamaServerCapabilities {
    LlamaServerCapabilities {
        pooling_mean: help_text.contains("--pooling"),
        flash_attn: help_text.contains("-fa,") || help_text.contains("--flash-attn"),
        mmproj: help_text.contains("-mm,")
            || help_text.contains("--mmproj")
            || help_text.contains("multimodal"),
        reranking: help_text.contains("--reranking"),
    }
}

pub fn check_llama_server_capabilities(bin: &str) -> LlamaServerCapabilities {
    let mut cmd = Command::new(bin);
    cmd.arg("--help");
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
    let Ok(out) = cmd.output() else {
        return LlamaServerCapabilities {
            pooling_mean: false,
            flash_attn: false,
            mmproj: false,
            reranking: false,
        };
    };
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    parse_llama_server_capabilities(&text)
}

pub fn resolve_llama_server_embed_bin() -> Result<String> {
    for var in ["SMGREP_LLAMA_SERVER", "SMGREP_LLAMA_SERVER_BIN"] {
        if let Ok(explicit) = std::env::var(var) {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() && Path::new(trimmed).is_file() {
                return Ok(trimmed.to_string());
            }
        }
    }
    if let Some(cache_root) = smgrep_cache_root() {
        let bin_dir = cache_root.join("bin");
        let primary = bin_dir.join(llama_server_bin_name());
        if primary.is_file() {
            return Ok(primary.display().to_string());
        }
        let plain = bin_dir.join("llama-server");
        if plain.is_file() {
            return Ok(plain.display().to_string());
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(llama_server_bin_name());
            if cand.is_file() {
                return Ok(cand.display().to_string());
            }
        }
    }
    bail!(
        "`llama-server` binary not found for GGUF embeddings (CPU or GPU). Install llama.cpp (e.g. a prebuilt release binary) into ~/.cache/smgrep/bin/, add it to PATH, or set SMGREP_LLAMA_SERVER=/path/to/llama-server."
    )
}

fn try_promote_staged_file(
    cache_root: &Path,
    official_dir: &Path,
    filename: &str,
    expected_sha: Option<&str>,
    staging_dirs: &[&str],
) -> Option<PathBuf> {
    let dest = official_dir.join(filename);
    for stage in staging_dirs {
        let staged = cache_root.join(stage).join(filename);
        if !staged.is_file() {
            continue;
        }
        if let Some(expected) = expected_sha {
            let Ok(got) = file_sha256_hex(&staged) else {
                continue;
            };
            if got != expected {
                tracing::warn!(
                    "Staged file at {} failed SHA256 ({got} != {expected}); skipping promotion",
                    staged.display()
                );
                continue;
            }
        }
        if std::fs::create_dir_all(official_dir).is_ok()
            && (std::fs::hard_link(&staged, &dest).is_ok()
                || std::fs::rename(&staged, &dest).is_ok()
                || std::fs::copy(&staged, &dest).is_ok())
        {
            return Some(dest);
        }
        return Some(staged);
    }
    None
}

fn ensure_tokenizer_json_for(cfg: &LlamaGgufConfig) -> Option<PathBuf> {
    let cache_root = smgrep_cache_root();
    let cache_dir = cache_root.as_ref().map(|root| root.join(cfg.cache_dir));

    if let (Some(root), Some(dir)) = (&cache_root, &cache_dir) {
        let tok = dir.join("tokenizer.json");
        if tok.is_file() {
            let sha_ok = cfg
                .tokenizer_sha256
                .map(|expected| {
                    file_sha256_hex(&tok)
                        .map(|got| got == expected)
                        .unwrap_or(false)
                })
                .unwrap_or(true);
            if sha_ok {
                return Some(tok);
            }
            tracing::warn!(
                "Cached tokenizer.json at {} failed SHA256 verification; re-fetching pinned revision",
                tok.display()
            );
            let _ = std::fs::remove_file(&tok);
        }
        if cfg.cache_dir == GEMMA2_CACHE_DIR {
            if let Some(promoted) = try_promote_staged_file(
                root,
                dir,
                "tokenizer.json",
                cfg.tokenizer_sha256,
                &[GEMMA2_STAGING_CACHE_DIR],
            ) {
                return Some(promoted);
            }
        }
    }

    let api = match ApiBuilder::new().with_progress(false).build() {
        Ok(api) => api,
        Err(err) => {
            tracing::warn!(
                "Failed to initialize hf-hub for tokenizer.json from {}: {err}",
                cfg.tokenizer_repo
            );
            return None;
        }
    };
    let repo_handle = match cfg.tokenizer_revision {
        Some(rev) => Repo::with_revision(
            cfg.tokenizer_repo.to_string(),
            RepoType::Model,
            rev.to_string(),
        ),
        None => Repo::new(cfg.tokenizer_repo.to_string(), RepoType::Model),
    };
    let repo = api.repo(repo_handle);
    let downloaded = match repo.get("tokenizer.json") {
        Ok(p) => p,
        Err(err) => {
            tracing::warn!(
                "Failed to download tokenizer.json from {} (pinned={:?}): {err}",
                cfg.tokenizer_repo,
                cfg.tokenizer_pinned_url
            );
            return None;
        }
    };
    if let Some(expected_sha) = cfg.tokenizer_sha256 {
        match file_sha256_hex(&downloaded) {
            Ok(got) if got == expected_sha => {}
            Ok(got) => {
                tracing::warn!(
                    "Invalid SHA256 for downloaded tokenizer.json ({}): expected {expected_sha}, got {got}",
                    cfg.tokenizer_repo
                );
                return None;
            }
            Err(err) => {
                tracing::warn!("Failed to hash downloaded tokenizer.json: {err}");
                return None;
            }
        }
    }

    if let Some(dir) = &cache_dir {
        if std::fs::create_dir_all(dir).is_ok() {
            let dest = dir.join("tokenizer.json");
            if !dest.exists() && std::fs::copy(&downloaded, &dest).is_ok() {
                return Some(dest);
            }
            if dest.is_file() {
                return Some(dest);
            }
        }
    }

    Some(downloaded)
}

fn resolve_gguf_and_tokenizer(
    spec: &ModelSpec,
    cfg: &LlamaGgufConfig,
) -> Result<(PathBuf, Option<PathBuf>)> {
    let tok_candidate = ensure_tokenizer_json_for(cfg);

    if let Ok(explicit) = std::env::var("SMGREP_EMBED_GGUF") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Ok((p, tok_candidate));
        }
        bail!("SMGREP_EMBED_GGUF not found: {}", p.display());
    }

    if let Some(cache_root) = smgrep_cache_root() {
        let dir = cache_root.join(cfg.cache_dir);
        let gguf = dir.join(cfg.gguf_filename);
        if gguf.is_file() {
            verify_gguf_header_and_optional_sha256(&gguf, cfg.expected_sha256.unwrap_or_default())?;
            return Ok((gguf, tok_candidate));
        }
        if cfg.cache_dir == GEMMA2_CACHE_DIR {
            if let Some(promoted) = try_promote_staged_file(
                &cache_root,
                &dir,
                cfg.gguf_filename,
                cfg.expected_sha256,
                &[GEMMA2_STAGING_CACHE_DIR],
            ) {
                return Ok((promoted, tok_candidate));
            }
        }
    }

    // Fallback via hf-hub pinned revision
    let api = ApiBuilder::new()
        .with_progress(false)
        .build()
        .context("Failed to initialize hf-hub for GGUF download")?;
    let repo_handle = match cfg.gguf_revision {
        Some(rev) => {
            Repo::with_revision(spec.hf_repo.to_string(), RepoType::Model, rev.to_string())
        }
        None => Repo::new(spec.hf_repo.to_string(), RepoType::Model),
    };
    let repo = api.repo(repo_handle);
    let downloaded = repo.get(cfg.gguf_filename).with_context(|| {
        format!(
            "Failed to fetch {} from {} (pinned URL: {:?}, or place manually in ~/.cache/smgrep/{}/)",
            cfg.gguf_filename, spec.hf_repo, cfg.gguf_pinned_url, cfg.cache_dir
        )
    })?;
    if let Some(expected_sha) = cfg.expected_sha256 {
        let sha = file_sha256_hex(&downloaded)?;
        if sha != expected_sha {
            bail!(
                "Invalid SHA256 for {}: expected {expected_sha}, got {sha}",
                cfg.gguf_filename
            );
        }
    }

    if let Some(cache_root) = smgrep_cache_root() {
        let dir = cache_root.join(cfg.cache_dir);
        if std::fs::create_dir_all(&dir).is_ok() {
            let dest = dir.join(cfg.gguf_filename);
            if !dest.exists() && std::fs::copy(&downloaded, &dest).is_ok() {
                return Ok((dest, tok_candidate));
            }
        }
    }

    Ok((downloaded, tok_candidate))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MmprojCacheStatus {
    Cached { path: PathBuf, sha_ok: bool },
    Staged { path: PathBuf, sha_ok: bool },
    Missing,
}

/// Inspects the cached status of a model's opt-in `mmproj` weight without downloading it.
pub fn inspect_mmproj_status_for_model(model_id: &str) -> MmprojCacheStatus {
    let Some(cache_root) = smgrep_cache_root() else {
        return MmprojCacheStatus::Missing;
    };
    let (cache_dir, filename, expected_sha, staging_dirs): (&str, &str, &str, &[&str]) =
        if model_id.starts_with("embeddinggemma-2") {
            (
                GEMMA2_CACHE_DIR,
                GEMMA2_MMPROJ_FILENAME,
                GEMMA2_MMPROJ_SHA256,
                &[GEMMA2_STAGING_CACHE_DIR, "visual_staging"],
            )
        } else {
            (
                NEMOTRON_CACHE_DIR,
                NEMOTRON_MMPROJ_FILENAME,
                NEMOTRON_MMPROJ_SHA256,
                &["visual_staging"],
            )
        };
    let official = cache_root.join(cache_dir).join(filename);
    if official.is_file() {
        let sha_ok = file_sha256_hex(&official)
            .map(|h| h == expected_sha)
            .unwrap_or(false);
        return MmprojCacheStatus::Cached {
            path: official,
            sha_ok,
        };
    }
    for stage in staging_dirs {
        let staged = cache_root.join(stage).join(filename);
        if staged.is_file() {
            let sha_ok = file_sha256_hex(&staged)
                .map(|h| h == expected_sha)
                .unwrap_or(false);
            return MmprojCacheStatus::Staged {
                path: staged,
                sha_ok,
            };
        }
    }
    MmprojCacheStatus::Missing
}

/// Inspects the cached status of the opt-in Nemotron-3.5 `mmproj` weight without downloading it.
pub fn inspect_nemotron_mmproj_status() -> MmprojCacheStatus {
    inspect_mmproj_status_for_model("nemotron-3.5-embed-q6-1024")
}

/// Resolves and SHA-256 validates `mmproj-Nemotron-3.5-Embed-1B-BF16.gguf` strictly on demand.
/// Reuses `~/.cache/smgrep/visual_staging/` if already validated before fetching from Hugging Face.
pub fn resolve_nemotron_mmproj_path() -> Result<PathBuf> {
    resolve_mmproj_with_spec(
        NEMOTRON_CACHE_DIR,
        NEMOTRON_GGUF_REPO,
        NEMOTRON_GGUF_REVISION,
        NEMOTRON_MMPROJ_FILENAME,
        NEMOTRON_MMPROJ_SHA256,
        NEMOTRON_MMPROJ_URL,
        &["visual_staging"],
    )
}

pub fn resolve_gemma2_mmproj_path() -> Result<PathBuf> {
    resolve_mmproj_with_spec(
        GEMMA2_CACHE_DIR,
        GEMMA2_GGUF_REPO,
        GEMMA2_GGUF_REVISION,
        GEMMA2_MMPROJ_FILENAME,
        GEMMA2_MMPROJ_SHA256,
        GEMMA2_MMPROJ_URL,
        &[GEMMA2_STAGING_CACHE_DIR, "visual_staging"],
    )
}

fn resolve_mmproj_for_model(model_id: &str) -> Result<PathBuf> {
    if model_id.starts_with("embeddinggemma-2") {
        resolve_gemma2_mmproj_path()
    } else if model_id.starts_with("nemotron-3.5-embed") {
        resolve_nemotron_mmproj_path()
    } else {
        bail!("Model '{model_id}' does not support visual/audio mmproj projection")
    }
}

fn resolve_mmproj_with_spec(
    cache_dir: &str,
    repo_id: &str,
    revision: &str,
    filename: &str,
    expected_sha256: &str,
    pinned_url: &str,
    staging_dirs: &[&str],
) -> Result<PathBuf> {
    if let Ok(explicit) = std::env::var("SMGREP_EMBED_MMPROJ") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            verify_gguf_header_and_optional_sha256(&p, expected_sha256)?;
            return Ok(p);
        }
        bail!("SMGREP_EMBED_MMPROJ not found: {}", p.display());
    }

    if let Some(cache_root) = smgrep_cache_root() {
        let official_dir = cache_root.join(cache_dir);
        let official = official_dir.join(filename);
        if official.is_file() {
            verify_gguf_header_and_optional_sha256(&official, expected_sha256)?;
            return Ok(official);
        }
        if let Some(promoted) = try_promote_staged_file(
            &cache_root,
            &official_dir,
            filename,
            Some(expected_sha256),
            staging_dirs,
        ) {
            return Ok(promoted);
        }
    }

    let api = ApiBuilder::new()
        .with_progress(false)
        .build()
        .with_context(|| format!("Failed to initialize hf-hub for {filename} download"))?;
    let repo = api.repo(Repo::with_revision(
        repo_id.to_string(),
        RepoType::Model,
        revision.to_string(),
    ));
    let downloaded = repo
        .get(filename)
        .with_context(|| format!("Failed to fetch {filename} from pinned URL {pinned_url}"))?;
    let sha = file_sha256_hex(&downloaded)?;
    if sha != expected_sha256 {
        bail!("Invalid SHA256 for {filename}: expected {expected_sha256}, got {sha}");
    }

    if let Some(cache_root) = smgrep_cache_root() {
        let dir = cache_root.join(cache_dir);
        if std::fs::create_dir_all(&dir).is_ok() {
            let dest = dir.join(filename);
            if !dest.exists() && std::fs::copy(&downloaded, &dest).is_ok() {
                return Ok(dest);
            }
        }
    }
    Ok(downloaded)
}

fn verify_gguf_header_and_optional_sha256(path: &Path, expected_sha: &str) -> Result<()> {
    let mut f = std::fs::File::open(path)
        .with_context(|| format!("Failed to open GGUF {}", path.display()))?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)
        .with_context(|| format!("Truncated GGUF file: {}", path.display()))?;
    if &magic != b"GGUF" {
        bail!("Invalid GGUF header in {}", path.display());
    }
    if !expected_sha.is_empty()
        && std::env::var("SMGREP_VERIFY_GGUF_SHA256")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    {
        let sha = file_sha256_hex(path)?;
        if sha != expected_sha {
            bail!(
                "Invalid SHA256 in {}: {sha} != {expected_sha}",
                path.display()
            );
        }
    }
    Ok(())
}

pub(crate) fn http_request_json(
    port: u16,
    method: &str,
    path: &str,
    payload: Option<&JsonValue>,
    timeout: Duration,
) -> Result<(u16, JsonValue)> {
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;

    let body_bytes = match payload {
        Some(v) => serde_json::to_vec(v)?,
        None => Vec::new(),
    };

    let req = if payload.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body_bytes.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes())?;
    if !body_bytes.is_empty() {
        stream.write_all(&body_bytes)?;
    }
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| anyhow!("Invalid HTTP response from llama-server: {status_line}"))?;

    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
            is_chunked = true;
        }
    }

    let raw_body = if is_chunked {
        decode_chunked_body(&mut reader)?
    } else {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        buf
    };

    let json_val: JsonValue = if raw_body.is_empty() {
        JsonValue::Null
    } else {
        serde_json::from_slice(&raw_body).with_context(|| {
            let preview = String::from_utf8_lossy(&raw_body[..raw_body.len().min(200)]);
            format!("Failed to parse JSON from {path} (HTTP {status_code}): {preview}")
        })?
    };
    Ok((status_code, json_val))
}

fn decode_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line)? == 0 {
            break;
        }
        let hex = size_line.trim().split(';').next().unwrap_or("").trim();
        if hex.is_empty() {
            continue;
        }
        let size = usize::from_str_radix(hex, 16)
            .with_context(|| format!("Invalid HTTP chunk size: {hex}"))?;
        if size == 0 {
            break;
        }
        let mut chunk = vec![0u8; size];
        reader.read_exact(&mut chunk)?;
        out.extend_from_slice(&chunk);
        let mut crlf = String::new();
        let _ = reader.read_line(&mut crlf)?;
    }
    Ok(out)
}
