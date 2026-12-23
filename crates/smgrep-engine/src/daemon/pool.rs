//! Shared ONNX/GGUF embedder and Qwen3 reranker pool with idle eviction.

use crate::embedder::{create_embedder, Embedder};
use crate::models::resolve_model_spec;
use crate::reranker::{QwenLlamaReranker, Reranker};
use anyhow::{anyhow, Result};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, RwLock};

pub type EmbedderFactory = Arc<dyn Fn(&str) -> Result<Box<dyn Embedder>> + Send + Sync>;
pub type RerankerFactory = Arc<dyn Fn() -> Result<Box<dyn Reranker>> + Send + Sync>;

// ---------- Shared ModelPool ----------

struct LoadedReranker {
    instance: Box<dyn Reranker>,
    last_used: Instant,
}

struct LoadedEmbedder {
    instance: Arc<Mutex<Box<dyn Embedder>>>,
    last_used: StdMutex<Instant>,
}

pub struct ModelPool {
    embedder_factory: EmbedderFactory,
    reranker_factory: RerankerFactory,
    embedders: RwLock<HashMap<String, LoadedEmbedder>>,
    reranker: Arc<Mutex<Option<LoadedReranker>>>,
    reranker_loaded: AtomicBool,
    embedder_loads_total: AtomicU64,
}

impl ModelPool {
    pub fn new_default() -> Self {
        let embedder_factory: EmbedderFactory =
            Arc::new(|model_id: &str| create_embedder(model_id));
        let reranker_factory: RerankerFactory = Arc::new(|| {
            let r = QwenLlamaReranker::new()?;
            Ok(Box::new(r) as Box<dyn Reranker>)
        });
        Self::with_factories(embedder_factory, reranker_factory)
    }

    pub fn with_factories(
        embedder_factory: EmbedderFactory,
        reranker_factory: RerankerFactory,
    ) -> Self {
        Self {
            embedder_factory,
            reranker_factory,
            embedders: RwLock::new(HashMap::new()),
            reranker: Arc::new(Mutex::new(None)),
            reranker_loaded: AtomicBool::new(false),
            embedder_loads_total: AtomicU64::new(0),
        }
    }

    /// Returns the shared embedder for `model_id`, loading it at most once.
    pub async fn get_or_load_embedder(
        &self,
        model_id: &str,
    ) -> Result<Arc<Mutex<Box<dyn Embedder>>>> {
        let canonical_id = resolve_model_spec(model_id)
            .map(|s| s.id.to_string())
            .unwrap_or_else(|_| model_id.to_string());

        {
            let guard = self.embedders.read().await;
            if let Some(existing) = guard.get(&canonical_id) {
                if let Ok(mut ts) = existing.last_used.lock() {
                    *ts = Instant::now();
                }
                return Ok(Arc::clone(&existing.instance));
            }
        }

        let mut guard = self.embedders.write().await;
        if let Some(existing) = guard.get(&canonical_id) {
            if let Ok(mut ts) = existing.last_used.lock() {
                *ts = Instant::now();
            }
            return Ok(Arc::clone(&existing.instance));
        }

        let factory = Arc::clone(&self.embedder_factory);
        let id_clone = canonical_id.clone();
        let created = tokio::task::spawn_blocking(move || factory(&id_clone))
            .await
            .map_err(|e| anyhow!("Embedder loader thread failed: {e}"))??;

        let arc = Arc::new(Mutex::new(created));
        guard.insert(
            canonical_id,
            LoadedEmbedder {
                instance: Arc::clone(&arc),
                last_used: StdMutex::new(Instant::now()),
            },
        );
        self.embedder_loads_total.fetch_add(1, Ordering::SeqCst);
        Ok(arc)
    }

    pub async fn loaded_embedder_ids(&self) -> Vec<String> {
        let guard = self.embedders.read().await;
        let mut ids: Vec<String> = guard.keys().cloned().collect();
        ids.sort();
        ids
    }

    /// Non-blocking snapshot so `/v1/health` never stalls behind cold model loads.
    pub fn try_loaded_embedder_ids(&self) -> Vec<String> {
        let Ok(guard) = self.embedders.try_read() else {
            return Vec::new();
        };
        let mut ids: Vec<String> = guard.keys().cloned().collect();
        ids.sort();
        ids
    }

    pub fn embedder_loads_total(&self) -> u64 {
        self.embedder_loads_total.load(Ordering::SeqCst)
    }

    pub async fn is_reranker_loaded(&self) -> bool {
        self.reranker.lock().await.is_some()
    }

    /// Non-blocking snapshot so `/v1/health` stays accurate even while reranking is in flight.
    pub fn try_is_reranker_loaded(&self) -> bool {
        self.reranker_loaded.load(Ordering::Acquire)
    }

    /// Runs rerank on a blocking worker, lazily loading `QwenLlamaReranker` on demand.
    pub async fn rerank_docs(&self, query: &str, docs: &[String]) -> Result<Vec<(usize, f32)>> {
        let mut guard = Arc::clone(&self.reranker).lock_owned().await;
        if guard.is_none() {
            let factory = Arc::clone(&self.reranker_factory);
            let loaded = tokio::task::spawn_blocking(move || factory())
                .await
                .map_err(|e| anyhow!("Failed to initialize reranker: {e}"))??;
            *guard = Some(LoadedReranker {
                instance: loaded,
                last_used: Instant::now(),
            });
            self.reranker_loaded.store(true, Ordering::Release);
        }
        let query_owned = query.to_string();
        let docs_owned = docs.to_vec();
        tokio::task::spawn_blocking(move || {
            let entry = guard.as_mut().expect("reranker was just loaded");
            entry.last_used = Instant::now();
            entry.instance.rerank(&query_owned, &docs_owned)
        })
        .await
        .map_err(|e| anyhow!("Reranker worker thread failed: {e}"))?
    }

    /// Unloads the reranker if idle for at least `idle_limit`.
    pub async fn unload_reranker_if_idle(&self, idle_limit: Duration) -> bool {
        let mut guard = self.reranker.lock().await;
        if let Some(ref entry) = *guard {
            if entry.last_used.elapsed() >= idle_limit {
                *guard = None;
                self.reranker_loaded.store(false, Ordering::Release);
                tracing::info!("QwenLlamaReranker unloaded due to inactivity");
                return true;
            }
        }
        false
    }

    /// Unloads embedders idle for at least `idle_limit` (stopping any child llama-server).
    pub async fn unload_embedders_if_idle(&self, idle_limit: Duration) -> usize {
        let mut guard = self.embedders.write().await;
        let stale: Vec<String> = guard
            .iter()
            .filter(|(_, entry)| {
                let expired = entry
                    .last_used
                    .lock()
                    .map(|ts| ts.elapsed() >= idle_limit)
                    .unwrap_or(false);
                expired && entry.instance.try_lock().is_ok()
            })
            .map(|(k, _)| k.clone())
            .collect();
        let count = stale.len();
        for key in stale {
            if guard.remove(&key).is_some() {
                tracing::info!("Embedder '{key}' unloaded due to inactivity");
            }
        }
        count
    }

    /// Immediately unloads all cached embedders and the reranker during daemon shutdown.
    pub async fn shutdown_all(&self) {
        {
            let mut guard = self.embedders.write().await;
            guard.clear();
        }
        {
            let mut rr = self.reranker.lock().await;
            *rr = None;
            self.reranker_loaded.store(false, Ordering::Release);
        }
    }
}
