//! `smgrep-engine` — Unified local code search engine:
//! - Lexical (`regex`, `files`)
//! - AST (`outline` across 13 code languages incl. Kotlin + Markdown via `tree-sitter-md`, coherent AST chunker)
//! - Semantic + Hybrid (Tantivy BM25 + Arroy/Heed LMDB + `embeddinggemma-2-q8-768` / `mxbai-xsmall` + opt-in visual & audio)
//! - Secure surgical reads (`read`) and cross-platform `FileWatcher` (`watch`)

pub mod audio;
pub mod brief;
pub mod chunker;
pub mod daemon;
pub mod embedder;
pub mod files;
pub mod git;
pub mod ignore_rules;
pub mod language;
pub mod lsp;
pub mod models;
pub mod outline;
pub mod patch;
pub mod read;
pub mod regex_search;
pub mod repo_config;
pub mod repo_map;
pub mod reranker;
pub mod search;
pub mod store;
pub mod suggest;
pub mod trust;
pub mod verify;
pub mod visual;
pub mod watch;

use anyhow::Result;
use async_trait::async_trait;
use embedder::{create_embedder, Embedder, LexOnlyEmbedder};
use models::DEFAULT_MODEL_ID;
use reranker::{QwenLlamaReranker, Reranker};
use smgrep_core::{
    CleanReport, CodeEngine, FileEntry, FilesOptions, IndexStatus, RegexMatch, RegexOptions,
    SearchHit, SearchMode, SearchOptions, SymbolOutline,
};
use std::path::{Path, PathBuf};
use store::{
    clean_workspace_index, index_status, index_workspace, resolve_index_model_id, IndexManifest,
    IndexOptions, IndexReport, INDEX_DIR_NAME,
};

/// Local per-workspace search and indexing engine.
pub struct LocalEngine {
    root: PathBuf,
}

impl LocalEngine {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self> {
        let raw = root.into();
        let canonical = raw.canonicalize()?;
        Ok(Self { root: canonical })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn regex_sync(&self, pattern: &str, opts: &RegexOptions) -> Result<Vec<RegexMatch>> {
        regex_search::regex_search(&self.root, pattern, opts)
    }

    pub fn files_sync(&self, opts: &FilesOptions) -> Result<Vec<FileEntry>> {
        files::list_files(&self.root, opts)
    }

    pub fn outline_sync(&self, path: &str) -> Result<Vec<SymbolOutline>> {
        outline::extract_outline(&self.root, path)
    }

    pub fn read_sync(&self, path: &str, start_line: usize, end_line: usize) -> Result<String> {
        read::read_lines(&self.root, path, start_line, end_line)
    }

    pub fn read_symbol_sync(
        &self,
        path: &str,
        symbol: &str,
        start_line: Option<usize>,
        max_lines: Option<usize>,
    ) -> Result<smgrep_core::ReadSymbolResult> {
        read::read_symbol(&self.root, path, symbol, start_line, max_lines)
    }

    pub fn init_sync(&self, force: bool) -> Result<repo_config::InitReport> {
        repo_config::init_workspace(&self.root, force)
    }

    pub fn repo_map_sync(
        &self,
        opts: &repo_map::RepoMapOptions,
    ) -> Result<repo_map::RepoMapResult> {
        repo_map::build_repo_map(&self.root, opts)
    }

    pub fn verify_sync(&self, opts: &verify::VerifyOptions) -> Result<verify::VerifyResult> {
        verify::run_verify(&self.root, opts)
    }

    pub fn status_sync(&self) -> Result<IndexStatus> {
        index_status(&self.root)
    }

    pub fn clean_sync(&self) -> Result<CleanReport> {
        clean_workspace_index(&self.root)
    }

    /// Indexes the workspace, preserving an existing manifest model when `explicit_model` is `None`.
    pub fn index_auto_sync(
        &self,
        explicit_model: Option<&str>,
        opts: &IndexOptions,
    ) -> Result<IndexReport> {
        let model_id = resolve_index_model_id(&self.root, explicit_model, opts.switch_model)?;
        self.index_sync(&model_id, opts)
    }

    /// Indexes the workspace using the specified embedding model preset.
    pub fn index_sync(&self, model_id: &str, opts: &IndexOptions) -> Result<IndexReport> {
        let spec = models::resolve_model_spec(model_id)?;
        if !opts.force && !opts.switch_model {
            let index_dir = self.root.join(INDEX_DIR_NAME);
            if let Some(manifest) = IndexManifest::load(&index_dir)? {
                if manifest.model_id != spec.id || manifest.dimensions != spec.dimensions {
                    anyhow::bail!(
                        "Model mismatch in index: workspace is indexed with '{}' ({}d), requested '{}' ({}d). Use --switch-model or --force to rebuild from scratch.",
                        manifest.model_id,
                        manifest.dimensions,
                        spec.id,
                        spec.dimensions
                    );
                }
            }
        }
        let mut emb = create_embedder(spec.id)?;
        index_workspace(&self.root, emb.as_mut(), opts)
    }

    /// Indexes the workspace with an injected embedder (for deterministic tests or daemon).
    pub fn index_with_embedder(
        &self,
        embedder: &mut dyn Embedder,
        opts: &IndexOptions,
    ) -> Result<IndexReport> {
        index_workspace(&self.root, embedder, opts)
    }

    /// Runs hybrid search using the model recorded in the workspace manifest and lazy Qwen3 reranker
    /// (falling back cleanly to stage-1 scores if model/GPU/llama-server is unavailable).
    pub fn search_sync(&self, query: &str, opts: &SearchOptions) -> Result<Vec<SearchHit>> {
        let index_dir = self.root.join(INDEX_DIR_NAME);
        let manifest = IndexManifest::load(&index_dir)?;
        let (model_id, dimensions) = manifest
            .as_ref()
            .map(|m| (m.model_id.clone(), m.dimensions))
            .unwrap_or_else(|| (DEFAULT_MODEL_ID.to_string(), 0));
        let mut emb: Box<dyn Embedder> = if opts.mode == SearchMode::Lex {
            Box::new(LexOnlyEmbedder::new(model_id, dimensions))
        } else {
            create_embedder(&model_id)?
        };
        if opts.rerank && opts.mode != SearchMode::Lex {
            match QwenLlamaReranker::new() {
                Ok(mut rr) => {
                    search::hybrid_search(&self.root, query, opts, emb.as_mut(), Some(&mut rr))
                }
                Err(err) => {
                    tracing::warn!(
                        "Qwen3 reranker unavailable ({err}); falling back without rerank"
                    );
                    search::hybrid_search(&self.root, query, opts, emb.as_mut(), None)
                }
            }
        } else {
            search::hybrid_search(&self.root, query, opts, emb.as_mut(), None)
        }
    }

    /// Runs hybrid search with injected embedder and reranker (deterministic tests or warm daemon).
    pub fn search_with_backends(
        &self,
        query: &str,
        opts: &SearchOptions,
        embedder: &mut dyn Embedder,
        reranker: Option<&mut dyn Reranker>,
    ) -> Result<Vec<SearchHit>> {
        search::hybrid_search(&self.root, query, opts, embedder, reranker)
    }

    /// Runs the paired `Sem` + `Hybrid` brief searches while embedding and scanning vectors once.
    pub fn search_brief_pair_sync(
        &self,
        query: &str,
        sem_opts: &SearchOptions,
        hybrid_opts: &SearchOptions,
    ) -> Result<(Vec<SearchHit>, Vec<SearchHit>)> {
        let index_dir = self.root.join(INDEX_DIR_NAME);
        let manifest = IndexManifest::load(&index_dir)?;
        let (model_id, _) = manifest
            .as_ref()
            .map(|m| (m.model_id.clone(), m.dimensions))
            .unwrap_or_else(|| (DEFAULT_MODEL_ID.to_string(), 0));
        let mut emb = create_embedder(&model_id)?;
        if sem_opts.rerank {
            match QwenLlamaReranker::new() {
                Ok(mut rr) => search::hybrid_search_pair_with_backends(
                    &self.root,
                    query,
                    sem_opts,
                    hybrid_opts,
                    emb.as_mut(),
                    Some(&mut rr),
                ),
                Err(err) => {
                    tracing::warn!(
                        "Qwen3 reranker unavailable ({err}); falling back without rerank"
                    );
                    search::hybrid_search_pair_with_backends(
                        &self.root,
                        query,
                        sem_opts,
                        hybrid_opts,
                        emb.as_mut(),
                        None,
                    )
                }
            }
        } else {
            search::hybrid_search_pair_with_backends(
                &self.root,
                query,
                sem_opts,
                hybrid_opts,
                emb.as_mut(),
                None,
            )
        }
    }

    /// Runs the paired `Sem` + `Hybrid` brief searches with injected warm backends.
    pub fn search_brief_pair_with_backends(
        &self,
        query: &str,
        sem_opts: &SearchOptions,
        hybrid_opts: &SearchOptions,
        embedder: &mut dyn Embedder,
        reranker: Option<&mut dyn Reranker>,
    ) -> Result<(Vec<SearchHit>, Vec<SearchHit>)> {
        search::hybrid_search_pair_with_backends(
            &self.root,
            query,
            sem_opts,
            hybrid_opts,
            embedder,
            reranker,
        )
    }
}

#[async_trait]
impl CodeEngine for LocalEngine {
    async fn regex(&self, pattern: &str, opts: RegexOptions) -> Result<Vec<RegexMatch>> {
        self.regex_sync(pattern, &opts)
    }

    async fn files(&self, opts: FilesOptions) -> Result<Vec<FileEntry>> {
        self.files_sync(&opts)
    }

    async fn search(&self, query: &str, opts: SearchOptions) -> Result<Vec<SearchHit>> {
        self.search_sync(query, &opts)
    }

    async fn outline(&self, path: &str) -> Result<Vec<SymbolOutline>> {
        self.outline_sync(path)
    }

    async fn read(&self, path: &str, start_line: usize, end_line: usize) -> Result<String> {
        self.read_sync(path, start_line, end_line)
    }

    async fn status(&self) -> Result<IndexStatus> {
        self.status_sync()
    }
}
