//! `smgrep-engine` — Motor unificado local (Etapa 1A + Etapa 1B):
//! - Lexical (`regex`, `files`)
//! - AST (`outline` 12 linguagens + Markdown via `tree-sitter-md`, chunker AST real)
//! - Semântico + Híbrido (Tantivy BM25 + Arroy/Heed LMDB + `mxbai-xsmall`/presets `ck` + `NeuralReranker` lazy)
//! - Leitura segura (`read`) e FileWatcher cross-platform (`watch`)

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
pub mod reranker;
pub mod search;
pub mod store;
pub mod suggest;
pub mod watch;

use anyhow::Result;
use async_trait::async_trait;
use smgrep_core::{
    CodeEngine, FileEntry, FilesOptions, IndexStatus, RegexMatch, RegexOptions, SearchHit,
    SearchOptions, SymbolOutline,
};
use embedder::{create_embedder, Embedder};
use models::DEFAULT_MODEL_ID;
use reranker::{NeuralReranker, Reranker};
use std::path::{Path, PathBuf};
use store::{
    index_status, index_workspace, IndexManifest, IndexOptions, IndexReport, INDEX_DIR_NAME,
};

/// Motor local por workspace (Etapas 1A + 1B).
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

    pub fn status_sync(&self) -> Result<IndexStatus> {
        index_status(&self.root)
    }

    /// Indexa o workspace com o modelo real (ONNX) informado (default: `mxbai-xsmall`).
    pub fn index_sync(&self, model_id: &str, opts: &IndexOptions) -> Result<IndexReport> {
        let spec = models::resolve_model_spec(model_id)?;
        if !opts.force && !opts.switch_model {
            let index_dir = self.root.join(INDEX_DIR_NAME);
            if let Some(manifest) = IndexManifest::load(&index_dir)? {
                if manifest.model_id != spec.id || manifest.dimensions != spec.dimensions {
                    anyhow::bail!(
                        "Mismatch de modelo no índice: o workspace foi indexado com '{}' ({}d), mas foi solicitado '{}' ({}d). Use --switch-model ou --force para reindexar do zero.",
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

    /// Indexa o workspace usando um embedder injetado (útil para testes determinísticos ou daemon).
    pub fn index_with_embedder(
        &self,
        embedder: &mut dyn Embedder,
        opts: &IndexOptions,
    ) -> Result<IndexReport> {
        index_workspace(&self.root, embedder, opts)
    }

    /// Busca híbrida usando o modelo gravado no manifesto do workspace e reranker lazy (só carrega se `opts.rerank`).
    pub fn search_sync(&self, query: &str, opts: &SearchOptions) -> Result<Vec<SearchHit>> {
        let index_dir = self.root.join(INDEX_DIR_NAME);
        let model_id = IndexManifest::load(&index_dir)?
            .map(|m| m.model_id)
            .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());
        let mut emb = create_embedder(&model_id)?;
        if opts.rerank {
            let mut rr = NeuralReranker::new()?;
            search::hybrid_search(&self.root, query, opts, emb.as_mut(), Some(&mut rr))
        } else {
            search::hybrid_search(&self.root, query, opts, emb.as_mut(), None)
        }
    }

    /// Busca híbrida com embedder e reranker injetados (testes determinísticos ou daemon quente).
    pub fn search_with_backends(
        &self,
        query: &str,
        opts: &SearchOptions,
        embedder: &mut dyn Embedder,
        reranker: Option<&mut dyn Reranker>,
    ) -> Result<Vec<SearchHit>> {
        search::hybrid_search(&self.root, query, opts, embedder, reranker)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::{chunk_file_content, ChunkerConfig};
    use crate::embedder::MockEmbedder;
    use crate::reranker::{rrf_fusion, MockReranker, DEFAULT_RRF_K};
    use std::fs;
    use tempfile::TempDir;

    fn setup_fixture() -> TempDir {
        let dir = TempDir::new().unwrap();
        let root = dir.path();

        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("docs")).unwrap();
        fs::create_dir_all(root.join("ignored_dir")).unwrap();
        fs::create_dir_all(root.join(".smgrep")).unwrap();

        fs::write(root.join(".gitignore"), "ignored_dir/\n*.log\n").unwrap();
        fs::write(root.join(".ckignore"), "secret_ck.txt\n").unwrap();
        fs::write(root.join(".smgrepignore"), "secret_demon.txt\n").unwrap();

        fs::write(
            root.join(".smgrep/internal.txt"),
            "needle inside smgrep",
        )
        .unwrap();
        fs::write(root.join("ignored_dir/skip.rs"), "fn should_not_match() {}").unwrap();
        fs::write(root.join("debug.log"), "needle in log").unwrap();
        fs::write(root.join("secret_ck.txt"), "needle in ckignore").unwrap();
        fs::write(root.join("secret_demon.txt"), "needle in smgrepignore").unwrap();

        fs::write(
            root.join("src/auth.rs"),
            r#"pub struct AuthService {
    secret: String,
}

impl AuthService {
    pub fn verify_token(&self, token: &str) -> bool {
        // needle: webhook verification
        !token.is_empty() && !self.secret.is_empty()
    }

    pub fn rotate_secret(&mut self, next: String) {
        self.secret = next;
    }

    pub fn revoke_session(&self, session_id: &str) -> bool {
        !session_id.is_empty()
    }
}

pub fn helper_fn(x: usize) -> usize {
    x + 1
}
"#,
        )
        .unwrap();

        fs::write(
            root.join("src/app.ts"),
            r#"export interface Session {
  id: string;
}

export class SessionManager {
  validate(token: string): boolean {
    return token.length > 0;
  }
}

export function createSession(id: string): Session {
  return { id };
}
"#,
        )
        .unwrap();

        fs::write(
            root.join("src/worker.py"),
            r#"class JobRunner:
    def run(self, job_id: str) -> bool:
        return bool(job_id)

def bootstrap() -> None:
    pass
"#,
        )
        .unwrap();

        fs::write(
            root.join("docs/ADR.md"),
            r#"# Arquitetura Local

Decisões principais do projeto.

## Isolamento de Licença GPL

O serena é GPL-3.0-or-later e roda apenas como processo externo via ponte MCP.

### Segurança de Leitura

Bloqueio de path traversal e symlinks fora da raiz do workspace.
"#,
        )
        .unwrap();

        dir
    }

    #[test]
    fn files_respects_gitignore_ckignore_smgrepignore_and_auto_ignores_smgrep() {
        let dir = setup_fixture();
        let engine = LocalEngine::new(dir.path()).unwrap();

        let all = engine
            .files_sync(&FilesOptions {
                glob: None,
                path: None,
                limit: 100,
            })
            .unwrap();
        let paths: Vec<&str> = all.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            vec!["docs/ADR.md", "src/app.ts", "src/auth.rs", "src/worker.py"]
        );
        assert!(paths
            .iter()
            .all(|p| !p.contains('\\') && !p.starts_with(".smgrep")));
    }

    #[test]
    fn regex_finds_matches_truncates_long_lines_and_respects_ignores() {
        let dir = setup_fixture();
        // Linha minificada > 240 caracteres
        fs::write(
            dir.path().join("src/minified.js"),
            format!("const needle_min = '{}';", "a".repeat(400)),
        )
        .unwrap();

        let engine = LocalEngine::new(dir.path()).unwrap();
        let hits = engine
            .regex_sync(
                "needle_min",
                &RegexOptions {
                    path: None,
                    glob: None,
                    case_insensitive: false,
                    limit: 10,
                },
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].text.chars().count() <= 240);
        assert!(hits[0].text.ends_with("..."));
    }

    #[test]
    fn outline_extracts_rust_ts_python_and_markdown_headings() {
        let dir = setup_fixture();
        let engine = LocalEngine::new(dir.path()).unwrap();

        let rs = engine.outline_sync("src/auth.rs").unwrap();
        assert!(rs
            .iter()
            .any(|s| s.kind == "method" && s.name == "verify_token"));

        let md = engine.outline_sync("docs/ADR.md").unwrap();
        let md_pairs: Vec<(&str, &str)> = md
            .iter()
            .map(|s| (s.kind.as_str(), s.name.as_str()))
            .collect();
        assert_eq!(
            md_pairs,
            vec![
                ("h1", "Arquitetura Local"),
                ("h2", "Isolamento de Licença GPL"),
                ("h3", "Segurança de Leitura"),
            ]
        );
    }

    #[test]
    fn ast_and_markdown_chunking_preserve_symbols_and_line_ranges() {
        let dir = setup_fixture();
        let rs_src = fs::read_to_string(dir.path().join("src/auth.rs")).unwrap();
        let rs_chunks = chunk_file_content("src/auth.rs", &rs_src, ChunkerConfig::default());
        assert_eq!(rs_chunks.len(), 1);
        assert!(rs_chunks[0].content.contains("verify_token"));
        assert!(rs_chunks[0].content.contains("helper_fn"));
        assert!(rs_chunks[0].symbol.is_some());

        let md_src = fs::read_to_string(dir.path().join("docs/ADR.md")).unwrap();
        let md_chunks = chunk_file_content("docs/ADR.md", &md_src, ChunkerConfig::default());
        assert_eq!(md_chunks.len(), 1);
        assert!(md_chunks[0].symbol.is_some());
        assert!(md_chunks[0].content.contains("GPL-3.0-or-later"));
    }

    #[test]
    fn rrf_fusion_combines_vector_and_bm25_ranks() {
        let vec_hits = vec![(10, 0.9), (20, 0.8), (30, 0.7)];
        let bm25_hits = vec![(20, 12.0), (10, 8.0), (40, 5.0)];
        let fused = rrf_fusion(&vec_hits, &bm25_hits, DEFAULT_RRF_K);
        // Chunk 10 e 20 aparecem em ambas as listas e lideram com empate (chunk_id menor desempata)
        assert_eq!(fused[0].chunk_id, 10);
        assert_eq!(fused[1].chunk_id, 20);
        assert!(fused[0].rrf_score > fused[2].rrf_score);
    }

    #[test]
    fn hybrid_search_per_file_content_flag_rerank_incremental_and_mismatch() {
        let dir = setup_fixture();
        // Remove arquivo temporário dentro de .smgrep antes de indexar
        let _ = fs::remove_dir_all(dir.path().join(".smgrep"));

        let engine = LocalEngine::new(dir.path()).unwrap();
        let mut emb = MockEmbedder::new("mock-xsmall", 32);

        // 1. Primeira indexação completa
        let r1 = engine
            .index_with_embedder(&mut emb, &IndexOptions::default())
            .unwrap();
        assert_eq!(r1.files_indexed, 4);
        assert_eq!(r1.files_skipped, 0);
        assert!(r1.total_chunks >= 4);

        let st = engine.status_sync().unwrap();
        assert!(st.ready);
        assert_eq!(st.model, "mock-xsmall");
        assert_eq!(st.dimensions, 32);
        assert_eq!(st.indexed_files, 4);
        assert!(st.index_size_bytes > 0);

        // 2. Segunda indexação sem alterações → incremental pula tudo
        let r2 = engine
            .index_with_embedder(&mut emb, &IndexOptions::default())
            .unwrap();
        assert_eq!(r2.files_indexed, 0);
        assert_eq!(r2.files_skipped, 4);

        // 3. Modificação de 1 arquivo → reindexa somente ele
        fs::write(
            dir.path().join("src/worker.py"),
            "def bootstrap_v2() -> None:\n    return None\n",
        )
        .unwrap();
        let r3 = engine
            .index_with_embedder(&mut emb, &IndexOptions::default())
            .unwrap();
        assert_eq!(r3.files_indexed, 1);
        assert_eq!(r3.files_skipped, 3);

        // 4. Detecção de mismatch de modelo bloqueia sem --switch-model / --force
        let mut other_emb = MockEmbedder::new("other-model", 64);
        let mismatch = engine.index_with_embedder(&mut other_emb, &IndexOptions::default());
        assert!(mismatch.is_err());
        assert!(mismatch
            .unwrap_err()
            .to_string()
            .contains("Mismatch de modelo"));

        // 5. Busca skim-first (`content: false` por padrão) + cap `per_file: 1`
        let hits_skim = engine
            .search_with_backends(
                "verify_token secret session",
                &SearchOptions {
                    per_file: 1,
                    limit: 5,
                    content: false,
                    ..SearchOptions::default()
                },
                &mut emb,
                None,
            )
            .unwrap();
        assert!(!hits_skim.is_empty());
        assert!(hits_skim.iter().all(|h| h.content.is_none()));
        let auth_count = hits_skim.iter().filter(|h| h.path == "src/auth.rs").count();
        assert!(auth_count <= 1);

        // 6. Busca com `content: true` + `--rerank` (MockReranker)
        let mut mock_rr = MockReranker;
        let hits_full = engine
            .search_with_backends(
                "isolamento licença GPL serena",
                &SearchOptions {
                    rerank: true,
                    content: true,
                    limit: 3,
                    ..SearchOptions::default()
                },
                &mut emb,
                Some(&mut mock_rr),
            )
            .unwrap();
        assert!(!hits_full.is_empty());
        assert_eq!(hits_full[0].path, "docs/ADR.md");
        assert!(hits_full[0]
            .content
            .as_deref()
            .unwrap()
            .contains("GPL-3.0-or-later"));
    }

    #[test]
    fn read_returns_exact_lines_and_blocks_traversal_and_symlinks() {
        let dir = setup_fixture();
        let outside = TempDir::new().unwrap();
        let secret_outside = outside.path().join("outside_secret.txt");
        fs::write(&secret_outside, "TOP_SECRET").unwrap();

        let engine = LocalEngine::new(dir.path()).unwrap();
        let snippet = engine.read_sync("src/auth.rs", 6, 8).unwrap();
        assert!(snippet.contains("pub fn verify_token"));

        assert!(engine.read_sync("../outside_secret.txt", 1, 5).is_err());
        assert!(engine
            .read_sync(secret_outside.to_str().unwrap(), 1, 5)
            .is_err());

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&secret_outside, dir.path().join("src/escape_link.txt"))
                .unwrap();
            assert!(engine.read_sync("src/escape_link.txt", 1, 5).is_err());
        }
    }

    #[test]
    fn watcher_starts_and_stops_cleanly_on_host_os() {
        let dir = setup_fixture();
        let mut watcher = watch::FileWatcher::new(dir.path().to_path_buf());
        watcher.start(100).unwrap();
        assert!(watcher.is_running());
        watcher.stop();
        assert!(!watcher.is_running());
    }

    #[test]
    fn incremental_add_edit_delete_preserves_chunk_id_alignment_and_ranking() {
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("src");
        fs::create_dir_all(&src).unwrap();

        fs::write(
            src.join("alpha.rs"),
            "/// Funcao inicial alpha
pub fn alpha_legacy_router() -> u32 { 1 }
",
        )
        .unwrap();
        fs::write(
            src.join("beta.rs"),
            "/// Funcao beta removivel
pub fn beta_ephemeral_worker() -> u32 { 2 }
",
        )
        .unwrap();
        fs::write(
            dir.path().join("NOTES.md"),
            "# Análise dos Repositórios de Referência

Notas curtas de arquitetura e contexto.
",
        )
        .unwrap();

        let engine = LocalEngine::new(dir.path()).unwrap();
        let mut emb = embedder::MockEmbedder::new("mxbai-xsmall", 64);

        let r1 = engine
            .index_with_embedder(&mut emb, &IndexOptions::default())
            .unwrap();
        assert_eq!(r1.files_indexed, 3);

        // 1) Editar alpha.rs, 2) Deletar beta.rs, 3) Adicionar gamma.rs com simbolo snake_case
        fs::write(
            src.join("alpha.rs"),
            "/// Funcao alpha atualizada
pub fn alpha_modern_dispatcher() -> u32 { 10 }
",
        )
        .unwrap();
        fs::remove_file(src.join("beta.rs")).unwrap();
        fs::write(
            src.join("gamma.rs"),
            "/// Protecao contra path traversal e symlinks
pub fn read_blocks_path_traversal_and_symlinks() -> bool { true }
",
        )
        .unwrap();

        let r2 = engine
            .index_with_embedder(&mut emb, &IndexOptions::default())
            .unwrap();
        assert_eq!(r2.files_indexed, 2);
        assert_eq!(r2.files_removed, 1);
        assert_eq!(r2.files_skipped, 1);

        // Busca pelo simbolo removido nao deve retornar beta.rs
        let opts = SearchOptions {
            limit: 5,
            ..Default::default()
        };
        let beta_hits = engine
            .search_with_backends("beta_ephemeral_worker", &opts, &mut emb, None)
            .unwrap();
        assert!(beta_hits.iter().all(|h| h.path != "src/beta.rs"));

        // Busca pelo simbolo novo com stopwords PT deve trazer src/gamma.rs em #1 (acima de NOTES.md)
        let gamma_hits = engine
            .search_with_backends(
                "bloqueio de path traversal e symlinks",
                &opts,
                &mut emb,
                None,
            )
            .unwrap();
        assert!(!gamma_hits.is_empty());
        assert_eq!(gamma_hits[0].path, "src/gamma.rs");
        assert_eq!(
            gamma_hits[0].symbol.as_deref(),
            Some("read_blocks_path_traversal_and_symlinks")
        );

        // Busca pelo simbolo editado em alpha.rs deve apontar para o novo simbolo, nao o antigo
        let alpha_hits = engine
            .search_with_backends("alpha_modern_dispatcher", &opts, &mut emb, None)
            .unwrap();
        assert_eq!(alpha_hits[0].path, "src/alpha.rs");
        assert_eq!(
            alpha_hits[0].symbol.as_deref(),
            Some("alpha_modern_dispatcher")
        );
    }
}
