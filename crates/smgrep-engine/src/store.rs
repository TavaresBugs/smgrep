//! Persistent index storage under `<workspace>/.smgrep/`:
//! - `manifest.json` (model, dimensions, file hashes/mtimes, incremental indexing, mismatch detection)
//! - `fts/` (Tantivy BM25)
//! - `vectors.mdb/` (Arroy + Heed LMDB for cosine vectors and chunk metadata)

use crate::audio::{
    discover_audio_files, find_blocked_audio_extensions_in_smgrepignore, prepare_audio_file,
    AudioPrepareOutcome, AUDIO_KIND_CLIP,
};
use crate::chunker::{chunk_file_content, ChunkerConfig, CodeChunk, DEFAULT_MAX_CHUNK_CHARS};
use crate::embedder::{AudioEmbedRequest, Embedder, VisualEmbedRequest};
use crate::ignore_rules::build_walker;
use crate::models::{resolve_model_spec, DEFAULT_MODEL_ID};
use crate::repo_config::RepoConfig;
use crate::visual::{
    discover_visual_files, find_blocked_visual_extensions_in_smgrepignore, prepare_visual_file,
    VisualPrepareOutcome, VISUAL_KIND_IMAGE, VISUAL_KIND_PDF_PAGE,
};
use anyhow::{anyhow, bail, Context, Result};
use arroy::distances::Cosine;
use arroy::{Database as ArroyDatabase, Reader, Writer};
use heed::byteorder::BigEndian;
use heed::types::{Bytes, U32};
use heed::{Database, Env, EnvOpenOptions};
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use smgrep_core::{normalize_rel_path, CleanReport, IndexStatus};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};
use tantivy::collector::TopDocs;
use tantivy::directory::MmapDirectory;
use tantivy::query::QueryParser;
use tantivy::schema::{Field, NumericOptions, Schema, Value, STORED, STRING, TEXT};
use tantivy::{Index, IndexSettings, ReloadPolicy, TantivyDocument, Term};

pub const INDEX_DIR_NAME: &str = ".smgrep";
pub const MANIFEST_VERSION: u32 = 2;
pub const DEFAULT_LMDB_MAP_MB: usize = 512;
pub const EXACT_SCAN_MAX_VECTORS: usize = 20_000;

fn decode_chunk_path_borrowed(bytes: &[u8]) -> Result<&str> {
    bincode::deserialize::<&str>(bytes).context("Failed to deserialize chunk path prefix from LMDB")
}

fn parse_lmdb_map_size_bytes(raw: Option<&str>) -> usize {
    let mb = raw
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_LMDB_MAP_MB);
    mb.saturating_mul(1024 * 1024)
}

/// Returns the configured LMDB virtual map size in bytes (`SMGREP_LMDB_MAP_MB`, default `512` MiB).
pub fn lmdb_map_size_bytes() -> usize {
    parse_lmdb_map_size_bytes(std::env::var("SMGREP_LMDB_MAP_MB").ok().as_deref())
}

fn map_lmdb_write_error(
    err: impl std::fmt::Display,
    map_size_bytes: usize,
    context: &str,
) -> anyhow::Error {
    let msg = err.to_string();
    let lower = msg.to_ascii_lowercase();
    if lower.contains("mdb_map_full")
        || lower.contains("mapsize limit")
        || lower.contains("environment mapsize")
    {
        let cur_mb = (map_size_bytes / (1024 * 1024)).max(1);
        let suggested_mb = cur_mb.saturating_mul(2).max(1024);
        anyhow!(
            "LMDB index map size ({cur_mb} MiB) exceeded (MDB_MAP_FULL) during {context}. \
             Set SMGREP_LMDB_MAP_MB={suggested_mb} (or exclude generated/large files in .smgrepignore) and re-run `smgrep index --force`."
        )
    } else {
        anyhow!("Failed during {context}: {msg}")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileRecord {
    pub sha256: String,
    pub mtime_secs: u64,
    #[serde(default)]
    pub mtime_nanos: u32,
    pub size_bytes: u64,
    pub chunk_ids: Vec<u32>,
}

fn file_mtime_parts(meta: &fs::Metadata) -> (u64, u32) {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_secs(), d.subsec_nanos()))
        .unwrap_or((0, 0))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexManifest {
    pub version: u32,
    pub model_id: String,
    pub dimensions: usize,
    pub chunk_max_chars: usize,
    /// Whether split chunks were embedded with `SMGREP_EXP_CHUNK_HEADER` on.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub exp_chunk_header: bool,
    pub next_chunk_id: u32,
    pub files: BTreeMap<String, FileRecord>,
}

impl IndexManifest {
    pub fn new(model_id: &str, dimensions: usize) -> Self {
        Self {
            version: MANIFEST_VERSION,
            model_id: model_id.to_string(),
            dimensions,
            chunk_max_chars: DEFAULT_MAX_CHUNK_CHARS,
            exp_chunk_header: false,
            next_chunk_id: 1,
            files: BTreeMap::new(),
        }
    }

    pub fn load(index_dir: &Path) -> Result<Option<Self>> {
        let p = index_dir.join("manifest.json");
        if !p.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&p)
            .with_context(|| format!("Failed to read manifest: {}", p.display()))?;
        let manifest: Self = serde_json::from_str(&raw)
            .with_context(|| format!("Corrupted manifest at {}", p.display()))?;
        Ok(Some(manifest))
    }

    pub fn save(&self, index_dir: &Path) -> Result<()> {
        fs::create_dir_all(index_dir)?;
        let p = index_dir.join("manifest.json");
        let tmp = index_dir.join("manifest.json.tmp");
        let raw = serde_json::to_string_pretty(self)?;
        fs::write(&tmp, raw)?;
        fs::rename(&tmp, &p)?;
        Ok(())
    }

    pub fn total_chunks(&self) -> usize {
        self.files.values().map(|f| f.chunk_ids.len()).sum()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndexOptions {
    pub force: bool,
    pub switch_model: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexReport {
    pub model: String,
    pub dimensions: usize,
    pub files_indexed: usize,
    pub files_skipped: usize,
    pub files_removed: usize,
    pub chunks_added: usize,
    pub total_files: usize,
    pub total_chunks: usize,
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

pub struct HybridStore {
    index_dir: PathBuf,
    map_size_bytes: usize,
    env: Env,
    vectors: ArroyDatabase<Cosine>,
    chunks_db: Database<U32<BigEndian>, Bytes>,
    fts_index: Index,
    chunk_id_field: Field,
    path_field: Field,
    path_tokens_field: Option<Field>,
    symbol_field: Field,
    signature_field: Field,
    content_field: Field,
}

impl HybridStore {
    pub fn open(index_dir: &Path) -> Result<Self> {
        Self::open_with_map_size(index_dir, lmdb_map_size_bytes())
    }

    pub fn open_with_map_size(index_dir: &Path, map_size_bytes: usize) -> Result<Self> {
        fs::create_dir_all(index_dir)?;
        let lmdb_dir = index_dir.join("vectors.mdb");
        let fts_dir = index_dir.join("fts");
        fs::create_dir_all(&lmdb_dir)?;
        fs::create_dir_all(&fts_dir)?;

        let env = unsafe {
            EnvOpenOptions::new()
                .map_size(map_size_bytes)
                .max_dbs(4)
                .open(&lmdb_dir)
                .with_context(|| format!("Failed to open LMDB at {}", lmdb_dir.display()))?
        };

        let mut wtxn = env.write_txn()?;
        let vectors: ArroyDatabase<Cosine> = env.create_database(&mut wtxn, Some("vectors"))?;
        let chunks_db: Database<U32<BigEndian>, Bytes> =
            env.create_database(&mut wtxn, Some("chunks"))?;
        wtxn.commit()?;

        let mut schema_builder = Schema::builder();
        let chunk_id_field = schema_builder.add_u64_field(
            "chunk_id",
            NumericOptions::default().set_indexed().set_stored(),
        );
        let path_field = schema_builder.add_text_field("path", STRING | STORED);
        let path_tokens_field_default = schema_builder.add_text_field("path_tokens", TEXT);
        let symbol_field = schema_builder.add_text_field("symbol", TEXT);
        let signature_field = schema_builder.add_text_field("signature", TEXT);
        let content_field = schema_builder.add_text_field("content", TEXT);
        let schema = schema_builder.build();

        let fts_index = if fts_dir.join("meta.json").exists() {
            Index::open_in_dir(&fts_dir)?
        } else {
            let dir = MmapDirectory::open(&fts_dir)?;
            Index::create(dir, schema, IndexSettings::default())?
        };

        let active_schema = fts_index.schema();
        let chunk_id_field = active_schema
            .get_field("chunk_id")
            .unwrap_or(chunk_id_field);
        let path_field = active_schema.get_field("path").unwrap_or(path_field);
        let path_tokens_field = active_schema.get_field("path_tokens").ok().or_else(|| {
            if fts_dir.join("meta.json").exists() {
                None
            } else {
                Some(path_tokens_field_default)
            }
        });
        let symbol_field = active_schema.get_field("symbol").unwrap_or(symbol_field);
        let signature_field = active_schema
            .get_field("signature")
            .unwrap_or(signature_field);
        let content_field = active_schema.get_field("content").unwrap_or(content_field);

        Ok(Self {
            index_dir: index_dir.to_path_buf(),
            map_size_bytes,
            env,
            vectors,
            chunks_db,
            fts_index,
            chunk_id_field,
            path_field,
            path_tokens_field,
            symbol_field,
            signature_field,
            content_field,
        })
    }

    pub fn close(self) {
        let Self { env, .. } = self;
        env.prepare_for_closing().wait();
    }

    pub fn vector_search(&self, query_vec: &[f32], top_k: usize) -> Result<Vec<(u32, f32)>> {
        self.vector_search_filtered(query_vec, top_k, None)
    }

    pub fn bm25_search(&self, query_text: &str, top_k: usize) -> Result<Vec<(u32, f32)>> {
        if top_k == 0 || query_text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let reader = self
            .fts_index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        let searcher = reader.searcher();
        let mut fields = vec![self.content_field, self.symbol_field, self.signature_field];
        if let Some(ptf) = self.path_tokens_field {
            fields.push(ptf);
        }
        let mut parser = QueryParser::for_index(&self.fts_index, fields);
        parser.set_field_boost(self.symbol_field, 3.5);
        parser.set_field_boost(self.signature_field, 2.0);
        if let Some(ptf) = self.path_tokens_field {
            parser.set_field_boost(ptf, 2.0);
        }

        let sanitized = sanitize_bm25_query(query_text);
        if sanitized.is_empty() {
            return Ok(Vec::new());
        }
        let (query, _errs) = parser.parse_query_lenient(&sanitized);
        let top_docs = searcher.search(&query, &TopDocs::with_limit(top_k))?;

        let mut hits = Vec::with_capacity(top_docs.len());
        for (score, doc_addr) in top_docs {
            let doc: TantivyDocument = searcher.doc(doc_addr)?;
            if let Some(id) = doc.get_first(self.chunk_id_field).and_then(|v| v.as_u64()) {
                hits.push((id as u32, score));
            }
        }
        Ok(hits)
    }

    /// Returns the set of `chunk_id`s matching include (`dir/`) and exclude (`!dir/`) filters
    /// generically prior to Top-K truncation.
    pub fn chunk_ids_matching_filters(
        &self,
        patterns: &[String],
    ) -> Result<std::collections::HashSet<u32>> {
        let mut includes: Vec<(String, String, String)> = Vec::new();
        let mut excludes: Vec<(String, String, String)> = Vec::new();

        for raw in patterns {
            let trimmed_raw = raw.trim();
            if trimmed_raw.is_empty() {
                continue;
            }
            let (is_neg, body) = if let Some(rest) = trimmed_raw.strip_prefix('!') {
                (true, rest)
            } else {
                (false, trimmed_raw)
            };
            let norm = body
                .trim()
                .replace('\\', "/")
                .trim_start_matches("./")
                .trim_start_matches('/')
                .to_string();
            let trimmed = norm.trim_end_matches('/').to_string();
            if trimmed.is_empty() {
                continue;
            }
            let dir_prefix = format!("{trimmed}/");
            let entry = (norm, trimmed, dir_prefix);
            if is_neg {
                excludes.push(entry);
            } else {
                includes.push(entry);
            }
        }

        let mut matched = std::collections::HashSet::new();
        if includes.is_empty() && excludes.is_empty() {
            return Ok(matched);
        }

        let matches_any = |path: &str, list: &[(String, String, String)]| -> bool {
            list.iter()
                .any(|(_raw, trimmed, dir_prefix)| path == trimmed || path.starts_with(dir_prefix))
        };

        let rtxn = self.env.read_txn()?;
        for item in self.chunks_db.iter(&rtxn)? {
            let (id, bytes) = item?;
            let path = decode_chunk_path_borrowed(bytes)?;
            let ok_inc = includes.is_empty() || matches_any(path, &includes);
            let ok_exc = !matches_any(path, &excludes);
            if ok_inc && ok_exc {
                matched.insert(id);
            }
        }
        Ok(matched)
    }

    /// Returns the set of `chunk_id`s whose `path` matches the given prefix.
    pub fn chunk_ids_matching_prefix(
        &self,
        prefix: &str,
    ) -> Result<std::collections::HashSet<u32>> {
        let mut matched = std::collections::HashSet::new();
        let trimmed = prefix.trim_end_matches('/');
        if trimmed.is_empty() {
            return Ok(matched);
        }
        let dir_prefix = format!("{trimmed}/");
        let rtxn = self.env.read_txn()?;
        for item in self.chunks_db.iter(&rtxn)? {
            let (id, bytes) = item?;
            let path = decode_chunk_path_borrowed(bytes)?;
            if path == trimmed || path.starts_with(&dir_prefix) {
                matched.insert(id);
            }
        }
        Ok(matched)
    }

    /// Vector search with optional `chunk_id` pre-filter.
    /// For indexes up to 20,000 vectors, runs exact cosine scan over mmap LMDB
    /// (~2 ms, 100% recall without ANN approximation); larger indexes fall back to Arroy ANN.
    pub fn vector_search_filtered(
        &self,
        query_vec: &[f32],
        top_k: usize,
        allowed_ids: Option<&std::collections::HashSet<u32>>,
    ) -> Result<Vec<(u32, f32)>> {
        if top_k == 0 {
            return Ok(Vec::new());
        }
        if let Some(allowed) = allowed_ids {
            if allowed.is_empty() {
                return Ok(Vec::new());
            }
        }
        let rtxn = self.env.read_txn()?;
        let Ok(reader) = Reader::<Cosine>::open(&rtxn, 0, self.vectors) else {
            return Ok(Vec::new());
        };
        let total = reader.n_items() as usize;
        if total == 0 {
            return Ok(Vec::new());
        }

        // Explicit compact subset or full index <= 20k vectors -> exact 100%-recall cosine scan
        let q_norm: f32 = query_vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if q_norm <= 0.0 {
            return Ok(Vec::new());
        }

        if let Some(allowed) = allowed_ids {
            if allowed.len() <= 4096 {
                let mut scored = Vec::with_capacity(allowed.len());
                for &id in allowed {
                    if let Ok(Some(vec)) = reader.item_vector(&rtxn, id) {
                        let dot: f32 = query_vec.iter().zip(vec.iter()).map(|(a, b)| a * b).sum();
                        let v_norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
                        let sim = if v_norm > 0.0 {
                            (dot / (q_norm * v_norm)).max(0.0)
                        } else {
                            0.0
                        };
                        scored.push((id, sim));
                    }
                }
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                scored.truncate(top_k);
                return Ok(scored);
            }
        }

        if total <= EXACT_SCAN_MAX_VECTORS {
            let mut scored = Vec::with_capacity(total);
            for item in reader.iter(&rtxn)? {
                let (id, vec) = item?;
                if let Some(allowed) = allowed_ids {
                    if !allowed.contains(&id) {
                        continue;
                    }
                }
                let dot: f32 = query_vec.iter().zip(vec.iter()).map(|(a, b)| a * b).sum();
                let v_norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
                let sim = if v_norm > 0.0 {
                    (dot / (q_norm * v_norm)).max(0.0)
                } else {
                    0.0
                };
                scored.push((id, sim));
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            scored.truncate(top_k);
            return Ok(scored);
        }

        // Arroy ANN fallback for large repositories (> 20,000 chunks)
        let mut k = (top_k * 4).max(128).min(total);
        loop {
            let mut query = reader.nns(k);
            if let Some(sk) = NonZeroUsize::new((k * 8).max(2048)) {
                query.search_k(sk);
            }
            let raw = query.by_vector(&rtxn, query_vec)?;
            let filtered: Vec<(u32, f32)> = raw
                .into_iter()
                .filter(|(id, _)| allowed_ids.is_none_or(|a| a.contains(id)))
                .take(top_k)
                .map(|(id, dist)| (id, (1.0 - dist).max(0.0)))
                .collect();
            if filtered.len() >= top_k || k >= total {
                return Ok(filtered);
            }
            k = (k * 4).min(total);
        }
    }

    /// Lexical BM25 search with `chunk_id` set pre-filter (before Top-K truncation).
    pub fn bm25_search_filtered(
        &self,
        query_text: &str,
        top_k: usize,
        allowed_ids: Option<&std::collections::HashSet<u32>>,
    ) -> Result<Vec<(u32, f32)>> {
        let Some(allowed) = allowed_ids else {
            return self.bm25_search(query_text, top_k);
        };
        if top_k == 0 || query_text.trim().is_empty() || allowed.is_empty() {
            return Ok(Vec::new());
        }
        let reader = self
            .fts_index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        let searcher = reader.searcher();
        let total_docs = searcher.num_docs() as usize;
        if total_docs == 0 {
            return Ok(Vec::new());
        }

        let mut fields = vec![self.content_field, self.symbol_field, self.signature_field];
        if let Some(ptf) = self.path_tokens_field {
            fields.push(ptf);
        }
        let mut parser = QueryParser::for_index(&self.fts_index, fields);
        parser.set_field_boost(self.symbol_field, 3.5);
        parser.set_field_boost(self.signature_field, 2.0);
        if let Some(ptf) = self.path_tokens_field {
            parser.set_field_boost(ptf, 2.0);
        }

        let sanitized = sanitize_bm25_query(query_text);
        if sanitized.is_empty() {
            return Ok(Vec::new());
        }
        let (query, _errs) = parser.parse_query_lenient(&sanitized);
        let top_docs = searcher.search(&query, &TopDocs::with_limit(total_docs))?;

        let mut hits = Vec::with_capacity(top_k);
        for (score, doc_addr) in top_docs {
            let doc: TantivyDocument = searcher.doc(doc_addr)?;
            if let Some(id) = doc.get_first(self.chunk_id_field).and_then(|v| v.as_u64()) {
                let cid = id as u32;
                if allowed.contains(&cid) {
                    hits.push((cid, score));
                    if hits.len() >= top_k {
                        break;
                    }
                }
            }
        }
        Ok(hits)
    }

    pub fn get_chunk(&self, chunk_id: u32) -> Result<Option<CodeChunk>> {
        let rtxn = self.env.read_txn()?;
        let Some(bytes) = self.chunks_db.get(&rtxn, &chunk_id)? else {
            return Ok(None);
        };
        let chunk: CodeChunk = bincode::deserialize(bytes)?;
        Ok(Some(chunk))
    }

    pub fn index_dir(&self) -> &Path {
        &self.index_dir
    }
}

struct DiscoveredInputs {
    current_files: HashMap<String, PathBuf>,
    visual_files: Vec<(String, PathBuf)>,
    audio_files: Vec<(String, PathBuf)>,
    visual_rel_set: HashSet<String>,
    audio_rel_set: HashSet<String>,
}

struct MediaQueues {
    visual: Vec<(String, PathBuf)>,
    audio: Vec<(String, PathBuf)>,
}

struct MediaFileInput {
    sha: String,
    mtime_secs: u64,
    mtime_nanos: u32,
    size_bytes: u64,
}

fn is_exp_chunk_header_enabled() -> bool {
    std::env::var("SMGREP_EXP_CHUNK_HEADER")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
}

fn clip_utf8_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    s.chars().take(max_chars).collect()
}

fn strip_comment_prefix(line: &str) -> &str {
    let t = line.trim();
    for pfx in [
        "///", "//!", "//", "/**", "/*", "*/", "*", "#", "\"\"\"", "'''",
    ] {
        if let Some(rest) = t.strip_prefix(pfx) {
            return rest.trim_end_matches("*/").trim();
        }
    }
    t
}

fn collect_leading_doc_head(lines: &[&str], sym_start_1based: usize) -> Option<String> {
    let end_idx = sym_start_1based.saturating_sub(1).min(lines.len());
    let floor = end_idx.saturating_sub(25);
    let mut collected = Vec::new();
    let mut idx = end_idx;
    while idx > floor {
        idx -= 1;
        let t = lines[idx].trim();
        if t.is_empty() {
            break;
        }
        let is_doc_line = t.starts_with("//")
            || t.starts_with("/*")
            || t.starts_with('*')
            || t.ends_with("*/")
            || t.starts_with('#')
            || t.starts_with("\"\"\"")
            || t.starts_with("'''");
        if !is_doc_line {
            break;
        }
        collected.push(lines[idx]);
    }
    collected.reverse();
    let mut doc_lines = Vec::new();
    let mut char_sum = 0usize;
    for raw in collected {
        let cleaned = strip_comment_prefix(raw);
        if cleaned.is_empty() || cleaned.starts_with('@') || cleaned.starts_with("#[") {
            continue;
        }
        if doc_lines.len() >= 3 || char_sum >= 240 {
            break;
        }
        let remain = 240 - char_sum;
        let clipped = clip_utf8_chars(cleaned, remain);
        char_sum += clipped.chars().count() + 1;
        doc_lines.push(clipped);
    }
    if doc_lines.is_empty() {
        None
    } else {
        Some(doc_lines.join("\n"))
    }
}

/// Builds opt-in embedding headers (name + signature + opening doc comment) exclusively for
/// continuation chunks (`ch.start_line > sym.start_line`) of split functions/methods.
fn build_split_chunk_embed_headers(
    rel_path: &str,
    source: &str,
    chunks: &[CodeChunk],
) -> Vec<Option<(String, String)>> {
    let lang = crate::language::Language::from_path(Path::new(rel_path));
    let symbols = crate::outline::extract_outline_from_str(lang, source).unwrap_or_default();
    let callables: Vec<_> = symbols
        .iter()
        .filter(|s| {
            matches!(s.kind.as_str(), "function" | "method")
                && s.end_line >= s.start_line
                && !s.name.trim().is_empty()
        })
        .collect();
    let lines: Vec<&str> = source.lines().collect();

    chunks
        .iter()
        .map(|ch| {
            let sym = callables
                .iter()
                .filter(|s| s.start_line <= ch.start_line && s.end_line >= ch.end_line)
                .min_by_key(|s| s.end_line.saturating_sub(s.start_line))
                .or_else(|| {
                    let cs = ch.symbol.as_deref()?;
                    callables
                        .iter()
                        .filter(|s| {
                            s.name == cs
                                && s.start_line <= ch.end_line
                                && s.end_line >= ch.start_line
                        })
                        .min_by_key(|s| s.end_line.saturating_sub(s.start_line))
                })?;
            if ch.start_line <= sym.start_line {
                return None;
            }
            let raw_sig = sym
                .signature
                .as_deref()
                .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("{} {}", sym.kind, sym.name));
            let sig_norm = if raw_sig.contains(&sym.name) {
                raw_sig
            } else {
                format!("{}: {raw_sig}", sym.name)
            };
            let sig_line = clip_utf8_chars(&sig_norm, 220);
            let header = match collect_leading_doc_head(&lines, sym.start_line) {
                Some(doc) => format!("{doc}\n{sig_line}"),
                None => sig_line,
            };
            Some((sym.name.clone(), header))
        })
        .collect()
}

#[derive(Default)]
struct StagedIndexBatch {
    ids_to_delete: Vec<u32>,
    staged_chunks: Vec<(u32, CodeChunk)>,
    staged_embed_headers: Vec<Option<(String, String)>>,
    staged_extra_symbols: HashMap<u32, Vec<String>>,
    embeddings: Vec<Vec<f32>>,
    new_records: Vec<(String, FileRecord)>,
    files_indexed: usize,
    files_skipped: usize,
    files_removed: usize,
    manifest_dirty: bool,
    warnings: Vec<String>,
}

fn allocate_chunk_id(manifest: &mut IndexManifest) -> u32 {
    let id = manifest.next_chunk_id;
    manifest.next_chunk_id = manifest.next_chunk_id.wrapping_add(1).max(1);
    id
}

fn push_warn(warnings: &mut Vec<String>, msg: String) {
    tracing::warn!("{msg}");
    warnings.push(msg);
}

fn warn_blocked_extensions(section: &str, blocked_exts: &[String], warnings: &mut Vec<String>) {
    if blocked_exts.is_empty() {
        return;
    }
    let formatted = blocked_exts
        .iter()
        .map(|e| format!("*.{e}"))
        .collect::<Vec<_>>()
        .join(", ");
    push_warn(
        warnings,
        format!(
            ".smgrepignore blocks configured [{section}] extension(s) ({formatted}); remove those rules or add `!path/*.ext` if you want them indexed."
        ),
    );
}

fn warn_missing_tool_sample(
    media_noun: &str,
    tool_display: &str,
    install_hint: &str,
    skipped: &[String],
    warnings: &mut Vec<String>,
) {
    if skipped.is_empty() {
        return;
    }
    let sample = skipped
        .iter()
        .take(3)
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");
    push_warn(
        warnings,
        format!(
            "Skipped {} {media_noun} file(s) because {tool_display} is not installed; install {install_hint} (e.g. {sample}).",
            skipped.len()
        ),
    );
}

fn backfill_record_metadata(
    rec: &mut FileRecord,
    mtime_secs: u64,
    mtime_nanos: u32,
    size_bytes: u64,
) -> bool {
    if rec.mtime_secs != mtime_secs
        || rec.mtime_nanos != mtime_nanos
        || rec.size_bytes != size_bytes
    {
        rec.mtime_secs = mtime_secs;
        rec.mtime_nanos = mtime_nanos;
        rec.size_bytes = size_bytes;
        true
    } else {
        false
    }
}

fn inspect_media_file(
    manifest: &mut IndexManifest,
    rel: &str,
    abs_path: &Path,
    max_bytes: u64,
    batch: &mut StagedIndexBatch,
) -> Option<MediaFileInput> {
    let meta = fs::metadata(abs_path).ok()?;
    let size_bytes = meta.len();
    if size_bytes == 0 || size_bytes > max_bytes {
        return None;
    }
    let (mtime_secs, mtime_nanos) = file_mtime_parts(&meta);
    let raw_bytes = fs::read(abs_path).ok()?;
    let sha = sha256_hex(&raw_bytes);
    if let Some(prev) = manifest.files.get_mut(rel) {
        if prev.sha256 == sha {
            if backfill_record_metadata(prev, mtime_secs, mtime_nanos, size_bytes) {
                batch.manifest_dirty = true;
            }
            batch.files_skipped += 1;
            return None;
        }
    }
    Some(MediaFileInput {
        sha,
        mtime_secs,
        mtime_nanos,
        size_bytes,
    })
}

fn merge_media_embeddings(
    modality: &str,
    records: Vec<(String, FileRecord)>,
    chunks: Vec<(u32, CodeChunk)>,
    ids_to_delete: Vec<u32>,
    embed_res: Result<Vec<Vec<f32>>>,
    batch: &mut StagedIndexBatch,
) {
    let expected_chunks = chunks.len();
    let files_count = records.len();
    match embed_res {
        Ok(vecs) if vecs.len() == expected_chunks => {
            batch.files_indexed += files_count;
            batch.ids_to_delete.extend(ids_to_delete);
            batch.new_records.extend(records);
            batch.staged_chunks.extend(chunks);
            batch.embeddings.extend(vecs);
        }
        Ok(vecs) => push_warn(
            &mut batch.warnings,
            format!(
                "Skipped {files_count} {modality} file(s): {modality} embedding count ({}) mismatched {modality} chunk count ({expected_chunks})",
                vecs.len()
            ),
        ),
        Err(err) => push_warn(
            &mut batch.warnings,
            format!(
                "Skipped {files_count} {modality} file(s): multimodal {modality} embedding failed ({err}); code index was preserved."
            ),
        ),
    }
}

fn make_temp_sibling_dir(index_dir: &Path, label: &str) -> PathBuf {
    let parent = index_dir.parent().unwrap_or_else(|| Path::new("."));
    let base = index_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(INDEX_DIR_NAME);
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    parent.join(format!("{base}.{label}-{pid}-{nanos}"))
}

fn close_lmdb_handle(index_dir: &Path) {
    let lmdb_dir = index_dir.join("vectors.mdb");
    if lmdb_dir.is_dir() {
        let open_res = unsafe {
            EnvOpenOptions::new()
                .map_size(lmdb_map_size_bytes())
                .max_dbs(4)
                .open(&lmdb_dir)
        };
        match open_res {
            Ok(env) => env.prepare_for_closing().wait(),
            Err(heed::Error::BadOpenOptions { env, .. }) => env.prepare_for_closing().wait(),
            Err(_) => {}
        }
    }
}

fn swap_index_dir(live_dir: &Path, staging_dir: &Path) -> Result<()> {
    if !live_dir.exists() {
        fs::rename(staging_dir, live_dir).with_context(|| {
            format!(
                "Failed to promote staging index {} to {}",
                staging_dir.display(),
                live_dir.display()
            )
        })?;
        return Ok(());
    }

    close_lmdb_handle(live_dir);
    let backup_dir = make_temp_sibling_dir(live_dir, "backup");
    fs::rename(live_dir, &backup_dir).with_context(|| {
        format!(
            "Failed to move existing index {} to backup {}",
            live_dir.display(),
            backup_dir.display()
        )
    })?;

    if let Err(err) = fs::rename(staging_dir, live_dir) {
        let _ = fs::rename(&backup_dir, live_dir);
        return Err(err).with_context(|| {
            format!(
                "Failed to promote staging index {} to {} (previous index restored)",
                staging_dir.display(),
                live_dir.display()
            )
        });
    }

    let _ = fs::remove_dir_all(&backup_dir);
    Ok(())
}

fn open_index_for_write(
    canon_root: &Path,
    embedder: &dyn Embedder,
    needs_rebuild: bool,
    map_size_bytes: usize,
) -> Result<(PathBuf, PathBuf, bool, HybridStore, IndexManifest)> {
    let index_dir = canon_root.join(INDEX_DIR_NAME);
    let existing_manifest = IndexManifest::load(&index_dir)?;

    if let Some(ref existing) = existing_manifest {
        if (existing.model_id != embedder.model_id()
            || existing.dimensions != embedder.dimensions())
            && !needs_rebuild
        {
            bail!(
                "Model mismatch detected in index at {}: current index uses '{}' ({}d), requested '{}' ({}d). Use `--switch-model` or `--force` to rebuild from scratch.",
                index_dir.display(),
                existing.model_id,
                existing.dimensions,
                embedder.model_id(),
                embedder.dimensions()
            );
        }
    }

    let is_staged = needs_rebuild && index_dir.exists();
    let work_dir = if is_staged {
        make_temp_sibling_dir(&index_dir, "staging")
    } else {
        index_dir.clone()
    };

    let manifest = if needs_rebuild {
        IndexManifest::new(embedder.model_id(), embedder.dimensions())
    } else {
        existing_manifest
            .unwrap_or_else(|| IndexManifest::new(embedder.model_id(), embedder.dimensions()))
    };

    let store = HybridStore::open_with_map_size(&work_dir, map_size_bytes)?;
    Ok((index_dir, work_dir, is_staged, store, manifest))
}

fn discover_workspace_inputs(canon_root: &Path, repo_cfg: &RepoConfig) -> DiscoveredInputs {
    let visual_files = if repo_cfg.visual.enabled {
        discover_visual_files(canon_root, &repo_cfg.visual)
    } else {
        Vec::new()
    };
    let visual_rel_set: HashSet<String> = visual_files.iter().map(|(r, _)| r.clone()).collect();

    let audio_files = if repo_cfg.audio.enabled {
        discover_audio_files(canon_root, &repo_cfg.audio)
    } else {
        Vec::new()
    };
    let audio_rel_set: HashSet<String> = audio_files.iter().map(|(r, _)| r.clone()).collect();

    let walker = build_walker(canon_root, canon_root).build();
    let mut current_files: HashMap<String, PathBuf> = HashMap::new();
    for dent in walker.flatten() {
        let Some(ft) = dent.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let path = dent.path();
        if let Ok(rel) = normalize_rel_path(canon_root, path) {
            if !rel.is_empty() && !visual_rel_set.contains(&rel) && !audio_rel_set.contains(&rel) {
                current_files.insert(rel, path.to_path_buf());
            }
        }
    }

    DiscoveredInputs {
        current_files,
        visual_files,
        audio_files,
        visual_rel_set,
        audio_rel_set,
    }
}

fn remove_manifest_entry_if_present(
    manifest: &mut IndexManifest,
    rel: &str,
    batch: &mut StagedIndexBatch,
) {
    if let Some(rec) = manifest.files.remove(rel) {
        batch.ids_to_delete.extend(rec.chunk_ids);
        batch.files_removed += 1;
        batch.manifest_dirty = true;
    }
}

fn sync_code_files(
    inputs: DiscoveredInputs,
    manifest: &mut IndexManifest,
    embedder: &mut dyn Embedder,
    chunk_mode: Option<crate::chunker::ChunkMode>,
    batch: &mut StagedIndexBatch,
) -> Result<MediaQueues> {
    let DiscoveredInputs {
        current_files,
        visual_files,
        audio_files,
        visual_rel_set,
        audio_rel_set,
    } = inputs;

    let removed_paths: Vec<String> = manifest
        .files
        .keys()
        .filter(|p| {
            !current_files.contains_key(*p)
                && !visual_rel_set.contains(*p)
                && !audio_rel_set.contains(*p)
        })
        .cloned()
        .collect();

    for rel in removed_paths {
        if let Some(rec) = manifest.files.remove(&rel) {
            batch.ids_to_delete.extend(rec.chunk_ids);
            batch.files_removed += 1;
            batch.manifest_dirty = true;
        }
    }

    let mut chunker_cfg = ChunkerConfig::from_env();
    if let Some(mode) = chunk_mode {
        chunker_cfg.mode = mode;
    }
    let env_chunk_header = is_exp_chunk_header_enabled();
    if manifest.files.is_empty() {
        if manifest.exp_chunk_header != env_chunk_header {
            manifest.exp_chunk_header = env_chunk_header;
            batch.manifest_dirty = true;
        }
    } else if manifest.exp_chunk_header != env_chunk_header {
        let state = |on: bool| if on { "on" } else { "off" };
        push_warn(
            &mut batch.warnings,
            format!(
                "Index was built with SMGREP_EXP_CHUNK_HEADER {} and stays that way (now {} in the environment); run `smgrep index --force` to rebuild it.",
                state(manifest.exp_chunk_header),
                state(env_chunk_header)
            ),
        );
    }
    if manifest.files.is_empty() {
        if manifest.chunk_max_chars != chunker_cfg.max_chunk_chars {
            manifest.chunk_max_chars = chunker_cfg.max_chunk_chars;
            batch.manifest_dirty = true;
        }
    } else if manifest.chunk_max_chars != chunker_cfg.max_chunk_chars {
        push_warn(
            &mut batch.warnings,
            format!(
                "Index chunk_max_chars ({}) differs from active setting ({}); run `smgrep index --force` to rebuild uniformly.",
                manifest.chunk_max_chars, chunker_cfg.max_chunk_chars
            ),
        );
    }

    let mut sorted_paths: Vec<(String, PathBuf)> = current_files.into_iter().collect();
    sorted_paths.sort_by(|a, b| a.0.cmp(&b.0));

    let mut files_to_process: Vec<(String, String, u64, u32, u64, String)> = Vec::new();
    for (rel, abs_path) in sorted_paths {
        let Ok(meta) = fs::metadata(&abs_path) else {
            continue;
        };
        let size_bytes = meta.len();
        if size_bytes == 0 || size_bytes > 2 * 1024 * 1024 {
            remove_manifest_entry_if_present(manifest, &rel, batch);
            continue;
        }
        let (mtime_secs, mtime_nanos) = file_mtime_parts(&meta);
        let Ok(bytes) = fs::read(&abs_path) else {
            continue;
        };
        if bytes.iter().take(8192).any(|&b| b == 0) {
            remove_manifest_entry_if_present(manifest, &rel, batch);
            continue;
        }
        let Ok(content) = String::from_utf8(bytes) else {
            remove_manifest_entry_if_present(manifest, &rel, batch);
            continue;
        };
        let sha = sha256_hex(content.as_bytes());
        if let Some(prev) = manifest.files.get_mut(&rel) {
            if prev.sha256 == sha {
                if backfill_record_metadata(prev, mtime_secs, mtime_nanos, size_bytes) {
                    batch.manifest_dirty = true;
                }
                batch.files_skipped += 1;
                continue;
            }
            batch.ids_to_delete.extend(prev.chunk_ids.iter().copied());
        }
        files_to_process.push((rel, sha, mtime_secs, mtime_nanos, size_bytes, content));
    }

    let exp_chunk_header = manifest.exp_chunk_header;
    for (rel, sha, mtime_secs, mtime_nanos, size_bytes, content) in &files_to_process {
        let chunks = chunk_file_content(rel, content, chunker_cfg);
        let embed_headers = if exp_chunk_header {
            build_split_chunk_embed_headers(rel, content, &chunks)
        } else {
            Vec::new()
        };
        let single_chunk_extras = if chunks.len() == 1 {
            let primary = chunks[0].symbol.as_deref();
            let lang = crate::language::Language::from_path(Path::new(rel));
            crate::outline::extract_outline_from_str(lang, content)
                .ok()
                .map(|syms| {
                    let mut extras = Vec::new();
                    for s in syms {
                        if primary == Some(s.name.as_str()) {
                            continue;
                        }
                        if !extras.contains(&s.name) {
                            extras.push(s.name);
                            if extras.len() >= 64 {
                                break;
                            }
                        }
                    }
                    extras
                })
                .filter(|v| !v.is_empty())
        } else {
            None
        };
        let mut chunk_ids = Vec::with_capacity(chunks.len());
        for (idx, ch) in chunks.into_iter().enumerate() {
            let id = allocate_chunk_id(manifest);
            chunk_ids.push(id);
            if let Some(ref extras) = single_chunk_extras {
                batch.staged_extra_symbols.insert(id, extras.clone());
            }
            if exp_chunk_header {
                batch
                    .staged_embed_headers
                    .push(embed_headers.get(idx).cloned().flatten());
            }
            batch.staged_chunks.push((id, ch));
        }
        batch.new_records.push((
            rel.clone(),
            FileRecord {
                sha256: sha.clone(),
                mtime_secs: *mtime_secs,
                mtime_nanos: *mtime_nanos,
                size_bytes: *size_bytes,
                chunk_ids,
            },
        ));
    }

    let use_gemma2_title_doc = embedder.model_id().starts_with("embeddinggemma-2");
    let texts_to_embed: Vec<String> = batch
        .staged_chunks
        .iter()
        .enumerate()
        .map(|(idx, (_, ch))| {
            let exp_hdr = batch.staged_embed_headers.get(idx).and_then(Option::as_ref);
            match (use_gemma2_title_doc, exp_hdr) {
                (true, Some((sym_name, hdr))) => {
                    format!(
                        "title: {} :: {} | text: {}\n...\n{}",
                        ch.path, sym_name, hdr, ch.content
                    )
                }
                (true, None) => format!("title: {} | text: {}", ch.path, ch.content),
                (false, Some((_, hdr))) => {
                    format!("File: {}\n{}\n...\n{}", ch.path, hdr, ch.content)
                }
                (false, None) => format_chunk_for_embedding(ch),
            }
        })
        .collect();
    let embeddings = if texts_to_embed.is_empty() {
        Vec::new()
    } else {
        embedder.embed_documents(&texts_to_embed)?
    };

    if embeddings.len() != batch.staged_chunks.len() {
        bail!(
            "Embedding count ({}) mismatched chunk count ({})",
            embeddings.len(),
            batch.staged_chunks.len()
        );
    }

    batch.files_indexed += files_to_process.len();
    batch.embeddings = embeddings;
    Ok(MediaQueues {
        visual: visual_files,
        audio: audio_files,
    })
}

fn sync_visual_index(
    canon_root: &Path,
    repo_cfg: &RepoConfig,
    visual_files: &[(String, PathBuf)],
    manifest: &mut IndexManifest,
    embedder: &mut dyn Embedder,
    batch: &mut StagedIndexBatch,
) {
    if repo_cfg.visual.enabled {
        let blocked = find_blocked_visual_extensions_in_smgrepignore(canon_root, &repo_cfg.visual);
        warn_blocked_extensions("visual", &blocked, &mut batch.warnings);
    }
    if visual_files.is_empty() {
        return;
    }
    if !embedder.supports_visual() {
        push_warn(
            &mut batch.warnings,
            format!(
                "Skipped {} visual file(s): active model '{}' does not support multimodal visual indexing (switch to default GPU preset embeddinggemma-2-q8-768).",
                visual_files.len(),
                embedder.model_id()
            ),
        );
        return;
    }

    const MAX_VISUAL_FILE_BYTES: u64 = 64 * 1024 * 1024;
    let mut staged_visual_chunks: Vec<(u32, CodeChunk)> = Vec::new();
    let mut visual_requests: Vec<VisualEmbedRequest> = Vec::new();
    let mut visual_records: Vec<(String, FileRecord)> = Vec::new();
    let mut visual_ids_to_delete: Vec<u32> = Vec::new();
    let mut skipped_missing_pdfs: Vec<String> = Vec::new();

    for (rel, abs_path) in visual_files {
        let Some(input) = inspect_media_file(manifest, rel, abs_path, MAX_VISUAL_FILE_BYTES, batch)
        else {
            continue;
        };

        let is_pdf = crate::repo_config::VisualConfig::is_pdf(abs_path);
        match prepare_visual_file(abs_path, &repo_cfg.visual) {
            Ok(VisualPrepareOutcome::Ready {
                pages,
                truncated_total_pages,
            }) => {
                if let Some(total) = truncated_total_pages {
                    let detail = if total > 0 {
                        format!(
                            "PDF '{rel}' truncated: indexed {} of {total} pages (capped by [visual].max_pdf_pages = {}).",
                            pages.len(),
                            repo_cfg.visual.max_pdf_pages
                        )
                    } else {
                        format!(
                            "PDF '{rel}' truncated to {} pages (capped by [visual].max_pdf_pages = {}).",
                            pages.len(),
                            repo_cfg.visual.max_pdf_pages
                        )
                    };
                    push_warn(&mut batch.warnings, detail);
                }
                if let Some(prev) = manifest.files.get(rel) {
                    visual_ids_to_delete.extend(prev.chunk_ids.iter().copied());
                }
                let mut chunk_ids = Vec::with_capacity(pages.len());
                for p in pages {
                    let id = allocate_chunk_id(manifest);
                    chunk_ids.push(id);
                    let dims_label = format!("{}x{}", p.width, p.height);
                    let (kind, symbol) = if is_pdf {
                        (
                            VISUAL_KIND_PDF_PAGE,
                            format!("page {}/{}", p.page, p.total_pages),
                        )
                    } else {
                        (VISUAL_KIND_IMAGE, dims_label.clone())
                    };
                    staged_visual_chunks.push((
                        id,
                        CodeChunk {
                            path: rel.clone(),
                            start_line: p.page,
                            end_line: p.total_pages,
                            symbol: Some(symbol),
                            kind: Some(kind.to_string()),
                            signature: Some(dims_label),
                            content: String::new(),
                        },
                    ));
                    visual_requests.push(VisualEmbedRequest {
                        descriptor: format!(
                            "{rel} page {} {} {}x{}",
                            p.page, p.total_pages, p.width, p.height
                        ),
                        data_url: p.data_url,
                    });
                }
                visual_records.push((
                    rel.clone(),
                    FileRecord {
                        sha256: input.sha,
                        mtime_secs: input.mtime_secs,
                        mtime_nanos: input.mtime_nanos,
                        size_bytes: input.size_bytes,
                        chunk_ids,
                    },
                ));
            }
            Ok(VisualPrepareOutcome::SkippedBelowMinDimensions { .. }) => {
                if let Some(prev) = manifest.files.remove(rel) {
                    batch.ids_to_delete.extend(prev.chunk_ids);
                    batch.files_removed += 1;
                    batch.manifest_dirty = true;
                }
            }
            Ok(VisualPrepareOutcome::SkippedMissingPdftoppm) => {
                skipped_missing_pdfs.push(rel.clone());
            }
            Ok(VisualPrepareOutcome::SkippedEmpty) => {}
            Err(err) => push_warn(
                &mut batch.warnings,
                format!("Skipped corrupted/unreadable visual file '{rel}': {err}"),
            ),
        }
    }

    warn_missing_tool_sample(
        "PDF",
        "`pdftoppm` (Poppler)",
        "poppler-utils to index PDFs",
        &skipped_missing_pdfs,
        &mut batch.warnings,
    );

    if !visual_requests.is_empty() {
        let embed_res = embedder.embed_visual_items(&visual_requests);
        merge_media_embeddings(
            "visual",
            visual_records,
            staged_visual_chunks,
            visual_ids_to_delete,
            embed_res,
            batch,
        );
    }
}

fn sync_audio_index(
    canon_root: &Path,
    repo_cfg: &RepoConfig,
    audio_files: &[(String, PathBuf)],
    manifest: &mut IndexManifest,
    embedder: &mut dyn Embedder,
    batch: &mut StagedIndexBatch,
) {
    if repo_cfg.audio.enabled {
        let blocked = find_blocked_audio_extensions_in_smgrepignore(canon_root, &repo_cfg.audio);
        warn_blocked_extensions("audio", &blocked, &mut batch.warnings);
    }
    if audio_files.is_empty() {
        return;
    }
    if !embedder.supports_audio() {
        push_warn(
            &mut batch.warnings,
            format!(
                "Skipped {} audio file(s): active model '{}' does not support multimodal audio indexing (switch to default GPU preset embeddinggemma-2-q8-768).",
                audio_files.len(),
                embedder.model_id()
            ),
        );
        return;
    }

    const MAX_AUDIO_FILE_BYTES: u64 = 256 * 1024 * 1024;
    let mut staged_audio_chunks: Vec<(u32, CodeChunk)> = Vec::new();
    let mut audio_requests: Vec<AudioEmbedRequest> = Vec::new();
    let mut audio_records: Vec<(String, FileRecord)> = Vec::new();
    let mut audio_ids_to_delete: Vec<u32> = Vec::new();
    let mut skipped_missing_ffmpeg: Vec<String> = Vec::new();

    for (rel, abs_path) in audio_files {
        let Some(input) = inspect_media_file(manifest, rel, abs_path, MAX_AUDIO_FILE_BYTES, batch)
        else {
            continue;
        };

        match prepare_audio_file(abs_path, &repo_cfg.audio) {
            Ok(AudioPrepareOutcome::Ready {
                windows,
                truncated_total_seconds,
            }) => {
                if let Some(total) = truncated_total_seconds {
                    let detail = if total > 0 {
                        format!(
                            "Audio '{rel}' truncated: indexed first {}s of {total}s (capped by [audio].max_audio_seconds = {}).",
                            repo_cfg.audio.max_audio_seconds, repo_cfg.audio.max_audio_seconds
                        )
                    } else {
                        format!(
                            "Audio '{rel}' truncated at {}s (capped by [audio].max_audio_seconds).",
                            repo_cfg.audio.max_audio_seconds
                        )
                    };
                    push_warn(&mut batch.warnings, detail);
                }
                if let Some(prev) = manifest.files.get(rel) {
                    audio_ids_to_delete.extend(prev.chunk_ids.iter().copied());
                }
                let mut chunk_ids = Vec::with_capacity(windows.len());
                for w in windows {
                    let id = allocate_chunk_id(manifest);
                    chunk_ids.push(id);
                    let span_label = format!("{}-{}", w.start_sec, w.end_sec);
                    staged_audio_chunks.push((
                        id,
                        CodeChunk {
                            path: rel.clone(),
                            start_line: w.start_sec as usize,
                            end_line: w.end_sec as usize,
                            symbol: Some(span_label),
                            kind: Some(AUDIO_KIND_CLIP.to_string()),
                            signature: Some(format!("{}Hz", repo_cfg.audio.sample_rate)),
                            content: String::new(),
                        },
                    ));
                    audio_requests.push(AudioEmbedRequest {
                        descriptor: format!("{rel} {}-{}s", w.start_sec, w.end_sec),
                        wav_base64: w.base64_wav,
                    });
                }
                audio_records.push((
                    rel.clone(),
                    FileRecord {
                        sha256: input.sha,
                        mtime_secs: input.mtime_secs,
                        mtime_nanos: input.mtime_nanos,
                        size_bytes: input.size_bytes,
                        chunk_ids,
                    },
                ));
            }
            Ok(AudioPrepareOutcome::SkippedMissingFfmpeg) => {
                skipped_missing_ffmpeg.push(rel.clone());
            }
            Ok(AudioPrepareOutcome::SkippedEmpty) => {}
            Err(err) => push_warn(
                &mut batch.warnings,
                format!("Skipped corrupted/unreadable audio file '{rel}': {err}"),
            ),
        }
    }

    warn_missing_tool_sample(
        "audio",
        "`ffmpeg`",
        "ffmpeg to index audio files",
        &skipped_missing_ffmpeg,
        &mut batch.warnings,
    );

    if !audio_requests.is_empty() {
        let embed_res = embedder.embed_audio_items(&audio_requests);
        merge_media_embeddings(
            "audio",
            audio_records,
            staged_audio_chunks,
            audio_ids_to_delete,
            embed_res,
            batch,
        );
    }
}

struct CommitOutcome {
    files_indexed: usize,
    files_skipped: usize,
    files_removed: usize,
    chunks_added: usize,
    warnings: Vec<String>,
    should_save_manifest: bool,
}

fn commit_index_updates(
    store: &HybridStore,
    manifest: &mut IndexManifest,
    dimensions: usize,
    needs_rebuild: bool,
    batch: StagedIndexBatch,
) -> Result<CommitOutcome> {
    let mutated =
        !batch.ids_to_delete.is_empty() || !batch.staged_chunks.is_empty() || needs_rebuild;
    let should_save_manifest = mutated || batch.manifest_dirty;
    let chunks_added = batch.staged_chunks.len();

    if mutated {
        let mut fts_writer = store.fts_index.writer(50_000_000)?;
        for &old_id in &batch.ids_to_delete {
            fts_writer.delete_term(Term::from_field_u64(store.chunk_id_field, old_id as u64));
        }
        for (id, ch) in &batch.staged_chunks {
            let mut doc = TantivyDocument::default();
            doc.add_u64(store.chunk_id_field, *id as u64);
            doc.add_text(store.path_field, &ch.path);
            if let Some(ptf) = store.path_tokens_field {
                let pt = extract_path_tokens(&ch.path);
                if !pt.is_empty() {
                    doc.add_text(ptf, &pt);
                }
            }
            if let Some(ref sym) = ch.symbol {
                doc.add_text(store.symbol_field, expand_code_tokens(sym));
            }
            if let Some(extras) = batch.staged_extra_symbols.get(id) {
                for sym in extras {
                    doc.add_text(store.symbol_field, expand_code_tokens(sym));
                }
            }
            if let Some(ref sig) = ch.signature {
                doc.add_text(store.signature_field, expand_code_tokens(sig));
            }
            doc.add_text(store.content_field, expand_code_tokens(&ch.content));
            fts_writer.add_document(doc)?;
        }
        // Flush Tantivy segments without publishing meta.json until LMDB commits.
        let prepared_fts = fts_writer.prepare_commit()?;

        let next_total_chunks = manifest.total_chunks()
            + batch
                .new_records
                .iter()
                .map(|(_, rec)| rec.chunk_ids.len())
                .sum::<usize>();

        let lmdb_res: Result<()> = (|| {
            let mut wtxn = store.env.write_txn()?;
            let writer = Writer::<Cosine>::new(store.vectors, 0, dimensions);

            for &old_id in &batch.ids_to_delete {
                let _ = writer.del_item(&mut wtxn, old_id);
                let _ = store.chunks_db.delete(&mut wtxn, &old_id);
            }

            for ((id, ch), vec) in batch.staged_chunks.iter().zip(batch.embeddings.iter()) {
                writer.add_item(&mut wtxn, *id, vec).map_err(|e| {
                    map_lmdb_write_error(e, store.map_size_bytes, "Arroy vector insert")
                })?;
                let encoded = bincode::serialize(ch)?;
                store.chunks_db.put(&mut wtxn, id, &encoded).map_err(|e| {
                    map_lmdb_write_error(e, store.map_size_bytes, "chunk metadata write")
                })?;
            }

            if next_total_chunks > 0 && writer.need_build(&wtxn)? {
                let mut rng = StdRng::seed_from_u64(42);
                let mut builder = writer.builder(&mut rng);
                if next_total_chunks <= EXACT_SCAN_MAX_VECTORS {
                    builder.split_after(EXACT_SCAN_MAX_VECTORS);
                }
                builder.build(&mut wtxn).map_err(|e| {
                    map_lmdb_write_error(e, store.map_size_bytes, "Arroy tree build")
                })?;
            }
            wtxn.commit()
                .map_err(|e| map_lmdb_write_error(e, store.map_size_bytes, "LMDB commit"))?;
            Ok(())
        })();

        if let Err(err) = lmdb_res {
            let _ = prepared_fts.abort();
            return Err(err);
        }

        prepared_fts.commit()?;
        for (rel, rec) in batch.new_records {
            manifest.files.insert(rel, rec);
        }
    }

    Ok(CommitOutcome {
        files_indexed: batch.files_indexed,
        files_skipped: batch.files_skipped,
        files_removed: batch.files_removed,
        chunks_added,
        warnings: batch.warnings,
        should_save_manifest,
    })
}

/// Runs incremental indexing (or full rebuild with `--force` / `--switch-model`) under `<workspace>/.smgrep/`.
pub fn index_workspace(
    workspace_root: &Path,
    embedder: &mut dyn Embedder,
    opts: &IndexOptions,
) -> Result<IndexReport> {
    index_workspace_with_overrides(workspace_root, embedder, opts, None, None)
}

/// Runs incremental indexing with optional per-request LMDB map size and chunk mode overrides.
pub fn index_workspace_with_overrides(
    workspace_root: &Path,
    embedder: &mut dyn Embedder,
    opts: &IndexOptions,
    lmdb_map_mb: Option<usize>,
    chunk_mode: Option<crate::chunker::ChunkMode>,
) -> Result<IndexReport> {
    let start = Instant::now();
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
    let needs_rebuild = opts.force || opts.switch_model;
    let map_size_bytes = lmdb_map_mb
        .filter(|&n| n >= 1)
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or_else(lmdb_map_size_bytes);
    let (index_dir, work_dir, is_staged, store, mut manifest) =
        open_index_for_write(&canon_root, embedder, needs_rebuild, map_size_bytes)?;

    let build_res = (|| -> Result<CommitOutcome> {
        let repo_cfg = RepoConfig::load(&canon_root);
        let inputs = discover_workspace_inputs(&canon_root, &repo_cfg);
        let mut batch = StagedIndexBatch::default();
        let media = sync_code_files(inputs, &mut manifest, embedder, chunk_mode, &mut batch)?;
        sync_visual_index(
            &canon_root,
            &repo_cfg,
            &media.visual,
            &mut manifest,
            embedder,
            &mut batch,
        );
        sync_audio_index(
            &canon_root,
            &repo_cfg,
            &media.audio,
            &mut manifest,
            embedder,
            &mut batch,
        );
        let outcome = commit_index_updates(
            &store,
            &mut manifest,
            embedder.dimensions(),
            needs_rebuild,
            batch,
        )?;
        if outcome.should_save_manifest || !work_dir.join("manifest.json").is_file() {
            manifest.save(&work_dir)?;
        }
        Ok(outcome)
    })();

    let outcome = match build_res {
        Ok(outcome) => outcome,
        Err(err) => {
            if is_staged {
                store.close();
                let _ = fs::remove_dir_all(&work_dir);
            }
            return Err(err);
        }
    };

    if is_staged {
        store.close();
        if let Err(err) = swap_index_dir(&index_dir, &work_dir) {
            let _ = fs::remove_dir_all(&work_dir);
            return Err(err);
        }
    }

    Ok(IndexReport {
        model: manifest.model_id.clone(),
        dimensions: manifest.dimensions,
        files_indexed: outcome.files_indexed,
        files_skipped: outcome.files_skipped,
        files_removed: outcome.files_removed,
        chunks_added: outcome.chunks_added,
        total_files: manifest.files.len(),
        total_chunks: manifest.total_chunks(),
        elapsed_ms: start.elapsed().as_millis() as u64,
        warnings: outcome.warnings,
    })
}

/// Returns the current index status under `<workspace>/.smgrep/`.
pub fn index_status(workspace_root: &Path) -> Result<IndexStatus> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
    let index_dir = canon_root.join(INDEX_DIR_NAME);

    let Some(manifest) = IndexManifest::load(&index_dir)? else {
        return Ok(IndexStatus {
            ready: false,
            model: "none".to_string(),
            dimensions: 0,
            indexed_files: 0,
            indexed_chunks: 0,
            index_size_bytes: 0,
            stale_files: 0,
            unsupported_model: false,
        });
    };

    let size_bytes = dir_size_bytes(&index_dir);
    let total_chunks = manifest.total_chunks();
    let stale_files = count_stale_files(&canon_root, &manifest).unwrap_or(0);

    Ok(IndexStatus {
        ready: total_chunks > 0,
        unsupported_model: resolve_model_spec(&manifest.model_id).is_err(),
        model: manifest.model_id,
        dimensions: manifest.dimensions,
        indexed_files: manifest.files.len(),
        indexed_chunks: total_chunks,
        index_size_bytes: size_bytes,
        stale_files,
    })
}

/// Resolves which embedding model ID should be used for `index`:
/// preserves an existing workspace manifest model when no explicit model is requested.
pub fn resolve_index_model_id(
    workspace_root: &Path,
    explicit_model: Option<&str>,
    switch_model: bool,
) -> Result<String> {
    if let Some(raw) = explicit_model {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Ok(resolve_model_spec(trimmed)
                .map(|s| s.id.to_string())
                .unwrap_or_else(|_| trimmed.to_string()));
        }
    }
    if !switch_model {
        let canon_root = workspace_root
            .canonicalize()
            .unwrap_or_else(|_| workspace_root.to_path_buf());
        if let Some(manifest) = IndexManifest::load(&canon_root.join(INDEX_DIR_NAME))? {
            return Ok(manifest.model_id);
        }
    }
    Ok(DEFAULT_MODEL_ID.to_string())
}

fn is_file_modified_since_record(abs_path: &Path, rec: &FileRecord) -> bool {
    let Ok(meta) = fs::metadata(abs_path) else {
        return true;
    };
    if !meta.is_file() || meta.len() != rec.size_bytes {
        return true;
    }
    let (mtime_secs, mtime_nanos) = file_mtime_parts(&meta);
    let now_secs = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if mtime_secs == rec.mtime_secs
        && mtime_nanos == rec.mtime_nanos
        && rec.mtime_nanos != 0
        && mtime_secs < now_secs
    {
        return false;
    }
    let Ok(bytes) = fs::read(abs_path) else {
        return true;
    };
    sha256_hex(&bytes) != rec.sha256
}

/// Counts added, modified, or removed indexable files relative to `manifest`.
pub fn count_stale_files(workspace_root: &Path, manifest: &IndexManifest) -> Result<usize> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
    let repo_cfg = RepoConfig::load(&canon_root);
    let visual_rel_set: HashSet<String> = if repo_cfg.visual.enabled {
        discover_visual_files(&canon_root, &repo_cfg.visual)
            .into_iter()
            .map(|(r, _)| r)
            .collect()
    } else {
        HashSet::new()
    };
    let audio_rel_set: HashSet<String> = if repo_cfg.audio.enabled {
        discover_audio_files(&canon_root, &repo_cfg.audio)
            .into_iter()
            .map(|(r, _)| r)
            .collect()
    } else {
        HashSet::new()
    };

    let mut stale = 0usize;
    let mut seen: HashSet<String> = HashSet::with_capacity(manifest.files.len());
    let walker = build_walker(&canon_root, &canon_root).build();

    for dent in walker.flatten() {
        let Some(ft) = dent.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let abs_path = dent.path();
        let Ok(rel) = normalize_rel_path(&canon_root, abs_path) else {
            continue;
        };
        if rel.is_empty() || visual_rel_set.contains(&rel) || audio_rel_set.contains(&rel) {
            continue;
        }

        if let Some(rec) = manifest.files.get(&rel) {
            seen.insert(rel);
            if is_file_modified_since_record(abs_path, rec) {
                stale += 1;
            }
            continue;
        }

        let Ok(meta) = fs::metadata(abs_path) else {
            continue;
        };
        let len = meta.len();
        if len == 0 || len > 2 * 1024 * 1024 {
            continue;
        }
        let Ok(bytes) = fs::read(abs_path) else {
            continue;
        };
        if bytes.iter().take(8192).any(|&b| b == 0) {
            continue;
        }
        if String::from_utf8(bytes).is_ok() {
            stale += 1;
        }
    }

    for (rel, rec) in &manifest.files {
        if seen.contains(rel) {
            continue;
        }
        if visual_rel_set.contains(rel) || audio_rel_set.contains(rel) {
            if is_file_modified_since_record(&canon_root.join(rel), rec) {
                stale += 1;
            }
        } else {
            stale += 1;
        }
    }

    Ok(stale)
}

/// Closes any cached LMDB handle for `index_dir/vectors.mdb` before deleting `index_dir`,
/// which is required on Windows so open memory-mapped handles do not block `remove_dir_all`.
fn remove_index_dir(index_dir: &Path) -> Result<()> {
    close_lmdb_handle(index_dir);
    fs::remove_dir_all(index_dir)
        .with_context(|| format!("Failed to remove index directory {}", index_dir.display()))?;
    Ok(())
}

/// Removes the workspace index directory (`<workspace>/.smgrep/`) if present.
pub fn clean_workspace_index(workspace_root: &Path) -> Result<CleanReport> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
    let index_dir = canon_root.join(INDEX_DIR_NAME);
    let removed = if index_dir.exists() {
        remove_index_dir(&index_dir)?;
        true
    } else {
        false
    };
    Ok(CleanReport {
        ok: true,
        removed,
        path: index_dir.display().to_string(),
    })
}

fn format_chunk_for_embedding(ch: &CodeChunk) -> String {
    format!("File: {}\n{}", ch.path, ch.content)
}

fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

const BM25_STOPWORDS: &[&str] = &[
    "a", "about", "after", "ainda", "ali", "all", "already", "also", "an", "and", "antes", "any",
    "ao", "aos", "apos", "aquela", "aquele", "aqui", "aquilo", "are", "arquivo", "arquivos", "as",
    "assim", "at", "ate", "be", "been", "before", "being", "bem", "by", "cada", "can", "caso",
    "classe", "code", "codigo", "com", "como", "contra", "could", "da", "das", "de", "depois",
    "desde", "deve", "devem", "do", "does", "dos", "dum", "duma", "durante", "e", "else", "em",
    "entao", "entre", "era", "eram", "essa", "essas", "esse", "esses", "esta", "estao", "estas",
    "este", "estes", "faz", "fazer", "feito", "file", "files", "foi", "for", "fora", "foram",
    "from", "funcao", "function", "had", "has", "have", "how", "if", "in", "into", "is", "isso",
    "isto", "it", "its", "ja", "logo", "mais", "mal", "mas", "mesma", "mesmo", "method", "metodo",
    "muita", "muitas", "muito", "muitos", "na", "nao", "nas", "nem", "no", "nos", "not", "num",
    "numa", "numas", "nunca", "nuns", "o", "of", "on", "onde", "only", "or", "os", "ou", "outra",
    "outras", "outro", "outros", "para", "pela", "pelas", "pelo", "pelos", "pode", "podem", "pois",
    "por", "porque", "pouco", "pra", "quais", "qual", "quando", "que", "quem", "sao", "se", "seja",
    "sejam", "sem", "sempre", "ser", "should", "sido", "sob", "sobre", "tambem", "tem", "ter",
    "than", "that", "the", "their", "them", "then", "they", "this", "to", "toda", "todas", "todo",
    "todos", "tudo", "um", "uma", "umas", "uns", "usando", "usar", "vai", "vao", "was", "were",
    "what", "when", "where", "which", "will", "with", "would",
];

fn fold_pt_diacritics(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars().flat_map(char::to_lowercase) {
        let mapped = match ch {
            'á' | 'à' | 'â' | 'ã' | 'ä' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ç' => 'c',
            other => other,
        };
        out.push(mapped);
    }
    out
}

fn is_stopword(tok: &str) -> bool {
    let folded = fold_pt_diacritics(tok);
    BM25_STOPWORDS.binary_search(&folded.as_str()).is_ok()
}

/// Splits an identifier on `_`, `-`, `camelCase`, and letter/digit boundaries
/// (e.g. `mt5deals` -> `mt5`, `deals`; `v2Api` -> `v2`, `Api`; `sha256Hash` -> `sha256`, `Hash`).
fn split_identifier_parts(raw: &str) -> Vec<String> {
    let mut parts = Vec::new();
    for seg in raw.split(['_', '-']) {
        if seg.is_empty() {
            continue;
        }
        let mut cur = String::new();
        let mut prev_char: Option<char> = None;
        for ch in seg.chars() {
            if let Some(prev) = prev_char {
                let camel_boundary = prev.is_lowercase() && ch.is_uppercase();
                let digit_to_alpha = prev.is_ascii_digit() && ch.is_alphabetic();
                if (camel_boundary || digit_to_alpha) && !cur.is_empty() {
                    parts.push(std::mem::take(&mut cur));
                }
            }
            cur.push(ch);
            prev_char = Some(ch);
        }
        if !cur.is_empty() {
            parts.push(cur);
        }
    }
    // Also emit alphabetic prefix of alpha+digit tokens (e.g. `sha256` -> `sha`, `http2` -> `http`)
    let mut extra = Vec::new();
    for p in &parts {
        if let Some(pos) = p.find(|c: char| c.is_ascii_digit()) {
            if pos >= 3 && p[pos..].chars().all(|c| c.is_ascii_digit()) {
                extra.push(p[..pos].to_string());
            }
        }
    }
    parts.extend(extra);
    parts
}

/// Extracts path directory and file stem tokens (stripping extension) with lexical expansion
/// for indexing in Tantivy's `path_tokens` field (native BM25 IDF).
fn extract_path_tokens(rel_path: &str) -> String {
    let mut tokens = Vec::new();
    let segments: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty()).collect();
    for (idx, seg) in segments.iter().enumerate() {
        let piece = if idx + 1 == segments.len() {
            // Last segment: strip file extension
            Path::new(seg)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(seg)
        } else {
            seg
        };
        if piece.is_empty() {
            continue;
        }
        tokens.push(piece.to_string());
        for sub in split_identifier_parts(piece) {
            if sub.chars().count() >= 2 && !sub.eq_ignore_ascii_case(piece) {
                tokens.push(sub);
            }
        }
    }
    tokens.join(" ")
}

/// Expands `snake_case`, `camelCase`, and letter/digit identifiers while keeping original tokens
/// so BM25 matches sub-words inside code symbols (e.g. `mt5deals`, `v2Api`, `sha256Hash`).
fn expand_code_tokens(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + text.len() / 4);
    out.push_str(text);
    let mut extras = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if raw.is_empty() {
            continue;
        }
        let has_sep = raw.contains('_');
        let has_camel =
            raw.chars().any(|c| c.is_uppercase()) && raw.chars().any(|c| c.is_lowercase());
        let has_alpha_digit =
            raw.chars().any(|c| c.is_alphabetic()) && raw.chars().any(|c| c.is_ascii_digit());
        if !has_sep && !has_camel && !has_alpha_digit {
            continue;
        }
        for sub in split_identifier_parts(raw) {
            if sub != raw && !sub.is_empty() {
                extras.push(sub);
            }
        }
    }
    if !extras.is_empty() {
        out.push(' ');
        out.push_str(&extras.join(" "));
    }
    out
}

fn sanitize_bm25_query(q: &str) -> String {
    let cleaned: String = q
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' || c == '-' || c.is_whitespace() {
                c
            } else {
                ' '
            }
        })
        .collect();

    let mut all_tokens = Vec::new();
    for raw in cleaned.split_whitespace() {
        all_tokens.push(raw.to_string());
        for sub in split_identifier_parts(raw) {
            if !sub.is_empty() && sub != raw {
                all_tokens.push(sub);
            }
        }
    }

    let filtered: Vec<String> = all_tokens
        .iter()
        .filter(|t| t.chars().count() >= 2 && !is_stopword(t))
        .cloned()
        .collect();

    if filtered.is_empty() {
        all_tokens.join(" ")
    } else {
        filtered.join(" ")
    }
}

fn dir_size_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                total += dir_size_bytes(&p);
            } else if let Ok(m) = entry.metadata() {
                total += m.len();
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn lmdb_map_size_parsing_handles_valid_and_invalid_values() {
        assert_eq!(parse_lmdb_map_size_bytes(None), 512 * 1024 * 1024);
        assert_eq!(parse_lmdb_map_size_bytes(Some("2048")), 2048 * 1024 * 1024);
        assert_eq!(parse_lmdb_map_size_bytes(Some("0")), 512 * 1024 * 1024);
        assert_eq!(
            parse_lmdb_map_size_bytes(Some("invalid")),
            512 * 1024 * 1024
        );
    }

    #[test]
    fn lmdb_map_full_emits_clear_actionable_error() {
        let dir = TempDir::new().unwrap();
        let store = HybridStore::open_with_map_size(dir.path(), 1024 * 1024).unwrap();
        let vec_384 = vec![0.05_f32; 384];
        let payload_body = "fn sample_handler() -> usize { 42 }\n".repeat(45); // ~1620 bytes

        let mut err_msg = None;
        let mut wtxn = store.env.write_txn().unwrap();
        let writer = Writer::<Cosine>::new(store.vectors, 0, 384);
        for id in 1_u32..5000 {
            let chunk = CodeChunk {
                path: format!("src/mod_{}.rs", id / 10),
                start_line: 1,
                end_line: 45,
                kind: Some("function".into()),
                symbol: Some(format!("sample_handler_{id}")),
                signature: Some(format!("fn sample_handler_{id}() -> usize")),
                content: payload_body.clone(),
            };
            if let Err(e) = writer
                .add_item(&mut wtxn, id, &vec_384)
                .map_err(|e| map_lmdb_write_error(e, store.map_size_bytes, "Arroy vector insert"))
            {
                err_msg = Some(e.to_string());
                break;
            }
            let encoded = bincode::serialize(&chunk).unwrap();
            if let Err(e) = store
                .chunks_db
                .put(&mut wtxn, &id, &encoded)
                .map_err(|e| map_lmdb_write_error(e, store.map_size_bytes, "chunk metadata write"))
            {
                err_msg = Some(e.to_string());
                break;
            }
            if id % 100 == 0 {
                let mut rng = StdRng::seed_from_u64(42);
                let build_res = writer
                    .builder(&mut rng)
                    .build(&mut wtxn)
                    .map_err(|e| map_lmdb_write_error(e, store.map_size_bytes, "Arroy tree build"));
                if let Err(e) = build_res {
                    err_msg = Some(e.to_string());
                    break;
                }
            }
        }
        if err_msg.is_none() {
            let commit_res = wtxn
                .commit()
                .map_err(|e| map_lmdb_write_error(e, store.map_size_bytes, "LMDB commit"));
            if let Err(e) = commit_res {
                err_msg = Some(e.to_string());
            }
        }

        let msg = err_msg.expect("expected 1 MiB LMDB map to overflow within 5000 chunks");
        assert!(msg.contains("MDB_MAP_FULL"), "got: {msg}");
        assert!(msg.contains("SMGREP_LMDB_MAP_MB="), "got: {msg}");
    }

    #[test]
    fn resolve_index_model_id_preserves_existing_model_and_detects_stale_files() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/a.rs"), "pub fn alpha() -> i32 { 1 }\n").unwrap();

        assert_eq!(
            resolve_index_model_id(root, None, false).unwrap(),
            DEFAULT_MODEL_ID
        );

        let mut emb = crate::embedder::MockEmbedder::new("embeddinggemma-2-q8-768", 768);
        index_workspace(root, &mut emb, &IndexOptions::default()).unwrap();

        assert_eq!(
            resolve_index_model_id(root, None, false).unwrap(),
            "embeddinggemma-2-q8-768"
        );
        assert_eq!(
            resolve_index_model_id(root, Some("embeddinggemma-2-q8-512"), false).unwrap(),
            "embeddinggemma-2-q8-512"
        );
        assert_eq!(
            resolve_index_model_id(root, None, true).unwrap(),
            DEFAULT_MODEL_ID
        );

        let st_clean = index_status(root).unwrap();
        assert_eq!(st_clean.stale_files, 0);

        fs::write(root.join("src/b.rs"), "pub fn beta() -> i32 { 2 }\n").unwrap();
        let st_added = index_status(root).unwrap();
        assert_eq!(st_added.stale_files, 1);

        fs::write(root.join("src/a.rs"), "pub fn alpha() -> i32 { 100 }\n").unwrap();
        let st_both = index_status(root).unwrap();
        assert_eq!(st_both.stale_files, 2);

        fs::remove_file(root.join("src/b.rs")).unwrap();
        index_workspace(root, &mut emb, &IndexOptions::default()).unwrap();
        assert_eq!(index_status(root).unwrap().stale_files, 0);
    }

    #[test]
    fn index_from_a_removed_model_is_reported_with_the_rebuild_command() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::write(root.join("a.rs"), "pub fn alpha() -> i32 { 1 }\n").unwrap();
        // `mxbai-xsmall` was the default model of the v1.2.1 release binaries.
        let mut old = crate::embedder::MockEmbedder::new("mxbai-xsmall", 384);
        index_workspace(root, &mut old, &IndexOptions::default()).unwrap();
        fs::write(root.join("b.rs"), "pub fn beta() -> i32 { 2 }\n").unwrap();

        let status = index_status(root).unwrap();
        assert!(status.unsupported_model);
        let line = smgrep_core::format_index_status(&status);
        assert!(line.starts_with("not-ready | "), "{line}");
        assert!(line.ends_with("smgrep index --switch-model)"), "{line}");

        let model_id = resolve_index_model_id(root, None, false).unwrap();
        let err = resolve_model_spec(&model_id).unwrap_err().to_string();
        assert!(err.contains("`smgrep index --switch-model`"), "{err}");

        let mut new = crate::embedder::MockEmbedder::new(DEFAULT_MODEL_ID, 768);
        let switch = IndexOptions {
            switch_model: true,
            ..IndexOptions::default()
        };
        index_workspace(root, &mut new, &switch).unwrap();
        assert!(!index_status(root).unwrap().unsupported_model);
    }

    #[test]
    fn p0_04_lmdb_failure_does_not_publish_tantivy_docs() {
        let dir = TempDir::new().unwrap();
        let index_dir = dir.path().join(".smgrep");
        let store = HybridStore::open_with_map_size(&index_dir, 1024 * 1024).unwrap();
        let mut manifest = IndexManifest::new("mock-v1", 64);

        let mut batch = StagedIndexBatch::default();
        for i in 1..=600u32 {
            let chunk = CodeChunk {
                path: format!("src/f{i}.rs"),
                start_line: 1,
                end_line: 10,
                symbol: Some(format!("sym_{i}")),
                kind: Some("function".to_string()),
                signature: Some(format!("pub fn sym_{i}()")),
                content: format!(
                    "pub fn sym_{i}() {{ let s = \"{}\"; }}",
                    "payload_block_".repeat(160)
                ),
            };
            batch.staged_chunks.push((i, chunk));
            batch.embeddings.push(vec![0.1f32; 64]);
        }

        let res = commit_index_updates(&store, &mut manifest, 64, false, batch);
        assert!(res.is_err(), "expected 1 MiB LMDB map to fail");

        let reader = store.fts_index.reader().unwrap();
        reader.reload().unwrap();
        let fts_docs = reader.searcher().num_docs();
        assert_eq!(
            fts_docs, 0,
            "Tantivy committed {fts_docs} docs even though LMDB commit failed!"
        );
    }

    #[test]
    fn p1_12_path_filters_enforce_segment_boundaries() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src/app")).unwrap();
        fs::create_dir_all(root.join("src/app2")).unwrap();
        fs::write(root.join("src/app/mod.rs"), "pub fn inside_app() {}\n").unwrap();
        fs::write(root.join("src/app2/mod.rs"), "pub fn inside_app2() {}\n").unwrap();

        let mut emb = crate::embedder::MockEmbedder::new("mock-v1", 64);
        index_workspace(root, &mut emb, &IndexOptions::default()).unwrap();
        let store = HybridStore::open(&root.join(INDEX_DIR_NAME)).unwrap();

        let filtered = store
            .chunk_ids_matching_filters(&["src/app".to_string()])
            .unwrap();
        assert_eq!(filtered.len(), 1, "src/app must not match src/app2");

        let prefixed = store.chunk_ids_matching_prefix("src/app").unwrap();
        assert_eq!(prefixed.len(), 1, "prefix src/app must not match src/app2");
    }

    #[test]
    fn p1_26_27_chunk_max_chars_warn_and_secondary_bm25_symbols() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("src/pair.rs"),
            "pub fn alpha_entry() { let _ = 1; }\npub fn beta_secondary() { let _ = 2; }\n",
        )
        .unwrap();

        let mut emb = crate::embedder::MockEmbedder::new("mock-v1", 64);
        let first = index_workspace(root, &mut emb, &IndexOptions::default()).unwrap();
        assert_eq!(first.chunks_added, 1, "short file stays single-chunk");

        // Verify secondary symbol is indexed in Tantivy symbol_field.
        let store = HybridStore::open(&root.join(INDEX_DIR_NAME)).unwrap();
        let hits = store.bm25_search("beta_secondary", 5).unwrap();
        assert_eq!(hits.len(), 1, "secondary symbol missing from BM25 index");

        // Verify manifest.chunk_max_chars mismatch warns and continues cleanly.
        let index_dir = root.join(INDEX_DIR_NAME);
        let mut manifest = IndexManifest::load(&index_dir).unwrap().unwrap();
        manifest.chunk_max_chars = 4096;
        manifest.save(&index_dir).unwrap();
        drop(store);

        let second = index_workspace(root, &mut emb, &IndexOptions::default()).unwrap();
        assert!(
            second
                .warnings
                .iter()
                .any(|w| w.contains("chunk_max_chars")),
            "expected chunk_max_chars warning, got: {:?}",
            second.warnings
        );
        assert_eq!(second.files_skipped, 1, "unchanged sha256 skipped file");
    }

    #[test]
    fn d2_bm25_stopwords_are_strictly_sorted_unique_and_filter_pt_noise() {
        assert!(
            BM25_STOPWORDS.windows(2).all(|w| w[0] < w[1]),
            "BM25_STOPWORDS must be strictly sorted and unique"
        );
        assert_eq!(
            sanitize_bm25_query(
                "como detectar se um arquivo foi modificado por fora antes de salvar a edicao"
            ),
            "detectar modificado salvar edicao"
        );
        assert_eq!(
            sanitize_bm25_query("não função código já está também validar token"),
            "validar token"
        );
        assert!(
            !sanitize_bm25_query("como para de").is_empty(),
            "all-stopword query must preserve fallback tokens"
        );
    }

    #[test]
    fn p2_33_decode_chunk_path_borrowed_matches_full_deserialize() {
        let chunk = CodeChunk {
            path: "src/café/handler.rs".to_string(),
            start_line: 10,
            end_line: 250,
            symbol: Some("handle_request".to_string()),
            kind: Some("function".to_string()),
            signature: Some("pub fn handle_request(req: Request) -> Response".to_string()),
            content: "let payload = \"multi-kb-body\";\n".repeat(400),
        };
        let bytes = bincode::serialize(&chunk).unwrap();
        assert!(bytes.len() > 8192);
        let decoded_path = decode_chunk_path_borrowed(&bytes).unwrap();
        assert_eq!(decoded_path, chunk.path);
    }

    #[test]
    fn p2_33_small_index_builds_single_descendant_and_overrides_work() {
        use crate::chunker::ChunkMode;

        let mut source = String::new();
        for i in 0..4 {
            source.push_str(&format!("pub fn worker_fn_{i}(input: i32) -> i32 {{\n"));
            for line in 0..27 {
                source.push_str(&format!("    let v_{line} = input + {line};\n"));
            }
            source.push_str("    v_0 + v_26\n");
            source.push_str("}\n\n");
        }
        assert!(source.lines().count() >= 120);

        let dir_ast = TempDir::new().unwrap();
        fs::create_dir_all(dir_ast.path().join("src")).unwrap();
        fs::write(dir_ast.path().join("src/workers.rs"), &source).unwrap();

        let mut emb_ast = crate::embedder::MockEmbedder::new("mock-v1", 64);
        let rep_ast = index_workspace_with_overrides(
            dir_ast.path(),
            &mut emb_ast,
            &IndexOptions::default(),
            Some(64),
            Some(ChunkMode::Ast),
        )
        .unwrap();
        assert_eq!(
            rep_ast.total_chunks, 4,
            "Ast mode should emit 4 function chunks"
        );

        let store_ast =
            HybridStore::open_with_map_size(&dir_ast.path().join(INDEX_DIR_NAME), 64 * 1024 * 1024)
                .unwrap();
        let qvec = emb_ast.embed_query("worker_fn_2").unwrap();
        let hits = store_ast.vector_search(&qvec, 5).unwrap();
        assert!(!hits.is_empty(), "vector_search must return results");

        let dir_lines = TempDir::new().unwrap();
        fs::create_dir_all(dir_lines.path().join("src")).unwrap();
        fs::write(dir_lines.path().join("src/workers.rs"), &source).unwrap();

        let mut emb_lines = crate::embedder::MockEmbedder::new("mock-v1", 64);
        let rep_lines = index_workspace_with_overrides(
            dir_lines.path(),
            &mut emb_lines,
            &IndexOptions::default(),
            Some(64),
            Some(ChunkMode::Lines65),
        )
        .unwrap();
        assert_ne!(
            rep_lines.total_chunks, rep_ast.total_chunks,
            "Lines65 override should differ from Ast chunk count (ast={}, lines={})",
            rep_ast.total_chunks, rep_lines.total_chunks
        );

        let store_lines = HybridStore::open_with_map_size(
            &dir_lines.path().join(INDEX_DIR_NAME),
            64 * 1024 * 1024,
        )
        .unwrap();
        let qvec_lines = emb_lines.embed_query("worker_fn_2").unwrap();
        let hits_lines = store_lines.vector_search(&qvec_lines, 5).unwrap();
        assert!(
            !hits_lines.is_empty(),
            "vector_search must return results for Lines65 index"
        );
    }

    #[test]
    fn legacy_mtime_nanos_zero_backfills_once_then_clean_noop_skips_manifest_rewrite() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        let a_path = root.join("src/a.rs");
        let b_path = root.join("src/b.rs");
        fs::write(&a_path, "pub fn alpha() -> i32 { 1 }\n").unwrap();
        fs::write(&b_path, "pub fn beta() -> i32 { 2 }\n").unwrap();

        let a_nanos = file_mtime_parts(&fs::metadata(&a_path).unwrap()).1;
        let b_nanos = file_mtime_parts(&fs::metadata(&b_path).unwrap()).1;
        assert_ne!(a_nanos, 0, "expected non-zero subsec mtime on src/a.rs");
        assert_ne!(b_nanos, 0, "expected non-zero subsec mtime on src/b.rs");

        let mut emb = crate::embedder::MockEmbedder::new("mock-v1", 64);
        index_workspace(root, &mut emb, &IndexOptions::default()).unwrap();

        let index_dir = root.join(INDEX_DIR_NAME);
        let initial = IndexManifest::load(&index_dir).unwrap().unwrap();
        assert_eq!(initial.files["src/a.rs"].mtime_nanos, a_nanos);
        assert_eq!(initial.files["src/b.rs"].mtime_nanos, b_nanos);

        // Strip mtime_nanos to simulate a legacy manifest.
        let manifest_path = index_dir.join("manifest.json");
        let raw = fs::read_to_string(&manifest_path).unwrap();
        let mut json: serde_json::Value = serde_json::from_str(&raw).unwrap();
        if let Some(files) = json.get_mut("files").and_then(|v| v.as_object_mut()) {
            for rec in files.values_mut() {
                if let Some(obj) = rec.as_object_mut() {
                    obj.remove("mtime_nanos");
                }
            }
        }
        fs::write(&manifest_path, serde_json::to_string_pretty(&json).unwrap()).unwrap();

        let legacy = IndexManifest::load(&index_dir).unwrap().unwrap();
        assert_eq!(legacy.files["src/a.rs"].mtime_nanos, 0);
        assert_eq!(legacy.files["src/b.rs"].mtime_nanos, 0);

        // First no-op incremental index should backfill mtime_nanos without re-indexing.
        let rep1 = index_workspace(root, &mut emb, &IndexOptions::default()).unwrap();
        assert_eq!(rep1.files_indexed, 0);
        assert_eq!(rep1.files_skipped, 2);
        assert_eq!(rep1.files_removed, 0);

        let reloaded = IndexManifest::load(&index_dir).unwrap().unwrap();
        assert_eq!(reloaded.files["src/a.rs"].mtime_nanos, a_nanos);
        assert_eq!(reloaded.files["src/b.rs"].mtime_nanos, b_nanos);
        assert_eq!(count_stale_files(root, &reloaded).unwrap(), 0);

        let bytes_before = fs::read(&manifest_path).unwrap();
        let mtime_before = fs::metadata(&manifest_path).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(25));

        // Second clean no-op incremental index must NOT rewrite manifest.json.
        let rep2 = index_workspace(root, &mut emb, &IndexOptions::default()).unwrap();
        assert_eq!(rep2.files_indexed, 0);
        assert_eq!(rep2.files_skipped, 2);

        assert_eq!(fs::read(&manifest_path).unwrap(), bytes_before);
        assert_eq!(
            fs::metadata(&manifest_path).unwrap().modified().unwrap(),
            mtime_before
        );
        assert_eq!(
            count_stale_files(root, &IndexManifest::load(&index_dir).unwrap().unwrap()).unwrap(),
            0
        );
    }

    #[test]
    fn manifest_json_key_serialization_is_deterministic_and_sorted() {
        let keys_forward = [
            "src/z.rs", "src/a.rs", "src/m.rs", "src/b.rs", "src/k.rs", "src/c.rs", "src/y.rs",
            "src/d.rs",
        ];
        let mk_rec = |i: u64| FileRecord {
            sha256: format!("{i:064x}"),
            mtime_secs: 1_700_000_000 + i,
            mtime_nanos: 123_456 + i as u32,
            size_bytes: 100 + i,
            chunk_ids: vec![i as u32 + 1],
        };

        let mut m1 = IndexManifest::new("mock-v1", 64);
        for (i, k) in keys_forward.iter().enumerate() {
            m1.files.insert((*k).to_string(), mk_rec(i as u64));
        }

        let mut m2 = IndexManifest::new("mock-v1", 64);
        for (i, k) in keys_forward.iter().enumerate().rev() {
            m2.files.insert((*k).to_string(), mk_rec(i as u64));
        }

        let d1 = TempDir::new().unwrap();
        let d2 = TempDir::new().unwrap();
        m1.save(d1.path()).unwrap();
        let raw1 = fs::read_to_string(d1.path().join("manifest.json")).unwrap();
        m1.save(d1.path()).unwrap();
        let raw1_again = fs::read_to_string(d1.path().join("manifest.json")).unwrap();
        m2.save(d2.path()).unwrap();
        let raw2 = fs::read_to_string(d2.path().join("manifest.json")).unwrap();

        assert_eq!(raw1, raw1_again);
        assert_eq!(raw1, raw2);

        let sorted_keys = [
            "src/a.rs", "src/b.rs", "src/c.rs", "src/d.rs", "src/k.rs", "src/m.rs", "src/y.rs",
            "src/z.rs",
        ];
        let positions: Vec<usize> = sorted_keys
            .iter()
            .map(|k| {
                raw1.find(&format!("\"{k}\""))
                    .unwrap_or_else(|| panic!("missing key {k} in manifest:\n{raw1}"))
            })
            .collect();
        assert!(
            positions.windows(2).all(|w| w[0] < w[1]),
            "manifest keys must be strictly sorted lexicographically: {positions:?}\n{raw1}"
        );
    }

    #[test]
    fn inspect_media_file_backfills_legacy_mtime_nanos_and_marks_manifest_dirty() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("img.png");
        let payload = b"fake-png-payload-bytes";
        fs::write(&path, payload).unwrap();
        let meta = fs::metadata(&path).unwrap();
        let (disk_secs, disk_nanos) = file_mtime_parts(&meta);
        assert_ne!(disk_nanos, 0, "expected non-zero subsec mtime on img.png");

        let mut manifest = IndexManifest::new("mock-v1", 64);
        manifest.files.insert(
            "img.png".to_string(),
            FileRecord {
                sha256: sha256_hex(payload),
                mtime_secs: disk_secs,
                mtime_nanos: 0,
                size_bytes: meta.len(),
                chunk_ids: vec![1],
            },
        );

        let mut batch = StagedIndexBatch::default();
        let res1 = inspect_media_file(&mut manifest, "img.png", &path, 1024 * 1024, &mut batch);
        assert!(res1.is_none());
        assert_eq!(batch.files_skipped, 1);
        assert!(batch.manifest_dirty);
        assert_eq!(manifest.files["img.png"].mtime_nanos, disk_nanos);

        batch.manifest_dirty = false;
        let res2 = inspect_media_file(&mut manifest, "img.png", &path, 1024 * 1024, &mut batch);
        assert!(res2.is_none());
        assert_eq!(batch.files_skipped, 2);
        assert!(!batch.manifest_dirty);
    }

    #[test]
    fn exp_a_split_chunk_embed_headers_skip_head_and_annotate_continuations() {
        let mut lines = vec![
            "/// Retry HTTP requests with exponential backoff.".to_string(),
            "/// Stops immediately on permanent auth errors.".to_string(),
            "pub fn execute_with_retry(attempt: usize) -> usize {".to_string(),
        ];
        for i in 1..=200 {
            lines.push(format!("    let step_{i:03} = attempt + {i};"));
        }
        lines.push("    step_200".to_string());
        lines.push("}".to_string());
        let src = lines.join("\n");
        let chunks = chunk_file_content("src/retry.rs", &src, ChunkerConfig::default());
        assert!(
            chunks.len() >= 2,
            "expected split >150L function, got {} chunks",
            chunks.len()
        );
        let original_contents: Vec<String> = chunks.iter().map(|c| c.content.clone()).collect();
        let headers = build_split_chunk_embed_headers("src/retry.rs", &src, &chunks);
        assert_eq!(headers.len(), chunks.len());
        assert!(headers[0].is_none(), "chunk 0 must not duplicate header");
        for (idx, hdr) in headers.iter().enumerate().skip(1) {
            let (name, text) = hdr
                .as_ref()
                .unwrap_or_else(|| panic!("expected header for continuation chunk {idx}"));
            assert_eq!(name, "execute_with_retry");
            assert!(text.contains("execute_with_retry"), "header: {text}");
            assert!(text.contains("exponential backoff"), "header: {text}");
            assert!(text.contains("pub fn execute_with_retry"), "header: {text}");
            assert_eq!(chunks[idx].content, original_contents[idx]);
        }
    }

    #[test]
    fn index_keeps_the_chunk_header_setting_it_was_built_with() {
        /// Keeps the texts it was asked to embed.
        struct RecordingEmbedder(crate::embedder::MockEmbedder, Vec<String>);
        impl Embedder for RecordingEmbedder {
            fn model_id(&self) -> &str {
                self.0.model_id()
            }
            fn dimensions(&self) -> usize {
                self.0.dimensions()
            }
            fn embed_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
                self.1 = texts.to_vec();
                self.0.embed_documents(texts)
            }
            fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
                self.0.embed_query(query)
            }
        }

        let long_fn = |name: &str| {
            let steps: String = (0..200).map(|i| format!("    step({i});\n")).collect();
            format!("pub fn {name}() {{\n{steps}}}\n")
        };
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        let index_dir = root.join(INDEX_DIR_NAME);
        fs::write(root.join("a.rs"), long_fn("alpha")).unwrap();
        let mut emb = RecordingEmbedder(
            crate::embedder::MockEmbedder::new(DEFAULT_MODEL_ID, 768),
            Vec::new(),
        );
        // Whatever the environment says, a new index records it.
        let env = is_exp_chunk_header_enabled();
        let first = index_workspace(root, &mut emb, &IndexOptions::default()).unwrap();
        assert!(first.warnings.is_empty(), "{:?}", first.warnings);
        let mut manifest = IndexManifest::load(&index_dir).unwrap().unwrap();
        assert_eq!(manifest.exp_chunk_header, env);

        for built_with in [true, false] {
            manifest.exp_chunk_header = built_with;
            manifest.save(&index_dir).unwrap();
            fs::write(root.join("b.rs"), long_fn(&format!("beta_{built_with}"))).unwrap();
            let report = index_workspace(root, &mut emb, &IndexOptions::default()).unwrap();
            assert_eq!(report.files_indexed, 1);
            let has_header = emb.1.iter().any(|t| t.contains("title: b.rs :: beta_"));
            assert_eq!(has_header, built_with, "index must not mix both settings");
            let warned = report
                .warnings
                .iter()
                .any(|w| w.contains("SMGREP_EXP_CHUNK_HEADER") && w.contains("--force"));
            assert_eq!(warned, built_with != env, "{:?}", report.warnings);
            manifest = IndexManifest::load(&index_dir).unwrap().unwrap();
            assert_eq!(manifest.exp_chunk_header, built_with);
        }
    }
}
