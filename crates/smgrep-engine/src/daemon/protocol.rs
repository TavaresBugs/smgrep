//! HTTP `/v1/*` request and response payloads exchanged between daemon and clients.

use crate::repo_map::RepoMapOptions;
use crate::verify::VerifyOptions;
use serde::{Deserialize, Serialize};
use smgrep_core::{
    DiagOptions, FilesOptions, GitDiffOptions, GitRecentOptions, PatchOptions, RegexOptions,
    SearchOptions,
};
use std::path::PathBuf;

// ---------- HTTP /v1/* request/response contracts ----------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexRequest {
    pub root: PathBuf,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub force: bool,
    #[serde(default)]
    pub switch_model: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatusRequest {
    pub root: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegexRequest {
    pub root: PathBuf,
    pub pattern: String,
    #[serde(flatten)]
    pub opts: RegexOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilesRequest {
    pub root: PathBuf,
    #[serde(flatten)]
    pub opts: FilesOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRequest {
    pub root: PathBuf,
    pub query: String,
    #[serde(flatten)]
    pub opts: SearchOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchPairRequest {
    pub root: PathBuf,
    pub query: String,
    pub sem_opts: SearchOptions,
    pub hybrid_opts: SearchOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchPairResponse {
    pub sem_hits: Vec<smgrep_core::SearchHit>,
    pub hybrid_hits: Vec<smgrep_core::SearchHit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlineRequest {
    pub root: PathBuf,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadRequest {
    pub root: PathBuf,
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadSymbolRequest {
    pub root: PathBuf,
    pub path: String,
    pub symbol: String,
    #[serde(default)]
    pub start_line: Option<usize>,
    #[serde(default)]
    pub max_lines: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspHoverRequest {
    pub root: PathBuf,
    pub path: String,
    pub symbol: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspHoverResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hover: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoMapRequest {
    pub root: PathBuf,
    #[serde(default)]
    pub opts: RepoMapOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyRequest {
    pub root: PathBuf,
    #[serde(default)]
    pub opts: VerifyOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadResponse {
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShutdownResponse {
    pub ok: bool,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspRefsRequest {
    pub root: PathBuf,
    pub path: String,
    pub symbol: String,
    #[serde(default = "default_lsp_refs_limit")]
    pub limit: usize,
}

fn default_lsp_refs_limit() -> usize {
    50
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspDefRequest {
    pub root: PathBuf,
    pub path: String,
    pub symbol: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspEditRequest {
    pub root: PathBuf,
    pub path: String,
    pub symbol: String,
    pub new_body: String,
    #[serde(default)]
    pub start_line: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspDiagRequest {
    pub root: PathBuf,
    pub paths: Vec<String>,
    #[serde(default)]
    pub opts: DiagOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LspRenameRequest {
    pub root: PathBuf,
    pub path: String,
    pub symbol: String,
    pub new_name: String,
    #[serde(default)]
    pub line: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitDiffRequest {
    pub root: PathBuf,
    #[serde(flatten)]
    pub opts: GitDiffOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitRecentRequest {
    pub root: PathBuf,
    #[serde(flatten)]
    pub opts: GitRecentOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchRequest {
    pub root: PathBuf,
    pub path: String,
    pub old_text: String,
    pub new_text: String,
    #[serde(default)]
    pub opts: PatchOptions,
}
