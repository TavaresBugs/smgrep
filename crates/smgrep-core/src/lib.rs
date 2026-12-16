//! Contratos de dados, daemon multi-repositório, guardrails de saída e trait do motor do `smgrep`.

use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Component, Path, PathBuf};

/// Limite padrão de bytes na resposta serializada do Code Mode (~2.000 tokens).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 8192;

/// Informações gravadas no arquivo de descoberta automática do daemon multi-repositório (`daemon.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonDiscoveryInfo {
    pub pid: u32,
    pub host: String,
    pub port: u16,
    pub started_at: u64,
    pub version: String,
    #[serde(default)]
    pub token: String,
}

impl DaemonDiscoveryInfo {
    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }
}

/// Resposta de saúde e telemetria do daemon multi-repositório (`GET /v1/health`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonHealthResponse {
    pub ok: bool,
    pub pid: u32,
    pub host: String,
    pub port: u16,
    pub version: String,
    pub uptime_secs: u64,
    pub active_workspaces: Vec<String>,
    pub loaded_embedders: Vec<String>,
    pub reranker_loaded: bool,
    pub embedder_loads_total: u64,
    pub daemon_idle_secs: u64,
    pub reranker_idle_secs: u64,
    pub workspace_idle_secs: u64,
    #[serde(default)]
    pub lsp_idle_secs: u64,
    #[serde(default)]
    pub active_lsp_sessions: Vec<String>,
}

/// Diagnóstico individual do compilador/LSP (`smg.diag`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticItem {
    pub path: String,
    pub line: usize,
    pub col: usize,
    pub severity: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub message: String,
}

/// Opções para consulta de diagnósticos (`smg.diag`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagOptions {
    pub severity: Option<String>,
    #[serde(default = "default_diag_limit")]
    pub limit: usize,
}

fn default_diag_limit() -> usize {
    50
}

impl Default for DiagOptions {
    fn default() -> Self {
        Self {
            severity: None,
            limit: default_diag_limit(),
        }
    }
}

/// Contagem de edições por arquivo em `smg.rename`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenameFileEdit {
    pub path: String,
    pub count: usize,
}

/// Resultado plano de renomeação simbólica em todo o workspace (`smg.rename`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspRenameResult {
    pub ok: bool,
    pub symbol: String,
    pub new_name: String,
    pub files_changed: usize,
    #[serde(default)]
    pub edits: Vec<RenameFileEdit>,
}

/// Opções para edição cirúrgica nativa (`smg.patch`).
/// Opções para `smg.diff({ base?, staged?, path?, patch?, limit? })`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitDiffOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
    #[serde(default)]
    pub staged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default)]
    pub patch: bool,
    #[serde(default = "default_git_diff_limit")]
    pub limit: usize,
}

fn default_git_diff_limit() -> usize {
    30
}

impl Default for GitDiffOptions {
    fn default() -> Self {
        Self {
            base: None,
            staged: false,
            path: None,
            patch: false,
            limit: default_git_diff_limit(),
        }
    }
}

/// Entrada plana de arquivo alterado em `smg.diff`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitDiffFile {
    pub path: String,
    pub status: String,
    pub added: usize,
    pub deleted: usize,
}

/// Resultado plano skim-first de `smg.diff`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitDiffResult {
    pub branch: String,
    pub clean: bool,
    pub files: Vec<GitDiffFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch: Option<String>,
}

/// Opções para `smg.recent({ limit?, path?, files? })`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitRecentOptions {
    #[serde(default = "default_git_recent_limit")]
    pub limit: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default)]
    pub files: bool,
}

fn default_git_recent_limit() -> usize {
    10
}

impl Default for GitRecentOptions {
    fn default() -> Self {
        Self {
            limit: default_git_recent_limit(),
            path: None,
            files: false,
        }
    }
}

/// Commit recente plano retornado por `smg.recent`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitCommitEntry {
    pub hash: String,
    pub date: String,
    pub author: String,
    pub subject: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatchOptions {
    #[serde(default)]
    pub replace_all: bool,
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Resultado plano de edição cirúrgica (`smg.patch`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatchResult {
    pub ok: bool,
    pub path: String,
    pub replacements: usize,
    pub lines_changed: usize,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub diff: String,
    #[serde(skip_serializing_if = "is_zero_usize", default)]
    pub syntax_errors_delta: usize,
}

/// Resultado plano de edição simbólica nativa via Tree-sitter (`smg.edit`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspEditResult {
    pub ok: bool,
    pub path: String,
    pub symbol: String,
    pub lines_changed: usize,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub diff: String,
    #[serde(skip_serializing_if = "is_zero_usize", default)]
    pub syntax_errors_delta: usize,
}

/// Envelope de requisição HTTP multi-repositório (todo endpoint recebe `root`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceRequest<T> {
    pub root: PathBuf,
    #[serde(flatten)]
    pub payload: T,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegexOptions {
    pub path: Option<String>,
    pub glob: Option<String>,
    #[serde(default)]
    pub case_insensitive: bool,
    #[serde(default = "default_regex_limit")]
    pub limit: usize,
}

fn default_regex_limit() -> usize {
    20
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegexMatch {
    pub path: String,
    pub line: usize,
    pub column: usize,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilesOptions {
    pub glob: Option<String>,
    pub path: Option<String>,
    #[serde(default = "default_files_limit")]
    pub limit: usize,
}

fn default_files_limit() -> usize {
    200
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileEntry {
    pub path: String,
    pub size_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
}

/// Filtro de escopo flexível para `smg.search`:
/// aceita `string` única (ex.: `"crates/"`, `"!docs/"`) ou lista `string[]`
/// (ex.: `["src/", "lib/"]`, `["src/", "!src/generated/"]`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum PathFilter {
    Single(String),
    Multiple(Vec<String>),
}

impl PathFilter {
    pub fn to_patterns(&self) -> Vec<String> {
        match self {
            PathFilter::Single(s) => vec![s.clone()],
            PathFilter::Multiple(v) => v.clone(),
        }
    }

    pub fn from_vec(mut v: Vec<String>) -> Option<Self> {
        v.retain(|s| !s.trim().is_empty());
        match v.len() {
            0 => None,
            1 => Some(PathFilter::Single(v.remove(0))),
            _ => Some(PathFilter::Multiple(v)),
        }
    }
}

impl From<String> for PathFilter {
    fn from(s: String) -> Self {
        PathFilter::Single(s)
    }
}

impl From<&str> for PathFilter {
    fn from(s: &str) -> Self {
        PathFilter::Single(s.to_string())
    }
}

impl From<Vec<String>> for PathFilter {
    fn from(v: Vec<String>) -> Self {
        PathFilter::Multiple(v)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchOptions {
    pub path: Option<PathFilter>,
    #[serde(default)]
    pub rerank: bool,
    #[serde(default = "default_rerank_top")]
    pub rerank_top: usize,
    /// Skim-first por padrão (estilo mgrep): omite corpo completo do código.
    #[serde(default)]
    pub content: bool,
    #[serde(default = "default_per_file")]
    pub per_file: usize,
    #[serde(default = "default_search_limit")]
    pub limit: usize,
    /// Aplica corte adaptativo de score (`match_pct >= 48%`), preservando ao menos 1 resultado.
    #[serde(default)]
    pub strict: bool,
    /// Quando definido, inclui recorte centrado de `N` linhas na parte sensível do chunk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snippet_lines: Option<usize>,
    /// Termos/símbolos extras (ex.: do Planner) para centrar a janela deslizante de `--snippet`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub snippet_terms: Vec<String>,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            path: None,
            rerank: false,
            rerank_top: default_rerank_top(),
            content: false,
            per_file: default_per_file(),
            limit: default_search_limit(),
            strict: false,
            snippet_lines: None,
            snippet_terms: Vec::new(),
        }
    }
}

fn default_rerank_top() -> usize {
    40
}

fn default_per_file() -> usize {
    0
}

fn default_search_limit() -> usize {
    8
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    pub score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_pct: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolOutline {
    pub name: String,
    pub kind: String,
    pub start_line: usize,
    pub end_line: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStatus {
    pub ready: bool,
    pub model: String,
    pub dimensions: usize,
    pub indexed_files: usize,
    pub indexed_chunks: usize,
    pub index_size_bytes: u64,
}

/// Interface principal do motor por workspace (in-process na Etapa 1A/1B ou via daemon multi-repo na Etapa 1C).
#[async_trait]
pub trait CodeEngine: Send + Sync {
    async fn regex(&self, pattern: &str, opts: RegexOptions) -> Result<Vec<RegexMatch>>;
    async fn files(&self, opts: FilesOptions) -> Result<Vec<FileEntry>>;
    async fn search(&self, query: &str, opts: SearchOptions) -> Result<Vec<SearchHit>>;
    async fn outline(&self, path: &str) -> Result<Vec<SymbolOutline>>;
    async fn read(&self, path: &str, start_line: usize, end_line: usize) -> Result<String>;
    async fn status(&self) -> Result<IndexStatus>;
}

/// Normaliza um caminho para formato relativo com `/` (portável entre Linux, macOS e Windows).
pub fn normalize_rel_path(workspace_root: &Path, target: &Path) -> Result<String> {
    let rel = target.strip_prefix(workspace_root).unwrap_or(target);
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(s) => parts.push(s.to_string_lossy().to_string()),
            Component::CurDir => {}
            Component::ParentDir => anyhow::bail!("Caminho fora do workspace não permitido"),
            Component::RootDir | Component::Prefix(_) => {}
        }
    }
    Ok(parts.join("/"))
}

/// Mensagem única de erro para qualquer tentativa de escape de workspace (zero oráculo de existência).
pub const WORKSPACE_ESCAPE_ERR: &str = "Acesso negado: caminho fora da raiz do workspace";

/// Erro estruturado retornado pelo validador único de caminhos do workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkspacePathError {
    /// Tentativa de escape léxico (`..`, absoluto, drive Windows, NUL) ou symlink externo/quebrado.
    Escape,
    /// Caminho léxica e simbolicamente válido dentro do workspace, mas inexistente no disco.
    NotFound { rel: String },
    /// Raiz do workspace inválida ou inacessível.
    InvalidWorkspace(String),
}

impl std::fmt::Display for WorkspacePathError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorkspacePathError::Escape => write!(f, "{WORKSPACE_ESCAPE_ERR}"),
            WorkspacePathError::NotFound { rel } => write!(f, "File not found: {rel}."),
            WorkspacePathError::InvalidWorkspace(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for WorkspacePathError {}

/// Validação léxica pura ANTES de qualquer syscall (`stat`/`lstat`/`canonicalize`).
///
/// Rejeita `..` (`Component::ParentDir`), caminhos absolutos (`/` ou `\`), prefixos de drive
/// Windows (`C:\`, `\\?\`, UNC) e bytes NUL com erro único idêntico (zero oráculo de existência),
/// preservando nomes legítimos com `..` interno como `a..b.rs`.
pub fn validate_rel_path_lexical(raw: &str) -> Result<PathBuf> {
    if raw.contains('\0') {
        anyhow::bail!("{WORKSPACE_ESCAPE_ERR}");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("{WORKSPACE_ESCAPE_ERR}");
    }

    let bytes = trimmed.as_bytes();
    // Bloqueia caminhos absolutos Unix/Windows, UNC (\server, //server) e extended-length (\?\)
    if trimmed.starts_with('/') || trimmed.starts_with('\\') {
        anyhow::bail!("{WORKSPACE_ESCAPE_ERR}");
    }
    // Bloqueia prefixos de drive Windows (ex.: C:oo, D:bar) em qualquer SO
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        anyhow::bail!("{WORKSPACE_ESCAPE_ERR}");
    }

    // Checagem pelos componentes nativos do std::path
    for comp in Path::new(trimmed).components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            anyhow::bail!("{WORKSPACE_ESCAPE_ERR}");
        }
    }

    // Checagem agnóstica de separador (`/` e `\`) para bloquear `..oo` também no Linux/macOS
    let mut clean = PathBuf::new();
    for seg in trimmed.split(['/', '\\']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            anyhow::bail!("{WORKSPACE_ESCAPE_ERR}");
        }
        clean.push(seg);
    }

    Ok(clean)
}

/// Resolve um caminho relativo dentro do workspace usando o validador único:
/// 1. Checagem léxica pura antes de qualquer syscall (fecha oráculo de existência);
/// 2. Checagem de symlinks em cada componente ancestral e no destino (symlinks externos ou quebrados
///    retornam exatamente o mesmo `WorkspacePathError::Escape`);
/// 3. Retorna `WorkspacePathError::NotFound` somente quando o arquivo não existe dentro do workspace.
pub fn resolve_workspace_path_checked(
    workspace_root: &Path,
    raw: &str,
) -> std::result::Result<PathBuf, WorkspacePathError> {
    let clean_rel = validate_rel_path_lexical(raw).map_err(|_| WorkspacePathError::Escape)?;
    let canon_root = workspace_root.canonicalize().map_err(|e| {
        WorkspacePathError::InvalidWorkspace(format!(
            "Workspace inválido '{}': {e}",
            workspace_root.display()
        ))
    })?;

    if clean_rel.as_os_str().is_empty() {
        return Ok(canon_root);
    }

    // Valida cada componente ancestral para evitar escape via symlink de diretório (mesmo com destino inexistente)
    let mut cur = canon_root.clone();
    for comp in clean_rel.components() {
        cur.push(comp);
        if let Ok(meta) = std::fs::symlink_metadata(&cur) {
            if meta.file_type().is_symlink() {
                let target = cur.canonicalize().map_err(|_| WorkspacePathError::Escape)?;
                if !target.starts_with(&canon_root) {
                    return Err(WorkspacePathError::Escape);
                }
            }
        }
    }

    let candidate = canon_root.join(&clean_rel);
    if candidate.symlink_metadata().is_ok() {
        let canon_target = candidate
            .canonicalize()
            .map_err(|_| WorkspacePathError::Escape)?;
        if !canon_target.starts_with(&canon_root) {
            return Err(WorkspacePathError::Escape);
        }
        return Ok(canon_target);
    }

    let rel_display = clean_rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().to_string()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/");
    Err(WorkspacePathError::NotFound { rel: rel_display })
}

/// Resolve um caminho relativo dentro do workspace impedindo path traversal e oráculo de existência.
pub fn resolve_workspace_path(workspace_root: &Path, rel: &str) -> Result<PathBuf> {
    resolve_workspace_path_checked(workspace_root, rel).map_err(|e| anyhow::anyhow!("{e}"))
}

/// Remove chaves `null`, strings vazias e arrays vazios recursivamente (Guardrail #2).
pub fn strip_empty_json(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let cleaned = map
                .into_iter()
                .filter_map(|(k, v)| {
                    let v = strip_empty_json(v);
                    match &v {
                        Value::Null => None,
                        Value::String(s) if s.is_empty() => None,
                        Value::Array(a) if a.is_empty() => None,
                        _ => Some((k, v)),
                    }
                })
                .collect();
            Value::Object(cleaned)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(strip_empty_json).collect()),
        other => other,
    }
}

/// Aplica os guardrails de limpeza e orçamento rígido de bytes na saída do Code Mode.
pub fn apply_output_guard(value: Value, max_bytes: usize) -> String {
    let cleaned = strip_empty_json(value);
    let serialized = serde_json::to_string(&cleaned).unwrap_or_else(|_| "null".to_string());
    if serialized.len() <= max_bytes {
        return serialized;
    }

    let mut cut = max_bytes.saturating_sub(220);
    while cut > 0 && !serialized.is_char_boundary(cut) {
        cut -= 1;
    }
    let preview = &serialized[..cut];
    serde_json::json!({
        "truncated": true,
        "originalBytes": serialized.len(),
        "maxBytes": max_bytes,
        "hint": "Saída excedeu o orçamento de tokens. Filtre, selecione menos campos ou reduza `limit` no script antes do return.",
        "preview": preview
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_strips_empty_and_truncates() {
        let v = serde_json::json!({
            "ok": true,
            "emptyStr": "",
            "emptyArr": [],
            "nothing": null
        });
        let out = apply_output_guard(v, 512);
        assert_eq!(out, r#"{"ok":true}"#);

        let big = serde_json::json!({ "data": "x".repeat(2000) });
        let truncated = apply_output_guard(big, 300);
        assert!(truncated.contains(r#""truncated":true"#));
    }

    #[test]
    fn normalize_rel_path_enforces_slash_and_blocks_parent() {
        let root = Path::new("/tmp/workspace");
        let nested = Path::new("/tmp/workspace/src/engine/read.rs");
        assert_eq!(
            normalize_rel_path(root, nested).unwrap(),
            "src/engine/read.rs"
        );

        let escape = Path::new("../etc/passwd");
        assert!(normalize_rel_path(root, escape).is_err());
    }
}
