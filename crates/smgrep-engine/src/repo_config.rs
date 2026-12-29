//! Per-repository configuration (`.smgrep.toml`) and smart workspace initializer (`smgrep init`).
//!
//! Zero-dependency TOML subset parser so `smgrep` keeps fast offline Rust builds while
//! letting every user customize `verify` commands, `repo_map` token budget, and search defaults.

use crate::ignore_rules::is_default_noise_entry;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use smgrep_core::resolve_workspace_path_checked;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

pub const CONFIG_FILENAME: &str = ".smgrep.toml";
pub const IGNORE_FILENAME: &str = ".smgrepignore";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CustomLspConfig {
    pub name: String,
    pub extensions: Vec<String>,
    pub command: String,
    pub args: Vec<String>,
    pub language_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VisualConfig {
    pub enabled: bool,
    pub extensions: Vec<String>,
    pub min_width: u32,
    pub min_height: u32,
    pub max_edge: u32,
    pub max_pdf_pages: usize,
    pub pdf_dpi: u32,
}

impl Default for VisualConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            extensions: vec![
                "png".into(),
                "jpg".into(),
                "jpeg".into(),
                "webp".into(),
                "pdf".into(),
            ],
            min_width: 128,
            min_height: 128,
            max_edge: 1120,
            max_pdf_pages: 30,
            pdf_dpi: 150,
        }
    }
}

impl VisualConfig {
    /// Returns true if `enabled` and the file's lowercase extension is listed in `extensions`.
    pub fn matches_path(&self, path: &Path) -> bool {
        path_matches_extensions(self.enabled, &self.extensions, path)
    }

    pub fn is_pdf(path: &Path) -> bool {
        path.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioConfig {
    pub enabled: bool,
    pub extensions: Vec<String>,
    pub window_seconds: u32,
    pub max_audio_seconds: u32,
    pub sample_rate: u32,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            extensions: vec![
                "wav".into(),
                "mp3".into(),
                "m4a".into(),
                "ogg".into(),
                "flac".into(),
            ],
            window_seconds: 30,
            max_audio_seconds: 600,
            sample_rate: 16000,
        }
    }
}

impl AudioConfig {
    /// Returns true if `enabled` and the file's lowercase extension is listed in `extensions`.
    pub fn matches_path(&self, path: &Path) -> bool {
        path_matches_extensions(self.enabled, &self.extensions, path)
    }
}

fn path_matches_extensions(enabled: bool, extensions: &[String], path: &Path) -> bool {
    if !enabled {
        return false;
    }
    let Some(ext) = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.trim().to_ascii_lowercase())
        .filter(|e| !e.is_empty())
    else {
        return false;
    };
    extensions.iter().any(|allowed| allowed == &ext)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RepoConfig {
    pub repo_map_max_tokens: usize,
    pub repo_map_max_sigs: usize,
    pub search_limit: usize,
    pub verify_commands: Vec<String>,
    pub lsp_servers: BTreeMap<String, CustomLspConfig>,
    #[serde(default)]
    pub lsp_prewarm: bool,
    pub visual: VisualConfig,
    pub audio: AudioConfig,
}

impl Default for RepoConfig {
    fn default() -> Self {
        Self {
            repo_map_max_tokens: 1500,
            repo_map_max_sigs: 8,
            search_limit: 8,
            verify_commands: Vec::new(),
            lsp_servers: BTreeMap::new(),
            lsp_prewarm: false,
            visual: VisualConfig::default(),
            audio: AudioConfig::default(),
        }
    }
}

impl RepoConfig {
    /// Loads `.smgrep.toml` from `workspace_root` if present (and confined inside `workspace_root`),
    /// otherwise returns defaults.
    pub fn load(workspace_root: &Path) -> Self {
        let Ok(canon_root) = workspace_root.canonicalize() else {
            return Self::default();
        };
        let Ok(checked) = resolve_workspace_path_checked(&canon_root, CONFIG_FILENAME) else {
            return Self::default();
        };
        let Ok(raw) = fs::read_to_string(checked) else {
            return Self::default();
        };
        parse_smgrep_toml(&raw)
    }

    /// Finds the first configured `[lsp.*]` entry matching the file's extension (case-insensitive).
    pub fn find_custom_lsp(&self, path: &Path) -> Option<&CustomLspConfig> {
        let ext = path.extension()?.to_str()?.trim().to_ascii_lowercase();
        if ext.is_empty() {
            return None;
        }
        self.lsp_servers
            .values()
            .find(|entry| entry.extensions.iter().any(|e| e == &ext))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitReport {
    pub detected_stacks: Vec<String>,
    pub noisy_dirs: Vec<String>,
    pub created_ignore: bool,
    pub created_config: bool,
    pub ignore_path: String,
    pub config_path: String,
}

/// Inspects `workspace_root`, detects framework stacks and high-volume non-code directories,
/// and generates `.smgrepignore` + `.smgrep.toml`.
pub fn init_workspace(workspace_root: &Path, force: bool) -> Result<InitReport> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;

    let stacks = detect_stacks(&canon_root);
    let noisy_dirs = detect_noisy_asset_dirs(&canon_root);
    let verify_cmds = default_verify_commands(&canon_root, &stacks);

    let ignore_abs = canon_root.join(IGNORE_FILENAME);
    let ignore_content = render_smgrepignore(&stacks, &noisy_dirs);
    let created_ignore = write_config_file_checked(&ignore_abs, &ignore_content, force)?;

    let config_abs = canon_root.join(CONFIG_FILENAME);
    let config_content = render_smgreptoml(&stacks, &verify_cmds);
    let created_config = write_config_file_checked(&config_abs, &config_content, force)?;

    Ok(InitReport {
        detected_stacks: stacks,
        noisy_dirs,
        created_ignore,
        created_config,
        ignore_path: IGNORE_FILENAME.to_string(),
        config_path: CONFIG_FILENAME.to_string(),
    })
}

fn write_config_file_checked(path: &Path, content: &str, force: bool) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            anyhow::bail!("Refusing to write through symlink: {}", path.display());
        }
        Ok(_) if !force => return Ok(false),
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| format!("Failed to inspect {}", path.display()));
        }
    }
    fs::write(path, content).with_context(|| format!("Failed to write {}", path.display()))?;
    Ok(true)
}

pub fn detect_stacks(root: &Path) -> Vec<String> {
    let mut stacks = Vec::new();
    if root.join("Cargo.toml").is_file() {
        stacks.push("rust".into());
    }
    if root.join("package.json").is_file() {
        stacks.push("node".into());
    }
    if root.join("tsconfig.json").is_file() || root.join("tsconfig.base.json").is_file() {
        stacks.push("typescript".into());
    }
    let has_next = ["next.config.ts", "next.config.mjs", "next.config.js"]
        .iter()
        .any(|f| root.join(f).is_file() || root.join("apps/web").join(f).is_file());
    if has_next {
        stacks.push("nextjs".into());
    }
    if root.join("pyproject.toml").is_file() || root.join("requirements.txt").is_file() {
        stacks.push("python".into());
    }
    if root.join("go.mod").is_file() {
        stacks.push("go".into());
    }
    if stacks.is_empty() {
        stacks.push("generic".into());
    }
    stacks
}

/// Folders holding at least this many images/fonts/minified bundles are worth skipping whole.
const MIN_ASSETS_PER_NOISY_DIR: usize = 25;
const MAX_NOISE_SCAN_DEPTH: usize = 6;

#[derive(Default)]
struct NoiseScan {
    /// Root-anchored `.gitignore` patterns for asset-only folders.
    asset_dirs: BTreeSet<String>,
    vendor_dirs: BTreeSet<String>,
}

struct DirNoise {
    /// Every file below is already skipped by default, so ignoring the folder hides nothing.
    only_noise: bool,
    assets: usize,
}

fn detect_noisy_asset_dirs(root: &Path) -> Vec<String> {
    let mut scan = NoiseScan::default();
    scan_dir_noise(root, root, 0, &mut scan);
    scan.vendor_dirs.extend(scan.asset_dirs);
    scan.vendor_dirs.into_iter().collect()
}

/// Finds the topmost folders made only of default-skipped files. Anything the scan cannot
/// see (too deep, unreadable, symlinked) counts as code, so its parents are never ignored.
fn scan_dir_noise(root: &Path, dir: &Path, depth: usize, scan: &mut NoiseScan) -> DirNoise {
    let mut noise = DirNoise {
        only_noise: true,
        assets: 0,
    };
    let entries = match fs::read_dir(dir) {
        Ok(entries) if depth <= MAX_NOISE_SCAN_DEPTH => entries,
        _ => {
            noise.only_noise = false;
            return noise;
        }
    };
    let mut asset_only_children = Vec::new();
    for entry in entries {
        let Ok((entry, file_type)) = entry.and_then(|e| e.file_type().map(|t| (e, t))) else {
            noise.only_noise = false;
            continue;
        };
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if !file_type.is_dir() {
            noise.assets += usize::from(is_asset_filename(&name));
            noise.only_noise &= file_type.is_file() && is_default_noise_entry(&name, false);
            continue;
        }
        let rel = rel_slash_path(root, &path);
        if name == "vendor" {
            scan.vendor_dirs.insert("**/vendor/".to_string());
        } else if name == "fixtures" && rel.contains("tests/fixtures") {
            scan.vendor_dirs.insert(format!("{rel}/"));
        } else if !is_default_noise_entry(&name, true) {
            let child = scan_dir_noise(root, &path, depth + 1, scan);
            noise.assets += child.assets;
            noise.only_noise &= child.only_noise;
            if child.only_noise && child.assets >= MIN_ASSETS_PER_NOISY_DIR {
                asset_only_children.push(rel);
            }
        }
    }
    if dir == root || !noise.only_noise {
        scan.asset_dirs.extend(
            asset_only_children
                .iter()
                .map(|rel| format!("/{}/", escape_gitignore(rel))),
        );
    }
    noise
}

fn is_asset_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        ".svg", ".png", ".jpg", ".webp", ".woff2", ".min.js", ".min.css",
    ]
    .iter()
    .any(|ext| lower.ends_with(ext))
}

fn rel_slash_path(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// Escapes glob characters so folders like `app/[id]` are matched literally.
fn escape_gitignore(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for ch in path.chars() {
        if matches!(ch, '*' | '?' | '[' | ']' | '{' | '}') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn default_verify_commands(root: &Path, stacks: &[String]) -> Vec<String> {
    let mut cmds = Vec::new();
    if stacks.iter().any(|s| s == "rust") {
        cmds.push("cargo check --workspace".into());
        cmds.push("cargo test --workspace".into());
    }
    if stacks.iter().any(|s| s == "node" || s == "typescript") {
        if root.join("scripts/verify-compact.mjs").is_file() {
            cmds.push("node scripts/verify-compact.mjs".into());
        } else {
            if root.join("node_modules/.bin/tsc").is_file() {
                cmds.push("./node_modules/.bin/tsc --noEmit".into());
            }
            if root.join("node_modules/.bin/vitest").is_file() {
                cmds.push("./node_modules/.bin/vitest run".into());
            } else if root.join("package.json").is_file() {
                cmds.push("npm test".into());
            }
        }
    }
    if stacks.iter().any(|s| s == "python") {
        cmds.push("pytest -q".into());
    }
    if stacks.iter().any(|s| s == "go") {
        cmds.push("go test ./...".into());
    }
    cmds
}

fn render_smgrepignore(stacks: &[String], noisy_dirs: &[String]) -> String {
    let mut lines = vec![
        "# .smgrepignore — Generated by `smgrep init`".to_string(),
        "# Keeps semantic index, AST repo-map, and file watcher focused on source code."
            .to_string(),
        "".to_string(),
        "# Build & framework artifacts".to_string(),
        "dist/".to_string(),
        "build/".to_string(),
        "out/".to_string(),
        "coverage/".to_string(),
    ];
    if stacks
        .iter()
        .any(|s| s == "nextjs" || s == "typescript" || s == "node")
    {
        lines.push(".next/".into());
        lines.push(".turbo/".into());
        lines.push(".vite/".into());
        lines.push("next-env.d.ts".into());
        lines.push("*.tsbuildinfo".into());
    }
    if stacks.iter().any(|s| s == "python") {
        lines.push(".venv/".into());
        lines.push("__pycache__/".into());
    }
    if !noisy_dirs.is_empty() {
        lines.push("".into());
        lines.push(
            "# High-volume asset / vendor / fixture directories detected in workspace".into(),
        );
        for d in noisy_dirs {
            lines.push(d.clone());
        }
    }
    lines.extend([
        "".to_string(),
        "# Minified bundles, binaries, media & databases".to_string(),
        "# NOTE: If you enable [visual] or [audio] in .smgrep.toml, remove matching extensions below (or negate e.g. !docs/*.pdf, !assets/*.png, !calls/*.mp3)".to_string(),
        "*.min.js".to_string(),
        "*.min.cjs".to_string(),
        "*.min.mjs".to_string(),
        "*.min.css".to_string(),
        "*.map".to_string(),
        "*.tiktoken".to_string(),
        "*.png".to_string(),
        "*.jpg".to_string(),
        "*.jpeg".to_string(),
        "*.svg".to_string(),
        "*.webp".to_string(),
        "*.ico".to_string(),
        "*.pdf".to_string(),
        "*.wav".to_string(),
        "*.mp3".to_string(),
        "*.m4a".to_string(),
        "*.ogg".to_string(),
        "*.flac".to_string(),
        "*.woff".to_string(),
        "*.woff2".to_string(),
        "*.db".to_string(),
        "*.sqlite*".to_string(),
    ]);
    lines.join("\n") + "\n"
}

fn render_smgreptoml(stacks: &[String], verify_cmds: &[String]) -> String {
    let cmds_toml = verify_cmds
        .iter()
        .map(|c| format!("  \"{}\"", c.replace('"', "\\\"")))
        .collect::<Vec<_>>()
        .join(",\n");
    let cmds_block = if cmds_toml.is_empty() {
        "commands = []".to_string()
    } else {
        format!("commands = [\n{cmds_toml}\n]")
    };
    format!(
        "# .smgrep.toml — Repository configuration generated by `smgrep init`\n\
         # Detected stacks: {}\n\n\
         [search]\n\
         limit = 8\n\n\
         [repo_map]\n\
         max_tokens = 1500\n\
         max_sigs = 8\n\n\
         [verify]\n\
         {cmds_block}\n\n\
         # Optional custom --stdio LSP overrides or extra languages:\n\
         # [lsp]\n\
         # prewarm = true\n\
         # [lsp.kotlin]\n\
         # extensions = [\"kt\", \"kts\"]\n\
         # command = \"kotlin-language-server\"\n\
         # args = []\n\
         # language_id = \"kotlin\"\n\n\
         # Optional visual indexing (images & PDFs via EmbeddingGemma 2 mmproj, 768d):\n\
         # [visual]\n\
         # enabled = false\n\
         # extensions = [\"png\", \"jpg\", \"jpeg\", \"webp\", \"pdf\"]\n\
         # min_width = 128\n\
         # min_height = 128\n\
         # max_edge = 1120\n\
         # max_pdf_pages = 30\n\
         # pdf_dpi = 150\n\n\
         # Optional audio indexing (requires ffmpeg in PATH, uses shared EmbeddingGemma 2 mmproj, 768d):\n\
         # [audio]\n\
         # enabled = false\n\
         # extensions = [\"wav\", \"mp3\", \"m4a\", \"ogg\", \"flac\"]\n\
         # window_seconds = 30\n\
         # max_audio_seconds = 600\n\
         # sample_rate = 16000\n",
        stacks.join(", ")
    )
}

fn lsp_section_name(section: &str) -> Option<String> {
    if section == "lsp" {
        return Some("custom".to_string());
    }
    section
        .strip_prefix("lsp.")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
}

fn ensure_lsp_entry<'a>(cfg: &'a mut RepoConfig, name: &str) -> &'a mut CustomLspConfig {
    cfg.lsp_servers
        .entry(name.to_string())
        .or_insert_with(|| CustomLspConfig {
            name: name.to_string(),
            extensions: Vec::new(),
            command: String::new(),
            args: Vec::new(),
            language_id: name.to_string(),
        })
}

fn normalize_extensions(items: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for item in items {
        let norm = item.trim().trim_start_matches('.').to_ascii_lowercase();
        if !norm.is_empty() && !out.contains(&norm) {
            out.push(norm);
        }
    }
    out
}

fn parse_quoted_scalar(val: &str) -> Option<String> {
    let mut items = Vec::new();
    collect_quoted_strings(val, &mut items);
    items.into_iter().next()
}

fn parse_smgrep_toml(raw: &str) -> RepoConfig {
    let mut cfg = RepoConfig::default();
    let mut section = String::new();
    let mut in_array = false;
    let mut array_key = String::new();
    let mut array_items: Vec<String> = Vec::new();

    for raw_line in raw.lines() {
        let line = strip_toml_comment(raw_line).trim().to_string();
        if line.is_empty() {
            continue;
        }
        if in_array {
            collect_quoted_strings(&line, &mut array_items);
            if has_closing_bracket_outside_quotes(&line) {
                apply_array(&mut cfg, &section, &array_key, &array_items);
                in_array = false;
                array_key.clear();
                array_items.clear();
            }
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        if val.starts_with('[') {
            collect_quoted_strings(val, &mut array_items);
            if has_closing_bracket_outside_quotes(val) {
                apply_array(&mut cfg, &section, key, &array_items);
                array_items.clear();
            } else {
                in_array = true;
                array_key = key.to_string();
            }
            continue;
        }
        if section == "lsp" && key == "prewarm" {
            if let Ok(b) = val.parse::<bool>() {
                cfg.lsp_prewarm = b;
            }
            continue;
        }
        if let Some(lsp_name) = lsp_section_name(&section) {
            if let Some(scalar) = parse_quoted_scalar(val) {
                let entry = ensure_lsp_entry(&mut cfg, &lsp_name);
                match key {
                    "command" => entry.command = scalar.trim().to_string(),
                    "language_id" => {
                        let lid = scalar.trim().to_string();
                        if !lid.is_empty() {
                            entry.language_id = lid;
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }
        if section == "visual" {
            match key {
                "enabled" => {
                    if let Ok(b) = val.parse::<bool>() {
                        cfg.visual.enabled = b;
                    }
                }
                "min_width" => {
                    if let Ok(n) = val.parse::<u32>() {
                        cfg.visual.min_width = n;
                    }
                }
                "min_height" => {
                    if let Ok(n) = val.parse::<u32>() {
                        cfg.visual.min_height = n;
                    }
                }
                "max_edge" => {
                    if let Ok(n) = val.parse::<u32>() {
                        cfg.visual.max_edge = n.max(64);
                    }
                }
                "max_pdf_pages" => {
                    if let Ok(n) = val.parse::<usize>() {
                        cfg.visual.max_pdf_pages = n.max(1);
                    }
                }
                "pdf_dpi" => {
                    if let Ok(n) = val.parse::<u32>() {
                        cfg.visual.pdf_dpi = n.clamp(36, 600);
                    }
                }
                _ => {}
            }
            continue;
        }
        if section == "audio" {
            match key {
                "enabled" => {
                    if let Ok(b) = val.parse::<bool>() {
                        cfg.audio.enabled = b;
                    }
                }
                "window_seconds" => {
                    if let Ok(n) = val.parse::<u32>() {
                        cfg.audio.window_seconds = n.clamp(5, 120);
                    }
                }
                "max_audio_seconds" => {
                    if let Ok(n) = val.parse::<u32>() {
                        cfg.audio.max_audio_seconds = n.clamp(5, 7200);
                    }
                }
                "sample_rate" => {
                    if let Ok(n) = val.parse::<u32>() {
                        cfg.audio.sample_rate = n.clamp(8000, 48000);
                    }
                }
                _ => {}
            }
            continue;
        }
        if let Ok(num) = val.parse::<usize>() {
            match (section.as_str(), key) {
                ("repo_map", "max_tokens") if num >= 100 => cfg.repo_map_max_tokens = num,
                ("repo_map", "max_sigs") if num >= 1 => cfg.repo_map_max_sigs = num,
                ("search", "limit") if num >= 1 => cfg.search_limit = num,
                _ => {}
            }
        }
    }
    cfg.lsp_servers
        .retain(|_, v| !v.command.is_empty() && !v.extensions.is_empty());
    cfg
}

fn apply_array(cfg: &mut RepoConfig, section: &str, key: &str, items: &[String]) {
    if section == "verify" && key == "commands" {
        cfg.verify_commands = items.to_vec();
        return;
    }
    if section == "visual" && key == "extensions" {
        cfg.visual.extensions = normalize_extensions(items);
        return;
    }
    if section == "audio" && key == "extensions" {
        cfg.audio.extensions = normalize_extensions(items);
        return;
    }
    if let Some(lsp_name) = lsp_section_name(section) {
        let entry = ensure_lsp_entry(cfg, &lsp_name);
        match key {
            "extensions" => entry.extensions = normalize_extensions(items),
            "args" => entry.args = items.to_vec(),
            _ => {}
        }
    }
}

fn has_closing_bracket_outside_quotes(slice: &str) -> bool {
    let mut in_double = false;
    let mut in_single = false;
    let mut escape = false;
    for ch in slice.chars() {
        if escape {
            escape = false;
            continue;
        }
        if in_double {
            if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                ']' => return true,
                _ => {}
            }
        }
    }
    false
}

fn collect_quoted_strings(slice: &str, out: &mut Vec<String>) {
    let mut in_double = false;
    let mut in_single = false;
    let mut escape = false;
    let mut cur = String::new();
    for ch in slice.chars() {
        if escape {
            match ch {
                'n' => cur.push('\n'),
                't' => cur.push('\t'),
                'r' => cur.push('\r'),
                other => cur.push(other),
            }
            escape = false;
            continue;
        }
        if in_double {
            if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                out.push(cur.clone());
                cur.clear();
                in_double = false;
            } else {
                cur.push(ch);
            }
        } else if in_single {
            // TOML literal strings treat backslashes literally.
            if ch == '\'' {
                out.push(cur.clone());
                cur.clear();
                in_single = false;
            } else {
                cur.push(ch);
            }
        } else if ch == '"' {
            in_double = true;
        } else if ch == '\'' {
            in_single = true;
        }
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escape = false;
    for (idx, ch) in line.char_indices() {
        if escape {
            escape = false;
            continue;
        }
        if in_double {
            if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return &line[..idx],
                _ => {}
            }
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn init_detects_nextjs_and_noisy_assets_and_parses_toml() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::write(root.join("package.json"), "{}").unwrap();
        fs::write(root.join("tsconfig.json"), "{}").unwrap();
        fs::write(root.join("next.config.ts"), "").unwrap();
        fs::create_dir_all(root.join("public/icons")).unwrap();
        for i in 0..30 {
            fs::write(root.join(format!("public/icons/{i}.svg")), "<svg/>").unwrap();
        }

        let report = init_workspace(root, false).unwrap();
        assert!(report.created_ignore);
        assert!(report.created_config);
        assert!(report.detected_stacks.contains(&"nextjs".to_string()));
        assert!(report.noisy_dirs.iter().any(|d| d.contains("public")));

        let ig = fs::read_to_string(root.join(".smgrepignore")).unwrap();
        assert!(ig.contains(".next/"));
        assert!(ig.contains("next-env.d.ts"));
        assert!(ig.contains("*.mp3"));
        assert!(ig.contains("!docs/*.pdf"));

        let toml = fs::read_to_string(root.join(".smgrep.toml")).unwrap();
        assert!(toml.contains("EmbeddingGemma 2 mmproj, 768d"));
        assert!(toml.contains("# [audio]"));

        fs::write(
            root.join(".smgrep.toml"),
            "[repo_map]\nmax_tokens = 1200\n[verify]\ncommands = [\n  \"cargo test\"\n]\n",
        )
        .unwrap();
        let cfg = RepoConfig::load(root);
        assert_eq!(cfg.repo_map_max_tokens, 1200);
        assert_eq!(cfg.verify_commands, vec!["cargo test"]);
    }

    fn listed_files(root: &Path) -> Vec<String> {
        let opts = smgrep_core::FilesOptions {
            glob: None,
            path: None,
            limit: 10_000,
        };
        let mut paths: Vec<String> = crate::files::list_files(root, &opts)
            .unwrap()
            .into_iter()
            .map(|f| f.path)
            .collect();
        paths.sort();
        paths
    }

    fn write_file(root: &Path, rel: &str) {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "x").unwrap();
    }

    #[test]
    fn init_never_hides_code_stored_next_to_many_images() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        let res = "composeApp/src/commonMain/composeResources";
        for i in 0..30 {
            write_file(root, &format!("{res}/drawable/icon{i}.png"));
            write_file(root, &format!("tests/snapshots/out{i}.svg"));
        }
        write_file(root, &format!("{res}/values/strings.xml"));
        write_file(root, "tests/login.rs");
        // Deeper than the scan depth, so the scan cannot see this file.
        write_file(
            root,
            "composeApp/src/commonMain/kotlin/com/demo/app/features/Player.kt",
        );

        let before = listed_files(root);
        assert_eq!(before.len(), 3, "{before:?}");
        let report = init_workspace(root, false).unwrap();
        assert_eq!(listed_files(root), before);
        assert_eq!(
            report.noisy_dirs,
            vec![format!("/{res}/drawable/"), "/tests/snapshots/".to_string()]
        );
    }

    #[test]
    fn init_asset_rules_match_only_the_detected_folder() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        for i in 0..30 {
            write_file(root, &format!("icons/{i}.svg"));
            write_file(root, &format!("app/[id]/img/{i}.png"));
        }
        write_file(root, "app/[id]/page.tsx");
        write_file(root, "app/i/img/loader.ts");
        write_file(root, "src/icons/Icon.tsx");

        let before = listed_files(root);
        let report = init_workspace(root, false).unwrap();
        assert_eq!(listed_files(root), before);
        assert_eq!(report.noisy_dirs, vec!["/app/\\[id\\]/img/", "/icons/"]);
        let matcher = crate::ignore_rules::build_ignore_matcher(root).unwrap();
        assert!(matcher.matched("app/[id]/img", true).is_ignore());
        assert!(matcher.matched("icons", true).is_ignore());
    }

    #[test]
    fn parses_custom_lsp_sections_and_extension_lookup() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::write(
            root.join(".smgrep.toml"),
            r#"
[lsp.kotlin]
extensions = [".KT", "kts"]
command = "kotlin-language-server"
args = ["--stdio"]
language_id = "kotlin"

[lsp.zig]
extensions = [
  "zig",
  "zon"
]
command = "zls"

[lsp.incomplete]
extensions = ["lua"]
"#,
        )
        .unwrap();

        let cfg = RepoConfig::load(root);
        assert_eq!(cfg.lsp_servers.len(), 2);

        let kt = cfg.find_custom_lsp(Path::new("src/Main.kt")).unwrap();
        assert_eq!(kt.name, "kotlin");
        assert_eq!(kt.command, "kotlin-language-server");
        assert_eq!(kt.args, vec!["--stdio"]);
        assert_eq!(kt.language_id, "kotlin");

        let zig = cfg.find_custom_lsp(Path::new("src/main.zig")).unwrap();
        assert_eq!(zig.name, "zig");
        assert_eq!(zig.command, "zls");
        assert!(zig.args.is_empty());
        assert_eq!(zig.language_id, "zig");

        assert!(cfg.find_custom_lsp(Path::new("init.lua")).is_none());
    }

    #[test]
    fn parses_visual_config_defaults_and_overrides() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();

        let defaults = RepoConfig::load(root);
        assert!(!defaults.visual.enabled);
        assert_eq!(defaults.visual.min_width, 128);
        assert_eq!(defaults.visual.min_height, 128);
        assert_eq!(defaults.visual.max_edge, 1120);
        assert_eq!(defaults.visual.max_pdf_pages, 30);
        assert_eq!(defaults.visual.pdf_dpi, 150);
        assert!(!defaults.visual.matches_path(Path::new("diagram.png")));

        fs::write(
            root.join(".smgrep.toml"),
            r#"
[visual]
enabled = true
extensions = [".PNG", "pdf"]
min_width = 256
min_height = 192
max_edge = 896
max_pdf_pages = 12
pdf_dpi = 200
"#,
        )
        .unwrap();

        let cfg = RepoConfig::load(root);
        assert!(cfg.visual.enabled);
        assert_eq!(cfg.visual.extensions, vec!["png", "pdf"]);
        assert_eq!(cfg.visual.min_width, 256);
        assert_eq!(cfg.visual.min_height, 192);
        assert_eq!(cfg.visual.max_edge, 896);
        assert_eq!(cfg.visual.max_pdf_pages, 12);
        assert_eq!(cfg.visual.pdf_dpi, 200);
        assert!(cfg
            .visual
            .matches_path(Path::new("assets/architecture.PNG")));
        assert!(cfg.visual.matches_path(Path::new("docs/manual.pdf")));
        assert!(!cfg.visual.matches_path(Path::new("photo.jpg")));
    }

    #[test]
    fn parses_audio_config_defaults_and_overrides() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();

        let defaults = RepoConfig::load(root);
        assert!(!defaults.audio.enabled);
        assert_eq!(defaults.audio.window_seconds, 30);
        assert_eq!(defaults.audio.max_audio_seconds, 600);
        assert_eq!(defaults.audio.sample_rate, 16000);
        assert!(!defaults.audio.matches_path(Path::new("calls/demo.wav")));

        fs::write(
            root.join(".smgrep.toml"),
            r#"
[audio]
enabled = true
extensions = [".WAV", "mp3"]
window_seconds = 15
max_audio_seconds = 120
sample_rate = 16000
"#,
        )
        .unwrap();

        let cfg = RepoConfig::load(root);
        assert!(cfg.audio.enabled);
        assert_eq!(cfg.audio.extensions, vec!["wav", "mp3"]);
        assert_eq!(cfg.audio.window_seconds, 15);
        assert_eq!(cfg.audio.max_audio_seconds, 120);
        assert_eq!(cfg.audio.sample_rate, 16000);
        assert!(cfg.audio.matches_path(Path::new("calls/demo.WAV")));
        assert!(cfg.audio.matches_path(Path::new("calls/meeting.mp3")));
        assert!(!cfg.audio.matches_path(Path::new("calls/voice.ogg")));
    }

    #[test]
    fn parses_lsp_prewarm_without_breaking_custom_servers() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        assert!(!RepoConfig::default().lsp_prewarm);

        fs::write(
            root.join(".smgrep.toml"),
            r#"
[lsp]
prewarm = true

[lsp.kotlin]
extensions = ["kt", "kts"]
command = "kotlin-language-server"
args = []
language_id = "kotlin"
"#,
        )
        .unwrap();

        let cfg = RepoConfig::load(root);
        assert!(cfg.lsp_prewarm);
        assert_eq!(cfg.lsp_servers.len(), 1);
        assert_eq!(cfg.lsp_servers["kotlin"].command, "kotlin-language-server");
    }

    #[cfg(unix)]
    #[test]
    fn p1_15_init_workspace_refuses_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new().unwrap();
        let root = dir.path().join("repo");
        let outside = dir.path().join("outside");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let live_target = outside.join("live.toml");
        fs::write(&live_target, "ORIGINAL").unwrap();
        symlink(&live_target, root.join(CONFIG_FILENAME)).unwrap();

        let dangling_target = outside.join("dangling.ignore");
        symlink(&dangling_target, root.join(IGNORE_FILENAME)).unwrap();

        let err = init_workspace(&root, false).expect_err("dangling symlink must be refused");
        assert!(
            err.to_string().to_lowercase().contains("symlink"),
            "unexpected err: {err}"
        );
        assert!(
            !dangling_target.exists(),
            "init_workspace wrote through dangling symlink!"
        );

        let err_force = init_workspace(&root, true).expect_err("live symlink must be refused");
        assert!(
            err_force.to_string().to_lowercase().contains("symlink"),
            "unexpected err: {err_force}"
        );
        assert_eq!(
            fs::read_to_string(&live_target).unwrap(),
            "ORIGINAL",
            "init_workspace overwrote external symlink target!"
        );
    }

    #[test]
    fn p1_30_toml_parser_handles_single_quotes_brackets_and_escapes() {
        let raw = r#"
[verify]
commands = [
  'echo "literal # hash" [ok]',
  "echo \"quoted\" \\ done",
]
[lsp.custom]
extensions = ['kt']
command = 'kotlin-lsp#bin'
args = ['--flag=a]b', "two\twords"]
"#;
        let cfg = parse_smgrep_toml(raw);
        assert_eq!(
            cfg.verify_commands,
            vec![r#"echo "literal # hash" [ok]"#, r#"echo "quoted" \ done"#,]
        );
        let lsp = &cfg.lsp_servers["custom"];
        assert_eq!(lsp.extensions, vec!["kt"]);
        assert_eq!(lsp.command, "kotlin-lsp#bin");
        assert_eq!(lsp.args, vec!["--flag=a]b", "two\twords"]);
    }
}
