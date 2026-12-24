//! Opt-in visual indexing helpers for images (`png`, `jpg`, `jpeg`, `webp`) and PDFs (`pdf` via `pdftoppm`).
//!
//! Keeps text-only workspaces free of media noise unless `[visual].enabled = true` in `.smgrep.toml`.

use crate::ignore_rules::{ALWAYS_IGNORED_DIRS, CUSTOM_IGNORE_FILES, DEFAULT_NOISE_DIRS};
use crate::repo_config::VisualConfig;
use anyhow::{Context, Result};
use ignore::WalkBuilder;
use image::imageops::FilterType;
use image::ImageFormat;
use smgrep_core::normalize_rel_path;
use std::collections::HashSet;
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;

pub const DEFAULT_MEDIA_TIMEOUT_SECS: u64 = 60;
pub const DEFAULT_MEDIA_PROBE_TIMEOUT_SECS: u64 = 15;
const MAX_MEDIA_STDIO_BYTES: usize = 4 * 1024 * 1024;

pub(crate) fn media_timeout_from_env() -> Duration {
    let secs = std::env::var("SMGREP_MEDIA_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_MEDIA_TIMEOUT_SECS);
    Duration::from_secs(secs)
}

pub(crate) fn media_probe_timeout_from_env() -> Duration {
    media_timeout_from_env().min(Duration::from_secs(DEFAULT_MEDIA_PROBE_TIMEOUT_SECS))
}

fn drain_pipe_capped(mut reader: impl Read, max_bytes: usize) -> Vec<u8> {
    let mut captured = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if captured.len() < max_bytes {
                    let take = n.min(max_bytes - captured.len());
                    captured.extend_from_slice(&chunk[..take]);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    captured
}

pub(crate) fn run_command_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
    label: &str,
) -> Result<std::process::Output> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("Failed to spawn `{label}`"))?;

    let stdout_handle = child
        .stdout
        .take()
        .map(|pipe| std::thread::spawn(move || drain_pipe_capped(pipe, MAX_MEDIA_STDIO_BYTES)));
    let stderr_handle = child
        .stderr
        .take()
        .map(|pipe| std::thread::spawn(move || drain_pipe_capped(pipe, MAX_MEDIA_STDIO_BYTES)));

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child
            .try_wait()
            .with_context(|| format!("Failed while waiting for `{label}`"))?
        {
            Some(status) => break status,
            None => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let join_deadline = Instant::now() + Duration::from_millis(100);
                    for handle in [stdout_handle, stderr_handle].into_iter().flatten() {
                        while !handle.is_finished() && Instant::now() < join_deadline {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        if handle.is_finished() {
                            let _ = handle.join();
                        }
                    }
                    anyhow::bail!(
                        "Timed out running `{label}` after {}ms",
                        timeout.as_millis()
                    );
                }
                let sleep_for =
                    Duration::from_millis(10).min(deadline.saturating_duration_since(now));
                std::thread::sleep(sleep_for);
            }
        }
    };

    let stdout = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    Ok(std::process::Output {
        status,
        stdout,
        stderr,
    })
}

pub const VISUAL_KIND_IMAGE: &str = "visual:image";
pub const VISUAL_KIND_PDF_PAGE: &str = "visual:pdf_page";

#[derive(Debug, Clone)]
pub struct PreparedVisualPage {
    pub page: usize,
    pub total_pages: usize,
    pub width: u32,
    pub height: u32,
    pub data_url: String,
}

#[derive(Debug, Clone)]
pub enum VisualPrepareOutcome {
    Ready {
        pages: Vec<PreparedVisualPage>,
        /// Total source PDF pages when truncated by `[visual].max_pdf_pages` (`Some(0)` if exact total unknown).
        truncated_total_pages: Option<usize>,
    },
    SkippedBelowMinDimensions {
        width: u32,
        height: u32,
    },
    SkippedMissingPdftoppm,
    SkippedEmpty,
}

pub fn is_visual_kind(kind: Option<&str>) -> bool {
    matches!(kind, Some(VISUAL_KIND_IMAGE | VISUAL_KIND_PDF_PAGE))
}

/// Detects a binary by environment override (`env_var`, empty disables lookup) or `PATH`.
pub(crate) fn detect_bin_with_env(
    env_var: &str,
    unix_name: &str,
    win_name: &str,
) -> Option<String> {
    if let Ok(explicit) = std::env::var(env_var) {
        let trimmed = explicit.trim();
        if trimmed.is_empty() {
            return None;
        }
        let p = Path::new(trimmed);
        if p.is_file() {
            return Some(trimmed.to_string());
        }
        return None;
    }

    let bin_name = if cfg!(windows) { win_name } else { unix_name };
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin_name);
        if candidate.is_file() {
            return Some(candidate.display().to_string());
        }
    }
    None
}

pub(crate) fn find_sibling_or_path_bin(
    primary_bin: &str,
    unix_name: &str,
    win_name: &str,
) -> Option<PathBuf> {
    let bin_name = if cfg!(windows) { win_name } else { unix_name };
    let sibling = Path::new(primary_bin).parent().map(|d| d.join(bin_name));
    sibling.filter(|p| p.is_file()).or_else(|| {
        std::env::var_os("PATH").and_then(|pv| {
            std::env::split_paths(&pv)
                .map(|d| d.join(bin_name))
                .find(|p| p.is_file())
        })
    })
}

/// Detects the Poppler `pdftoppm` binary (allowing `SMGREP_PDFTOPPM_BIN` override; empty disables it).
pub fn detect_pdftoppm_bin() -> Option<String> {
    detect_bin_with_env("SMGREP_PDFTOPPM_BIN", "pdftoppm", "pdftoppm.exe")
}

/// Discovers candidate files matching `extensions` while respecting `.gitignore`,
/// `.smgrepignore`, and framework noise directories (`node_modules`, `target`, `.next`, ...).
pub(crate) fn discover_files_by_extensions(
    workspace_root: &Path,
    enabled: bool,
    extensions: &[String],
) -> Vec<(String, PathBuf)> {
    if !enabled || extensions.is_empty() {
        return Vec::new();
    }

    let mut builder = WalkBuilder::new(workspace_root);
    builder
        .hidden(true)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .require_git(false)
        .follow_links(false)
        .sort_by_file_path(|a, b| a.cmp(b))
        .filter_entry(|entry| {
            if entry.file_type().is_some_and(|ft| ft.is_dir()) {
                let name = entry.file_name().to_string_lossy();
                return !ALWAYS_IGNORED_DIRS.contains(&name.as_ref())
                    && !DEFAULT_NOISE_DIRS.contains(&name.as_ref());
            }
            true
        });

    for filename in CUSTOM_IGNORE_FILES {
        builder.add_custom_ignore_filename(filename);
    }

    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for dent in builder.build().flatten() {
        if !dent.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let path = dent.path();
        let matches = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.trim().to_ascii_lowercase())
            .is_some_and(|ext| extensions.iter().any(|allowed| allowed == &ext));
        if !matches {
            continue;
        }
        if let Ok(rel) = normalize_rel_path(workspace_root, path) {
            if !rel.is_empty() && seen.insert(rel.clone()) {
                out.push((rel, path.to_path_buf()));
            }
        }
    }
    out
}

/// Discovers visual candidate files matching `[visual].extensions` while respecting `.gitignore`,
/// `.smgrepignore`, and framework noise directories (`node_modules`, `target`, `.next`, ...).
pub fn discover_visual_files(workspace_root: &Path, cfg: &VisualConfig) -> Vec<(String, PathBuf)> {
    discover_files_by_extensions(workspace_root, cfg.enabled, &cfg.extensions)
}

/// Prepares either an image file or PDF document into resized PNG `data:image/png;base64,...` items.
pub fn prepare_visual_file(path: &Path, cfg: &VisualConfig) -> Result<VisualPrepareOutcome> {
    if VisualConfig::is_pdf(path) {
        prepare_pdf_file(path, cfg)
    } else {
        prepare_image_file(path, cfg)
    }
}

pub fn prepare_image_file(path: &Path, cfg: &VisualConfig) -> Result<VisualPrepareOutcome> {
    let (orig_w, orig_h) = image::image_dimensions(path)
        .with_context(|| format!("Failed to read image dimensions: {}", path.display()))?;
    if orig_w < cfg.min_width || orig_h < cfg.min_height {
        return Ok(VisualPrepareOutcome::SkippedBelowMinDimensions {
            width: orig_w,
            height: orig_h,
        });
    }

    let (w, h, png_bytes) = encode_resized_png_from_path(path, cfg.max_edge)?;
    let data_url = format!("data:image/png;base64,{}", encode_base64(&png_bytes));
    Ok(VisualPrepareOutcome::Ready {
        pages: vec![PreparedVisualPage {
            page: 1,
            total_pages: 1,
            width: w,
            height: h,
            data_url,
        }],
        truncated_total_pages: None,
    })
}

fn detect_pdf_total_pages(pdftoppm_bin: &str, pdf_path: &Path) -> Option<usize> {
    let pdfinfo_cmd = find_sibling_or_path_bin(pdftoppm_bin, "pdfinfo", "pdfinfo.exe")?;
    let mut cmd = Command::new(&pdfinfo_cmd);
    cmd.arg(pdf_path);
    let out = run_command_with_timeout(&mut cmd, media_probe_timeout_from_env(), "pdfinfo").ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("Pages:") {
            if let Ok(n) = rest.trim().parse::<usize>() {
                return Some(n);
            }
        }
    }
    None
}

/// Detects configured `extensions` that are blocked by positive glob rules in `.smgrepignore`.
pub(crate) fn find_blocked_extensions_in_smgrepignore(
    workspace_root: &Path,
    enabled: bool,
    extensions: &[String],
) -> Vec<String> {
    if !enabled || extensions.is_empty() {
        return Vec::new();
    }
    let Ok(raw) = fs::read_to_string(workspace_root.join(crate::repo_config::IGNORE_FILENAME))
    else {
        return Vec::new();
    };
    let mut blocked = Vec::new();
    let mut unblocked = HashSet::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if let Some(neg) = lower.strip_prefix('!') {
            for ext in extensions {
                if neg.contains(&format!(".{ext}")) || neg == *ext {
                    unblocked.insert(ext.clone());
                }
            }
            continue;
        }
        for ext in extensions {
            if (lower == format!("*.{ext}")
                || lower == format!(".{ext}")
                || lower == format!("**/*.{ext}"))
                && !blocked.contains(ext)
            {
                blocked.push(ext.clone());
            }
        }
    }
    blocked.retain(|ext| !unblocked.contains(ext));
    blocked
}

/// Detects configured `[visual].extensions` that are blocked by positive glob rules in `.smgrepignore`.
pub fn find_blocked_visual_extensions_in_smgrepignore(
    workspace_root: &Path,
    cfg: &VisualConfig,
) -> Vec<String> {
    find_blocked_extensions_in_smgrepignore(workspace_root, cfg.enabled, &cfg.extensions)
}

pub fn prepare_pdf_file(path: &Path, cfg: &VisualConfig) -> Result<VisualPrepareOutcome> {
    let Some(pdftoppm) = detect_pdftoppm_bin() else {
        tracing::warn!(
            "Skipping PDF '{}' because `pdftoppm` (Poppler) was not found; install poppler-utils to index PDFs.",
            path.display()
        );
        return Ok(VisualPrepareOutcome::SkippedMissingPdftoppm);
    };

    let tmp_dir = TempDir::new().context("Failed to create temp directory for PDF rendering")?;
    let prefix = tmp_dir.path().join("page");
    let cap = cfg.max_pdf_pages.max(1);
    let known_total_pages = detect_pdf_total_pages(&pdftoppm, path);
    // Probe one extra page when pdfinfo is absent so truncation above `max_pdf_pages` is still detected.
    let render_limit = if known_total_pages.is_some() {
        cap
    } else {
        cap + 1
    };
    let max_pages_str = render_limit.to_string();
    let dpi_str = cfg.pdf_dpi.clamp(36, 600).to_string();

    let mut cmd = Command::new(&pdftoppm);
    cmd.args(["-png", "-r", &dpi_str, "-f", "1", "-l", &max_pages_str])
        .arg(path)
        .arg(&prefix);
    let output = run_command_with_timeout(&mut cmd, media_timeout_from_env(), &pdftoppm)
        .with_context(|| format!("Failed to invoke `{pdftoppm}` for {}", path.display()))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!(
            "`pdftoppm` exited with status {} on {}: {}",
            output.status,
            path.display(),
            stderr.trim()
        );
    }

    let mut page_files: Vec<(usize, PathBuf)> = Vec::new();
    for entry in fs::read_dir(tmp_dir.path())? {
        let entry = entry?;
        let p = entry.path();
        if !p.is_file()
            || !p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("png"))
        {
            continue;
        }
        let page_num = p
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.rsplit('-').next())
            .and_then(|digits| digits.parse::<usize>().ok())
            .unwrap_or(0);
        if page_num > 0 {
            page_files.push((page_num, p));
        }
    }
    page_files.sort_by_key(|(num, _)| *num);
    if page_files.is_empty() {
        return Ok(VisualPrepareOutcome::SkippedEmpty);
    }

    let truncated_total_pages = match known_total_pages {
        Some(total) if total > cap => Some(total),
        Some(_) => None,
        None if page_files.len() > cap => Some(0),
        None => None,
    };
    page_files.truncate(cap);

    let total_pages = page_files.len();
    let mut prepared = Vec::with_capacity(total_pages);
    for (page_num, png_path) in page_files {
        let (w, h, png_bytes) = encode_resized_png_from_path(&png_path, cfg.max_edge)?;
        let data_url = format!("data:image/png;base64,{}", encode_base64(&png_bytes));
        prepared.push(PreparedVisualPage {
            page: page_num,
            total_pages,
            width: w,
            height: h,
            data_url,
        });
    }

    Ok(VisualPrepareOutcome::Ready {
        pages: prepared,
        truncated_total_pages,
    })
}

fn encode_resized_png_from_path(path: &Path, max_edge: u32) -> Result<(u32, u32, Vec<u8>)> {
    let img = image::open(path).with_context(|| format!("Failed to decode {}", path.display()))?;
    let (w, h) = (img.width(), img.height());
    let cap = max_edge.max(64);
    let resized = if w.max(h) > cap {
        img.resize(cap, cap, FilterType::Triangle)
    } else {
        img
    };
    let (out_w, out_h) = (resized.width(), resized.height());
    let mut buf = Cursor::new(Vec::new());
    resized
        .write_to(&mut buf, ImageFormat::Png)
        .with_context(|| format!("Failed to re-encode PNG for {}", path.display()))?;
    Ok((out_w, out_h, buf.into_inner()))
}

pub(crate) fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = *chunk.get(1).unwrap_or(&0) as usize;
        let b2 = *chunk.get(2).unwrap_or(&0) as usize;
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1 >> 4)] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((b1 & 0x0f) << 2) | (b2 >> 6)] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[b2 & 0x3f] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgba};

    fn write_test_png(path: &Path, w: u32, h: u32) {
        let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(w, h, Rgba([24, 144, 255, 255]));
        img.save_with_format(path, ImageFormat::Png).unwrap();
    }

    #[test]
    fn skips_small_images_and_resizes_oversized_images() {
        let dir = TempDir::new().unwrap();
        let icon = dir.path().join("favicon.png");
        write_test_png(&icon, 64, 64);

        let large = dir.path().join("diagram.png");
        write_test_png(&large, 2240, 1120);

        let cfg = VisualConfig {
            enabled: true,
            ..Default::default()
        };

        match prepare_image_file(&icon, &cfg).unwrap() {
            VisualPrepareOutcome::SkippedBelowMinDimensions { width, height } => {
                assert_eq!((width, height), (64, 64));
            }
            other => panic!("expected skip for 64x64 icon, got {other:?}"),
        }

        match prepare_image_file(&large, &cfg).unwrap() {
            VisualPrepareOutcome::Ready { pages, .. } => {
                assert_eq!(pages.len(), 1);
                assert_eq!(pages[0].page, 1);
                assert_eq!(pages[0].width, 1120);
                assert_eq!(pages[0].height, 560);
                assert!(pages[0].data_url.starts_with("data:image/png;base64,"));
            }
            other => panic!("expected resized image, got {other:?}"),
        }
    }

    #[test]
    fn missing_pdftoppm_skips_gracefully_without_error() {
        static ENV_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        let _guard = ENV_LOCK
            .get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap();
        let dir = TempDir::new().unwrap();
        let pdf = dir.path().join("doc.pdf");
        fs::write(&pdf, b"%PDF-1.4\n%fake\n").unwrap();

        let prev = std::env::var_os("SMGREP_PDFTOPPM_BIN");
        std::env::set_var("SMGREP_PDFTOPPM_BIN", "");
        let cfg = VisualConfig {
            enabled: true,
            ..Default::default()
        };
        let outcome = prepare_pdf_file(&pdf, &cfg).unwrap();
        match prev {
            Some(v) => std::env::set_var("SMGREP_PDFTOPPM_BIN", v),
            None => std::env::remove_var("SMGREP_PDFTOPPM_BIN"),
        }
        assert!(matches!(
            outcome,
            VisualPrepareOutcome::SkippedMissingPdftoppm
        ));
    }

    #[test]
    fn discover_visual_files_honors_opt_in_and_smgrepignore() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::write(root.join(".smgrepignore"), "ignored/\n").unwrap();
        fs::create_dir_all(root.join("assets")).unwrap();
        fs::create_dir_all(root.join("ignored")).unwrap();
        fs::create_dir_all(root.join("node_modules/pkg")).unwrap();

        write_test_png(&root.join("assets/ok.png"), 256, 256);
        write_test_png(&root.join("ignored/skip.png"), 256, 256);
        write_test_png(&root.join("node_modules/pkg/dep.png"), 256, 256);

        let disabled = VisualConfig::default();
        assert!(discover_visual_files(root, &disabled).is_empty());

        let enabled = VisualConfig {
            enabled: true,
            ..Default::default()
        };
        let found = discover_visual_files(root, &enabled);
        let rels: Vec<&str> = found.iter().map(|(r, _)| r.as_str()).collect();
        assert_eq!(rels, vec!["assets/ok.png"]);

        fs::write(root.join(".smgrepignore"), "*.png\n*.pdf\n").unwrap();
        let blocked = find_blocked_visual_extensions_in_smgrepignore(root, &enabled);
        assert_eq!(blocked, vec!["png", "pdf"]);
    }

    #[test]
    fn run_command_with_timeout_kills_hanging_subprocess() {
        #[cfg(unix)]
        let mut cmd = {
            let mut c = Command::new("sh");
            c.args(["-c", "sleep 5"]);
            c
        };
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("cmd");
            c.args(["/C", "ping -n 6 127.0.0.1 >nul"]);
            c
        };

        let started = Instant::now();
        let err = run_command_with_timeout(&mut cmd, Duration::from_millis(200), "sleep-test")
            .expect_err("expected timeout error")
            .to_string();
        let elapsed = started.elapsed();
        assert!(
            err.contains("Timed out"),
            "expected 'Timed out' in error, got: {err}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "timeout took too long: {elapsed:?}"
        );
    }
}
