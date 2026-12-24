//! Opt-in audio indexing helpers (`wav`, `mp3`, `m4a`, `ogg`, `flac`) via `ffmpeg`.
//!
//! Converts audio into `16 kHz` mono PCM WAV windows bounded by `window_seconds` and
//! `max_audio_seconds`, using the active `EmbeddingGemma 2` `mmproj` projector on demand.

use crate::repo_config::AudioConfig;
use crate::visual::{
    detect_bin_with_env, discover_files_by_extensions, encode_base64,
    find_blocked_extensions_in_smgrepignore, find_sibling_or_path_bin,
    media_probe_timeout_from_env, media_timeout_from_env, run_command_with_timeout,
};
use anyhow::{bail, Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;

pub const AUDIO_KIND_CLIP: &str = "audio:clip";

#[derive(Debug, Clone)]
pub struct PreparedAudioWindow {
    pub start_sec: u32,
    pub end_sec: u32,
    pub base64_wav: String,
}

#[derive(Debug, Clone)]
pub enum AudioPrepareOutcome {
    Ready {
        windows: Vec<PreparedAudioWindow>,
        /// Total source duration in seconds when truncated by `[audio].max_audio_seconds` (`Some(0)` if unknown).
        truncated_total_seconds: Option<u32>,
    },
    SkippedMissingFfmpeg,
    SkippedEmpty,
}

pub fn is_audio_kind(kind: Option<&str>) -> bool {
    matches!(kind, Some(AUDIO_KIND_CLIP))
}

/// Detects the `ffmpeg` binary (allowing `SMGREP_FFMPEG_BIN` override; empty disables audio transcoding).
pub fn detect_ffmpeg_bin() -> Option<String> {
    detect_bin_with_env("SMGREP_FFMPEG_BIN", "ffmpeg", "ffmpeg.exe")
}

/// Discovers audio files matching `[audio].extensions` while respecting `.gitignore` and `.smgrepignore`.
pub fn discover_audio_files(workspace_root: &Path, cfg: &AudioConfig) -> Vec<(String, PathBuf)> {
    discover_files_by_extensions(workspace_root, cfg.enabled, &cfg.extensions)
}

/// Detects configured `[audio].extensions` that are blocked by `.smgrepignore`.
pub fn find_blocked_audio_extensions_in_smgrepignore(
    workspace_root: &Path,
    cfg: &AudioConfig,
) -> Vec<String> {
    find_blocked_extensions_in_smgrepignore(workspace_root, cfg.enabled, &cfg.extensions)
}

fn detect_audio_total_seconds(ffmpeg_bin: &str, audio_path: &Path) -> Option<f64> {
    let ffprobe_cmd = find_sibling_or_path_bin(ffmpeg_bin, "ffprobe", "ffprobe.exe")?;
    let mut cmd = Command::new(&ffprobe_cmd);
    cmd.args([
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
    ])
    .arg(audio_path);
    let out = run_command_with_timeout(&mut cmd, media_probe_timeout_from_env(), "ffprobe").ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|d| d.is_finite() && *d >= 0.0)
}

/// Computes PCM WAV duration in seconds from RIFF `fmt ` / `data` headers.
pub fn wav_duration_secs(bytes: &[u8]) -> f64 {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return 0.0;
    }
    let mut pos = 12usize;
    let mut byte_rate = 0u32;
    let mut data_bytes = 0u32;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]);
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(size as usize).min(bytes.len());
        if id == b"fmt " && payload_end - payload_start >= 12 {
            byte_rate = u32::from_le_bytes([
                bytes[payload_start + 8],
                bytes[payload_start + 9],
                bytes[payload_start + 10],
                bytes[payload_start + 11],
            ]);
        } else if id == b"data" {
            data_bytes = (payload_end - payload_start) as u32;
            if byte_rate > 0 {
                break;
            }
        }
        // RIFF subchunks are word-aligned (even offset).
        let padded = (size as usize).saturating_add((size as usize) & 1);
        pos = payload_start.saturating_add(padded);
    }
    if byte_rate > 0 && data_bytes > 0 {
        f64::from(data_bytes) / f64::from(byte_rate)
    } else {
        0.0
    }
}

/// Converts and slices `path` into fixed-size mono WAV windows using `ffmpeg` inside an RAII `TempDir`.
pub fn prepare_audio_file(path: &Path, cfg: &AudioConfig) -> Result<AudioPrepareOutcome> {
    let Some(ffmpeg) = detect_ffmpeg_bin() else {
        tracing::warn!(
            "Skipping audio '{}' because `ffmpeg` was not found; install ffmpeg to index audio files.",
            path.display()
        );
        return Ok(AudioPrepareOutcome::SkippedMissingFfmpeg);
    };

    let tmp_dir = TempDir::new().context("Failed to create temp directory for audio slicing")?;
    let seg_pattern = tmp_dir.path().join("seg_%05d.wav");
    let max_secs = cfg.max_audio_seconds.max(1);
    let win_secs = cfg.window_seconds.max(1);
    let sample_rate = cfg.sample_rate.clamp(8000, 48000);
    let known_total_secs = detect_audio_total_seconds(&ffmpeg, path);
    // Probe one second past `max_audio_seconds` when ffprobe is missing so truncation is still reported.
    let transcode_cap = if known_total_secs.is_some() {
        max_secs
    } else {
        max_secs.saturating_add(1)
    };

    let mut cmd = Command::new(&ffmpeg);
    cmd.args(["-v", "error", "-nostdin", "-y", "-i"])
        .arg(path)
        .args([
            "-t",
            &transcode_cap.to_string(),
            "-ar",
            &sample_rate.to_string(),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            "-f",
            "segment",
            "-segment_time",
            &win_secs.to_string(),
            "-reset_timestamps",
            "1",
        ])
        .arg(&seg_pattern);
    let output = run_command_with_timeout(&mut cmd, media_timeout_from_env(), &ffmpeg)
        .with_context(|| format!("Failed to invoke `{ffmpeg}` for {}", path.display()))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "`ffmpeg` exited with status {} on {}: {}",
            output.status,
            path.display(),
            stderr.trim()
        );
    }

    let mut seg_files: Vec<(usize, PathBuf)> = Vec::new();
    for entry in fs::read_dir(tmp_dir.path())? {
        let entry = entry?;
        let p = entry.path();
        if !p.is_file()
            || !p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        {
            continue;
        }
        let seg_idx = p
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.rsplit('_').next())
            .and_then(|digits| digits.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        if seg_idx != usize::MAX {
            seg_files.push((seg_idx, p));
        }
    }
    seg_files.sort_by_key(|(idx, _)| *idx);
    if seg_files.is_empty() {
        return Ok(AudioPrepareOutcome::SkippedEmpty);
    }

    let mut windows = Vec::with_capacity(seg_files.len());
    let mut cursor_sec = 0.0f64;
    let mut probed_over_limit = false;

    for (_, wav_path) in seg_files {
        let raw_wav = fs::read(&wav_path)?;
        let dur = wav_duration_secs(&raw_wav);
        if dur <= 0.05 {
            continue;
        }
        if cursor_sec >= f64::from(max_secs) - 0.05 {
            probed_over_limit = true;
            break;
        }
        let start_u32 = cursor_sec.round() as u32;
        let end_raw = (cursor_sec + dur).min(f64::from(max_secs));
        if cursor_sec + dur > f64::from(max_secs) + 0.25 {
            probed_over_limit = true;
        }
        let end_u32 = (end_raw.round() as u32).max(start_u32.saturating_add(1));
        windows.push(PreparedAudioWindow {
            start_sec: start_u32,
            end_sec: end_u32,
            base64_wav: encode_base64(&raw_wav),
        });
        cursor_sec += dur;
    }

    if windows.is_empty() {
        return Ok(AudioPrepareOutcome::SkippedEmpty);
    }

    let truncated_total_seconds = match known_total_secs {
        Some(total) if total > f64::from(max_secs) + 0.5 => Some(total.round() as u32),
        Some(_) => None,
        None if probed_over_limit => Some(0),
        None => None,
    };

    Ok(AudioPrepareOutcome::Ready {
        windows,
        truncated_total_seconds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_pcm_wav(sample_rate: u32, duration_secs: u32) -> Vec<u8> {
        let num_samples = sample_rate * duration_secs;
        let data_bytes = num_samples * 2;
        let byte_rate = sample_rate * 2;
        let riff_size = 36 + data_bytes;
        let mut out = Vec::with_capacity((44 + data_bytes) as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        out.resize(out.len() + data_bytes as usize, 0);
        out
    }

    #[test]
    fn wav_duration_reader_computes_exact_seconds() {
        let wav = build_minimal_pcm_wav(16000, 12);
        assert!((wav_duration_secs(&wav) - 12.0).abs() < 1e-6);
        assert_eq!(wav_duration_secs(b"not-wav"), 0.0);
    }

    #[test]
    fn blocked_audio_extensions_respect_negations() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join(".smgrepignore"), "*.wav\n*.mp3\n!*.mp3\n").unwrap();
        let cfg = AudioConfig {
            enabled: true,
            ..Default::default()
        };
        let blocked = find_blocked_audio_extensions_in_smgrepignore(dir.path(), &cfg);
        assert_eq!(blocked, vec!["wav"]);
    }
}
