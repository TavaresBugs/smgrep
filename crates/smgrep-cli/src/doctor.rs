//! Environment diagnostics (`smgrep doctor`) and binary shadow detection.

use crate::render::format_doctor_llama_state;
use anyhow::Result;
use smgrep_engine::audio::detect_ffmpeg_bin;
use smgrep_engine::daemon::{current_binary_fingerprint, is_daemon_binary_stale, DaemonClient};
use smgrep_engine::embedder::{
    check_llama_server_capabilities, file_sha256_hex, inspect_mmproj_status_for_model,
    resolve_llama_server_embed_bin, resolve_user_home_dir, MmprojCacheStatus, QWEN3_GGUF_SHA256,
};
use smgrep_engine::lsp::{detected_custom_lsp_servers, detected_native_lsp_servers};
use smgrep_engine::models::{
    DEFAULT_MODEL_ID, GEMMA2_CACHE_DIR, GEMMA2_Q8_0_FILENAME, GEMMA2_Q8_0_SHA256,
    GEMMA2_STAGING_CACHE_DIR, GEMMA2_TOKENIZER_SHA256, NEMOTRON_CACHE_DIR, NEMOTRON_Q6_K_FILENAME,
    NEMOTRON_Q6_K_SHA256, NEMOTRON_TOKENIZER_SHA256,
};
use smgrep_engine::repo_config::{detect_stacks, CONFIG_FILENAME, IGNORE_FILENAME};
use smgrep_engine::reranker::{
    is_qwen_reranker_disabled, is_rerank_env_enabled, qwen_reranker_sha256_ok,
    resolve_qwen_reranker_path, QWEN3_RERANKER_CACHE_DIR, QWEN3_RERANKER_FILENAME,
};
use smgrep_engine::trust::workspace_trust_status;
use smgrep_engine::visual::detect_pdftoppm_bin;
use std::path::{Path, PathBuf};

fn format_mmproj(status: &MmprojCacheStatus, opt_in_hint: &str) -> (&'static str, String) {
    match status {
        MmprojCacheStatus::Cached { sha_ok: true, .. } => (
            "cached",
            format!("cached (sha256 ok, opt-in {opt_in_hint})"),
        ),
        MmprojCacheStatus::Cached { sha_ok: false, .. } => {
            ("corrupted", "corrupted (sha256 mismatch)".to_string())
        }
        MmprojCacheStatus::Staged { sha_ok: true, .. } => (
            "staged",
            format!("staged (reused on demand when {opt_in_hint} is enabled)"),
        ),
        MmprojCacheStatus::Staged { sha_ok: false, .. } => (
            "corrupted",
            "staged corrupted (sha256 mismatch)".to_string(),
        ),
        MmprojCacheStatus::Missing => (
            "not_downloaded",
            format!("not downloaded (opt-in via {opt_in_hint})"),
        ),
    }
}

fn resolve_cached_sha(
    cache_root: &Path,
    primary_dir: &str,
    staging_dir: Option<&str>,
    file: &str,
    expected_sha: &str,
) -> (bool, bool) {
    let official = cache_root.join(primary_dir).join(file);
    let candidate = if official.is_file() {
        Some(official)
    } else {
        staging_dir
            .map(|s| cache_root.join(s).join(file))
            .filter(|p| p.is_file())
    };
    match candidate {
        Some(p) => {
            let ok = file_sha256_hex(&p)
                .map(|h| h == expected_sha)
                .unwrap_or(false);
            (true, ok)
        }
        None => (false, false),
    }
}

fn doctor_onnx_ep_label() -> &'static str {
    if cfg!(feature = "cuda") {
        "cuda (optional legacy FastEmbed presets; auto-fallback to CPU)"
    } else if cfg!(feature = "coreml") {
        "coreml (optional legacy FastEmbed presets)"
    } else if cfg!(feature = "directml") {
        "directml (optional legacy FastEmbed presets)"
    } else {
        "cpu (optional legacy FastEmbed presets)"
    }
}

fn doctor_missing_llama_server_label() -> String {
    format!(
        "not found in PATH / ~/.cache/smgrep/bin (required for default {DEFAULT_MODEL_ID} preset; CPU/GPU)"
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct QwenEmbStatus {
    #[cfg_attr(not(test), allow(dead_code))]
    gguf_present: bool,
    gguf_sha_ok: bool,
    tokenizer_present: bool,
    label: &'static str,
}

impl QwenEmbStatus {
    fn is_ready(&self) -> bool {
        self.gguf_sha_ok && self.tokenizer_present
    }
}

fn resolve_qwen_emb_status_with_sha(cache_root: &Path, expected_sha: &str) -> QwenEmbStatus {
    let (gguf_present, gguf_sha_ok) = resolve_cached_sha(
        cache_root,
        "qwen3_embedding_0.6b_gguf",
        None,
        "Qwen3-Embedding-0.6B-Q8_0.gguf",
        expected_sha,
    );
    let tokenizer_present = cache_root
        .join("qwen3_embedding_0.6b_gguf/tokenizer.json")
        .is_file();
    let label = if !gguf_present {
        "not cached (optional legacy preset)"
    } else if gguf_sha_ok {
        "present (sha256 ok, legacy preset)"
    } else {
        "corrupted (sha256 mismatch, legacy preset)"
    };
    QwenEmbStatus {
        gguf_present,
        gguf_sha_ok,
        tokenizer_present,
        label,
    }
}

fn resolve_qwen_emb_status(cache_root: &Path) -> QwenEmbStatus {
    resolve_qwen_emb_status_with_sha(cache_root, QWEN3_GGUF_SHA256)
}

pub(crate) async fn run_doctor(root_arg: &Path, runtime_dir: &Path, json: bool) -> Result<()> {
    let gpu = doctor_onnx_ep_label();
    let (daemon_state, daemon_version_mismatch) =
        match DaemonClient::discover_healthy_readonly(runtime_dir).await {
            Some((info, _)) => {
                let local_fp = current_binary_fingerprint();
                let mismatch = if info.version != env!("CARGO_PKG_VERSION") {
                    Some(info.version.clone())
                } else if is_daemon_binary_stale(&info, local_fp.as_deref()) {
                    Some(format!("{} (rebuilt binary on disk)", info.version))
                } else {
                    None
                };
                (
                    format!(
                        "running at {} (pid {}, v{})",
                        info.base_url(),
                        info.pid,
                        info.version
                    ),
                    mismatch,
                )
            }
            None => ("stopped (auto-start enabled)".to_string(), None),
        };
    let (llama_state, llama_pooling_mean, llama_flash_attn, llama_mmproj, llama_reranking) =
        match resolve_llama_server_embed_bin() {
            Ok(p) => {
                let caps = check_llama_server_capabilities(&p);
                (
                    format_doctor_llama_state(&p, caps),
                    caps.pooling_mean,
                    caps.flash_attn,
                    caps.mmproj,
                    caps.reranking,
                )
            }
            Err(_) => (
                doctor_missing_llama_server_label(),
                false,
                false,
                false,
                false,
            ),
        };
    let home_dir = resolve_user_home_dir().unwrap_or_else(|| PathBuf::from("."));
    let cache_root = home_dir.join(".cache/smgrep");

    let (gemma_gguf_present, gemma_gguf_sha_ok) = resolve_cached_sha(
        &cache_root,
        GEMMA2_CACHE_DIR,
        Some(GEMMA2_STAGING_CACHE_DIR),
        GEMMA2_Q8_0_FILENAME,
        GEMMA2_Q8_0_SHA256,
    );
    let (gemma_tok_present, gemma_tok_sha_ok) = resolve_cached_sha(
        &cache_root,
        GEMMA2_CACHE_DIR,
        Some(GEMMA2_STAGING_CACHE_DIR),
        "tokenizer.json",
        GEMMA2_TOKENIZER_SHA256,
    );
    let gemma_ok = gemma_gguf_sha_ok && gemma_tok_sha_ok;

    let (nemotron_gguf_present, nemotron_gguf_sha_ok) = resolve_cached_sha(
        &cache_root,
        NEMOTRON_CACHE_DIR,
        None,
        NEMOTRON_Q6_K_FILENAME,
        NEMOTRON_Q6_K_SHA256,
    );
    let (nemotron_tok_present, nemotron_tok_sha_ok) = resolve_cached_sha(
        &cache_root,
        NEMOTRON_CACHE_DIR,
        None,
        "tokenizer.json",
        NEMOTRON_TOKENIZER_SHA256,
    );
    let nemotron_ok = nemotron_gguf_sha_ok && nemotron_tok_sha_ok;

    let gemma_mmproj_status = inspect_mmproj_status_for_model("embeddinggemma-2-q8-768");
    let nemotron_mmproj_status = inspect_mmproj_status_for_model("nemotron-3.5-embed-q6-1024");
    let active_mmproj_status = inspect_mmproj_status_for_model(DEFAULT_MODEL_ID);
    let (gemma_mmproj_json, gemma_mmproj_label) =
        format_mmproj(&gemma_mmproj_status, "[visual]/[audio]");
    let (nemotron_mmproj_json, _) =
        format_mmproj(&nemotron_mmproj_status, "[visual].enabled = true");
    let (active_mmproj_json, _) = format_mmproj(&active_mmproj_status, "[visual]/[audio]");
    let pdftoppm_bin = detect_pdftoppm_bin();
    let ffmpeg_bin = detect_ffmpeg_bin();

    let qwen_status = resolve_qwen_emb_status(&cache_root);
    let qwen_gguf_sha_ok = qwen_status.gguf_sha_ok;
    let qwen_tok_ok = qwen_status.tokenizer_present;
    let qwen_rr_path = resolve_qwen_reranker_path();
    let qwen_rr_present = qwen_rr_path.is_some();
    let qwen_rr_sha_ok = qwen_rr_path.as_deref().is_some_and(qwen_reranker_sha256_ok);
    let qwen_rr_disabled = is_qwen_reranker_disabled();
    let qwen_rr_env_enabled = is_rerank_env_enabled();
    let qwen_rr_auto = false;

    let ws_canon = root_arg
        .canonicalize()
        .unwrap_or_else(|_| root_arg.to_path_buf());
    let active_binary = std::env::current_exe()
        .ok()
        .map(|p| p.display().to_string());
    let extra_bin_dirs = [home_dir.join(".cargo/bin"), home_dir.join(".local/bin")];
    let installed_binaries =
        detect_smgrep_binaries(std::env::var_os("PATH").as_deref(), &extra_bin_dirs);
    let duplicate_binaries: Vec<String> = if installed_binaries.len() > 1 {
        installed_binaries
    } else {
        Vec::new()
    };
    let lsp_servers = detected_native_lsp_servers(&ws_canon);
    let custom_lsp_servers = detected_custom_lsp_servers(&ws_canon);
    let stacks = detect_stacks(&ws_canon);
    let has_ignore = ws_canon.join(IGNORE_FILENAME).is_file();
    let has_config = ws_canon.join(CONFIG_FILENAME).is_file();
    let trust_st = workspace_trust_status(&ws_canon).ok();
    let workspace_trusted = trust_st.as_ref().is_some_and(|s| s.trusted);
    let legacy_ignores: Vec<&str> = [".ckignore", ".osgrepignore"]
        .into_iter()
        .filter(|f| ws_canon.join(f).is_file())
        .collect();
    if json {
        let custom_lsp_json: std::collections::BTreeMap<_, _> = custom_lsp_servers
            .iter()
            .map(|(name, bin, exts)| {
                (
                    name.clone(),
                    serde_json::json!({ "binary": bin, "extensions": exts }),
                )
            })
            .collect();
        let payload = serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "binaryPath": active_binary,
            "duplicateBinaries": duplicate_binaries,
            "daemonVersionMismatch": daemon_version_mismatch,
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "defaultModel": DEFAULT_MODEL_ID,
            "onnxEp": gpu,
            "llamaServer": llama_state,
            "llamaPoolingMean": llama_pooling_mean,
            "llamaFlashAttn": llama_flash_attn,
            "llamaMmproj": llama_mmproj,
            "llamaReranking": llama_reranking,
            "daemon": daemon_state,
            "models": {
                "embeddinggemma2Q8768": gemma_ok,
                "embeddinggemma2Sha256Ok": gemma_gguf_sha_ok,
                "embeddinggemma2TokenizerSha256Ok": gemma_tok_sha_ok,
                "embeddinggemma2Mmproj": gemma_mmproj_json,
                "mmproj": active_mmproj_json,
                "nemotron35EmbedQ61024": nemotron_ok,
                "nemotronSha256Ok": nemotron_gguf_sha_ok,
                "nemotronTokenizerSha256Ok": nemotron_tok_sha_ok,
                "nemotronMmproj": nemotron_mmproj_json,
                "qwen3Emb06bGguf": qwen_status.is_ready(),
                "qwen3Emb06bSha256Ok": qwen_gguf_sha_ok,
                "qwen3Reranker06bGguf": qwen_rr_present,
                "qwen3RerankerSha256Ok": qwen_rr_sha_ok,
                "qwen3RerankerAutoEnabled": qwen_rr_auto
            },
            "pdftoppm": pdftoppm_bin,
            "ffmpeg": ffmpeg_bin,
            "lspServers": lsp_servers.iter().map(|(k, v)| (k.clone(), v.clone())).collect::<std::collections::BTreeMap<_, _>>(),
            "customLspServers": custom_lsp_json,
            "workspace": {
                "root": ws_canon,
                "stacks": stacks,
                "hasSmgrepIgnore": has_ignore,
                "hasSmgrepToml": has_config,
                "trusted": workspace_trusted,
                "legacyIgnores": legacy_ignores
            }
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!("smgrep doctor v{}", env!("CARGO_PKG_VERSION"));
    if let Some(ref exe) = active_binary {
        println!("  {:<15} {exe}", "binary:");
    }
    println!(
        "  {:<15} {}/{}",
        "os/arch:",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("  {:<15} {DEFAULT_MODEL_ID}", "default model:");
    println!("  {:<15} {gpu}", "onnx ep:");
    println!("  {:<15} {llama_state}", "llama-server:");
    println!("  {:<15} {daemon_state}", "daemon:");
    println!("  models (~/.cache/smgrep):");
    let sha_label = |present: bool, sha_ok: bool| -> &'static str {
        if !present {
            "missing (auto-downloaded on first index)"
        } else if sha_ok {
            "present (sha256 ok)"
        } else {
            "corrupted (sha256 mismatch)"
        }
    };
    println!(
        "    {:<28} {} (tokenizer.json: {})",
        "embeddinggemma-2-q8-768:",
        sha_label(gemma_gguf_present, gemma_gguf_sha_ok),
        sha_label(gemma_tok_present, gemma_tok_sha_ok)
    );
    println!(
        "    {:<28} {gemma_mmproj_label}",
        "embeddinggemma-2-mmproj:"
    );
    println!(
        "    {:<28} {}",
        "pdftoppm (PDF visual):",
        match &pdftoppm_bin {
            Some(bin) => format!("ok ({bin})"),
            None => "missing (optional; install poppler-utils for PDF visual search)".to_string(),
        }
    );
    println!(
        "    {:<28} {}",
        "ffmpeg (audio opt-in):",
        match &ffmpeg_bin {
            Some(bin) => format!("ok ({bin})"),
            None => "missing (optional; install ffmpeg for [audio] indexing)".to_string(),
        }
    );
    println!(
        "    {:<28} {} (legacy GPU preset)",
        "nemotron-3.5-embed-q6-1024:",
        if nemotron_ok {
            "present (sha256 ok)"
        } else if nemotron_gguf_present || nemotron_tok_present {
            "incomplete/corrupted"
        } else {
            "not cached"
        }
    );
    println!(
        "    {:<28} {} (tokenizer.json: {})",
        "qwen3-emb-0.6b-gguf:",
        qwen_status.label,
        if qwen_tok_ok { "present" } else { "not cached" }
    );
    println!(
        "    {:<28} {}",
        "qwen3-reranker-0.6b-q8_0:",
        if qwen_rr_present {
            let sha = if qwen_rr_sha_ok {
                "sha256 ok"
            } else {
                "sha256 mismatch"
            };
            let mode = if qwen_rr_disabled {
                "opt-in disabled via SMGREP_NO_RERANK"
            } else if qwen_rr_env_enabled {
                "opt-in enabled via env (SMGREP_RERANK/SMGREP_FUNNEL_RERANK), Apache-2.0, ~+1.35 GiB VRAM"
            } else {
                "opt-in (default off; optional, no consistent gain over EmbeddingGemma-2 + V1; use --rerank or SMGREP_RERANK=1), Apache-2.0, ~+1.35 GiB VRAM"
            };
            format!("present ({sha}, {mode})")
        } else {
            format!(
                "not cached (optional Apache-2.0 reranker; place in ~/.cache/smgrep/{QWEN3_RERANKER_CACHE_DIR}/{QWEN3_RERANKER_FILENAME})"
            )
        }
    );
    println!("  lsp servers:");
    for (lang, bin) in &lsp_servers {
        println!("    {lang:<8} {bin}");
    }
    if !custom_lsp_servers.is_empty() {
        println!("  custom lsp (.smgrep.toml):");
        for (name, bin, exts) in &custom_lsp_servers {
            println!("    {name:<8} {bin} [{}]", exts.join(", "));
        }
    }
    println!(
        "  {:<15} stacks=[{}] .smgrepignore={} .smgrep.toml={} trusted={}",
        "workspace:",
        stacks.join(", "),
        has_ignore,
        has_config,
        workspace_trusted
    );
    if !legacy_ignores.is_empty() {
        println!(
            "  {:<15} legacy ignore file(s) detected ({}); prefer .smgrepignore",
            "warning:",
            legacy_ignores.join(", ")
        );
    }
    if !duplicate_binaries.is_empty() {
        println!(
            "  {:<15} multiple distinct `smgrep` binaries found ({}); remove older copies, run `smgrep daemon stop`, and restart your MCP client",
            "warning:",
            duplicate_binaries.join(", ")
        );
    }
    if let Some(ref daemon_ver) = daemon_version_mismatch {
        println!(
            "  {:<15} running daemon v{daemon_ver} differs from CLI v{}; run `smgrep daemon stop` and restart your MCP client",
            "warning:",
            env!("CARGO_PKG_VERSION")
        );
    }
    Ok(())
}

pub(crate) fn detect_smgrep_binaries(
    path_env: Option<&std::ffi::OsStr>,
    extra_dirs: &[PathBuf],
) -> Vec<String> {
    let bin_name = if cfg!(windows) {
        "smgrep.exe"
    } else {
        "smgrep"
    };
    let mut dirs: Vec<PathBuf> = path_env
        .map(|raw| std::env::split_paths(raw).collect())
        .unwrap_or_default();
    for extra in extra_dirs {
        if !dirs.iter().any(|d| d == extra) {
            dirs.push(extra.clone());
        }
    }

    let mut seen_canon: Vec<PathBuf> = Vec::new();
    let mut distinct: Vec<String> = Vec::new();
    for dir in dirs {
        let cand = dir.join(bin_name);
        if !cand.is_file() {
            continue;
        }
        let canon = cand.canonicalize().unwrap_or_else(|_| cand.clone());
        if seen_canon.iter().any(|p| p == &canon) {
            continue;
        }
        seen_canon.push(canon);
        distinct.push(cand.display().to_string());
    }
    distinct
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_smgrep_binaries_ignores_symlinks_and_flags_distinct_copies() {
        let base = std::env::temp_dir().join(format!("smgrep-cli-bin-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let bin_a_dir = base.join("cargo_bin");
        let bin_b_dir = base.join("local_bin");
        let bin_c_dir = base.join("old_bin");
        std::fs::create_dir_all(&bin_a_dir).unwrap();
        std::fs::create_dir_all(&bin_b_dir).unwrap();
        std::fs::create_dir_all(&bin_c_dir).unwrap();

        let bin_name = if cfg!(windows) {
            "smgrep.exe"
        } else {
            "smgrep"
        };
        let bin_a = bin_a_dir.join(bin_name);
        std::fs::write(&bin_a, b"v2").unwrap();

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&bin_a, bin_b_dir.join(bin_name)).unwrap();
            let path_joined = std::env::join_paths([&bin_a_dir, &bin_b_dir]).unwrap();
            let single = detect_smgrep_binaries(Some(path_joined.as_os_str()), &[]);
            assert_eq!(single.len(), 1, "symlink should deduplicate: {single:?}");
        }

        let bin_c = bin_c_dir.join(bin_name);
        std::fs::write(&bin_c, b"v1").unwrap();
        let path_joined = std::env::join_paths([&bin_a_dir, &bin_c_dir]).unwrap();
        let dup = detect_smgrep_binaries(Some(path_joined.as_os_str()), &[]);
        assert_eq!(
            dup.len(),
            2,
            "distinct copies must both be reported: {dup:?}"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn p2_35_doctor_qwen_sha256_detects_corruption_and_labels_are_accurate() {
        let base = std::env::temp_dir().join(format!(
            "smgrep-cli-doctor-qwen-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        // Missing file
        let missing = resolve_qwen_emb_status(&base);
        assert!(!missing.gguf_present);
        assert!(!missing.gguf_sha_ok);
        assert!(!missing.is_ready());
        assert_eq!(missing.label, "not cached (optional legacy preset)");

        // Corrupted file (wrong sha256)
        let qwen_dir = base.join("qwen3_embedding_0.6b_gguf");
        std::fs::create_dir_all(&qwen_dir).unwrap();
        let gguf_path = qwen_dir.join("Qwen3-Embedding-0.6B-Q8_0.gguf");
        std::fs::write(&gguf_path, b"corrupted-bytes").unwrap();
        std::fs::write(qwen_dir.join("tokenizer.json"), b"{}").unwrap();

        let corrupted = resolve_qwen_emb_status(&base);
        assert!(corrupted.gguf_present);
        assert!(!corrupted.gguf_sha_ok);
        assert!(!corrupted.is_ready());
        assert_eq!(
            corrupted.label,
            "corrupted (sha256 mismatch, legacy preset)"
        );

        // Valid file matching expected sha256
        let valid_sha = file_sha256_hex(&gguf_path).unwrap();
        let valid = resolve_qwen_emb_status_with_sha(&base, &valid_sha);
        assert!(valid.gguf_present);
        assert!(valid.gguf_sha_ok);
        assert!(valid.tokenizer_present);
        assert!(valid.is_ready());
        assert_eq!(valid.label, "present (sha256 ok, legacy preset)");

        // Accurate ONNX EP and missing llama-server labels
        let onnx_label = doctor_onnx_ep_label();
        assert!(
            onnx_label.contains("optional legacy FastEmbed presets"),
            "unexpected ONNX EP label: {onnx_label}"
        );
        let missing_llama = doctor_missing_llama_server_label();
        assert!(
            missing_llama.contains("preset; CPU/GPU)"),
            "unexpected missing llama-server label: {missing_llama}"
        );
        assert!(
            !missing_llama.contains("GPU preset)"),
            "stale GPU-only label still present: {missing_llama}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
