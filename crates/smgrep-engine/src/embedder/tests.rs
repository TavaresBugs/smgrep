use super::llama_server::*;
use super::*;
use crate::models::{llama_gguf_config, resolve_model_spec};
use serde_json::json;
use std::path::{Path, PathBuf};

#[test]
fn llama_server_args_match_validated_flags() {
    let args = llama_server_embed_args(Path::new("models/Qwen3-Embedding-0.6B-Q8_0.gguf"), 8099);
    assert!(args.windows(2).any(|w| w == ["--pooling", "last"]));
    assert!(args.contains(&"--embedding".to_string()));
    assert!(args.windows(2).any(|w| w == ["-ngl", "99"]));
    assert!(args.windows(2).any(|w| w == ["-c", "2048"]));
    assert!(args.windows(2).any(|w| w == ["-b", "2048"]));
    assert!(args.windows(2).any(|w| w == ["-ub", "512"]));
    assert!(args.windows(2).any(|w| w == ["--parallel", "1"]));
    assert!(args.windows(2).any(|w| w == ["--port", "8099"]));
}

#[test]
fn ubatch_packing_sorts_by_length_and_respects_budget() {
    let lengths = vec![480, 120, 490, 60, 450, 90, 470];
    let batches = pack_ubatch_indices(&lengths, 16, 1800);
    let mut seen = Vec::new();
    for b in &batches {
        let sum: usize = b.iter().map(|&i| lengths[i]).sum();
        assert!(sum <= 1800, "batch exceeded token budget: {sum}");
        assert!(b.len() <= 16);
        seen.extend(b.iter().copied());
    }
    seen.sort_unstable();
    assert_eq!(seen, vec![0, 1, 2, 3, 4, 5, 6]);
    // First item in first batch must be the shortest (60 -> idx 3)
    assert_eq!(batches[0][0], 3);
}

#[test]
fn parses_openai_embeddings_payload_and_normalizes_l2() {
    let payload = json!({
        "data": [
            { "index": 1, "embedding": [3.0, 4.0, 0.0, 0.0] },
            { "index": 0, "embedding": [0.0, 5.0, 0.0, 0.0] }
        ]
    });
    let vecs = parse_embeddings_json(&payload, 4, 2).unwrap();
    assert_eq!(vecs.len(), 2);
    assert!((vecs[0][1] - 1.0).abs() < 1e-5);
    assert!((vecs[1][0] - 0.6).abs() < 1e-5);
    assert!((vecs[1][1] - 0.8).abs() < 1e-5);
}

#[test]
fn utf8_prefixed_clip_preserves_char_boundaries_for_accents_and_emojis() {
    let base_ascii = "passage: ".len(); // 9 bytes
    let pad_len = 2560 - base_ascii - 1; // 2560 = 512 * 5 max_scan_bytes
    let s_accent = format!("passage: {}ação🚀🔥", "a".repeat(pad_len));
    let end_accent = floor_char_boundary_utf8(&s_accent, 2560);
    assert!(end_accent <= 2560);
    assert!(s_accent.is_char_boundary(end_accent));
    assert!(std::str::from_utf8(&s_accent.as_bytes()[..end_accent]).is_ok());

    for offset in 0..=4 {
        let s_emoji = format!("{}🚀🧪", "x".repeat(2560usize.saturating_sub(offset)));
        let end_emoji = floor_char_boundary_utf8(&s_emoji, 2560);
        assert!(end_emoji <= 2560);
        assert!(s_emoji.is_char_boundary(end_emoji));
        assert!(std::str::from_utf8(&s_emoji.as_bytes()[..end_emoji]).is_ok());
    }
}

#[test]
fn resolve_user_home_dir_falls_back_to_userprofile_and_checks_mmproj_capability() {
    static ENV_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    let _guard = ENV_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();

    let prev_home = std::env::var_os("HOME");
    let prev_profile = std::env::var_os("USERPROFILE");

    std::env::set_var("HOME", "");
    std::env::set_var("USERPROFILE", "C:\\Users\\demo");
    assert_eq!(
        resolve_user_home_dir(),
        Some(PathBuf::from("C:\\Users\\demo"))
    );
    assert_eq!(
        smgrep_cache_root(),
        Some(
            PathBuf::from("C:\\Users\\demo")
                .join(".cache")
                .join("smgrep")
        )
    );

    match prev_home {
        Some(v) => std::env::set_var("HOME", v),
        None => std::env::remove_var("HOME"),
    }
    match prev_profile {
        Some(v) => std::env::set_var("USERPROFILE", v),
        None => std::env::remove_var("USERPROFILE"),
    }

    let caps_full = parse_llama_server_capabilities(
        "  --pooling mean|last\n  -fa, --flash-attn\n  -mm, --mmproj FNAME",
    );
    assert_eq!(
        caps_full,
        LlamaServerCapabilities {
            pooling_mean: true,
            flash_attn: true,
            mmproj: true,
        }
    );

    let caps_old = parse_llama_server_capabilities("  --pooling mean\n  -fa, --flash-attn\n");
    assert!(caps_old.pooling_mean && caps_old.flash_attn);
    assert!(!caps_old.mmproj);
}

#[test]
fn embeddinggemma2_presets_and_multimodal_payload_respect_no_text_prefix() {
    let s768 = resolve_model_spec("embeddinggemma-2-q8-768").unwrap();
    let s512 = resolve_model_spec("embeddinggemma-2-q8-512").unwrap();
    let s256 = resolve_model_spec("embeddinggemma-2-q8-256").unwrap();
    assert_eq!(
        (s768.dimensions, s512.dimensions, s256.dimensions),
        (768, 512, 256)
    );
    assert_eq!(s768.query_prefix, "task: code retrieval | query: ");
    assert_eq!(s768.doc_prefix, "title: none | text: ");

    let cfg = llama_gguf_config("embeddinggemma-2-q8-768").unwrap();
    let args = llama_server_embed_args_for(Path::new("gemma2.gguf"), 8100, &cfg, None);
    assert!(args.windows(2).any(|w| w == ["--pooling", "mean"]));
    assert!(args.windows(2).any(|w| w == ["-fa", "on"]));
    assert!(args.windows(2).any(|w| w == ["-c", "8192"]));
    assert!(args.windows(2).any(|w| w == ["-ub", "2048"]));

    let img_only = multimodal_embedding_input(None, Some("data:image/png;base64,AAA"));
    let arr = img_only[0]["content"].as_array().unwrap();
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0]["type"], "image_url");

    let img_and_text =
        multimodal_embedding_input(Some("passage: "), Some("data:image/png;base64,AAA"));
    assert_eq!(img_and_text[0]["content"].as_array().unwrap().len(), 2);

    let audio = multimodal_audio_input("AAAA");
    let audio_arr = audio[0]["content"].as_array().unwrap();
    assert_eq!(audio_arr.len(), 1);
    assert_eq!(audio_arr[0]["type"], "input_audio");
    assert_eq!(audio_arr[0]["input_audio"]["format"], "wav");
}
