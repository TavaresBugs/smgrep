use super::llama_server::*;
use super::*;
use crate::models::{llama_gguf_config, resolve_model_spec};
use serde_json::json;
use std::path::{Path, PathBuf};

static ENV_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();

#[test]
fn llama_server_args_match_validated_flags() {
    let args = llama_server_embed_args(Path::new("models/embeddinggemma-2-Q8_0.gguf"), 8099);
    assert!(args.windows(2).any(|w| w == ["--pooling", "mean"]));
    assert!(args.windows(2).any(|w| w == ["-fa", "on"]));
    assert!(args.contains(&"--embedding".to_string()));
    assert!(args.windows(2).any(|w| w == ["-ngl", "99"]));
    assert!(args.windows(2).any(|w| w == ["-c", "8192"]));
    assert!(args.windows(2).any(|w| w == ["-b", "8192"]));
    assert!(args.windows(2).any(|w| w == ["-ub", "2048"]));
    assert!(args.windows(2).any(|w| w == ["--parallel", "4"]));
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

#[test]
fn p2_33_l2_normalize_rejects_short_nan_inf_zero_and_keeps_matryoshka_truncation() {
    // Rejects target_dim == 0
    assert!(l2_normalize(&[1.0, 2.0], 0).is_err());

    // Rejects short vector instead of silent zero-padding
    let short_err =
        l2_normalize(&[3.0, 4.0], 4).expect_err("short vector must fail instead of zero-padding");
    assert!(
        short_err
            .to_string()
            .contains("Embedding dimension mismatch: expected at least 4 dims, got 2"),
        "unexpected error: {short_err}"
    );

    // Rejects NaN and +/-inf
    assert!(l2_normalize(&[1.0, f32::NAN, 0.0], 3).is_err());
    assert!(l2_normalize(&[1.0, f32::INFINITY, 0.0], 3).is_err());
    assert!(l2_normalize(&[1.0, f32::NEG_INFINITY, 0.0], 3).is_err());

    // Rejects zero-norm vector
    assert!(l2_normalize(&[0.0, 0.0, 0.0], 3).is_err());

    // Preserves Matryoshka truncation when slice.len() > target_dim
    let trunc = l2_normalize(&[3.0, 4.0, 100.0, 200.0], 2).unwrap();
    assert_eq!(trunc.len(), 2);
    assert!((trunc[0] - 0.6).abs() < 1e-5);
    assert!((trunc[1] - 0.8).abs() < 1e-5);
}

#[test]
fn p2_33_parse_embeddings_json_rejects_non_numeric_entries() {
    let payload = json!({
        "data": [
            { "index": 0, "embedding": [3.0, "not-a-number", 0.0, 0.0] }
        ]
    });
    let err = parse_embeddings_json(&payload, 4, 1)
        .expect_err("non-numeric embedding entry must fail instead of coercing to 0.0");
    assert!(
        err.to_string().contains("non-numeric"),
        "unexpected error: {err}"
    );
}

#[test]
fn p2_33_resilient_embeddings_fails_fast_on_fatal_and_bisects_splittable() {
    let inputs: Vec<String> = (0..8).map(|i| format!("doc_{i}")).collect();

    // Fatal / 503 error must NOT retry/bisect (exactly 1 attempt).
    assert!(!is_splittable_embed_http_error(503, "service unavailable"));
    assert!(!is_splittable_embed_http_error(502, "bad gateway"));
    assert!(!is_splittable_embed_http_error(504, "gateway timeout"));
    assert!(!is_splittable_embed_http_error(500, "cuda out of memory"));
    assert!(is_splittable_embed_http_error(400, "bad request"));
    assert!(is_splittable_embed_http_error(413, "payload too large"));
    assert!(is_splittable_embed_http_error(
        500,
        "input exceeds n_batch ubatch tokens"
    ));

    let mut fatal_calls = 0usize;
    let fatal_res = request_embeddings_resilient_with(&inputs, &mut |_batch| {
        fatal_calls += 1;
        Err(EmbedBatchError::Fatal(anyhow::anyhow!("HTTP 503")))
    });
    assert!(fatal_res.is_err());
    assert_eq!(
        fatal_calls, 1,
        "fatal/503 error must fail in 1 call instead of 2N-1 retry storm"
    );

    // Splittable 400 error bisects cleanly until batch size <= 2 succeeds.
    let mut split_calls = 0usize;
    let split_res = request_embeddings_resilient_with(&inputs, &mut |batch| {
        split_calls += 1;
        if batch.len() > 2 {
            Err(EmbedBatchError::Splittable(anyhow::anyhow!(
                "HTTP 400: batch too large"
            )))
        } else {
            Ok(batch.iter().map(|_| vec![1.0_f32, 0.0]).collect())
        }
    })
    .unwrap();
    assert_eq!(split_res.len(), 8);
    assert!(split_calls > 1, "expected bisection on splittable error");
}

#[test]
fn resolve_embed_runtime_inputs_fails_fast_before_model_resolution() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let model_called = AtomicBool::new(false);
    let err = resolve_embed_runtime_inputs(
        || Err(anyhow::anyhow!("binary missing")),
        || {
            model_called.store(true, Ordering::SeqCst);
            Ok((PathBuf::from("model.gguf"), None))
        },
    )
    .expect_err("missing binary must fail fast");
    assert!(err.to_string().contains("binary missing"));
    assert!(
        !model_called.load(Ordering::SeqCst),
        "resolve_model must not be called when resolve_bin fails"
    );

    let seq = AtomicUsize::new(0);
    let bin_order = AtomicUsize::new(0);
    let model_order = AtomicUsize::new(0);
    let (bin, gguf, tok) = resolve_embed_runtime_inputs(
        || {
            bin_order.store(seq.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            Ok("/usr/bin/llama-server".to_string())
        },
        || {
            model_order.store(seq.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            Ok((PathBuf::from("m.gguf"), Some(PathBuf::from("tok.json"))))
        },
    )
    .unwrap();
    assert_eq!(bin, "/usr/bin/llama-server");
    assert_eq!(gguf, PathBuf::from("m.gguf"));
    assert_eq!(tok, Some(PathBuf::from("tok.json")));
    assert_eq!(bin_order.load(Ordering::SeqCst), 1);
    assert_eq!(model_order.load(Ordering::SeqCst), 2);
}

#[test]
fn llama_server_embedder_fails_fast_when_binary_missing_without_touching_cache() {
    const CHILD: &str = "SMGREP_TEST_MISSING_LLAMA_SERVER_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let spec = resolve_model_spec("embeddinggemma-2-q8-768").unwrap();
        let err = match LlamaServerEmbedder::new_with_mmproj(spec, None) {
            Ok(_) => panic!("expected missing llama-server error"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("`llama-server` binary not found"),
            "unexpected error: {err}"
        );
        return;
    }

    // An empty PATH in this process would hide python3/git from tests on other threads, so the
    // check runs in a child process with its own environment.
    let empty_home = tempfile::TempDir::new().unwrap();
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "embedder::tests::llama_server_embedder_fails_fast_when_binary_missing_without_touching_cache",
        ])
        .env(CHILD, "1")
        .env("PATH", "")
        .env("HOME", empty_home.path())
        .env("USERPROFILE", empty_home.path())
        .env_remove("SMGREP_LLAMA_SERVER")
        .env_remove("SMGREP_LLAMA_SERVER_BIN")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    // "1 passed" also catches a renamed test, where the child would match nothing and exit 0.
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "child test failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !empty_home.path().join(".cache").join("smgrep").exists(),
        "cache directory must not be created when llama-server binary is missing"
    );
}

#[test]
fn a_server_that_never_answers_is_reported_as_a_timeout() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let err = http_request_json(
        port,
        "POST",
        "/v1/embeddings",
        Some(&json!({"input": ["x"]})),
        std::time::Duration::from_millis(200),
    )
    .unwrap_err();
    assert!(is_timeout_error(&err));
    assert_eq!(
        err.to_string(),
        "llama-server did not answer POST /v1/embeddings within 0.2s"
    );
}

/// Four long texts do not fit in one server pass, so one busy slot starved the others until the
/// time limit: a project with many long chunks in a row failed to index.
#[test]
fn long_batches_are_sent_one_at_a_time() {
    let lengths = [1990, 100, 512, 513, 200, 1200];
    let batches = pack_ubatch_indices(&lengths, 2, 4096);
    assert_eq!(batches, vec![vec![1, 4], vec![2, 3], vec![5, 0]]);
    assert_eq!(concurrent_batch_count(&batches, &lengths, 4, 2048), 1);

    let short = [100, 200, 512, 512];
    let batches = pack_ubatch_indices(&short, 2, 4096);
    assert_eq!(concurrent_batch_count(&batches, &short, 4, 2048), 2);
    assert_eq!(concurrent_batch_count(&[], &[], 4, 2048), 0);
}
