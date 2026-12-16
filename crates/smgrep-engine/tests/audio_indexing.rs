use anyhow::Result;
use smgrep_core::{format_visual_hit_header, SearchMode, SearchOptions};
use smgrep_engine::audio::detect_ffmpeg_bin;
use smgrep_engine::embedder::{AudioEmbedRequest, Embedder, MockEmbedder};
use smgrep_engine::search::hybrid_search;
use smgrep_engine::store::{index_status, index_workspace, IndexOptions};
use std::fs;
use std::path::Path;
use tempfile::TempDir;

static ENV_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();

fn write_pcm_wav(path: &Path, sample_rate: u32, duration_secs: u32) {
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
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    out.resize(out.len() + data_bytes as usize, 0);
    fs::write(path, out).unwrap();
}

struct NonAudioEmbedder(MockEmbedder);

impl Embedder for NonAudioEmbedder {
    fn model_id(&self) -> &str {
        self.0.model_id()
    }

    fn dimensions(&self) -> usize {
        self.0.dimensions()
    }

    fn embed_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.0.embed_documents(texts)
    }

    fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        self.0.embed_query(query)
    }

    fn supports_visual(&self) -> bool {
        true
    }

    fn supports_audio(&self) -> bool {
        false
    }
}

struct FailingAudioEmbedder(MockEmbedder);

impl Embedder for FailingAudioEmbedder {
    fn model_id(&self) -> &str {
        self.0.model_id()
    }

    fn dimensions(&self) -> usize {
        self.0.dimensions()
    }

    fn embed_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.0.embed_documents(texts)
    }

    fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        self.0.embed_query(query)
    }

    fn supports_audio(&self) -> bool {
        true
    }

    fn embed_audio_items(&mut self, _items: &[AudioEmbedRequest]) -> Result<Vec<Vec<f32>>> {
        anyhow::bail!("simulated audio mmproj offline failure")
    }
}

#[test]
fn audio_indexing_guards_missing_ffmpeg_non_audio_model_and_mmproj_failure() {
    let _guard = ENV_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();

    // 1. Missing ffmpeg (`SMGREP_FFMPEG_BIN=""`) warns cleanly and keeps code indexed
    let dir1 = TempDir::new().unwrap();
    let r1_root = dir1.path();
    fs::create_dir_all(r1_root.join("src")).unwrap();
    fs::create_dir_all(r1_root.join("calls")).unwrap();
    fs::write(
        r1_root.join("src/auth.rs"),
        "pub fn verify_token() -> bool { true }\n",
    )
    .unwrap();
    write_pcm_wav(&r1_root.join("calls/standup.wav"), 16000, 6);
    fs::write(r1_root.join(".smgrepignore"), "*.mp3\n").unwrap();
    fs::write(
        r1_root.join(".smgrep.toml"),
        "[audio]\nenabled = true\nwindow_seconds = 5\nmax_audio_seconds = 10\n",
    )
    .unwrap();

    let prev_ffmpeg = std::env::var_os("SMGREP_FFMPEG_BIN");
    std::env::set_var("SMGREP_FFMPEG_BIN", "");
    let mut gemma = MockEmbedder::new("embeddinggemma-2-q8-768", 768);
    let rep1 = index_workspace(r1_root, &mut gemma, &IndexOptions::default()).unwrap();
    match prev_ffmpeg {
        Some(v) => std::env::set_var("SMGREP_FFMPEG_BIN", v),
        None => std::env::remove_var("SMGREP_FFMPEG_BIN"),
    }

    assert_eq!(
        rep1.files_indexed, 1,
        "code file indexed even without ffmpeg"
    );
    assert!(rep1
        .warnings
        .iter()
        .any(|w| w.contains("ffmpeg") && w.contains("calls/standup.wav")));
    assert!(rep1
        .warnings
        .iter()
        .any(|w| w.contains(".smgrepignore") && w.contains("*.mp3")));

    // 2. Non-audio model (`nemotron-3.5-embed-q6-1024`) emits actionable warning and preserves code
    let dir2 = TempDir::new().unwrap();
    let r2_root = dir2.path();
    fs::create_dir_all(r2_root.join("src")).unwrap();
    fs::create_dir_all(r2_root.join("calls")).unwrap();
    fs::write(
        r2_root.join("src/lib.rs"),
        "pub fn code_stays() -> usize { 1 }\n",
    )
    .unwrap();
    write_pcm_wav(&r2_root.join("calls/note.wav"), 16000, 5);
    fs::write(r2_root.join(".smgrep.toml"), "[audio]\nenabled = true\n").unwrap();

    let mut non_audio = NonAudioEmbedder(MockEmbedder::new("nemotron-3.5-embed-q6-1024", 1024));
    let rep2 = index_workspace(r2_root, &mut non_audio, &IndexOptions::default()).unwrap();
    assert_eq!(rep2.files_indexed, 1);
    assert!(rep2
        .warnings
        .iter()
        .any(|w| w.contains("does not support multimodal audio")));

    // 3. Failing audio mmproj call emits warning without dropping code index
    let dir3 = TempDir::new().unwrap();
    let r3_root = dir3.path();
    fs::create_dir_all(r3_root.join("src")).unwrap();
    fs::create_dir_all(r3_root.join("calls")).unwrap();
    fs::write(
        r3_root.join("src/lib.rs"),
        "pub fn safe_code() -> i32 { 9 }\n",
    )
    .unwrap();
    write_pcm_wav(&r3_root.join("calls/clip.wav"), 16000, 6);
    fs::write(r3_root.join(".smgrep.toml"), "[audio]\nenabled = true\n").unwrap();

    let mut failing = FailingAudioEmbedder(MockEmbedder::new("embeddinggemma-2-q8-768", 768));
    let rep3 = index_workspace(r3_root, &mut failing, &IndexOptions::default()).unwrap();
    if detect_ffmpeg_bin().is_some() {
        assert_eq!(rep3.files_indexed, 1);
        assert!(rep3
            .warnings
            .iter()
            .any(|w| w.contains("simulated audio mmproj offline failure")));
    } else {
        assert_eq!(rep3.files_indexed, 1);
    }
}

#[test]
fn audio_indexing_windows_truncation_corrupt_isolation_and_cleanup_with_ffmpeg() {
    let _guard = ENV_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();

    if detect_ffmpeg_bin().is_none() {
        return;
    }

    let dir = TempDir::new().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("calls")).unwrap();
    fs::write(root.join("src/engine.rs"), "pub fn run_engine() {}\n").unwrap();
    // 14s WAV with window_seconds=5 and max_audio_seconds=10 -> 2 windows (0..5, 5..10) + truncation warning
    write_pcm_wav(&root.join("calls/briefing.wav"), 16000, 14);
    fs::write(root.join("calls/corrupt.mp3"), b"not-a-valid-mp3-payload").unwrap();
    fs::write(
        root.join(".smgrep.toml"),
        "[audio]\nenabled = true\nextensions = [\"wav\", \"mp3\"]\nwindow_seconds = 5\nmax_audio_seconds = 10\nsample_rate = 16000\n",
    )
    .unwrap();

    let mut embedder = MockEmbedder::new("embeddinggemma-2-q8-768", 768);
    let r1 = index_workspace(root, &mut embedder, &IndexOptions::default()).unwrap();
    assert_eq!(r1.files_indexed, 2, "src/engine.rs + calls/briefing.wav");
    assert_eq!(
        r1.total_chunks, 3,
        "1 code chunk + 2 audio windows (0-5, 5-10)"
    );
    assert!(r1
        .warnings
        .iter()
        .any(|w| w.contains("calls/briefing.wav") && w.contains("truncated")));
    assert!(r1.warnings.iter().any(|w| w.contains("calls/corrupt.mp3")));

    // Incremental rerun skips unchanged audio cleanly without extra work
    let r_inc = index_workspace(root, &mut embedder, &IndexOptions::default()).unwrap();
    assert_eq!(r_inc.files_indexed, 0);
    assert_eq!(r_inc.files_skipped, 2);

    // Search returns clean formatted header with zero snippet/content
    let opts = SearchOptions {
        limit: 8,
        mode: SearchMode::Sem,
        snippet_lines: Some(5),
        content: true,
        ..Default::default()
    };
    let hits = hybrid_search(root, "calls briefing wav 0 5s", &opts, &mut embedder, None).unwrap();
    let audio_hit = hits
        .iter()
        .find(|h| h.path == "calls/briefing.wav")
        .expect("calls/briefing.wav should be returned");
    assert_eq!(audio_hit.kind.as_deref(), Some("audio:clip"));
    assert!(audio_hit.snippet.is_none());
    assert!(audio_hit.content.is_none());
    let formatted = format_visual_hit_header(
        &audio_hit.path,
        audio_hit.start_line,
        audio_hit.symbol.as_deref(),
        audio_hit.signature.as_deref(),
        audio_hit.kind.as_deref(),
        audio_hit.score,
        audio_hit.match_pct,
    )
    .unwrap();
    assert!(formatted.starts_with("./calls/briefing.wav [00:00-00:05, audio]"));

    // Toggle `[audio].enabled = false` cleans audio chunks and preserves code index
    fs::write(root.join(".smgrep.toml"), "[audio]\nenabled = false\n").unwrap();
    let r_off = index_workspace(root, &mut embedder, &IndexOptions::default()).unwrap();
    assert_eq!(r_off.files_removed, 1);
    assert_eq!(index_status(root).unwrap().indexed_chunks, 1);
}
