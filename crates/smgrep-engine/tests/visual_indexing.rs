use anyhow::Result;
use image::{ImageBuffer, ImageFormat, Rgba};
use smgrep_core::{format_visual_hit_header, SearchMode, SearchOptions};
use smgrep_engine::embedder::{Embedder, MockEmbedder, VisualEmbedRequest};
use smgrep_engine::search::hybrid_search;
use smgrep_engine::store::{index_status, index_workspace, IndexOptions};
use std::fs;
use std::path::Path;
use tempfile::TempDir;

static ENV_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();

fn write_png(path: &Path, w: u32, h: u32) {
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_pixel(w, h, Rgba([40, 110, 220, 255]));
    img.save_with_format(path, ImageFormat::Png).unwrap();
}

#[test]
fn visual_indexing_preserves_1024d_code_index_filters_icons_and_formats_hits() {
    let _guard = ENV_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();

    let dir = TempDir::new().unwrap();
    let root = dir.path();

    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("assets")).unwrap();
    fs::create_dir_all(root.join("docs")).unwrap();

    fs::write(
        root.join("src/auth.rs"),
        "pub fn verify_jwt_session(token: &str) -> bool {\n    !token.is_empty()\n}\n",
    )
    .unwrap();
    write_png(&root.join("assets/diagram.png"), 1600, 800);
    write_png(&root.join("assets/favicon.png"), 48, 48);
    fs::write(root.join("docs/manual.pdf"), b"%PDF-1.4\n%synthetic\n").unwrap();

    let mut embedder = MockEmbedder::new("nemotron-3.5-embed-q6-1024", 1024);

    // 1. Text-only baseline index (`[visual]` disabled by default)
    let r1 = index_workspace(root, &mut embedder, &IndexOptions::default()).unwrap();
    assert_eq!(r1.dimensions, 1024);
    assert_eq!(r1.files_indexed, 1);
    let baseline_chunks = r1.total_chunks;

    // 2. Enable `[visual]` in `.smgrep.toml`, simulate missing `pdftoppm` -> PNG indexed, icon & PDF safely skipped
    fs::write(
        root.join(".smgrep.toml"),
        "[visual]\nenabled = true\nmin_width = 128\nmin_height = 128\nmax_edge = 1120\n",
    )
    .unwrap();
    let prev_pdftoppm = std::env::var_os("SMGREP_PDFTOPPM_BIN");
    std::env::set_var("SMGREP_PDFTOPPM_BIN", "");

    let r2 = index_workspace(root, &mut embedder, &IndexOptions::default()).unwrap();
    match prev_pdftoppm {
        Some(v) => std::env::set_var("SMGREP_PDFTOPPM_BIN", v),
        None => std::env::remove_var("SMGREP_PDFTOPPM_BIN"),
    }

    assert!(r2
        .warnings
        .iter()
        .any(|w| w.contains("pdftoppm") && w.contains("docs/manual.pdf")));
    assert_eq!(r2.files_indexed, 1, "only assets/diagram.png should index");
    assert_eq!(
        r2.total_chunks,
        baseline_chunks + 1,
        "text chunks stay intact while visual chunk is added"
    );
    let st = index_status(root).unwrap();
    assert_eq!(st.model, "nemotron-3.5-embed-q6-1024");
    assert_eq!(st.dimensions, 1024);

    // 3. Search hits include diagram.png without binary snippet, excluding small favicon.png
    let opts = SearchOptions {
        limit: 8,
        mode: SearchMode::Sem,
        snippet_lines: Some(5),
        content: true,
        ..Default::default()
    };
    let hits = hybrid_search(
        root,
        "assets diagram png 1120 560",
        &opts,
        &mut embedder,
        None,
    )
    .unwrap();

    let diag_hit = hits
        .iter()
        .find(|h| h.path == "assets/diagram.png")
        .expect("diagram.png should appear in hits");
    assert_eq!(diag_hit.kind.as_deref(), Some("visual:image"));
    assert_eq!(diag_hit.signature.as_deref(), Some("1120x560"));
    assert!(
        diag_hit.snippet.is_none(),
        "visual hits must never emit text snippets"
    );
    assert!(
        diag_hit.content.is_none(),
        "visual hits must never emit binary content"
    );
    assert!(
        hits.iter().all(|h| h.path != "assets/favicon.png"),
        "48x48 icon must be excluded"
    );

    let header = format_visual_hit_header(
        &diag_hit.path,
        diag_hit.start_line,
        diag_hit.symbol.as_deref(),
        diag_hit.signature.as_deref(),
        diag_hit.kind.as_deref(),
        diag_hit.score,
        diag_hit.match_pct,
    )
    .expect("visual hit formats via shared visual formatter");
    assert!(header.starts_with("./assets/diagram.png [visual 1120x560] ("));

    // 4. Disabling `[visual]` prunes visual chunks incrementally while preserving code index
    fs::write(root.join(".smgrep.toml"), "[visual]\nenabled = false\n").unwrap();
    let r3 = index_workspace(root, &mut embedder, &IndexOptions::default()).unwrap();
    assert_eq!(r3.files_removed, 1);
    assert_eq!(r3.total_chunks, baseline_chunks);
}

struct NonVisualEmbedder(MockEmbedder);

impl Embedder for NonVisualEmbedder {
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
}

struct FailingVisualEmbedder(MockEmbedder);

impl Embedder for FailingVisualEmbedder {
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

    fn embed_visual_items(&mut self, _items: &[VisualEmbedRequest]) -> Result<Vec<Vec<f32>>> {
        anyhow::bail!("simulated mmproj offline failure")
    }
}

#[test]
fn corrupted_visual_files_non_visual_model_and_mmproj_failure_preserve_code_and_emit_warnings() {
    let _guard = ENV_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap();

    let dir = TempDir::new().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("assets")).unwrap();
    fs::write(
        root.join("src/lib.rs"),
        "pub fn reliable_code_chunk() -> usize { 42 }\n",
    )
    .unwrap();
    write_png(&root.join("assets/good.png"), 256, 256);
    fs::write(root.join("assets/corrupt.png"), b"not-a-real-png-header").unwrap();
    fs::write(root.join(".smgrepignore"), "*.webp\n").unwrap();
    fs::write(root.join(".smgrep.toml"), "[visual]\nenabled = true\n").unwrap();

    // 1. Valid code + valid PNG + corrupted PNG: corrupt PNG skips with warning, good files succeed
    let mut good_emb = MockEmbedder::new("nemotron-3.5-embed-q6-1024", 1024);
    let rep1 = index_workspace(root, &mut good_emb, &IndexOptions::default()).unwrap();
    assert_eq!(rep1.files_indexed, 2, "src/lib.rs + assets/good.png");
    assert!(rep1
        .warnings
        .iter()
        .any(|w| w.contains("assets/corrupt.png")));
    assert!(rep1
        .warnings
        .iter()
        .any(|w| w.contains(".smgrepignore") && w.contains("*.webp")));

    // 2. Embedder without visual support (`supports_visual() == false`, e.g. mxbai-xsmall)
    let dir2 = TempDir::new().unwrap();
    let root2 = dir2.path();
    fs::create_dir_all(root2.join("src")).unwrap();
    fs::create_dir_all(root2.join("assets")).unwrap();
    fs::write(
        root2.join("src/lib.rs"),
        "pub fn cpu_only() -> bool { true }\n",
    )
    .unwrap();
    write_png(&root2.join("assets/pic.png"), 256, 256);
    fs::write(root2.join(".smgrep.toml"), "[visual]\nenabled = true\n").unwrap();

    let mut cpu_emb = NonVisualEmbedder(MockEmbedder::new("mxbai-xsmall", 384));
    let rep2 = index_workspace(root2, &mut cpu_emb, &IndexOptions::default()).unwrap();
    assert_eq!(rep2.files_indexed, 1, "code file still indexed");
    assert!(rep2
        .warnings
        .iter()
        .any(|w| w.contains("mxbai-xsmall") && w.contains("does not support multimodal visual")));

    // 3. Failing mmproj / embed_visual_items preserves freshly indexed code chunks cleanly
    let dir3 = TempDir::new().unwrap();
    let root3 = dir3.path();
    fs::create_dir_all(root3.join("src")).unwrap();
    fs::create_dir_all(root3.join("assets")).unwrap();
    fs::write(
        root3.join("src/lib.rs"),
        "pub fn offline_guard() -> i32 { 7 }\n",
    )
    .unwrap();
    write_png(&root3.join("assets/pic.png"), 256, 256);
    fs::write(root3.join(".smgrep.toml"), "[visual]\nenabled = true\n").unwrap();

    let mut failing_emb =
        FailingVisualEmbedder(MockEmbedder::new("nemotron-3.5-embed-q6-1024", 1024));
    let rep3 = index_workspace(root3, &mut failing_emb, &IndexOptions::default()).unwrap();
    assert_eq!(
        rep3.files_indexed, 1,
        "code file preserved even when mmproj fails"
    );
    assert_eq!(rep3.total_chunks, 1);
    assert!(rep3
        .warnings
        .iter()
        .any(|w| w.contains("simulated mmproj offline failure")));
}
