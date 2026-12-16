use image::{ImageBuffer, ImageFormat, Rgba};
use smgrep_core::{format_visual_hit_header, SearchMode, SearchOptions};
use smgrep_engine::embedder::MockEmbedder;
use smgrep_engine::search::hybrid_search;
use smgrep_engine::store::{index_status, index_workspace, IndexOptions};
use std::fs;
use std::path::Path;
use tempfile::TempDir;

fn write_png(path: &Path, w: u32, h: u32) {
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_pixel(w, h, Rgba([40, 110, 220, 255]));
    img.save_with_format(path, ImageFormat::Png).unwrap();
}

#[test]
fn visual_indexing_preserves_1024d_code_index_filters_icons_and_formats_hits() {
    static ENV_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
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
