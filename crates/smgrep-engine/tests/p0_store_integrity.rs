use anyhow::{bail, Result};
use smgrep_core::{SearchMode, SearchOptions};
use smgrep_engine::embedder::{Embedder, MockEmbedder};
use smgrep_engine::search::hybrid_search;
use smgrep_engine::store::{index_status, index_workspace, IndexManifest, IndexOptions};
use std::fs;
use tempfile::TempDir;

struct FailingEmbedder {
    model: String,
    dims: usize,
}

impl Embedder for FailingEmbedder {
    fn model_id(&self) -> &str {
        &self.model
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn embed_documents(&mut self, _texts: &[String]) -> Result<Vec<Vec<f32>>> {
        bail!("simulated embedder failure during rebuild")
    }

    fn embed_query(&mut self, _query: &str) -> Result<Vec<f32>> {
        bail!("simulated embedder failure during query")
    }
}

#[test]
fn p0_03_failed_force_rebuild_preserves_existing_index() {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("lib.rs"),
        "pub fn alpha_token_value() -> usize { 42 }\n",
    )
    .unwrap();

    let mut good = MockEmbedder::new("mock-v1", 64);
    let report = index_workspace(dir.path(), &mut good, &IndexOptions::default()).unwrap();
    assert!(report.total_chunks > 0);
    assert!(index_status(dir.path()).unwrap().ready);

    let mut bad = FailingEmbedder {
        model: "mock-v1".to_string(),
        dims: 64,
    };
    let err = index_workspace(
        dir.path(),
        &mut bad,
        &IndexOptions {
            force: true,
            switch_model: false,
        },
    )
    .expect_err("rebuild with failing embedder must fail");
    assert!(
        err.to_string().contains("simulated embedder failure"),
        "unexpected error: {err}"
    );

    let status = index_status(dir.path()).unwrap();
    assert!(
        status.ready && status.indexed_chunks == report.total_chunks,
        "existing index was wiped or corrupted after failed --force rebuild: {status:?}"
    );
    let hits = hybrid_search(
        dir.path(),
        "alpha_token_value",
        &SearchOptions {
            limit: 5,
            mode: SearchMode::Lex,
            ..Default::default()
        },
        &mut good,
        None,
    )
    .unwrap();
    assert!(
        hits.iter().any(|h| h.path == "lib.rs"),
        "existing searchable content disappeared after failed --force rebuild: {hits:?}"
    );
}

#[test]
fn p0_05_ineligible_file_transitions_purge_stale_chunks() {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("big.rs"),
        "pub fn stale_big_marker() -> usize { 1 }\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("empty.rs"),
        "pub fn stale_empty_marker() -> usize { 2 }\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("bin.rs"),
        "pub fn stale_bin_marker() -> usize { 3 }\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("badutf8.rs"),
        "pub fn stale_utf8_marker() -> usize { 4 }\n",
    )
    .unwrap();

    let mut emb = MockEmbedder::new("mock-v1", 64);
    let initial = index_workspace(dir.path(), &mut emb, &IndexOptions::default()).unwrap();
    assert_eq!(initial.total_files, 4);

    // Transition all 4 files to ineligible states while keeping their paths on disk.
    let huge = format!("// {}\n", "x".repeat(2 * 1024 * 1024 + 128));
    fs::write(dir.path().join("big.rs"), huge).unwrap();
    fs::write(dir.path().join("empty.rs"), "").unwrap();
    fs::write(dir.path().join("bin.rs"), b"abc\0def\0ghi").unwrap();
    fs::write(dir.path().join("badutf8.rs"), [0xffu8, 0xfe, 0xfd, b'\n']).unwrap();

    let updated = index_workspace(dir.path(), &mut emb, &IndexOptions::default()).unwrap();
    let manifest = IndexManifest::load(&dir.path().join(".smgrep"))
        .unwrap()
        .expect("manifest must exist");

    assert_eq!(
        manifest.files.len(),
        0,
        "stale ineligible files remained in manifest: {:?}",
        manifest.files.keys().collect::<Vec<_>>()
    );
    assert_eq!(
        updated.total_chunks, 0,
        "stale chunks remained: {updated:?}"
    );

    for marker in [
        "stale_big_marker",
        "stale_empty_marker",
        "stale_bin_marker",
        "stale_utf8_marker",
    ] {
        let hits = hybrid_search(
            dir.path(),
            marker,
            &SearchOptions {
                limit: 5,
                mode: SearchMode::Lex,
                ..Default::default()
            },
            &mut emb,
            None,
        )
        .unwrap();
        assert!(
            hits.is_empty(),
            "stale chunk for {marker} remained searchable: {hits:?}"
        );
    }
}
