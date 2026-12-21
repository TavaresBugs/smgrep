//! Integration tests for native Tree-sitter `smg.edit`, atomic `smg.patch`,
//! path/symbol autocorrect suggestions, and write security hardening.

mod common;

use common::{mock_model_pool, test_daemon_config};
use smgrep_core::{PatchOptions, SearchOptions};
use smgrep_engine::daemon::{start_daemon, DaemonClient, IndexRequest};
use smgrep_engine::lsp::LspBridgeConfig;
use smgrep_engine::patch::patch_file_with_hook;
use tempfile::TempDir;

#[tokio::test]
async fn patch_matching_reindex_and_autocorrect_suggestions() {
    let parent = TempDir::new().unwrap();
    let ws = parent.path().join("repo");
    std::fs::create_dir_all(ws.join("crates/core/src")).unwrap();
    std::fs::write(parent.path().join("secret.txt"), "OUTSIDE_SECRET").unwrap();

    let file_rel = "crates/core/src/read.rs";
    std::fs::write(
        ws.join(file_rel),
        "pub fn read_lines() -> usize {\n    let x = 1;\n    let y = 1;\n    x + y\n}\n",
    )
    .unwrap();

    let rt_dir = TempDir::new().unwrap();
    let running = start_daemon(test_daemon_config(rt_dir.path()), mock_model_pool())
        .await
        .unwrap();
    let client = DaemonClient::from_info(&running.info);

    client
        .index(&IndexRequest {
            root: ws.clone(),
            model: Some("embeddinggemma-2-q8-768".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();

    // Empty `oldText` -> explicit error
    let err_empty = client
        .patch(&ws, file_rel, "", "anything", PatchOptions::default())
        .await
        .unwrap_err();
    assert!(
        err_empty.to_string().contains("oldText"),
        "expected empty oldText error, got: {err_empty}"
    );

    // Ambiguous match (>1) without replaceAll -> lists matching line numbers
    let err_amb = client
        .patch(
            &ws,
            file_rel,
            "= 1;",
            "= 2;",
            PatchOptions { replace_all: false },
        )
        .await
        .unwrap_err();
    let msg_amb = err_amb.to_string();
    assert!(
        msg_amb.contains("matched 2 times") && msg_amb.contains("2, 3"),
        "unexpected ambiguous patch error: {msg_amb}"
    );

    // replaceAll: true -> atomic multi-occurrence replacement
    let res_all = client
        .patch(
            &ws,
            file_rel,
            "= 1;",
            "= 42;",
            PatchOptions { replace_all: true },
        )
        .await
        .unwrap();
    assert!(res_all.ok);
    assert_eq!(res_all.replacements, 2);
    assert_eq!(res_all.syntax_errors_delta, 0);
    assert!(res_all.diff.contains("-    let x = 1;"));
    assert!(res_all.diff.contains("+    let x = 42;"));

    // 0 matches -> suggests closest line
    let err_zero = client
        .patch(
            &ws,
            file_rel,
            "pub fn read_lines_typo() -> usize",
            "pub fn x()",
            PatchOptions::default(),
        )
        .await
        .unwrap_err();
    let msg_zero = err_zero.to_string();
    assert!(
        msg_zero.contains("oldText not found") && msg_zero.contains("Closest line 1"),
        "unexpected 0-match patch error: {msg_zero}"
    );

    // Traversal must reject cleanly without leaking suggestions ("Closest:")
    let err_trav = client
        .patch(
            &ws,
            "../secret.txt",
            "OUTSIDE",
            "HACKED",
            PatchOptions::default(),
        )
        .await
        .unwrap_err();
    let msg_trav = err_trav.to_string();
    assert!(
        msg_trav.contains("Access denied") && !msg_trav.contains("Closest:"),
        "path traversal must not suggest files: {msg_trav}"
    );

    // Single replacement inserting new symbol triggers immediate search reindex
    let res_single = client
        .patch(
            &ws,
            file_rel,
            "    x + y\n}",
            "    x + y\n}\n\npub fn quantum_flux_capacitor_guard() -> bool {\n    true\n}",
            PatchOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(res_single.replacements, 1);

    let hits = client
        .search(
            &ws,
            "quantum_flux_capacitor_guard",
            SearchOptions {
                content: true,
                ..SearchOptions::default()
            },
        )
        .await
        .unwrap();
    assert!(
        hits.iter().any(|h| {
            h.path == file_rel
                && (h.symbol.as_deref() == Some("quantum_flux_capacitor_guard")
                    || h.content
                        .as_deref()
                        .map(|c| c.contains("quantum_flux_capacitor_guard"))
                        .unwrap_or(false))
        }),
        "immediate reindex after smg.patch should surface new symbol: {hits:?}"
    );

    // Nonexistent in-workspace file -> suggests Closest:
    let err_read = client.read(&ws, "src/read.rs", 1, 5).await.unwrap_err();
    let msg_read = err_read.to_string();
    assert!(
        msg_read.contains("File not found: src/read.rs")
            && msg_read.contains("Closest:")
            && msg_read.contains("crates/core/src/read.rs"),
        "expected autocorrect suggestion in read error: {msg_read}"
    );

    let err_read_trav = client.read(&ws, "../secret.txt", 1, 5).await.unwrap_err();
    assert!(
        err_read_trav.to_string().contains("Access denied")
            && !err_read_trav.to_string().contains("Closest:")
    );

    // Nonexistent symbol -> lists Available: via Tree-sitter without Serena
    let err_sym = client
        .lsp_def(&ws, file_rel, "readLines")
        .await
        .unwrap_err();
    let msg_sym = err_sym.to_string();
    assert!(
        msg_sym.contains("Symbol 'readLines' not found")
            && msg_sym.contains("Available:")
            && msg_sym.contains("read_lines (1-5)"),
        "expected symbol autocorrect error: {msg_sym}"
    );

    running.trigger_shutdown();
    let _ = running.join_handle.await;
}

#[tokio::test]
async fn patch_security_guards_fidelity_and_suggest_exclusions() {
    let ws = TempDir::new().unwrap();
    std::fs::create_dir_all(ws.path().join(".git/hooks")).unwrap();
    std::fs::create_dir_all(ws.path().join(".smgrep")).unwrap();
    std::fs::create_dir_all(ws.path().join("node_modules/.bin")).unwrap();
    std::fs::create_dir_all(ws.path().join("src")).unwrap();
    std::fs::create_dir_all(ws.path().join("ignored_dir")).unwrap();

    std::fs::write(ws.path().join(".gitignore"), "ignored_dir/\n").unwrap();
    std::fs::write(
        ws.path().join(".git/hooks/pre-commit"),
        "#!/bin/sh\nexit 0\n",
    )
    .unwrap();
    std::fs::write(ws.path().join(".smgrep/manifest.json"), "{\"v\":1}\n").unwrap();
    std::fs::write(
        ws.path().join(".smgrep.toml"),
        "[verify]\ncommands = [\"cargo test\"]\n",
    )
    .unwrap();
    std::fs::write(ws.path().join(".smgrepignore"), "*.log\n").unwrap();
    std::fs::write(
        ws.path().join("node_modules/.bin/tsc"),
        "#!/bin/sh\necho ok\n",
    )
    .unwrap();
    std::fs::write(ws.path().join(".env"), "API_KEY=super_secret\n").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(
        ws.path().join(".smgrep.toml"),
        ws.path().join("src/config_alias.toml"),
    )
    .unwrap();
    std::fs::write(
        ws.path().join("ignored_dir/secret_notes.rs"),
        "fn hidden() {}\n",
    )
    .unwrap();
    std::fs::write(
        ws.path().join("src/visible.rs"),
        "pub fn ok() -> usize { 1 }\n",
    )
    .unwrap();

    let crlf_path = ws.path().join("src/win.rs");
    let mut bom_crlf = vec![0xEF, 0xBB, 0xBF];
    bom_crlf.extend_from_slice(b"pub fn greet() -> &'static str {\r\n    \"hello\"\r\n}\r\n");
    std::fs::write(&crlf_path, &bom_crlf).unwrap();

    let script_path = ws.path().join("src/run.sh");
    std::fs::write(&script_path, "#!/bin/sh\necho old\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let rt_dir = TempDir::new().unwrap();
    let running = start_daemon(test_daemon_config(rt_dir.path()), mock_model_pool())
        .await
        .unwrap();
    let client = DaemonClient::from_info(&running.info);

    // 1. Strict write block on protected internal/dependency/config/secret paths
    let mut protected_paths = vec![
        ".git/hooks/pre-commit",
        ".smgrep/manifest.json",
        ".smgrep.toml",
        ".smgrepignore",
        "node_modules/.bin/tsc",
        ".env",
    ];
    #[cfg(unix)]
    protected_paths.push("src/config_alias.toml");
    for protected in protected_paths {
        let err = client
            .patch(
                ws.path(),
                protected,
                "e",
                "x",
                PatchOptions { replace_all: true },
            )
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Write blocked"),
            "should block write to {protected}, got: {msg}"
        );
    }

    // 2. Preserve UTF-8 BOM + CRLF when oldText arrives in LF
    let res_crlf = client
        .patch(
            ws.path(),
            "src/win.rs",
            "pub fn greet() -> &'static str {\n    \"hello\"\n}",
            "pub fn greet() -> &'static str {\n    \"world\"\n}",
            PatchOptions::default(),
        )
        .await
        .unwrap();
    assert!(res_crlf.ok);
    assert_eq!(res_crlf.syntax_errors_delta, 0);
    let after_bytes = std::fs::read(&crlf_path).unwrap();
    assert!(
        after_bytes.starts_with(&[0xEF, 0xBB, 0xBF]),
        "UTF-8 BOM should be preserved"
    );
    let after_str = std::str::from_utf8(&after_bytes[3..]).unwrap();
    assert_eq!(
        after_str, "pub fn greet() -> &'static str {\r\n    \"world\"\r\n}\r\n",
        "CRLF should be preserved intact"
    );

    // 3. Preserve Unix executable permissions (0o755)
    let res_sh = client
        .patch(
            ws.path(),
            "src/run.sh",
            "echo old",
            "echo new",
            PatchOptions::default(),
        )
        .await
        .unwrap();
    assert!(res_sh.ok);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&script_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o755, "executable mode 0o755 should be preserved");
    }

    // 4. Tree-sitter syntax validation delta when patch introduces syntax errors
    let res_broken = client
        .patch(
            ws.path(),
            "src/visible.rs",
            "pub fn ok() -> usize { 1 }",
            "pub fn ok( -> usize { {{{",
            PatchOptions::default(),
        )
        .await
        .unwrap();
    assert!(res_broken.ok);
    assert!(
        res_broken.syntax_errors_delta > 0,
        "expected positive Tree-sitter syntax_errors_delta"
    );

    // 5. suggest.rs must never leak .env, .git/*, or gitignored files
    for probe in [".en", "pre-commi", "secret_note.rs"] {
        let err = client.read(ws.path(), probe, 1, 5).await.unwrap_err();
        let msg = err.to_string();
        let suggestions_part = msg.split("Closest:").nth(1).unwrap_or("");
        assert!(
            !suggestions_part.contains(".env")
                && !suggestions_part.contains("pre-commit")
                && !suggestions_part.contains("secret_notes.rs")
                && !suggestions_part.contains("ignored_dir"),
            "suggest.rs leaked protected/ignored path for probe '{probe}': {msg}"
        );
    }

    running.trigger_shutdown();
    let _ = running.join_handle.await;
}

#[test]
fn patch_anti_toctou_aborts_on_concurrent_modification() {
    let ws = TempDir::new().unwrap();
    std::fs::create_dir_all(ws.path().join("src")).unwrap();
    let target = ws.path().join("src/visible.rs");
    std::fs::write(&target, "pub fn ok() -> usize { 1 }\n").unwrap();

    let toctou_err = patch_file_with_hook(
        ws.path(),
        "src/visible.rs",
        "1",
        "2",
        &PatchOptions::default(),
        |_| {
            std::fs::write(&target, "pub fn ok() -> usize { 999 }\n").unwrap();
        },
    )
    .unwrap_err();
    assert!(
        toctou_err.to_string().contains("anti-TOCTOU"),
        "expected anti-TOCTOU conflict detection, got: {toctou_err}"
    );
    assert_eq!(
        std::fs::read_to_string(&target).unwrap(),
        "pub fn ok() -> usize { 999 }\n"
    );
}

#[tokio::test]
async fn native_treesitter_edit_works_without_serena_with_disambiguation_and_syntax_check() {
    let ws = TempDir::new().unwrap();
    std::fs::create_dir_all(ws.path().join("src")).unwrap();
    let sample = r#"pub struct Alpha;
impl Alpha {
    pub fn build() -> i32 {
        10
    }
}

pub struct Beta;
impl Beta {
    pub fn build() -> i32 {
        20
    }
}

pub fn standalone() -> i32 {
    42
}
"#;
    std::fs::write(ws.path().join("src/models.rs"), sample).unwrap();

    let rt_dir = TempDir::new().unwrap();
    let mut cfg = test_daemon_config(rt_dir.path());
    // Intentionally set missing Serena binary to prove native Tree-sitter independence.
    cfg.lsp = LspBridgeConfig {
        command: "serena-definitely-not-installed-for-4a-test".into(),
        args: vec![],
        idle_secs: 60,
        call_timeout_secs: 5,
    };

    let running = start_daemon(cfg, mock_model_pool()).await.unwrap();
    let client = DaemonClient::from_info(&running.info);

    client
        .index(&IndexRequest {
            root: ws.path().to_path_buf(),
            model: Some("embeddinggemma-2-q8-768".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();

    // 1. Unique symbol replacement works natively without spawning LSP
    let edit_ok = client
        .edit_symbol(
            ws.path(),
            "src/models.rs",
            "standalone",
            "pub fn standalone_v2_unique() -> i32 {\n    99\n}",
            None,
        )
        .await
        .unwrap();
    assert!(edit_ok.ok);
    assert_eq!(edit_ok.syntax_errors_delta, 0);
    assert!(edit_ok
        .diff
        .contains("+pub fn standalone_v2_unique() -> i32 {"));
    assert!(client
        .health()
        .await
        .unwrap()
        .active_lsp_sessions
        .is_empty());

    // Immediate incremental reindex after native edit
    let hits = client
        .search(
            ws.path(),
            "standalone_v2_unique",
            SearchOptions {
                content: true,
                ..SearchOptions::default()
            },
        )
        .await
        .unwrap();
    assert!(
        hits.iter().any(|h| {
            h.path == "src/models.rs"
                && (h.symbol.as_deref() == Some("standalone_v2_unique")
                    || h.content
                        .as_deref()
                        .map(|c| c.contains("standalone_v2_unique"))
                        .unwrap_or(false))
        }),
        "native smg.edit should reindex the file immediately: {hits:?}"
    );

    // 2. Ambiguous symbol without startLine -> actionable error listing candidates
    let err_amb = client
        .edit_symbol(
            ws.path(),
            "src/models.rs",
            "build",
            "    pub fn build() -> i32 { 200 }",
            None,
        )
        .await
        .unwrap_err();
    let msg_amb = err_amb.to_string();
    assert!(
        msg_amb.contains("matched 2 times") && msg_amb.contains("startLine"),
        "expected startLine disambiguation prompt: {msg_amb}"
    );

    // 3. Disambiguation via startLine (`Beta::build` starts at line 10)
    let edit_beta = client
        .edit_symbol(
            ws.path(),
            "src/models.rs",
            "build",
            "    pub fn build() -> i32 {\n        200\n    }",
            Some(10),
        )
        .await
        .unwrap();
    assert!(edit_beta.ok);
    let content = std::fs::read_to_string(ws.path().join("src/models.rs")).unwrap();
    assert!(
        content.contains("10"),
        "Alpha::build should remain unchanged"
    );
    assert!(
        content.contains("200"),
        "Beta::build should be updated to 200"
    );

    // 4. Missing symbol -> Available: autocorrect hints
    let err_missing = client
        .edit_symbol(
            ws.path(),
            "src/models.rs",
            "nonExistentFn",
            "fn x() {}",
            None,
        )
        .await
        .unwrap_err();
    let msg_missing = err_missing.to_string();
    assert!(
        msg_missing.contains("Symbol 'nonExistentFn' not found")
            && msg_missing.contains("Available:")
            && msg_missing.contains("standalone_v2_unique"),
        "expected symbol autocorrect hint in smg.edit error: {msg_missing}"
    );

    // 5. Broken syntax replacement -> syntax_errors_delta > 0
    let edit_broken = client
        .edit_symbol(
            ws.path(),
            "src/models.rs",
            "standalone_v2_unique",
            "pub fn standalone_v2_unique( -> i32 { {{{",
            None,
        )
        .await
        .unwrap();
    assert!(edit_broken.ok);
    assert!(
        edit_broken.syntax_errors_delta > 0,
        "expected positive syntax_errors_delta for malformed body"
    );

    // 6. Native Tree-sitter Kotlin edit + syntax validation
    std::fs::write(
        ws.path().join("src/Policy.kt"),
        "class Policy {\n    fun creditMs(): Long = 30_000L\n}\n",
    )
    .unwrap();
    let kt_edit = client
        .edit_symbol(
            ws.path(),
            "src/Policy.kt",
            "creditMs",
            "    fun creditMs(): Long = 45_000L",
            None,
        )
        .await
        .unwrap();
    assert!(kt_edit.ok);
    assert_eq!(kt_edit.syntax_errors_delta, 0);
    let kt_broken = client
        .edit_symbol(
            ws.path(),
            "src/Policy.kt",
            "creditMs",
            "    fun creditMs( -> Long = {{{",
            None,
        )
        .await
        .unwrap();
    assert!(kt_broken.syntax_errors_delta > 0);

    running.trigger_shutdown();
    let _ = running.join_handle.await;
}
