use super::*;
use async_trait::async_trait;

struct MockBackend;

#[async_trait]
impl SandboxBackend for MockBackend {
    async fn search(
        &self,
        _root: &Path,
        _query: &str,
        opts: SearchOptions,
    ) -> Result<Vec<SearchHit>> {
        Ok(vec![SearchHit {
            path: "src/read.rs".into(),
            start_line: 10,
            end_line: 25,
            symbol: Some("read_lines".into()),
            kind: Some("function".into()),
            signature: Some("pub fn read_lines(root: &Path)".into()),
            score: 0.912,
            match_pct: None,
            snippet: None,
            content: if opts.content {
                Some("pub fn read_lines() {}".into())
            } else {
                None
            },
        }])
    }

    async fn regex(
        &self,
        _root: &Path,
        pattern: &str,
        _opts: RegexOptions,
    ) -> Result<Vec<RegexMatch>> {
        Ok(vec![RegexMatch {
            path: "src/lib.rs".into(),
            line: 42,
            column: 5,
            text: format!("matched {pattern}"),
            ..Default::default()
        }])
    }

    async fn files(&self, _root: &Path, _opts: FilesOptions) -> Result<Vec<FileEntry>> {
        Ok(vec![
            FileEntry {
                path: "src/lib.rs".into(),
                size_bytes: 100,
                language: Some("rust".into()),
            },
            FileEntry {
                path: "src/read.rs".into(),
                size_bytes: 200,
                language: Some("rust".into()),
            },
        ])
    }

    async fn outline(&self, _root: &Path, _path: &str) -> Result<Vec<SymbolOutline>> {
        Ok(vec![SymbolOutline {
            name: "read_lines".into(),
            kind: "function".into(),
            start_line: 10,
            end_line: 25,
            signature: Some("pub fn read_lines()".into()),
        }])
    }

    async fn read(&self, _root: &Path, _path: &str, _start: usize, _end: usize) -> Result<String> {
        Ok("fn a() {}\nfn b() {}".into())
    }

    async fn read_symbol(
        &self,
        _root: &Path,
        path: &str,
        symbol: &str,
        _start_line: Option<usize>,
        _max_lines: Option<usize>,
    ) -> Result<ReadSymbolResult> {
        Ok(ReadSymbolResult {
            path: path.into(),
            symbol: symbol.into(),
            kind: "function".into(),
            start: 10,
            end: 11,
            total_lines: 2,
            truncated: false,
            content: "fn a() {}\nfn b() {}".into(),
        })
    }

    async fn status(&self, _root: &Path) -> Result<IndexStatus> {
        Ok(IndexStatus {
            ready: true,
            model: "embeddinggemma-2-q8-768".into(),
            dimensions: 768,
            indexed_files: 37,
            indexed_chunks: 468,
            index_size_bytes: 2_306_867,
            stale_files: 0,
            unsupported_model: false,
        })
    }

    async fn lsp_refs(
        &self,
        _root: &Path,
        path: &str,
        symbol: &str,
        _limit: usize,
    ) -> Result<Vec<RegexMatch>> {
        Ok(vec![RegexMatch {
            path: path.into(),
            line: 15,
            column: 3,
            text: format!("call {symbol}()"),
            ..Default::default()
        }])
    }

    async fn lsp_def(&self, _root: &Path, path: &str, symbol: &str) -> Result<Vec<SearchHit>> {
        Ok(vec![SearchHit {
            path: path.into(),
            start_line: 10,
            end_line: 20,
            symbol: Some(symbol.into()),
            kind: Some("function".into()),
            signature: Some(format!("pub fn {symbol}()")),
            score: 1.0,
            match_pct: None,
            snippet: None,
            content: None,
        }])
    }

    async fn edit_symbol(
        &self,
        _root: &Path,
        path: &str,
        symbol: &str,
        _new_body: &str,
        _start_line: Option<usize>,
    ) -> Result<LspEditResult> {
        Ok(LspEditResult {
            ok: true,
            path: path.into(),
            symbol: symbol.into(),
            lines_changed: 2,
            diff: "@@ -10,1 +10,2 @@
-old
+new"
                .into(),
            syntax_errors_delta: 0,
        })
    }

    async fn lsp_diag(
        &self,
        _root: &Path,
        paths: Vec<String>,
        _opts: DiagOptions,
    ) -> Result<Vec<DiagnosticItem>> {
        if paths.iter().any(|p| p.contains("clean")) {
            return Ok(Vec::new());
        }
        Ok(vec![DiagnosticItem {
            path: paths
                .first()
                .cloned()
                .unwrap_or_else(|| "src/lib.rs".into()),
            line: 12,
            col: 5,
            severity: "error".into(),
            code: Some("E0308".into()),
            message: "mismatched types".into(),
        }])
    }

    async fn lsp_rename(
        &self,
        _root: &Path,
        path: &str,
        symbol: &str,
        new_name: &str,
        _line: Option<usize>,
    ) -> Result<LspRenameResult> {
        Ok(LspRenameResult {
            ok: true,
            symbol: symbol.into(),
            new_name: new_name.into(),
            files_changed: 2,
            edits: vec![
                smgrep_core::RenameFileEdit {
                    path: path.into(),
                    count: 1,
                },
                smgrep_core::RenameFileEdit {
                    path: "src/caller.rs".into(),
                    count: 2,
                },
            ],
        })
    }

    async fn lsp_hover(&self, _root: &Path, _path: &str, symbol: &str) -> Result<Option<String>> {
        Ok(Some(format!("fn {symbol}() -> bool")))
    }

    async fn repo_map(&self, _root: &Path, _opts: RepoMapOptions) -> Result<RepoMapResult> {
        Ok(RepoMapResult {
            total_files: 1,
            shown_files: 1,
            estimated_tokens: 12,
            items: Vec::new(),
            text: "# Repo Map (1 files)".into(),
        })
    }

    async fn verify(&self, _root: &Path, _opts: VerifyOptions) -> Result<VerifyResult> {
        Ok(VerifyResult {
            ok: true,
            steps: Vec::new(),
            text: "VERIFY PASS".into(),
        })
    }

    async fn patch(
        &self,
        _root: &Path,
        path: &str,
        _old_text: &str,
        _new_text: &str,
        _opts: PatchOptions,
    ) -> Result<PatchResult> {
        Ok(PatchResult {
            ok: true,
            path: path.into(),
            replacements: 1,
            lines_changed: 1,
            diff: "@@ -1,1 +1,1 @@\n-a\n+b".into(),
            syntax_errors_delta: 0,
        })
    }

    async fn git_diff(&self, _root: &Path, opts: GitDiffOptions) -> Result<GitDiffResult> {
        Ok(GitDiffResult {
            branch: "main".into(),
            clean: false,
            files: vec![smgrep_core::GitDiffFile {
                path: "src/lib.rs".into(),
                status: "M".into(),
                added: 12,
                deleted: 3,
            }],
            patch: if opts.patch {
                Some("diff --git a/src/lib.rs b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new".into())
            } else {
                None
            },
        })
    }

    async fn git_recent(
        &self,
        _root: &Path,
        opts: GitRecentOptions,
    ) -> Result<Vec<GitCommitEntry>> {
        Ok(vec![GitCommitEntry {
            hash: "a1b2c3d".into(),
            date: "2026-12-15".into(),
            author: "dev".into(),
            subject: "feat: git context".into(),
            files: if opts.files {
                vec!["src/lib.rs".into()]
            } else {
                Vec::new()
            },
        }])
    }
}

fn runner_with_config(cfg: SandboxConfig) -> SandboxRunner {
    SandboxRunner::new(Arc::new(MockBackend), PathBuf::from("/tmp/ws"), cfg)
}

#[tokio::test]
async fn top_level_await_promise_all_and_flat_smg_contract() {
    let runner = runner_with_config(SandboxConfig::default());
    let out = runner
        .execute(
            r#"
                const [st, hits, rx, files, syms, code] = await Promise.all([
                    smg.status(),
                    smg.search("read"),
                    smg.regex("foo"),
                    smg.files(),
                    smg.outline("src/read.rs"),
                    smg.read("src/read.rs", 10, 11),
                ]);
                return { st, hits, rx, files, syms, code };
                "#,
        )
        .await
        .unwrap();

    assert!(out.contains(
        "## st\nready | model=embeddinggemma-2-q8-768 (768d) | files=37 | chunks=468 | index=2.2MB"
    ));
    assert!(out.contains("## hits (1)\nsrc/read.rs:10-25 (16L) [function read_lines] (0.912)"));
    assert!(out.contains("## rx (1)\nsrc/lib.rs (1 match)\n```rs\n42 | matched foo"));
    assert!(out.contains("## files (2)\n```text\nsrc/lib.rs\nsrc/read.rs"));
    assert!(out.contains("## syms (1)\nsrc/read.rs (1 symbol)\n```rs\n10-25 | pub fn read_lines()"));
    assert!(out.contains("## code\nsrc/read.rs:10-11\n```rs\n10 | fn a() {}\n11 | fn b() {}"));
    assert!(!out.contains("## logs"));
}

#[tokio::test]
async fn sandbox_isolation_blocks_fs_net_process() {
    let runner = runner_with_config(SandboxConfig::default());
    let out = runner
        .execute(
            r#"
                return {
                    hasProcess: typeof process !== "undefined",
                    hasRequire: typeof require !== "undefined",
                    hasFetch: typeof fetch !== "undefined",
                    hasFs: typeof fs !== "undefined",
                };
                "#,
        )
        .await
        .unwrap();
    assert!(out.contains("hasProcess: false"));
    assert!(out.contains("hasRequire: false"));
    assert!(out.contains("hasFetch: false"));
    assert!(out.contains("hasFs: false"));
}

#[tokio::test]
async fn sandbox_enforces_timeout_on_infinite_loop() {
    let cfg = SandboxConfig {
        timeout_ms: 200,
        ..SandboxConfig::default()
    };
    let runner = runner_with_config(cfg);
    let err = runner.execute("while (true) {}").await.unwrap_err();
    let msg = err.to_string().to_lowercase();
    assert!(
        msg.contains("timeout") || msg.contains("interrupted"),
        "unexpected error: {msg}"
    );
}

#[tokio::test]
async fn sandbox_enforces_memory_limit() {
    let cfg = SandboxConfig {
        memory_limit_bytes: 4 * 1024 * 1024, // 4 MB
        ..SandboxConfig::default()
    };
    let runner = runner_with_config(cfg);
    let err = runner
            .execute("const a = []; for (let i = 0; i < 1e7; i++) a.push('x'.repeat(1024)); return a.length;")
            .await
            .unwrap_err();
    let msg = err.to_string().to_lowercase();
    assert!(msg.contains("memory"), "unexpected error: {msg}");
}

#[tokio::test]
async fn smg_diag_rename_and_patch_render_compactly() {
    let runner = runner_with_config(SandboxConfig::default());

    let clean = runner
        .execute("return await smg.diag('src/clean.rs');")
        .await
        .unwrap();
    assert_eq!(clean, "ok (0 diagnostics)");

    let dirty = runner
        .execute("return await smg.diag('src/lib.rs');")
        .await
        .unwrap();
    assert_eq!(
        dirty,
        "```text\nsrc/lib.rs:12:5 [error] (E0308) mismatched types\n```"
    );

    let ren = runner
        .execute("return await smg.rename('src/lib.rs', 'old_fn', 'new_fn');")
        .await
        .unwrap();
    assert!(ren.contains("renamed old_fn -> new_fn (2 files)"));
    assert!(ren.contains("src/lib.rs (1 edits)"));
    assert!(ren.contains("src/caller.rs (2 edits)"));

    let patched = runner
        .execute("return await smg.patch('src/lib.rs', 'a', 'b');")
        .await
        .unwrap();
    assert!(patched.contains("patched src/lib.rs (1 replacements, 1 lines changed)"));
    assert!(patched.contains("```diff"));

    let unified_patch = runner
        .execute("return await smg.edit('src/lib.rs', { oldText: 'a', newText: 'b' });")
        .await
        .unwrap();
    assert!(unified_patch.contains("patched src/lib.rs (1 replacements, 1 lines changed)"));

    let batch_outlines = runner
        .execute("return await smg.outline(['src/read.rs', 'src/lib.rs']);")
        .await
        .unwrap();
    assert!(batch_outlines.contains("src/read.rs (1 symbol)"));
    assert!(batch_outlines.contains("src/lib.rs (1 symbol)"));

    let def_with_hover = runner
        .execute("return await smg.def('src/lib.rs', 'verify');")
        .await
        .unwrap();
    assert!(def_with_hover.contains("src/lib.rs:10-20 (11L) [function verify]"));
    assert!(def_with_hover.contains("fn verify() -> bool"));

    let smart_reads = runner
        .execute(
            r#"
                const short = await smg.read('src/read.rs');
                const bySym = await smg.read('src/read.rs', 'read_lines');
                const batchSym = await smg.read('src/read.rs', ['read_lines', 'verify']);
                return { short, bySym, batchSym };
                "#,
        )
        .await
        .unwrap();
    assert!(smart_reads.contains("## short\nsrc/read.rs:1-2"));
    assert!(smart_reads.contains("## bySym\nsrc/read.rs:10-11 [function read_lines]"));
    assert!(smart_reads.contains("## batchSym (2)\nsrc/read.rs:10-11 [function read_lines]"));
    assert!(smart_reads.contains("src/read.rs:10-11 [function verify]"));
}

#[tokio::test]
async fn sandbox_blocks_root_escape_and_allows_explicit_allowed_root() {
    let dir_main = tempfile::TempDir::new().unwrap();
    let dir_extra = tempfile::TempDir::new().unwrap();
    let backend = Arc::new(MockBackend);

    // 1. Without allowed_roots: smg.read("etc/hostname", 1, 5, { root: "/" }) MUST fail
    let runner = SandboxRunner::new(
        backend.clone(),
        dir_main.path().to_path_buf(),
        SandboxConfig::default(),
    );
    let err = runner
        .execute(r#"return await smg.read("etc/hostname", 1, 5, { root: "/" });"#)
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains(UNAUTHORIZED_ROOT_ERR),
        "Expected unauthorized root error, got: {err}"
    );

    // 2. With explicit allowed_roots: permits only dir_extra, still blocks "/"
    let cfg = SandboxConfig {
        allowed_roots: vec![dir_extra.path().to_path_buf()],
        ..SandboxConfig::default()
    };
    let runner_multi = SandboxRunner::new(backend, dir_main.path().to_path_buf(), cfg);
    let ok = runner_multi
        .execute(&format!(
            r#"return await smg.read("lib.rs", 1, 2, {{ root: {} }});"#,
            serde_json::to_string(&dir_extra.path().to_string_lossy()).unwrap()
        ))
        .await
        .expect("explicit allowed_root should be permitted");
    assert!(ok.contains("1 |"));

    let err2 = runner_multi
        .execute(r#"return await smg.read("etc/hostname", 1, 5, { root: "/" });"#)
        .await
        .unwrap_err()
        .to_string();
    assert!(err2.contains(UNAUTHORIZED_ROOT_ERR));
}

#[tokio::test]
async fn smg_defaults_read_cap_and_verify_filter() {
    struct CaptureBackend {
        seen: Mutex<Vec<SearchOptions>>,
        files_limits: Mutex<Vec<usize>>,
        refs_limits: Mutex<Vec<usize>>,
        diag_limits: Mutex<Vec<usize>>,
        read_ranges: Mutex<Vec<(usize, usize)>>,
        verify_opts: Mutex<Vec<VerifyOptions>>,
    }

    #[async_trait]
    impl SandboxBackend for CaptureBackend {
        async fn search(&self, _r: &Path, _q: &str, opts: SearchOptions) -> Result<Vec<SearchHit>> {
            self.seen.lock().unwrap().push(opts);
            Ok(Vec::new())
        }
        async fn regex(&self, _r: &Path, _p: &str, _o: RegexOptions) -> Result<Vec<RegexMatch>> {
            Ok(Vec::new())
        }
        async fn files(&self, _r: &Path, o: FilesOptions) -> Result<Vec<FileEntry>> {
            self.files_limits.lock().unwrap().push(o.limit);
            Ok(Vec::new())
        }
        async fn outline(&self, _r: &Path, _p: &str) -> Result<Vec<SymbolOutline>> {
            Ok(Vec::new())
        }
        async fn read(&self, _r: &Path, _p: &str, s: usize, e: usize) -> Result<String> {
            self.read_ranges.lock().unwrap().push((s, e));
            Ok((s..=e)
                .map(|i| format!("line {i}"))
                .collect::<Vec<_>>()
                .join("\n"))
        }
        async fn read_symbol(
            &self,
            _r: &Path,
            p: &str,
            sym: &str,
            _sl: Option<usize>,
            _ml: Option<usize>,
        ) -> Result<ReadSymbolResult> {
            Ok(ReadSymbolResult {
                path: p.into(),
                symbol: sym.into(),
                kind: "function".into(),
                start: 1,
                end: 1,
                total_lines: 1,
                truncated: false,
                content: String::new(),
            })
        }
        async fn status(&self, _r: &Path) -> Result<IndexStatus> {
            Ok(IndexStatus {
                ready: true,
                model: "m".into(),
                dimensions: 1,
                indexed_files: 0,
                indexed_chunks: 0,
                index_size_bytes: 0,
                stale_files: 0,
                unsupported_model: false,
            })
        }
        async fn lsp_refs(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            limit: usize,
        ) -> Result<Vec<RegexMatch>> {
            self.refs_limits.lock().unwrap().push(limit);
            Ok(Vec::new())
        }
        async fn lsp_def(&self, _r: &Path, _p: &str, _s: &str) -> Result<Vec<SearchHit>> {
            Ok(Vec::new())
        }
        async fn edit_symbol(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _b: &str,
            _sl: Option<usize>,
        ) -> Result<LspEditResult> {
            anyhow::bail!("unused")
        }
        async fn lsp_diag(
            &self,
            _r: &Path,
            _p: Vec<String>,
            opts: DiagOptions,
        ) -> Result<Vec<DiagnosticItem>> {
            self.diag_limits.lock().unwrap().push(opts.limit);
            Ok(Vec::new())
        }
        async fn lsp_rename(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _n: &str,
            _line: Option<usize>,
        ) -> Result<LspRenameResult> {
            anyhow::bail!("unused")
        }
        async fn lsp_hover(&self, _r: &Path, _p: &str, _s: &str) -> Result<Option<String>> {
            Ok(None)
        }
        async fn repo_map(&self, _r: &Path, _o: RepoMapOptions) -> Result<RepoMapResult> {
            anyhow::bail!("unused")
        }
        async fn verify(&self, _r: &Path, o: VerifyOptions) -> Result<VerifyResult> {
            self.verify_opts.lock().unwrap().push(o);
            Ok(VerifyResult {
                ok: true,
                steps: Vec::new(),
                text: "[OK] filtered".into(),
            })
        }
        async fn patch(
            &self,
            _r: &Path,
            _p: &str,
            _o: &str,
            _n: &str,
            _po: PatchOptions,
        ) -> Result<PatchResult> {
            anyhow::bail!("unused")
        }
        async fn git_diff(&self, _r: &Path, _o: GitDiffOptions) -> Result<GitDiffResult> {
            anyhow::bail!("unused")
        }
        async fn git_recent(&self, _r: &Path, _o: GitRecentOptions) -> Result<Vec<GitCommitEntry>> {
            Ok(Vec::new())
        }
    }

    let backend = Arc::new(CaptureBackend {
        seen: Mutex::new(Vec::new()),
        files_limits: Mutex::new(Vec::new()),
        refs_limits: Mutex::new(Vec::new()),
        diag_limits: Mutex::new(Vec::new()),
        read_ranges: Mutex::new(Vec::new()),
        verify_opts: Mutex::new(Vec::new()),
    });
    let runner = SandboxRunner::new(
        backend.clone(),
        PathBuf::from("/tmp/ws"),
        SandboxConfig::default(),
    );

    runner
        .execute(r#"return await smg.search("q1");"#)
        .await
        .unwrap();
    runner
        .execute(r#"return await smg.search("q2", { snippetLines: 0 });"#)
        .await
        .unwrap();
    runner
        .execute(r#"return await smg.search("q3", { snippetLines: 8 });"#)
        .await
        .unwrap();

    {
        let seen = backend.seen.lock().unwrap();
        assert_eq!(seen.len(), 3);
        assert_eq!(seen[0].snippet_lines, None);
        assert_eq!(seen[1].snippet_lines, None);
        assert_eq!(seen[2].snippet_lines, Some(8));
    }

    runner
        .execute(r#"return await smg.files();"#)
        .await
        .unwrap();
    runner
        .execute(r#"return await smg.refs("src/a.rs", "foo");"#)
        .await
        .unwrap();
    runner
        .execute(r#"return await smg.diag("src/a.rs");"#)
        .await
        .unwrap();
    let big_read = runner
        .execute(r#"return await smg.read("src/a.rs", 1, 500);"#)
        .await
        .unwrap();
    runner
        .execute(r#"return await smg.verify({ filter: "tsc" });"#)
        .await
        .unwrap();

    assert_eq!(*backend.files_limits.lock().unwrap(), vec![60]);
    assert_eq!(*backend.refs_limits.lock().unwrap(), vec![25]);
    assert_eq!(*backend.diag_limits.lock().unwrap(), vec![25]);
    assert_eq!(*backend.read_ranges.lock().unwrap(), vec![(1, 150)]);
    assert!(big_read.contains("(truncated to 150 lines; pass smaller range; next line 151)"));
    let vopts = backend.verify_opts.lock().unwrap();
    assert_eq!(vopts.len(), 1);
    assert_eq!(vopts[0].command, None);
    assert_eq!(vopts[0].filter.as_deref(), Some("tsc"));
}

#[tokio::test]
async fn read_only_and_no_verify_flags_block_mutating_and_verify_calls() {
    let dir = tempfile::TempDir::new().unwrap();
    let backend = Arc::new(MockBackend);
    let cfg = SandboxConfig {
        read_only: true,
        allow_verify: false,
        ..SandboxConfig::default()
    };
    let runner = SandboxRunner::new(backend, dir.path().to_path_buf(), cfg);

    // Read/search operations still work
    let out = runner
        .execute(r#"return await smg.read("src/a.rs", 1, 5);"#)
        .await
        .unwrap();
    assert!(out.contains("src/a.rs"));

    // Write operations are blocked
    for script in [
        r#"return await smg.patch("src/a.rs", "old", "new");"#,
        r#"return await smg.edit("src/a.rs", "fn_a", "fn fn_a() {}");"#,
        r#"return await smg.rename("src/a.rs", "fn_a", "fn_b");"#,
    ] {
        let err = runner.execute(script).await.unwrap_err().to_string();
        assert!(err.contains("--read-only"), "err={err}");
    }

    // Verify is blocked when allow_verify=false
    let verify_err = runner
        .execute(r#"return await smg.verify();"#)
        .await
        .unwrap_err()
        .to_string();
    assert!(verify_err.contains("--no-verify"), "err={verify_err}");
}

#[tokio::test]
async fn unknown_optional_search_keys_are_ignored_without_error() {
    let dir = tempfile::TempDir::new().unwrap();
    let backend = Arc::new(MockBackend);
    let runner = SandboxRunner::new(backend, dir.path().to_path_buf(), SandboxConfig::default());
    let out = runner
        .execute(
            r#"return await smg.search("session token", { legacyFlag: true, legacyTop: 20 });"#,
        )
        .await
        .unwrap();
    assert!(out.contains("src/read.rs"));

    let err = runner
        .execute(r#"return await smg.read("src/read.rs", false);"#)
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("must be an integer"), "err={err}");
}

#[tokio::test]
async fn search_content_true_disables_default_snippet_and_numbers_lines() {
    let dir = tempfile::TempDir::new().unwrap();
    struct NumberedBackend;
    #[async_trait]
    impl SandboxBackend for NumberedBackend {
        async fn search(&self, _r: &Path, _q: &str, opts: SearchOptions) -> Result<Vec<SearchHit>> {
            assert!(opts.content);
            assert_eq!(opts.snippet_lines, None);
            Ok(vec![SearchHit {
                path: "src/guard.rs".into(),
                start_line: 40,
                end_line: 41,
                symbol: Some("verify_guard".into()),
                kind: Some("function".into()),
                signature: None,
                score: 0.9,
                match_pct: Some(95.0),
                snippet: Some("SHOULD_NOT_APPEAR".into()),
                content: Some("pub fn verify_guard() {\n    true\n}".into()),
            }])
        }
        async fn regex(&self, _r: &Path, _p: &str, _o: RegexOptions) -> Result<Vec<RegexMatch>> {
            Ok(Vec::new())
        }
        async fn files(&self, _r: &Path, _o: FilesOptions) -> Result<Vec<FileEntry>> {
            Ok(Vec::new())
        }
        async fn outline(&self, _r: &Path, _p: &str) -> Result<Vec<SymbolOutline>> {
            Ok(Vec::new())
        }
        async fn read(&self, _r: &Path, _p: &str, _s: usize, _e: usize) -> Result<String> {
            Ok(String::new())
        }
        async fn read_symbol(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _sl: Option<usize>,
            _ml: Option<usize>,
        ) -> Result<ReadSymbolResult> {
            anyhow::bail!("unused")
        }
        async fn status(&self, _r: &Path) -> Result<IndexStatus> {
            anyhow::bail!("unused")
        }
        async fn lsp_refs(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _l: usize,
        ) -> Result<Vec<RegexMatch>> {
            Ok(Vec::new())
        }
        async fn lsp_def(&self, _r: &Path, _p: &str, _s: &str) -> Result<Vec<SearchHit>> {
            Ok(Vec::new())
        }
        async fn edit_symbol(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _b: &str,
            _sl: Option<usize>,
        ) -> Result<LspEditResult> {
            anyhow::bail!("unused")
        }
        async fn lsp_diag(
            &self,
            _r: &Path,
            _p: Vec<String>,
            _o: DiagOptions,
        ) -> Result<Vec<DiagnosticItem>> {
            Ok(Vec::new())
        }
        async fn lsp_rename(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _n: &str,
            _line: Option<usize>,
        ) -> Result<LspRenameResult> {
            anyhow::bail!("unused")
        }
        async fn lsp_hover(&self, _r: &Path, _p: &str, _s: &str) -> Result<Option<String>> {
            Ok(None)
        }
        async fn repo_map(&self, _r: &Path, _o: RepoMapOptions) -> Result<RepoMapResult> {
            anyhow::bail!("unused")
        }
        async fn verify(&self, _r: &Path, _o: VerifyOptions) -> Result<VerifyResult> {
            anyhow::bail!("unused")
        }
        async fn patch(
            &self,
            _r: &Path,
            _p: &str,
            _o: &str,
            _n: &str,
            _po: PatchOptions,
        ) -> Result<PatchResult> {
            anyhow::bail!("unused")
        }
        async fn git_diff(&self, _r: &Path, _o: GitDiffOptions) -> Result<GitDiffResult> {
            anyhow::bail!("unused")
        }
        async fn git_recent(&self, _r: &Path, _o: GitRecentOptions) -> Result<Vec<GitCommitEntry>> {
            Ok(Vec::new())
        }
    }

    let runner = SandboxRunner::new(
        Arc::new(NumberedBackend),
        dir.path().to_path_buf(),
        SandboxConfig::default(),
    );
    let out = runner
        .execute(r#"return await smg.search("verify guard", { content: true });"#)
        .await
        .unwrap();
    assert!(out.contains("40 | pub fn verify_guard()"), "out={out}");
    assert!(out.contains("41 |     true"), "out={out}");
    assert!(!out.contains("SHOULD_NOT_APPEAR"), "out={out}");
}

#[tokio::test]
async fn lookup_falls_back_to_declaration_symbol_when_unindexed() {
    let dir = tempfile::TempDir::new().unwrap();
    struct UnindexedLookupBackend;
    #[async_trait]
    impl SandboxBackend for UnindexedLookupBackend {
        async fn search(&self, _r: &Path, _q: &str, _o: SearchOptions) -> Result<Vec<SearchHit>> {
            anyhow::bail!("Workspace not yet indexed (missing .smgrep/manifest.json).")
        }
        async fn regex(
            &self,
            _r: &Path,
            pattern: &str,
            _o: RegexOptions,
        ) -> Result<Vec<RegexMatch>> {
            assert!(pattern.contains("check_path_guard"), "pattern={pattern}");
            Ok(vec![RegexMatch {
                path: "src/patch.rs".into(),
                line: 12,
                column: 1,
                text: "pub fn check_path_guard() -> bool {".into(),
                ..Default::default()
            }])
        }
        async fn files(&self, _r: &Path, _o: FilesOptions) -> Result<Vec<FileEntry>> {
            Ok(vec![FileEntry {
                path: "src/patch.rs".into(),
                size_bytes: 120,
                language: Some("rust".into()),
            }])
        }
        async fn outline(&self, _r: &Path, _p: &str) -> Result<Vec<SymbolOutline>> {
            Ok(vec![SymbolOutline {
                name: "check_path_guard".into(),
                kind: "function".into(),
                start_line: 12,
                end_line: 14,
                signature: Some("pub fn check_path_guard() -> bool".into()),
            }])
        }
        async fn read(&self, _r: &Path, _p: &str, _s: usize, _e: usize) -> Result<String> {
            Ok(String::new())
        }
        async fn read_symbol(
            &self,
            _r: &Path,
            path: &str,
            sym: &str,
            _sl: Option<usize>,
            _ml: Option<usize>,
        ) -> Result<ReadSymbolResult> {
            Ok(ReadSymbolResult {
                path: path.into(),
                symbol: sym.into(),
                kind: "function".into(),
                start: 12,
                end: 14,
                total_lines: 3,
                truncated: false,
                content: "pub fn check_path_guard() -> bool {\n    true\n}".into(),
            })
        }
        async fn status(&self, _r: &Path) -> Result<IndexStatus> {
            anyhow::bail!("unused")
        }
        async fn lsp_refs(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _l: usize,
        ) -> Result<Vec<RegexMatch>> {
            Ok(Vec::new())
        }
        async fn lsp_def(&self, _r: &Path, _p: &str, _s: &str) -> Result<Vec<SearchHit>> {
            Ok(Vec::new())
        }
        async fn edit_symbol(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _b: &str,
            _sl: Option<usize>,
        ) -> Result<LspEditResult> {
            anyhow::bail!("unused")
        }
        async fn lsp_diag(
            &self,
            _r: &Path,
            _p: Vec<String>,
            _o: DiagOptions,
        ) -> Result<Vec<DiagnosticItem>> {
            Ok(Vec::new())
        }
        async fn lsp_rename(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _n: &str,
            _line: Option<usize>,
        ) -> Result<LspRenameResult> {
            anyhow::bail!("unused")
        }
        async fn lsp_hover(&self, _r: &Path, _p: &str, _s: &str) -> Result<Option<String>> {
            Ok(None)
        }
        async fn repo_map(&self, _r: &Path, _o: RepoMapOptions) -> Result<RepoMapResult> {
            anyhow::bail!("unused")
        }
        async fn verify(&self, _r: &Path, _o: VerifyOptions) -> Result<VerifyResult> {
            anyhow::bail!("unused")
        }
        async fn patch(
            &self,
            _r: &Path,
            _p: &str,
            _o: &str,
            _n: &str,
            _po: PatchOptions,
        ) -> Result<PatchResult> {
            anyhow::bail!("unused")
        }
        async fn git_diff(&self, _r: &Path, _o: GitDiffOptions) -> Result<GitDiffResult> {
            anyhow::bail!("unused")
        }
        async fn git_recent(&self, _r: &Path, _o: GitRecentOptions) -> Result<Vec<GitCommitEntry>> {
            Ok(Vec::new())
        }
    }

    let runner = SandboxRunner::new(
        Arc::new(UnindexedLookupBackend),
        dir.path().to_path_buf(),
        SandboxConfig::default(),
    );
    let out = runner
        .execute(r#"return await smg.lookup("check_path_guard");"#)
        .await
        .unwrap();
    assert!(
        out.contains("src/patch.rs:12-14 (3L) [function check_path_guard]"),
        "out={out}"
    );
    assert!(
        out.contains("12 | pub fn check_path_guard() -> bool"),
        "out={out}"
    );

    let direct_lookup = runner
        .search_direct(DirectSearchOpts {
            query: "check_path_guard".into(),
            ..DirectSearchOpts::default()
        })
        .await
        .unwrap();
    assert!(direct_lookup.contains("12 | pub fn check_path_guard() -> bool"));

    let direct_grep = runner
        .grep_direct(DirectGrepOpts {
            pattern: Some("check_path_guard".into()),
            fixed: true,
            ..DirectGrepOpts::default()
        })
        .await
        .unwrap();
    assert!(direct_grep.contains("src/patch.rs (1 match)"));
    assert!(direct_grep.contains("12 | pub fn check_path_guard()"));

    let direct_grep_files = runner
        .grep_direct(DirectGrepOpts {
            pattern: Some("check_path_guard".into()),
            files_only: true,
            ..DirectGrepOpts::default()
        })
        .await
        .unwrap();
    assert_eq!(direct_grep_files, "```text\nsrc/patch.rs\n```");

    let direct_list_files = runner
        .grep_direct(DirectGrepOpts {
            glob: Some("*.rs".into()),
            ..DirectGrepOpts::default()
        })
        .await
        .unwrap();
    assert!(direct_list_files.contains("src/patch.rs"));

    let escape_err = runner
        .search_direct(DirectSearchOpts {
            query: "check_path_guard".into(),
            root: Some("/etc".into()),
            ..DirectSearchOpts::default()
        })
        .await
        .unwrap_err();
    assert!(escape_err.to_string().contains(UNAUTHORIZED_ROOT_ERR));

    let secondary = tempfile::TempDir::new().unwrap();
    let scoped_runner = SandboxRunner::new(
        Arc::new(UnindexedLookupBackend),
        dir.path().to_path_buf(),
        SandboxConfig {
            allowed_roots: vec![secondary.path().to_path_buf()],
            ..SandboxConfig::default()
        },
    );
    let sec_str = secondary.path().to_string_lossy().to_string();
    let pri_str = dir.path().to_string_lossy().to_string();
    let override_out = scoped_runner
            .execute_with_root(
                &format!(
                    "const pri = await smg.lookup('check_path_guard', {{ root: {pri_json} }}); const sec = await smg.lookup('check_path_guard'); return {{ pri, sec }};",
                    pri_json = serde_json::to_string(&pri_str).unwrap(),
                ),
                Some(&sec_str),
            )
            .await
            .unwrap();
    assert!(override_out.contains("## pri"));
    assert!(override_out.contains("src/patch.rs:12-14"));

    let exec_escape = scoped_runner
        .execute_with_root("return 1;", Some("/etc"))
        .await
        .unwrap_err();
    assert!(exec_escape.to_string().contains(UNAUTHORIZED_ROOT_ERR));
}

#[tokio::test]
async fn regex_zero_hit_returns_semantic_fallback_or_empty_when_unindexed() {
    struct ZeroRegexBackend {
        indexed: bool,
    }
    #[async_trait::async_trait]
    impl SandboxBackend for ZeroRegexBackend {
        async fn search(&self, _r: &Path, q: &str, _o: SearchOptions) -> Result<Vec<SearchHit>> {
            if !self.indexed {
                anyhow::bail!("Workspace not yet indexed");
            }
            assert!(q.contains("missingTokenHelper"));
            Ok(vec![
                SearchHit {
                    path: "src/auth.rs".into(),
                    start_line: 1,
                    end_line: 5,
                    symbol: Some("verify_token".into()),
                    kind: Some("function".into()),
                    signature: Some("pub fn verify_token()".into()),
                    score: 0.9,
                    match_pct: Some(92.0),
                    snippet: Some("1 | pub fn verify_token()".into()),
                    content: None,
                },
                SearchHit {
                    path: "web/app.ts".into(),
                    start_line: 10,
                    end_line: 15,
                    symbol: Some("checkAuth".into()),
                    kind: Some("function".into()),
                    signature: None,
                    score: 0.7,
                    match_pct: Some(74.0),
                    snippet: None,
                    content: None,
                },
            ])
        }
        async fn regex(&self, _r: &Path, _p: &str, _o: RegexOptions) -> Result<Vec<RegexMatch>> {
            Ok(Vec::new())
        }
        async fn files(&self, _r: &Path, _o: FilesOptions) -> Result<Vec<FileEntry>> {
            Ok(Vec::new())
        }
        async fn outline(&self, _r: &Path, _p: &str) -> Result<Vec<SymbolOutline>> {
            Ok(Vec::new())
        }
        async fn read(&self, _r: &Path, _p: &str, _s: usize, _e: usize) -> Result<String> {
            Ok(String::new())
        }
        async fn read_symbol(
            &self,
            _r: &Path,
            p: &str,
            s: &str,
            _sl: Option<usize>,
            _ml: Option<usize>,
        ) -> Result<ReadSymbolResult> {
            anyhow::bail!("no symbol {s} in {p}")
        }
        async fn status(&self, _r: &Path) -> Result<IndexStatus> {
            unreachable!()
        }
        async fn lsp_refs(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _l: usize,
        ) -> Result<Vec<RegexMatch>> {
            Ok(Vec::new())
        }
        async fn lsp_def(&self, _r: &Path, _p: &str, _s: &str) -> Result<Vec<SearchHit>> {
            Ok(Vec::new())
        }
        async fn lsp_hover(&self, _r: &Path, _p: &str, _s: &str) -> Result<Option<String>> {
            Ok(None)
        }
        async fn lsp_diag(
            &self,
            _r: &Path,
            _p: Vec<String>,
            _o: DiagOptions,
        ) -> Result<Vec<DiagnosticItem>> {
            Ok(Vec::new())
        }
        async fn lsp_rename(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _n: &str,
            _l: Option<usize>,
        ) -> Result<LspRenameResult> {
            unreachable!()
        }
        async fn edit_symbol(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _nb: &str,
            _sl: Option<usize>,
        ) -> Result<LspEditResult> {
            unreachable!()
        }
        async fn patch(
            &self,
            _r: &Path,
            _p: &str,
            _o: &str,
            _n: &str,
            _opts: PatchOptions,
        ) -> Result<PatchResult> {
            unreachable!()
        }
        async fn repo_map(&self, _r: &Path, _o: RepoMapOptions) -> Result<RepoMapResult> {
            unreachable!()
        }
        async fn git_diff(&self, _r: &Path, _o: GitDiffOptions) -> Result<GitDiffResult> {
            unreachable!()
        }
        async fn git_recent(&self, _r: &Path, _o: GitRecentOptions) -> Result<Vec<GitCommitEntry>> {
            unreachable!()
        }
        async fn verify(&self, _r: &Path, _o: VerifyOptions) -> Result<VerifyResult> {
            unreachable!()
        }
    }

    let dir = tempfile::TempDir::new().unwrap();
    let indexed_runner = SandboxRunner::new(
        Arc::new(ZeroRegexBackend { indexed: true }),
        dir.path().to_path_buf(),
        SandboxConfig::default(),
    );
    let hinted = indexed_runner
        .grep_direct(DirectGrepOpts {
            pattern: Some("missingTokenHelper".into()),
            glob: Some("*.rs".into()),
            ..DirectGrepOpts::default()
        })
        .await
        .unwrap();
    assert!(hinted.contains("0 exact matches for `missingTokenHelper`"));
    assert!(hinted.contains("src/auth.rs:1-5"));
    assert!(!hinted.contains("web/app.ts"));

    let unindexed_runner = SandboxRunner::new(
        Arc::new(ZeroRegexBackend { indexed: false }),
        dir.path().to_path_buf(),
        SandboxConfig::default(),
    );
    let empty = unindexed_runner
        .grep_direct(DirectGrepOpts {
            pattern: Some("missingTokenHelper".into()),
            ..DirectGrepOpts::default()
        })
        .await
        .unwrap();
    assert_eq!(empty, "(empty)");
}

#[tokio::test]
async fn smart_inline_expands_short_symbols_and_keeps_large_ones_compact() {
    struct SmartInlineBackend;
    #[async_trait]
    impl SandboxBackend for SmartInlineBackend {
        async fn search(&self, _r: &Path, _q: &str, opts: SearchOptions) -> Result<Vec<SearchHit>> {
            let snip = |text: &str| opts.snippet_lines.map(|_| text.to_string());
            Ok(vec![
                SearchHit {
                    path: "src/small.ts".into(),
                    start_line: 10,
                    end_line: 14,
                    symbol: Some("addTax".into()),
                    kind: Some("function".into()),
                    signature: None,
                    score: 0.99,
                    match_pct: Some(98.0),
                    snippet: snip("10 | export function addTax(n: number) {\n  ..."),
                    content: None,
                },
                SearchHit {
                    path: "src/medium.ts".into(),
                    start_line: 1,
                    end_line: 65,
                    symbol: Some("processOrder".into()),
                    kind: Some("function".into()),
                    signature: None,
                    score: 0.95,
                    match_pct: Some(94.0),
                    snippet: snip(" 1 | export function processOrder() {\n  ..."),
                    content: None,
                },
                SearchHit {
                    path: "src/huge.ts".into(),
                    start_line: 1,
                    end_line: 200,
                    symbol: Some("hugeImporter".into()),
                    kind: Some("function".into()),
                    signature: None,
                    score: 0.91,
                    match_pct: Some(90.0),
                    snippet: snip(" 1 | export function hugeImporter() {\n  ..."),
                    content: None,
                },
            ])
        }
        async fn regex(
            &self,
            _r: &Path,
            pattern: &str,
            opts: RegexOptions,
        ) -> Result<Vec<RegexMatch>> {
            if pattern == "wide_sweep" {
                return Ok((1..=6)
                    .map(|i| RegexMatch {
                        path: format!("src/caller_{i}.ts"),
                        line: 15,
                        column: 5,
                        text: "  callHelper();".into(),
                        symbol: Some(format!("caller{i}")),
                        symbol_kind: Some("function".into()),
                        symbol_range: Some([10, 18]),
                        ..Default::default()
                    })
                    .collect());
            }
            let mut rows = vec![
                RegexMatch {
                    path: "src/small.ts".into(),
                    line: 10,
                    column: 1,
                    text: "export function addTax(n: number) {".into(),
                    symbol: Some("addTax".into()),
                    symbol_kind: Some("function".into()),
                    symbol_range: Some([10, 14]),
                    ..Default::default()
                },
                RegexMatch {
                    path: "src/medium.ts".into(),
                    line: 1,
                    column: 1,
                    text: "export function processOrder() {".into(),
                    symbol: Some("processOrder".into()),
                    symbol_kind: Some("function".into()),
                    symbol_range: Some([1, 65]),
                    ..Default::default()
                },
                RegexMatch {
                    path: "src/huge.ts".into(),
                    line: 40,
                    column: 3,
                    text: "  const t = addTax(10);".into(),
                    symbol: Some("hugeImporter".into()),
                    symbol_kind: Some("function".into()),
                    symbol_range: Some([1, 200]),
                    ..Default::default()
                },
            ];
            if !opts.paths.is_empty() {
                rows.retain(|m| opts.paths.iter().any(|p| m.path.starts_with(p)));
            }
            Ok(rows)
        }
        async fn files(&self, _r: &Path, _o: FilesOptions) -> Result<Vec<FileEntry>> {
            unreachable!()
        }
        async fn outline(&self, _r: &Path, path: &str) -> Result<Vec<SymbolOutline>> {
            if path == "src/medium.ts" {
                return Ok(vec![SymbolOutline {
                    name: "processOrder".into(),
                    kind: "function".into(),
                    start_line: 1,
                    end_line: 65,
                    signature: None,
                }]);
            }
            if path == "src/huge.ts" {
                return Ok(vec![SymbolOutline {
                    name: "HugeClass".into(),
                    kind: "class".into(),
                    start_line: 1,
                    end_line: 300,
                    signature: None,
                }]);
            }
            Ok(Vec::new())
        }
        async fn read(&self, _r: &Path, path: &str, start: usize, end: usize) -> Result<String> {
            if path == "src/small.ts" && start == 10 {
                return Ok(
                        "export function addTax(n: number) {\n  const rate = 0.1;\n  const fee = n * rate;\n  return n + fee;\n}"
                            .into(),
                    );
            }
            if path == "src/medium.ts" {
                let body = (start..=end)
                    .map(|n| {
                        if n == 1 {
                            "export function processOrder() {".to_string()
                        } else if n == end {
                            "}".to_string()
                        } else {
                            format!("  const step{n} = {n};")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                return Ok(body);
            }
            Ok(["  // caller line"; 9].join("\n"))
        }
        async fn read_symbol(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _sl: Option<usize>,
            _ml: Option<usize>,
        ) -> Result<ReadSymbolResult> {
            unreachable!()
        }
        async fn status(&self, _r: &Path) -> Result<IndexStatus> {
            unreachable!()
        }
        async fn lsp_refs(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _l: usize,
        ) -> Result<Vec<RegexMatch>> {
            unreachable!()
        }
        async fn lsp_def(&self, _r: &Path, _p: &str, _s: &str) -> Result<Vec<SearchHit>> {
            unreachable!()
        }
        async fn edit_symbol(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _b: &str,
            _sl: Option<usize>,
        ) -> Result<LspEditResult> {
            unreachable!()
        }
        async fn lsp_diag(
            &self,
            _r: &Path,
            _p: Vec<String>,
            _o: DiagOptions,
        ) -> Result<Vec<DiagnosticItem>> {
            unreachable!()
        }
        async fn lsp_rename(
            &self,
            _r: &Path,
            _p: &str,
            _s: &str,
            _n: &str,
            _line: Option<usize>,
        ) -> Result<LspRenameResult> {
            unreachable!()
        }
        async fn lsp_hover(&self, _r: &Path, _p: &str, _s: &str) -> Result<Option<String>> {
            unreachable!()
        }
        async fn repo_map(&self, _r: &Path, _o: RepoMapOptions) -> Result<RepoMapResult> {
            unreachable!()
        }
        async fn verify(&self, _r: &Path, _o: VerifyOptions) -> Result<VerifyResult> {
            unreachable!()
        }
        async fn patch(
            &self,
            _r: &Path,
            _p: &str,
            _o: &str,
            _n: &str,
            _po: PatchOptions,
        ) -> Result<PatchResult> {
            unreachable!()
        }
        async fn git_diff(&self, _r: &Path, _o: GitDiffOptions) -> Result<GitDiffResult> {
            unreachable!()
        }
        async fn git_recent(&self, _r: &Path, _o: GitRecentOptions) -> Result<Vec<GitCommitEntry>> {
            unreachable!()
        }
    }

    let dir = tempfile::TempDir::new().unwrap();
    let runner = SandboxRunner::new(
        Arc::new(SmartInlineBackend),
        dir.path().to_path_buf(),
        SandboxConfig {
            max_output_bytes: 9500,
            ..SandboxConfig::default()
        },
    );

    let s_out = runner
        .search_direct(DirectSearchOpts {
            query: "tax calculation".into(),
            ..DirectSearchOpts::default()
        })
        .await
        .unwrap();
    assert!(
        s_out.contains("12 |   const fee = n * rate;"),
        "s_out={s_out}"
    );
    assert!(
        s_out.contains("42 |   const step42 = 42;"),
        "expected cascade fill for 65L hit: s_out={s_out}"
    );
    assert!(
        s_out.contains("./src/huge.ts:1-200 (200L) [hugeImporter]"),
        "s_out={s_out}"
    );
    assert!(
        !s_out.contains("export function hugeImporter()"),
        "oversized hit must stay pointer-only with no loose snippet: s_out={s_out}"
    );
    assert!(!s_out.contains("[truncated:"), "s_out={s_out}");

    let s_no_inline = runner
        .search_direct(DirectSearchOpts {
            query: "tax calculation".into(),
            inline_max_lines: Some(0),
            ..DirectSearchOpts::default()
        })
        .await
        .unwrap();
    assert!(s_no_inline.contains("./src/small.ts:10-14 (5L) [addTax] (98.0%)"));
    assert!(
        !s_no_inline.contains("```"),
        "--no-inline default must return pointers only: s_no_inline={s_no_inline}"
    );

    let g_out = runner
        .grep_direct(DirectGrepOpts {
            pattern: Some("addTax".into()),
            ..DirectGrepOpts::default()
        })
        .await
        .unwrap();
    assert!(
        g_out.contains(":10-14 (5L) [function addTax]"),
        "g_out={g_out}"
    );
    assert!(g_out.contains("13 |   return n + fee;"), "g_out={g_out}");
    assert!(
        g_out.contains("42 |   const step42 = 42;"),
        "expected cascade fill for 65L regex def: g_out={g_out}"
    );
    assert!(
        g_out.contains(":1-200 (200L) [function hugeImporter]"),
        "g_out={g_out}"
    );
    assert!(!g_out.contains("caller line"), "g_out={g_out}");
    assert!(!g_out.contains("[truncated:"), "g_out={g_out}");

    let capped_out = runner
        .grep_direct(DirectGrepOpts {
            pattern: Some("addTax".into()),
            inline_max_lines: Some(30),
            ..DirectGrepOpts::default()
        })
        .await
        .unwrap();
    assert!(capped_out.contains("13 |   return n + fee;"));
    assert!(!capped_out.contains("const step42"));

    let sweep_out = runner
        .grep_direct(DirectGrepOpts {
            pattern: Some("wide_sweep".into()),
            ..DirectGrepOpts::default()
        })
        .await
        .unwrap();
    assert!(
        !sweep_out.contains("// caller line"),
        "sweep_out={sweep_out}"
    );

    let disabled_out = runner
        .grep_direct(DirectGrepOpts {
            pattern: Some("addTax".into()),
            inline_max_lines: Some(0),
            ..DirectGrepOpts::default()
        })
        .await
        .unwrap();
    assert!(
        !disabled_out.contains("13 -   return n + fee;"),
        "disabled={disabled_out}"
    );

    let multi_path_out = runner
        .grep_direct(DirectGrepOpts {
            pattern: Some("addTax".into()),
            paths: vec!["src/small.ts".into(), "src/huge.ts".into()],
            ..DirectGrepOpts::default()
        })
        .await
        .unwrap();
    assert!(multi_path_out.contains("src/small.ts"));
    assert!(multi_path_out.contains("src/huge.ts"));
    assert!(!multi_path_out.contains("src/medium.ts"));
}

#[tokio::test]
async fn codemode_truncation_warnings_fire_for_read_refs_diag_and_outline() {
    struct TruncBackend;

    #[async_trait]
    impl SandboxBackend for TruncBackend {
        async fn search(
            &self,
            _root: &Path,
            _query: &str,
            _opts: SearchOptions,
        ) -> Result<Vec<SearchHit>> {
            Ok(vec![])
        }
        async fn regex(
            &self,
            _root: &Path,
            _pattern: &str,
            _opts: RegexOptions,
        ) -> Result<Vec<RegexMatch>> {
            Ok(vec![])
        }
        async fn files(&self, _root: &Path, _opts: FilesOptions) -> Result<Vec<FileEntry>> {
            Ok(vec![])
        }
        async fn outline(&self, _root: &Path, path: &str) -> Result<Vec<SymbolOutline>> {
            Ok(vec![SymbolOutline {
                name: format!("sym_{path}"),
                kind: "function".into(),
                start_line: 1,
                end_line: 2,
                signature: None,
            }])
        }
        async fn read(
            &self,
            _root: &Path,
            _path: &str,
            start_line: usize,
            end_line: usize,
        ) -> Result<String> {
            Ok((start_line..=end_line.min(200))
                .map(|i| format!("line {i}"))
                .collect::<Vec<_>>()
                .join("\n"))
        }
        async fn read_symbol(
            &self,
            _root: &Path,
            path: &str,
            symbol: &str,
            _start_line: Option<usize>,
            _max_lines: Option<usize>,
        ) -> Result<ReadSymbolResult> {
            Ok(ReadSymbolResult {
                path: path.into(),
                symbol: symbol.into(),
                kind: "function".into(),
                start: 1,
                end: 150,
                total_lines: 180,
                truncated: true,
                content: "fn x() {}".into(),
            })
        }
        async fn status(&self, _root: &Path) -> Result<IndexStatus> {
            Ok(IndexStatus {
                ready: true,
                model: "m".into(),
                dimensions: 768,
                indexed_files: 1,
                indexed_chunks: 1,
                index_size_bytes: 1024,
                stale_files: 0,
                unsupported_model: false,
            })
        }
        async fn lsp_refs(
            &self,
            _root: &Path,
            path: &str,
            _symbol: &str,
            limit: usize,
        ) -> Result<Vec<RegexMatch>> {
            Ok((1..=limit)
                .map(|i| RegexMatch {
                    path: path.into(),
                    line: i,
                    column: 1,
                    text: format!("call_{i}()"),
                    before: vec![],
                    after: vec![],
                    symbol: None,
                    symbol_kind: None,
                    symbol_range: None,
                })
                .collect())
        }
        async fn lsp_def(
            &self,
            _root: &Path,
            _path: &str,
            _symbol: &str,
        ) -> Result<Vec<SearchHit>> {
            Ok(vec![])
        }
        async fn lsp_hover(
            &self,
            _root: &Path,
            _path: &str,
            _symbol: &str,
        ) -> Result<Option<String>> {
            Ok(None)
        }
        async fn lsp_diag(
            &self,
            _root: &Path,
            _paths: Vec<String>,
            opts: DiagOptions,
        ) -> Result<Vec<DiagnosticItem>> {
            let n = if opts.limit == 0 { 50 } else { opts.limit };
            Ok((1..=n)
                .map(|i| DiagnosticItem {
                    path: "src/a.rs".into(),
                    line: i,
                    col: 1,
                    severity: "error".into(),
                    code: None,
                    message: format!("err {i}"),
                })
                .collect())
        }
        async fn edit_symbol(
            &self,
            _root: &Path,
            _path: &str,
            _symbol: &str,
            _new_body: &str,
            _start_line: Option<usize>,
        ) -> Result<LspEditResult> {
            anyhow::bail!("unused")
        }
        async fn lsp_rename(
            &self,
            _root: &Path,
            _path: &str,
            _symbol: &str,
            _new_name: &str,
            _line: Option<usize>,
        ) -> Result<LspRenameResult> {
            anyhow::bail!("unused")
        }
        async fn patch(
            &self,
            _root: &Path,
            _path: &str,
            _old_text: &str,
            _new_text: &str,
            _opts: PatchOptions,
        ) -> Result<PatchResult> {
            anyhow::bail!("unused")
        }
        async fn repo_map(&self, _root: &Path, _opts: RepoMapOptions) -> Result<RepoMapResult> {
            anyhow::bail!("unused")
        }
        async fn verify(&self, _root: &Path, _opts: VerifyOptions) -> Result<VerifyResult> {
            anyhow::bail!("unused")
        }
        async fn git_diff(&self, _root: &Path, _opts: GitDiffOptions) -> Result<GitDiffResult> {
            anyhow::bail!("unused")
        }
        async fn git_recent(
            &self,
            _root: &Path,
            _opts: GitRecentOptions,
        ) -> Result<Vec<GitCommitEntry>> {
            anyhow::bail!("unused")
        }
    }

    let dir = tempfile::TempDir::new().unwrap();
    let runner = SandboxRunner::new(
        Arc::new(TruncBackend),
        dir.path().to_path_buf(),
        SandboxConfig::default(),
    );

    // 1. smg.read default (1..150) on a 200-line file warns that more lines exist after 150.
    let read_out = runner
        .execute(r#"return await smg.read("big.rs");"#)
        .await
        .unwrap();
    assert!(
        read_out.contains("more lines after 150; next line 151"),
        "read_out={read_out}"
    );

    // 2. smg.read explicit oversized range warns with next line.
    let read_big = runner
        .execute(r#"return await smg.read("big.rs", 1, 200);"#)
        .await
        .unwrap();
    assert!(
        read_big.contains("truncated to 150 lines; pass smaller range; next line 151"),
        "read_big={read_big}"
    );

    // 3. smg.refs warns when hitting default limit (25).
    let refs_out = runner
        .execute(r#"return await smg.refs("src/a.rs", "foo");"#)
        .await
        .unwrap();
    assert!(
        refs_out.contains("warn: smg.refs reached limit 25 for src/a.rs:foo"),
        "refs_out={refs_out}"
    );

    // 4. smg.diag warns for BOTH >25 paths AND hitting limit (25).
    let paths_js = (1..=28)
        .map(|i| format!("\"src/f{i}.rs\""))
        .collect::<Vec<_>>()
        .join(", ");
    let diag_out = runner
        .execute(&format!(r#"return await smg.diag([{paths_js}]);"#))
        .await
        .unwrap();
    assert!(
        diag_out.contains("warn: smg.diag processed first 25 of 28 paths (3 skipped)"),
        "diag_out={diag_out}"
    );
    assert!(
        diag_out.contains("warn: smg.diag reached limit 25"),
        "diag_out={diag_out}"
    );

    // 5. smg.outline warns when >25 paths.
    let outline_out = runner
        .execute(&format!(r#"return await smg.outline([{paths_js}]);"#))
        .await
        .unwrap();
    assert!(
        outline_out.contains("warn: smg.outline processed first 25 of 28 paths (3 skipped)"),
        "outline_out={outline_out}"
    );
    assert!(
        outline_out.starts_with("warn: smg.outline processed first 25 of 28 paths (3 skipped)\n\n"),
        "outline warning must precede result: {outline_out}"
    );

    // 6. Warnings survive tail truncation when the script output exceeds 24 KB.
    let huge_refs_out = runner
        .execute(r#"const r = await smg.refs("src/a.rs", "foo"); return { refs: r, pad: "x".repeat(30000) };"#)
        .await
        .unwrap();
    assert!(
        huge_refs_out.len() <= smgrep_core::DEFAULT_MAX_OUTPUT_BYTES,
        "expected <= 24 KB, got {}",
        huge_refs_out.len()
    );
    assert!(
        huge_refs_out.contains("[truncated:"),
        "expected truncation notice"
    );
    assert!(
        huge_refs_out.starts_with("warn: smg.refs reached limit 25 for src/a.rs:foo"),
        "warning must appear before truncated >24KB result: {:?}",
        &huge_refs_out[..huge_refs_out.len().min(160)]
    );
}

#[tokio::test]
async fn skill_codemode_example_runs_on_real_repo_file() {
    struct RepoReadBackend;

    #[async_trait]
    impl SandboxBackend for RepoReadBackend {
        async fn search(&self, _: &Path, _: &str, _: SearchOptions) -> Result<Vec<SearchHit>> {
            Ok(vec![])
        }
        async fn regex(&self, _: &Path, _: &str, _: RegexOptions) -> Result<Vec<RegexMatch>> {
            Ok(vec![])
        }
        async fn files(&self, _: &Path, _: FilesOptions) -> Result<Vec<FileEntry>> {
            Ok(vec![])
        }
        async fn outline(&self, root: &Path, path: &str) -> Result<Vec<SymbolOutline>> {
            let text = std::fs::read_to_string(root.join(path))?;
            let lang = smgrep_engine::language::Language::from_path(Path::new(path));
            smgrep_engine::outline::extract_outline_from_str(lang, &text)
        }
        async fn read(&self, root: &Path, path: &str, start: usize, end: usize) -> Result<String> {
            smgrep_engine::read::read_lines(root, path, start, end)
        }
        async fn read_symbol(
            &self,
            root: &Path,
            path: &str,
            sym: &str,
            start: Option<usize>,
            max_lines: Option<usize>,
        ) -> Result<ReadSymbolResult> {
            smgrep_engine::read::read_symbol(root, path, sym, start, max_lines)
        }
        async fn status(&self, _: &Path) -> Result<IndexStatus> {
            Ok(IndexStatus {
                ready: false,
                model: "m".into(),
                dimensions: 768,
                indexed_files: 0,
                indexed_chunks: 0,
                index_size_bytes: 0,
                stale_files: 0,
                unsupported_model: false,
            })
        }
        async fn lsp_refs(
            &self,
            root: &Path,
            path: &str,
            sym: &str,
            limit: usize,
        ) -> Result<Vec<RegexMatch>> {
            // Simple literal scan in repo crate so test stays deterministic with zero LSP daemon overhead.
            let text = std::fs::read_to_string(root.join(path))?;
            Ok(text
                .lines()
                .enumerate()
                .filter(|(_, l)| l.contains(sym))
                .take(limit)
                .map(|(i, l)| RegexMatch {
                    path: path.into(),
                    line: i + 1,
                    column: 1,
                    text: l.trim().to_string(),
                    before: vec![],
                    after: vec![],
                    symbol: None,
                    symbol_kind: None,
                    symbol_range: None,
                })
                .collect())
        }
        async fn lsp_def(&self, _: &Path, _: &str, _: &str) -> Result<Vec<SearchHit>> {
            Ok(vec![])
        }
        async fn lsp_hover(&self, _: &Path, _: &str, _: &str) -> Result<Option<String>> {
            Ok(None)
        }
        async fn lsp_diag(
            &self,
            _: &Path,
            _: Vec<String>,
            _: DiagOptions,
        ) -> Result<Vec<DiagnosticItem>> {
            Ok(vec![])
        }
        async fn edit_symbol(
            &self,
            _: &Path,
            _: &str,
            _: &str,
            _: &str,
            _: Option<usize>,
        ) -> Result<LspEditResult> {
            anyhow::bail!("unused")
        }
        async fn lsp_rename(
            &self,
            _: &Path,
            _: &str,
            _: &str,
            _: &str,
            _: Option<usize>,
        ) -> Result<LspRenameResult> {
            anyhow::bail!("unused")
        }
        async fn patch(
            &self,
            _: &Path,
            _: &str,
            _: &str,
            _: &str,
            _: PatchOptions,
        ) -> Result<PatchResult> {
            anyhow::bail!("unused")
        }
        async fn repo_map(&self, _: &Path, _: RepoMapOptions) -> Result<RepoMapResult> {
            anyhow::bail!("unused")
        }
        async fn verify(&self, _: &Path, _: VerifyOptions) -> Result<VerifyResult> {
            anyhow::bail!("unused")
        }
        async fn git_diff(&self, _: &Path, _: GitDiffOptions) -> Result<GitDiffResult> {
            anyhow::bail!("unused")
        }
        async fn git_recent(&self, _: &Path, _: GitRecentOptions) -> Result<Vec<GitCommitEntry>> {
            anyhow::bail!("unused")
        }
    }

    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf();
    let runner = SandboxRunner::new(Arc::new(RepoReadBackend), ws_root, SandboxConfig::default());
    let out = runner
        .execute(
            r#"
const syms = await smg.outline('crates/smgrep-engine/src/brief.rs');
const f = syms.find(s => s.name === 'compute_min_window');
return {
  code: await smg.read('crates/smgrep-engine/src/brief.rs', f.start, f.end),
  refs: await smg.refs('crates/smgrep-engine/src/brief.rs', f.name, { limit: 100 }),
};
"#,
        )
        .await
        .unwrap();
    assert!(out.contains("pub fn compute_min_window("), "out={out}");
    assert!(
        out.contains("crates/smgrep-engine/src/brief.rs"),
        "out={out}"
    );
}

#[tokio::test]
async fn p1_17_cli_hybrid_allowlist_blocks_unadvertised_methods_and_keeps_internal_hover() {
    let dir = tempfile::TempDir::new().unwrap();
    let cfg = SandboxConfig {
        allowed_methods: Some(CLI_HYBRID_ALLOWED_METHODS.to_vec()),
        ..SandboxConfig::default()
    };
    let runner = SandboxRunner::new(Arc::new(MockBackend), dir.path().to_path_buf(), cfg);

    for blocked_script in [
        r#"return await smg.search("auth");"#,
        r#"return await smg.lookup("auth");"#,
        r#"return await smg.regex("auth");"#,
        r#"return await smg.files();"#,
        r#"return await smg.repoMap();"#,
        r#"return await smg.outline("src/a.rs");"#,
        r#"return await smg.read("src/a.rs", 1, 5);"#,
        r#"return await smg.read("src/a.rs", "fn_a");"#,
        r#"return await smg.status();"#,
        r#"return await smg.hover("src/a.rs", "fn_a");"#,
        r#"return await smg.verify();"#,
        r#"return await smg.diff();"#,
        r#"return await smg.recent();"#,
    ] {
        let err = runner
            .execute(blocked_script)
            .await
            .expect_err(&format!("expected blocked: {blocked_script}"))
            .to_string();
        assert!(err.contains("not allowed"), "err={err}");
    }

    // `smg.def` must still succeed and enrich internally via backend.lsp_hover.
    let def_out = runner
        .execute(r#"return await smg.def("src/a.rs", "read_lines");"#)
        .await
        .unwrap();
    assert!(def_out.contains("read_lines"), "def_out={def_out}");

    let edit_out = runner
        .execute(r#"return await smg.edit("src/a.rs", "read_lines", "fn read_lines() {}");"#)
        .await
        .unwrap();
    assert!(edit_out.contains("edited src/a.rs"), "edit_out={edit_out}");

    let patch_out = runner
        .execute(r#"return await smg.edit("src/a.rs", { oldText: "a", newText: "b" });"#)
        .await
        .unwrap();
    assert!(patch_out.contains("src/a.rs"), "patch_out={patch_out}");
}
