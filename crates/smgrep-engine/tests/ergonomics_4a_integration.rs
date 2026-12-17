//! Testes de integração da Etapa 4A endurecida (AI Ergonomics):
//! - `smg.patch`: erro em `oldText` vazio; bloqueio rígido em `.git/hooks/pre-commit`,
//!   `.smgrep/manifest.json` e `.env`; preservação real de UTF-8 BOM + CRLF (`\r\n`) com
//!   `oldText` em LF; preservação de permissões Unix (`0o755`); detecção de modificação
//!   concorrente anti-TOCTOU; alerta Tree-sitter (`syntaxErrorsDelta`); substituição única,
//!   ambígua com linhas, `replaceAll: true`, 0 matches, escrita atômica e reindexação imediata.
//! - `smg.edit` nativo via Tree-sitter: substituição sem `serena` instalado/configurado (zero
//!   processo LSP), desambiguação por `startLine` para símbolos homônimos, erro `Available:`
//!   em símbolo inexistente, alerta `syntaxErrorsDelta` e reindexação incremental imediata.
//! - `suggest.rs`: `Closest:` nunca sugere `.env`, `.git/*` ou arquivos ignorados e nunca roda
//!   em `../`.
//! - `smg.diag` (com diagnósticos, filtro de severidade e `0 diagnostics`) e `smg.rename` via
//!   mock MCP stdio do Serena, com zero vazamento de onboarding e `lsp_idle_secs`.

use anyhow::Result;
use smgrep_core::{DiagOptions, PatchOptions, SearchOptions};
use smgrep_engine::daemon::{
    is_pid_alive, start_daemon, DaemonClient, DaemonConfig, IndexRequest, ModelPool,
};
use smgrep_engine::embedder::Embedder;
use smgrep_engine::lsp::LspBridgeConfig;
use smgrep_engine::patch::patch_file_with_hook;
use smgrep_engine::reranker::Reranker;
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;

struct HashEmbedder {
    model_id: String,
    dims: usize,
}

impl Embedder for HashEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn dimensions(&self) -> usize {
        self.dims
    }
    fn embed_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for t in texts {
            let mut vec = vec![0.0f32; self.dims];
            for tok in t.split(|c: char| !c.is_alphanumeric() && c != '_') {
                let lower = tok.to_lowercase();
                if lower.len() < 2 {
                    continue;
                }
                let mut h: usize = 5381;
                for b in lower.bytes() {
                    h = h.wrapping_mul(33).wrapping_add(b as usize);
                }
                vec[h % self.dims] += 1.0;
            }
            let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 0.0 {
                for v in &mut vec {
                    *v /= norm;
                }
            } else {
                vec[0] = 1.0;
            }
            out.push(vec);
        }
        Ok(out)
    }
    fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        Ok(self.embed_documents(&[query.to_string()])?.pop().unwrap())
    }
}

struct DummyReranker;
impl Reranker for DummyReranker {
    fn rerank(&mut self, _query: &str, docs: &[String]) -> Result<Vec<(usize, f32)>> {
        Ok((0..docs.len())
            .map(|i| (i, 1.0 - i as f32 * 0.01))
            .collect())
    }
}

fn mock_pool() -> Arc<ModelPool> {
    Arc::new(ModelPool::with_factories(
        Arc::new(|id: &str| {
            Ok(Box::new(HashEmbedder {
                model_id: id.to_string(),
                dims: 32,
            }) as Box<dyn Embedder>)
        }),
        Arc::new(|| Ok(Box::new(DummyReranker) as Box<dyn Reranker>)),
    ))
}

#[tokio::test]
async fn patch_single_ambiguous_replace_all_missing_traversal_and_immediate_reindex() {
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
    let cfg = DaemonConfig {
        port: 0,
        runtime_dir: rt_dir.path().to_path_buf(),
        daemon_idle_secs: 0,
        ..DaemonConfig::default()
    };

    let running = start_daemon(cfg, mock_pool()).await.unwrap();
    let client = DaemonClient::from_info(&running.info);

    client
        .index(&IndexRequest {
            root: ws.clone(),
            model: Some("mxbai-xsmall".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();

    // 0. oldText vazio -> erro explícito
    let err_empty = client
        .patch(&ws, file_rel, "", "anything", PatchOptions::default())
        .await
        .unwrap_err();
    assert!(
        err_empty.to_string().contains("oldText"),
        "Erro esperado para oldText vazio: {err_empty}"
    );

    // 1. Ambiguous match (>1) sem replaceAll -> lista números de linha (2, 3)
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
        "Erro ambíguo inesperado: {msg_amb}"
    );

    // 2. replaceAll: true -> substitui todas as ocorrências atomicamente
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

    // 3. 0 matches -> sugere linha mais parecida + smg.read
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
        "Erro de 0 matches inesperado: {msg_zero}"
    );

    // 4. Path traversal -> recusa seca SEM sugestões (nunca "Closest:")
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
        "Path traversal must not suggest files: {msg_trav}"
    );

    // 5. Substituição única inserindo novo símbolo e verificando reindexação imediata no search!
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
        "Reindexação imediata após smg.patch deveria encontrar o novo símbolo: {hits:?}"
    );

    // 6. Autocorreção de arquivo inexistente dentro do workspace (Closest:)
    let err_read = client.read(&ws, "src/read.rs", 1, 5).await.unwrap_err();
    let msg_read = err_read.to_string();
    assert!(
        msg_read.contains("File not found: src/read.rs")
            && msg_read.contains("Closest:")
            && msg_read.contains("crates/core/src/read.rs"),
        "Erro autocorretivo esperado em read: {msg_read}"
    );

    // Never suggest Closest: on ../ traversal read either
    let err_read_trav = client.read(&ws, "../secret.txt", 1, 5).await.unwrap_err();
    assert!(
        err_read_trav.to_string().contains("Access denied")
            && !err_read_trav.to_string().contains("Closest:")
    );

    // 7. Autocorreção de símbolo inexistente (Available: via Tree-sitter, sem precisar do Serena)
    let err_sym = client
        .lsp_def(&ws, file_rel, "readLines")
        .await
        .unwrap_err();
    let msg_sym = err_sym.to_string();
    assert!(
        msg_sym.contains("Symbol 'readLines' not found")
            && msg_sym.contains("Available:")
            && msg_sym.contains("read_lines (1-5)"),
        "Erro autocorretivo de símbolo esperado: {msg_sym}"
    );

    running.trigger_shutdown();
    let _ = running.join_handle.await;
}

#[tokio::test]
async fn patch_hardening_protected_paths_bom_crlf_perms_toctou_syntax_and_suggest_exclusions() {
    let ws = TempDir::new().unwrap();
    std::fs::create_dir_all(ws.path().join(".git/hooks")).unwrap();
    std::fs::create_dir_all(ws.path().join(".smgrep")).unwrap();
    std::fs::create_dir_all(ws.path().join("node_modules/.bin")).unwrap();
    std::fs::create_dir_all(ws.path().join("src")).unwrap();
    std::fs::create_dir_all(ws.path().join("ignored_dir")).unwrap();

    // .gitignore ignorando ignored_dir/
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

    // Arquivo com UTF-8 BOM + CRLF (\r\n)
    let crlf_path = ws.path().join("src/win.rs");
    let mut bom_crlf = vec![0xEF, 0xBB, 0xBF];
    bom_crlf.extend_from_slice(b"pub fn greet() -> &'static str {\r\n    \"hello\"\r\n}\r\n");
    std::fs::write(&crlf_path, &bom_crlf).unwrap();

    // Arquivo executável Unix (0o755)
    let script_path = ws.path().join("src/run.sh");
    std::fs::write(&script_path, "#!/bin/sh\necho old\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let rt_dir = TempDir::new().unwrap();
    let cfg = DaemonConfig {
        port: 0,
        runtime_dir: rt_dir.path().to_path_buf(),
        daemon_idle_secs: 0,
        ..DaemonConfig::default()
    };
    let running = start_daemon(cfg, mock_pool()).await.unwrap();
    let client = DaemonClient::from_info(&running.info);

    // 1. Bloqueio rígido de escrita em .git/**, .smgrep/**, node_modules/**, .smgrep.toml, .smgrepignore e .env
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
            "Should block write to {protected}, got: {msg}"
        );
    }

    // 2. Preservação real de UTF-8 BOM + CRLF quando oldText chega em LF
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
        "UTF-8 BOM deveria ser preservado"
    );
    let after_str = std::str::from_utf8(&after_bytes[3..]).unwrap();
    assert_eq!(
        after_str, "pub fn greet() -> &'static str {\r\n    \"world\"\r\n}\r\n",
        "CRLF deveria ser preservado intacto"
    );

    // 3. Preservação de permissões Unix (0o755)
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
        assert_eq!(
            mode, 0o755,
            "Permissão executável 0o755 deveria ser preservada"
        );
    }

    // 4. Detecção de modificação concorrente (anti-TOCTOU) via patch_file_with_hook
    let target_for_hook = ws.path().join("src/visible.rs");
    let toctou_err = patch_file_with_hook(
        ws.path(),
        "src/visible.rs",
        "1",
        "2",
        &PatchOptions::default(),
        |_| {
            std::fs::write(&target_for_hook, "pub fn ok() -> usize { 999 }\n").unwrap();
        },
    )
    .unwrap_err();
    assert!(
        toctou_err.to_string().contains("anti-TOCTOU"),
        "Deveria detectar modificação concorrente (TOCTOU): {toctou_err}"
    );
    // Conteúdo concorrente não foi sobrescrito
    assert_eq!(
        std::fs::read_to_string(&target_for_hook).unwrap(),
        "pub fn ok() -> usize { 999 }\n"
    );

    // 5. Alerta Tree-sitter quando patch introduz erro de sintaxe (syntax_errors_delta > 0)
    let res_broken = client
        .patch(
            ws.path(),
            "src/visible.rs",
            "pub fn ok() -> usize { 999 }",
            "pub fn ok( -> usize { {{{",
            PatchOptions::default(),
        )
        .await
        .unwrap();
    assert!(res_broken.ok);
    assert!(
        res_broken.syntax_errors_delta > 0,
        "Deveria detectar aumento de nós ERROR no Tree-sitter, recebeu delta=0"
    );

    // 6. suggest.rs NUNCA sugere .env, .git/* ou arquivos ignorados no .gitignore
    for probe in [".en", "pre-commi", "secret_note.rs"] {
        let err = client.read(ws.path(), probe, 1, 5).await.unwrap_err();
        let msg = err.to_string();
        let suggestions_part = msg.split("Closest:").nth(1).unwrap_or("");
        assert!(
            !suggestions_part.contains(".env")
                && !suggestions_part.contains("pre-commit")
                && !suggestions_part.contains("secret_notes.rs")
                && !suggestions_part.contains("ignored_dir"),
            "suggest.rs vazou arquivo protegido/ignorado para probe '{probe}': {msg}"
        );
    }

    running.trigger_shutdown();
    let _ = running.join_handle.await;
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
    let cfg = DaemonConfig {
        port: 0,
        runtime_dir: rt_dir.path().to_path_buf(),
        daemon_idle_secs: 0,
        // Serena propositalmente INEXISTENTE para provar 100% de independência de Python/LSP em smg.edit
        lsp: LspBridgeConfig {
            command: "serena-definitely-not-installed-for-4a-test".into(),
            args: vec![],
            idle_secs: 60,
            call_timeout_secs: 5,
        },
        ..DaemonConfig::default()
    };

    let running = start_daemon(cfg, mock_pool()).await.unwrap();
    let client = DaemonClient::from_info(&running.info);

    client
        .index(&IndexRequest {
            root: ws.path().to_path_buf(),
            model: Some("mxbai-xsmall".into()),
            force: false,
            switch_model: false,
        })
        .await
        .unwrap();

    // 1. Símbolo único substituído nativamente sem Serena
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
    // Zero sessão LSP foi aberta!
    assert!(client
        .health()
        .await
        .unwrap()
        .active_lsp_sessions
        .is_empty());

    // Reindexação incremental imediata após smg.edit nativo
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
        "smg.edit nativo deveria reindexar o arquivo imediatamente: {hits:?}"
    );

    // 2. Símbolo homônimo (`build`) sem startLine -> erro claro listando linhas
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
        "Deveria pedir desambiguação por startLine: {msg_amb}"
    );

    // 3. Desambiguação por startLine (Beta::build começa na linha 10)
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
        "Alpha::build não deveria ter sido alterado"
    );
    assert!(
        content.contains("200"),
        "Beta::build deveria ter sido alterado para 200"
    );

    // 4. Símbolo inexistente -> erro autocorretivo com Available: ...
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
        "Erro autocorretivo esperado em smg.edit: {msg_missing}"
    );

    // 5. Novo corpo com erro de sintaxe -> syntax_errors_delta > 0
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
        "smg.edit nativo deveria reportar syntax_errors_delta > 0"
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

const MOCK_SERENA_4A_PY: &str = r#"
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    method = req.get("method")
    req_id = req.get("id")
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "mock-serena-4a", "version": "1.0"}
        }}) + "\n")
        sys.stdout.flush()
    elif method == "tools/call":
        name = req["params"]["name"]
        args = req["params"].get("arguments", {})
        if name == "activate_project":
            text = "SERENA_ONBOARDING_BANNER: Welcome! Facades: s.lsp, s.fs"
        elif name == "get_diagnostics_for_file":
            rel = args.get("relative_path", "")
            if "clean" in rel:
                text = json.dumps({})
            else:
                text = json.dumps({
                    "broken_fn": [
                        {
                            "severity": "Error",
                            "code": "E0308",
                            "message": "mismatched types: expected usize, found &str",
                            "range": {"start": {"line": 1, "character": 4}}
                        },
                        {
                            "severity": "Warning",
                            "code": "unused_variables",
                            "message": "unused variable: tmp",
                            "range": {"start": {"line": 2, "character": 8}}
                        }
                    ]
                })
        elif name == "rename_symbol":
            text = json.dumps({
                "edits": [
                    {"path": args.get("relative_path", "src/lib.rs"), "count": 1},
                    {"path": "src/main.rs", "count": 3}
                ]
            })
        else:
            text = json.dumps([])
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": text}]}
        }) + "\n")
        sys.stdout.flush()
"#;

#[tokio::test]
async fn serena_diag_rename_zero_onboarding_leak_and_idle_shutdown() {
    let ws = TempDir::new().unwrap();
    let rt = TempDir::new().unwrap();
    std::fs::create_dir_all(ws.path().join("src")).unwrap();
    std::fs::write(
        ws.path().join("src/broken.rs"),
        "pub fn broken_fn() -> usize {\n    \"oops\"\n}\n",
    )
    .unwrap();
    std::fs::write(
        ws.path().join("src/clean.rs"),
        "pub fn clean_fn() -> usize { 1 }\n",
    )
    .unwrap();

    let mock_py = rt.path().join("mock_serena_4a.py");
    std::fs::write(&mock_py, MOCK_SERENA_4A_PY).unwrap();

    let py_cmd = if std::process::Command::new("python3")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        "python3"
    } else {
        "python"
    };

    let cfg = DaemonConfig {
        port: 0,
        runtime_dir: rt.path().to_path_buf(),
        daemon_idle_secs: 0,
        idle_check_interval_ms: 100,
        lsp: LspBridgeConfig {
            command: py_cmd.into(),
            args: vec!["-u".into(), mock_py.to_string_lossy().to_string()],
            idle_secs: 1,
            call_timeout_secs: 15,
        },
        ..DaemonConfig::default()
    };

    let running = start_daemon(cfg, mock_pool()).await.unwrap();
    let client = DaemonClient::from_info(&running.info);

    // 1. smg.diag com diagnósticos + filtro de severidade
    let diags = client
        .lsp_diag(
            ws.path(),
            vec!["src/broken.rs".into()],
            DiagOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(diags.len(), 2);
    assert_eq!(diags[0].path, "src/broken.rs");
    assert_eq!(diags[0].line, 2);
    assert_eq!(diags[0].severity, "error");
    assert_eq!(diags[0].code.as_deref(), Some("E0308"));
    assert!(!diags[0].message.contains("SERENA_ONBOARDING"));

    let only_err = client
        .lsp_diag(
            ws.path(),
            vec!["src/broken.rs".into()],
            DiagOptions {
                severity: Some("error".into()),
                limit: 10,
            },
        )
        .await
        .unwrap();
    assert_eq!(only_err.len(), 1);
    assert_eq!(only_err[0].severity, "error");

    // 2. smg.diag limpo -> 0 diagnostics
    let clean_diags = client
        .lsp_diag(
            ws.path(),
            vec!["src/clean.rs".into()],
            DiagOptions::default(),
        )
        .await
        .unwrap();
    assert!(clean_diags.is_empty());

    // 3. smg.rename
    let ren = client
        .lsp_rename(ws.path(), "src/clean.rs", "clean_fn", "tidy_fn", None)
        .await
        .unwrap();
    assert!(ren.ok);
    assert_eq!(ren.symbol, "clean_fn");
    assert_eq!(ren.new_name, "tidy_fn");
    assert_eq!(ren.files_changed, 2);
    assert_eq!(ren.edits[0].path, "src/clean.rs");
    assert_eq!(ren.edits[1].path, "src/main.rs");
    assert_eq!(ren.edits[1].count, 3);

    // 4. Idle shutdown encerra o PID real do mock Serena após lsp_idle_secs (1 s)
    let pids = running.state.lsp_manager().active_pids().await;
    assert_eq!(pids.len(), 1);
    let serena_pid = pids[0];
    assert!(is_pid_alive(serena_pid));

    tokio::time::sleep(Duration::from_millis(1600)).await;
    assert!(
        running.state.lsp_manager().active_pids().await.is_empty(),
        "Sessão LSP deveria expirar após lsp_idle_secs"
    );
    assert!(
        !is_pid_alive(serena_pid),
        "PID do Serena deveria estar morto"
    );

    running.trigger_shutdown();
    let _ = running.join_handle.await;
}
