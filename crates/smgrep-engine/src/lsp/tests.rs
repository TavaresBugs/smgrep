use super::native::*;
use super::resolve::*;
use super::workspace_edit::*;
use super::*;
use crate::patch::sha256_bytes;
use std::time::Instant;
use tempfile::TempDir;

#[test]
fn locate_symbol_cursor_lands_on_identifier() {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("sample.ts");
    std::fs::write(
        &file,
        "export async function verifySession(token: string) {\n  return token.length > 0;\n}\n",
    )
    .unwrap();
    let (line0, char0) =
        locate_symbol_cursor_utf16(dir.path(), &file, "sample.ts", "verifySession").unwrap();
    assert_eq!(line0, 0);
    assert_eq!(char0, "export async function ".len());
}

#[test]
fn workspace_edit_applies_reverse_offsets_atomically() {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("mod.ts");
    std::fs::write(&file, "export function foo() { return foo(); }\n").unwrap();
    let uri = path_to_file_uri(&file);
    let edit = json!({
        "changes": {
            uri: [
                {
                    "range": { "start": { "line": 0, "character": 16 }, "end": { "line": 0, "character": 19 } },
                    "newText": "bar"
                },
                {
                    "range": { "start": { "line": 0, "character": 31 }, "end": { "line": 0, "character": 34 } },
                    "newText": "bar"
                }
            ]
        }
    });
    let res = apply_workspace_edit(dir.path(), "foo", "bar", &edit).unwrap();
    assert!(res.ok);
    assert_eq!(res.files_changed, 1);
    assert_eq!(res.edits[0].count, 2);
    let updated = std::fs::read_to_string(&file).unwrap();
    assert_eq!(updated, "export function bar() { return bar(); }\n");
}

#[test]
fn workspace_edit_rejects_protected_second_file_before_writing_first() {
    let dir = TempDir::new().unwrap();
    let src_a = dir.path().join("a.rs");
    let secret = dir.path().join(".env");
    std::fs::write(&src_a, "pub fn foo() {}\n").unwrap();
    std::fs::write(&secret, "SECRET=foo\n").unwrap();

    let edit = json!({
        "changes": {
            path_to_file_uri(&src_a): [{
                "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                "newText": "bar"
            }],
            path_to_file_uri(&secret): [{
                "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                "newText": "bar"
            }]
        }
    });

    let err = apply_workspace_edit(dir.path(), "foo", "bar", &edit)
        .unwrap_err()
        .to_string();
    assert!(err.contains("Write blocked"), "err={err}");
    assert_eq!(
        std::fs::read_to_string(&src_a).unwrap(),
        "pub fn foo() {}\n"
    );
    assert_eq!(std::fs::read_to_string(&secret).unwrap(), "SECRET=foo\n");
}

#[test]
fn workspace_edit_rejects_external_path_overlapping_spans_and_resource_ops() {
    let dir = TempDir::new().unwrap();
    let outside = TempDir::new().unwrap();
    let src_a = dir.path().join("a.rs");
    let ext_f = outside.path().join("ext.rs");
    std::fs::write(&src_a, "pub fn foo() {}\n").unwrap();
    std::fs::write(&ext_f, "pub fn foo() {}\n").unwrap();

    // 1. Outside workspace boundary
    let ext_edit = json!({
        "changes": {
            path_to_file_uri(&src_a): [{
                "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                "newText": "bar"
            }],
            path_to_file_uri(&ext_f): [{
                "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                "newText": "bar"
            }]
        }
    });
    let err = apply_workspace_edit(dir.path(), "foo", "bar", &ext_edit)
        .unwrap_err()
        .to_string();
    assert!(err.contains("outside workspace"), "err={err}");
    assert_eq!(
        std::fs::read_to_string(&src_a).unwrap(),
        "pub fn foo() {}\n"
    );

    // 2. Overlapping spans
    let overlap_edit = json!({
        "changes": {
            path_to_file_uri(&src_a): [
                {
                    "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                    "newText": "bar"
                },
                {
                    "range": { "start": { "line": 0, "character": 8 }, "end": { "line": 0, "character": 12 } },
                    "newText": "baz"
                }
            ]
        }
    });
    let err = apply_workspace_edit(dir.path(), "foo", "bar", &overlap_edit)
        .unwrap_err()
        .to_string();
    assert!(err.contains("Overlapping"), "err={err}");
    assert_eq!(
        std::fs::read_to_string(&src_a).unwrap(),
        "pub fn foo() {}\n"
    );

    // 3. Unsupported resource operation in documentChanges
    let res_op_edit = json!({
        "documentChanges": [{ "kind": "delete", "uri": path_to_file_uri(&src_a) }]
    });
    let err = apply_workspace_edit(dir.path(), "foo", "bar", &res_op_edit)
        .unwrap_err()
        .to_string();
    assert!(err.contains("unsupported workspace operation"), "err={err}");
}

#[test]
fn workspace_edit_rolls_back_first_file_when_second_file_fails_phase2() {
    let dir = TempDir::new().unwrap();
    let file_a = dir.path().join("a.rs");
    let file_b = dir.path().join("b.rs");
    let orig_a_bytes = b"\xEF\xBB\xBFpub fn foo() {}\r\n";
    std::fs::write(&file_a, orig_a_bytes).unwrap();
    std::fs::write(&file_b, "pub fn use_foo() { foo(); }\n").unwrap();

    let edit = json!({
        "documentChanges": [
            {
                "textDocument": { "uri": path_to_file_uri(&file_a) },
                "edits": [{
                    "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                    "newText": "bar"
                }]
            },
            {
                "textDocument": { "uri": path_to_file_uri(&file_b) },
                "edits": [{
                    "range": { "start": { "line": 0, "character": 19 }, "end": { "line": 0, "character": 22 } },
                    "newText": "bar"
                }]
            }
        ]
    });

    let err = apply_workspace_edit_with_hooks(
        dir.path(),
        "foo",
        "bar",
        &edit,
        &HashMap::new(),
        |phase, idx, path| {
            if matches!(phase, RenamePersistPhase::Commit) && idx == 1 {
                // Simulate external write on the 2nd file immediately before persist.
                std::fs::write(path, b"pub fn external_change() {}\n").unwrap();
            }
        },
    )
    .unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("Concurrency conflict"), "msg={msg}");
    assert!(msg.contains("rolled back 1 file(s)"), "msg={msg}");

    // 1st file must be restored byte-for-byte (BOM + CRLF + original identifier).
    assert_eq!(std::fs::read(&file_a).unwrap(), orig_a_bytes);
    // 2nd file must keep the concurrent external write intact.
    assert_eq!(
        std::fs::read_to_string(&file_b).unwrap(),
        "pub fn external_change() {}\n"
    );
}

#[test]
fn workspace_edit_reports_rollback_error_when_restore_fails() {
    let dir = TempDir::new().unwrap();
    let file_a = dir.path().join("a.rs");
    let file_b = dir.path().join("b.rs");
    std::fs::write(&file_a, "pub fn foo() {}\n").unwrap();
    std::fs::write(&file_b, "pub fn use_foo() { foo(); }\n").unwrap();

    let edit = json!({
        "changes": {
            path_to_file_uri(&file_a): [{
                "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                "newText": "bar"
            }],
            path_to_file_uri(&file_b): [{
                "range": { "start": { "line": 0, "character": 19 }, "end": { "line": 0, "character": 22 } },
                "newText": "bar"
            }]
        }
    });

    let err = apply_workspace_edit_with_hooks(
        dir.path(),
        "foo",
        "bar",
        &edit,
        &HashMap::new(),
        |phase, idx, path| match (phase, idx) {
            (RenamePersistPhase::Commit, 1) => {
                std::fs::write(path, b"pub fn conflict_b() {}\n").unwrap();
            }
            (RenamePersistPhase::Rollback, 0) => {
                std::fs::write(path, b"pub fn conflict_during_rollback_a() {}\n").unwrap();
            }
            _ => {}
        },
    )
    .unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("Concurrency conflict"), "msg={msg}");
    assert!(
        msg.contains("rollback failed after restoring 0 file(s)"),
        "msg={msg}"
    );
    assert!(msg.contains("a.rs"), "msg={msg}");
}

#[test]
fn workspace_edit_aborts_on_pre_lsp_hash_mismatch_without_writing() {
    let dir = TempDir::new().unwrap();
    let file_a = dir.path().join("a.rs");
    let file_b = dir.path().join("b.rs");
    std::fs::write(&file_a, "pub fn foo() {}\n").unwrap();
    std::fs::write(&file_b, "pub fn use_foo() { foo(); }\n").unwrap();

    let canon_a = file_a.canonicalize().unwrap();
    let mut expected_hashes = HashMap::new();
    expected_hashes.insert(canon_a, sha256_bytes(b"pub fn outdated() {}\n"));

    let edit = json!({
        "changes": {
            path_to_file_uri(&file_a): [{
                "range": { "start": { "line": 0, "character": 7 }, "end": { "line": 0, "character": 10 } },
                "newText": "bar"
            }],
            path_to_file_uri(&file_b): [{
                "range": { "start": { "line": 0, "character": 19 }, "end": { "line": 0, "character": 22 } },
                "newText": "bar"
            }]
        }
    });

    let err = apply_workspace_edit_with_hooks(
        dir.path(),
        "foo",
        "bar",
        &edit,
        &expected_hashes,
        |_, _, _| {},
    )
    .unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("changed while LSP was computing rename"),
        "msg={msg}"
    );
    assert_eq!(
        std::fs::read_to_string(&file_a).unwrap(),
        "pub fn foo() {}\n"
    );
    assert_eq!(
        std::fs::read_to_string(&file_b).unwrap(),
        "pub fn use_foo() { foo(); }\n"
    );
}

#[test]
fn locate_rename_cursor_resolves_local_var_unique_and_requires_line_when_ambiguous() {
    let dir = TempDir::new().unwrap();
    let canon_root = dir.path().canonicalize().unwrap();
    let file = dir.path().join("sample.rs");
    std::fs::write(
            &file,
            "pub fn calc(param: i32) -> i32 {\n    let only_once = 7;\n    let café = param + 1;\n    // café\n    café\n}\n",
        )
        .unwrap();
    let canon_file = file.canonicalize().unwrap();

    // Unique local variable works without { line }.
    let (l0, c0) =
        locate_rename_cursor_utf16(&canon_root, &canon_file, "sample.rs", "only_once", None)
            .unwrap();
    assert_eq!(l0, 1);
    assert_eq!(c0, "    let ".len());

    // Multi-line local identifier without { line } lists candidate lines cleanly.
    let err = locate_rename_cursor_utf16(&canon_root, &canon_file, "sample.rs", "param", None);
    // `param` appears on lines 1 and 3 -> must ask for { line }.
    let msg = err.unwrap_err().to_string();
    assert!(msg.contains("1, 3"), "msg={msg}");
    assert!(msg.contains("{ line }"), "msg={msg}");

    // Explicit { line } picks line 1 directly and preserves UTF-16 columns.
    let (p_l0, p_c0) =
        locate_rename_cursor_utf16(&canon_root, &canon_file, "sample.rs", "param", Some(1))
            .unwrap();
    assert_eq!(p_l0, 0);
    assert_eq!(p_c0, "pub fn calc(".len());

    let (utf_l0, utf_c0) =
        locate_rename_cursor_utf16(&canon_root, &canon_file, "sample.rs", "param", Some(3))
            .unwrap();
    assert_eq!(utf_l0, 2);
    assert_eq!(utf_c0, "    let café = ".encode_utf16().count());

    let zero_err =
        locate_rename_cursor_utf16(&canon_root, &canon_file, "sample.rs", "param", Some(0))
            .unwrap_err()
            .to_string();
    assert!(zero_err.contains(">= 1"), "err={zero_err}");
}

#[test]
fn hover_parser_separates_code_signature_and_prose_doc() {
    let raw = json!({
        "contents": {
            "kind": "markdown",
            "value": "```typescript\nconst fmtMoney: (value: number) => string\n```\n\nSigned money — always shows sign."
        }
    });
    let parsed = extract_lsp_hover_text(&raw).unwrap();
    assert_eq!(
        parsed,
        "const fmtMoney: (value: number) => string\n---\nSigned money — always shows sign."
    );
}

#[test]
fn native_server_kind_maps_go_clangd_java_and_csharp_safely() {
    assert_eq!(
        NativeServerKind::from_path(Path::new("cmd/server/main.go")),
        Some(NativeServerKind::Go)
    );
    assert_eq!(NativeServerKind::language_id(Path::new("main.go")), "go");

    for ext in ["c", "h"] {
        let p = format!("src/engine.{ext}");
        assert_eq!(
            NativeServerKind::from_path(Path::new(&p)),
            Some(NativeServerKind::Clangd)
        );
        assert_eq!(NativeServerKind::language_id(Path::new(&p)), "c");
    }
    for ext in ["cc", "cpp", "cxx", "hpp"] {
        let p = format!("src/engine.{ext}");
        assert_eq!(
            NativeServerKind::from_path(Path::new(&p)),
            Some(NativeServerKind::Clangd)
        );
        assert_eq!(NativeServerKind::language_id(Path::new(&p)), "cpp");
    }

    assert_eq!(
        NativeServerKind::from_path(Path::new("src/App.java")),
        Some(NativeServerKind::Java)
    );
    assert_eq!(NativeServerKind::language_id(Path::new("App.java")), "java");

    assert_eq!(
        NativeServerKind::from_path(Path::new("src/Program.cs")),
        Some(NativeServerKind::CSharp)
    );
    assert_eq!(
        NativeServerKind::language_id(Path::new("Program.cs")),
        "csharp"
    );
    assert_eq!(NativeServerKind::from_path(Path::new("notes.txt")), None);
}

#[test]
fn lsp_precedence_and_missing_binary_behavior_are_safe() {
    let dir = TempDir::new().unwrap();
    let root = dir.path();

    // Detection must never panic or fail even when LSP binaries are absent.
    let native_detected = detected_native_lsp_servers(root);
    let labels: Vec<&str> = native_detected.iter().map(|(l, _)| l.as_str()).collect();
    assert_eq!(
        labels,
        vec!["ts", "rust", "python", "go", "c/cpp", "java", "csharp"]
    );

    // Precedence 1: `.smgrep.toml` [lsp.*] overrides built-in NativeServerKind and extends new languages.
    std::fs::write(
        root.join(".smgrep.toml"),
        r#"
[lsp.rust_override]
extensions = ["rs"]
command = "__smgrep_missing_rust_lsp__"
args = ["--stdio"]
language_id = "rust-custom"

[lsp.kotlin]
extensions = ["kt", "kts"]
command = "__smgrep_missing_kotlin_lsp__"
language_id = "kotlin"
"#,
    )
    .unwrap();

    let custom_detected = detected_custom_lsp_servers(root);
    assert_eq!(custom_detected.len(), 2);
    assert_eq!(custom_detected[0].0, "kotlin");
    assert!(custom_detected[0].1.starts_with("missing ("));

    let trust_file = dir.path().join("trusted.json");
    let rs_spec = LspServerSpec::resolve(root, &root.join("src/lib.rs"), "src/lib.rs").unwrap();
    assert!(matches!(
        rs_spec,
        LspServerSpec::Custom {
            ref command,
            ref language_id,
            ..
        } if command == "__smgrep_missing_rust_lsp__" && language_id == "rust-custom"
    ));
    // Untrusted workspace is blocked before resolving/spawning custom [lsp.*]
    let untrusted_err = rs_spec
        .resolve_binary_with_trust(root, &trust_file)
        .unwrap_err()
        .to_string();
    assert!(untrusted_err.contains("not trusted"), "err={untrusted_err}");

    // After explicit trust, missing custom binary returns a clean Err, never panics.
    crate::trust::trust_workspace_at(root, &trust_file).unwrap();
    let missing_err = rs_spec
        .resolve_binary_with_trust(root, &trust_file)
        .unwrap_err()
        .to_string();
    assert!(missing_err.contains("not found"), "err={missing_err}");

    // Workspace-local node_modules/.bin/typescript-language-server is also gated on trust
    let local_ts_dir = root.join("node_modules/.bin");
    std::fs::create_dir_all(&local_ts_dir).unwrap();
    let local_ts = local_ts_dir.join("typescript-language-server");
    std::fs::write(&local_ts, "#!/bin/sh\n").unwrap();
    let resolved_trusted = NativeServerKind::TypeScript
        .resolve_binary_with_trust(root, &trust_file)
        .unwrap();
    assert_eq!(resolved_trusted.0, local_ts);
    crate::trust::untrust_workspace_at(root, &trust_file).unwrap();
    if let Ok((resolved_untrusted, _)) =
        NativeServerKind::TypeScript.resolve_binary_with_trust(root, &trust_file)
    {
        assert_ne!(resolved_untrusted, local_ts);
    }

    // Fallback to NativeServerKind when not overridden in .smgrep.toml.
    let go_spec = LspServerSpec::resolve(root, &root.join("main.go"), "main.go").unwrap();
    assert_eq!(go_spec, LspServerSpec::Native(NativeServerKind::Go));

    // Precedence 2: SMGREP_LSP_COMMAND override (`!is_native_mode`) takes priority over both .smgrep.toml and built-in native.
    let native_mgr = LspManager::new(LspBridgeConfig {
        command: NATIVE_LSP_COMMAND.to_string(),
        args: Vec::new(),
        idle_secs: 60,
        call_timeout_secs: 10,
    });
    assert!(native_mgr.is_native_mode());

    let env_override_mgr = LspManager::new(LspBridgeConfig {
        command: "serena".to_string(),
        args: vec!["start-mcp-server".into()],
        idle_secs: 60,
        call_timeout_secs: 10,
    });
    assert!(!env_override_mgr.is_native_mode());
}

#[test]
fn file_uri_handles_windows_drive_paths() {
    let win_uri = "file:///C:/Users/runneradmin/AppData/Local/Temp/mod.ts";
    assert_eq!(
        file_uri_to_path(win_uri).unwrap(),
        PathBuf::from("C:/Users/runneradmin/AppData/Local/Temp/mod.ts")
    );
    let verbatim_win = Path::new(r"\\?\C:\Users\runneradmin\mod.ts");
    assert_eq!(
        path_to_file_uri(verbatim_win),
        "file:///C:/Users/runneradmin/mod.ts"
    );
}

#[test]
fn parse_lsp_locations_as_hits_prefers_innermost_method_over_outer_impl() {
    let dir = TempDir::new().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    let file = dir.path().join("src/lib.rs");
    std::fs::write(
            &file,
            "pub struct Runner;\nimpl Runner {\n    pub fn grep_direct(&self) -> usize {\n        1\n    }\n}\n",
        )
        .unwrap();
    let canon_root = dir.path().canonicalize().unwrap();
    let uri = path_to_file_uri(&file.canonicalize().unwrap());
    let raw = json!([{
        "uri": uri,
        "range": {
            "start": { "line": 2, "character": 11 },
            "end": { "line": 2, "character": 22 }
        }
    }]);
    let hits = parse_lsp_locations_as_hits(&canon_root, "grep_direct", &raw);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].symbol.as_deref(), Some("grep_direct"));
    assert_eq!(hits[0].kind.as_deref(), Some("method"));
    assert_eq!(hits[0].start_line, 3);
    assert_eq!(hits[0].end_line, 5);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_lsp_def_and_hover_recover_from_transient_errors_and_empty_cold_reply() {
    let python = if std::process::Command::new("python3")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        "python3"
    } else {
        return;
    };

    let dir = TempDir::new().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    let rs_file = dir.path().join("src/lib.rs");
    std::fs::write(
        &rs_file,
        "/// Validates token\npub fn verify_token(x: &str) -> bool {\n    !x.is_empty()\n}\n",
    )
    .unwrap();

    let mock_lsp = dir.path().join("mock_lsp.py");
    std::fs::write(
            &mock_lsp,
            r#"import json, sys

def read_msg():
    content_len = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        stripped = line.decode("utf-8").strip()
        if stripped == "":
            break
        if ":" in stripped:
            k, v = stripped.split(":", 1)
            if k.strip().lower() == "content-length":
                content_len = int(v.strip())
    body = sys.stdin.buffer.read(content_len)
    return json.loads(body.decode("utf-8"))

def send_msg(obj):
    raw = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("utf-8") + raw)
    sys.stdout.buffer.flush()

def_calls = 0
hover_calls = 0

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send_msg({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": {}}})
    elif method == "textDocument/didOpen":
        uri = msg["params"]["textDocument"]["uri"]
        send_msg({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {"uri": uri, "diagnostics": []},
        })
    elif method == "textDocument/definition":
        def_calls += 1
        if def_calls == 1:
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32801, "message": "content modified"},
            })
        else:
            # Empty LSP reply after retry: LspManager::def must fall back cleanly to local AST span.
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": []})
    elif method == "textDocument/hover":
        hover_calls += 1
        if hover_calls == 1:
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32802, "message": "server busy"},
            })
        else:
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": {
                        "kind": "markdown",
                        "value": "```rust\npub fn verify_token(x: &str) -> bool\n```\n\nValidates token."
                    }
                },
            })
    elif method == "shutdown":
        send_msg({"jsonrpc": "2.0", "id": req_id, "result": None})
        break
"#,
        )
        .unwrap();

    let canon_root = dir.path().canonicalize().unwrap();
    let spec = LspServerSpec::Native(NativeServerKind::Rust);
    let sess = NativeLspSession::spawn_with_resolved(
        &canon_root,
        spec.clone(),
        PathBuf::from(python),
        vec![mock_lsp.to_string_lossy().to_string()],
        5,
    )
    .await
    .unwrap();

    let mgr = LspManager::new(LspBridgeConfig::default());
    {
        let mut map = mgr.native_sessions.write().await;
        map.insert((canon_root.clone(), spec), Arc::new(Mutex::new(sess)));
    }

    let hits = mgr
        .def(&canon_root, "src/lib.rs", "verify_token")
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].path, "src/lib.rs");
    assert_eq!(hits[0].symbol.as_deref(), Some("verify_token"));
    assert_eq!(hits[0].start_line, 2);
    assert_eq!(hits[0].end_line, 4);

    let hovered = mgr
        .hover(&canon_root, "src/lib.rs", "verify_token")
        .await
        .unwrap()
        .expect("hover text after -32802 retry");
    assert!(
        hovered.contains("pub fn verify_token(x: &str) -> bool"),
        "hovered={hovered}"
    );
    assert!(hovered.contains("Validates token."), "hovered={hovered}");

    mgr.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_lsp_diag_skips_push_wait_on_authoritative_empty_pull_reply() {
    let python = if std::process::Command::new("python3")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        "python3"
    } else {
        return;
    };

    let dir = TempDir::new().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    for name in ["a.rs", "b.rs", "c.rs"] {
        std::fs::write(dir.path().join("src").join(name), "pub fn clean() {}\n").unwrap();
    }

    // Mock server returns authoritative pull diagnostics (`items: []`) and NEVER emits
    // `publishDiagnostics`. `diag` must return immediately without sleeping 3 * 6s.
    let mock_lsp = dir.path().join("mock_pull_lsp.py");
    std::fs::write(
        &mock_lsp,
        r#"import json, sys

def read_msg():
    content_len = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        stripped = line.decode("utf-8").strip()
        if stripped == "":
            break
        if ":" in stripped:
            k, v = stripped.split(":", 1)
            if k.strip().lower() == "content-length":
                content_len = int(v.strip())
    body = sys.stdin.buffer.read(content_len)
    return json.loads(body.decode("utf-8"))

def send_msg(obj):
    raw = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("utf-8") + raw)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send_msg({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": {}}})
    elif method == "textDocument/diagnostic":
        send_msg({"jsonrpc": "2.0", "id": req_id, "result": {"kind": "full", "items": []}})
    elif method == "shutdown":
        send_msg({"jsonrpc": "2.0", "id": req_id, "result": None})
        break
"#,
    )
    .unwrap();

    let canon_root = dir.path().canonicalize().unwrap();
    let spec = LspServerSpec::Native(NativeServerKind::Rust);
    let sess = NativeLspSession::spawn_with_resolved(
        &canon_root,
        spec.clone(),
        PathBuf::from(python),
        vec![mock_lsp.to_string_lossy().to_string()],
        5,
    )
    .await
    .unwrap();

    let mgr = LspManager::new(LspBridgeConfig::default());
    {
        let mut map = mgr.native_sessions.write().await;
        map.insert(
            (canon_root.clone(), spec.clone()),
            Arc::new(Mutex::new(sess)),
        );
    }

    let t0 = Instant::now();
    let diags = mgr
        .diag(
            &canon_root,
            &["src/a.rs".into(), "src/b.rs".into(), "src/c.rs".into()],
            &DiagOptions::default(),
        )
        .await
        .unwrap();
    let elapsed = t0.elapsed();
    assert!(diags.is_empty());
    assert!(
            elapsed < Duration::from_secs(2),
            "authoritative empty pull reply should not sleep waiting for push diagnostics (took {elapsed:?})"
        );

    let cap = {
        let map = mgr.native_sessions.read().await;
        let guard = map.get(&(canon_root.clone(), spec)).unwrap().lock().await;
        guard.supports_pull_diagnostics
    };
    assert_eq!(cap, Some(true));
    mgr.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_lsp_diag_caches_unsupported_pull_and_batches_push_diagnostics() {
    let python = if std::process::Command::new("python3")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        "python3"
    } else {
        return;
    };

    let dir = TempDir::new().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    for name in ["a.ts", "b.ts", "c.ts"] {
        std::fs::write(dir.path().join("src").join(name), "export const x = 1;\n").unwrap();
    }

    let pull_log = dir.path().join("pull_calls.txt");
    let mock_lsp = dir.path().join("mock_push_lsp.py");
    std::fs::write(
            &mock_lsp,
            format!(
                r#"import json, sys

pull_log = r"{}"
pull_calls = 0

def read_msg():
    content_len = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        stripped = line.decode("utf-8").strip()
        if stripped == "":
            break
        if ":" in stripped:
            k, v = stripped.split(":", 1)
            if k.strip().lower() == "content-length":
                content_len = int(v.strip())
    body = sys.stdin.buffer.read(content_len)
    return json.loads(body.decode("utf-8"))

def send_msg(obj):
    raw = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {{len(raw)}}\r\n\r\n".encode("utf-8") + raw)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send_msg({{"jsonrpc": "2.0", "id": req_id, "result": {{"capabilities": {{}}}}}})
    elif method == "textDocument/didOpen":
        uri = msg["params"]["textDocument"]["uri"]
        diags = []
        if uri.endswith("/b.ts"):
            diags = [{{"range": {{"start": {{"line": 0, "character": 0}}}}, "severity": 1, "message": "ts error b"}}]
        send_msg({{
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {{"uri": uri, "diagnostics": diags}},
        }})
    elif method == "textDocument/diagnostic":
        pull_calls += 1
        with open(pull_log, "w") as f:
            f.write(str(pull_calls))
        send_msg({{"jsonrpc": "2.0", "id": req_id, "error": {{"code": -32601, "message": "Method not found"}}}})
    elif method == "shutdown":
        send_msg({{"jsonrpc": "2.0", "id": req_id, "result": None}})
        break
"#,
                pull_log.display()
            ),
        )
        .unwrap();

    let canon_root = dir.path().canonicalize().unwrap();
    let spec = LspServerSpec::Native(NativeServerKind::TypeScript);
    let sess = NativeLspSession::spawn_with_resolved(
        &canon_root,
        spec.clone(),
        PathBuf::from(python),
        vec![mock_lsp.to_string_lossy().to_string()],
        5,
    )
    .await
    .unwrap();

    let mgr = LspManager::new(LspBridgeConfig::default());
    {
        let mut map = mgr.native_sessions.write().await;
        map.insert(
            (canon_root.clone(), spec.clone()),
            Arc::new(Mutex::new(sess)),
        );
    }

    let diags = mgr
        .diag(
            &canon_root,
            &["src/a.ts".into(), "src/b.ts".into(), "src/c.ts".into()],
            &DiagOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(diags.len(), 1);
    assert_eq!(diags[0].path, "src/b.ts");
    assert_eq!(diags[0].message, "ts error b");

    let count_str = std::fs::read_to_string(&pull_log).unwrap();
    assert_eq!(
        count_str, "1",
        "pull diagnostics must be tried once per push-only session, got {count_str}"
    );
    let cap = {
        let map = mgr.native_sessions.read().await;
        let guard = map.get(&(canon_root.clone(), spec)).unwrap().lock().await;
        guard.supports_pull_diagnostics
    };
    assert_eq!(cap, Some(false));
    mgr.shutdown_all().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prewarm_workspace_ignores_untrusted_custom_lsp() {
    let dir = TempDir::new().unwrap();
    std::fs::write(
        dir.path().join(".smgrep.toml"),
        r#"
[lsp]
prewarm = true

[lsp.kotlin]
extensions = ["kt"]
command = "python3"
args = ["-c", "import time; time.sleep(5)"]
language_id = "kotlin"
"#,
    )
    .unwrap();

    let mgr = LspManager::new(LspBridgeConfig::default());
    let started = mgr.prewarm_workspace(dir.path()).await;
    assert_eq!(started, 0);
    assert!(mgr.active_pids().await.is_empty());
}
