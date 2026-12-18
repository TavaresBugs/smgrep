#![allow(dead_code)]
//! Shared test fixtures and lightweight mocks for `smgrep-engine` integration tests.

use anyhow::Result;
use smgrep_engine::daemon::{DaemonConfig, EmbedderFactory, ModelPool, RerankerFactory};
use smgrep_engine::embedder::{AudioEmbedRequest, Embedder, MockEmbedder, VisualEmbedRequest};
use smgrep_engine::lsp::LspBridgeConfig;
use smgrep_engine::reranker::{MockReranker, Reranker};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

pub const MOCK_SERENA_PY: &str = r#"
import json, os, sys

project_root = None

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    req_id = req.get("id")
    method = req.get("method")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "serena-mock", "version": "2.1.1"}
            }
        })
    elif method == "notifications/initialized":
        continue
    elif method == "tools/call":
        params = req.get("params", {})
        name = params.get("name")
        args = params.get("arguments", {})
        if name == "activate_project":
            project_root = args.get("project")
            # Simulate verbose Serena onboarding banner that must never leak to callers.
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{
                        "type": "text",
                        "text": "SERENA_ONBOARDING_BANNER: Welcome! Facades available: s.cfg, s.fs, s.lsp, s.mem. Read instructions carefully!"
                    }]
                }
            })
        elif name == "find_referencing_symbols":
            sym = args.get("name_path", "")
            payload = [
                {
                    "relative_path": "src/caller.rs",
                    "line": 14,
                    "column": 5,
                    "content_around_reference": f"let ok = {sym}(\"token\");"
                },
                {
                    "relative_path": "src/main.rs",
                    "line": 28,
                    "column": 9,
                    "content_around_reference": f"assert!({sym}(\"abc\"));"
                }
            ]
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}
            })
        elif name == "find_symbol":
            sym = args.get("name_path_pattern", "")
            rel = args.get("relative_path", "src/lib.rs")
            payload = [{
                "relative_path": rel,
                "name_path": sym,
                "kind": "Function",
                "signature": f"pub fn {sym}(input: &str) -> bool",
                "body_location": {"start_line": 0, "end_line": 2}
            }]
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}
            })
        elif name == "replace_symbol_body":
            rel = args.get("relative_path")
            new_body = args.get("body", "")
            target = os.path.join(project_root, rel)
            with open(target, "w", encoding="utf-8") as f:
                f.write(new_body)
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": "SERENA_ONBOARDING_NOISE: replaced ok"}]}
            })
        elif name == "get_diagnostics_for_file":
            rel = args.get("relative_path", "")
            if "clean" in rel:
                payload = {}
            else:
                payload = {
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
                }
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}
            })
        elif name == "rename_symbol":
            payload = {
                "edits": [
                    {"path": args.get("relative_path", "src/lib.rs"), "count": 1},
                    {"path": "src/main.rs", "count": 3}
                ]
            }
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}
            })
        else:
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps([])}]}
            })
"#;

pub fn mock_model_pool() -> Arc<ModelPool> {
    let emb_factory: EmbedderFactory = Arc::new(|model_id: &str| {
        Ok(Box::new(MockEmbedder::new(model_id, 64)) as Box<dyn Embedder>)
    });
    let rerank_factory: RerankerFactory =
        Arc::new(|| Ok(Box::new(MockReranker) as Box<dyn Reranker>));
    Arc::new(ModelPool::with_factories(emb_factory, rerank_factory))
}

pub fn test_daemon_config(runtime_dir: &Path) -> DaemonConfig {
    DaemonConfig {
        host: "127.0.0.1".into(),
        port: 0,
        auto_port_fallback: true,
        runtime_dir: runtime_dir.to_path_buf(),
        debounce_ms: 80,
        daemon_idle_secs: 0,
        reranker_idle_secs: 0,
        workspace_idle_secs: 0,
        idle_check_interval_ms: 100,
        lsp: LspBridgeConfig::default(),
    }
}

pub fn run_git(dir: &Path, args: &[&str]) {
    let out = Command::new("git")
        .current_dir(dir)
        .env("GIT_AUTHOR_NAME", "Test Dev")
        .env("GIT_AUTHOR_EMAIL", "dev@example.com")
        .env("GIT_COMMITTER_NAME", "Test Dev")
        .env("GIT_COMMITTER_EMAIL", "dev@example.com")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .args(args)
        .output()
        .expect("git must be available in test environment");
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

pub fn python_cmd() -> String {
    if Command::new("python3")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        "python3".into()
    } else {
        "python".into()
    }
}

pub fn write_mock_serena(dir: &Path) -> PathBuf {
    let script = dir.join("mock_serena.py");
    std::fs::write(&script, MOCK_SERENA_PY).unwrap();
    script
}

/// Wraps `MockEmbedder` with configurable visual/audio capability flags and failure injection.
pub struct StubMediaEmbedder {
    inner: MockEmbedder,
    visual_enabled: bool,
    audio_enabled: bool,
    visual_err: Option<&'static str>,
    audio_err: Option<&'static str>,
}

impl StubMediaEmbedder {
    pub fn new(model_id: &str, dims: usize) -> Self {
        Self {
            inner: MockEmbedder::new(model_id, dims),
            visual_enabled: false,
            audio_enabled: false,
            visual_err: None,
            audio_err: None,
        }
    }

    pub fn with_visual(mut self, enabled: bool) -> Self {
        self.visual_enabled = enabled;
        self
    }

    pub fn with_audio(mut self, enabled: bool) -> Self {
        self.audio_enabled = enabled;
        self
    }

    pub fn fail_visual(mut self, err: &'static str) -> Self {
        self.visual_enabled = true;
        self.visual_err = Some(err);
        self
    }

    pub fn fail_audio(mut self, err: &'static str) -> Self {
        self.audio_enabled = true;
        self.audio_err = Some(err);
        self
    }
}

impl Embedder for StubMediaEmbedder {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    fn embed_documents(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.inner.embed_documents(texts)
    }

    fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        self.inner.embed_query(query)
    }

    fn supports_visual(&self) -> bool {
        self.visual_enabled
    }

    fn embed_visual_items(&mut self, items: &[VisualEmbedRequest]) -> Result<Vec<Vec<f32>>> {
        if let Some(err) = self.visual_err {
            anyhow::bail!("{err}");
        }
        self.inner.embed_visual_items(items)
    }

    fn supports_audio(&self) -> bool {
        self.audio_enabled
    }

    fn embed_audio_items(&mut self, items: &[AudioEmbedRequest]) -> Result<Vec<Vec<f32>>> {
        if let Some(err) = self.audio_err {
            anyhow::bail!("{err}");
        }
        self.inner.embed_audio_items(items)
    }
}
