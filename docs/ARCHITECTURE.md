# SMGrep Architecture (`v1.0.0`)

## 1. Workspace Overview

The Rust workspace is organized into five crates:

1. **`smgrep-core`**: serializable contracts (`SearchHit`, `SearchOptions`, `RegexMatch`, `PatchResult`, `LspEditResult`, `GitDiffResult`), path traversal guards (`normalize_rel_path`, `resolve_workspace_path`), and output/secret redaction guardrails (`guard_output`).
2. **`smgrep-engine`**: local indexing and retrieval engine:
   - File walker and read guard with a built-in noise guard (skipping binary/media/font/DB assets, minified bundles, and framework caches like `.next/`, `target/`, `node_modules/`), honoring `.gitignore` (root + nested), `.git/info/exclude`, global gitignore, `.smgrepignore` (plus legacy `.ckignore` / `.osgrepignore`), while unconditionally blocking `.git/**`, `.smgrep/**`, and `.env*` secrets.
   - Workspace setup & primitives (`init`, `read_symbol`, `repo_map`, `verify`) reading optional `.smgrep.toml` configuration.
   - Tree-sitter AST chunker grouping small adjacent declarations coherently (`min_lines = 30`, `target_lines = 65`, `max_lines = 100`, `overlap = 10`) and prefixing embedded chunks with `File: <rel_path>`.
   - Vector index (`arroy` `f16` backed by `heed`/LMDB) + lexical BM25 (`tantivy` with `camelCase`/`snake_case` identifier splitting).
   - Multi-workspace local HTTP daemon (`127.0.0.1`) protected by a `0600` bearer token file (`daemon.json`) and configurable idle shutdown timers.
3. **`smgrep-sandbox`**: isolated `rquickjs` JavaScript runtime (32 MB memory cap, 15 s JS CPU limit, 8 KB rendered output cap, zero `fs`/`net`/`process` access) exposing `smg.*` and compact text rendering (`render.rs`).
4. **`smgrep-mcp`**: `stdio` MCP server (`rmcp`) exposing a single `execute` tool and the `skill://smgrep/SKILL.md` resource.
5. **`smgrep-cli`**: `smgrep` binary providing direct semantic/hybrid/lexical search (`smgrep "<query>"`, `--hybrid` / `--sem` / `--lex`, `--jsonl`), built-in regex mode (`smgrep -r "<pattern>"` with `-w`/`-F`/`-l`/`-C`/`-A`/`-B`), workspace scaffolding (`init`), index lifecycle (`index`, `status`, `clean`), skim-first inspection (`files`, `regex`, `outline`, `read`, `read-symbol`, `repo-map`, `verify`), `doctor`, `daemon`, `diff`, `recent`, and `mcp`.

## 2. Two-Stage Retrieval Pipeline

1. **Stage 1 — Hybrid Retrieval**:
   - **GPU preset (`qwen3-emb-0.6b-gguf`)**: `LlamaServerEmbedder` manages a local `llama-server` child process (`--embedding --pooling last -ngl 99 -c 2048 -b 2048 -ub 512 --parallel 1`) with token-length sorted micro-batches.
   - **CPU preset (`mxbai-xsmall`)**: `MixedbreadOnnxEmbedder` via `ort` (384d).
   - Weighted Reciprocal Rank Fusion (`k = 60`) combines dense cosine similarity and Tantivy BM25 scores, followed by pre-Top-40 hygiene multipliers (`.md` `0.55` unless scoped to docs; data files `0.45`; test files/blocks `0.45` unless query mentions tests; `per_file_candidates = 2`).
2. **Stage 2 — Optional Reranking (`--rerank` / `rerank: true`, CC-BY-NC-4.0)**:
   - Cross-encoder `jinaai/jina-reranker-v2-base-multilingual` (`model_fp16.onnx`) via `ort` CUDA EP (automatic CPU fallback) with `RERANK_BATCH_SIZE = 8`, followed by hygiene re-application and `per_file` deduplication.
3. **Anchor Snippets (`--snippet N`)**:
   - Selects a sensitive anchor line by identifier/lexical overlap (skipping isolated braces) and renders a centered `N`-line window.

## 3. Security & Direct Native LSP

- Relative paths resolving outside the canonical workspace root fail with `WORKSPACE_ESCAPE_ERR`.
- Code navigation & refactoring (`smg.refs`, `smg.def`, `smg.hover`, `smg.diag`, `smg.rename`) connect directly via LSP JSON-RPC 2.0 to native language servers (`typescript-language-server`, `rust-analyzer`, `basedpyright`/`pyright`) with cold-start readiness tracking and automatic idle shutdown (`SMGREP_LSP_IDLE_SECS`). Optional external bridges (such as `serena` via `SMGREP_LSP_COMMAND=serena`) remain available for unsupported languages.
- Runtime capabilities vs. internal engine modules are specified in [CAPABILITIES.md](../CAPABILITIES.md) and verified against `tools/list` in `mcp_stdio_e2e`.
