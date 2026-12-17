# SMGrep Capabilities & Contract Matrix

Single source of truth crossing **runtime MCP `tools/list` + CLI** with `crates/` implementation.
Validated automatically by `crates/smgrep-mcp/tests/mcp_stdio_e2e.rs`.

## 1. Exposed MCP Surface (`search`, `grep`, + `execute` -> `smg.*`)

- **Declarative read-only tools:** `search` (hybrid semantic + BM25 + optional `lookup: true` / `mode: "lex"` / `content: true`, automatic unindexed fallback) and `grep` (parallel filtered `grep-searcher` honoring `.gitignore`, `.smgrepignore`, and noise guards with `fixed`, `caseInsensitive`, `word`, `filesOnly`, `glob`, `path`).
- **Code Mode tool (`execute` -> `smg.*`):** QuickJS sandbox for multi-step compositions, AST, LSP, Git, edits, and verification:

| Method | Category | Engine / Owner | Notes & Hard Caps |
| :--- | :--- | :--- | :--- |
| `smg.search` | Exposta | SMGrep (`search.rs`) | Hybrid BM25 + vectors + RRF (`visual_rrf_mult = 1.95` for opt-in visual/audio hits); default `limit=8`, `snippetLines=5`, `content: true` outputs numbered lines |
| `smg.lookup` | Exposta | SMGrep (`sandbox`, `search.rs`, `regex_search.rs`, `read.rs`) | One-call locate + line-numbered definition/chunk reader (combines semantic `content: true` + declaration `regex` + `readSymbol`, with automatic unindexed fallback) |
| `smg.regex` | Exposta | SMGrep (`regex_search.rs`) | Deterministic ripgrep/grep-searcher literal & regex search |
| `smg.files` | Exposta | SMGrep (`files.rs`, `ignore_rules.rs`) | Workspace file listing (`default limit=60`, `.gitignore`, `.smgrepignore`, noise guard) |
| `smg.outline` | Exposta | SMGrep (`outline.rs`) | Native Tree-sitter AST symbol hierarchy (13 code langs incl. Kotlin + TS arrow functions + Markdown) |
| `smg.read` | Exposta | SMGrep (`read.rs`) | Surgical 1-indexed line-range read (`150`-line cap, traversal guard, blocks binary/visual/audio files) |
| `smg.readSymbol` | Exposta | SMGrep (`read.rs`, `outline.rs`) | Native Tree-sitter symbol body read, hard cap `150` lines |
| `smg.status` | Exposta | SMGrep (`store.rs`) | Index readiness, model, dims, chunk & byte counts |
| `smg.refs` | Exposta | SMGrep (`lsp.rs`) | Direct native LSP (`textDocument/references`, `default limit=25`) with cold-start readiness |
| `smg.def` | Exposta | SMGrep (`lsp.rs`) | Direct native LSP (`textDocument/definition`) enriched by Tree-sitter outline |
| `smg.hover` | Exposta | SMGrep (`lsp.rs`) | Direct native LSP (`textDocument/hover`) type/doc summary |
| `smg.diag` | Exposta | SMGrep (`lsp.rs`) | Direct native LSP (`textDocument/diagnostic` + `publishDiagnostics`, `default limit=25`) |
| `smg.rename` | Exposta | SMGrep (`lsp.rs`, `patch.rs`) | Direct native LSP (`textDocument/rename`) with atomic `WorkspaceEdit` (disabled in `--read-only` MCP mode) |
| `smg.edit` | Exposta | SMGrep (`patch.rs`) | Native Rust Tree-sitter symbol replacement + `syntax_errors_delta` (blocks `.git/`, `.smgrep/`, `node_modules/`, `.venv/`, `.smgrep.toml`, `.smgrepignore`, `.env*`; disabled in `--read-only`) |
| `smg.patch` | Exposta | SMGrep (`patch.rs`) | Native Rust atomic surgical replacement + BOM/EOL/anti-TOCTOU + `syntax_errors_delta` (same write guards; disabled in `--read-only`) |
| `smg.diff` | Exposta | SMGrep (`git.rs`) | Skim-first Git status summary + secret-redacted patch |
| `smg.recent` | Exposta | SMGrep (`git.rs`) | Recent Git commits |
| `smg.repoMap` | Exposta | SMGrep (`repo_map.rs`) | Multi-language AST + import centrality map capped to `maxTokens` (default `1500`) |
| `smg.verify` | Exposta | SMGrep (`verify.rs`, `trust.rs`) | Filtered runner executing `.smgrep.toml` `[verify].commands` (supports `{ filter }`; requires `smgrep trust`, disabled by `--no-verify`) |

## 2. CLI-Only Surface (`smgrep <subcommand>`)

- `init` (generates `.smgrepignore` + `.smgrep.toml`), `trust` (`--status | --revoke | --list`), `index`, `clean`, `doctor [--json]`, `daemon`, `mcp [--read-only] [--no-verify]`, plus CLI mirrors (`files`, `regex`, `outline`, `read`, `read-symbol`, `status`, `search`, `diff`, `recent`, `repo-map`, `verify`).

## 3. Internal Engine Modules (Not Exposed as Tools)

- `ignore_rules.rs`: built-in noise guard skipping `.next/`, `node_modules/`, `target/`, `.venv/`, media/PDF/audio/font/binary assets by default (images/PDFs are only discovered when `.smgrep.toml` `[visual].enabled = true`; audio files only when `[audio].enabled = true`), and minified bundles.
- `visual.rs`: opt-in visual preprocessor filtering icons below `min_width`/`min_height`, resizing images (`max_edge`), and rasterizing PDF pages via `pdftoppm`.
- `audio.rs`: opt-in audio preprocessor converting/slicing audio via `ffmpeg` into `16 kHz` mono PCM WAV windows bounded by `window_seconds` and `max_audio_seconds`.
- `chunker.rs`, `embedder.rs`, `reranker.rs`, `suggest.rs`, `watch.rs`, `repo_config.rs`.

## 4. External Fallback Boundary (`serena`)

- `serena` is **not** required for TS/JS, Rust, Python, Go, C/C++, Java, or C# (`smgrep` talks LSP JSON-RPC directly to `typescript-language-server`, `rust-analyzer`, `basedpyright`/`pyright`, `gopls`, `clangd`, `jdtls`, and `csharp-ls`), nor for languages configured via `[lsp.<name>]` in `.smgrep.toml`.
- Keep `serena` only as an explicit override/fallback (`SMGREP_LSP_COMMAND=serena`, taking highest precedence over `.smgrep.toml` `[lsp]` and built-in native servers), `.serena/memories`, `insert_before_symbol` / `insert_after_symbol`, `safe_delete_symbol`, and `replace_in_files`.
