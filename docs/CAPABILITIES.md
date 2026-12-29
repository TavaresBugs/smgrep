# SMGrep Capabilities & Contract Matrix

Single source of truth crossing **runtime MCP `tools/list` + CLI** with `crates/` implementation.
Validated automatically by `crates/smgrep-mcp/tests/mcp_stdio_e2e.rs`.

## 1. MCP Surfaces

Plain `smgrep mcp` opens `cli` + `execute` ([below](#default-and-1-tool-surfaces)). `--toolset hybrid` opens the three tools listed first here.

- **Declarative read-only tools:** `search` (hybrid semantic + BM25 + centered `lookup: true` / `mode: "lex"` / `content: true`, automatic unindexed fallback) and `grep` (parallel filtered `grep-searcher` honoring `.gitignore`, `.smgrepignore`, and noise guards; supports `context`, `fixed`, `caseInsensitive`, `word`, `filesOnly`, `glob`, `path`, and file listing when `pattern` is omitted).
- **Code Mode tool (`execute` -> 9 boosted `smg.*`):** QuickJS sandbox for AST structure/reads, LSP navigation/diagnostics, safe edits, and repo mapping:

| Method        | Category | Engine / Owner                   | Notes & Hard Caps                                                                                                                                                                                                                                                                    |
| :------------ | :------- | :------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `smg.repoMap` | Exposed  | SMGrep (`repo_map.rs`)           | Multi-language AST + import centrality map (incl. Kotlin/JVM) capped to `maxTokens` (default `1500`)                                                                                                                                                                                 |
| `smg.outline` | Exposed  | SMGrep (`outline.rs`)            | Native Tree-sitter AST symbol hierarchy (`string \| string[]` batch up to 25 files, 13 code langs incl. Kotlin + TS arrow functions + Markdown)                                                                                                                                      |
| `smg.read`    | Exposed  | SMGrep (`read.rs`, `outline.rs`) | Smart reader: `read(p)` (`1..150`), `read(p, start, end?)`, or `read(p, sym \| sym[])` returning full AST symbol bodies (no 150-line cap; byte-bounded by `SMGREP_MAX_OUTPUT_BYTES`); traversal & binary/media guards                                                                |
| `smg.status`  | Exposed  | SMGrep (`store.rs`)              | Index readiness, model, dims, chunk/byte counts, `staleFiles` & `unsupportedModel`                                                                                                                                                                                                   |
| `smg.refs`    | Exposed  | SMGrep (`lsp/`)                  | Direct native LSP (`textDocument/references`, `default limit=25`) with cold-start readiness                                                                                                                                                                                          |
| `smg.def`     | Exposed  | SMGrep (`lsp/`)                  | Direct native LSP (`textDocument/definition`) enriched by Tree-sitter outline + default `hover: true` (`textDocument/hover`) type/doc summary                                                                                                                                        |
| `smg.diag`    | Exposed  | SMGrep (`lsp/`)                  | Direct native LSP (`textDocument/diagnostic` + `publishDiagnostics`, up to 25 files, `default limit=25`)                                                                                                                                                                             |
| `smg.rename`  | Exposed  | SMGrep (`lsp/`, `patch.rs`)      | Direct native LSP (`textDocument/rename`) with optional `{ line }` cursor target (locals/params/homonyms), pre-LSP hash verification, two-phase staged `WorkspaceEdit` w/ reverse rollback, `O(n)` offsets & immediate `spawn_blocking` reindex (disabled in `--read-only` MCP mode) |
| `smg.edit`    | Exposed  | SMGrep (`patch.rs`)              | Unified AST symbol edit (`edit(p, sym, body)`) + literal patch (`edit(p, { oldText, newText, replaceAll? })` or `{ literal: true }`) with BOM/EOL/anti-TOCTOU, `syntax_errors_delta`, immediate reindex & protected path guards (disabled in `--read-only`)                          |

_(Absorbed into the boosted surface above: `search` + `lookup`; `regex` + `files` -> `grep`; `readSymbol` -> `smg.read(p, sym)`; `hover` -> `smg.def(..., { hover })`; `patch` -> `smg.edit(p, { oldText, newText })`. Legacy QuickJS helpers + `diff`/`recent`/`verify` remain available via CLI or runtime compatibility without bloating `tools/list`.)_

### Default and 1-Tool Surfaces

- **`--toolset cli` (1 tool: `cli`, no QuickJS/LSP):** chains up to 8 read-only commands via `&&` (`search` w/ `-o`/`-c`/`--no-inline`, `regex`/`-r` w/ `-o`, `files`, `outline`, `symbol <path:sym1,sym2...> [--start-line N]`, `status`) on the warm daemon with partial-batch fault tolerance, `<=150L` Cascade Auto-Inline, and full AST symbol reads (byte-bounded by `SMGREP_MAX_OUTPUT_BYTES`; raw line-range `read` stays disabled; `repo-map`/`diff`/`recent` are omitted from agent `cli`).
- **Default, `--toolset cli-hybrid` (adds lean `execute` via `CLI_HYBRID_EXECUTE_DTS` + hard `CLI_HYBRID_ALLOWED_METHODS` allowlist):** exposes `cli` plus `execute` scoped strictly to the 5 LSP/edit methods `smg.refs`, `smg.def` (hover kept internal), `smg.diag`, `smg.rename`, and `smg.edit` (with internal `"patch"` for literal edits), blocking `repoMap`/`outline`/`read`/`status`/`search`/`lookup`/`regex`/`files`/`verify`/`hover`/`diff`/`recent` inside QuickJS.

## 2. CLI-Only Surface (`smgrep <subcommand>`)

- `smgrep "<part>" ["<part>" ...]` (same as `search`): updates the index, joins up to 4 descriptions and prints up to 5 code blocks across at least 3 distinct files when available within `16,000` chars plus one line for each of the next 10 candidates (`brief.rs`). `-o`, `-m`, `-c`, `--snippet`, `--per-file`, `--strict`, `--json`, `--jsonl`, `--hybrid`, `--sem`, or `--lex` print the plain list of locations and take one query.
- `init` (generates `.smgrepignore` + `.smgrep.toml`), `trust` (`--status | --revoke | --list`), `index`, `clean`, `doctor [--json]`, `daemon`, `cli "<batch>"` (brief for flagless `search`; cascade for `regex`/flagged `search`, matching MCP `cli`), `mcp [--toolset hybrid|cli|cli-hybrid] [--with-lsp] [--read-only] [--no-verify]`, plus CLI mirrors (`files`, `regex`, `outline`, `read`, `read-symbol`/`symbol`, `status`, `search`, `diff`, `recent`, `repo-map`, `verify [--cmd ...] [--filter <PATTERN>]`).

## 3. Internal Engine Modules (Not Exposed as Tools)

- `ignore_rules.rs`: built-in noise guard skipping `.next/`, `node_modules/`, `target/`, `.venv/`, media/PDF/audio/font/binary assets by default (images/PDFs are only discovered when `.smgrep.toml` `[visual].enabled = true`; audio files only when `[audio].enabled = true`), and minified bundles.
- `visual.rs`: opt-in visual preprocessor filtering icons below `min_width`/`min_height`, resizing images (`max_edge`), and rasterizing PDF pages via `pdftoppm`.
- `audio.rs`: opt-in audio preprocessor converting/slicing audio via `ffmpeg` into `16 kHz` mono PCM WAV windows bounded by `window_seconds` and `max_audio_seconds`.
- `chunker.rs`, `embedder/`, `suggest.rs`, `watch.rs`, `repo_config.rs`.

## 4. External Fallback Boundary (`serena`)

- `serena` is **not** required for TS/JS, Rust, Python, Go, C/C++, Java, or C# (`smgrep` talks LSP JSON-RPC directly to `typescript-language-server`, `rust-analyzer`, `basedpyright`/`pyright`, `gopls`, `clangd`, `jdtls`, and `csharp-ls`), nor for languages configured via `[lsp.<name>]` in `.smgrep.toml`.
- Keep `serena` only as an explicit override/fallback (`SMGREP_LSP_COMMAND=serena`, taking highest precedence over `.smgrep.toml` `[lsp]` and built-in native servers), `.serena/memories`, `insert_before_symbol` / `insert_after_symbol`, `safe_delete_symbol`, and `replace_in_files`.
