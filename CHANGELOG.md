# Changelog

## v1.2.0

Changes after `v1.1.1` (`0d65cec`):

- **Opt-In Visual Search (Images & PDFs via `mmproj`, shared `1024d` space)**: Added `[visual]` configuration in `.smgrep.toml` (disabled by default: `enabled = false`, `extensions = ["png", "jpg", "jpeg", "webp", "pdf"]`, `min_width = 128`, `min_height = 128`, `max_edge = 1120`, `max_pdf_pages = 30`, `pdf_dpi = 150`). Images are dimension-checked and resized natively (`image` crate); PDFs are rasterized per page via Poppler `pdftoppm` in an auto-cleaned temporary directory.
- **Strict On-Demand `mmproj` Lifecycle**: Pinned `mmproj-Nemotron-3.5-Embed-1B-BF16.gguf` (`maternion/Nemotron-3.5-Embed-1B-GGUF@2629508ae2baf624c6450c6195535999919edf94`, SHA-256 `fbd41e35...8cd09`), downloaded/reused only when `[visual].enabled = true` and unloaded immediately after visual indexing so the search daemon remains lightweight (`~+1.55 GiB` VRAM text-only) and existing `1024d` indexes upgrade incrementally without reindexing code.
- **Hybrid Visual Ranking & Fault Isolation (`IndexReport.warnings`)**: Added `visual_rrf_multiplier` (`1.95x` when visual chunks lack a BM25 match) and skipped micro-chunk penalty for visual hits (`1.0`). Corrupted images/PDFs, missing `pdftoppm`, `max_pdf_pages` truncation, `.smgrepignore` extension blocks, unsupported models (e.g., `mxbai-xsmall`), or offline `mmproj` failures are isolated into `IndexReport.warnings` instead of aborting code indexing.
- **Binary Read Guard & Unified Output Formatting**: Blocked binary and visual files in `read_lines` (`smgrep read` / `smg.read`) with an actionable error message, unified CLI & MCP visual headers (`./path [page N, visual] (XX.X% match)` and `./path [visual WxH] (XX.X% match)`), grouped `smg.regex`/`smg.refs` by file with extension syntax highlighting, aligned `{line} | ` numbering in `smg.read`/`smg.readSymbol`, and kept `## key` sections consistent in grouped objects.
- **Diagnostics & Windows Portability**: Extended `smgrep doctor` with `llama-server -mm` capability detection, `nemotron-3.5-mmproj` status, and `pdftoppm` lookup; added `USERPROFILE` home fallback + `llama-server.exe` detection and captured `llama-server` startup `stderr` tails on failure.

## v1.1.1

Changes after `v1.1.0` (`67cb861`):

- **MCP Security & SDK Upgrade (`rmcp 3.15.0`)**: Upgraded `rmcp` from `0.9.1` to `3.15.0`, resolving `RUSTSEC-2026-0462` and `RUSTSEC-2026-0189`, and updated the stdio JSON-RPC sanitizer (`is_known_client_jsonrpc_message`) to handle `rmcp 3.15` `CustomRequest`/`CustomNotification` variants cleanly.
- **Expanded Built-in Native LSPs**: Extended `NativeServerKind` beyond TypeScript/JS, Rust, and Python to support **Go** (`gopls` for `.go`), **C/C++** (`clangd` for `.c`/`.h`/`.cc`/`.cpp`/`.cxx`/`.hpp`), **Java** (`jdtls` for `.java`), and **C#** (`csharp-ls` for `.cs`) with non-blocking detection in `smgrep doctor`.
- **Extensible `.smgrep.toml` `[lsp.<name>]` Configuration**: Added custom `--stdio` LSP registration and overrides (`extensions`, `command`, `args`, `language_id`) in `RepoConfig` with strict precedence (`SMGREP_LSP_COMMAND` > `.smgrep.toml` `[lsp]` > built-in native LSPs), plus unit test coverage and `smgrep doctor` reporting.
- **Documentation & Hero Demo Alignment**: Replaced legacy `reranker.rs`/`Qwen3` hero CLI/MCP examples in `README.md` and `assets/demo-terminal.svg` with verbatim 1-shot `Nemotron-3.5-Embed-1B` outputs, documented the 7 built-in LSPs + `[lsp.<name>]` recipes, and re-verified `100.00%` Recall@5 (`27.98 ms` p50) with zero regression on `openai/whisper`.

## v1.1.0

Changes after `v1.0.1` (`f74e570`):

- **Default GPU Embedder Upgrade (`nemotron-3.5-embed-q6-1024`)**: Promoted `Nemotron-3.5-Embed-1B` (`Q6_K`, `1024d` MRL, commercially friendly `OpenMDW-1.1`) as the `--features cuda` default embedder with bidirectional `--pooling mean`, Flash Attention (`-fa on`), token-length sorted HTTP micro-batching, UTF-8 safe pre-clipping, pinned Hugging Face commit revisions + SHA-256 verification on both GGUF and `tokenizer.json`, same-dimension `model_id` mismatch rejection tests (`smgrep index --switch-model` migration), and upgraded `smgrep doctor` integrity/capability checks (`nemotron-3.5-embed-q6-512` and legacy `qwen3-emb-0.6b-gguf` remain selectable; CPU builds keep `mxbai-xsmall` default; `--rerank` retired as default recommendation while kept as legacy optional flag, eliminating the default `CC-BY-NC-4.0` dependency). On the 104-query `openai/whisper` benchmark, 1-shot `nemotron-3.5-embed-q6-1024` reached `100.00%` Recall@5 (`90.38%` R@1, `0.9471` MRR@5) in `27.98 ms` p50 with `+1550 MiB` VRAM.
- **Index Storage & Limits (`SMGREP_LMDB_MAP_MB`)**: Made LMDB virtual map size configurable via `SMGREP_LMDB_MAP_MB` (default `512` MiB), added clear `MDB_MAP_FULL` error guidance across Arroy/LMDB writes and commits, empirically measured default `512 MiB` chunk ceilings (~`53,625` chunks at `384d`, ~`29,875` chunks at `1024d` with ~2 KB chunks), and added the **When not to use / limits** section to `README.md`.
- **Security & Daemon Hardening**: Enforced loopback-only daemon host validation (`127.0.0.1`, `localhost`, `::1`, or any loopback IP) prior to `TcpListener::bind` unless `SMGREP_ALLOW_NON_LOOPBACK=1` is set; stopped swallowing `0700` `runtime_dir` permission errors in `write_discovery_atomic` (aborting before writing the token); updated `SECURITY.md`; added daemon unit and integration tests for non-loopback rejection/override.
- **Path Guard Coverage (`smgrep-core`)**: Added offline unit test coverage for `validate_rel_path_lexical` and `resolve_workspace_path_checked` (including `..`, `a/../b`, valid `a..b.rs`, `/etc/passwd`, `\srv\x`, `C:\x`, `D:bar`, NUL bytes, blank strings, internal/external/broken Unix symlinks preserving oracle-free `Escape`, and in-workspace `NotFound`).
- **MCP Schema, Sandbox & Skill Alignment (`7f39c84`, `55d5256`)**: Added `{ root?: string }` and `verify({ filter })` to the QuickJS `smg.*` TypeScript declarations in `tools/list`, enforced a 150-line default cap on `smg.read`, tightened default `files`/`refs`/`diag` limits (`60`/`25`/`25`), added single-turn compound `execute` recipes in `configs/antigravity.skill.md`, and asserted `root` + `verify.filter` in `mcp_stdio_e2e` alongside synchronized `CAPABILITIES.md` and `docs/HOW_TO_USE.md`.
- **CI, Release & Code Quality**: Formatted the entire workspace with `cargo fmt --all`, fixed all Clippy `-D warnings` diagnostics without suppression attributes, added multi-OS CI (`ubuntu-latest`, `macos-latest`, `windows-latest`), `cargo-audit`, and deterministic `benchmarks/render_svgs.py` verification in `.github/workflows/ci.yml` (fixing Windows `PATH` separator and `verify` test quoting), and added tag-triggered CPU release builds (`.github/workflows/release.yml`) for `linux-x86_64`, `macos-aarch64`, and `windows-x86_64`.

## v1.0.1

Incremental fixes and documentation alignment between `v1.0.0` (`7e58a91`) and tag `v1.0.1` (`f74e570`):

- **Documentation & Contract Alignment (`f74e570`)**: Synchronized `README.md` (mermaid diagram for `readSymbol`/`hover`, fenced Markdown output examples with path headers, and `smgrep doctor` LSP server status), `CONTRIBUTING.md` (`CAPABILITIES.md` contract parity note), `CHANGELOG.md`, and `configs/antigravity.skill.md` (`repoMap`, `hover`, `verify`).
- **Direct Native LSP, AST Ergonomics & Noise Guard (`3299db8`, `5457edf`, `194d553`, `b6eac1d`)**: Added direct native LSP JSON-RPC 2.0 (`typescript-language-server`, `rust-analyzer`, `basedpyright`/`pyright` with optional `SMGREP_LSP_COMMAND=serena` fallback, cold-start readiness, and `edit_symbol` naming), `smg.readSymbol`, AST `repoMap` / `smgrep repo-map`, `.smgrep.toml`-driven `verify`, `smgrep init`, built-in noise guard, Antigravity MCP notification sanitizer, deleted-executable daemon re-spawn handling, unified extension-aware Markdown rendering, `CAPABILITIES.md`, `docs/HOW_TO_USE.md`, and `docs/BENCHMARK.md`.
- **CPU Default & Consistency Fixes (`c65626f`)**: Standardized CLI/engine user strings to English and made the portable CPU embedder (`mxbai-embed-xsmall-v1`) the default build preset (`--features cuda` opt-in).

## v1.0.0

Initial public release of **SMGrep** (`smgrep`) (`7e58a91`):

- Local hybrid code search engine combining `Qwen3-Embedding-0.6B-GGUF` (via managed `llama-server`) or CPU-only `mxbai-embed-xsmall-v1` with Tantivy BM25 and Weighted RRF (`k = 60`).
- Coherent Tree-sitter chunking (~65 lines) and code-first pre/post hygiene filters.
- Optional opt-in cross-encoder reranking (`jina-reranker-v2-base-multilingual` FP16 ONNX, CUDA EP with CPU fallback; `CC-BY-NC-4.0`) and sensitive `--snippet N` anchor windows.
- `mgrep`-style direct CLI (`smgrep "<query>"`) and built-in deterministic regex mode (`smgrep -r "<pattern>"`).
- Single-tool QuickJS Code Mode MCP server (`smgrep mcp`, `execute` tool with `smg.*` namespace) and on-demand `serena` LSP bridge.
- Multi-workspace loopback daemon with `0600` bearer token auth, idle shutdown timers, secret redaction, and path traversal protection.
