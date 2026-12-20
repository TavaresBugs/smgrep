<div align="center">

<img src="assets/hero.svg" alt="SMGrep banner with >SMGrep terminal wordmark and tagline: Local semantic code search for you and your coding agent" width="100%" />

[![CI](https://img.shields.io/github/actions/workflow/status/TavaresBugs/smgrep/ci.yml?style=flat&label=CI&labelColor=111113&color=242428)](https://github.com/TavaresBugs/smgrep/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-242428?style=flat&labelColor=111113&logo=apache&logoColor=A1A1AA)](LICENSE)
[![Built with Rust](https://img.shields.io/badge/Built%20with-Rust-242428?style=flat&labelColor=111113&logo=rust&logoColor=A1A1AA)](Cargo.toml)
[![MCP: --toolset cli](https://img.shields.io/badge/MCP---toolset%20cli-242428?style=flat&labelColor=111113&logo=modelcontextprotocol&logoColor=A1A1AA)](#how-to-use)
[![Models: EmbeddingGemma 2](https://img.shields.io/badge/Models-EmbeddingGemma%202-242428?style=flat&labelColor=111113&logo=google&logoColor=A1A1AA)](#quick-start)

</div>

# SMGrep

Local semantic code search, exact regex, and code-structure reading in one Rust binary (`v1.2.1`). Search by meaning across languages at ~20 ms locally, jump straight to the right lines instead of reading whole files, and let coding agents batch up to 8 lookups in one call via MCP `--toolset cli`.

![Comparison showing how SMGrep replaces exact-word guessing and full-file reads with ranked semantic results, compact line pointers, and single-turn batching](docs/images/overview.svg)

_Find by meaning, read less, and batch checks locally — see [Architecture](#architecture) for how the pieces fit together._

## Quick start

Prerequisites: a prebuilt CPU binary from [GitHub Releases](https://github.com/TavaresBugs/smgrep/releases/latest) (`linux-x86_64`, `macos-aarch64`, `windows-x86_64`) or [Rust](https://rustup.rs) — no account, no API key.

```bash
cargo install --locked --git https://github.com/TavaresBugs/smgrep smgrep-cli

cd your-project
smgrep index
smgrep "where do we validate file paths"
```

The first `smgrep index` downloads the CPU embedding model (`mxbai-xsmall`, Apache-2.0) once; after that it works offline.

<details>
<summary>Optional GPU preset (EmbeddingGemma 2, ~550 MiB VRAM)</summary>

Requires an NVIDIA GPU and a CUDA build of [`llama-server`](https://github.com/ggml-org/llama.cpp) (`b12969` or newer) in `PATH`.

```bash
cargo install --locked --force --git https://github.com/TavaresBugs/smgrep smgrep-cli --features cuda
smgrep doctor
smgrep index --switch-model
```

> **Upgrading:** run `smgrep doctor` (or `which -a smgrep`) to remove duplicate older binaries between `~/.local/bin/smgrep` and `~/.cargo/bin/smgrep`. Restart your MCP client after upgrading so updated tool schemas load.

</details>

## Features

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/demo-whisper.svg" alt="Terminal output of a Portuguese semantic query returning ranked Python files in openai/whisper" width="100%" /><br />
      <b>Cross-language semantic search.</b> A Portuguese query finds English Python code in <code>openai/whisper</code> with zero shared keywords (GPU preset, offline).
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/demo-cli-batch.svg" alt="Terminal output of smgrep cli chaining semantic file search and regex with automatic 6-line function inlining" width="100%" /><br />
      <b>Single-turn <code>cli</code> batching + cascade.</b> Chain up to 8 commands with <code>&amp;&amp;</code>; short matching symbols (<code>&lt;=150L</code>) inline automatically inside the 24 KB cap.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/demo-regex-symbol.svg" alt="Terminal output of smgrep -r with AST symbol tags followed by batched smgrep symbol reading two symbols from cascade.rs" width="100%" /><br />
      <b>Zero-AI regex + batched AST symbols.</b> <code>smgrep -r</code> loads zero embeddings and tags matches with AST bounds; <code>symbol path:a,b</code> reads complete bodies in one call.
    </td>
    <td width="50%" valign="top">
      <img src="assets/benchmark-chart.svg" alt="Chart comparing query latency and Semantic Recall@5 across rg, smgrep, ck, and mgrep on 104 openai/whisper queries" width="100%" /><br />
      <b>104-query Whisper benchmark.</b> GPU reaches 100% R@5 (21.4 ms p50, 0.936 MRR@5) and CPU reaches 93.8% semantic R@5 (19.6 ms p50), both offline.
    </td>
  </tr>
</table>

<sub>Corpus is 32 files (RTX 3070 Laptop); default noise guard skips <code>*.tiktoken</code> (155 vs. 1,981 raw chunks). See <a href="docs/BENCHMARK.md">full methodology &amp; caveats</a>.</sub>

## How to use

Run commands directly in your terminal, or chain read-only commands inside `smgrep cli` / MCP `--toolset cli` (`--no-inline` is `cli`-only; `--snippet N` is explicit opt-in).

| Command                                        | Does                                                                                    |
| :--------------------------------------------- | :-------------------------------------------------------------------------------------- |
| `smgrep "retry logic for failed requests"`     | Hybrid semantic + BM25 search; returns file + lines (add `-o` for paths only)           |
| `smgrep -m 4 "retry logic" --path src/`        | Limit hits and scope results under `src/` (supports `!prefix` exclusions)               |
| `smgrep -c "retry logic"` / `--snippet 5`      | Opt in to full chunk content (`-c`) or a centered 5-line anchor preview (`--snippet 5`) |
| `smgrep -r "TODO\|FIXME" --glob "*.rs"`        | Deterministic regex search (`grep-searcher`), zero embeddings, `.smgrepignore`-aware    |
| `smgrep -r -F "parse_config(" -C 2`            | Fixed literal match with 2 lines of context (`-l` / `-o` for paths only)                |
| `smgrep outline src/main.rs`                   | Tree-sitter AST symbol names and `[Lstart-end]` bounds without function bodies          |
| `smgrep symbol a.rs:fn1,fn2 b.rs:fn3`          | Read complete AST symbol bodies across files (`<=150L` cap per symbol)                  |
| `smgrep cli 'search -o "..." && regex "A\|B"'` | Warm batch runner (up to 8 read-only cmds, `<=150L` cascade, `--no-inline` supported)   |
| `smgrep index` / `status` / `doctor` / `init`  | Incremental index update, index stats, runtime diagnostics, or `.smgrep.toml` setup     |

### Use it from your agent

```json
{
  "mcpServers": {
    "smgrep": {
      "command": "smgrep",
      "args": ["mcp", "--toolset", "cli", "--root", "."]
    }
  }
}
```

`--toolset cli` exposes **1 tool** (`cli`) on the warm daemon with zero QuickJS or LSP schema cost. Pass `--with-lsp` (or `--toolset cli-hybrid`) to add lean `execute` (`smg.refs`, `smg.def`, `smg.diag`, `smg.rename`, `smg.edit`); omit `--toolset` only for the legacy 3-tool `hybrid` surface (`search`, `grep`, `execute`).

| Agent       | Copy [`skills/smgrep/`](skills/smgrep/SKILL.md) to                       |
| :---------- | :----------------------------------------------------------------------- |
| Claude Code | `.claude/skills/smgrep/` (or `python3 scripts/package-skill.py`)         |
| Antigravity | `.agents/skills/smgrep/` (or `~/.gemini/config/skills/smgrep/` globally) |

## Architecture

![Five-layer view of SMGrep from terminal app and AI agent bridge down to batching limits, local search engine, and shared safety rules](docs/images/architecture.svg)

_Main dependencies only — `smgrep-cli` and `smgrep-mcp` also call `smgrep-engine` and `smgrep-core` directly._

| Concern               | How                                                                           | Decision                                                                                                                     |
| :-------------------- | :---------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------- |
| Instant follow-ups    | Background daemon stays warm on `127.0.0.1:4444` (private token, auto-idles)  | [`discovery.rs`](crates/smgrep-engine/src/daemon/discovery.rs) avoids reloading embedding models on every query (~20 ms p50) |
| Better code ranking   | Combines meaning (vectors) + exact words (BM25), downranks docs/data/tests    | [`reranker.rs`](crates/smgrep-engine/src/reranker.rs), [`search.rs`](crates/smgrep-engine/src/search.rs) need no reranker    |
| Zero-AI exact search  | Runs `grep-searcher` directly while honoring `.gitignore` and `.smgrepignore` | [`main.rs`](crates/smgrep-cli/src/main.rs) handles literal/regex lookups without touching GPU or model memory                |
| Lower token usage     | Returns pointers or full short functions (`<=150L`), never loose snippets     | [`cascade.rs`](crates/smgrep-sandbox/src/cascade.rs) cuts duplicate file reads and keeps answers compact                     |
| Fewer agent calls     | Chains up to 8 read-only commands inside one `24 KB` response cap             | [`cli.rs`](crates/smgrep-sandbox/src/cli.rs), [`lib.rs`](crates/smgrep-core/src/lib.rs) prevent context flooding             |
| Opt-in language tools | Talks directly to native LSP servers only when `--with-lsp` is passed         | [`native.rs`](crates/smgrep-engine/src/lsp/native.rs), [`lib.rs`](crates/smgrep-mcp/src/lib.rs) keep default MCP minimal     |

---

[How to use](docs/HOW_TO_USE.md) · [EDGE playbook](docs/EDGES.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARK.md) · [Capabilities](CAPABILITIES.md) · [Security](SECURITY.md)

Apache-2.0, including the default models (`mxbai-xsmall`, `embeddinggemma-2-q8-768`). Optional legacy `--rerank` uses `jina-reranker-v2-base-multilingual` (CC-BY-NC-4.0, non-commercial).
