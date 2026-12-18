<div align="center">

<img src="assets/hero.svg" alt="SMGrep — Local semantic code search for you and your coding agent" width="680" />

[![CI](https://github.com/TavaresBugs/smgrep/actions/workflows/ci.yml/badge.svg)](https://github.com/TavaresBugs/smgrep/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg?logo=apache&logoColor=white)](LICENSE)
[![Built with Rust](https://img.shields.io/badge/Built%20with-Rust-orange.svg?logo=rust&logoColor=white)](Cargo.toml)
[![MCP: Code Mode (smg.*)](https://img.shields.io/badge/MCP-Code%20Mode%20%28smg.*%29-6E56CF.svg?logo=modelcontextprotocol&logoColor=white)](#use-it-from-your-agent)
[![Models: EmbeddingGemma 2](https://img.shields.io/badge/Models-EmbeddingGemma%202-4285F4.svg?logo=google&logoColor=white)](#gpu-preset-optional)

</div>

A Portuguese question over English Python code with zero shared keywords (GPU preset, on [openai/whisper](https://github.com/openai/whisper)):

<div align="center">
<img src="assets/demo-whisper.svg" alt="SMGrep CLI demo showing a Portuguese semantic query hitting English Python code in openai/whisper" width="100%" />
<br /><br />
<img src="assets/demo-terminal.svg" alt="SMGrep CLI demo showing cross-language semantic snippet search and regex search" width="100%" />
</div>

## Quick start

Download a prebuilt CPU binary from [GitHub Releases](https://github.com/TavaresBugs/smgrep/releases/latest) (`linux-x86_64`, `macos-aarch64`, `windows-x86_64`), or build from source with [Rust](https://rustup.rs). No account, no API key:

```bash
cargo install --locked --git https://github.com/TavaresBugs/smgrep smgrep-cli

cd your-project
smgrep index
smgrep "where do we validate file paths"
```

The first `smgrep index` downloads the CPU embedding model once; after that it works offline.

## How to use

Run these inside your project.

**Search by meaning**

```bash
smgrep "retry logic for failed requests"
smgrep -o "retry logic"                    # unique file paths only
smgrep -c "retry logic" -m 4               # include matched snippet/code
smgrep "retry logic" --path src/ -m 5      # only under src/, top 5
smgrep "retry logic" --snippet 5           # with a 5-line code preview
```

**Search exact text or regex** (no index needed)

```bash
smgrep -r "TODO|FIXME" --glob "*.rs"
smgrep -r -o "verifyToken"                 # unique file paths only
smgrep -r -F "parse_config(" -C 2          # literal text, 2 lines of context
```

**Explore & read AST symbols without opening whole files**

```bash
smgrep outline src/main.rs                           # symbols and line bounds in a file
smgrep symbol src/auth.ts:verifyToken src/db.ts:open # complete AST symbols across files (<=150L each)
```

**Maintain the index**

```bash
smgrep index                                # update, only changed files
smgrep status                               # what is indexed
smgrep doctor                               # diagnose setup problems
smgrep init                                 # optional: per-project ignore rules and config
```

[Full guide: configuration, LSP, multimodal, models and environment variables](docs/HOW_TO_USE.md) · [EDGE playbook: when SMGrep wins + CLI vs. MCP trade-offs](docs/EDGES.md)

## Use it from your agent

```json
{
  "mcpServers": {
    "smgrep": {
      "command": "smgrep",
      "args": ["mcp", "--toolset", "cli-hybrid", "--root", "."]
    }
  }
}
```

Passing `--toolset cli` exposes a single warm-daemon `cli` tool (`search` with `-o`/`-c`/`--no-inline`, `regex`, `files`, `outline`, and batched `symbol path:sym1,sym2`, with `<=150L` cascade auto-inline), keeping QuickJS and LSP out of the default agent loop (add `--with-lsp` or `--toolset cli-hybrid` when LSP `execute` is explicitly needed). Omitting `--toolset` preserves the legacy default 3-tool surface (`hybrid`: `search`, `grep`, `execute`) for clients needing strict JSON schemas or lacking native `read_file`. See [EDGE playbook](docs/EDGES.md) for latency measurements and surface trade-offs.

### Teach your agent when to use it

Agents reach for grep by habit. Install the [workflow skill](skills/smgrep/SKILL.md) (plus [EDGE & troubleshooting references](skills/smgrep/references/workflows.md) and [`cli-hybrid` routing](skills/smgrep/references/cli-hybrid.md)) so yours knows when to search by meaning, use cascade auto-inlined results instead of duplicate file reads, and avoid search overhead on trivial single-file edits:

| Agent       | Copy `skills/smgrep/` to                                                      |
| :---------- | :---------------------------------------------------------------------------- |
| Claude Code | `.claude/skills/smgrep/` (or package with `python3 scripts/package-skill.py`) |
| Antigravity | `.agents/skills/smgrep/` (or `~/.gemini/config/skills/smgrep/` globally)      |

_(Single-file mirror: [`configs/antigravity.skill.md`](configs/antigravity.skill.md). For read-only auto-approved MCP sessions, pass `["mcp", "--toolset", "cli-hybrid", "--root", ".", "--read-only", "--no-verify"]`.)_

If your agent reads `AGENTS.md` or `CLAUDE.md`, add this too:

```markdown
## Code search

- `--toolset cli` (1 tool: `cli`): batch `search` (`-o` / `-c` / `--no-inline`), `regex` (`-o`), `outline`, and complete AST `symbol path:sym1,sym2`; read larger spans via native `read_file`.
- Add `--with-lsp` (or `--toolset cli-hybrid`) if you also want `execute` (`smg.refs`, `smg.def`, `smg.diag`, `smg.rename`, `smg.edit`).
```

## Why SMGrep

- **Your code stays on your machine.** No uploads, no telemetry.
- **Fast enough to call on every step.** About 20 ms per query with the local daemon.
- **More than search.** Regex, AST-aware reading and editing, LSP and Git, in the same binary.

## Benchmark

104 queries on `openai/whisper`, RTX 3070 Laptop.

|                           | Right file in top 5¹ | MRR@5² | Median query | Code leaves your machine |
| :------------------------ | -------------------: | -----: | -----------: | :----------------------: |
| **SMGrep, GPU**           |                 100% |   0.94 |        21 ms |            No            |
| **SMGrep, CPU** (default) |                  94% |   0.78 |        20 ms |            No            |
| mgrep (cloud)             |                  99% |   0.99 |     1,238 ms |           Yes            |

¹ 80 natural-language queries. The corpus is small (32 files), so read these as a sanity check, not a general ranking.
² All 104 queries; higher means the right file ranks closer to first. See [benchmarks & pending agentic tests](docs/BENCHMARK.md).

## GPU preset (optional)

Better ranking and better non-English queries, using EmbeddingGemma 2 (about 550 MiB of VRAM).

<details>
<summary>Setup</summary>

Needs an NVIDIA GPU and a CUDA build of [`llama-server`](https://github.com/ggml-org/llama.cpp) (`b12969` or newer) in your `PATH`.

```bash
cargo install --locked --force --git https://github.com/TavaresBugs/smgrep smgrep-cli --features cuda
smgrep doctor
smgrep index --switch-model
```

> **Upgrading:** if you previously installed a release binary (e.g. `~/.local/bin/smgrep`) and later run `cargo install` (`~/.cargo/bin/smgrep`), or vice versa, run `smgrep doctor` (or `which -a smgrep`) to remove duplicate older binaries. Updated CLI/MCP sessions auto-replace stale background daemons via `binary_fingerprint`; restart your MCP client after upgrading so updated schemas load.

</details>

## Limits

- The CPU default is weaker than the GPU preset on non-English queries (88% vs. 100% on the Portuguese set).
- Images, PDFs and audio are skipped unless you [enable them](docs/HOW_TO_USE.md).
- Very large monorepos need a bigger index limit (`SMGREP_LMDB_MAP_MB`).

## Documentation

[How to use](docs/HOW_TO_USE.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARK.md) · [Capabilities](CAPABILITIES.md) · [Security](SECURITY.md)

Apache-2.0, including the default models. The optional legacy reranker is CC-BY-NC-4.0 (non-commercial).
