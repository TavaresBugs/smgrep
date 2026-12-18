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
smgrep "retry logic" --path src/ -m 5       # only under src/, top 5
smgrep "retry logic" --snippet 5            # with a code preview
```

**Search exact text or regex** (no index needed)

```bash
smgrep -r "TODO|FIXME" --glob "*.rs"
smgrep -r -F "parse_config(" -C 2           # literal text, 2 lines of context
```

**Explore without opening whole files**

```bash
smgrep repo-map                             # most central files and signatures
smgrep outline src/main.rs                  # symbols and line bounds in a file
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

Passing `--toolset cli-hybrid` opts into the experimental 2-tool warm-daemon surface (`cli` batch locator with `<=150L` cascade auto-inline + `execute` strictly for LSP/edits, delegating remaining reads to your host's native `read_file`; mixed single-run results with `n = 1` — see [Experiment 4](docs/BENCHMARK.md#experiment-4-cli-hybrid-and-round-3-evolution) and [EDGE playbook](docs/EDGES.md)). Omitting `--toolset` exposes the default 3-tool surface (`hybrid`: declarative read-only `search` and `grep`, plus Code Mode `execute` with 9 `smg.*` methods including `smg.read`), suited for backwards compatibility, clients requiring strict JSON schemas, or hosts lacking native `read_file` (used in Exp. 1–3 below).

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

- Default 3-tool MCP (`search`, `grep`, `execute`): use `search` for unfamiliar behavior (`mode: "lex"` for BM25), `grep` for exact identifiers (omit `pattern` to list files), and `execute` (`smg.outline`, `smg.read`, `smg.refs`, `smg.def`, `smg.diag`, `smg.edit`) for AST slices and LSP/edits.
- `--toolset cli-hybrid` (`cli`, `execute`): use `cli` (`smgrep search`, `-r`, `outline`, `files`/`repo-map`) to locate & cascade-inline short symbols (`<=150L`), read larger spans via native `read_file`, and reserve `execute` for LSP/edits (`smg.refs`, `smg.def`, `smg.diag`, `smg.rename`, `smg.edit`).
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

¹ 80 natural-language queries. The corpus is small (31 files), so read these as a sanity check, not a general ranking.
² All 104 queries; higher means the right file ranks closer to first.

### Held-Out Agentic Workflow (Hybrid `smgrep` vs. Raw Native)

Paired runs of a coding agent on two private repositories (a `1,238`-file TypeScript/Next.js monorepo working tree in Exp. 1–3 — or clean `1,235`-file checkout `d3efd47` in Exp. 4 — with an active TypeScript language server, and a `930`-file Kotlin/Java/JNI C++/Rust app with none), comparing **SMGrep 3-Tool Hybrid** (`search` + `grep` + `execute`) against **Raw Native** (shell `rg` + file reads). Exp. 1–3 forced both arms (Hybrid had to use smgrep, Raw could not); [Experiment 4](docs/BENCHMARK.md#experiment-4-cli-hybrid-and-round-3-evolution) also reports free-adoption Round 3 (`30` runs) and exploratory `--toolset cli-hybrid` single runs. Repositories are private and single-run cells carry unmeasured variance, so these workflows are **not reproducible**. They measure context cost and time, not retrieval quality (the Whisper table above covers that).

![Agentic benchmark: SMGrep Hybrid vs. Raw Native](assets/benchmark-agentic.svg)

| Slice                                                                    |        Fresh input tokens |          Cache-read tokens |              Task payload (KB) |          Total wall time | Note                                                                                 |
| :----------------------------------------------------------------------- | ------------------------: | -------------------------: | -----------------------------: | -----------------------: | :----------------------------------------------------------------------------------- |
| **All 6 tasks (12 runs)**                                                | **-41.6%** (1.45M → 844k) | **-41.9%** (11.1M → 6.46M) | **-33.5%** (2,092.5 → 1,392.1) | **-20.0%** (820s → 656s) | Includes +11.7% output tokens; -29.7% KB incl. cold-start schema reads               |
| **Codebase A** (TS/Next, LSP)                                            |  **-47.4%** (813k → 428k) | **-57.8%** (6.77M → 2.85M) |   **-46.8%** (1,127.7 → 600.1) | **-39.1%** (537s → 327s) | -34.4% turns, -32.5% task calls                                                      |
| **Codebase B** (Kotlin/JNI, no LSP)                                      |  **-34.1%** (632k → 417k) | **-17.2%** (4.36M → 3.61M) |     **-17.9%** (964.8 → 792.0) | **+16.3%** (283s → 329s) | Granular `grep` fallback increased calls (+5.3%) & output tokens (+23.7%)            |
| **Round 2, reads with no identifier in the prompt** (`3` tasks)          |      +15.8% (500k → 579k) |  **-4.9%** (2.93M → 2.78M) |      **-6.7%** (787.9 → 735.3) |      +3.8% (289s → 300s) | A tie on time. Started with `search` in `3/3` (Hybrid was told to use smgrep)        |
| **Round 2, code edits** (`2` tasks, checked with `tsc` + `vitest`)       |      +12.0% (137k → 153k) |   **-12.9%** (720k → 627k) |      **-50.3%** (141.9 → 70.5) |  **-2.0%** (153s → 150s) | **-37.8%** calls; same test results                                                  |
| **Follow-up on repo A after a skill rewrite** (`2` reads, single runs)   |  **-24.2%** (402k → 305k) | **-32.8%** (4.55M → 3.06M) |     **-13.7%** (689.3 → 595.1) | **-21.3%** (263s → 207s) | Encouraging, not proven; the Raw baseline for one task was reused                    |
| **Round 3 on repo A, free adoption** (`30` runs: `3-tool` + `read_file`) | **-5.1%** (1.89M → 1.80M) | **-16.4%** (22.6M → 18.9M) |  **-5.5%** (3,599.7 → 3,400.8) |  +1.6% (1,785s → 1,814s) | Unforced adoption (`n = 30`); `SKILL.md` v2 pushed `read_file`, mostly overlaps/ties |

[Setup, column meanings, per-task tables, Experiment 4 (`cli-hybrid` + Round 3) and limitations](docs/BENCHMARK.md#agent-experiments-does-the-hybrid-tool-surface-help-a-coding-agent)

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
