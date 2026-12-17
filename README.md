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
smgrep outline src/main.rs                  # symbols in a file
smgrep read-symbol src/main.rs main         # one function body
smgrep read src/main.rs 10 40               # a line range
```

**Maintain the index**

```bash
smgrep index                                # update, only changed files
smgrep status                               # what is indexed
smgrep doctor                               # diagnose setup problems
smgrep init                                 # optional: per-project ignore rules and config
```

[Full guide: configuration, LSP, multimodal, models and environment variables](docs/HOW_TO_USE.md)

## Use it from your agent

```json
{
  "mcpServers": {
    "smgrep": { "command": "smgrep", "args": ["mcp", "--root", "."] }
  }
}
```

Your agent gets 3 tools: declarative read-only `search` and `grep` (zero JS boilerplate, `context`, and filtered file listing when omitting `pattern`), plus Code Mode `execute` (9 boosted `smg.*` methods) to `repoMap`, batch `outline`, smart `read` (lines or AST symbol), follow LSP `refs`/`def`(+hover)/`diag`/`rename`, and `edit` safely in one call.

### Teach your agent when to use it

Agents reach for grep by habit. Install the [workflow skill](skills/smgrep/SKILL.md) (plus its [troubleshooting reference](skills/smgrep/references/workflows.md)) so yours knows when to search by meaning and how to use `search`, `grep`, and the 9 `smg.*` calls:

| Agent | Copy `skills/smgrep/` to |
| :--- | :--- |
| Claude Code | `.claude/skills/smgrep/` (or package with `python3 scripts/package-skill.py`) |
| Antigravity | `.agents/skills/smgrep/` (or `~/.gemini/config/skills/smgrep/` globally) |

*(Single-file mirror: [`configs/antigravity.skill.md`](configs/antigravity.skill.md). For read-only auto-approved MCP sessions, pass `["mcp", "--root", ".", "--read-only", "--no-verify"]`.)*

If your agent reads `AGENTS.md` or `CLAUDE.md`, add this too:

```markdown
## Code search
Use smgrep `search` first when the task describes behavior without exact names, or the repo is unfamiliar or large (`search(query: "where do we retry failed requests")`, or `mode: "lex"` for fast BM25).
Use `grep` directly when you already know identifiers, literals or error codes (`context`, or omit `pattern` to list filtered files).
Use `execute` (`smg.outline`, `smg.read`, `smg.refs`, `smg.def`, `smg.diag`, `smg.edit`) to inspect symbols and make safe AST/LSP edits.
```

## Why SMGrep

- **Your code stays on your machine.** No uploads, no telemetry.
- **Fast enough to call on every step.** About 20 ms per query with the local daemon.
- **More than search.** Regex, AST-aware reading and editing, LSP and Git, in the same binary.

## Benchmark

104 queries on `openai/whisper`, RTX 3070 Laptop.

| | Right file in top 5¹ | MRR@5² | Median query | Code leaves your machine |
| :--- | ---: | ---: | ---: | :---: |
| **SMGrep, GPU** | 100% | 0.94 | 21 ms | No |
| **SMGrep, CPU** (default) | 94% | 0.78 | 20 ms | No |
| mgrep (cloud) | 99% | 0.99 | 1,238 ms | Yes |

¹ 80 natural-language queries. The corpus is small (31 files), so read these as a sanity check, not a general ranking.
² All 104 queries; higher means the right file ranks closer to first.

### Held-Out Agentic Workflow (Hybrid `smgrep` vs. Raw Native)

12 isolated subagent runs across 6 multi-file engineering tasks on two private repositories (1,238-file TypeScript/Next.js monorepo with TS LSP; 930-file Kotlin/Java/JNI C++/Rust app with no LSP server active, `embeddinggemma-2-q8-768`). Both arms achieved 100% primary-target coverage. These repositories are private, so this run is **not reproducible** by others and its prompts named identifiers (it measures context cost and latency, not semantic retrieval quality).

![Agentic benchmark: SMGrep Hybrid vs. Raw Native](assets/benchmark-agentic.svg)

| Slice | Fresh input tokens | Cache-read tokens | Task payload (KB) | Total wall time | Note |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **All 6 tasks (12 runs)** | **-41.6%** (1.45M → 844k) | **-41.9%** (11.1M → 6.46M) | **-33.5%** (2,092.5 → 1,392.1) | **-20.0%** (820s → 656s) | Includes +11.7% output tokens; -29.7% KB incl. cold-start schema reads |
| **Codebase A** (TS/Next, LSP) | **-47.4%** (813k → 428k) | **-57.8%** (6.77M → 2.85M) | **-46.8%** (1,127.7 → 600.1) | **-39.1%** (537s → 327s) | -34.4% turns, -32.5% task calls |
| **Codebase B** (Kotlin/JNI, no LSP) | **-34.1%** (632k → 417k) | **-17.2%** (4.36M → 3.61M) | **-17.9%** (964.8 → 792.0) | **+16.3%** (283s → 329s) | Granular `grep` fallback increased calls (+5.3%) & output tokens (+23.7%) |
| **Round 2 baseline — Semantic reads (`S1`–`S3`, 6 runs)** | +15.8% (500k → 579k) | **-4.9%** (2.93M → 2.78M) | **-6.7%** (787.9 → 735.3) | +3.8% (289s → 300s) | Pre-skill-v2 baseline; **100%** (`4/4`) first-call `search` on zero-symbol prompts |
| **Round 2 follow-up — `Codebase A` semantic (`S1 v2` + `S4`, 4 runs)** | **-24.2%** (402k → 305k) | **-32.8%** (4.55M → 3.06M) | **-13.7%** (689.3 → 595.1) | **-21.3%** (263s → 207s) | Skill v2 anti-duplication routing; **-26.5%** turns (`49` → `36`), `0` errors |
| **Round 2 — TS write & refactor (`W1`–`W2`, 4 runs)** | +12.0% (137k → 153k) | **-12.9%** (720k → 627k) | **-50.3%** (141.9 → 70.5) | **-2.0%** (153s → 150s) | **-37.8%** calls (`smg.rename`/`diag`/`edit`); `2/2` `tsc` + `vitest` pass |

[Method, all tools, per-task tables and how to reproduce](docs/BENCHMARK.md)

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
