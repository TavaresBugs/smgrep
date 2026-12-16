<div align="center">

<img src="assets/hero.svg" alt="SMGrep — Local-first semantic code search, regex, AST edit and QuickJS MCP in one Rust binary" width="100%" />

<p>
  <a href="https://github.com/TavaresBugs/smgrep/actions/workflows/ci.yml"><img src="https://github.com/TavaresBugs/smgrep/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0" /></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Built%20with-Rust-orange.svg" alt="Built with Rust" /></a>
  <a href="#mcp-integration-smgrep-mcp"><img src="https://img.shields.io/badge/MCP-1--Tool%20QuickJS%20(smg.*)-6E56CF.svg" alt="MCP Code Mode" /></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#comparison">Comparison</a> ·
  <a href="#benchmarks-openaiwhisper--104-queries">Benchmarks</a> ·
  <a href="#cli--mcp-reference">CLI &amp; MCP</a> ·
  <a href="#models--licenses">Models &amp; Licenses</a> ·
  <a href="#architecture--security">Architecture &amp; Security</a>
</p>

<img src="assets/demo-terminal.svg" alt="Verbatim SMGrep CLI output showing 1-shot semantic search with --snippet 5 and -r regex search" width="100%" />

</div>

---

**SMGrep** (`smgrep`) is a local-first code & multimodal search, AST inspection, and editing CLI/MCP written in Rust. It requires no user accounts, cloud API keys, or telemetry, and runs air-gapped once weights are cached in `~/.cache/smgrep/` (verified via SHA-256 on Hugging Face downloads and `smgrep doctor`).

---

## Quick Start

### 1. Portable CPU Setup (Recommended Starting Point)

Requires only Rust (`cargo`) and zero external runtime services. CPU builds default to `mxbai-xsmall` (`22.7M` / `384d`, `Apache-2.0`):

```bash
git clone https://github.com/TavaresBugs/smgrep.git && cd smgrep
cargo build --release -p smgrep-cli
install -m 755 target/release/smgrep ~/.local/bin/smgrep

smgrep doctor && smgrep index
smgrep "validate workspace path traversal" -m 5
smgrep -r "hygiene_multiplier" --path crates/smgrep-engine/src/search.rs -m 5
```

### 2. Optional GPU Upgrade (`--features cuda` + `llama-server`)

Building with `--features cuda` promotes `embeddinggemma-2-q8-768` (`EmbeddingGemma 2 Q8_0`, `768d`, `8k` context, `~296 MB`, **`Apache-2.0`**) as the 1-shot GPU default using `--pooling mean`, Flash Attention (`-fa on`), and native `title: {path} | text: ` formatting in `~566 MiB` VRAM — no cross-encoder reranker needed. Requires a CUDA [`llama-server`](https://github.com/ggml-org/llama.cpp) supporting `gemma-embedding2`, `--pooling mean`, `-fa on`, and `-mm` (verified on `b12969`) in `PATH`, `~/.cache/smgrep/bin/llama-server`, or `SMGREP_LLAMA_SERVER`:

```bash
cargo build --release -p smgrep-cli --features cuda
install -m 755 target/release/smgrep ~/.local/bin/smgrep

smgrep doctor && smgrep index
smgrep "bloqueio de leitura fora da raiz" -m 5
```

> **Compact MRL presets:** `--model embeddinggemma-2-q8-512` (`512d`) and `--model embeddinggemma-2-q8-256` (`256d`) offer smaller vectors; legacy `nemotron-3.5-embed-q6-1024` / `qwen3-emb-0.6b-gguf` remain selectable via `--switch-model` (also run `smgrep index --switch-model` when upgrading an existing `v1.1.x`/`v1.0.x` index).

---

## How It Works

### Indexing & Retrieval Pipeline

```mermaid
flowchart LR
  subgraph IDX["① Index (incremental · .smgrep/)"]
    direction TB
    SRC["Source files<br/>.gitignore · .smgrepignore"] --> AST["Tree-sitter AST<br/>symbol-aware chunks"]
    AST --> BM25[("Tantivy BM25<br/>camel / snake split")]
    AST --> EMB["Embedder<br/>EmbeddingGemma 2 Q8_0 (GPU, 768d)<br/>or mxbai-xsmall (CPU, 384d)"]
    MM["Opt-in Media (.smgrep.toml)<br/>[visual] pdftoppm · [audio] ffmpeg"] -.->|"on-demand mmproj-BF16<br/>(unloaded after index)"| EMB
    EMB --> VEC[("Arroy vectors<br/>shared space")]
  end

  subgraph QRY["② 1-Shot Query (CLI or MCP)"]
    direction TB
    IN["smgrep query<br/>or smg.search(...)"] --> RET["Hybrid Retrieve<br/>Vectors + BM25"]
    RET --> RRF["RRF k=60 + Hygiene<br/>1-shot · zero reranker"]
    RRF --> OUT["Ranked Hits<br/>path:lines · visual · audio"]
    OUT --> NEXT["--snippet N · readSymbol · LSP"]
  end

  IDX -.-> QRY
```

### Single-Tool MCP Sandbox Flow

```mermaid
sequenceDiagram
  autonumber
  participant C as AI Agent / MCP Client
  participant M as smgrep mcp (stdio)
  participant J as QuickJS Sandbox
  participant D as Local Daemon · LSP · Git
  C->>M: execute(js)
  M->>J: eval (32 MB RAM · 15s CPU)
  J->>D: smg.search / outline / readSymbol / refs / edit / verify
  D-->>J: structured matches, ≤150-line slices, JSON-RPC 2.0 & diffs
  J-->>M: auto-rendered Markdown text
  M-->>C: response (≤ 8 KB)
```

---

## Comparison

| Capability | **SMGrep** (`smgrep`) | **mgrep** ([mixedbread-ai/mgrep](https://github.com/mixedbread-ai/mgrep)) | **ck** ([BeaconBay/ck](https://github.com/BeaconBay/ck)) |
| :--- | :--- | :--- | :--- |
| **Data & Auth** | 100% local; zero accounts; HF weights cached once in `~/.cache/smgrep/` | Uploads files to Mixedbread cloud; requires `MXBAI_API_KEY` | 100% local; ONNX CPU models |
| **Search Modes** | 1-shot hybrid (`--hybrid`), `--sem`, `--lex`, parallel Rust `-r`, legacy `--rerank` | Cloud semantic, `--no-rerank` | `--sem`, `--lex`, `--hybrid`, regex |
| **Multimodal (`768d`)** | Opt-in `[visual]` (images + PDFs via `pdftoppm`) & `[audio]` (16 kHz WAV via `ffmpeg`) | Cloud multimodal sync | Not included |
| **Agent Integration** | Single MCP `execute` tool (18 `smg.*` JS helpers in QuickJS, `8 KB` cap) | IDE/CLI plugins | MCP server (`6` tools) |
| **Edit, AST, LSP & Git** | `patch`, `edit`, `readSymbol`, `repoMap`, `verify`, secret-redacted `diff`/`recent`, 7 native LSPs + `[lsp.*]` | Not included | Not included |
| **Whisper (104 Q)** | **`19.87 ms` p50** · **`6.66s` idx** (`100.00%` R@5, `0.9359` MRR@5 GPU); **`19.4 ms`** CPU | `1,238 ms` p50 (`98.8%` sem R@5, `0.986` MRR) | `565 ms` p50 (`71.3%` sem R@5, `722.8s` idx) |
| **License** | Apache-2.0 (`EmbeddingGemma 2` GPU & `mxbai-xsmall` CPU both `Apache-2.0`) | Apache-2.0 | MIT / Apache-2.0 |

---

## Benchmarks (`openai/whisper` · 104 Queries)

Reproducible comparison on [`openai/whisper`](https://github.com/openai/whisper) (`8609812`, **80 cross-language PT/EN + 24 exact queries**) on an RTX 3070 Laptop GPU (`8 GiB` VRAM). Filtering `*.tiktoken` BPE tables and penalizing `.ipynb` notebooks cuts the Whisper GPU index from `1,981` chunks (`59.99s`) down to **`155` source chunks (`6.66s` — 9.0x faster)** with **zero** `.tiktoken`/`.ipynb` Top-5 hits (`0/104`). Full breakdown and score-calibration details live in [docs/BENCHMARK.md](docs/BENCHMARK.md) and [`benchmarks/`](benchmarks/).

<div align="center">
<img src="assets/benchmark-console.svg" alt="Verbatim console comparison across ripgrep, ck, mgrep, and SMGrep on openai/whisper" width="100%" />
<br /><br />
<img src="assets/benchmark-chart.svg" alt="Speed p50 latency, Semantic Recall@5, MRR@5, and Footprint chart across local and cloud tools" width="100%" />
</div>

| Tool & Deployment | Index / Sync | Query p50 | Sem R@5 (80) | EN (40) | PT (40) | Exact D (24) | MRR@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`rg -F`** (Local exact baseline) | `0.0s` | **`6.5 ms`** | `0.0%` | `0.0%` | `0.0%` | **`100.0%`** | `0.231` |
| **`smgrep -r -F`** (Local parallel Rust regex) | `0.0s` | `7.3 ms` | `0.0%` | `0.0%` | `0.0%` | **`100.0%`** | `0.221` |
| **`smgrep --lex`** (Local BM25 only) | `(shared)` | `10.2 ms` | `86.3%` | `100.0%` | `72.5%` | **`100.0%`** | `0.851` |
| **`smgrep` 1-shot CPU** (`mxbai-xsmall`, Apache-2.0) | **`10.0s`** | **`19.4 ms`** | `90.0%` | **`100.0%`** | `80.0%` | `91.7%` | `0.714` |
| **`smgrep` 1-shot GPU** (`EmbeddingGemma 2 Q8_0 768d`, `Apache-2.0`) | **`6.66s`** | **`19.87 ms`** | **`100.00%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.9359`** |
| **`smgrep --rerank --snippet 5`** (Legacy `Qwen3 + Jina`, `CC-BY-NC`) | `54.7s` | `189.1 ms` | `98.8%` | **`100.0%`** | `97.5%` | `95.8%` | `0.916` |
| **`ck --hybrid`** (Local CPU CLI, `bge-small`) | `722.8s` | `565.0 ms` | `71.3%` | `97.5%` | `45.0%` | **`100.0%`** | `0.706` |
| **`mgrep` 1-shot** (Cloud API, Mixedbread) | `73.0s` sync | `1,238.4 ms` | `98.8%` | `97.5%` | **`100.0%`** | **`100.0%`** | **`0.986`** |

---

## CLI & MCP Reference

### Commands & Key Flags

Every inspection/index subcommand outputs **clean human-readable text by default** and accepts `--json` for scripts (`-r` stays POSIX 1-line `./path:line: text` for pipes).

| Command / Flag | Purpose |
| :--- | :--- |
| `smgrep "<query>"` (`--hybrid` / `--sem` / `--lex`) | 1-shot semantic/hybrid/lexical search (`-m`, `--snippet N`, `--strict`, `--content`, `--path`, `--per-file`, `--json`/`--jsonl`) |
| `smgrep -r "<pattern>"` (`-i`, `-w`, `-F`, `-l`, `-C/-B/-A`, `--glob`) | Parallel Rust regex honoring `.gitignore` and `.smgrepignore` |
| `smgrep index [--model <id>] [--force] [--switch-model]` | Build or incrementally update `.smgrep/` index (`--json` available) |
| `smgrep doctor` / `status` / `clean` / `init [--force]` | Environment diagnostics, index summary, index cleanup, and `.smgrepignore` + `.smgrep.toml` scaffolding |
| `smgrep files / outline / read / read-symbol` | Skim-first inspection (`read` and `read-symbol` cap at 150 lines and block `.env*` & binaries) |
| `smgrep repo-map / verify / diff / recent` | AST import-centrality map, `[verify]` runner, and secret-redacted Git status/patch/log |
| `smgrep daemon <start\|stop\|status>` / `smgrep mcp` | Loopback HTTP daemon and `stdio` MCP server exposing `execute` + `skill://smgrep/SKILL.md` |
| `--rerank` / `--rerank-top` | Legacy opt-in `jina-reranker-v2` (`CC-BY-NC-4.0`, off by default) |

### Native LSP Servers (Built-in + `.smgrep.toml` `[lsp.*]`)

For `smg.refs`, `smg.def`, `smg.hover`, `smg.diag`, and `smg.rename`, SMGrep speaks JSON-RPC 2.0 directly to 7 native `--stdio` language servers (zero Python wrapper; precedence: `SMGREP_LSP_COMMAND` > `.smgrep.toml` `[lsp.*]` > built-in):

| Language | Built-in Binary | Recommended Install |
| :--- | :--- | :--- |
| **TypeScript / JS** | `typescript-language-server` | `npm install -g typescript-language-server typescript` |
| **Rust** | `rust-analyzer` | `rustup component add rust-analyzer` |
| **Python** | `basedpyright-langserver` / `pyright-langserver` | `uv tool install basedpyright` *(or `npm install -g pyright`)* |
| **Go / C++ / Java / C#** | `gopls` / `clangd` / `jdtls` / `csharp-ls` | Package manager / `go install` / `dotnet tool` (see [docs/HOW_TO_USE.md](docs/HOW_TO_USE.md)) |

### Opt-In Multimodal Search (`[visual]` Images/PDFs & `[audio]` Recordings)

Enable `[visual]` and/or `[audio]` in `.smgrep.toml` (disabled by default) to index `png`/`jpg`/`jpeg`/`webp`, `.pdf` pages (`pdftoppm`), and `wav`/`mp3`/`m4a`/`ogg`/`flac` audio windows (`ffmpeg`) into the shared `768d` space via on-demand `mmproj-BF16.gguf` (unloaded right after indexing):

```toml
[visual]
enabled = true
max_edge = 1120

[audio]
enabled = true
window_seconds = 30
```

Mixed code + visual + audio hits render cleanly in CLI and MCP:

```text
./crates/smgrep-engine/src/visual.rs:260-298 (94.2% match)
./docs/architecture.pdf [page 2, visual] (91.4% match)
./assets/pipeline.png [visual 1120x487] (89.1% match)
./calls/standup.mp3 [00:30-01:00, audio] (88.0% match)
```

### MCP Integration (`smgrep mcp`)

Configure [`configs/antigravity.mcp_config.json`](configs/antigravity.mcp_config.json) (all 18 `smg.*` helpers verified in [CAPABILITIES.md](CAPABILITIES.md)):

```json
{
  "mcpServers": {
    "smgrep": {
      "command": "smgrep",
      "args": ["mcp", "--root", "."]
    }
  }
}
```

<details>
<summary><strong>Real MCP <code>execute</code> call &amp; rendered output</strong></summary>

```javascript
const [st, hits, snippet] = await Promise.all([
  smg.status(),
  smg.search("verify sha256 checksum on gguf weights", { limit: 1 }),
  smg.read("crates/smgrep-engine/src/models.rs", 37, 45)
]);
return { st, hits, snippet };
```

~~~~markdown
## hits (1)
./crates/smgrep-engine/src/embedder.rs:1727-1776 (97.9% match)
```rs
  1737 | fn verify_gguf_header_and_optional_sha256(path: &Path, expected_sha: &str) -> Result<()> {
  ...
  1747 |         && std::env::var("SMGREP_VERIFY_GGUF_SHA256")
  1748 |             .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
  1749 |             .unwrap_or(false)
```

## snippet
crates/smgrep-engine/src/models.rs:37-45
```rs
37 | pub const GEMMA2_CACHE_DIR: &str = "embeddinggemma_2_gguf";
38 | pub const GEMMA2_STAGING_CACHE_DIR: &str = "gemma2_exp";
39 | pub const GEMMA2_GGUF_REPO: &str = "unsloth/embeddinggemma-2-GGUF";
40 | pub const GEMMA2_GGUF_REVISION: &str = "031f0d4b35536f69ab3509d4893c923264fcf253";
41 | pub const GEMMA2_Q8_0_FILENAME: &str = "embeddinggemma-2-Q8_0.gguf";
42 | pub const GEMMA2_Q8_0_SHA256: &str =
43 |     "6f1bd4ac6c5df7444f9cca7ca36cafe6cfa34cd6f49fefb1e0b4be8143aed8bc";
44 | pub const GEMMA2_Q8_0_URL: &str =
45 |     "https://huggingface.co/unsloth/embeddinggemma-2-GGUF/resolve/031f0d4b35536f69ab3509d4893c923264fcf253/embeddinggemma-2-Q8_0.gguf";
```

## st
ready | model=embeddinggemma-2-q8-768 (768d) | files=54 | chunks=490 | index=5.9MB
~~~~

</details>

---

## Configuration

SMGrep runs zero-config out of the box and supports per-repo `.smgrepignore` / `.smgrep.toml` via `smgrep init`. Core environment overrides (full list and `smgrep doctor` walkthrough in [docs/HOW_TO_USE.md](docs/HOW_TO_USE.md)):

| Variable | Purpose |
| :--- | :--- |
| `SMGREP_LLAMA_SERVER` / `SMGREP_LLAMA_NGL` | Explicit `llama-server` binary path and GPU layer offload count (`99` default) |
| `SMGREP_EMBED_GGUF` / `SMGREP_EMBED_MMPROJ` | Air-gapped local GGUF model and multimodal projector paths |
| `SMGREP_PDFTOPPM_BIN` / `SMGREP_FFMPEG_BIN` | Explicit `pdftoppm` (`[visual]`) and `ffmpeg` (`[audio]`) binaries |
| `SMGREP_HOST` / `SMGREP_PORT` / `SMGREP_RUNTIME_DIR` | Loopback daemon bind (`127.0.0.1:4444` unless `SMGREP_ALLOW_NON_LOOPBACK=1`) |
| `SMGREP_LMDB_MAP_MB` / `SMGREP_ALLOWED_ROOTS` | LMDB map ceiling (`512` MiB default) and MCP multi-repo root allowlist |
| `SMGREP_LSP_COMMAND` / `SMGREP_LSP_IDLE_SECS` | Override the 7 native LSPs (`ts`, `rust`, `python`, `go`, `clangd`, `jdtls`, `csharp-ls`) or `[lsp.*]` (e.g. `serena`) |

---

## When Not to Use / Limits

- **LMDB index ceiling (`512 MiB` default):** holds ~**53,625** `384d` (`mxbai-xsmall`) or ~**29,875** `1024d` chunks (`768d` fits comfortably inside that window). Set `SMGREP_LMDB_MAP_MB=2048` and run `smgrep index --force` for massive monorepos.
- **Non-code assets:** binary blobs, `*.tiktoken`, minified bundles, media, PDFs, and audio are skipped by default unless `[visual]` or `[audio]` is explicitly enabled in `.smgrep.toml`.
- **MCP response caps:** `execute` truncates output at **8 KB** and `smg.read` / `smg.readSymbol` cap slices at **150 lines**.

---

## Models & Licenses

| Component | Model / Crate | Footprint | Official Source | License |
| :--- | :--- | :--- | :--- | :--- |
| **Default CPU Embedder** | `mxbai-embed-xsmall-v1` (384d) | ONNX INT8 (~23 MB), CPU RAM | [mixedbread-ai/mxbai-embed-xsmall-v1](https://huggingface.co/mixedbread-ai/mxbai-embed-xsmall-v1) | **Apache-2.0** |
| **Default GPU Embedder** | `EmbeddingGemma 2` (`Q8_0`, 768d) | GGUF (~296 MB), `+566 MiB` VRAM | [unsloth/embeddinggemma-2-GGUF](https://huggingface.co/unsloth/embeddinggemma-2-GGUF) / [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) | **Apache-2.0** |
| **Opt-In Multimodal Projector** | `EmbeddingGemma 2 mmproj` (`BF16`) | GGUF (~937 MB), unloaded post-index | [unsloth/embeddinggemma-2-GGUF](https://huggingface.co/unsloth/embeddinggemma-2-GGUF) | **Apache-2.0** |
| **Legacy GPU / Reranker** | `Nemotron-3.5-Embed-1B` / `Qwen3-0.6B` / `jina-reranker-v2` | Optional `--model` / `--rerank` | [Nemotron-3.5](https://huggingface.co/maternion/Nemotron-3.5-Embed-1B-GGUF) · [Qwen3](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) · [Jina v2](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual) | **OpenMDW-1.1** / **Apache-2.0** / **CC-BY-NC-4.0** |
| **SMGrep Code** | All Rust workspace crates | Source & binaries | [LICENSE](LICENSE) | **Apache-2.0** |

---

## Architecture & Security

- **How-To & Full Env Reference**: [docs/HOW_TO_USE.md](docs/HOW_TO_USE.md) · **Benchmarks**: [docs/BENCHMARK.md](docs/BENCHMARK.md)
- **Capabilities Contract**: [CAPABILITIES.md](CAPABILITIES.md) · **Architecture**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · **Security**: [SECURITY.md](SECURITY.md)
