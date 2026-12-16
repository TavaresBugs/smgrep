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

**SMGrep** (`smgrep`) is a local-first code search, inspection, and editing CLI/MCP written in Rust. It runs without user accounts, cloud API keys, or telemetry, and operates completely offline after initial model weights are cached in `~/.cache/smgrep/`.

> **Build & Offline Note:** Compiling `smgrep-engine` for the first time downloads prebuilt ONNX Runtime binaries via `ort-sys`. At runtime, weights are downloaded once from pinned Hugging Face revisions (with automatic SHA-256 verification on download for the `Nemotron-3.5-Embed-1B` GGUF + `tokenizer.json`, legacy `Qwen3` GGUF, and optional `Jina` FP16 ONNX files, plus cached re-verification via `smgrep doctor` or `SMGREP_VERIFY_GGUF_SHA256=1`) and run air-gapped thereafter.

---

## Quick Start

### 1. Portable CPU Setup (Recommended Starting Point)

Requires only Rust (`cargo`) and zero external runtime services. CPU builds default directly to `mxbai-xsmall` (22.7M / 384d, Apache-2.0):

```bash
git clone https://github.com/TavaresBugs/smgrep.git
cd smgrep
cargo build --release -p smgrep-cli
install -m 755 target/release/smgrep ~/.local/bin/smgrep

# Verify environment & build local index (defaults to mxbai-xsmall on CPU builds)
smgrep doctor
smgrep index

# Semantic search & built-in deterministic regex
smgrep "validate workspace path traversal" -m 5
smgrep -r "hygiene_multiplier" --path crates/smgrep-engine/src/search.rs -m 5
```

### 2. Optional GPU Upgrade (`--features cuda` + `llama-server`)

Building with `--features cuda` switches the default preset to `nemotron-3.5-embed-q6-1024` (`Nemotron-3.5-Embed-1B-Q6_K.gguf`, `1024d` Matryoshka, `OpenMDW-1.1`) using bidirectional mean pooling (`--pooling mean`) and Flash Attention (`-fa on`) for 1-shot multilingual PT/EN search without needing a reranker:

1. Ensure [`llama-server`](https://github.com/ggml-org/llama.cpp) (built with CUDA) is in `PATH`, `~/.cache/smgrep/bin/llama-server`, or `SMGREP_LLAMA_SERVER`.
2. Build, verify (`smgrep doctor`), and index with the CUDA GPU preset:

```bash
cargo build --release -p smgrep-cli --features cuda
install -m 755 target/release/smgrep ~/.local/bin/smgrep

smgrep doctor
smgrep index
# Multilingual cross-language 1-shot query (Portuguese query over an English codebase)
smgrep "bloqueio de leitura fora da raiz" -m 5
```

> Compact `--model nemotron-3.5-embed-q6-512` (`512d` MRL, ~37% smaller vector indexes) and legacy `--model qwen3-emb-0.6b-gguf` presets remain selectable via `smgrep index --model <preset> --switch-model`.

#### Upgrading from `v1.0.x` (`Qwen3-0.6B`)

If an existing `.smgrep/` index was built with `qwen3-emb-0.6b-gguf` (`1024d`), SMGrep automatically blocks silent mixed-model writes/searches across same-dimension indexes. Migrate cleanly by rebuilding with `--switch-model`:

```bash
smgrep index --switch-model
```

> **Licensing:** The default GPU model (`Nemotron-3.5-Embed-1B` `Q6_K`, `1024d` MRL) is licensed under **`OpenMDW-1.1`** (commercially permissive), eliminating any default dependency on the non-commercial `CC-BY-NC-4.0` reranker.

### 3. Legacy Opt-In Cross-Encoder Reranker (`--rerank`, Non-Commercial `CC-BY-NC-4.0`)

> **Not Needed by Default:** 1-shot `nemotron-3.5-embed-q6-1024` achieves **`100.00%` Recall@5** (`90.38%` R@1, `0.9471` MRR@5) at **`27.98 ms` p50** and **`+1550 MiB` VRAM** — outperforming the legacy `Qwen3 + Jina v2` `--rerank` stack (`98.08%` R@5, `0.9159` MRR@5, `189.13 ms` p50, `+3145 MiB` VRAM) in accuracy, **6.8x lower latency**, and **half the VRAM**, without `CC-BY-NC-4.0` weights. `--rerank` / `rerank: true` remains supported strictly as an optional legacy flag (`false` by default).

---

## How It Works

### Indexing & Retrieval Pipeline

```mermaid
flowchart TB
  subgraph IDX["① Index · once, then incremental"]
    direction LR
    F["Repo files<br/>.gitignore · .smgrepignore"] --> C["Tree-sitter chunking<br/>~65 lines, symbol-aware"]
    C --> E["Embed<br/>Nemotron-3.5-1B Q6_K (GPU)<br/>or mxbai-xsmall (CPU)"]
    C --> B["BM25 terms<br/>camelCase / snake_case split"]
    E --> V[("arroy vectors")]
    B --> T[("tantivy index")]
  end
  subgraph QRY["② Query"]
    direction LR
    U["CLI: smgrep query<br/>MCP: smg.search(...)"] --> H["Hybrid retrieve<br/>vectors + BM25"]
    H --> R["RRF fusion, k=60<br/>+ hygiene (.md, tests, data)"]
    R -->|"default · 1-shot"| O["Ranked hits<br/>path:lines · % score"]
    R -->|"legacy · --rerank (opt-in)"| X["Cross-encoder rerank<br/>jina-reranker-v2 (CC-BY-NC)"]
    X --> O
    O --> S["--snippet N<br/>or MCP execute (smg.*)"]
  end
  IDX -.->|"on disk: .smgrep/"| QRY
```

### Single-Tool MCP Sandbox Flow

```mermaid
sequenceDiagram
  autonumber
  participant A as Agent (Antigravity)
  participant M as smgrep mcp (stdio)
  participant J as QuickJS sandbox
  participant D as Daemon 127.0.0.1 (bearer token)
  A->>M: execute(js)
  M->>J: run script (32 MB RAM, 15 s CPU)
  J->>D: smg.search / outline / readSymbol / hover (Promise.all)
  D-->>J: flat JSON
  J-->>M: value rendered as compact text
  M-->>A: result, capped at 8 KB
```

> **Note on `% match` scores:** In default 1-shot mode, the displayed percentage is a **relative per-query score** (`sigmoid(1.25 * z - 0.45)` over RRF z-scores), meaning the top hit of any query scales relative to other candidates in that same query rather than representing an absolute relevance probability. With `--rerank`, scores map raw cross-encoder logits (`CALIBRATION_SIGMOID_A = 1.677`, `CALIBRATION_SIGMOID_B = 1.766`).

---

## Comparison

| Capability | **SMGrep** (`smgrep`) | **mgrep** ([mixedbread-ai/mgrep](https://github.com/mixedbread-ai/mgrep)) | **ck** ([BeaconBay/ck](https://github.com/BeaconBay/ck)) |
| :--- | :--- | :--- | :--- |
| **Data & Auth** | 100% local; zero login; downloads HF weights once into `~/.cache/smgrep/` | Syncs files to Mixedbread store; requires login or `MXBAI_API_KEY` | 100% local; selectable models (`bge-small`, `mxbai-xsmall`, `nomic`, `jina-code`) |
| **Installation** | `cargo build` (+ `llama-server` only for GPU preset) | `npm i -g @mixedbread/mgrep` | `cargo install ck-search` |
| **Search Modes** | Hybrid vector + BM25 + RRF (`--hybrid`), `--sem`, `--lex`, built-in Rust regex (`-r` with `-w`/`-F`/`-l`/`-C`), legacy `--rerank` | Semantic (server-side), `--no-rerank` | `--sem`, `--lex`, `--hybrid`, regex |
| **Agent Integration** | Single MCP tool (`execute`) with 18 `smg.*` JS helpers in QuickJS sandbox | Plugins for Claude Code, OpenCode, Codex, Droid | MCP server `ck --serve` (6 tools) |
| **Edit, LSP & Git** | Built-in `patch`, AST `edit`/`readSymbol`/`repoMap`/`verify`, secret-redacted `diff`/`recent`, direct native LSP (TS/JS, Rust, Python, Go, C/C++, Java, C#) + `.smgrep.toml` `[lsp.*]` + optional `serena` fallback | Not included | Not included |
| **Published Benchmarks** | [104 queries on `openai/whisper`](docs/BENCHMARK.md): **27.98 ms p50** (`100.00%` R@5, `90.38%` R@1, `0.9471` MRR@5 GPU), **19.41 ms** (`90.0%` sem CPU) | 50 QA tasks (self-reported); `1,238 ms` p50 on Whisper (cloud) | `benchmarks/` (SWE-bench); `565 ms` p50 on Whisper |
| **License** | Apache-2.0 (`Nemotron-3.5-Embed-1B` GPU preset under `OpenMDW-1.1`; optional legacy `jina-reranker-v2` under `CC-BY-NC-4.0`) | Apache-2.0 | MIT / Apache-2.0 |

---

## Benchmarks (`openai/whisper` · 104 Queries)

Side-by-side speed and retrieval benchmark on [`openai/whisper`](https://github.com/openai/whisper) (`8609812`), covering **80 cross-language natural queries** (40 EN + 40 PT) and **24 exact identifier/literal queries** on an RTX 3070 Laptop GPU (`8 GiB` VRAM). **100% local** tools are explicitly separated from **cloud** API calls; full methodology and raw outputs live in [docs/BENCHMARK.md](docs/BENCHMARK.md) and [`benchmarks/`](benchmarks/).

<div align="center">
<img src="assets/benchmark-console.svg" alt="Verbatim console comparison across ripgrep, ck, mgrep, and SMGrep on openai/whisper" width="100%" />
<br /><br />
<img src="assets/benchmark-chart.svg" alt="Speed p50 latency and Recall@5 comparison chart across local and cloud search tools" width="100%" />
</div>

| Tool & Deployment | Index / Sync | Query p50 | Semantic R@5 (80) | EN (40) | PT (40) | Exact D (24) | MRR@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`rg -F`** (Local exact baseline) | `0.0s` | **`6.5 ms`** | `0.0%` | `0.0%` | `0.0%` | **`100.0%`** | `0.231` |
| **`smgrep -r -F`** (Local parallel Rust regex) | `0.0s` | `7.3 ms` | `0.0%` | `0.0%` | `0.0%` | **`100.0%`** | `0.221` |
| **`smgrep --lex`** (Local BM25 only) | `(shared)` | `10.2 ms` | `86.3%` | `100.0%` | `72.5%` | **`100.0%`** | `0.851` |
| **`smgrep` 1-shot CPU** (`mxbai-xsmall`, Apache-2.0) | **`10.0s`** | **`19.4 ms`** | `90.0%` | **`100.0%`** | `80.0%` | `91.7%` | `0.714` |
| **`smgrep` 1-shot GPU** (`Nemotron-3.5-1B Q6_K 1024d`, `OpenMDW-1.1`) | `75.73s` | **`27.98 ms`** | **`100.00%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.9471`** |
| **`smgrep --rerank --snippet 5`** (Legacy GPU `Qwen3 + Jina`, `CC-BY-NC`) | `54.7s` | `189.1 ms` | `98.8%` | **`100.0%`** | `97.5%` | `95.8%` | `0.916` |
| **`ck --hybrid`** (Local CPU CLI, `bge-small`) | `722.8s` | `565.0 ms` | `71.3%` | `97.5%` | `45.0%` | **`100.0%`** | `0.706` |
| **`mgrep` 1-shot** (Cloud API, Mixedbread) | `73.0s` sync | `1,238.4 ms` | **`98.8%`** | `97.5%` | **`100.0%`** | **`100.0%`** | **`0.986`** |

> On all 104 Whisper queries, 1-shot GPU (`nemotron-3.5-embed-q6-1024`) scores **`100.00%` Recall@5**, **`90.38%` R@1**, and **`0.9471` MRR@5** in **`27.98 ms` p50** using **`+1550 MiB` VRAM**. `mgrep --agentic` completed 7 queries (`p50 = 3,413 ms`) before hitting `403 Your credits are depleted` and is omitted from the 104-query table. Full metrics (`p95`, VRAM delta, category breakdown, and legacy `--snippet 5` accuracy) are in [docs/BENCHMARK.md](docs/BENCHMARK.md).

---

## CLI & MCP Reference

### Subcommands

| Subcommand | Purpose |
| :--- | :--- |
| `smgrep "<query>"` | Direct semantic search shorthand (alias for `smgrep search "<query>"`) |
| `smgrep -r "<pattern>"` | Direct built-in regex shortcut (`grep-searcher` honoring ignore files) |
| `smgrep index [--model <id>] [--force] [--switch-model]` | Build or incrementally update `.smgrep/` vector + BM25 index |
| `smgrep status` | Show active index metadata (`model`, `dimensions`, `indexed_files`, `indexed_chunks`, `index_size_bytes`) |
| `smgrep clean` | Remove `.smgrep/` cleanly (stops active workspace watcher if daemon is running) |
| `smgrep doctor` | Inspect OS/arch, compiled ONNX EP, `llama-server`, daemon, and cached models |
| `smgrep init [--force]` | Detect repo stacks and bulky asset/vendor dirs, generating `.smgrepignore` + `.smgrep.toml` |
| `smgrep files / regex / outline / read / read-symbol` | Skim-first inspection respecting `.gitignore`/`.smgrepignore` and `.env*` blocks |
| `smgrep repo-map / verify` | Tree-sitter import-centrality repo map and filtered `[verify].commands` execution |
| `smgrep diff / recent` | Secret-redacted Git summary/hunks and commit log |
| `smgrep daemon <start\|stop\|status>` | Manage loopback HTTP daemon |
| `smgrep mcp` | Start `stdio` MCP server exposing `execute` + `skill://smgrep/SKILL.md` |

### Search & Global Flags

| Flag | Description |
| :--- | :--- |
| `-m, --limit <N>` | Maximum hits returned (`8` default semantic, `20` with `-r`) |
| `--hybrid` / `--sem` / `--lex` | Retrieval mode: RRF hybrid (default), vector-only (`--sem`), or BM25-only (`--lex`) |
| `-r, --regex` | Run deterministic Rust regex instead of semantic search |
| `-i`, `-w`, `-F`, `-l`, `-n`, `-C/-B/-A <N>`, `--glob <pat>` | `grep`/`rg`-compatible flags for `-r` (case-insensitive, whole-word, fixed-string, files-only, context lines, glob) |
| `--rerank` | Legacy opt-in cross-encoder rerank (`jina-reranker-v2-base-multilingual`, `CC-BY-NC-4.0`; unnecessary with default Nemotron-3.5 GPU) |
| `--rerank-top <N>` | Legacy RRF candidates sent to reranker when `--rerank` is set (default: `40`) |
| `--snippet <N>` | Centered `N`-line anchor window around the matching region |
| `--strict` | Score cutoff (`>= 48%`), always preserving at least 1 hit |
| `--path <prefix>` | Include (`src/`) or negate (`!docs/`) prefix (repeatable in semantic search; single prefix in `-r`) |
| `--per-file <N>` / `--content` / `--json` / `--jsonl` | Override per-file cap, include full chunk body, or emit JSON / streaming JSONL |
| `--root <dir>` / `--no-daemon` / `--runtime-dir <dir>` | Global overrides for workspace root, in-process execution, and `daemon.json` dir |

<details>
<summary><strong>Real CLI outputs captured on this repository</strong></summary>

```bash
$ smgrep -m 5 "validate workspace path traversal"
./crates/smgrep-core/src/lib.rs:542-597 (97.6% match)
./crates/smgrep-engine/src/suggest.rs:1-49 (97.0% match)
./crates/smgrep-engine/src/repo_config.rs:61-118 (95.0% match)
./crates/smgrep-engine/src/daemon.rs:682-738 (94.1% match)
./crates/smgrep-engine/src/lsp.rs:1928-1992 (94.1% match)

$ smgrep -r "hygiene_multiplier" --path crates/smgrep-engine/src/search.rs -m 2
./crates/smgrep-engine/src/search.rs:212: hygiene_multiplier(&chunk, orig_query, explicit_docs_scope, explicit_data_scope);
./crates/smgrep-engine/src/search.rs:362: pub fn hygiene_multiplier(

$ smgrep outline crates/smgrep-engine/src/read.rs
[{"name":"read_lines","kind":"function","start_line":13,"end_line":65,"signature":"pub fn read_lines( workspace_root: &Path, path: &str, start_line: usize, end_line: usize, ) -> Result<String>"},{"name":"DEFAULT_READ_SYMBOL_MAX_LINES","kind":"const","start_line":67,"end_line":67,"signature":"pub const DEFAULT_READ_SYMBOL_MAX_LINES: usize = 150;"},{"name":"read_symbol","kind":"function","start_line":70,"end_line":115,"signature":"pub fn read_symbol( workspace_root: &Path, path: &str, symbol: &str, start_line: Option<usize>, max_lines: Option<usize>, ) -> Result<smgrep_core::ReadSymbol..."},{"name":"tests","kind":"module","start_line":118,"end_line":145,"signature":"mod tests"},{"name":"read_symbol_extracts_body_and_enforces_150_line_cap","kind":"function","start_line":123,"end_line":144,"signature":"fn read_symbol_extracts_body_and_enforces_150_line_cap()"}]

$ smgrep read crates/smgrep-engine/src/models.rs 11 19
pub const NEMOTRON_CACHE_DIR: &str = "nemotron_3.5_embed_gguf";
pub const NEMOTRON_GGUF_REPO: &str = "maternion/Nemotron-3.5-Embed-1B-GGUF";
pub const NEMOTRON_GGUF_REVISION: &str = "2629508ae2baf624c6450c6195535999919edf94";
pub const NEMOTRON_Q6_K_FILENAME: &str = "Nemotron-3.5-Embed-1B-Q6_K.gguf";
pub const NEMOTRON_Q6_K_SHA256: &str =
    "1377e15f46497476ce06b432ff9bc6b91d10ded906f0085cae00b6e2d9f27afe";
pub const NEMOTRON_Q6_K_URL: &str =
    "https://huggingface.co/maternion/Nemotron-3.5-Embed-1B-GGUF/resolve/2629508ae2baf624c6450c6195535999919edf94/Nemotron-3.5-Embed-1B-Q6_K.gguf";
pub const NEMOTRON_Q8_0_FILENAME: &str = "Nemotron-3.5-Embed-1B-Q8_0.gguf";
```

</details>

<details>
<summary><strong><code>smgrep doctor</code>, <code>smgrep index --force</code>, and <code>smgrep status</code> output</strong></summary>

```bash
$ smgrep doctor
smgrep doctor v1.2.0
  os/arch:      linux/x86_64
  default model: nemotron-3.5-embed-q6-1024
  onnx ep:      cuda (auto-fallback to CPU if unavailable)
  llama-server: ok (~/.cache/smgrep/bin/llama-server) [--pooling mean: ok, -fa on: ok, -mm: ok]
  daemon:       stopped (auto-start enabled)
  models (~/.cache/smgrep):
    nemotron-3.5-embed-q6-1024: present (sha256 ok) (tokenizer.json: present (sha256 ok))
    nemotron-3.5-mmproj:        cached (sha256 ok, opt-in visual)
    pdftoppm (PDF visual):      ok (/usr/bin/pdftoppm)
    mxbai-xsmall:               present (hf-hub CPU fallback)
    qwen3-emb-0.6b-gguf:        not cached (optional legacy preset) (tokenizer.json: not cached)
    jina-v2-fp16:               not cached (optional legacy --rerank only)
  lsp servers:
    ts       ~/.local/bin/typescript-language-server
    rust     ~/.cargo/bin/rust-analyzer
    python   ~/.local/bin/basedpyright-langserver
    go       missing
    c/cpp    missing
    java     missing
    csharp   missing
  workspace:    stacks=[rust] .smgrepignore=true .smgrep.toml=false

$ smgrep index --force
{"model":"nemotron-3.5-embed-q6-1024","dimensions":1024,"files_indexed":50,"files_skipped":0,"files_removed":0,"chunks_added":422,"total_files":50,"total_chunks":422,"elapsed_ms":16196}

$ smgrep status
{"ready":true,"model":"nemotron-3.5-embed-q6-1024","dimensions":1024,"indexed_files":50,"indexed_chunks":422,"index_size_bytes":5579721}
```

</details>

### Native LSP Servers (Built-in + `.smgrep.toml` `[lsp.*]`)

For `smg.refs`, `smg.def`, `smg.hover`, `smg.diag`, and `smg.rename`, SMGrep speaks JSON-RPC 2.0 directly to native `--stdio` language servers with zero Python wrapper overhead:

| Language | Extensions | Built-in Binary | Recommended Install |
| :--- | :--- | :--- | :--- |
| **TypeScript / JS** | `ts`, `tsx`, `mts`, `cts`, `js`, `jsx`, `mjs`, `cjs` | `typescript-language-server` | `npm install -g typescript-language-server typescript` |
| **Rust** | `rs` | `rust-analyzer` | `rustup component add rust-analyzer` |
| **Python** | `py`, `pyi` | `basedpyright-langserver` / `pyright-langserver` | `uv tool install basedpyright` *(or `npm install -g pyright`)* |
| **Go** | `go` | `gopls` | `go install golang.org/x/tools/gopls@latest` |
| **C / C++** | `c`, `h`, `cc`, `cpp`, `cxx`, `hpp` | `clangd` | `sudo apt install clangd` / `pacman -S clang` |
| **Java** | `java` | `jdtls` | `brew install jdtls` / system package `jdtls` |
| **C#** | `cs` | `csharp-ls` | `dotnet tool install --global csharp-ls` |

Need Kotlin, PHP, Elixir, Zig, or Lua — or a custom binary override? Add `[lsp.<name>]` in `.smgrep.toml` (precedence: `SMGREP_LSP_COMMAND` > `.smgrep.toml` `[lsp]` > built-in native server):

```toml
[lsp.kotlin]
extensions = ["kt", "kts"]
command = "kotlin-language-server"
args = []
language_id = "kotlin"
```

Run `smgrep doctor` to inspect detected native and custom `.smgrep.toml` LSP binaries cleanly (missing binaries are reported without failing). External bridges (`SMGREP_LSP_COMMAND=serena`) remain available alongside Tree-sitter `outline` / `readSymbol` / `regex` (12 languages).

### Opt-In Visual Search (Images & PDFs)

Enable `[visual]` in `.smgrep.toml` (disabled by default) to index `png`/`jpg`/`jpeg`/`webp` images and `.pdf` pages into the same `1024d` vector space with `nemotron-3.5-embed-q6-1024` + on-demand `mmproj` (unloaded immediately after indexing; requires `pdftoppm` from Poppler for PDFs):

```toml
[visual]
enabled = true
extensions = ["png", "jpg", "jpeg", "webp", "pdf"]
min_width = 128
min_height = 128
max_edge = 1120
max_pdf_pages = 30
pdf_dpi = 150
```

### MCP Integration (`smgrep mcp`)

Configure your MCP client with [`configs/antigravity.mcp_config.json`](configs/antigravity.mcp_config.json):

```json
{
  "mcpServers": {
    "smgrep": {
      "command": "smgrep",
      "args": ["mcp", "--root", "."],
      "env": {
        "SMGREP_LOG": "warn"
      }
    }
  }
}
```

Exposed `smg.*` namespace inside `execute`: `search`, `regex`, `files`, `outline`, `read`, `readSymbol`, `status`, `refs`, `def`, `hover`, `edit`, `rename`, `diag`, `patch`, `diff`, `recent`, `repoMap`, `verify` (`smg.search` defaults to `snippetLines: 5`, `rerank: false`). See [CAPABILITIES.md](CAPABILITIES.md) for the verified runtime contract.

<details>
<summary><strong>Real MCP <code>execute</code> call &amp; rendered output</strong></summary>

```javascript
const [st, hits, snippet] = await Promise.all([
  smg.status(),
  smg.search("verify sha256 checksum on nemotron gguf weights", { limit: 1 }),
  smg.read("crates/smgrep-engine/src/models.rs", 11, 19)
]);
return { st, hits, snippet };
```

Rendered output:
~~~~markdown
## hits (1)
./crates/smgrep-engine/src/embedder.rs:1185-1234 (99.4% match)
```rs
  1195 | fn verify_gguf_header_and_optional_sha256(path: &Path, expected_sha: &str) -> Result<()> {
  ...
  1205 |         && std::env::var("SMGREP_VERIFY_GGUF_SHA256")
  1206 |             .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
  1207 |             .unwrap_or(false)
  1208 |     {
  1209 |         let sha = file_sha256_hex(path)?;
```

## snippet
crates/smgrep-engine/src/models.rs:11-19
```rs
11 | pub const NEMOTRON_CACHE_DIR: &str = "nemotron_3.5_embed_gguf";
12 | pub const NEMOTRON_GGUF_REPO: &str = "maternion/Nemotron-3.5-Embed-1B-GGUF";
13 | pub const NEMOTRON_GGUF_REVISION: &str = "2629508ae2baf624c6450c6195535999919edf94";
14 | pub const NEMOTRON_Q6_K_FILENAME: &str = "Nemotron-3.5-Embed-1B-Q6_K.gguf";
15 | pub const NEMOTRON_Q6_K_SHA256: &str =
16 |     "1377e15f46497476ce06b432ff9bc6b91d10ded906f0085cae00b6e2d9f27afe";
17 | pub const NEMOTRON_Q6_K_URL: &str =
18 |     "https://huggingface.co/maternion/Nemotron-3.5-Embed-1B-GGUF/resolve/2629508ae2baf624c6450c6195535999919edf94/Nemotron-3.5-Embed-1B-Q6_K.gguf";
19 | pub const NEMOTRON_Q8_0_FILENAME: &str = "Nemotron-3.5-Embed-1B-Q8_0.gguf";
```

## st
ready | model=nemotron-3.5-embed-q6-1024 (1024d) | files=50 | chunks=422 | index=5.3MB
~~~~

</details>

---

## Configuration

SMGrep works zero-config out of the box (with a built-in noise guard skipping framework caches, minified bundles, and media/binary assets) and supports optional per-repo tuning via `smgrep init` (`.smgrepignore` + `.smgrep.toml`, documented in [docs/HOW_TO_USE.md](docs/HOW_TO_USE.md)), CLI flags, and environment variables:

- `SMGREP_LLAMA_SERVER` / `SMGREP_LLAMA_SERVER_BIN`: explicit `llama-server` binary path for the GPU preset
- `SMGREP_EMBED_GGUF` / `SMGREP_EMBED_MMPROJ` / `SMGREP_RERANKER_DIR`: local model / projector paths for air-gapped environments
- `SMGREP_PDFTOPPM_BIN`: explicit Poppler `pdftoppm` binary path for PDF rasterization when `[visual].enabled = true` (empty disables PDF visual indexing)
- `SMGREP_VERIFY_GGUF_SHA256`: set to `1`/`true` to re-verify SHA-256 of cached GGUF weights on every startup (initial Hugging Face downloads always verify SHA-256)
- `SMGREP_HOST` / `SMGREP_PORT` / `SMGREP_RUNTIME_DIR` / `SMGREP_ALLOW_NON_LOOPBACK`: HTTP daemon bind host (`127.0.0.1` loopback by default; set `SMGREP_ALLOW_NON_LOOPBACK=1` only when intentionally exposing non-loopback interfaces), port (`4444`), and `daemon.json` directory (`~/.cache/smgrep/`)
- `SMGREP_LMDB_MAP_MB`: virtual LMDB map size in MiB for `.smgrep/vectors.mdb/` (default `512` MiB)
- `SMGREP_EMBEDDER_IDLE_SECS`: override idle unload timeout (`600` s default) for loaded embedder instances
- `SMGREP_ALLOW_IGNORED_READ`: set to `1`/`true` to permit `read`/`outline` on gitignored files (secrets `.env*` and `.git`/`.smgrep` always remain blocked)
- `SMGREP_ALLOWED_ROOTS` / `SMGREP_MAX_OUTPUT_BYTES` / `SMGREP_SANDBOX_TIMEOUT_MS`: MCP workspace allowlist and QuickJS sandbox budget overrides
- `SMGREP_LSP_COMMAND` / `SMGREP_LSP_ARGS` / `SMGREP_LSP_IDLE_SECS`: override native direct LSP (`typescript-language-server`, `rust-analyzer`, `basedpyright`/`pyright`) with an optional external bridge (e.g. `SMGREP_LSP_COMMAND=serena`)

---

## When Not to Use / Limits

- **Index size ceiling (`LMDB_MAP_SIZE`, default `512 MiB` virtual):** Empirically measured against `HybridStore` + Arroy ANN builds (~2 KB bincode-encoded ~60-line chunks), the default `512 MiB` LMDB map holds roughly **~53,625 chunks** with `384d` CPU embeddings (`mxbai-embed-xsmall-v1`) or **~29,875 chunks** with `1024d` GPU embeddings (`nemotron-3.5-embed-q6-1024` / `qwen3-emb-0.6b-gguf`) before raising `MDB_MAP_FULL`. For massive monorepos above that ceiling, set `SMGREP_LMDB_MAP_MB=2048` (or higher) and run `smgrep index --force`.
- **Binary blobs, media assets, and minified vendor dumps:** SMGrep is built for navigable source code and docs; media/PDFs are skipped by default unless `[visual].enabled = true` is explicitly configured in `.smgrep.toml` (requires `nemotron-3.5-embed-q6-1024`, plus Poppler `pdftoppm` for PDFs). Run `smgrep init` to generate `.smgrepignore` tailored to your repo.
- **Native LSP language scope:** Direct native LSP (`smg.refs`, `smg.def`, `smg.hover`, `smg.diag`, `smg.rename`) supports TypeScript/JavaScript, Rust, Python, Go, C/C++, Java, and C# out of the box when the language server binary is installed; any other language can be configured via `.smgrep.toml` `[lsp.<name>]` or `SMGREP_LSP_COMMAND=serena` (or fall back to Tree-sitter AST `outline`/`readSymbol`/`regex`).
- **Large inline reads in MCP Mode:** QuickJS MCP responses are capped at **8 KB** per call and `smg.read` / `smg.readSymbol` default to a **150-line** window; dump-style inspection of giant generated files should be avoided in favor of targeted symbol/slice reads.

---

## Models & Licenses

| Component | Model / Crate | Format & Footprint | Official Source | License |
| :--- | :--- | :--- | :--- | :--- |
| **CPU Embedder (Default CPU)** | `mxbai-embed-xsmall-v1` (384d) | ONNX INT8 (~23 MB), < 200 MB RAM | [mixedbread-ai/mxbai-embed-xsmall-v1](https://huggingface.co/mixedbread-ai/mxbai-embed-xsmall-v1) | **Apache-2.0** |
| **GPU Embedder (Default GPU)** | `Nemotron-3.5-Embed-1B` (`Q6_K`, 1024d MRL) | GGUF (~900 MiB) + `tokenizer.json`, +1550 MiB VRAM | [maternion/Nemotron-3.5-Embed-1B-GGUF](https://huggingface.co/maternion/Nemotron-3.5-Embed-1B-GGUF) / [nvidia/Nemotron-3.5-Embed-1B-BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16) | **OpenMDW-1.1** |
| **Legacy GPU Embedder** | `Qwen3-Embedding-0.6B` (`Q8_0`, 1024d) | GGUF (~610 MiB) + `tokenizer.json`, +1032 MiB VRAM | [Qwen/Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) / [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | **Apache-2.0** |
| **Legacy Reranker (`--rerank`)** | `jina-reranker-v2-base-multilingual` | ONNX FP16 (~531 MiB), legacy opt-in only | [jinaai/jina-reranker-v2-base-multilingual](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual) | **CC-BY-NC-4.0** |
| **SMGrep Code** | All Rust workspace crates | Source & Binaries | [LICENSE](LICENSE) | **Apache-2.0** |

---

## Architecture & Security

- **How-To & Per-Repo Adaptation**: [docs/HOW_TO_USE.md](docs/HOW_TO_USE.md)
- **Capabilities Contract**: [CAPABILITIES.md](CAPABILITIES.md)
- **Architecture**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Security & Guardrails**: [SECURITY.md](SECURITY.md)
- **Contributing**: [CONTRIBUTING.md](CONTRIBUTING.md)
- **Changelog**: [CHANGELOG.md](CHANGELOG.md)

## Credits & Inspirations

- [mixedbread-ai/mgrep](https://github.com/mixedbread-ai/mgrep) — CLI UX and skim-first `% match` presentation
- [BeaconBay/ck](https://github.com/BeaconBay/ck) — local semantic grep design and ignore/catalog conventions
- [oraios/serena](https://github.com/oraios/serena) — optional external LSP bridge fallback (`SMGREP_LSP_COMMAND=serena`) for languages outside direct native LSP support
- [Cloudflare Code Mode](https://blog.cloudflare.com/code-mode/) — single-tool QuickJS `execute` MCP architecture
- [nvidia/Nemotron-3.5-Embed-1B-BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16) ([GGUF quantizations](https://huggingface.co/maternion/Nemotron-3.5-Embed-1B-GGUF)), [mixedbread-ai/mxbai-embed-xsmall-v1](https://huggingface.co/mixedbread-ai/mxbai-embed-xsmall-v1), [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), and [jinaai/jina-reranker-v2-base-multilingual](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual)
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [ONNX Runtime](https://onnxruntime.ai/), [Tantivy](https://github.com/quickwit-oss/tantivy), [Arroy](https://github.com/meilisearch/arroy), and [Tree-sitter](https://tree-sitter.github.io/)
