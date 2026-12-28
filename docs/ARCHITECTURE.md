# SMGrep Architecture (`v2.0.0`)

## 1. Workspace Overview

The Rust workspace is organized into five crates:

1. **`smgrep-core`**: serializable contracts (`SearchHit`, `SearchOptions`, `RegexMatch`, `PatchResult`, `LspEditResult`, `GitDiffResult`), path traversal guards (`normalize_rel_path`, `resolve_workspace_path`), and JSON cleanup (`strip_empty_json`).
2. **`smgrep-engine`**: local indexing and retrieval engine:
   - File walker and read guard with a built-in noise guard (skipping binary/media/PDF/audio/font/archive/DB assets, `*.tiktoken` BPE tables, minified bundles, and framework caches like `.next/`, `target/`, `node_modules/`), honoring `.gitignore` (root + nested), `.git/info/exclude`, global gitignore, `.smgrepignore` (plus legacy `.ckignore` / `.osgrepignore`), while unconditionally blocking `.git/**`, `.smgrep/**`, `.env*` (except `.env.example`, `.env.sample`, `.env.template`), SSH keys (`id_rsa`, `id_ed25519`, `id_ecdsa`, `id_dsa`), key/cert/vault files (`.pem`, `.key`, `.p12`, `.pfx`, `.jks`, `.keystore`, `.kdbx`), and binary/visual/audio reads (`read.rs`).
   - Workspace setup & CLI/engine primitives (`init`, `outline`/`read-symbol` across 13 code languages incl. Kotlin + Markdown, `repo-map`, `verify`), opt-in visual indexing (`visual.rs`, images + Poppler `pdftoppm` PDF pages), and opt-in audio indexing (`audio.rs`, `ffmpeg` `16 kHz` mono WAV windows) reading optional `.smgrep.toml` configuration.
   - Tree-sitter AST chunker defaulting to `ChunkMode::Ast` (standalone symbols `10..=150L`, micro definitions grouped, oversized symbols split with parent metadata; `ChunkMode::Lines65` `min=30/target=65/max=100/overlap=10` opt-out via `SMGREP_CHUNK_MODE=lines65`), keeping chunks within `DEFAULT_MAX_CHUNK_CHARS = 8000` and formatting them with `EmbeddingGemma 2`'s native `"title: <rel_path> | text: "` prefix (plus opt-in `SMGREP_EXP_CHUNK_HEADER` split-chunk header context in `store.rs`, off by default pending `suite_v2` evaluation).
   - Vector index (`arroy` `f16` backed by `heed`/LMDB with `EXACT_SCAN_MAX_VECTORS = 20_000` scan guard), deterministic `BTreeMap` dirty-only `manifest.json` (`mtime_nanos` / racy-git guard), and lexical BM25 (`tantivy` with `camelCase`/`snake_case` identifier splitting and `194`-word PT/EN stopwords with diacritic folding).
   - Multi-workspace local HTTP daemon (`daemon/`: `discovery.rs`, `protocol.rs`, `pool.rs`, `server.rs`, `client.rs`) protected by a `0600` bearer token file (`daemon.json`), daemon-local trust store resolution (no HTTP `x-smgrep-trust-file` header override), in-flight request tracking against mid-request idle shutdown, and configurable idle timers.
   - Modular embedders (`embedder/`: `llama_server.rs`, `mock.rs`) and direct native LSP subsystem (`lsp/`: `resolve.rs`, `native.rs`, `workspace_edit.rs`, `serena_bridge.rs`).
3. **`smgrep-sandbox`**: isolated `rquickjs` JavaScript runtime (`js_runtime.rs`, 32 MB memory cap, 15 s JS CPU limit, 24 KB default rendered output cap, zero `fs`/`net`/`process` access), read-only `cli` batch locator (`cli.rs`) with brief output for flagless `search` and decoupled Cascade Auto-Inline (`<=150L`, `cascade.rs`) for `regex`/flagged `search`, compact text rendering (`render.rs`), and `smg.*` execution.
4. **`smgrep-mcp`**: `stdio` MCP server (`rmcp`) exposing the default 3-tool surface (`hybrid`: declarative read-only `search` and `grep` bypassing QuickJS, plus Code Mode `execute` with 9 `smg.*` helpers), `--toolset cli` (1-tool warm-daemon `cli` batch locator with no QuickJS/LSP), or `--toolset cli-hybrid` / `--with-lsp` (2-tool `cli` + `execute` hard-allowlisted via `CLI_HYBRID_ALLOWED_METHODS` to the 5 LSP/edit methods `refs`, `def`, `diag`, `rename`, `edit` plus internal `"patch"`), along with `skill://smgrep/SKILL.md` and `skill://smgrep/cli-hybrid.md` resources.
5. **`smgrep-cli`**: `smgrep` binary (`main.rs` unified `CliBackend`, `render.rs`, `doctor.rs`) providing direct semantic/hybrid/lexical search (`smgrep "<part>" ["<part>" ...]` and `smgrep search` print code via `brief.rs`; `-o` / `-m` / `-c` / `--hybrid` / `--sem` / `--lex` / `--jsonl` print locations), built-in regex mode (`smgrep -r "<pattern>"` with `-w`/`-F`/`-l`/`-C`/`-A`/`-B` and `--path`), workspace scaffolding (`init`), trust management (`trust`), index lifecycle (`index`, `status`, `clean`), skim-first inspection (`files`, `regex`, `outline`, `read`, `read-symbol`/`symbol`, `repo-map`, `verify --filter`), `cli`, `doctor`, `daemon`, `diff`, `recent`, and `mcp [--toolset hybrid|cli|cli-hybrid] [--with-lsp]`.

## 2. Retrieval Pipeline

1. **Default 1-Shot Hybrid Retrieval**:
   - **Default preset (`embeddinggemma-2-q8-768`, `Apache-2.0`)**: `LlamaServerEmbedder` manages a local `llama-server` child process (`--embedding --pooling mean -ngl <N> -c 8192 -b 8192 -ub 2048 --parallel 4 --host 127.0.0.1 --port <P> --log-disable -fa on`; CPU via `SMGREP_LLAMA_NGL=0`, default GPU offload `99`) with `"task: code retrieval | query: "` / `"title: <rel_path> | text: "` formatting, token-length sorted packed micro-batches (`ubatch_size - 16` BOS/EOS headroom), and full `768d` (plus `512d`/`256d` MRL + L2 renorm). `llama-server` presence is checked fail-fast before downloading the GGUF model.
   - Weighted Reciprocal Rank Fusion (`k = 60`) combines dense cosine similarity and Tantivy BM25 scores, followed by multimodal RRF balancing (`visual_rrf_mult = 1.95` when opt-in visual/audio chunks lack a BM25 hit) and hygiene multipliers (`.md` `0.55` unless scoped to docs; data/notebook files `.json`/`.jsonl`/`.tsv`/`.csv`/`.ipynb` `0.45`; legal/packaging boilerplate `0.45` via `is_boilerplate_rel_path`; test files/blocks `0.45` unless query mentions tests; default `per_file = 1` for `limit <= 8`, `5` for `limit > 8`, and `BRIEF_HITS_PER_FILE = 8` in brief passes).
   - Default 1-shot `% match` calibration maps per-query RRF z-scores via `100 * sigmoid(1.25 * z - 0.45)` (relative to other candidates in the same query).
   - Opt-in visual (`[visual]`) and audio (`[audio]`) indexing spawn `llama-server -mm` (`mmproj-BF16.gguf` for `EmbeddingGemma 2`) strictly during multimodal embedding and immediately unload it afterward so the resting search daemon remains in lightweight text mode (`0` lingering `-mm` processes).
   - Opt-in experimental flags `SMGREP_EXP_CHUNK_HEADER` (`store.rs`, prepends parent/section header to split chunks during indexing) and `SMGREP_EXP_LEFTOVER_FILL` (`brief.rs`, appends up to 2 whole extra functions from top-5 chunks into leftover `MAX_CODE_CHARS` budget) are **off by default** pending `suite_v2` evaluation.
2. **Brief output with code (`smgrep "<part>" ...`, `smgrep cli 'search ...'`, MCP `cli` `search`, `brief.rs`)**:
   - Updates the index first. A missing index is only created at the root of a Git repository, so a search from a home folder never starts indexing it.
   - Runs the dense and the hybrid search for each description (up to 4, 40 hits each, `BRIEF_HITS_PER_FILE = 8`), joins all lists by rank (RRF, `k = 8`) with weights (`1.6` dense / `1.0` hybrid), compact type-only penalty (`1.55`), docs/data (`2.5`), and tests (`1.6`). The 2 best files of each description come first, so one part of a question cannot crowd out another.
   - Prints up to 5 code blocks across at least 3 distinct files when available using the `P2b` whole-or-ref allocator governed by `MAX_CODE_CHARS = 16,000` (byte-bounded by `SMGREP_MAX_OUTPUT_BYTES` in `cli`; `B1` protects `B2`; up to `2` code slots per file with order-independent adjacent fusion; overlapping same-symbol slice harvesting; clamped `[matched a-b]` ranges on demoted 1-line refs; neutral `[possible forwarder -> calls ...]` hint; `# Other functions in shown files` capped at `30` per file) and one line for each of the next 10 candidates. When a displayed block covers `<100%` of its most specific non-container AST symbol, its header reports the full AST boundary (`full symbol: <name> lines X-Y (NL; shown a-b)`).
   - Flagless `smgrep "<part>" ...`, `smgrep cli 'search ...'`, and MCP `cli` `search ...` all use `brief.rs`. Shaping/mode flags (`-o`, `-m`, `-c`, `--snippet`, `--per-file`, `--strict`, `--hybrid`, `--sem`, `--lex`, plus `--json`/`--jsonl` in the OS shell and `--mode`/`--inline-max`/`--no-inline`/`--lookup` in `cli`) switch to the plain location/cascade list (`--json`/`--jsonl` are no-ops in `cli` and stay on `brief.rs`).

### Layer Limits

| Layer          | File                                  | Constants                                                                            | Why it exists                                                                               |
| -------------- | ------------------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| Index chunking | `crates/smgrep-engine/src/chunker.rs` | `AST_MAX_SYMBOL_LINES = 150`, `DEFAULT_MAX_CHUNK_CHARS = 8000`                       | Physical embedder window (`2048` tokens in `embeddinggemma-2`) and avoiding vector dilution |
| Search display | `crates/smgrep-engine/src/brief.rs`   | `MAX_CODE_CHARS = 16_000`, `BRIEF_HITS_PER_FILE = 8`, `TOP_FULL_EXCERPT_LINES = 150` | `P2b` whole-or-ref allocation within `16,000` chars (`v0` fused window bound / clamp)       |
| Symbol reading | `crates/smgrep-engine/src/read.rs`    | No line cap (`max_lines: None` returns full symbol); `DEFAULT_MAX_OUTPUT_BYTES`      | Avoids silent symbol cuts; payload size is guarded in bytes                                 |
| Payload guard  | `crates/smgrep-core/src/lib.rs`       | `DEFAULT_MAX_OUTPUT_BYTES = 24_576` (`SMGREP_MAX_OUTPUT_BYTES`)                      | `smgrep` payload guard (not an MCP protocol limit), configurable by env                     |

3. **Anchor Snippets (`--snippet N`)**:
   - Selects a sensitive anchor line by identifier/lexical overlap (skipping isolated braces) and renders a centered `N`-line window.

## 3. Security & Direct Native LSP

- Relative paths resolving outside the canonical workspace root fail with `WORKSPACE_ESCAPE_ERR`, and `normalize_rel_path` rejects `..`, `RootDir`, and `Prefix` components.
- Protected agent write paths block `.git/**`, `.smgrep/**`, `node_modules/**`, `.venv/**`, `venv/**` (case-insensitive), `.smgrep.toml`, `.smgrepignore`, `.ckignore`, `.osgrepignore`, and secret files (`.gitignore` remains editable). Inline credential and PEM private key redaction applies to both Git diffs (`git.rs`, including `diff --cc` merge-conflict secret patches) and patch/edit diffs (`patch.rs:compute_compact_diff`). `smgrep verify` / `/v1/verify` always require workspace trust resolved strictly from the daemon's own process environment (`SMGREP_TRUST_FILE` or `~/.cache/smgrep/trusted.json`, with no HTTP `x-smgrep-trust-file` header override), enforce a 300s default timeout (`SMGREP_VERIFY_TIMEOUT_SECS`) with process-group kill, and retain head+tail output within 256 KiB per stream.
- Code navigation & refactoring (`smg.refs`, `smg.def` with auto-hover, `smg.diag`, `smg.rename`, plus AST/literal `smg.edit`) connect directly via LSP JSON-RPC 2.0 to native language servers (`typescript-language-server`, `rust-analyzer`, `basedpyright`/`pyright`, `gopls`, `clangd`, `jdtls`, `csharp-ls`) or custom `--stdio` servers configured under `.smgrep.toml` `[lsp.<name>]`, with precedence `SMGREP_LSP_COMMAND` > `.smgrep.toml` `[lsp]` > built-in native servers, cold-start readiness tracking with automatic `-32801`/`-32802` retry, and automatic idle shutdown (`SMGREP_LSP_IDLE_SECS`).
- Runtime capabilities vs. internal engine modules are specified in [CAPABILITIES.md](CAPABILITIES.md) and verified against `tools/list` in `mcp_stdio_e2e`.

## 4. Pipeline & MCP Sandbox Diagrams

### Indexing & Retrieval Pipeline

```mermaid
flowchart LR
  subgraph IDX["① Index (incremental · .smgrep/)"]
    direction TB
    SRC["Source files<br/>.gitignore · .smgrepignore"] --> AST["Tree-sitter AST<br/>symbol-aware chunks"]
    AST --> BM25[("Tantivy BM25<br/>camel / snake split")]
    AST --> EMB["Embedder<br/>EmbeddingGemma 2 Q8_0 (768d, GPU or CPU)"]
    MM["Opt-in Media (.smgrep.toml)<br/>[visual] pdftoppm · [audio] ffmpeg"] -.->|"on-demand mmproj-BF16<br/>(unloaded after index)"| EMB
    EMB --> VEC[("Arroy vectors<br/>shared space")]
  end

  subgraph QRY["② 1-Shot Query (CLI or MCP)"]
    direction TB
    IN["smgrep query<br/>or MCP search(...)"] --> RET["Hybrid Retrieve<br/>Vectors + BM25"]
    RET --> RRF["RRF k=60 + Hygiene<br/>1-shot hybrid"]
    RRF --> OUT["Ranked Hits<br/>path:lines · visual · audio"]
    OUT --> NEXT["--snippet N · smg.read(p, sym) · LSP"]
  end

  IDX -.-> QRY
```

### MCP Flows (`hybrid` 3-Tool Default & `--toolset cli-hybrid`)

```mermaid
sequenceDiagram
  autonumber
  participant C as AI Agent / MCP Client
  participant M as smgrep mcp (stdio)
  participant J as QuickJS Sandbox
  participant D as Local Daemon · LSP · Git
  alt 3-tool default: simple semantic or exact search
    C->>M: search(...) or grep(...)
    M->>D: Direct HTTP search / grep-searcher (zero QuickJS)
    D-->>M: Ranked hits or grouped matches (cascade <=150L)
  else --toolset cli-hybrid: batched discovery & brief/cascade
    C->>M: cli("search ... && -r ... && outline ...")
    M->>D: Up to 8 batched queries (partial fault tolerance)
    D-->>M: Brief code (flagless search) + <=150L cascade (regex/flagged search)
  else Multi-step AST, LSP, Edit
    C->>M: execute(js, root?)
    M->>J: eval (32 MB RAM · 15s CPU · smg.* surface)
    J->>D: 9 helpers in hybrid (incl. AST reads) or 5 LSP/edit methods in cli-hybrid (+ internal patch)
    D-->>J: structured AST slices, JSON-RPC 2.0 & diffs
    J-->>M: auto-rendered Markdown text
  end
  M-->>C: response (<= 24 KB default, or SMGREP_MAX_OUTPUT_BYTES)
```
