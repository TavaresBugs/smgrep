# How to Use & Adapt SMGrep to Any Repository

SMGrep works out-of-the-box with zero configuration (defaulting to **`embeddinggemma-2-q8-768`** 1-shot hybrid search via `llama-server` on both GPU and CPU), and adapts to any codebase via two optional files at the repository root: **`.smgrepignore`** and **`.smgrep.toml`**.

## 1. Quick Start (Any Repository)

```bash
# 1. Inspect environment, default model SHA-256 integrity, llama-server flags, and native LSP servers
smgrep doctor
smgrep doctor --json

# 2. Detect stack + non-code asset floods and generate .smgrepignore & .smgrep.toml
smgrep init

# 2b. Review .smgrep.toml and explicitly trust the workspace for verify / custom LSP / local binaries
smgrep trust

# 3. Build 1-shot semantic + BM25 index (respecting built-in noise guard + .smgrepignore)
smgrep index

# 4. Ask what the code does: prints the code of the best files. Or inspect a 1,500-token AST map
smgrep "validate workspace path traversal"
smgrep repo-map
```

### Search by meaning

```bash
smgrep "retry a failed request" "give up after too many tries"   # up to 5 code blocks across >=3 files when available (within 16,000 chars) + 10 more candidates
smgrep "retry logic" --path src/                                  # only under src/
smgrep "retry logic" --path src,crates                            # under either folder (`!docs` excludes one)
smgrep "retry logic" -m 5                                         # locations only, top 5
smgrep -o "retry logic"                                           # unique file paths only
smgrep -c "retry logic" -m 4                                      # locations with the matched code
smgrep "retry logic" --snippet 5                                  # locations with a 5-line preview
```

- Quote each part of the question on its own, up to 4. Each part gets its best files near the top.
- The index is updated before the search. A missing index is created only at the root of a Git repository; anywhere else, run `smgrep index` first.
- Any flag that shapes the list (`-o`, `-m`, `-c`, `--snippet`, `--per-file`, `--strict`, `--json`, `--jsonl`, `--hybrid`, `--sem`, `--lex`) prints locations and takes one query.
- Default indexing uses AST symbol-aligned chunks (`ChunkMode::Ast`), and shell/`cli` flagless briefs allocate whole symbols or references via `P2b` within `MAX_CODE_CHARS = 16,000` (with `[matched a-b]` ranges on demoted 1-line references). Set `SMGREP_CHUNK_MODE=lines65` to opt back into fixed 65-line windows.
- The order is a guess. Check that the code shown does what you asked, and not only calls it.

### Search exact text or regex (no index needed)

```bash
smgrep -r "TODO|FIXME" --glob "*.rs"
smgrep -r -o "verifyToken"                 # unique file paths only
smgrep -r -F "parse_config(" -C 2          # literal text, 2 lines of context
```

### Read symbols without opening whole files

```bash
smgrep outline src/main.rs                           # symbols and line bounds in a file
smgrep symbol src/auth.ts:verifyToken src/db.ts:open # complete AST symbols across files (no 150-line cap; byte-bounded)
```

### Limits

- Both GPU and CPU run the exact same `EmbeddingGemma 2` model via `llama-server`, so retrieval accuracy is identical; CPU mode (`SMGREP_LLAMA_NGL=0`) is simply slower than GPU offloading, especially during initial indexing.
- Images, PDFs and audio are skipped unless you [enable them](#6-opt-in-multimodal-search-visual-imagespdfs--audio-recordings).
- Very large monorepos need a bigger index limit (`SMGREP_LMDB_MAP_MB`).

### llama-server setup (CPU & GPU)

SMGrep requires [`llama-server`](https://github.com/ggml-org/llama.cpp) on your `PATH` (or `~/.cache/smgrep/bin/llama-server`; override with `SMGREP_LLAMA_SERVER`). `smgrep` checks for `llama-server` **before** downloading the ~296 MB `EmbeddingGemma 2` GGUF model (fail-fast).

- **macOS:** `brew install llama.cpp`
- **Linux:** `brew install llama.cpp` or place a prebuilt binary from `llama.cpp` Releases into `~/.cache/smgrep/bin/llama-server` (or `PATH`)
- **Windows:** `winget install ggml.llamacpp` or place a prebuilt binary in `PATH` (or `%USERPROFILE%\.cache\smgrep\bin\llama-server.exe`)

By default, `smgrep` passes `-ngl 99` so supported GPUs offload automatically (~550 MiB VRAM with `EmbeddingGemma 2`). To force CPU-only execution, set `SMGREP_LLAMA_NGL=0`.

```bash
smgrep doctor                                              # checks llama-server and the model
smgrep index
```

### Selecting Embedding Presets

- **Default (`embeddinggemma-2-q8-768`, GPU & CPU):** 768d GGUF (`296 MB`, `8k` context, `Apache-2.0`), bidirectional mean pooling + Flash Attention (`-fa on`) + native `title: {path} | text: ` formatting (`~550 MiB` VRAM on GPU; set `SMGREP_LLAMA_NGL=0` for CPU). Best multilingual accuracy and unified multimodal (`[visual]` + `[audio]`) support with zero reranker overhead.
- **Compact (`embeddinggemma-2-q8-512` / `embeddinggemma-2-q8-256`):** pass `smgrep index --model embeddinggemma-2-q8-256 --switch-model` for Matryoshka compression (~56% smaller Whisper index on disk).
- **Upgrading pre-`v2.0.0` indexes:** legacy presets (`nemotron-3.5-embed-*`, `qwen3-emb-0.6b-gguf`, `mxbai-xsmall`) were removed in `v2.0.0`; run `smgrep index --switch-model` to rebuild an older index with `embeddinggemma-2-q8-768`. Until then `smgrep status` reports `unsupported model`, and semantic search and `smgrep index` stop with an error that names this command.

## 2. Built-in Noise Guard vs. `.smgrepignore`

- **Built-in noise guard (zero config):** automatically skips framework caches (`.next/`, `.nuxt/`, `.svelte-kit/`, `.turbo/`, `.vite/`, `node_modules/`, `target/`, `.venv/`, `__pycache__/`), lockfiles, `next-env.d.ts`, `*.min.{js,cjs,mjs,css}`, `*.map`, `*.tiktoken` BPE tables, binary/media/font/archive/DB assets, and files `> 2 MB`. Notice `hygiene_multiplier` also downranks `.md` (`0.55` unless scoped to docs), data/notebook files (`.json`/`.jsonl`/`.tsv`/`.csv`/`.ipynb`, `0.45`), legal/packaging boilerplate (`0.45` via `is_boilerplate_rel_path`), and test blocks (`0.45` unless the query mentions tests).

`smgrep init` additionally scans for folders that hold only assets (for example `apps/web/public/icons/` with thousands of SVG icons) and for `tests/fixtures/`, and writes a tailored `.smgrepignore`. A folder that also contains code, XML, or other indexable files is never ignored because of its images. Edit `.smgrepignore` using standard `.gitignore` syntax to exclude project-specific generated folders or large datasets.

## 3. Adapting `.smgrep.toml` to Your Stack

`smgrep init` creates `.smgrep.toml` with sensible defaults. Customize it per repo:

```toml
[search]
limit = 8

[repo_map]
max_tokens = 1500
max_sigs = 8

[verify]
commands = [
  "./node_modules/.bin/tsc --noEmit --pretty false",
  "node scripts/check-arch.mjs --changed",
  "./node_modules/.bin/vitest run"
]

# Optional: custom --stdio LSP definitions or per-language overrides
[lsp.kotlin]
extensions = ["kt", "kts"]
command = "kotlin-language-server"
args = []
language_id = "kotlin"
```

### Stack Recipes

- **TypeScript / Next.js Monorepo:**
  - Keep `.next/`, `next-env.d.ts`, `public/` icons, and `**/vendor/` in `.smgrepignore`.
  - Set `[verify].commands` to your typecheck + architecture check + test runner (run selectively via `smgrep verify --filter tsc`).
  - Use `smg.repoMap({ scope: "packages/core/src", maxTokens: 1200 })` in MCP Code Mode to inspect a single subsystem (`smg.read(path, start, end)` defaults to a 150-line window; `smg.read(path, symbol)` returns the full AST symbol bounded by `SMGREP_MAX_OUTPUT_BYTES`).
- **Rust Workspace:**
  - `rust-analyzer` is used automatically for `smg.refs`, `smg.def` (with hover type/doc summary), `smg.diag`, and `smg.rename`.
  - Default `[verify].commands`: `["cargo check --workspace", "cargo test --workspace"]`.
- **Python Project:**
  - Install `basedpyright` or `pyright` for direct native LSP, and set `[verify].commands = ["pytest -q"]`.

## 4. Native LSP Setup & Custom `[lsp]` Configuration

SMGrep runs direct JSON-RPC 2.0 sessions against native `--stdio` language servers (zero external wrapper required). Precedence order is strictly **`SMGREP_LSP_COMMAND` env override > `.smgrep.toml` `[lsp.*]` > built-in native server**:

| Language            | Extensions                                           | Built-in Server                                  | Recommended Install                                            |
| :------------------ | :--------------------------------------------------- | :----------------------------------------------- | :------------------------------------------------------------- |
| **TypeScript / JS** | `ts`, `tsx`, `mts`, `cts`, `js`, `jsx`, `mjs`, `cjs` | `typescript-language-server`                     | `npm install -g typescript-language-server typescript`         |
| **Rust**            | `rs`                                                 | `rust-analyzer`                                  | `rustup component add rust-analyzer`                           |
| **Python**          | `py`, `pyi`                                          | `basedpyright-langserver` / `pyright-langserver` | `uv tool install basedpyright` _(or `npm install -g pyright`)_ |
| **Go**              | `go`                                                 | `gopls`                                          | `go install golang.org/x/tools/gopls@latest`                   |
| **C / C++**         | `c`, `h`, `cc`, `cpp`, `cxx`, `hpp`                  | `clangd`                                         | `sudo apt install clangd` / `pacman -S clang`                  |
| **Java**            | `java`                                               | `jdtls`                                          | `brew install jdtls` / system package `jdtls`                  |
| **C#**              | `cs`                                                 | `csharp-ls`                                      | `dotnet tool install --global csharp-ls`                       |

### Extending Any Other Language via `.smgrep.toml` `[lsp.<name>]`

Add custom `--stdio` servers (e.g., Kotlin, PHP, Elixir, Zig, Lua) or override a built-in server without recompiling `smgrep`:

```toml
[lsp.php]
extensions = ["php"]
command = "intelephense"
args = ["--stdio"]
language_id = "php"

[lsp.elixir]
extensions = ["ex", "exs"]
command = "elixir-ls"
args = []
language_id = "elixir"

[lsp.zig]
extensions = ["zig", "zon"]
command = "zls"
args = []
language_id = "zig"
```

Run `smgrep doctor` to inspect both built-in native LSPs and any `[lsp.*]` entries resolved from `.smgrep.toml`. External bridges (`SMGREP_LSP_COMMAND=serena`) remain available as a global override, alongside Tree-sitter `outline` / `read-symbol` / `repo-map`.

## 5. MCP Server Setup (`--toolset cli`, `--with-lsp`, `--toolset hybrid`)

Add `smgrep` to your MCP client ([`configs/antigravity.mcp_config.json`](../configs/antigravity.mcp_config.json) / `.claude.json` / `.codex/config.toml`). Passing `--toolset cli` exposes a single warm-daemon `cli` batch tool (`search` with `-o`/`-c`/`--no-inline`, `regex`, `files`, `outline`, and batched `symbol path:sym1,sym2`, with `<=150L` cascade auto-inline) without QuickJS or LSP schema overhead; add `--with-lsp` (or `--toolset cli-hybrid`) when you also want `execute` for LSP/atomic edits. Omitting `--toolset` preserves the legacy three-tool surface (`hybrid`: `search`, `grep`, and Code Mode `execute` with 9 `smg.*` helpers including `smg.read`), suited for clients needing strict JSON tool schemas or lacking native `read_file`. See [`EDGES.md`](EDGES.md) for measured latencies and CLI vs. MCP trade-offs:

```json
{
  "mcpServers": {
    "smgrep": {
      "command": "smgrep",
      "args": ["mcp", "--toolset", "cli-hybrid", "--root", "/path/to/your/repo"]
    }
  }
}
```

### Security & Workspace Trust (`smgrep trust`, `--read-only`, `--no-verify`)

- **Out-of-repo workspace trust:** `smgrep verify` (and legacy `smg.verify` runtime calls), `.smgrep.toml` `[verify].commands`, `[lsp.*]` custom servers, and repo-local `node_modules/.bin/typescript-language-server` refuse to run until you explicitly approve the workspace with `smgrep trust` (stored in `~/.cache/smgrep/trusted.json` keyed by canonical path and `.smgrep.toml` SHA-256; any edit to `.smgrep.toml` invalidates trust until re-approved).
- **Protected write paths:** `smg.edit` (AST symbol or `{ oldText, newText }` literal patch) and `smg.rename` unconditionally block writes to `.smgrep.toml`, `.smgrepignore`, `.git/`, `.smgrep/`, `node_modules/`, `.venv/`, `venv/`, and secret files: `.env*` (except `.env.example`, `.env.sample`, `.env.template`), SSH keys (`id_rsa`, `id_ed25519`, `id_ecdsa`, `id_dsa`), and key/cert/vault files (`.pem`, `.key`, `.p12`, `.pfx`, `.jks`, `.keystore`, `.kdbx`).
- **Auto-approve hardening:** if you configure your MCP client to auto-approve `execute` for read-only research—or want to prevent an agent from modifying test files and running legacy `verify`—pass `--read-only` (and/or `--no-verify`) to `smgrep mcp` (see [`skills/smgrep/SKILL.md`](../skills/smgrep/SKILL.md) for the agent workflow skill and `python3 scripts/package-skill.py` to build a `.skill` bundle):
  ```json
  "args": ["mcp", "--toolset", "cli-hybrid", "--root", "/path/to/your/repo", "--read-only", "--no-verify"]
  ```

Example composite `execute` call combining index status, batch AST `outline`, and smart symbol `read` in one round-trip (`smg.*` contracts are listed in [CAPABILITIES.md](CAPABILITIES.md)):

```javascript
const [st, syms, body] = await Promise.all([
  smg.status(),
  smg.outline(["crates/smgrep-engine/src/models.rs", "crates/smgrep-mcp/src/lib.rs"]),
  smg.read("crates/smgrep-mcp/src/lib.rs", "ExecuteRequest"),
]);
return { st, syms, body };
```

### Teach your agent when to use it

Agents reach for `grep` by habit. In our tests, an agent with the tool available but optional used it in only 4 of 10 runs, so say it in the instructions file your agent reads (`AGENTS.md` or `CLAUDE.md`):

```markdown
## Code search

- To find code by what it does, start with `smgrep "<part of the question>" "<another part>"` (up to 4, in English). It prints the code of the best files.
- Check that the code shown does the job and not only calls it. If not, open the listed candidate that does.
- When you already know the name or the text, use `smgrep -r "name"`.
```

For MCP, add this instead:

```markdown
## Code search

- `--toolset cli` (1 tool: `cli`): batch `search` (`-o` / `-c` / `--no-inline`), `regex` (`-o`), `outline`, and complete AST `symbol path:sym1,sym2`; read larger spans via native `read_file`.
- Add `--with-lsp` (or `--toolset cli-hybrid`) if you also want `execute` (`smg.refs`, `smg.def`, `smg.diag`, `smg.rename`, `smg.edit`).
```

The [workflow skill](../skills/smgrep/SKILL.md) (with [troubleshooting](../skills/smgrep/references/workflows.md) and [`cli-hybrid` routing](../skills/smgrep/references/cli-hybrid.md)) covers both. Reading it costs the agent tokens, so the lines above are enough for plain shell use:

| Agent       | Copy `skills/smgrep/` to                                                      |
| :---------- | :---------------------------------------------------------------------------- |
| Claude Code | `.claude/skills/smgrep/` (or package with `python3 scripts/package-skill.py`) |
| Antigravity | `.agents/skills/smgrep/` (or `~/.gemini/config/skills/smgrep/` globally)      |

A single-file mirror is in [`configs/antigravity.skill.md`](../configs/antigravity.skill.md).

## 6. Opt-In Multimodal Search (`[visual]` Images/PDFs & `[audio]` Recordings)

Visual and audio indexing are **disabled by default** (`enabled = false`) so code-only repositories pay zero download or indexing overhead. When enabled with `embeddinggemma-2-q8-768`, `smgrep` embeds PNG/JPEG/WEBP images, PDF pages, and `16 kHz` mono WAV audio windows into the same shared `768d` vector space using the unified `mmproj-BF16.gguf` projector (unloaded immediately after indexing so the search daemon rests in lightweight `~550 MiB` text mode).

Enable `[visual]` and/or `[audio]` in `.smgrep.toml`:

```toml
[visual]
enabled = true
extensions = ["png", "jpg", "jpeg", "webp", "pdf"]
min_width = 128
min_height = 128
max_edge = 1120
max_pdf_pages = 30
pdf_dpi = 150

[audio]
enabled = true
extensions = ["wav", "mp3", "m4a", "ogg", "flac"]
window_seconds = 30
max_audio_seconds = 600
sample_rate = 16000
```

- PDF page rasterization requires Poppler (`pdftoppm` in `PATH`, or `SMGREP_PDFTOPPM_BIN`); if `pdftoppm` is absent, PDFs are skipped with a warning while code and images still index cleanly.
- Audio transcoding/slicing requires `ffmpeg` in `PATH` (or `SMGREP_FFMPEG_BIN`); if `ffmpeg` is absent, audio files are skipped with a warning while code and visuals still index cleanly.
- If `smgrep init` previously added `*.png` / `*.pdf` / `*.mp3` / `*.wav` rules to `.smgrepignore`, remove those lines (or scope `!docs/*.pdf` / `!calls/*.mp3`) so `smgrep` can discover the media assets you want indexed.
- Check `smgrep doctor` for `embeddinggemma-2-mmproj`, `pdftoppm`, and `ffmpeg` status.

## 7. Complete Environment Variables & CLI Diagnostics (`smgrep doctor` / `--json`)

Every CLI inspection/index command (`files`, `outline`, `read`, `read-symbol`, `status`, `index`, `clean`, `init`, `diff`, `recent`, `regex`, `repo-map`, `verify`) outputs compact human text by default and supports `--json` for scripts.

### Environment Variables Reference

- `SMGREP_LLAMA_SERVER` / `SMGREP_LLAMA_SERVER_BIN`: explicit `llama-server` binary path (used for both GPU and CPU)
- `SMGREP_EMBED_GGUF` / `SMGREP_EMBED_MMPROJ`: local `EmbeddingGemma 2` model / `mmproj-BF16.gguf` projector paths for air-gapped environments
- `SMGREP_CHUNK_MODE`: `ast` (default symbol-aligned chunking) or `lines65` (opt-out fixed 65-line windows)
- `SMGREP_EXP_CHUNK_HEADER`: opt-in experimental flag (default off pending `suite_v2` evaluation); prepends parent/section header to split chunks during indexing. The index records the setting it was built with and keeps it; `smgrep index --force` rebuilds with the current one
- `SMGREP_EXP_LEFTOVER_FILL`: opt-in experimental flag (default off pending `suite_v2` evaluation); fills leftover `MAX_CODE_CHARS` budget with up to 2 whole extra functions from top-5 chunks
- `SMGREP_BRIEF_CODE_FILES`: max code blocks in brief output (`1..=5`, default `5`)
- `SMGREP_VERIFY_TIMEOUT_SECS`: per-step timeout for `smgrep verify` (default `300` s)
- `SMGREP_BRIEF_MAX_CHUNKS_PER_FILE` / `SMGREP_BRIEF_KEEP_TOP1_ANCHOR` / `SMGREP_BRIEF_TAIL_EXCERPT_LINES`: advanced shell brief merge and display overrides
- `SMGREP_MEDIA_TIMEOUT_SECS`: per-file timeout in seconds for `pdftoppm`/`ffmpeg` (default `60` s, probe capped at `15` s)
- `SMGREP_PDFTOPPM_BIN` / `SMGREP_FFMPEG_BIN`: explicit Poppler `pdftoppm` (`[visual].enabled = true`) and `ffmpeg` (`[audio].enabled = true`) binary paths (empty disables PDF or audio indexing respectively)
- `SMGREP_LLAMA_NGL`: optional GPU layer offload count passed to `llama-server` (`99` default; set `0` to run all layers on CPU)
- `SMGREP_VERIFY_GGUF_SHA256`: set to `1`/`true` to re-verify SHA-256 of cached GGUF weights on every startup (initial Hugging Face downloads always verify SHA-256)
- `SMGREP_HOST` / `SMGREP_PORT` / `SMGREP_RUNTIME_DIR` / `SMGREP_ALLOW_NON_LOOPBACK`: HTTP daemon bind host (`127.0.0.1` loopback by default; set `SMGREP_ALLOW_NON_LOOPBACK=1` only when intentionally exposing non-loopback interfaces), port (`4444`), and `daemon.json` directory (`~/.cache/smgrep/`)
- `SMGREP_TRUST_FILE`: overrides `~/.cache/smgrep/trusted.json`; resolved strictly from the daemon/local process env, never via HTTP headers
- `SMGREP_LMDB_MAP_MB`: virtual LMDB map size in MiB for `.smgrep/vectors.mdb/` (default `512` MiB)
- `SMGREP_EMBEDDER_IDLE_SECS`: override idle unload timeout (`600` s default) for loaded embedder instances
- `SMGREP_ALLOW_IGNORED_READ`: set to `1`/`true` to permit `read`/`outline` on gitignored files (secrets `.env*`/SSH keys/keystores and `.git`/`.smgrep` always remain blocked)
- `SMGREP_ROOT`: workspace root override for `smgrep mcp`, taking precedence over `--root`
- `SMGREP_MCP_TOOLSET`: env equivalent of `smgrep mcp --toolset` (`hybrid` | `cli` | `cli-hybrid`)
- `SMGREP_MCP_WITH_LSP`: env equivalent of `smgrep mcp --with-lsp` (default `false`)
- `SMGREP_MCP_READ_ONLY`: env equivalent of `smgrep mcp --read-only` (default `false`)
- `SMGREP_MCP_NO_VERIFY`: env equivalent of `smgrep mcp --no-verify` (default `false`)
- `SMGREP_ALLOWED_ROOTS` / `SMGREP_MAX_OUTPUT_BYTES` / `SMGREP_SANDBOX_TIMEOUT_MS`: MCP workspace allowlist and QuickJS sandbox budget overrides
- `SMGREP_LSP_COMMAND` / `SMGREP_LSP_ARGS` / `SMGREP_LSP_IDLE_SECS` / `SMGREP_LSP_PREWARM`: override the 7 built-in native direct LSPs (`typescript-language-server`, `rust-analyzer`, `basedpyright`/`pyright`, `gopls`, `clangd`, `jdtls`, `csharp-ls`) and `.smgrep.toml` `[lsp.*]` with an optional external bridge (e.g. `SMGREP_LSP_COMMAND=serena`), adjust idle shutdown, or set `SMGREP_LSP_PREWARM=1` (or `[lsp] prewarm = true` in `.smgrep.toml`) to warm native servers in the background when a workspace opens

### Sample `smgrep doctor`, `index`, and `status` Output

> **Upgrading tip:** `smgrep doctor` warns if multiple distinct `smgrep` binaries exist across `PATH`, `~/.cargo/bin`, and `~/.local/bin`, or if a background daemon has a mismatched version or `binary_fingerprint`. Updated CLI/MCP clients automatically replace stale background daemons on startup (while `daemon status` and `doctor` use `discover_healthy_readonly` so probes never delete host `daemon.json`); remove duplicate binaries if warned and restart your MCP client after upgrading.

```bash
$ smgrep doctor
smgrep doctor v2.0.0
  binary:         ~/.cargo/bin/smgrep
  os/arch:        linux/x86_64
  default model:  embeddinggemma-2-q8-768
  llama-server:   ok (~/.cache/smgrep/bin/llama-server) [--pooling mean: ok, -fa on: ok, -mm: ok]
  daemon:         stopped (auto-start enabled)
  models (~/.cache/smgrep):
    embeddinggemma-2-q8-768:     present (sha256 ok) (tokenizer.json: present (sha256 ok))
    embeddinggemma-2-mmproj:     cached (sha256 ok, opt-in [visual]/[audio])
    pdftoppm (PDF visual):       ok (/usr/bin/pdftoppm)
    ffmpeg (audio opt-in):       ok (/usr/bin/ffmpeg)
  lsp servers:
    ts       ~/.local/bin/typescript-language-server
    rust     ~/.cargo/bin/rust-analyzer
    python   ~/.local/bin/basedpyright-langserver
    go       missing
    c/cpp    missing
    java     missing
    csharp   missing
  workspace:      stacks=[rust] .smgrepignore=true .smgrep.toml=false trusted=true

$ smgrep index --force
indexed 54 files (490 chunks added, 54 total files, 490 total chunks, 768d embeddinggemma-2-q8-768) in 11.64s

$ smgrep status
ready | model=embeddinggemma-2-q8-768 (768d) | files=54 | chunks=490 | index=5.9MB
```

## 8. Models & Licenses

| Component                        | Model / Crate                                   | Footprint                           | Official Source                                                                                                                                                   | License        |
| :------------------------------- | :---------------------------------------------- | :---------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------- |
| **Default Embedder (GPU & CPU)** | `EmbeddingGemma 2` (`Q8_0`, 768d / 512d / 256d) | GGUF (~296 MB), `+566 MiB` VRAM     | [unsloth/embeddinggemma-2-GGUF](https://huggingface.co/unsloth/embeddinggemma-2-GGUF) / [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) | **Apache-2.0** |
| **Opt-In Multimodal Projector**  | `EmbeddingGemma 2 mmproj` (`BF16`)              | GGUF (~937 MB), unloaded post-index | [unsloth/embeddinggemma-2-GGUF](https://huggingface.co/unsloth/embeddinggemma-2-GGUF)                                                                             | **Apache-2.0** |
| **SMGrep Code**                  | All Rust workspace crates                       | Source & binaries                   | [LICENSE](../LICENSE) · [NOTICE](../NOTICE)                                                                                                                       | **Apache-2.0** |
