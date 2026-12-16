# How to Use & Adapt SMGrep to Any Repository

SMGrep works out-of-the-box with zero configuration (defaulting to **`nemotron-3.5-embed-q6-1024`** 1-shot hybrid search on CUDA builds, or `mxbai-xsmall` on CPU builds), and adapts to any codebase via two optional files at the repository root: **`.smgrepignore`** and **`.smgrep.toml`**.

## 1. Quick Start (Any Repository)

```bash
# 1. Inspect environment, default model SHA-256 integrity, llama-server flags, and native LSP servers
smgrep doctor
smgrep doctor --json

# 2. Detect stack + non-code asset floods and generate .smgrepignore & .smgrep.toml
smgrep init

# 3. Build 1-shot semantic + BM25 index (respecting built-in noise guard + .smgrepignore)
smgrep index

# 4. Run 1-shot multilingual semantic search (no --rerank needed) or inspect 1,500-token AST map
smgrep "validate workspace path traversal" -m 5
smgrep repo-map
```

### Selecting Embedding Presets

- **Default GPU (`nemotron-3.5-embed-q6-1024`, `--features cuda`):** 1024d MRL GGUF (`OpenMDW-1.1`), bidirectional mean pooling + Flash Attention (`-fa on`). Best multilingual accuracy with zero reranker overhead.
- **Compact GPU (`nemotron-3.5-embed-q6-512`):** pass `smgrep index --model nemotron-3.5-embed-q6-512` for ~37% smaller vector indexes and faster query latency.
- **CPU Fallback (`mxbai-xsmall`):** default on non-CUDA builds (or pass `smgrep index --model mxbai-xsmall`), zero external services required.
- **Legacy GPU (`qwen3-emb-0.6b-gguf`):** preserved for backward compatibility via `smgrep index --model qwen3-emb-0.6b-gguf --switch-model`. If you are upgrading an existing `Qwen3-0.6B` index to the new default `nemotron-3.5-embed-q6-1024`, run `smgrep index --switch-model`.

## 2. Built-in Noise Guard vs. `.smgrepignore`

By default, SMGrep automatically skips framework caches and non-code assets (`.next/`, `.nuxt/`, `.turbo/`, `.vite/`, `node_modules/`, `target/`, `.venv/`, `__pycache__/`, `next-env.d.ts`, `*.min.js`, `*.min.css`, `*.map`, images, fonts, media, databases, lockfiles).

`smgrep init` additionally scans for directories with high asset/fixture volume (for example `apps/web/public/` with thousands of SVG icons or `tests/fixtures/`) and writes a tailored `.smgrepignore`. Edit `.smgrepignore` using standard `.gitignore` syntax to exclude project-specific generated folders or large datasets.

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

- **TypeScript / Next.js Monorepo (e.g., TradeJournal):**
  - Keep `.next/`, `next-env.d.ts`, `public/` icons, and `**/vendor/` in `.smgrepignore`.
  - Set `[verify].commands` to your typecheck + architecture check + test runner (run selectively via `smg.verify({ filter: "tsc" })`).
  - Use `smg.repoMap({ scope: "packages/vela/src", maxTokens: 1200 })` in MCP Code Mode to inspect a single subsystem (`smg.read` and `smg.readSymbol` both cap reads at 150 lines).
- **Rust Workspace:**
  - `rust-analyzer` is used automatically for `smg.refs`, `smg.def`, `smg.hover`, `smg.diag`, and `smg.rename`.
  - Default `[verify].commands`: `["cargo check --workspace", "cargo test --workspace"]`.
- **Python Project:**
  - Install `basedpyright` or `pyright` for direct native LSP, and set `[verify].commands = ["pytest -q"]`.

## 4. Native LSP Setup & Custom `[lsp]` Configuration

SMGrep runs direct JSON-RPC 2.0 sessions against native `--stdio` language servers (zero external wrapper required). Precedence order is strictly **`SMGREP_LSP_COMMAND` env override > `.smgrep.toml` `[lsp.*]` > built-in native server**:

| Language | Extensions | Built-in Server | Recommended Install |
| :--- | :--- | :--- | :--- |
| **TypeScript / JS** | `ts`, `tsx`, `mts`, `cts`, `js`, `jsx`, `mjs`, `cjs` | `typescript-language-server` | `npm install -g typescript-language-server typescript` |
| **Rust** | `rs` | `rust-analyzer` | `rustup component add rust-analyzer` |
| **Python** | `py`, `pyi` | `basedpyright-langserver` / `pyright-langserver` | `uv tool install basedpyright` *(or `npm install -g pyright`)* |
| **Go** | `go` | `gopls` | `go install golang.org/x/tools/gopls@latest` |
| **C / C++** | `c`, `h`, `cc`, `cpp`, `cxx`, `hpp` | `clangd` | `sudo apt install clangd` / `pacman -S clang` |
| **Java** | `java` | `jdtls` | `brew install jdtls` / system package `jdtls` |
| **C#** | `cs` | `csharp-ls` | `dotnet tool install --global csharp-ls` |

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

## 5. MCP Code Mode Setup

Add `smgrep` to your MCP client (`mcp_config.json` / `.claude.json` / `.codex/config.toml`):

```json
{
  "mcpServers": {
    "smgrep": {
      "command": "smgrep",
      "args": ["mcp", "--root", "/path/to/your/repo"]
    }
  }
}
```

## 6. Opt-In Visual Search (Images & PDFs)

Visual indexing is **disabled by default** (`enabled = false`) so code-only repositories pay zero download or indexing overhead. When enabled with `nemotron-3.5-embed-q6-1024`, `smgrep` embeds PNG/JPEG/WEBP images and PDF pages into the same shared `1024d` vector space and unloads `--mmproj` right after indexing so the search daemon remains lightweight in text mode.

Enable `[visual]` in `.smgrep.toml`:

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

- PDF page rasterization requires Poppler (`pdftoppm` in `PATH`); if `pdftoppm` is absent, PDFs are skipped with a warning while code and images still index cleanly.
- If `smgrep init` previously added `*.png` / `*.jpg` / `*.pdf` rules to `.smgrepignore`, remove those lines (or scope `!docs/*.pdf`) so `discover_visual_files` can include the visual assets you want indexed.
- Check `smgrep doctor` for `nemotron-3.5-mmproj` and `pdftoppm` status.
