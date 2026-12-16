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

## 4. Native LSP Setup (TypeScript, Rust, Python)

SMGrep runs direct JSON-RPC 2.0 sessions against native language servers (no external wrapper required). Install any of the following on `PATH` and verify with `smgrep doctor`:

- **TypeScript / JavaScript** (`typescript-language-server`, checked in `node_modules/.bin/`, `PATH`, and `~/.local/bin/`):
  ```bash
  npm install -g typescript-language-server typescript
  ```
- **Rust** (`rust-analyzer`, checked in `PATH` and `~/.cargo/bin/`):
  ```bash
  rustup component add rust-analyzer
  ```
- **Python** (`basedpyright-langserver` or `pyright-langserver`, checked on `PATH`):
  ```bash
  uv tool install basedpyright
  # or: npm install -g pyright
  ```

For languages outside TypeScript/Rust/Python, use `SMGREP_LSP_COMMAND=serena` or SMGrep's Tree-sitter AST tools (`outline`, `read-symbol`, `repo-map`).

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
