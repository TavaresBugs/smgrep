# How to Use & Adapt SMGrep to Any Repository

SMGrep works out-of-the-box with zero configuration, and adapts to any codebase via two optional files at the repository root: **`.smgrepignore`** and **`.smgrep.toml`**.

## 1. Quick Start (Any Repository)

```bash
# 1. Inspect environment, GPU/ONNX, and detected native LSP servers
smgrep doctor
smgrep doctor --json

# 2. Detect stack + non-code asset floods and generate .smgrepignore & .smgrep.toml
smgrep init

# 3. Build semantic + BM25 index (respecting built-in noise guard + .smgrepignore)
smgrep index

# 4. Get a 1,500-token AST architectural map ranked by import centrality
smgrep repo-map
```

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

## 4. MCP Code Mode Setup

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
