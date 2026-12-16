---
name: smgrep
description: Local-first semantic code search, AST reading, safe editing, direct LSP checks, and Git context via smgrep execute (smg.*).
---
# SMGrep Workflow

Always prefer the single `execute` tool (`smg.*`) over shell `grep`/`find` or full-file reads:

1. **Discover first**: start broad architecture discovery with `smg.repoMap()`, then use `smg.search` (limit <= 8, short snippets) scoping layers via `path` (`"src/"`, `["packages/", "apps/"]`, or `"!docs/"`); use `smg.regex` for exact literals and `smg.files` for paths.
2. **Skim before reading**: run `smg.outline(path)` then `smg.readSymbol(path, symbol)` (hard cap: 150 lines) or `smg.read(path, start, end)` — never dump whole files.
3. **Batch in QuickJS**: group calls with `Promise.all(...)` in one `execute` script and filter/slice before `return` (8 KB output cap).
4. **Edit natively, verify fast**: use `smg.patch` or Tree-sitter `smg.edit` (pass `{ startLine }` if ambiguous), then run `smg.diag(path)` via direct LSP (`typescript-language-server` / `rust-analyzer` / `pyright`) and `smg.verify()` for `.smgrep.toml` checks.
5. **Cross-file LSP**: invoke `smg.refs`, `smg.def`, `smg.hover`, or `smg.rename` directly via `smgrep` (native LSP, zero Python wrapper in the default path).
6. **Track changes**: use `smg.diff()` / `smg.recent()` for defensive Git context without exposing secrets.
