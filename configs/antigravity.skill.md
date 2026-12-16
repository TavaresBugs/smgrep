---
name: smgrep
description: Local-first semantic code search, AST reading, safe editing, LSP checks, and Git context via smgrep execute (smg.*).
---
# SMGrep Workflow

Always prefer the single `execute` tool (`smg.*`) over shell `grep`/`find` or full-file reads:

1. Discover first: use `smg.search` in English / codebase language and scope code layers in monorepos via `path` (`"src/"`, `["packages/", "apps/"]`, or `"!docs/"` to exclude docs); use `smg.regex` for exact literals and `smg.files` for paths.
2. Skim before reading: run `smg.outline(path)` before `smg.read(path, start, end)` — never dump whole files.
3. Batch in QuickJS: group calls with `Promise.all(...)` in one `execute` script and filter/slice before `return` (8 KB output cap).
4. Edit natively, verify fast: use `smg.patch` or Tree-sitter `smg.edit` (pass `{ startLine }` if ambiguous), then run `smg.diag(path)` to validate compilation/types.
5. Use LSP selectively: invoke `smg.refs`, `smg.def`, or `smg.rename` only when cross-file LSP precision is required.
6. Track changes: use `smg.diff()` / `smg.recent()` for defensive Git context without exposing secrets.
