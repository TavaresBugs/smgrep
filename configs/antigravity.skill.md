---
name: smgrep
description: Local-first semantic code search, AST reading, safe editing, direct LSP checks, and Git context via smgrep execute (smg.*).
---
# SMGrep Workflow

Always use the single MCP `execute` tool (`smg.*`) as your primary code interface — pick the right entry point instead of following a rigid sequence:

1. **Do NOT fall back to native IDE file/search tools when `smg.*` covers it:** never use `read_file`/`view_file` or shell `rg`/`grep`/`find` to explore or inspect code; pass `{ root: "/other/repo" }` on any `smg.*` call for allowlisted sibling repos.
2. **Lead with semantic intent (`smg.search`):** for bugs, symptoms, error traces, or PT/EN behavior questions, craft focused semantic queries in `smg.search` (combine 2–3 angles in `Promise.all` and scope via `path`; 1-shot hybrid search needs no `rerank: true`). Use `smg.repoMap()` for unfamiliar subsystems, `smg.regex` for exact literals/codes, and `smg.files` for paths.
3. **Composite 1-turn recipes in QuickJS (`Promise.all`, 8 KB cap):**
   - *Discover + read in 1 turn:* `const hits = await smg.search("..."); const out = await smg.outline(hits[0].path); const sym = await smg.readSymbol(hits[0].path, hits[0].symbol); return { hits, out, sym };`
   - *Visual/PDF/Audio hits (`[page N, visual]`, `[visual WxH]`, or `[MM:SS-MM:SS, audio]`):* **never** call `smg.read` or `smg.outline` on image/PDF/audio hits; open/inspect/play the reported file path (and page number for PDFs or timestamp range for audio) directly.
   - *Edit + validate in 1 turn:* `const edit = await smg.edit(p, sym, body); const diag = await smg.diag(p); return { edit, diag };`
   - Never dump whole files: use `smg.outline(p)` + `smg.readSymbol(p, sym)` or bounded `smg.read(p, start, end)` (both capped at 150 lines).
4. **Cross-file LSP & verification:** use direct native LSP (`smg.refs`, `smg.def`, `smg.hover`, `smg.rename`, `smg.diag` — zero Python wrapper across TS/JS, Rust, Python, Go, C/C++, Java, C#, or `.smgrep.toml` `[lsp.*]`), and `smg.verify({ filter })` to run `.smgrep.toml` checks selectively. Use `smg.diff()` / `smg.recent()` for secret-redacted Git context.
