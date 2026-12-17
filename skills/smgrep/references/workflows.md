# SMGrep Workflows & Troubleshooting Reference

Detailed recipes and edge cases for `execute` (`smg.*`). Keep `SKILL.md` for routing; consult this file when an edit, verification, media hit, or output budget needs extra care.

## 1. Editing Safely (`smg.edit` vs `smg.patch` vs `smg.rename`)

- **Prefer `smg.edit(path, symbol, newBody, opts?)` for code symbols:** uses Tree-sitter AST boundaries and validates `syntaxErrorsDelta` automatically.
  - If a file defines homonymous symbols (e.g., multiple `new` or `fmt` methods in `impl` blocks), `smg.edit` reports the candidate lines; inspect via `smg.outline(path)` and pass `{ startLine }`.
  - If the language or file format has no AST symbol support (`TOML`, `JSON`, `YAML`, `SQL`), use `smg.patch`.
- **Using `smg.patch(path, oldText, newText, opts?)`:**
  - `oldText` cannot be empty.
  - If `oldText` matches 0 times, `smg.patch` returns `Closest line N: ...`; inspect that range with `smg.read(path, start, end)`.
  - If `oldText` matches multiple times, include more surrounding context or pass `{ replaceAll: true }` only when every occurrence should change.
- **Cross-file `smg.rename(path, symbol, newName)`:** uses the language server (`WorkspaceEdit`) and preserves the same write protections as `smg.patch`.
- **Blocked paths:** writes to `.smgrep.toml`, `.smgrepignore`, `.git/`, `.smgrep/`, `node_modules/`, `.venv/`, `venv/`, and secret `.env*` files (`.env.example` / `.env.sample` / `.env.template` remain readable/writable) are unconditionally rejected.

## 2. Verification & Workspace Trust (`smgrep trust`, `smg.verify`)

- Always scope verification during iterative edits with `smg.verify({ filter: "tsc" })` or `smg.verify({ filter: "unit" })` so slow full suites do not waste wall-clock budget.
- `smg.verify` never accepts arbitrary `command` strings from QuickJS; it executes only `[verify].commands` from `.smgrep.toml` or stack auto-detection.
- Any modification to `.smgrep.toml` invalidates trust in `~/.cache/smgrep/trusted.json` until the user reviews the file and re-runs `smgrep trust`.
- If MCP runs with `--read-only` or `--no-verify`, report the restriction directly to the user rather than attempting shell or filesystem workarounds.

## 3. Working Without an Index or After Idle Gaps

- **No index yet (`Workspace not yet indexed`):**
  - Explore structure with `smg.repoMap({ maxTokens: 1500, maxSigs: 8 })` and `smg.files()`.
  - Find exact identifiers with `smg.regex(pat, { glob: "*.rs" })`.
  - Inspect definitions/callers with `smg.outline`, `smg.readSymbol`, `smg.def`, and `smg.refs`.
- **Model mismatch (`Model mismatch during search`):**
  - `smg.status()` reports the index's `model` and `dims`. If the user switched between CPU (`mxbai-xsmall`) and GPU (`embeddinggemma-2-q8-768`) or changed Matryoshka dims, ask them to run `smgrep index --switch-model`.
- **10-minute watcher unload:** after 600 s of inactivity (`DEFAULT_WORKSPACE_IDLE_SECS`), the daemon unloads the workspace watcher. Re-run `smgrep index` after large pulls or branch switches.

## 4. Media Hits (`[visual]` & `[audio]`)

- Hits with `kind: "visual:pdf_page"`, `"visual:image"`, or `"audio:clip"` represent rendered images, PDF pages, or audio windows.
- `smg.read` and `smg.outline` block binary/media files; open or play the reported file path directly at the page (`start`) or `MM:SS-MM:SS` window.

## 5. Multi-Repo & Output Budget (`24 KB`)

- Secondary repositories require explicit `--allow-root` (or `SMGREP_ALLOWED_ROOTS`) at MCP startup; pass `root: "/abs/path"` on `search`/`grep`/`execute` (or `{ root: "/abs/path" }` on individual `smg.*` calls).
- Truncation cuts from the **end** of the rendered output (`24 KB` default, overridable via `SMGREP_MAX_OUTPUT_BYTES` — e.g. `9500` on hosts that spill >10 KB responses into temporary files). When combining multiple calls in one `return { ... }`, place compact candidate lists and counts first, and detailed code snippets last. For deep multi-file audits on hosts with native `read_file`, run `search`/`grep` -> `execute` (`smg.outline`) first, and pass those exact discovered function/symbol line bounds to parallel `read_file(startLine, endLine)` instead of reading whole 800-line files blindly.
