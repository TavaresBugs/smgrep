# SMGrep Workflows & Troubleshooting Reference

Detailed recipes and edge cases for `execute` (`smg.*`). Keep `SKILL.md` for routing; consult this file when an edit, verification, media hit, or output budget needs extra care.

## 1. Editing Safely (`smg.edit` AST & literal patch + `smg.rename`)

- **AST symbol mode `smg.edit(path, symbol, newBody, opts?)`:** uses Tree-sitter AST boundaries (13 languages incl. Kotlin) and validates `syntaxErrorsDelta` automatically.
  - If a file defines homonymous symbols (e.g., multiple `new` or `fmt` methods in `impl` blocks), `smg.edit` reports candidate lines; inspect via `smg.outline(path)` and pass `{ startLine }`.
- **Literal patch mode `smg.edit(path, { oldText, newText, replaceAll? }, opts?)`:** use for formats without symbol bodies (`TOML`, `JSON`, `YAML`, `SQL`, `Markdown`) or isolated line edits.
  - `oldText` cannot be empty; if it matches 0 times, `smg.edit` returns `Closest line N: ...`; inspect that range with `smg.read(path, start, end)`.
  - Pass `replaceAll: true` only when every occurrence should change.
- **Cross-file `smg.rename(path, symbol, newName, { line? })`:** uses the language server (`WorkspaceEdit`) in two phases (verifies pre-LSP file hashes and validates every target in memory before committing, rolling back already-written files in reverse order if any write fails) and triggers incremental reindexing. Pass `{ line }` when renaming a local variable/parameter that appears on multiple lines or to disambiguate homonyms. Unlike `smg.edit`, `rename` does not run a syntax/type check on its own—always follow with `smg.diag(ren.edits.map(e => e.path))`, and run `grep({ pattern: oldName })` to inspect comments, docstrings, string literals, config keys, or cross-language bindings (e.g., JNI/FFI/RPC) that language servers intentionally leave untouched.
- **Blocked paths:** writes to `.smgrep.toml`, `.smgrepignore`, `.git/`, `.smgrep/`, `node_modules/`, `.venv/`, `venv/`, and secret files (`.env*`, SSH keys `id_rsa`/`id_ed25519`/`id_ecdsa`/`id_dsa`, and `.pem`/`.key`/`.p12`/`.pfx`/`.jks`/`.keystore`/`.kdbx`; `.env.example` / `.env.sample` / `.env.template` remain readable/writable) are unconditionally rejected.

## 2. Verification & Workspace Trust (`smgrep trust`)

- Run tests via CLI (`smgrep verify --filter tsc` or native shell `cargo test` / `npm test`) so full check output stays visible without inflating MCP schemas.
- `smgrep trust` governs custom `[lsp.*]` servers, `.smgrep.toml` `[verify].commands`, and repo-local `node_modules/.bin` binaries; any modification to `.smgrep.toml` invalidates trust in `~/.cache/smgrep/trusted.json` until re-approved.
- If MCP runs with `--read-only`, report the restriction directly to the user rather than attempting workarounds.

## 3. Working Without an Index or After Idle Gaps

- **No index yet (`Workspace not yet indexed`):**
  - Explore structure with `smg.repoMap({ maxTokens: 1500, maxSigs: 8 })` and `grep({ glob: "*.kt" })` (omit `pattern` to list filtered files).
  - Find exact identifiers with `grep({ pattern, context: 2 })`.
  - Inspect definitions/callers with `smg.outline(paths)`, `smg.read(p, sym)`, `smg.def` (+hover), and `smg.refs`.
- **Model mismatch (`Model mismatch during search`):**
  - `smg.status()` reports the index's `model` and `dims`. If the user switched models (e.g., to or from `embeddinggemma-2-q8-768`) or changed Matryoshka dims, ask them to run `smgrep index --switch-model`.
- **10-minute watcher unload & binary upgrades:** `smg.status()` reports `staleFiles` if files changed offline and triggers background catch-up automatically; `smgrep index` reuses the existing model automatically. After upgrading the `smgrep` binary, the next client call detects the updated `binary_fingerprint` and cleanly replaces any older background daemon; `smg.def` (with `{ hover: true }`) also retries cold LSP startup (`-32801` / `-32802`) automatically. Opt in to background native LSP startup via `[lsp] prewarm = true` in `.smgrep.toml` or `SMGREP_LSP_PREWARM=1`.

## 4. Media Hits (`[visual]` & `[audio]`)

- Hits with `kind: "visual:pdf_page"`, `"visual:image"`, or `"audio:clip"` represent rendered images, PDF pages, or audio windows.
- `smg.read` and `smg.outline` block binary/media files; open or play the reported file path directly at the page (`start`) or `MM:SS-MM:SS` window.

## 5. Multi-Repo & Output Budget (`24 KB`)

- Secondary repositories require explicit `--allow-root` (or `SMGREP_ALLOWED_ROOTS`) at MCP startup; pass `root: "/abs/path"` on `search`/`grep`/`execute` (or `{ root: "/abs/path" }` on individual `smg.*` calls).
- Truncation cuts from the **end** of the rendered output (`24 KB` default, overridable via `SMGREP_MAX_OUTPUT_BYTES`). When using `--toolset cli`, flagless `search` accepts up to 4 English different-angle descriptions of the same target (per `SKILL.md` / `cli-hybrid.md`) and returns the same brief output as `smgrep "..."` (bounded by `SMGREP_MAX_OUTPUT_BYTES`; `--path` and `--root` stay on brief), while `regex` and mode-flagged `search` (`-o`, `-c`, `-m`/`--limit`, `--mode`/`--hybrid`/`--sem`/`--lex`, `--snippet`, `--per-file`, `--inline-max`/`--no-inline`, `--lookup`, `--strict`) use the legacy `<=150L` cascade-inline / list mode, and `symbol path:sym1,sym2` fetches complete AST symbol bodies (no 150-line cap; byte-bounded by `SMGREP_MAX_OUTPUT_BYTES`) across files; read remaining larger spans via host `read_file`. (On legacy 3-tool `--toolset hybrid` servers without `cli`, use `smg.read` selectively for short line ranges `<=150L` or complete named symbols.)
