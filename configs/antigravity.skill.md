---
name: smgrep
description: Hybrid code intelligence with smgrep (`search`, `grep`, `execute`) alongside your host tools (`read_file`/`edit_file`). Use native tools directly when exact file paths are already known (or for `.smgrepignore`-excluded configs/JSON/YAML); use `search` when locating behavior without exact identifiers, `grep` for exact literals/regex/file-listing respecting `.smgrepignore`, and `execute` for batched AST outlines/reads, LSP navigation/diagnostics/rename, and AST edits.
---
# SMGrep: hybrid workflow (`native` + `search` / `grep` + 9-method `execute`)

Use SMGrep together with your native file tools—pick whichever path skips wasted steps. SMGrep exposes **3 MCP tools** auto-rendered as compact Markdown (`24 KB` default cap, or `SMGREP_MAX_OUTPUT_BYTES`):
- **`search`**: declarative semantic + BM25 search (zero JS overhead; call multiple in parallel). Pass `content: true` or centered `lookup: true` for numbered code, or `mode: "lex"` for instant BM25.
- **`grep`**: declarative filtered literal/regex search honoring `.gitignore`, `.smgrepignore`, and noise guards (`context`, `fixed: true`, `word: true`, `caseInsensitive: true`, `filesOnly: true`, `glob`, `path`). Omit `pattern` to list filtered workspace files.
- **`execute`**: QuickJS Code Mode (plain JS, no TS syntax; accepts top-level `root`) exposing **9 boosted `smg.*` primitives** for AST (`repoMap`, batch `outline`, smart `read`), LSP (`refs`, `def`+hover, `diag`, `rename`), unified `edit`, and `status`.

## Pick the right tool by what you need

| You have / need | Best fit |
| --- | --- |
| Exact file path already known (short file, known range, or `.smgrepignore` file) | **Host `read_file` / `edit_file` directly** *(skip MCP)* |
| A behavior, symptom or rule, with no symbol names | `search({ query })` |
| Locate a concept + read numbered code in 1 call (even unindexed) | `search({ query, lookup: true })` |
| An exact identifier, literal, error code or config key (without path) | `grep({ pattern, fixed, context })` |
| A filtered file list by `glob` or `path` | `grep({ glob, path })` *(omit `pattern`)* |
| An unfamiliar repository or folder overview | `execute`: `smg.repoMap({ scope })` |
| Structure of 1 or multiple files (13 langs incl. Kotlin & Markdown) | `execute`: `smg.outline(path \| paths[])` |
| Multiple symbol bodies or slices batched in 1 call (`1..150` lines/call) | `execute`: `smg.read(path, start \| "sym" \| ["sym1", "sym2"], end?)` |
| Callers (`refs`) or definition + type/doc hover (`def`) | `execute`: `smg.refs` / `smg.def(path, symbol)` |
| Compiler or type diagnostics across touched files (LSP, up to 25) | `execute`: `smg.diag(paths)` |
| Rename a symbol safely across workspace (LSP w/ rollback) | `execute`: `smg.rename(path, symbol, newName, { line? })` |
| Replace an AST symbol body or guarded literal patch | `execute`: `smg.edit(path, sym, body)` / `smg.edit(path, { oldText, newText })` |
| Index readiness, active model or stale-file count | `execute`: `smg.status()` |

## Hybrid routing: native vs. `search` vs. `grep` vs. `execute`

Choose the lightest tool that gets an exact answer without guessing:

- **Use host `read_file` / `edit_file` directly** when the target file path is already known for a single-file read or simple local edit, when reading slices larger than 150 lines once you have line bounds, or when reading files excluded by `.smgrepignore` (`*.json`, `*.yaml`, lockfiles). Do not wrap a single known-file read inside `execute`.
- **Start with `search`** when the request describes behavior, intent, or a symptom ("where / how is X handled") and gives **no identifier**, when the repo is > ~30 files/unfamiliar, or whenever you catch yourself guessing names for a grep.
- **Start with `grep`** when the request names exact identifiers, literals, or error codes without telling you the file, or when auditing strings, comments, docs, and FFI/JNI bindings that LSP skips. Call `grep` directly instead of wrapping `smg.regex` in `execute`.
- **Reach for `execute` (`smg.*`)** when batching or semantics pay off: `Promise.all` over multiple `smg.outline` / `smg.read` calls (or `smg.read(p, ["symA", "symB"])`), LSP `refs` / `def` / `diag`, atomic cross-file `smg.rename`, or AST `smg.edit`.
- **Do not duplicate work:** skip `smg.repoMap` if `search({ lookup: true })` already surfaced the core files, and never re-read the same slice via host `read_file` after reading it with `smg.read` (or vice versa).

**Search is not exhaustive.** It returns the top matches. For "every place that...", renames, audits, or before saying something does not exist, confirm with `grep` or `smg.refs`.

**Only `search({ mode: "sem" | "lex" })` require an index.** Declarative `search` (`hybrid` mode) automatically falls back to declaration/keyword lookup when unindexed, and host tools, `grep`, `smg.repoMap`, `smg.outline`, `smg.read`, `smg.status`, `smg.refs`, `smg.def`, `smg.diag`, `smg.rename`, and `smg.edit` all work without indexing.

## How to write a `search` query

Describe what the code does as if asking a teammate—one idea per query, roughly 4 to 15 words.

| Weak | Better |
| --- | --- |
| `"auth"` | `"where is the bearer token checked on incoming requests"` |
| `"retry config error"` | `"retry with backoff when a request fails"` |
| a pasted stack trace | `"opening the index fails after switching embedding model"` |
| `"MAX_OUTPUT_LINES_PER_STEP"` | `grep({ pattern: "MAX_OUTPUT_LINES_PER_STEP", fixed: true })` |

- Prefer words the code likely uses. Write English queries on the default CPU model; the GPU preset also handles Portuguese well.
- Unsure of the wording? Fire 2–3 parallel `search` calls from different angles (what it does, what the user sees, what triggers it).
- Narrow with `path: "src/auth/"`, exclude with `path: "!docs/"`. Optional flags: `strict: true` trims weak tail hits; `content: true` returns full numbered chunks; `lookup: true` centers on declaration/match lines inside large classes.
- Tests, Markdown and data files rank lower; include `"test"` or filter with `path: "docs/"` when targeting them.

## Read and edit accurately

- **`% match` is relative to one query**, not a confidence score: always read the code before concluding.
- **Field names & return shapes:** `search` hits expose `h.symbol` (optional); `outline` items expose `s.name`. `smg.read(p)` (`1..150`), `smg.read(p, start, end?)`, and `smg.repoMap` return formatted Markdown strings; `smg.read(p, "sym")` returns `{ content }` (and `smg.read(p, ["sym1", "sym2"])` renders compact blocks); `smg.outline`/`smg.diag` accept `string | string[]`.
- **Defaults & caps:** `smg.read` caps at 150 lines (`smg.read(p)` reads `1..150`, `smg.read(p, 50)` reads `50..199`); `search` defaults to `8` hits (`4` when `lookup: true`); `grep` defaults to `20` matches (or `60` files when `pattern` omitted).
- **Languages without an active LSP (Kotlin, Swift, or an uninstalled built-in server; check `smgrep doctor`):** `smg.refs` / `smg.def` return `"No native LSP adapter"`. Configure `[lsp.<lang>]` in `.smgrep.toml` (requires `smgrep trust`) or combine exact names into one regex (`grep({ pattern: "NameA|NameB|NameC", glob: "*.kt", context: 1 })`). Even without LSP, batch `smg.outline(["A.kt", "B.kt"])` on large (>200-line) files and read only the needed symbols via `smg.read(p, ["sym1", "sym2"])` (or targeted `read_file(StartLine, EndLine)`) instead of dumping whole `1..500` files.
- **Git-aware context (CLI, not `smg.*`):** `smgrep diff`, `smgrep recent`, and `smgrep verify`.
- **Large multi-file audits:** locate with `search` / `grep`, batch `smg.outline(["a.rs", "b.kt"])` to get exact symbol line bounds, and read only those targeted slices with `smg.read(p, ["sym1", "sym2"])` or parallel host `read_file(StartLine, EndLine)`—never both on the same file.
- **Unified `smg.edit`:** pass `(path, symbol, newBody, { startLine? })` for AST symbols, or `(path, { oldText, newText, replaceAll? })` for guarded literal patches (validates `syntaxErrorsDelta` and reindexes immediately).
- **Workspace `smg.rename`:** checks pre-LSP file hashes and all targets before writing with rollback on failure (`{ line }` also handles locals/params and homonyms), then run `smg.diag(editedPaths)`. Check comments, strings, docs, config keys, and FFI/JNI bindings separately with `grep`.

## Recipes

Locate behavior and read numbered code in one declarative call:

```json
{ "query": "where do we reject paths outside the workspace", "lookup": true, "limit": 4 }
```

Inspect structure of multiple discovered files in one `execute` call:

```js
return await smg.outline(["src/auth.rs", "src/Policy.kt"]);
```

Smart symbol read + LSP definition with inferred hover type/docs:

```js
const [symBody, defInfo] = await Promise.all([
  smg.read("src/auth.rs", "verify_token"),
  smg.def("src/caller.rs", "verify_token"),
]);
return { symBody, defInfo };
```

Rename across workspace and typecheck every touched file in one call:

```js
const ren = await smg.rename(path, oldSym, newSym);
return { ren, diag: await smg.diag(ren.edits.map(e => e.path)) };
```

## When it fails

- **"Access denied: file ignored by workspace rules":** `.smgrepignore` excludes static assets, manifests (`*.json`, `*.yaml`), lockfiles, and fixtures from `smgrep`. Read or edit those files directly with host `read_file` / `edit_file`.
- **"not yet indexed":** no MCP call builds the semantic index. Run `smgrep index` in a shell (or ask the user) and use `search({ lookup: true })`, `grep`, `smg.repoMap`, `smg.outline`, `smg.read`, `smg.refs`/`smg.def`/`smg.diag`, or host `read_file` meanwhile.
- **"Model mismatch":** the index used another embedder (`smg.status()` shows it); run `smgrep index --switch-model`.
- **Stale results:** `smg.status()` reports `staleFiles` and triggers background catch-up automatically; `smgrep index` preserves the workspace's active model.
- **`refs`, `def` or `diag` fail:** missing language server (`smgrep doctor`) or untrusted repo (`smgrep trust`). Fall back to `grep`.
- **Visual/PDF/audio hits (`kind: "visual:*" | "audio:clip"`):** never call `smg.read` or `smg.outline`; open the reported file at the reported page or timestamp.
- **Multi-repo:** pass `root: "/other/repo"` on `search`/`grep`/`execute` (or `{ root: "/other/repo" }` inside `smg.*`) for allowlisted repositories. See `references/workflows.md`.

## Safety

Writes to `.smgrep.toml`, `.smgrepignore`, `node_modules/`, `.venv/`, `venv/`, `.git/`, `.smgrep/`, and `.env*` files are blocked. Custom `[lsp.*]` servers and repo-local `node_modules/.bin` binaries require `smgrep trust`. Servers can run with `--read-only` (blocks `edit` and `rename`) or `--no-verify`: if refused, report it instead of working around it.
