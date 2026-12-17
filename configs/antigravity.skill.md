---
name: smgrep
description: Find and understand code by meaning in this repository with smgrep (`search`, `grep`, and Code Mode `execute` / `smg.*`). Use `search` BEFORE grep or opening whole files when you need to locate behavior without exact identifiers, `grep` for exact literals/regex/file-listing respecting `.smgrepignore`, and `execute` for AST outlines/symbol reads (`outline`/`read`), LSP navigation/diagnostics, and safe edits.
---
# SMGrep: declarative `search` / `grep` + 9-method `execute`

SMGrep exposes **3 MCP tools** whose results auto-render as compact Markdown (`24 KB` default cap, or `SMGREP_MAX_OUTPUT_BYTES`):
- **`search`**: declarative semantic + BM25 search (zero JS wrapper; call multiple in parallel). Pass `content: true` or centered `lookup: true` for numbered code, or `mode: "lex"` for instant BM25.
- **`grep`**: declarative filtered literal/regex search honoring `.gitignore`, `.smgrepignore`, and noise guards (`context`, `fixed: true`, `word: true`, `caseInsensitive: true`, `filesOnly: true`, `glob`, `path`). Omit `pattern` to list filtered workspace files.
- **`execute`**: QuickJS Code Mode (plain JS, no TS syntax; accepts top-level `root`) exposing **9 boosted `smg.*` primitives** for AST (`repoMap`, batch `outline`, smart `read`), LSP (`refs`, `def`+hover, `diag`, `rename`), unified `edit`, and `status`.

## Pick the right tool by what you need

| You have / need | Use |
| --- | --- |
| A behavior, symptom or idea, but no name | `search({ query })` |
| Locate a symbol/concept + read numbered code in 1 call (works unindexed) | `search({ query, lookup: true })` |
| An exact identifier, literal, error code or config key (with optional `context`) | `grep({ pattern, fixed, context })` |
| A filtered file list by `glob` or `path` | `grep({ glob, path })` *(omit `pattern`)* |
| An unfamiliar repository or folder | `smg.repoMap({ scope })` |
| Structure of one or multiple files (13 langs incl. Kotlin & Markdown) | `smg.outline(path \| paths[])` |
| Small file (`1..150`), line slice, or AST symbol body | `smg.read(path, start \| "symbolName", end?)` |
| Callers (`refs`) or definition + type/doc hover (`def`) | `smg.refs` / `smg.def(path, symbol)` |
| Compiler or type diagnostics (LSP, up to 25 files) | `smg.diag(paths)` |
| Rename a symbol safely across workspace (LSP) | `smg.rename(path, symbol, newName, { line? })` |
| Replace a symbol AST body or patch literal text | `smg.edit(path, sym, body)` / `smg.edit(path, { oldText, newText })` |
| Index readiness, active model or stale-file count | `smg.status()` |

## When to start with `search` vs. `grep`

Start with `search` when:
- the request describes behavior, intent or a symptom ("where / how is X handled") and gives **no identifier**;
- the repository is unfamiliar, nested, or has more than ~30 source files;
- you are about to guess identifier names for a grep.

Go straight to `grep` / `read` when the request already names the identifiers, literals, error codes or file paths: `search` adds nothing there. A good rhythm for open-ended tasks is one or two `search` calls to orient (in parallel, different angles), then `grep` / `smg.refs` to confirm the exhaustive list.

**Search is not exhaustive.** It returns the best few places. For "every place that...", renames, audits, or before saying something does not exist, confirm with `grep` or `smg.refs`.

**Only `search({ mode: "sem" | "lex" })` require an index.** Declarative `search` (`hybrid` mode) automatically falls back to declaration/keyword lookup when unindexed, and `grep`, `smg.repoMap`, `smg.outline`, `smg.read`, `smg.status`, `smg.refs`, `smg.def`, `smg.diag`, `smg.rename`, and `smg.edit` all work without indexing.

## How to write a query

Say what the code does, as you would ask a teammate. One idea per query, roughly 4 to 15 words.

| Weak | Better |
| --- | --- |
| `"auth"` | `"where is the bearer token checked on incoming requests"` |
| `"retry config error"` | `"retry with backoff when a request fails"` |
| a pasted stack trace | `"opening the index fails after switching embedding model"` |
| `"MAX_OUTPUT_LINES_PER_STEP"` | `grep({ pattern: "MAX_OUTPUT_LINES_PER_STEP", fixed: true })` |

- Prefer words the code is likely to use. With the default CPU model, write queries in English; the GPU preset also handles Portuguese well.
- Unsure of the wording? Call `search` in parallel with 2 or 3 angles: what it does, what the user sees, what triggers it.
- Narrow with `path: "src/auth/"`, or exclude with `path: "!docs/"`.
- Optional `search` flags: `strict: true` drops low-rank tail hits (keeping at least 1); `content: true` returns full line-numbered chunks; `lookup: true` centers on exact declaration/match lines even inside huge classes.
- Tests, Markdown and data files rank lower. Put `"test"` in the query to find tests; pass `path: "docs/"` to find docs.

## Read and edit correctly

- **`% match` is relative to one query**, not a confidence score: a query with no real answer still has a top hit. Read the code before concluding.
- **Field names & return shapes:** `search` hits expose `h.symbol` (optional); `outline` items expose `s.name`. `smg.read(p)` (`1..150`), `smg.read(p, start, end?)`, and `smg.repoMap` return formatted Markdown strings; `smg.read(p, "sym")` returns `{ content }` (lines already numbered); `smg.outline`/`smg.diag` accept `string | string[]`.
- **Defaults & caps:** `smg.read` caps at 150 lines (`smg.read(p)` reads `1..150`, `smg.read(p, 50)` reads `50..199`); `search` defaults to `8` hits (`4` when `lookup: true`); `grep` defaults to `20` matches (or `60` files when `pattern` omitted).
- **Languages with no LSP available (Kotlin, Swift, or a built-in server that is not installed; check `smgrep doctor`):** `smg.refs` / `smg.def` return a "No native LSP adapter" error. Configure one in `.smgrep.toml` (`[lsp.kotlin]`, needs `smgrep trust`) or fall back to text search. Do not fire one `grep` per name: combine names in a single regex (`grep({ pattern: "NameA|NameB|NameC", glob: "*.kt", context: 1 })`), then bound each hit with a batch `smg.outline([...])` and read only those symbols.
- **Native `read_file` is fine** for ranges beyond `smg.read`'s 150-line cap, once `smg.outline` has given you exact line bounds.
- **Git-aware context (CLI, not `smg.*`):** `smgrep diff` and `smgrep recent` show what changed; `smgrep verify` runs the configured checks.
- **Large multi-file audits:** locate candidates with `search` / `grep`, run batch `smg.outline(["a.rs", "b.kt"])` to get exact symbol line bounds, and then read only those targeted slices with `smg.read(p, sym)` (or parallel host `read_file(startLine, endLine)` for >150-line ranges). Avoid dumping entire 800-line files blindly unless small.
- **Unified `smg.edit`:** use `smg.edit(path, symbol, newBody, { startLine? })` for AST symbols; use `smg.edit(path, { oldText, newText, replaceAll? })` for TOML/JSON/Markdown or small literal edits (both validate `syntaxErrorsDelta` and reindex immediately).
- **Workspace `smg.rename`:** validates pre-LSP hashes and all targets before committing with rollback on failure (`{ line }` also works for local variables/parameters or homonyms), then run `smg.diag(editedPaths)` to typecheck. Language servers skip comments, strings, docs, config keys, and cross-language bindings (JNI/FFI/RPC)—check those with `grep`.

## Recipes

Locate and read full line-numbered code in one declarative call:

```json
{ "query": "where do we reject paths outside the workspace", "lookup": true, "limit": 4 }
```

Inspect multiple discovered files' structure in one `execute` call:

```js
return await smg.outline(["src/auth.rs", "src/Policy.kt"]);
```

Smart symbol/file read + LSP definition with inferred hover type/docs:

```js
const [symBody, defInfo] = await Promise.all([
  smg.read("src/auth.rs", "verify_token"),
  smg.def("src/caller.rs", "verify_token"),
]);
return { symBody, defInfo };
```

Edit (AST or literal) and typecheck in one call:

```js
const edit = await smg.edit(path, symbol, newBody);
return { edit, diag: await smg.diag(path) };
```

Rename across workspace and typecheck every touched file in one call:

```js
const ren = await smg.rename(path, oldSym, newSym);
return { ren, diag: await smg.diag(ren.edits.map(e => e.path)) };
```

## When it fails

- **"not yet indexed":** no MCP call builds the semantic index. Run `smgrep index` in a shell (or ask the user) and use `search({ lookup: true })`, `grep`, `smg.repoMap`, `smg.outline`, `smg.read`, and `smg.refs`/`smg.def`/`smg.diag` meanwhile.
- **"Model mismatch":** the existing index used a different embedder (`smg.status()` shows it); run `smgrep index --switch-model`.
- **Stale results:** `smg.status()` reports `staleFiles` if files changed offline and triggers background incremental catch-up automatically; `smgrep index` reuses the workspace's existing model unless `--switch-model` is passed.
- **`refs`, `def` or `diag` fail:** the language server is missing (`smgrep doctor`) or blocked by workspace trust (`smgrep trust`). Fall back to `grep`.
- **Visual/PDF/audio hits (`kind: "visual:*" | "audio:clip"`):** never call `smg.read` or `smg.outline`; open the reported file at the reported page or timestamp.
- **`[truncated: ...]`:** lower `limit`, omit `content: true`, or read smaller symbol ranges.
- **Multi-repo:** pass `root: "/other/repo"` on `search`/`grep`/`execute` (or `{ root: "/other/repo" }` inside `smg.*`) for allowlisted repositories. See `references/workflows.md` for advanced details.

## Safety

Writes to `.smgrep.toml`, `.smgrepignore`, `node_modules/`, `.venv/`, `venv/`, `.git/`, `.smgrep/`, and secret `.env*` files are blocked. Custom `[lsp.*]` servers and repo-local `node_modules/.bin` LSP binaries require `smgrep trust`. The server can run with `--read-only` (blocks `edit` and `rename`) or `--no-verify`: if a call is refused for that reason, say so instead of working around it.
