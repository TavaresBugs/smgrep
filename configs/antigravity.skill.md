---
name: smgrep
description: Find and understand code by meaning in this repository with smgrep (`search`, `grep`, and Code Mode `execute` / `smg.*`). Use `search` BEFORE grep or opening whole files when you need to locate behavior without exact identifiers, `grep` for exact literals/regex respecting `.smgrepignore`, and `execute` for AST symbol reads (`outline`/`readSymbol`), LSP navigation/diagnostics, safe edits, verification, and Git context.
---
# SMGrep: declarative `search` / `grep` + Code Mode `execute`

SMGrep exposes **3 MCP tools** whose results auto-render as compact Markdown (`24 KB` default cap, or `SMGREP_MAX_OUTPUT_BYTES`):
- **`search`**: declarative semantic + BM25 search (zero JS wrapper; call multiple in parallel). Pass `content: true` or `lookup: true` for line-numbered code, or `mode: "lex"` for instant BM25.
- **`grep`**: declarative filtered literal/regex search (`grep-searcher` honoring `.gitignore`, `.smgrepignore`, and noise guards; supports `fixed: true`, `word: true`, `caseInsensitive: true`, `filesOnly: true`, `glob`, `path`).
- **`execute`**: QuickJS Code Mode (plain JS, no TypeScript syntax) exposing all `smg.*` primitives below for multi-step `outline` + `readSymbol`, LSP, edits, Git, and verification.

## Pick the right tool by what you need

| You have / need | Use |
| --- | --- |
| A behavior, symptom or idea, but no name | `search({ query })` *(or `smg.search` in `execute`)* |
| Locate a symbol/concept + read numbered code in 1 call (works unindexed) | `search({ query, lookup: true })` *(or `smg.lookup`)* |
| An exact identifier, literal, error code or config key | `grep({ pattern, fixed })` *(or `smg.regex`)* |
| A file name or path pattern | `smg.files(glob)` |
| An unfamiliar repository or folder | `smg.repoMap({ scope })` |
| A file's structure, or one symbol's body | `smg.outline(path)`, then `smg.readSymbol(path, name)` |
| A known line range (`1-based`, up to 150 lines) | `smg.read(path, start, end)` |
| Callers, definition or type docs of a symbol (LSP) | `smg.refs` / `smg.def` / `smg.hover(path, symbol)` |
| Compiler or type diagnostics (LSP) | `smg.diag(paths)` |
| Edit a symbol body, a text slice, or rename across files | `smg.edit` / `smg.patch` / `smg.rename` |
| Run project tests or checks (`.smgrep.toml`) | `smg.verify({ filter })` |
| Working tree changes or recent commits | `smg.diff()` / `smg.recent()` |
| Index readiness, active model or stale-file count | `smg.status()` |

Start with `search` whenever the request describes what code does. If you are about to guess identifier names for a grep, search by meaning instead.

**Search is not exhaustive.** It returns the best few places. For "every place that...", renames, audits, or before saying something does not exist, confirm with `grep` (`smg.regex`) or `smg.refs`.

**Only `smg.search` / `mode: "sem"|"lex"` require an index.** Declarative `search` automatically falls back to declaration/keyword lookup when unindexed (`hybrid` mode), and `grep`, `smg.lookup`, `smg.regex`, `smg.files`, `smg.repoMap`, `smg.outline`, `smg.read`, `smg.readSymbol`, `smg.lsp.*`, `smg.diff`, `smg.recent`, and `smg.verify` all work without indexing.

## How to write a query

Say what the code does, as you would ask a teammate. One idea per query, roughly 4 to 15 words.

| Weak | Better |
| --- | --- |
| `"auth"` | `"where is the bearer token checked on incoming requests"` |
| `"retry config error"` | `"retry with backoff when a request fails"` |
| a pasted stack trace | `"opening the index fails after switching embedding model"` |
| `"MAX_OUTPUT_LINES_PER_STEP"` | `smg.regex("MAX_OUTPUT_LINES_PER_STEP")` |

- Prefer words the code is likely to use. With the default CPU model, write queries in English; the GPU preset also handles Portuguese well.
- Unsure of the wording? Send 2 or 3 angles in `Promise.all`: what it does, what the user sees, what triggers it.
- Narrow with `path: "src/auth/"`, or exclude with `path: "!docs/"`.
- Optional `smg.search` flags: `strict: true` drops low-rank tail hits (keeping at least 1); `snippetTerms: ["term"]` centers snippets around extra keywords; `content: true` returns full line-numbered chunk text (no duplicate snippet).
- Tests, Markdown and data files rank lower. Put `"test"` in the query to find tests; pass `path: "docs/"` to find docs.

## Read and edit correctly

- **`% match` is relative to one query**, not a confidence score: a query with no real answer still has a top hit. Read the code before concluding.
- **Field names differ:** `smg.search` hits expose `h.symbol` (optional—missing on plain text chunks); `smg.outline` items expose `s.name`.
- **Return shapes differ:** `read`, `hover`, `repoMap`, and `verify` return formatted strings; `readSymbol` returns `{ content }` (lines already numbered); `search`/`regex`/`outline`/`diag` return arrays.
- **Defaults & caps:** `read` / `readSymbol` cap at 150 lines; `lookup` defaults to `4` hits (120 lines/symbol); `regex` defaults to 20 matches (escape `(`, `.`, `[`); `files` defaults to 60; `search` returns 1 hit per file (`2` if `limit > 8`, override via `perFile`).
- **Large multi-file audits:** locate candidates with `search` (`lookup: true` or `content: true`) / `grep`, get exact symbol ranges via `execute` (`smg.outline`), and then read only those targeted line ranges with `smg.readSymbol` / `smg.read` (or parallel host `read_file(startLine, endLine)` for >150-line ranges). Avoid dumping entire 800-line files blindly unless small.
- **`edit` vs `patch`:** use `smg.edit(path, symbol, newBody)` for functions/types (pass `{ startLine }` when homonyms exist); use `smg.patch(path, oldText, newText)` for TOML/JSON/Markdown or small literal edits.

## Recipes

Output is capped at 24 KB and truncated from the end, so return the short list first.

Locate and read full line-numbered code in one clean call:

```js
return await smg.lookup("where do we reject paths outside the workspace", { limit: 4 });
```

Find, then read the best text hit in one call:

```js
const hits = await smg.search("where do we reject paths outside the workspace", { limit: 5 });
const best = hits.find(h => !/^(visual|audio):/.test(h.kind ?? ""));
return {
  candidates: hits.map(h => `${h.path}:${h.start}-${h.end} ${h.symbol ?? ""}`),
  best: best ? await smg.read(best.path, best.start, best.end) : "no text hit: rephrase or use smg.regex",
};
```

Several angles at once, then check callers if a symbol hit was found:

```js
const angles = ["retry with backoff when a request fails", "what happens after an HTTP 429 response"];
const hits = (await Promise.all(angles.map(q => smg.search(q, { limit: 4, snippetLines: 0 })))).flat();
const target = hits.find(h => h.symbol);
return {
  candidates: [...new Set(hits.map(h => `${h.path}:${h.start}-${h.end} ${h.symbol ?? ""}`))],
  refs: target ? await smg.refs(target.path, target.symbol) : "no symbol on hit: inspect with smg.outline",
};
```

Edit and typecheck in one call:

```js
const edit = await smg.edit(path, symbol, newBody);
return { edit, diag: await smg.diag(path) };
```

## When it fails

- **"not yet indexed":** no `smg.*` call builds the semantic index. Run `smgrep index` in a shell (or ask the user) and use `smg.lookup`, `smg.regex`, `smg.repoMap`, `smg.outline`, `smg.read`, `smg.readSymbol`, and `smg.lsp.*` meanwhile.
- **"Model mismatch":** the existing index used a different embedder (`smg.status()` shows it); run `smgrep index --switch-model`.
- **Stale results:** `smg.status()` reports `staleFiles` if files changed offline and triggers background incremental catch-up automatically; `smgrep index` also reuses the workspace's existing model automatically unless `--switch-model` is passed.
- **`refs`, `def` or `diag` fail:** the language server is missing (`smgrep doctor`) or blocked by workspace trust (`smgrep trust`). Fall back to `smg.regex`.
- **Visual/PDF/audio hits (`kind: "visual:*" | "audio:clip"`):** never call `read` or `outline`; open the reported file at the reported page or timestamp.
- **`[truncated: ...]`:** lower `limit`, set `snippetLines: 0`, omit `content: true`, or return fewer fields.
- **Multi-repo:** pass `root: "/other/repo"` on `search`/`grep`/`execute` (or `{ root: "/other/repo" }` inside `smg.*`) for allowlisted repositories. See `references/workflows.md` for advanced troubleshooting.

## Safety

`smg.verify()` runs the shell commands listed in `.smgrep.toml` (or auto-detected repo checks). In an untrusted repository (`smgrep trust`), `verify`, custom `[lsp.*]` servers, and repo-local `node_modules/.bin` LSP binaries are blocked—ask the user to review `.smgrep.toml` and run `smgrep trust` instead of working around it. Writes to `.smgrep.toml`, `.smgrepignore`, `node_modules/`, `.venv/`, `venv/`, `.git/`, `.smgrep/`, and secret `.env*` files are blocked. The server can also run with `--read-only` (blocks `edit`, `patch`, `rename`) or `--no-verify` (blocks `verify`): if a call is refused for that reason, say so instead of working around it.
