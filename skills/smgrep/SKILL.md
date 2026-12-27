---
name: smgrep
description: Find and read code by meaning in this repository. Use before grep or opening whole files when locating where something is done, how a flow works, or where a bug may come from.
---

# smgrep

## Start here

Write queries in English. If the user asks in another language, translate the intent to English while keeping code identifiers and literal strings unchanged:

    smgrep "retry failed HTTP requests"

It prints code for up to 5 results and lists more candidates.

- Ranking is a guess. If the code shown only calls or mentions what you need, open the candidate that does it.
- If something is cut or missing, read just that part with `symbol` or by its line range. If the output has "# Other functions in shown files", pick from there.
- Do not reread code already printed.

## Other commands

Run through the `cli` tool (shell: `smgrep cli "..."`). Chain up to 8 with `&&`.

| Need                                                 | Command                                     |
| ---------------------------------------------------- | ------------------------------------------- |
| Only file paths, by meaning                          | `search -o "concept"`                       |
| Search by meaning (no shell)                         | `search "concept" ["part 2"]`               |
| Exact text, strings, config keys                     | `regex "A\|B" [paths]` (shell: `smgrep -r`) |
| File structure without bodies                        | `outline path1 path2`                       |
| Read whole functions (no 150-line cap; byte-bounded) | `symbol path fn1 fn2`                       |

Flagless `cli` `search` uses the same brief output as `smgrep "..."` (code of top files + more candidates + `# Other functions`, bounded by `SMGREP_MAX_OUTPUT_BYTES`; `--path` and `--root` stay on brief). Passing `-o`, `-c`, `-m`/`--limit`, `--mode`/`--hybrid`/`--sem`/`--lex`, `--snippet`, `--per-file`, `--inline-max`/`--no-inline`, `--lookup`, `--strict`, or `--rerank`/`--rerank-top` switches `cli search` to the legacy locator/150L-inline list.

Known name: use `regex`, not semantic search.

If there is no `cli` tool (default MCP toolset), use the `search` and `grep` tools.

## Code Mode (`execute`)

Use it to chain several steps in one call:

```js
const syms = await smg.outline("src/auth.ts");
const f = syms.find((s) => s.name === "verifyToken");
return {
  code: await smg.read("src/auth.ts", f.start, f.end),
  refs: await smg.refs("src/auth.ts", f.name, { limit: 100 }),
};
```

| Need                                 | Functions                                              |
| ------------------------------------ | ------------------------------------------------------ |
| Structure and reading                | `smg.repoMap`, `smg.outline`, `smg.read`, `smg.status` |
| References, definitions, diagnostics | `smg.refs`, `smg.def`, `smg.diag`                      |
| Changes                              | `smg.rename`, `smg.edit`                               |

Limits (warnings are printed when results are cut):

- `smg.read(path, start, end)` defaults to a 150-line window. `smg.read(path, symbol)` returns the full AST symbol bounded by `SMGREP_MAX_OUTPUT_BYTES` (default 24 KB).
- When reading by name, `startLine` only picks between symbols with the same name. It does not continue a cut one.
- `smg.refs` and `smg.diag` return 25 results by default (`limit: 0` defaults to 50). Pass `{ limit }` when you need more.
- `smg.outline` and `smg.diag` process only the first 25 paths.

## Limits

- One search at a time, never in parallel (the machine heats up).
- Do not reindex unless the index is missing or reports a model mismatch.
