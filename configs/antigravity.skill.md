---
name: smgrep
description: Use SMGrep for local semantic search, zero-embedding regex search, AST symbol outlines, and bounded complete-symbol reads.
---

# SMGrep

| Need                          | Command                                                      | When / Effect                                                                                                  |
| :---------------------------- | :----------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------- |
| Find files by meaning         | `search -o "concept"`                                        | Deduplicated matching file paths (minimal tokens)                                                              |
| Locate code by meaning        | `search "concept" [--no-inline]`                             | Full symbol (`<=150L`, border-completed) if it fits, else file + lines `[Lstart-end]`                          |
| Exact text / strings / logs   | `regex "A\|B" [paths...] [-o]` _(shell: `smgrep -r`)_        | `0` embeddings, `.smgrepignore`-aware, AST bounds + `0`-hit fallback; use for literals, comments, logs, config |
| Map big files                 | `outline path1 path2`                                        | AST symbols and `[Lstart-end]` ranges without function bodies                                                  |
| Read complete symbols         | `symbol path fn1 fn2` _(multi-file: `&&` or `a:f1,f2 b:f3`)_ | Bounded complete AST symbol bodies (`<=150L` each) in 1 call                                                   |
| Exact callers / types / edits | `execute`: `smg.refs` / `def` / `diag` / `rename` / `edit`   | Native LSP (TS/JS, Rust, Py, Go, C/C++, Java, C#) — use instead of `regex` for real refs, types, and refactors |

### Examples (`cli` / `smgrep cli` batch with `&&`)

```sh
search -o "duplicate execution hash"
search "retry failed HTTP requests" -m 4
regex "AuthError|verifyToken" src/auth.ts src/errors.ts -m 25
outline src/auth.ts src/errors.ts
symbol src/auth.ts verifyToken AuthError
symbol src/auth.ts:verifyToken,AuthError src/errors.ts:formatErr
```

### Shell: `smgrep "<part>" "<another part>"`

Outside `cli`, plain `smgrep` with quoted descriptions (up to 4, one per part of the question, English works best) prints the code of the 5 best files and lists 10 more, so one call often replaces a search plus several reads. Ranking is a guess: if the code shown only calls or mentions what you need, open the listed candidate that does it. If part of the answer is missing, open the functions from `# Other functions in shown files` using the indicated lines. Use `smgrep -r "name"` when you already know the name.

## Rules

- **Use `cli`** (or `smgrep cli` in shell-only hosts) for `search`, `regex`/`-r`, `outline`, `files`, and `symbol` (chains up to `8` subcommands via `&&`; respects `24 KB` default or `SMGREP_MAX_OUTPUT_BYTES`). For unfamiliar repos or after compaction, `smgrep repo-map` is available in the shell. Default 3-tool `--toolset hybrid` also exposes `search`, `grep`, `smg.repoMap`, `smg.outline`, `smg.read`, and `smg.status` in `execute`.
- **Use host `read_file`** for spans `>150` lines (using `[Lstart-end]` bounds from `outline`/`regex`) or trivial 1-file tasks where the exact path is already known. Never duplicate-read symbols already returned inline by cascade or `symbol`, and never run unbounded `--content -m 20`.
- **Use LSP (`execute`) vs `regex`:** prefer `regex` for literal text, strings, comments, config keys, or languages without an LSP server; prefer `execute` (`smg.refs`, `smg.def`, `smg.diag`, `smg.rename`, `smg.edit`, enabled on `--toolset cli-hybrid`, `--with-lsp`, or default `--toolset hybrid`) when you need true callers without homonym false positives, type diagnostics, or atomic cross-file refactors. Pass `{ line }` from `regex`/`outline` before `smg.rename`.
- **Shell terminal:** `smgrep index`, `repo-map`, `doctor`, `trust`, `tsc`, `vitest`, `cargo test`. Protected paths (`.smgrep.toml`, `.smgrepignore`, `node_modules/`, `.git/`, `.smgrep/`, `.env*`) cannot be edited; `smgrep index --switch-model` fixes model mismatches.
