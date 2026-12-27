---
name: smgrep
description: 1-tool (`--toolset cli`) or 2-tool (`--with-lsp`) SMGrep MCP playbook (`search`, `regex`, `outline`, `symbol`) alongside host `read_file` and `edit_file`.
---

# SMGrep (`--toolset cli` / `--with-lsp`)

| Need                          | Command                                                        | Why                                                                                                                                                                                                                                                                                                         |
| :---------------------------- | :------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Find files by meaning         | `cli`: `search -o "concept"`                                   | Deduplicated paths only                                                                                                                                                                                                                                                                                     |
| Locate code by meaning        | `cli`: `search "concept" ["part 2"]`                           | Same brief output as `smgrep "..."` (byte-capped by `SMGREP_MAX_OUTPUT_BYTES`); mode/shaping flags switch to legacy locator/150L-inline (`-o`, `-c`, `-m`, `--mode`/`--hybrid`/`--sem`/`--lex`, `--snippet`, `--per-file`, `--inline-max`/`--no-inline`, `--lookup`, `--strict`, `--rerank`/`--rerank-top`) |
| Exact text / strings / logs   | `cli`: `regex "A\|B" [paths...] [-o]`                          | `0` embeddings, replaces `rg`, AST bounds + `0`-hit fallback; use for literals, comments, logs, config                                                                                                                                                                                                      |
| Map big files                 | `cli`: `outline path1 path2`                                   | `[Lstart-end]` symbol bounds before host `read_file`                                                                                                                                                                                                                                                        |
| Read complete symbols         | `cli`: `symbol path fn1 fn2` _(multi: `&&` or `a:f1,f2 b:f3`)_ | Complete AST symbol bodies (no 150-line cap; byte-bounded by `SMGREP_MAX_OUTPUT_BYTES`) in 1 call                                                                                                                                                                                                           |
| Exact callers / types / edits | `execute` (LSP: `--with-lsp` / `--toolset cli-hybrid`)         | `smg.refs` / `def` / `diag` / `rename` / `edit` — use instead of `regex` for true refs, types, and refactors                                                                                                                                                                                                |

### Examples

```sh
search -o "auth session validation"
search "retry failed HTTP requests"
regex "AuthError|verifyToken" src/auth.ts src/errors.ts -m 25
outline src/auth.ts src/errors.ts
symbol src/auth.ts verifyToken AuthError
symbol src/auth.ts:verifyToken,AuthError src/errors.ts:formatErr
```
