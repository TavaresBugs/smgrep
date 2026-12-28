---
name: smgrep
description: 1-tool (`--toolset cli`) or 2-tool (`--with-lsp`) SMGrep MCP playbook (`search`, `regex`, `outline`, `symbol`) alongside host `read_file` and `edit_file`.
---

# SMGrep (`--toolset cli` / `--with-lsp`)

| Need                          | Command                                                        | Why                                                                                                                                                                                                                                                                                                                                 |
| :---------------------------- | :------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Find files by meaning         | `cli`: `search -o "concept"`                                   | Deduplicated paths only                                                                                                                                                                                                                                                                                                             |
| Locate code by meaning        | `cli`: `search "<q1>" ["<q2>" "<q3>" "<q4>"]`                  | Same brief output as `smgrep "..."` (byte-capped by `SMGREP_MAX_OUTPUT_BYTES`); see 4-angle rule below; mode/shaping flags switch to legacy locator/150L-inline (`-o`, `-c`, `-m`, `--mode`/`--hybrid`/`--sem`/`--lex`, `--snippet`, `--per-file`, `--inline-max`/`--no-inline`, `--lookup`, `--strict`, `--rerank`/`--rerank-top`) |
| Exact text / strings / logs   | `cli`: `regex "A\|B" [paths...] [-o]`                          | `0` embeddings, replaces `rg`, AST bounds + `0`-hit fallback; use for literals, comments, logs, config                                                                                                                                                                                                                              |
| Map big files                 | `cli`: `outline path1 path2`                                   | `[Lstart-end]` symbol bounds before host `read_file`                                                                                                                                                                                                                                                                                |
| Read complete symbols         | `cli`: `symbol path fn1 fn2` _(multi: `&&` or `a:f1,f2 b:f3`)_ | Complete AST symbol bodies (no 150-line cap; byte-bounded by `SMGREP_MAX_OUTPUT_BYTES`) in 1 call                                                                                                                                                                                                                                   |
| Exact callers / types / edits | `execute` (LSP: `--with-lsp` / `--toolset cli-hybrid`)         | `smg.refs` / `def` / `diag` / `rename` / `edit` — use instead of `regex` for true refs, types, and refactors                                                                                                                                                                                                                        |

### 4-Angle Rule (`search`)

One `search` call, no flags, up to 4 English descriptions of the SAME target, each from a different angle:

1. Question: "how does the client decide when to retry a request?"
2. Behavior (max 20 words): "retries failed requests with increasing delay"
3. Keywords: "retry backoff max attempts"
4. Symptom, only when fixing a bug (max 25 words): "requests keep retrying forever after a 401"

Do not repeat the same sentence with synonyms. Do not invent symbol names; if you know the exact name, use `symbol` or `regex`. Read the result before searching again.

### Examples

```sh
search -o "auth session validation"
search "how does the client decide when to retry a request?" "retries failed requests with increasing delay" "retry backoff max attempts" "requests keep retrying forever after a 401"
regex "AuthError|verifyToken" src/auth.ts src/errors.ts -m 25
outline src/auth.ts src/errors.ts
symbol src/auth.ts verifyToken AuthError
symbol src/auth.ts:verifyToken,AuthError src/errors.ts:formatErr
```
