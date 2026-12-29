---
name: smgrep
description: Reference for the default SMGrep MCP tools, `cli` (search, regex, outline, symbol) and `execute` (references, definitions, diagnostics, rename, edit), next to the host `read_file` and `edit_file`.
---

# SMGrep over MCP (`cli` + `execute`)

The three steps are in [SKILL.md](../SKILL.md): describe the target from several angles in one `search`, check the code, read the whole function with `symbol`. This page has the exact syntax.

| Need                          | Command                                          | Notes                                                                               |
| :---------------------------- | :----------------------------------------------- | :---------------------------------------------------------------------------------- |
| Code by meaning               | `cli`: `search "<angle>" "<angle>" [--path dir]` | Same output as `smgrep "..."` in a terminal                                         |
| Only file paths, by meaning   | `cli`: `search -o "concept"`                     | Any other flag also returns a list of locations instead of code                     |
| Exact text, strings, logs     | `cli`: `regex "A\|B" [paths...] [-o]`            | No index or model. Shows the function around each match                             |
| The functions of big files    | `cli`: `outline path1 path2`                     | Names and line ranges                                                               |
| Whole functions               | `cli`: `symbol path:fn1,fn2 other:fn3`           | Any length, up to the output limit                                                  |
| Real callers, types and edits | `execute`                                        | `smg.refs`, `smg.def`, `smg.diag`, `smg.rename`, `smg.edit`, not `regex`, for these |

`cli` takes up to 8 commands joined by `&&` or new lines.

```sh
search "how does the client decide when to retry a request?" "retries failed requests with increasing delay" --path src/net
regex "AuthError|verifyToken" src/auth.ts src/errors.ts -m 25
symbol src/auth.ts:verifyToken,AuthError src/errors.ts:formatErr && outline src/auth.ts
```
