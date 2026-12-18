---
name: smgrep
description: Opt-in 2-tool SMGrep MCP playbook (cli locator/cascade-inliner + execute LSP/edits) alongside native host read_file and edit_file.
---

# SMGrep (`--toolset cli-hybrid`: `cli` + `execute`)

| Need                   | Command                                           | Why (EDGE)                                                                                                                             |
| :--------------------- | :------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------- |
| Find by meaning        | `cli`: `search`                                   | Warm daemon (~21 ms), cascade-inlines short top hits (`<=150L`) inside MCP `cli` to save read calls                                    |
| Find exact text        | `cli`: `regex` _(shell: `smgrep -r --path ...`)_  | 5–21 ms, 0 AI, AST `[kind sym] (NL)` bounds; MCP `cli` adds `<=150L` cascade + `0`-hit fallback (shell `smgrep -r` emits POSIX 1-line) |
| Bound huge files       | `cli`: `outline`                                  | Gets `[Lstart-end]` bounds before host `read_file` when exploring big files                                                            |
| Safe rename / edit     | `execute`: `smg.rename` / `smg.edit` / `smg.diag` | Atomic LSP/AST + rollback + typecheck                                                                                                  |
| Index / tests / builds | Shell `run_command`                               | `smgrep index`, `doctor`, `trust`, `tsc`, `vitest`, `cargo test`                                                                       |

### Examples

```sh
search "retry failed HTTP requests" --snippet 3 -m 4      # inside MCP cli (or --lookup -m 3)
regex "AuthError|verifyToken" src/auth.ts src/errors.ts -m 25   # MCP cli multi-path (shell: smgrep -r --path P1,P2)
outline src/auth.ts src/errors.ts                         # optional [Lstart-end] map for huge files
```

**Rules:** Use `cli` (`search`, `-r`, `outline`) to locate targets—cascade auto-inline pulls short symbols (`<=150L`) inside the search call itself so you skip extra read round-trips. In unfamiliar monorepos, list subdirs once (`files` or `repo-map`) before guessing path filters (skip `repo-map` only once directories are known). Read any remaining files or large spans directly via host `read_file` (skip duplicate re-reads of code `cli` already printed inline, and do not try `read`/`read-symbol` inside `cli`). Never run `--content -m 20`, and grab `{ line }` via `smgrep -r` before `smg.rename`.
