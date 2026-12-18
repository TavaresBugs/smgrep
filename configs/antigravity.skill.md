---
name: smgrep
description: Use SMGrep for semantic search, zero-embedding regex search (replacing external rg), AST line-bounding, and atomic LSP edits.
---

# SMGrep

| Need                      | Command                                           | Why (EDGE)                                                                                                                             |
| :------------------------ | :------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------- |
| Find by meaning           | `cli`: `search`                                   | Warm daemon (~21 ms), cascade-inlines short top hits (`<=150L`) inside MCP `cli` so you skip extra reads                               |
| Find exact text / symbols | `cli`: `regex` _(shell: `smgrep -r --path ...`)_  | 5–21 ms, 0 AI, AST `[kind sym] (NL)` bounds; MCP `cli` adds `<=150L` cascade + `0`-hit fallback (shell `smgrep -r` emits POSIX 1-line) |
| Bound large unknown files | `cli`: `outline`                                  | Gets `[Lstart-end]` symbol bounds before host `read_file` on big files                                                                 |
| Rename / edit safely      | `execute`: `smg.rename` / `smg.edit` / `smg.diag` | Atomic LSP/AST + rollback + typecheck (`-50.3%` task payload in Exp. 2)                                                                |

### Examples (`cli` locate + `execute` LSP/edits)

```sh
search "retry failed HTTP requests" --snippet 3 -m 4      # inside MCP cli (or --lookup -m 3)
regex "AuthError|verifyToken" src/auth.ts src/errors.ts -m 25   # MCP cli multi-path (shell: smgrep -r --path P1,P2)
outline src/auth.ts src/errors.ts                         # optional: [Lstart-end] map before reading large files
```

```js
// Grab { line } via smgrep -r or outline before smg.rename, then sweep strings/docs with smgrep -r
const ren = await smg.rename("src/auth.ts", "verifyToken", "verifyAuthToken", { line: 42 });
return { ren, diag: await smg.diag(ren.edits.map((e) => e.path)) };
```

## Where to Run

- **MCP `cli` (locator & cascade-inliner):** default for `search`, `-r`, and `outline` (keeps daemon warm `~21 ms` vs. `2.4 s` shell cold-start; chains up to 8 commands via `&&`; cascade auto-inline returns full short symbols up to `150L` directly in search/regex results to avoid extra read calls; active cap set by `SMGREP_MAX_OUTPUT_BYTES`, `24 KB` default or e.g. `~9.3 KB` when overridden). Never try standalone `read`/`read-symbol` inside `cli`.
- **Host `read_file` / `edit_file`:** read files directly with your native `read_file` whenever code wasn't already returned inline (using `[Lstart-end]` bounds on big files and skipping duplicate re-reads of symbols `cli` already printed inline).
- **MCP `execute` (`smg.*`):** use strictly for LSP & multi-file edits (`smg.refs`, `smg.def`, `smg.diag`, `smg.rename`, `smg.edit`). _(Default 3-tool servers without `cli`—`--toolset hybrid`, suited for clients needing strict JSON schemas or lacking native `read_file`—also expose `search`, `grep`, and `execute` helpers `smg.repoMap`, `smg.outline`, `smg.read`, `smg.status`.)_
- **Shell terminal (`run_command`):** `smgrep index`, `doctor`, `trust`, `tsc`, `vitest`, `cargo test` only. Never run external `rg`/`grep`.

## Hard Rules & Troubleshooting

- Avoid extra read calls when `search`/`-r` already cascade-inlined the target symbol, never run `--content -m 20`, and map unfamiliar package/monorepo roots once (`files` / `repo-map`) before filtering `regex` subpaths (skip `repo-map` only once directories are known).
- Only `search` requires an index (`h.symbol` on hits; `s.name` on `outline` items incl. top-level JS/TS `const`s). Unindexed -> `smgrep index`; mismatch -> `smgrep index --switch-model`; visual/audio hits -> open directly.
- Protected paths (`.smgrep.toml`, `.smgrepignore`, `node_modules/`, `.venv/`, `.git/`, `.smgrep/`, `.env*`) cannot be edited; custom `[lsp.*]` requires `smgrep trust`. Respect `--read-only` / `--no-verify`.
