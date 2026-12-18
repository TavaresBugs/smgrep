# SMGrep EDGE Playbook & CLI vs. MCP Trade-Offs

> [!IMPORTANT]
> **CORE PROJECT INVARIANT (DO NOT REMOVE OR REGRESS IN FUTURE EDITS):**
> SMGrep's token and latency advantage (**EDGE**) rests on **4 pillars**. Weakening pillar #3 (letting agents open whole files blindly with `read_file` instead of scoping to `[Lstart-end]` bounds first) collapsed context savings from **`-49%` down to `-4%`**, whereas forcing multi-file reading through MCP's `9.5 KB` output cap caused retry-chop loops (`+10` turns). Keep the optimal split intact:
>
> 1. **Semantic search without guessing names (`search --snippet 3 -m 4` / `--lookup -m 3`):** locates behavior by meaning in `~21–28 ms` on a warm daemon instead of 5–10 blind `rg` guesses, and cascade-inlines short top symbols (`<=150L`) right in the search response to avoid extra read calls.
> 2. **Built-in no-AI exact search (`regex` / `-r`):** replaces external `rg`/`grep` (`5–20 ms`, `0` embedding model overhead, `.smgrepignore`-aware), batches terms via `"A|B|C"`, accepts multi-path targets, annotates enclosing Tree-sitter AST `[kind sym Lstart-end]`, ranks source/definitions above tests/docs, cascade-inlines short focused definitions (`<=150L`), and falls back to semantic hints on `0` matches.
> 3. **Avoid standalone MCP reads (`outline` / inline bounds -> native `read_file`):** our biggest token-saving EDGE (**`-30%` to `-49%`** vs. dumping 300–800 line files blindly) comes from delivering short symbols **inline during discovery** and surfacing `[Lstart-end]` bounds when exploring large files, **not** from adding extra MCP `read`/`read-symbol` calls. Under `--toolset cli-hybrid`, standalone `read`/`read-symbol` are disabled in MCP `cli` and `smg.read` is omitted from `execute`'s schema — any remaining file reading goes straight to the host's native `read_file`.
> 4. **Single-turn discovery (`cli` `&&`) + atomic LSP edits (`smg.rename` w/ `{ line }`, `smg.edit`, `smg.diag`):** eliminates sequential guesswork and updates multi-file callers with pre-write hash checks, rollback, and immediate reindex.

---

## 1. Command Map (What to Use & Why)

| Need                    | Command                                           | Why (EDGE)                                                                                                         |
| :---------------------- | :------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------- |
| **Semantic search**     | `smgrep search`                                   | Warm daemon (~21 ms), cascade-inlines top hits (`<=150L`) into free budget to skip extra reads                     |
| **Exact search (0 AI)** | `smgrep -r`                                       | 5–20 ms, 0 embeddings, replaces `rg`, AST `[kind sym] (NL)`, cascade-inlines short hits (`<=150L`), 0-hit fallback |
| **Bound large files**   | `smgrep outline` -> host `read_file`              | Gets `[Lstart-end]` bounds before `read_file` on big unfamiliar files (no standalone MCP read round-trips)         |
| **Safe edits & LSP**    | `execute`: `smg.rename` / `smg.edit` / `smg.diag` | Atomic LSP/AST writes + rollback + typecheck (50–87% smaller payload)                                              |

```sh
smgrep search "retry failed HTTP requests" --snippet 3 -m 4
smgrep -r "AuthError|verifyToken" src/auth.ts src/errors.ts -m 25
smgrep outline src/auth.ts src/errors.ts   # optional [Lstart-end] map before host read_file
```

_(Pass `search`, `-r`, `outline` inside MCP `cli` via `&&` — leading `smgrep` optional. Read anything not cascade-inlined directly via host `read_file`.)_

---

## 2. Why `regex` Loads Zero Embeddings (Cold vs. Warm Architecture)

You do **not** need external `rg`/`grep` tools for fast literal or regex searches:

| Operation                                                           | Execution Path                                                                                                                                                        | Embedding Model Loaded?                  | Measured Latency                                |
| :------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------- | :---------------------------------------------- |
| **`smgrep regex` / `-r`** (OS CLI)                                  | `Commands::Regex` (`crates/smgrep-cli/src/main.rs`) calls `LocalEngine::regex_sync` in-process (`grep-searcher` + SIMD over OS page cache) without starting a daemon. | **No** (`0` GPU/RAM load)                | **`5–21 ms`**                                   |
| **`cli`: `regex "A\|B"`** (MCP)                                     | Dispatches filtered regex in `SandboxRunner` with AST symbol annotation, source-first ranking, `0`-hit semantic safety net, and `9.3–24 KB` cap.                      | **No** _(lazy only on `0`-hit fallback)_ | **`5–21 ms`**                                   |
| **`search --lex`** (CLI or MCP)                                     | `handle_search` (`crates/smgrep-engine/src/daemon.rs`) uses `LexOnlyEmbedder` over `.smgrep/fts` BM25.                                                                | **No**                                   | **`~10 ms`**                                    |
| **`search`** (semantic/hybrid)                                      | `handle_search` calls `ModelPool::get_or_load_embedder` **lazily on first semantic query**.                                                                           | **Yes (once per daemon)**                | **`21–28 ms`** warm · **`1.9–2.4 s`** cold boot |
| **`outline` / `repo-map`** _(OS CLI also has `read`/`read-symbol`)_ | Tree-sitter AST (`outline.rs`, `repo_map.rs`).                                                                                                                        | **No**                                   | **`4–22 ms`**                                   |
| **`execute`: `smg.refs` / `def` / `diag` / `rename`**               | Direct JSON-RPC to native language server (`typescript-language-server`, `rust-analyzer`, etc.).                                                                      | **No**                                   | **`0.3–7.0 s`** (LSP warm/cold dependent)       |

---

## 3. Why Stay in MCP (`--toolset cli-hybrid`) Instead of Shell CLI (`run_command`)

We benchmarked moving read/search calls out of MCP into shell `run_command` vs. keeping a lean 2-tool MCP surface (`cli` read-only batch runner + `execute` for LSP/edits):

1. **Dumping full context in one unbounded CLI call (`--content -m 20`) backfires:** outputs **`52 KB` (`~1,200` lines)** with **~75% irrelevant tail noise**, inflating prompt tokens across every subsequent turn.
2. **Shell semantic searches pay a `~2.4 s` cold start per command:** sandboxed shells terminate background processes between separate `run_command` invocations (`daemon status` returns `running: false`), forcing `smgrep search` to reboot the daemon and reload embeddings on every turn. Inside **MCP**, the daemon stays **warm in memory (`~21 ms`)**.
3. **Uncapped shell reads vs. enforced MCP safety caps:** OS `smgrep read file 1 500` prints `501` lines (`19.2 KB`) uncapped, whereas MCP `cli` enforces a hard **`150`-line read cap** and global **`9.3–24 KB`** budget.
4. **Measured comparison across paired TypeScript (`1,235` files) and Rust (`58` files) tests:**
   - **Multi-file investigation (`R1`, `1,235`-file TypeScript monorepo):** MCP `cli` matched native `Raw` wall time (`40.0 s` vs. `40.0 s`) while reducing non-meta payload by **`-29.5%`** (`52.2 KB` vs. `74.0 KB`), peak context by **`-12.3%`** (`44.9k` vs. `51.1k`), and net fresh input tokens by **`-12.4%`**, with **`0` native `read_file` dumps** (vs. `59–77` `read_file`s when an earlier skill bypassed `smg.read`/`outline`).
   - **Cross-file rename (`W1`, 8 TypeScript files):** Running discovery + AST/LSP refactor cleanly in **MCP (`cli` + `execute`)** outperformed **Shell CLI (`smgrep regex`) + MCP `execute`** in turns (`7` vs. `8`), non-meta payload (`12.9 KB` vs. `13.7 KB`), fresh tokens (`36.9k` vs. `40.4k`, **`-8.8%`**), and cache reads (`-9.5%`), while both passed `tsc --noEmit` and `63/63` Vitest checks.

---

## 4. Anti-EDGEs (When SMGrep Adds Friction — Skip or Avoid)

- **Do NOT use external `rg`/`grep` in shell:** use SMGrep `regex` (`cli regex` / `smgrep -r`), which runs in `5–20 ms` with zero embeddings and built-in `.smgrepignore` filtering.
- **Do NOT route standalone file reads through MCP:** `cli` disables `read`/`read-symbol` and `--toolset cli-hybrid` omits `smg.read` from `execute` so the agent never pays extra MCP round-trips just to read files. Let `search`/`-r` cascade auto-inline save reads automatically, and read any remaining files directly with host `read_file` (using `[Lstart-end]` bounds on large unknown files).
- **Do NOT call search MCP tools on trivial 1-file tasks** where the single short target file is already named (`read_file` / `edit_file` directly is faster).
- **Do NOT use slow `smg.refs` (`~7 s` on `rust-analyzer` / cold `tsserver`)** as a text sweep when alternated `regex "A|B|C"` solves it in `5–20 ms`; reserve `execute` for `smg.rename` (always pass `{ line }` from `regex`/`outline`), `smg.edit`, `smg.diag`, and typed `def(+hover)`.
- **Do NOT guess unseen directory paths or call `repo-map` blindly:** in unfamiliar monorepos, run `files` or `repo-map` once before passing unverified subpaths to `regex`; once `search`/`regex` already revealed the directory, skip `repo-map`, never duplicate-read the same slice with `cli` and `read_file`, and never run `search --content -m 20`.

---

## 5. Surface Matrix: Native vs. Shell CLI vs. MCP (`--toolset cli-hybrid` vs. Default)

| Dimension                   | Native Host (`read_file` / `edit_file`)           | Shell CLI (`smgrep` in `run_command`)                           | MCP `cli` + `execute` (`--toolset cli-hybrid`, **Recommended**)                         | MCP 3-Tool (`search`, `grep`, `execute`)                       |
| :-------------------------- | :------------------------------------------------ | :-------------------------------------------------------------- | :-------------------------------------------------------------------------------------- | :------------------------------------------------------------- |
| **Semantic search**         | None                                              | Cold (`~2.4 s` per shell command)                               | **Warm (`~21 ms` shared daemon)**                                                       | **Warm (`~21 ms` shared daemon)**                              |
| **Exact search (no AI)**    | Requires external `rg`                            | **`smgrep -r` (`5–21 ms`, 0 embeddings)**                       | **`cli regex` (`5–21 ms`, 0 embeddings, batch `&&`, AST + fallback)**                   | **`grep` (1 pattern/call, AST + fallback)**                    |
| **Read handling**           | Agent reads files natively & freely (`read_file`) | Uncapped (`read 1 500` -> `19 KB+`)                             | **Cascade auto-inline (`<=150L`) during search/regex; native `read_file` for the rest** | **Hard `150L` cap via `smg.read`**                             |
| **Initial schema cost**     | `0 KB`                                            | `0 KB` _(until `execute` needed)_                               | **Lean (`~1.0K cli` + `~1.3K execute`, no `smg.read`)**                                 | `1.3K search` + `1.2K grep` + `2.4K execute`                   |
| **Batching (`&&` / JS)**    | Parallel `read_file` only                         | Manual shell chaining                                           | **Up to 8 subcommands in 1 `cli` call** + `Promise.all`                                 | `Promise.all` in `execute` only (`10–18` grep calls)           |
| **LSP refactor + rollback** | Single-file string edit only                      | None                                                            | **Yes (`smg.rename`, `smg.edit`, `smg.diag`)**                                          | **Yes (`smg.rename`, `smg.edit`, `smg.diag`)**                 |
| **Ideal use**               | Direct reads/edits on known files                 | Human terminal, CI, `index`, `doctor`, `trust`, `verify`, tests | **Default coding-agent workflow**                                                       | Clients needing strict JSON args or lacking native `read_file` |
