# SMGrep Architecture Playbook & CLI vs. MCP Trade-Offs

> [!IMPORTANT]
> **CORE PROJECT INVARIANT (DO NOT REMOVE OR REGRESS IN FUTURE EDITS):**
> SMGrep's local retrieval and low-noise workflow rests on **4 architectural mechanisms** (measured with a coding agent in [BENCHMARK.md](BENCHMARK.md#agentic-benchmarks)):
>
> 1. **Semantic search with full context or location only (`search` / `-o` / `-c` / `--no-inline`):** locates behavior by meaning on a warm daemon (`21.41 ms` p50 on Whisper GPU, `100%` Top-5 R@5 in [BENCHMARK.md](BENCHMARK.md#full-results-table-104-queries)) without loading embeddings per command. In MCP and `smgrep cli`, each hit returns **either** the complete symbol (`<=150L`, `DEFAULT_SMART_INLINE_MAX_LINES` in `crates/smgrep-sandbox/src/cascade.rs`) when budget allows **or** just the file and lines (`path:start-end [symbol]`) — zero loose partial snippets by default (`--snippet N` is explicit opt-in only). The shell command `smgrep "<description>"` is the one exception, and on purpose: it prints numbered code of the 5 best files (whole symbols within `MAX_CODE_CHARS = 16,000` via the `P2b` allocator, `crates/smgrep-engine/src/brief.rs`) and one line for each of the next 10, because every extra search round costs an agent more tokens than the code does.
> 2. **Built-in no-AI exact search (OS `smgrep -r` / `cli`: `regex`):** replaces external `rg`/`grep` (`6.92 ms` p50 on Whisper, `0` embedding overhead, `.smgrepignore`-aware) with AST `[kind sym Lstart-end]` tags; `cli` (`regex`) also adds positional multi-path filters, `"A|B|C"` batching, `-o` files-only, `<=150L` cascade auto-inlining, and `0`-hit semantic fallback.
> 3. **Bounded reading (`symbol` byte-bounded; raw `read` capped at `150` lines via `DEFAULT_READ_MAX_LINES`):** `symbol path:sym1,sym2` returns complete AST symbol bodies with no 150-line cap, bounded by `SMGREP_MAX_OUTPUT_BYTES` (`24 KB` default), while raw line-range `read` (`smgrep read` / `smg.read(path, start, end)`) enforces `150` lines (`DEFAULT_READ_MAX_LINES` in `crates/smgrep-engine/src/read.rs`, `cap_read_end` in `crates/smgrep-cli/src/render.rs`) and `cli` disables raw line-range `read` (`crates/smgrep-sandbox/src/cli.rs`) so arbitrary file spans use host `read_file`.
> 4. **Single-turn batching (`cli` `&&`, max `8` subcommands via `MAX_CLI_BATCH_CMDS`) + optional `--with-lsp` edits (`smg.rename`, `smg.edit`, `smg.diag`):** chains up to `8` searches/outlines/symbol reads within `24 KB` (`DEFAULT_MAX_OUTPUT_BYTES` in `crates/smgrep-core/src/lib.rs`, overridable via `SMGREP_MAX_OUTPUT_BYTES`); QuickJS `execute` / LSP tools stay opt-in behind `--with-lsp` or legacy `--toolset hybrid`.

---

## 1. Command Map (What to Use & Why)

| Need                              | `cli` / Shell Command                                          | Mechanism                                                                                                     |
| :-------------------------------- | :------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------ |
| **Semantic search (paths)**       | `search -o "concept"`                                          | Returns deduplicated matching file paths with zero code snippets (`--no-inline`)                              |
| **Semantic search (located)**     | `search "concept" [-c \| --no-inline]`                         | Warm daemon (`~21 ms`); full `<=150L` symbol if it fits, else file + lines only (`--snippet N` opt-in)        |
| **Semantic search (code, shell)** | `smgrep "one part" "another part"`                             | Updates the index, joins up to 4 descriptions and prints the code of the 5 best files + 10 more paths         |
| **Exact search (0 AI)**           | `regex "A\|B" [paths...] [-o]` _(shell: `smgrep -r`)_          | `0` embeddings, replaces `rg`, AST `[kind sym] (NL)` bounds, `<=150L` cascade + `0`-hit fallback              |
| **Index big files**               | `outline path1 path2`                                          | Lists AST symbol names + `[Lstart-end]` spans without function bodies (`crates/smgrep-engine/src/outline.rs`) |
| **Read complete AST symbols**     | `symbol path fn1 fn2` _(multi-file: `&&` or `path:sym1,sym2`)_ | Fetches complete AST symbols (no 150-line cap; byte-bounded) in one call without full-file noise              |
| **Exact callers / types / edits** | `execute`: `smg.refs` / `def` / `diag` / `rename` / `edit`     | Native LSP (`--with-lsp` / `cli-hybrid` / `hybrid`); prefer over `regex` for real refs, types, and refactors  |

```sh
# Inside `cli` (batched via &&, positional multi-path supported; `smgrep` prefix optional):
search -o "retry failed HTTP requests"
search "retry failed HTTP requests" -m 4
regex "AuthError|verifyToken" src/auth.ts src/errors.ts -m 25
outline src/auth.ts src/errors.ts
symbol src/auth.ts verifyToken AuthError
# Multi-file shortcut: symbol src/auth.ts:verifyToken,AuthError src/errors.ts:formatErr

# OS shell `smgrep -r` (uses --path, outputs POSIX 1-line matches w/ AST tags; no cascade/fallback):
smgrep -r "AuthError|verifyToken" --path src/auth.ts,src/errors.ts -m 25
```

---

## 2. Why `regex` Loads Zero Embeddings (Cold vs. Warm Architecture)

| Operation                          | Execution Path                                                                                                                                         | Embedding Model Loaded?                  |
| :--------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------- |
| **`smgrep regex` / `-r`** (OS CLI) | `Commands::Regex` (`crates/smgrep-cli/src/main.rs`) runs `LocalEngine::regex_sync` in-process (`grep-searcher`, POSIX 1-line, no cascade/fallback).    | **No** (`0` GPU/RAM load)                |
| **`cli`: `regex "A\|B"`**          | `SandboxRunner` (`crates/smgrep-sandbox/src/cascade.rs`) with AST symbol annotation, `-o` files-only, `<=150L` cascade, `0`-hit fallback, `24 KB` cap. | **No** _(lazy only on `0`-hit fallback)_ |
| **`search --lex`** (CLI or MCP)    | `handle_search` (`crates/smgrep-engine/src/daemon/server.rs`) uses `LexOnlyEmbedder` over `.smgrep/fts` BM25.                                          | **No**                                   |
| **`search`** (semantic/hybrid)     | `handle_search` calls `ModelPool::get_or_load_embedder` (`crates/smgrep-engine/src/daemon/pool.rs`) lazily on first semantic query.                    | **Yes (once per daemon)**                |
| **`outline` / `symbol`**           | Tree-sitter AST (`crates/smgrep-engine/src/outline.rs`, `crates/smgrep-engine/src/read.rs`).                                                           | **No**                                   |
| **`--with-lsp` `execute`**         | Direct JSON-RPC to native language server (`typescript-language-server`, `rust-analyzer`, etc.).                                                       | **No**                                   |

---

## 3. Architectural Trade-Offs (CLI vs. MCP)

1. **Daemon warmup vs. shell cold start:** sandboxed shell invocations that exit background processes force `smgrep search` to reload GGUF/ONNX weights on every command; MCP `--toolset cli` keeps the daemon warm in memory.
2. **Distributed batch output budget (`24 KB` default / `SMGREP_MAX_OUTPUT_BYTES`):** `cli` (both MCP `--toolset cli` and OS `smgrep cli`) distributes `DEFAULT_MAX_OUTPUT_BYTES` (`24,576` B = `24 KB` in `crates/smgrep-core/src/lib.rs`, overridable e.g. to `9,500` B via `SMGREP_MAX_OUTPUT_BYTES`) across up to `8` `&&`-chained subcommands (`search`, `regex`, `files`, `outline`, `symbol`, `status`), pruning `diff`, `recent`, `verify`, `repo-map`, and raw `read` out of the agent surface.
3. **1-tool pure search vs. `--with-lsp`:** `--toolset cli` exposes only `cli` (zero QuickJS or LSP schema cost); `--with-lsp` / `--toolset cli-hybrid` opts into `execute` (`smg.refs`, `smg.def`, `smg.diag`, `smg.rename`, `smg.edit`).
4. **Code in the first answer (shell):** `smgrep "..."` costs more per call than a list of paths and saves the rounds after it. In 10 agent tasks its prototype used 38.5% fewer tokens than `grep`, while the list of locations had used 29% more ([results and limits](BENCHMARK.md#agentic-benchmarks)). Passing `-o`, `-m`, `-c`, `--snippet`, `--json` or a mode flag keeps the list.

---

## 4. Anti-EDGEs (Avoid These Patterns)

- **Do NOT use external `rg`/`grep` when `smgrep -r` / `cli regex` is available** (respects `.smgrepignore` + adds AST `[kind sym Lstart-end]`).
- **Do NOT dump raw `--content -m 20`** across broad semantic hits; use `-o` (paths only), `--no-inline` (file + lines only), default `search`, or targeted `symbol path:sym1,sym2` (complete AST symbols, byte-bounded by `SMGREP_MAX_OUTPUT_BYTES`).
- **Do NOT call `smgrep` on trivial 1-file edits** where the exact short file path is already known (`read_file` directly is fewer round-trips).
- **Do NOT duplicate-read** symbols already returned inline by cascade or `symbol`.

---

## 5. Surface Matrix

| Dimension               | Native Host (`read_file` / `edit_file`) | OS Shell (`smgrep` / `smgrep cli`)               | MCP 1-Tool (`--toolset cli`)                                                        | MCP Opt-In LSP (`--toolset cli --with-lsp` / `hybrid`) |
| :---------------------- | :-------------------------------------- | :----------------------------------------------- | :---------------------------------------------------------------------------------- | :----------------------------------------------------- |
| **Semantic search**     | None                                    | Warm if daemon running; otherwise loads embedder | **Warm (`~21 ms` shared daemon)**                                                   | **Warm (`~21 ms` shared daemon)**                      |
| **Exact regex (no AI)** | External `rg`                           | `smgrep -r` (1-line) or `smgrep cli` (cascade)   | **`regex` w/ `-o`, cascade `<=150L`, `0`-hit fallback**                             | **`regex` / `grep`**                                   |
| **Symbol reading**      | Full / ranged `read_file`               | `smgrep symbol path:sym1,sym2` (byte-bounded)    | **`symbol path:sym1,sym2` (byte-bounded) + `cli` cascade (`<=150L`) + `read_file`** | `+ smg.read` (`hybrid` 3-tool legacy)                  |
| **LSP / QuickJS**       | None                                    | None                                             | **None (zero schema overhead)**                                                     | **Yes (`execute` `smg.*`)**                            |
| **Ideal use**           | Large single-span edits/reads           | Human terminal, shell-only agents, CI, setup     | **Clean 1-tool coding-agent search + symbol reads**                                 | When explicit cross-file LSP `rename`/`diag` is wanted |
