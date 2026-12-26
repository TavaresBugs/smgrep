# SMGrep Benchmark Protocol v2 (Replicable, Fair, `12` Agent Runs)

Reusable protocol for evaluating `smgrep` against real `/usr/bin/grep` on a public repository without inflating costs, misrouting exact queries to semantic modes, or overloading an `8 GiB` laptop GPU.

> Goal: measure whether **correctly routed `smgrep`** reduces **bytes/lines read and tool round-trips** (and secondarily agent tokens) **without losing verified accuracy**. Negative results count as much as positive ones.

---

## 1. Frozen Parameters (fill before the first search)

| Parameter                  | Value                                                                                                                                                       |
| :------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tool & commit              | `smgrep 1.2.1 (<sha>, --release --locked --features cuda)`                                                                                                  |
| Repository & commit        | `fastapi/fastapi@<full_sha>` (disposable clone only; MIT license)                                                                                           |
| Declared ignore scope      | `.smgrepignore`: `docs/`, `docs_src/` (non-library docs; declare explicitly if `tests/` is also excluded)                                                   |
| Layer A (script, zero LLM) | `40` frozen queries (`10` exact + `20` semantic EN/PT + `10` multi-part = `30` non-exact)                                                                   |
| Layer B (real agent)       | **`12` runs total: `6` Control (`grep`) + `6` Treatment (`smgrep`)** (`6` tasks × `2` arms × `1` rep; start with `2`-run pilot)                             |
| Layer B reranker mode      | **`Qwen3 ON` (opt-in via `--rerank` / `SMGREP_RERANK=1`)** (co-resident VRAM verified: `4,911–4,927 MiB` / `7,863 MiB`, `~2.9 GiB` free on RTX 3070 Laptop) |
| Agent, model & effort      | `<agent> / <model> / <effort>`                                                                                                                              |
| Token / cost ceiling       | `<ceiling>` (pause immediately if the 2-run pilot projection exceeds it)                                                                                    |
| Random seed                | Fixed (`42`) for alternating / shuffled run order                                                                                                           |

## 2. Hard Rules

1. **Disposable copies only.** Never run indexing or agents against a live working tree.
2. **Freeze before measuring.** Write questions, gold spans, grep patterns, `.smgrepignore`, and decision rule by reading the repo directly (zero `smgrep` calls first). Save `frozen_spec.json`, UTC timestamp, and SHA-256. Any later fix forces a declared rerun of **all** arms.
3. **One process at a time.** No builds, indexing, parallel agents, or two GPU model servers running simultaneously during measurements.
4. **Never drop failed runs.** Timeouts, errors, and wrong answers count. Re-run only for confirmed external failures (driver fault, network, quota) and report the exact count.
5. **Never invent numbers.** Anything blocked or skipped is labeled **not measured** with its reason.
6. **Declare scope honestly.** Document `.smgrepignore` exclusions (e.g. `docs/`, `docs_src/`) in both this header and the final report.
7. **Require authorization** before `sudo`, login, paid spend, or sending private code to third-party APIs.

## 3. Decision Rule (frozen before measuring)

- **H1:** Correctly routed `smgrep` reduces **bytes returned** and **agent round-trips** (and total tokens) per task vs. real `/usr/bin/grep`, with **no drop in verified accuracy**.
- **With `>= 3` reps/task:** adopt as default only if paired median-per-task reduction in **total tokens** is **`>= 20%`**, the entire **95% bootstrap CI** (10,000 resamples within task × arm) is **below 0**, and **verified accuracy** does not drop.
- **With `1–2` reps/task (`12` or `24` runs):** report exact per-task paired deltas and verified accuracy, explicitly declaring **no 95% bootstrap CI due to small `n`**, and base statistical retrieval claims on **Layer A**.

---

## 4. Layer A — Isolated Script Benchmark (`0` LLM Tokens)

### Query set (`40` queries, frozen)

- **`10` Exact** (constants, exception messages, config/header names) — **`smgrep -r -F`** vs `/usr/bin/grep -rc` (`grep_lean`) and `/usr/bin/grep -rn` (`grep_snippet`).
- **`20` Semantic** (`10` EN + `10` PT, **zero code symbol names**) — **`smgrep --sem`**, **`--hybrid`**, and **`brief`** vs `grep_lean` and `grep_snippet`.
- **`10` Multi-part / Cross-file** (`2` descriptions per query) — `smgrep "<part A>" "<part B>"` vs `grep_lean` across `2` patterns.

### Fair routing & metrics

- **Exact text** → `/usr/bin/grep` (`-rn`/`-rc`) vs **`smgrep -r -F`** (optional `rg -F` reference). Never evaluate semantic search as the only `smgrep` arm on exact strings.
- **Meaning** → `grep_lean`/`grep_snippet` (up to `2` patterns derived **only** from query words) vs `smgrep --sem`, `--hybrid`, `brief`.
- **Separate locator vs window metrics:**
  - **`File R@1` / `File R@5`:** correct file in top `k` distinct files.
  - **`AnchorHit@5` (`@0` and `±5L`):** whether the **original unexpanded match span** overlapped/touched the gold span.
  - **`Span Hit@5`:** `>= 50%` of a gold span's lines appeared in the returned text.
  - **`Right-File / Wrong-Span` (`RF/WS`):** top-5 file hits where `Span Hit@5 = false` (log direction: `up`, `down`, or `partial`).
- **Separate early-stop bytes from fixed payload bytes:** report **`B_until`** (bytes read until gold hit), **`B_top2`** (fixed bytes of top-2 displayed hits), and **`B_top5`** (fixed bytes of all top-5 displayed hits). Real end-to-end savings are confirmed only in **Layer B**.
- **Latency & medians:** warm-daemon `p50`/`p95` ms after `2` warmups (separating `refresh_index` from search); always report medians (never raw means alone). Declare approximate tokenizers (e.g. regex `\w+|[^\w\s]`).
- **Chunking arms:** compare **`Lines65`** vs **`AST v2`** (`SMGREP_CHUNK_MODE=ast`) with the **exact same `.smgrepignore`** and the **single** display-time helper **`minWin65`** (never stack a second boundary expander; mark `s3_expand_cut` as offline simulation only if included for reference).

### Safe 2-Phase GPU Protocol (mandatory for `Qwen3-Reranker-0.6B-Q8_0`)

Never run the embedding daemon and the reranker `llama-server` concurrently during Layer A timing on an `8 GiB` laptop GPU:

1. **Phase 1 (embedder only):** confirm `nvidia-smi` is healthy, run `smgrep --no-rerank --sem -m 20 -c --json` (and `--hybrid`; `--no-rerank` guarantees stage-1 only even if `SMGREP_RERANK=1` is set), save candidates to JSON, then run **`smgrep daemon stop`**.
2. **Phase 2 (reranker only):** re-check `nvidia-smi` free VRAM, launch `llama-server -m qwen3-reranker-0.6b-q8_0.gguf --reranking --pooling rank --embedding` **alone** with stdout/stderr redirected to a log file (never an unread `subprocess.PIPE`), score candidates in batches of `<= 10` docs (truncated to **`4096 chars`**, `RERANK_MAX_DOC_CHARS`, timeout `60 s`), save scores, terminate the server, and re-check `nvidia-smi`.

---

## 5. Layer B — Real Agent Benchmark (`12` Runs: `6` Control + `6` Treatment)

### Task design (`6` tasks × `2` arms × `1` rep = `12` runs)

- **`2` Exact tasks** (constants, error messages) — control uses `/usr/bin/grep`, treatment uses `smgrep -r`.
- **`2` Semantic tasks** (`1` EN + `1` PT, `1–2` files) — control uses `/usr/bin/grep`, treatment uses `smgrep "<part>"` / `--sem`.
- **`2` Cross-file / Large-symbol tasks** — measures whether fewer bytes and fewer round-trips pay off end-to-end.

### Isolation & execution rules

- Pre-build `.smgrep/` in `repo_smgrep` **before** timing; apply the **exact same `.smgrepignore`** to both arms.
- Keep **task prompts identical** across arms (never mention `smgrep` in the task prompt).
- **Control arm (`6` runs):** strip `smgrep` from `PATH` (`PATH=/usr/local/bin:/usr/bin:/bin`), omit `smgrep` instructions, disclose any host-injected global rules (`<user_rules>`) in Limitations, and assert **`0` `smgrep` invocations** in every control transcript.
- **Treatment arm (`6` runs):** install only the minimal 3-line instruction block from [`docs/HOW_TO_USE.md`](HOW_TO_USE.md#teach-your-agent-when-to-use-it), using the reranker mode declared in Section 1.
- Run **2 pilot runs** first (`1` control + `1` treatment), project total tokens for `12` runs against `{ceiling}`, and stop if over budget.
- Shuffle/alternate run order with seed `42`, **1 run at a time**, fresh session per run. Check `nvidia-smi` before each batch.

### Recorded metrics & accuracy audit

- **Primary:** `bytes_returned` (untruncated total chars across tool responses), `tool_calls`, and `smgrep_calls` (adoption check).
- **Secondary:** `input_tokens`, `cache_read_tokens`, `output_tokens`, `total_tokens`, `wall_s`.
- **Accuracy (mandatory):**
  1. **Script check:** all `required_files` cited, total cited files `<= 3× len(required_files)`.
  2. **Manual evidence audit (`evidence_verified`):** audit **every flagged run + at least `1` run per task × arm (`>= 12` audits total)** against raw tool output to verify the agent read the cited line/behavior rather than guessing from file names or citing a caller instead of the implementation.

---

## 6. Verification Checklist & Report Structure

- [ ] `sha256sum -c frozen_spec.sha256` passes.
- [ ] Hand-check `5` Layer A queries against raw JSON output.
- [ ] Complete manual `evidence_verified` audit (`>= 1` run per task × arm + all flagged runs).
- [ ] Assert `0` `smgrep` calls across **all `6` Layer B control transcripts**.
- [ ] Confirm no lingering `llama-server` / `smgrep` daemon processes after reranker phase.

**Report sections (always separate _measured_ vs _interpretation_):**

1. **Verdict** (`<= 3` sentences, applying Section 3).
2. **Layer B table** (overall + per task: median bytes, round-trips, tokens, `evidence_verified`, adoption; bootstrap CI only if `>= 3` reps/task).
3. **Layer A table** (Exact / Semantic EN / Semantic PT / Multi-part: `File R@1/R@5`, `AnchorHit@5`, `Span Hit@5`, `RF/WS` + gap direction, `MRR@5`, `B_until`/`B_top2`/`B_top5`, approx tokens, warm `p50`/`p95` ms).
4. **Where it helps vs where it loses** (`-r` vs `--sem` vs `brief` vs `outline`/`symbol`).
5. **Costs** (install, index time, disk, RAM, VRAM).
6. **Limitations** (gold author, corpus/ignore scope, model/effort, host rule leakage, small `n` if `< 3` reps, GPU faults, unmeasured arms).
7. **Environment** (versions, commits, hardware, driver, SHA-256, UTC freeze time, raw data paths).

---

## 7. Locked Implementation & Pre-Registered `fastapi/fastapi` Gate

- **Reranker (implemented, opt-in):** **`ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF`** (`Apache-2.0`) is **opt-in** even when cached (`~/.cache/smgrep/qwen3_reranker_0.6b_gguf/qwen3-reranker-0.6b-q8_0.gguf`): pass `--rerank` or set `SMGREP_RERANK=1` / `SMGREP_FUNNEL_RERANK=1` (`RERANK_MAX_DOC_CHARS = 4096`), with `--no-rerank` / `SMGREP_NO_RERANK=1`, daemon idle auto-unload (`300 s`), `smgrep doctor` SHA-256 check, and Stage-1 RRF fallback on missing model/GPU/CUDA failure. Legacy `jina-reranker-v2` (`CC-BY-NC-4.0`) is removed; `jinaai/jina-reranker-v3.5` (`CC-BY-NC-4.0`) is out of scope.
- **Chunking default (`ChunkMode::Ast`):** promoted to default in `chunker.rs` (`SMGREP_CHUNK_MODE=lines65` opts back into `Lines65`) after passing the real Rust binary check on `fastapi/fastapi@48f3584d` (`30/30` non-exact: `R@1 100%` vs `83.3%`, `R@5 100%` vs `93.3%`, `SpH5 100%` vs `83.3%`, `MRR 1.0000` vs `0.8833`, `B_top2 4,050` vs `3,914` [`+3.5%`], `B_top5 6,433` vs `9,665` [`-33.4%`], `BothFiles@5 10/10` vs `8/10`).
- **Display window (`minWin65 top-2`):** kept as default in `brief.rs` (`25% up / 75% down`, smart clamp, `[anchor start-end]`, no stacking).
- **Real Rust binary verification (done):** `embeddinggemma-2-q8-768` + `Qwen3-Reranker-0.6B-Q8_0` co-reside inside the `8 GiB` RTX 3070 (`4,911–4,927 MiB` used, `2,936 MiB` free, `0` faults).

### Checklist

1. **Done (private TypeScript repository):** isolated `Lines65` vs `AST v2` + `Qwen3`, simulated `minWin65` (`top-2` vs `all-5`, `B_until`/`B_top2`/`B_top5`, `AnchorHit@5`).
2. **Done (`fastapi/fastapi@48f3584d`, real Rust binary):** verified `AST v2` + `Qwen3` + `post_rerank_multiplier` + `minWin65 top-2` (`30/30` non-exact, `10/10` multi-part BothFiles@5).
3. **Done (implementation):** `ChunkMode::Ast` default (`SMGREP_CHUNK_MODE=lines65` opt-out), `minWin65 top-2` + `[anchor]`, `Qwen3` opt-in (`SMGREP_RERANK=1`, `4,096c` cap) with Stage-1 fallback, `jina-v2` removed.
4. **Next — `fastapi/fastapi` Layer B (`2`-run pilot, then remaining `10` runs = `12` total `6×2×1`):** close the benchmark after updating `docs/BENCHMARK.md`.
