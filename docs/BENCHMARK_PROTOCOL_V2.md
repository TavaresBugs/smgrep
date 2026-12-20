# SMGrep Benchmark Protocol v2 (Replicable, Fair, `<= 40` Agent Runs)

Reusable protocol for evaluating `smgrep` against real `/usr/bin/grep` (and `rg` as reference) on any repository, without inflating costs, misrouting exact queries to semantic modes, or overloading an 8 GiB laptop GPU.

> Goal: measure whether **correctly routed `smgrep`** reduces **bytes/lines read and tool round-trips** (and secondarily agent tokens) **without losing verified accuracy**. Negative results count as much as positive ones.

---

## 1. Frozen Parameters (fill before the first search)

| Parameter | Value |
| :--- | :--- |
| Tool & commit | `smgrep <version> (<sha>, <build flags>)` |
| Repository & commit | `<repo>@<full_sha>` (disposable clones only; never touch the original) |
| Declared ignore scope | Explicit `.smgrepignore` (e.g., images/audio skipped because they are not the target of code search; `vendor/` declared explicitly if excluded or measured separately) |
| Agent, model & effort | `<agent> / <model> / <effort>` |
| Total Layer B budget | **`<= 40` runs** (recommended: **`6 tasks × 2 arms × 3 reps = 36 runs`**, or `10 tasks × 2 arms × 2 reps = 40 runs`) |
| Token / cost ceiling | `<ceiling>` (pause immediately if the 2-run pilot projection exceeds it) |
| Random seed | Fixed (e.g. `42`) for alternating / shuffled run order |

## 2. Hard Rules

1. **Disposable copies only.** Never run indexing or agents against the user's live working tree.
2. **Freeze before measuring.** Write questions, gold spans, grep patterns, `.smgrepignore`, and decision rule by reading the repo directly (zero `smgrep` calls first). Save `frozen_spec.json`, UTC timestamp, and SHA-256. Any later fix forces a declared rerun of **all** arms.
3. **One process at a time.** No builds, indexing, parallel agents, or two GPU model servers running simultaneously.
4. **Never drop failed runs.** Timeouts, errors, and wrong answers count. Re-run only for confirmed external failures (driver fault, network, quota) and report the exact count.
5. **Never invent numbers.** Anything blocked or skipped is labeled **not measured** with its reason.
6. **Declare scope honestly.** If images, audio, or `vendor/` directories were excluded via `.smgrepignore` because they are not part of the user's code search, say so explicitly in both the protocol header and the final report (and optionally record an unfiltered indexing time once for reference).
7. **Require authorization** before `sudo`, login, paid spend, or sending private code to third-party APIs.

## 3. Decision Rule (frozen before measuring)

- **H1:** Correctly routed `smgrep` reduces **bytes/lines returned** and **agent round-trips** (and total tokens) per task vs. real `/usr/bin/grep`, with **no drop in verified accuracy**.
- **Adopt as default** only if on Layer B:
  - Paired median-per-task reduction in **total tokens** is **>= 20%**, **and**
  - Entire **95% bootstrap CI** (10,000 resamples within task × arm) is **below 0**, **and**
  - **Verified accuracy** (script check + manual evidence audit) does **not drop**.
- Otherwise, report per query class exactly where it helps and where it loses.

---

## 4. Layer A — Isolated Script Benchmark (Zero LLM Cost)

### Query set (`40` queries, frozen)
- **`10` Exact** (constants, error strings, cookies) — tests **`smgrep -r -F`** vs `/usr/bin/grep -rc` (`grep_lean`) and `/usr/bin/grep -rn` (`grep_snippet`).
- **`20` Semantic** (`10` EN + `10` PT, **zero code symbol names**) — tests **`smgrep --sem`**, **`smgrep --hybrid`**, and **`smgrep_brief`** vs `grep_lean` and `grep_snippet`.
- **`10` Multi-part / Cross-file** (2 descriptions per query) — tests `smgrep "<part A>" "<part B>"` vs `grep_lean` across 2 patterns.

### Fair routing & equality rules
- **Always route each tool to its matching mode:**
  - Exact text → `/usr/bin/grep` (`-rn` / `-rc`) vs **`smgrep -r -F`** (and `rg -F` as an optional reference). Never evaluate semantic search as the only `smgrep` arm on exact strings.
  - Meaning → `grep_lean` / `grep_snippet` (up to 2 patterns derived **only** from query words) vs `smgrep --sem`, `--hybrid`, `brief`.
- **Measure chunk alignment (`EDGE`) separately from file retrieval:**
  - **`File R@1` / `File R@5`:** correct file ranked in top `k` distinct files.
  - **`Span Hit@5`:** at least 50% of a gold span's lines appeared in the text returned.
  - **`Right-File / Wrong-Span`:** files ranked in top 5 where `Span Hit@5 = false` (directly measures chunking/windowing losses from `Lines65`, missing `s3_expand_cut`, or cross-language `word_stems` fallback).
  - Test **`ChunkMode::Lines65`** vs **`ChunkMode::Ast`** (`SMGREP_CHUNK_MODE=ast`) as explicit arms when evaluating chunking changes.
- **Separate `refresh_index` cost from search cost:** report warm-daemon search latency (`p50`/`p95` after 2 warmups) independently from any `stat`/refresh step done by `brief`.
- **Report medians, never raw means alone:** a single large generated file explodes `grep_file` means and hides typical behavior.
- **Primary metrics:** **median bytes / chars read until found**, **File `R@1`/`R@5`**, **`Span Hit@5`**, **`MRR@5`**, **warm `p50`/`p95` ms**. Approximate token count must declare its tokenizer (e.g., regex `\w+|[^\w\s]` labeled explicitly as *approximation*).

### Safe 2-Phase GPU Protocol for Optional Rerankers
Never run the embedding daemon and a reranker `llama-server` concurrently on an `8 GiB` laptop GPU. Use two sequential phases:

1. **Phase 1 (embedder only):** ensure `nvidia-smi` is healthy, run `smgrep --sem -m 20 -c --json` (and optionally `--hybrid`), save candidate lists to `candidates.json`, then run **`smgrep daemon stop`**.
2. **Phase 2 (reranker only):** verify `nvidia-smi` is healthy and free VRAM covers the model, launch the reranker `llama-server` **alone** with stdout/stderr redirected to a log file (never an unread `subprocess.PIPE`, which deadlocks at 64 KB), score saved candidates in batches of `<= 10` docs (timeout `60 s`, truncate docs cleanly), save scores, terminate the server, and re-check `nvidia-smi`.

---

## 5. Layer B — Real Agent Benchmark (`<= 40` Runs Total)

### Task design (`6` tasks × `2` arms × `3` reps = `36` runs)
- **2 Exact tasks** (constants, error messages) — control uses `/usr/bin/grep`, treatment uses `smgrep -r`.
- **2 Semantic tasks** (`1` EN + `1` PT, 1–2 files) — control uses `/usr/bin/grep`, treatment uses `smgrep "<part>"` / `--sem`.
- **2 Cross-file / Large-symbol tasks** — measures whether reading fewer lines/bytes and taking fewer round-trips pays off end-to-end.

### Isolation & execution rules
- Pre-build `.smgrep/` in `repo_smgrep` **before** timing; apply the **exact same `.smgrepignore`** scope disclosure to both arms.
- Keep the **task prompt identical** across arms (never mention `smgrep` inside the task prompt).
- Control arm: strip `smgrep` from `PATH` (`PATH=/usr/local/bin:/usr/bin:/bin`) and omit `smgrep` instructions; disclose in Limitations if host-level global rules (`<user_rules>`) are injected by the runtime, and assert **`0` `smgrep` invocations** in every control transcript.
- Treatment arm: install only the minimal 3-line instruction block from [`docs/HOW_TO_USE.md`](HOW_TO_USE.md#teach-your-agent-when-to-use-it) (do **not** preload full skill docs unless testing skill overhead as a separate arm).
- Run **2 pilot runs** first (1 control + 1 treatment), project total tokens against `{ceiling}`, and stop for approval if over budget.
- Shuffle/alternate run order with fixed seed, **1 run at a time**, fresh session per run (no memory, hooks, or plugins).
- Check `nvidia-smi` health before each batch; abort and record external fault if GPU enters `ERR!`.

### Recorded metrics per run (from exact agent transcripts)
- **Primary (search efficiency):**
  - `bytes_returned` (untruncated total characters returned across all tool responses, from full transcript)
  - `tool_calls` (total rounds) and `smgrep_calls` (adoption check — if near zero, result measures *adoption*, not the tool)
- **Secondary (agent billing/cost):**
  - `input_tokens`, `cache_read_tokens`, `output_tokens`, `total_tokens`, `wall_s`
- **Accuracy (script + manual evidence audit — mandatory):**
  1. **Automated check:** all `required_files` present in final answer, and total cited files `<= 2×–3× len(required_files)`.
  2. **Manual evidence audit (every flagged run + random sample of >= 5 passes per arm):** verify in the raw tool output that the agent **actually read the cited line/symbol/behavior** and did not guess a filename from `find`/`ls` or fabricate a behavior summary (e.g., citing a caller instead of the implementation, or stating the wrong constant value). Record `evidence_verified` separately from `path_hit`.

---

## 6. Verification Checklist (before publishing results)

- [ ] Re-verify `sha256sum -c frozen_spec.sha256` passes.
- [ ] Hand-check `5` Layer A queries against raw JSON output.
- [ ] Hand-audit `>= 5` Layer B answers per arm against raw untruncated tool output (`evidence_verified`).
- [ ] Assert `0` `smgrep` calls across **all** Layer B control transcripts.
- [ ] Confirm original repository `git status` was untouched.
- [ ] Confirm no lingering `llama-server` / `smgrep` daemon processes remain after reranker phase.

## 7. Report Structure (always separate *measured* vs *interpretation*)

1. **Verdict** (max 3 sentences, applying the frozen rule).
2. **Layer B table** (overall + **per task**, with median bytes returned, round-trips, tokens, verified accuracy, adoption rate, and 95% bootstrap CI).
3. **Layer A table** (separated by Exact / Semantic EN / Semantic PT / Multi-part, showing `File R@1/R@5`, `Span Hit@5`, `Right-File/Wrong-Span`, `MRR@5`, median bytes/tokens, and warm `p50`/`p95` ms).
4. **Where it helps vs where it loses** (and when to use `-r` vs `--sem` vs `brief` vs `outline`/`symbol`).
5. **Costs** (install, indexing time with/without declared ignore, disk size, RAM, VRAM).
6. **Limitations** (who authored gold, corpus size & tuning history, model/effort, host rule leakage, approximate tokenizers, GPU faults, unmeasured arms).
7. **Environment** (versions, commits, hardware, driver, SHA-256, UTC freeze time, raw data paths).

---

## 8. Future Model Candidates Backlog (Verified Metadata)

| Model | License | Arch / Size | Languages | Format / Notes |
| :--- | :--- | :--- | :--- | :--- |
| `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` | `Apache-2.0` | Qwen3 cross-encoder, ~0.6B (`610 MB`) | Multilingual | Official `ggml-org` GGUF; verified natively on `llama-server --reranking --pooling rank` (`+1.34 GiB` VRAM, `~24 ms` / 4 docs, `~570 ms` / 20×2000-char docs on RTX 3070). **Test via Section 4 2-phase protocol.** |
| `mixedbread-ai/mxbai-rerank-large-v2` | `Apache-2.0` | `Qwen2ForCausalLM`, ~1.5B (`3.09 GB` safetensors) | `en`, `de`, `pt` | Strong candidate for **GPU-only** comparison later (no official ONNX/GGUF; community `mradermacher/mxbai-rerank-large-v2-GGUF` exists). Too heavy for fast interactive CPU reranking. |
| `mixedbread-ai/deepset-mxbai-embed-de-large-v1` | `Apache-2.0` | `XLMRobertaModel` (`488 MB` INT8 ONNX) | **`de`, `en` only** | **Not recommended for PT/multilingual code search** (German/English model, heavier than `mxbai-xsmall` on CPU). |

---

## 9. Planned Post-Benchmark Reranker Design (`Qwen3-Reranker-0.6B`, Not Implemented Yet)

To be implemented **after** completing the v2 benchmark:

- **Remove legacy `jina-reranker-v2` (ONNX FP16, `CC-BY-NC-4.0`):** eliminates the non-commercial dependency and `+3.1 GiB` VRAM footprint.
- **Auto-enable `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` (`Apache-2.0`) when present:** if `~/.cache/smgrep/qwen3_reranker_0.6b_gguf/qwen3-reranker-0.6b-q8_0.gguf` exists (SHA-256 verified), enable it automatically so users who opted into downloading the model never need to pass `--rerank` on every command. If absent, run without reranking.
- **Required safeguards (recommended):**
  - Provide an explicit escape hatch (`--no-rerank` / `SMGREP_NO_RERANK=1`) for scripts or latency-sensitive calls.
  - Warn clearly at startup (`smgrep doctor` / stderr) when auto-enabled, noting the measured trade-off (`~+350–500 ms`, `~+1.35 GiB` VRAM).
  - Keep idle auto-unload in the daemon and gracefully skip reranking (with a warning, never crashing) if CUDA fails or free VRAM is too low.
  - Re-validate on the exact same `frozen_spec.json` (and report latency + VRAM + accuracy deltas).

### Next Benchmark Checklist (do not lose)
1. **Isolate `ChunkMode::Ast` vs `Lines65` fairly:** run both with the **exact same `.smgrepignore`** (on `TradeJournal` and at least one second repo, e.g., Rust or Kotlin) before flipping the default from `Lines65` to `Ast`.
2. **Test `ast_v2` + `Qwen3-Reranker-0.6B-Q8_0` (`Apache-2.0`):** run Section 4's safe 2-phase GPU protocol on the fixed `ast_v2` index (and compare against `jina-reranker-v3.5-GGUF` only if evaluating non-commercial personal use — noting its `CC-BY-NC-4.0` license and custom `projector.safetensors` listwise head).
3. **Lock final defaults & publish benchmark:** once chunk mode + reranker are chosen from those measurements, run the `<= 40`-run Layer B suite and update `docs/BENCHMARK.md`.
