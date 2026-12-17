# Benchmark Report: SMGrep vs. ripgrep, ck, and mgrep on `openai/whisper`

Reproducible side-by-side speed and retrieval quality benchmark evaluated on **104 grounded queries** over [`openai/whisper`](https://github.com/openai/whisper) (pinned commit `86098128c0b4f24f0e2aa2994de830614b474227`).

> **100% Local vs. Cloud Separation:** `rg`, `smgrep`, and `ck` execute completely offline on local hardware after one-time model caching. `mgrep` uploads repository files to Mixedbread's hosted cloud store (`mgrep search -s`) and executes queries over network API calls requiring authentication and account credits.

> Looking for end-to-end coding agent telemetry? Jump to [Agentic Benchmark: Hybrid `smgrep` vs. Raw Native (Held-Out Repos)](#agentic-benchmark-hybrid-smgrep-vs-raw-native-held-out-repos).

---

## Visual Summary

### Same Cross-Language Query (`q22` PT -> English Python)

![Console comparison across ripgrep, ck, mgrep, and SMGrep](../assets/benchmark-console.svg)

### Speed vs. Semantic Recall@5 (104 Queries)

![Speed and Recall@5 chart across all tools](../assets/benchmark-chart.svg)

---

## Corpus, Query Suite, and Hardware

- **Corpus:** `openai/whisper` at `86098128c0b4f24f0e2aa2994de830614b474227` (32 Python/Notebook/Asset/Test/Doc files)
- **Hardware:** `x86_64` Linux (16 logical CPUs), `NVIDIA GeForce RTX 3070 Laptop GPU` (8192 MiB VRAM; idle desktop baseline `3016 MiB`)
- **Query Suite ([`benchmarks/queries.json`](../benchmarks/queries.json), 104 queries):**
  - `A_short` (26 queries: 13 EN + 13 PT): short 3–6 word conceptual lookups
  - `B_specific` (30 queries: 15 EN + 15 PT): concrete implementation logic without leaking symbol names
  - `C_flow` (24 queries: 12 EN + 12 PT): multi-module execution flows across 2–3 files
  - `D_exact` (24 queries: EN): exact identifiers, decorators, and literals (`N_FRAMES`, `SDPA_AVAILABLE`, `def exact_div`, `@triton.jit`, etc.)
- **Methodology:**
  - Each tool indexed/synced its own clean isolated copy of Whisper at the pinned commit so sidecars/indexes (`.smgrep/`, `.ckignore`) never interfered. `smgrep`'s default noise guard skips BPE token tables (`*.tiktoken`), indexing **`155` focused source chunks** vs. `1,981` raw chunks indexed by unfiltered tools (`10,037` chunks in `ck`).
  - All timed query runs include 2 warmup queries beforehand (`smgrep` queries hit its warm local daemon; `ck` CLI runs in-process loading its ONNX embedder per command; `mgrep` calls the Mixedbread Cloud endpoint).
  - `Recall@5` counts a hit when at least one `expected_files` path appears in the Top-5 unique returned file paths.

---

## Full Results Table (104 Queries)

### 100% Local Tools

| Tool & Mode | Index Time | Query p50 | Query p95 | All 104 R@5 | Semantic (80) | EN (40) | PT (40) | Exact D (24) | MRR@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`rg -F`** (`ripgrep 16.0.0`, exact literal) | `0.0s` | **`6.47 ms`** | `7.01 ms` | `23.08%` | `0.00%` | `0.0%` | `0.0%` | **`100.0%`** | `0.2308` |
| **`smgrep -r -F`** (parallel `grep-searcher`) | `0.0s` | `6.92 ms` | `7.98 ms` | `23.08%` | `0.00%` | `0.0%` | `0.0%` | **`100.0%`** | `0.2212` |
| **`smgrep --lex`** (Tantivy BM25 only) | `(shared)` | `13.67 ms` | `15.47 ms` | `89.42%` | `86.25%` | `100.0%` | `72.5%` | **`100.0%`** | `0.7845` |
| **`smgrep` 1-shot CPU** (`mxbai-xsmall`, Apache-2.0) | **`0.97s`** | **`19.62 ms`** | `20.54 ms` | `94.23%` | `93.75%` | **`100.0%`** | `87.5%` | `95.83%` | `0.7764` |
| **`smgrep` 1-shot GPU** (`EmbeddingGemma 2 Q8_0 768d`, `Apache-2.0`) | **`6.86s`** | **`21.41 ms`** | `29.12 ms` | **`100.00%`** | **`100.00%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.9359`** |
| **`smgrep --rerank --snippet 5`** (Legacy `Qwen3 + Jina FP16`, **CC-BY-NC-4.0**) | `54.66s` | `189.13 ms` | `263.33 ms` | `98.08%` | `98.75%` | **`100.0%`** | `97.5%` | `95.83%` | `0.9159` |
| **`ck --hybrid`** (`ck 0.8.1`, `bge-small` CPU) | `722.77s` | `565.03 ms` | `881.82 ms` | `77.88%` | `71.25%` | `97.5%` | `45.0%` | **`100.0%`** | `0.7059` |

### Cloud / Server-Side Tool

| Tool & Mode | Sync / Upload Time | Query p50 | Query p95 | All 104 R@5 | Semantic (80) | EN (40) | PT (40) | Exact D (24) | MRR@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mgrep` 1-shot** (`0.1.13`, Mixedbread Cloud) | `73.0s` | `1,238.37 ms` | `1,452.47 ms` | **`99.04%`** | **`98.75%`** | `97.5%` | **`100.0%`** | **`100.0%`** | **`0.9856`** |

> **Note on `mgrep --agentic`:** Executed 7 queries (`7/7` hits, `p50 = 3,412.94 ms`) before failing on query 8 (`q08`) with `403 Your credits are depleted. Request more credits or upgrade your plan.`, so it is excluded from the 104-query accuracy table above. Local `smgrep` modes ran all 104 queries with zero external dependencies or credit limits.

---

## Category Breakdown (`R@5` %)

| Tool | `A_short` (26) | `B_specific` (30) | `C_flow` (24) | `D_exact` (24) | `--snippet 5` Critical-Line Hit |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rg -F` | `0.00%` | `0.00%` | `0.00%` | **`100.0%`** | — |
| `smgrep -r` | `0.00%` | `0.00%` | `0.00%` | **`100.0%`** | — |
| `smgrep --lex` | `76.92%` | `90.00%` | `91.67%` | **`100.0%`** | — |
| `smgrep` CPU (`mxbai-xsmall`) | `92.31%` | `90.00%` | **`100.0%`** | `95.83%` | — |
| `smgrep` GPU (`embeddinggemma-2-q8-768`) | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | — |
| `smgrep --rerank --snippet 5` (legacy) | `96.15%` | **`100.0%`** | **`100.0%`** | `95.83%` | `60.78%` |
| `ck --hybrid` | `73.08%` | `70.00%` | `70.83%` | **`100.0%`** | — |
| `mgrep` (Cloud 1-shot) | **`96.15%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | — |

---

## Key Takeaways

1. **100% Recall@5 in `6.86s` index and `21.41 ms` p50 (~58x lower latency than Cloud):** **1-shot GPU `smgrep`** (`EmbeddingGemma 2 Q8_0 768d`, **`Apache-2.0`**) hit **`100.00%` R@5** across **all 104 queries** (`89.42%` R@1 all, `91.25%` R@1 semantic, `100.0%` EN, `100.0%` PT, `100.0%` Exact, **`0.9359` MRR@5**, **`0.9437` semantic MRR@5**) in **`21.41 ms` p50** (`29.12 ms` p95, `6.86s` wall-clock / `4.33s` engine index time, **`+566 MiB`** system VRAM delta). Because `smgrep`'s default noise guard skips `*.tiktoken` BPE tables (`155` focused source chunks vs. `1,981` raw chunks indexed by unfiltered tools) and applies `0.45` hygiene to `*.ipynb`, GPU indexing sped up ~9x vs. raw indexing (`6.86s` vs. `59.99s`) and dropped `.tiktoken`/`.ipynb` Top-5 noise from `66/104` to **`0/104`**.
2. **Sub-second portable CPU indexing (`0.97s`):** `smgrep` CPU (`mxbai-xsmall`, Apache-2.0) indexed Whisper in **`0.97s`** (**`745x` faster** than `ck`'s `722.77s`), served queries in **`19.62 ms` p50**, and jumped to **`94.23%` All R@5** / **`93.75%` Semantic R@5** (`100.0%` EN, `87.5%` PT, `0.7764` MRR@5 vs. `ck`'s `71.25%` semantic / `0.7059` MRR).
3. **Why `ck --index` took `722.77s`:** `notebooks/Multilingual_ASR.ipynb` (5.8 MB, mostly embedded base64 PNG plots) produced 6,451 chunks in `ck`, plus 1,571 chunks per `.tiktoken` BPE table (`10,037` chunks total on CPU). `smgrep` skips files `> 2 MB` and `*.tiktoken` by default and applies `0.45` hygiene to data/notebook files, keeping its index compact (`155` chunks) with zero vocabulary/notebook clutter in Top-5 hits.
4. **Methodology & Fairness Caveats (`*.tiktoken` & `.ipynb` Filtering):**
   - **Non-equivalent chunk counts during indexing:** On this Whisper commit, `smgrep`'s default noise guard indexes **`155` focused source chunks**, whereas `mgrep` synced `1,981` chunks and `ck` indexed `10,037` chunks (including `*.tiktoken` BPE tables and the 5.8 MB `notebooks/Multilingual_ASR.ipynb`). Indexing times (`0.97s` CPU / `6.86s` GPU vs. `722.77s` / `73.0s`) therefore compare `smgrep`'s out-of-the-box noise guard against unfiltered runs of the other tools, not identical chunk counts.
   - **Pre-filter baseline vs. v1.2.1 tuning:** Before `"tiktoken"` was added to `DEFAULT_NOISE_EXTENSIONS` (`v1.2.0`), `embeddinggemma-2-q8-768` already scored **`100.00%` R@5** (`92.31%` R@1, `0.9551` MRR@5) in `59.99s` GPU index time; enabling the `*.tiktoken` + `.ipynb` noise guard in `v1.2.1` cut GPU index time to **`6.86s`** and dropped `.tiktoken`/`.ipynb` Top-5 noise from `66/104` to `0/104` (while R@1 shifted to `89.42%`, `0.9359` MRR@5, `100.00%` R@5). Because those noise rules were hardened while inspecting Whisper failures, held-out repositories are still needed to measure out-of-sample retrieval generalization.
5. **Score Calibration Note (`% match`):** Default 1-shot `% match` maps per-query RRF z-scores via `100 * sigmoid(1.25 * z - 0.45)` (relative to candidates within the same query); legacy `--rerank` maps raw cross-encoder logits via `CALIBRATION_SIGMOID_A = 1.677` and `CALIBRATION_SIGMOID_B = 1.766`.
6. **VRAM footprint (`nvidia-smi` delta):**
   - `smgrep` 1-shot GPU (`llama-server` EmbeddingGemma 2 `Q8_0`, `-c 8192 -b 8192 -ub 2048 -fa on`): `3270 MiB` total over `2704 MiB` idle (**`+566 MiB`** system delta on Whisper; `542 MiB` `llama-server` process / `+548 MiB` isolated resting delta)
   - Legacy `smgrep` GPU (`llama-server` Nemotron-3.5-Embed-1B `Q6_K`, `-c 4096 -b 4096 -ub 2048 -fa on`): `4566 MiB` total over `3016 MiB` desktop idle (**`+1550 MiB`**)
   - Legacy `smgrep --rerank` (`llama-server` Qwen3 + Jina v2 FP16 ONNX, `RERANK_BATCH_SIZE=8`): `6317 MiB` total over `3172 MiB` idle (**`+3145 MiB`**)
7. **Licensing Summary:** `smgrep` code and default presets (`embeddinggemma-2-q8-768`, `mxbai-xsmall`, legacy `Qwen3-Embedding-0.6B`) are **Apache-2.0**; optional `Nemotron-3.5-Embed-1B` is **OpenMDW-1.1**; optional legacy `--rerank` uses `jinaai/jina-reranker-v2-base-multilingual` (**CC-BY-NC-4.0**, non-commercial).

---

## Reproducing Locally

```bash
# Clone pinned corpus
git clone --depth 1 https://github.com/openai/whisper.git /tmp/bench_whisper
git -C /tmp/bench_whisper checkout 86098128c0b4f24f0e2aa2994de830614b474227

# Run all 100% local tools (omit --tools to run defaults)
python3 benchmarks/run.py \
  --corpus /tmp/bench_whisper \
  --tools rg,smgrep-regex,ck-hybrid,smgrep-cpu,smgrep-gpu,smgrep-lex

# Optional: include Mixedbread Cloud (requires prior `mgrep login` + credits)
cd /tmp/bench_whisper && mgrep search -s -m 1 "audio" && cd -
python3 benchmarks/run.py --corpus /tmp/bench_whisper --tools mgrep-1shot --mgrep-index-sec 73.0

# Regenerate SVGs directly from benchmarks/results.json
python3 benchmarks/render_svgs.py --sample-id q22
```

---

## Agentic Benchmark: Hybrid `smgrep` vs. Raw Native (Held-Out Repos)

To measure real-world coding-agent behavior beyond standalone retrieval, we evaluated **6 multi-file engineering tasks across 12 isolated subagent runs** comparing a **Raw Native** baseline (shell `rg`/`find` + built-in file reads) against **SMGrep Hybrid** (the 3 top-level MCP tools `search`, `grep`, `execute` exposing the 9 boosted `smg.*` helpers).

Both private repositories were held out completely from repo fixtures; identifiers, file names, and domain names are intentionally omitted below.

> **Not reproducible by third parties.** The two repositories are private and the per-run telemetry was extracted from agent conversation transcripts, so only the aggregated numbers are published. The task prompts also named the relevant identifiers, which favors exact `grep` over semantic `search` (only `16` of `296` Hybrid calls were `search`). Treat these results as evidence about context cost and latency of the hybrid tool surface, not as a measure of semantic retrieval quality (see the reproducible `openai/whisper` benchmark above for that).

![Agentic benchmark: SMGrep Hybrid vs. Raw Native on two held-out repositories](../assets/benchmark-agentic.svg)

### Corpus & Harness Setup

| Held-out repository | Stack & size (`smg.status`) | Index & model | Code Mode LSP coverage |
| :--- | :--- | :--- | :--- |
| **Codebase A** | TypeScript / Next.js fullstack monorepo (`1,238` files, `5,675` chunks) | `71.2 MB`, `embeddinggemma-2-q8-768` (`768d`) | Built-in TypeScript LSP (`refs`, `def`, `diag`, `rename`) |
| **Codebase B** | Android Kotlin / Java + JNI C++ / Rust app (`930` files, `3,042` chunks) | `37.5 MB`, `embeddinggemma-2-q8-768` (`768d`) | Tree-sitter AST `outline`/`read`; no LSP active for Kotlin (no built-in adapter) or Java/C++ (`jdtls`/`clangd` are built in but were not installed), so `smg.refs` was unavailable (`grep` fallback) |

- **Arms & fairness:** Each pair (`A1–A3`, `B1–B3`) ran identical task prompts in fresh subagent conversations on the same model and warm local indexes, with zero cross-arm tool leakage (`0` cancellations, `0` rule violations).
- **Task payload vs. total w/ cold-start `meta_read`:** Fresh Hybrid subagents performed `4–5` lazy schema/skill reads (`SKILL.md` + `search.json` + `grep.json` + `execute.json`, plus `instructions.md` on `A2`), adding `13.1–13.8 KB` per subagent (`39.3–40.1 KB` per 3-task repo slice). Both task-only and total figures are shown below.

### Aggregate Results

| Slice | Arm | Total wall | Median wall | Turns | Calls (task / total) | Payload KB (task / total) | Fresh input tokens | Cache-read tokens | Output tokens |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All 6 tasks** (`12` runs) | Raw Native | 820.0s | 105.0s | 119 | 317 / 317 | 2,092.5 / 2,092.5 | 1,445,249 | 11,133,253 | 127,452 |
| | **SMGrep Hybrid** | **656.0s (-20.0%)** | 119.0s | **92 (-22.7%)** | **271 (-14.5%)** / 296 | **1,392.1 (-33.5%)** / 1,471.5 | **844,290 (-41.6%)** | **6,464,561 (-41.9%)** | 142,425 (+11.7%) |
| **Codebase A** (`3` TS/Next tasks) | Raw Native | 537.0s | 209.0s | 64 | 166 / 166 | 1,127.7 / 1,127.7 | 813,382 | 6,769,562 | 62,077 |
| | **SMGrep Hybrid** | **327.0s (-39.1%)** | **144.0s** | **42 (-34.4%)** | **112 (-32.5%)** / 125 | **600.1 (-46.8%)** / 640.2 | **427,699 (-47.4%)** | **2,853,510 (-57.8%)** | **61,538 (-0.9%)** |
| **Codebase B** (`3` Kotlin/JNI tasks) | Raw Native | 283.0s | 103.0s | 55 | 151 / 151 | 964.8 / 964.8 | 631,867 | 4,363,691 | 65,375 |
| | **SMGrep Hybrid** | 329.0s (+16.3%) | 106.0s | **50 (-9.1%)** | 159 (+5.3%) / 171 | **792.0 (-17.9%)** / 831.3 | **416,591 (-34.1%)** | **3,611,051 (-17.2%)** | 80,887 (+23.7%) |

### Per-Task Breakdown

| Task (anonymized archetype) | Arm | Wall | Turns | Task calls (breakdown) | Payload KB (task / total) | Fresh input tokens | Cache-read tokens | Output tokens | Accuracy note |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| **A1** Multi-module deduplication, hashing & batch validation trace | Raw | 286.0s | 25 | 83 (`24` shell, `59` reads) | 502.6 / 502.6 | 496,636 | 2,499,483 | 31,972 | Complete (`16` shared basenames) |
| | **Hybrid** | **144.0s** | **16** | **48** (`3` search, `18` grep, `27` execute; `+4` meta) | **247.7** / 260.9 | **183,531** | **1,041,920** | **26,787** | Complete (batched `58` `smg.read` calls) |
| **A2** Shared formatting helper & cross-module UI consumer fan-out | Raw | 209.0s | 32 | 76 (`20` shell, `56` reads) | 593.6 / 593.6 | 274,050 | 4,123,133 | 25,373 | Complete (`6/6` primary UI consumers) |
| | **Hybrid** | **146.0s** | **19** | **54** (`5` search, `20` grep, `29` execute w/ `8` `refs`; `+5` meta) | **320.7** / 334.5 | **167,218** | **1,662,468** | 25,954 | Complete (`6/6` primary UI consumers) |
| **A3** Exact literal & config constant control lookup | Raw | 42.0s | 7 | 7 (`4` shell, `3` reads) | 31.5 / 31.5 | 42,696 | 146,946 | 4,732 | Complete |
| | **Hybrid** | **37.0s** | 7 | 10 (`1` search, `6` grep, `3` execute; `+4` meta) | 31.7 / 44.8 | 76,950 | 149,122 | 8,797 | Complete (`1` unrelated harness `send_message` retry) |
| **B1** Cross-layer managed + native (Kotlin/Java/JNI C++) pipeline trace | Raw | 73.0s | 13 | 36 (`9` shell, `27` reads) | 264.0 / 264.0 | 212,100 | 812,838 | 23,546 | Complete |
| | **Hybrid** | 91.0s | 14 | 58 (`2` search, `34` grep, `11` execute, `11` reads; `+4` meta) | 282.7 / 295.8 | **135,879** | 1,032,252 | 30,295 | Complete (heavy sequential `grep` fan-out) |
| **B2** Stateful retry/recovery decision machine & caller orchestration | Raw | 103.0s | 18 | 35 (`13` shell, `22` reads) | 306.3 / 306.3 | 121,503 | 1,300,033 | 16,354 | Complete |
| | **Hybrid** | 106.0s | **16** | 41 (`3` search, `20` grep, `18` execute; `+4` meta) | **189.0** / 202.1 | 129,561 | **905,996** | 18,624 | Complete |
| **B3** Local storage repository, threshold constants & cross-feature call sites | Raw | 107.0s | 24 | 80 (`21` shell, `59` reads) | 394.5 / 394.5 | 298,264 | 2,250,820 | 25,475 | Complete (also noted an unused test import) |
| | **Hybrid** | 132.0s | **20** | **60** (`2` search, `31` grep, `27` execute; `+4` meta) | **320.3** / 333.4 | **151,151** | **1,672,803** | 31,968 | Complete (also surfaced an additional numeric threshold) |

### Key Takeaways & Honest Tradeoffs

1. **Consistent context and token savings (`-41.6%` fresh tokens, `-41.9%` cache reads, `-33.5%` task payload):** Batching `smg.outline` + symbol/line-range `smg.read` inside `execute` cut returned byte volume across both codebases—even on Codebase B (`-34.1%` fresh input tokens).
2. **Compounded speedups where LSP is built in (`Codebase A`):** With TypeScript LSP active, `smg.refs` + batched `smg.read` (`58` calls in `A1`, `74` in `A2`) eliminated exploratory file reads and cut total wall time by **39.1%** (`537s → 327s`), turns by **34.4%**, and cache reads by **57.8%**.
3. **Where Hybrid lost on latency (`Codebase B`, `+16.3%` wall time):** Because no language server was active for this repository (Kotlin has no built-in adapter, and the built-in `jdtls` and `clangd` adapters were not installed on the test machine), `smg.refs` returned an error and Kotlin/Java/C++ reference sweeps fell back to `smgrep:grep` (`34` calls on `B1`, `31` calls on `B3`). Combined with `+23.7%` output tokens to write tool arguments and per-subagent cold-start schema reads (`~13.1 KB`), small/non-LSP lookup chains can run slower than `rg` pipelining even while saving input tokens.
4. **Trivial exact-literal lookups (`A3`):** On a single-module constant lookup, `Raw Native` (`42s`, `31.5 KB`) and `Hybrid` (`37s`, `31.7 KB` task / `44.8 KB` w/ meta) tied cleanly on turns (`7`), confirming that cold-start MCP schema loads do not pay off for one-shot literal checks alone—they amortize across longer multi-turn sessions.

---

## Agentic Benchmark Round 2: Zero-Identifier Semantic Reads & LSP Write/Refactor (`10` Runs)

After introducing `smg.rename` `{ line? }`, batched `publishDiagnostics`, and the updated 3-tool routing skill (`search` for behavior, `grep` for exact tokens, `execute` for AST/LSP edits), we ran a second paired benchmark across **5 tasks (`10` isolated runs)** specifically designed to test the two gaps left open by Round 1:

1. **Pure-behavioral semantic reads (`S1`–`S3`, `6` runs):** Task prompts contained **zero symbol names, file paths, or code identifiers**—only user-facing behavior across `Codebase A` (`S1`) and `Codebase B` (`S2`, `S3`). Measures whether Hybrid naturally selects `smgrep:search` first without prompt nudging.
2. **Paired TypeScript write & refactor tasks (`W1`–`W2`, `4` runs):** Dispatched on isolated `Codebase A` clones and verified end-to-end with `tsc --noEmit` and `vitest run`:
   - **`W1` (Cross-file refactor):** Rename an exported deduplication helper across `8` production and test files (plus test suite `describe(...)` labels) without modifying unrelated hash helpers or docs.
   - **`W2` (Behavioral discovery + validation fix + regression tests):** Prompt gave zero file paths or symbols; find the maintenance purge helper, trim whitespace-only account IDs (`400` validation error vs. `"all"` vs. trimmed ID), and add `2` regression unit tests.

![Agentic benchmark Round 2: Zero-identifier semantic reads and TS write refactors](../assets/benchmark-agentic-round2.svg)

### Round 2 Aggregate Results

| Slice | Arm | Total wall | Median wall | Turns | Calls (task / total) | Payload KB (task / total) | Fresh input tokens | Cache-read tokens | Output tokens | First-call tool & outcome |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Pure semantic reads (`S1`–`S3`, `6` runs)** | Raw Native | **289.0s** | 101.0s | 46 | **119** / 119 | 787.9 / 787.9 | **499,990** | 2,928,671 | **34,621** | `3/3` shell (`rg`/`find`); `3/3` complete |
| | **SMGrep Hybrid** | 300.0s (+3.8%) | **94.0s** | 46 | 142 / 151 | **735.3 (-6.7%)** / 775.5 | 578,888 (+15.8%) | **2,784,925 (-4.9%)** | 41,164 (+18.9%) | **`3/3` (`100%`) `smgrep:search` first**; `3/3` complete |
| **Write & refactor (`W1`–`W2`, `4` runs)** | Raw Native | 153.0s | 76.5s | **21** | 45 / 45 | 141.9 / 141.9 | **136,653** | 720,358 | 12,924 | `2/2` `tsc` + `vitest` pass |
| | **SMGrep Hybrid** | **150.0s (-2.0%)** | **75.0s** | 22 | **28 (-37.8%)** / 33 | **70.5 (-50.3%)** / 95.7 | 152,999 (+12.0%) | **627,492 (-12.9%)** | **12,693 (-1.8%)** | **`W1` `grep` first, `W2` `search` first**; `2/2` `tsc` + `vitest` pass |

### Round 2 Per-Task Breakdown

| Task | Arm | Wall | Turns | Task calls (ops) | Payload KB (task / total) | Fresh input | Cache-read | Output | Verification note |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| **S1** (`Codebase A` dedup semantics) | Raw | **103.0s** | **17** | **43** (`9` shell, `34` reads) | **234.8** / 234.8 | **189,302** | **993,273** | **12,085** | Complete (`0` errors) |
| | Hybrid | 120.0s | 19 | 57 (`3` search, `14` grep, `12` exec w/ `39` `smg.read`, `28` reads; `+4` meta) | 280.1 / 295.1 | 229,430 | 1,282,193 | 15,482 | Complete (`1` non-existent pkg path probe recovered) |
| **S2** (`Codebase B` stream recovery) | Raw | 101.0s | 15 | 38 (`11` shell, `27` reads) | 246.8 / 246.8 | **117,436** | 981,328 | 12,360 | Complete |
| | **Hybrid** | **86.0s** | **11** | **36** (`3` search, `6` grep, `3` exec, `24` reads; `+4` meta) | **197.3** / 212.3 | 154,959 | **487,753** | **11,559** | Complete (**-50.3%** cache reads, **-14.9%** wall) |
| **S3** (`Codebase B` health & persistence) | Raw | **85.0s** | **14** | **38** (`12` shell, `26` reads) | 306.3 / 306.3 | **193,252** | **954,070** | **10,176** | Complete |
| | Hybrid | 94.0s | 16 | 49 (`4` search, `18` grep, `27` reads; `+1` meta) | **257.9** / 268.1 | 194,499 | 1,014,979 | 14,123 | Complete (`smg.execute` not needed once located) |
| **W1** (`Codebase A` 8-file TS rename) | Raw | **68.0s** | **9** | 26 (`6` shell, `12` reads, `8` edits) | 61.8 / 61.8 | **55,588** | **264,719** | 5,353 | `tsc` + `63/63` vitest pass |
| | **Hybrid** | 76.0s | 12 | **13** (`5` grep, `4` exec [`rename`, `edit`, `diag`, `refs`, `outline`], `1` read, `3` shell; `+4` meta) | **20.1** / 35.1 | 68,458 | 331,214 | **5,098** | `tsc` + `63/63` vitest pass; AST-identical diff (**-67.5%** task KB) |
| **W2** (`Codebase A` validation + tests) | Raw | 85.0s | 12 | 19 (`8` shell, `8` reads, `3` edits) | 80.1 / 80.1 | **81,065** | 455,639 | 7,571 | `tsc` + `25/25` vitest pass |
| | **Hybrid** | **74.0s** | **10** | **15** (`1` search, `1` grep, `4` exec [`outline`x2, `refs`, `read`, `diag`], `4` reads, `2` edits, `3` shell; `+1` meta) | **50.4** / 60.6 | 84,541 | **296,278** | 7,595 | `tsc` + `25/25` vitest pass (**-12.9%** wall, **-37.0%** task KB) |

### Round 2 Takeaways

1. **Routing problem fixed:** On prompts without identifiers (`S1`, `S2`, `S3`, `W2`), Hybrid opened with `smgrep:search` on **4/4 (`100%`)** runs (up from `~5%` overall before), while still choosing `smgrep:grep` first (`1/1`) when the identifier was known (`W1`).
2. **Code Mode write workflows pay off immediately on cross-file refactors (`W1`–`W2`):** Atomic `smg.rename(..., { line })` updated all `8` TypeScript files (`22` bindings) in a single JS step, and `smg.diag` validated all touched files together—cutting task calls by **37.8%**, task payload by **50.3%** (`-67.5%` on `W1`), and cache reads by **12.9%** with **100%** compiler/test parity.
3. **Honest tradeoff on exhaustive non-LSP audits (`S1 v1`, `S3`):** Before the skill refinement, `S1 v1` ran a redundant `smg.repoMap` and duplicated reads across both `smg.read` and native `read_file` (`120.0s`, `280.1 KB`), while `S3` dropped `execute` after discovery (`0` `execute` calls).

### Follow-Up After Hybrid Skill v2 + Multi-Symbol `smg.read(p, string[])` (`Codebase A`, `4` Runs)

To test whether explicit anti-duplication routing (skip `repoMap` after `search` locates targets, never re-read the same slice in both `smg.read` and native `read_file`, let native reads handle full files once located) fixes the `S1 v1` regression, we re-ran `S1` (`S1 v2`, identical prompt) and added a new pure-behavioral cross-layer `Codebase A` query (`S4`, connecting core reconstruction logic, fees/excursions math, server rebuilds, and UI/API persistence—zero identifiers or paths in the prompt):

| Slice / Task | Arm | Wall | Turns | Task calls (ops) | Payload KB (task / total) | Fresh input | Cache-read | Output | Note |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Codebase A` semantic aggregate (`S1 v2` + `S4`, 4 runs)** | Raw Native | 263.0s | 49 | 115 / 115 | 689.3 / 689.3 | 401,938 | 4,546,097 | **30,927** | `1` error (`S4` Raw) |
| | **SMGrep Hybrid v2** | **207.0s (-21.3%)** | **36 (-26.5%)** | **113 (-1.7%)** / 121 | **595.1 (-13.7%)** / 626.9 | **304,737 (-24.2%)** | **3,056,580 (-32.8%)** | 31,109 (+0.6%) | **`0` errors** (`-9.0%` KB incl. meta reads) |
| **S1 v2** (`Codebase A` dedup re-test) | Raw (baseline) | 103.0s | 17 | **43** (`9` shell, `34` reads) | 234.8 / 234.8 | 189,302 | **993,273** | **12,085** | `0` errors |
| | **Hybrid v2** | **84.0s (-18.4%)** | **16** | 46 (`3` search, `6` grep, `2` exec, `35` reads; `+4` meta) | **226.0** / 241.9 | **119,692 (-36.8%)** | 1,075,516 | 12,299 | `0` errors (`-30.0%` wall & `-47.8%` fresh vs `S1 v1`) |
| **S4** (`Codebase A` cross-layer trade lifecycle) | Raw | 160.0s | 32 | 72 (`14` shell, `58` reads) | 454.5 / 454.5 | 212,636 | 3,552,824 | 18,842 | `1` error |
| | **Hybrid v2** | **123.0s (-23.1%)** | **20 (-37.5%)** | **67** (`4` search, `16` grep, `1` exec [`repoMap`], `46` reads; `+4` meta) | **369.1** / 385.0 | **185,045 (-13.0%)** | **1,981,064 (-44.2%)** | **18,810** | `0` errors |

**What changed:** Eliminating redundant `repoMap` calls and double-reads inside `S1 v2` turned a `-16.5%` wall-time loss (`120.0s` vs `103.0s`) into a **`-18.4%` win (`84.0s`)** with **`-36.8%` fewer fresh input tokens**. Across both zero-identifier semantic `Codebase A` tasks combined, Hybrid v2 finished **`21.3%` faster** (`207s` vs `263s`) in **`26.5%` fewer turns** while cutting fresh input tokens by **`24.2%`** and cache-read tokens by **`32.8%`**.
