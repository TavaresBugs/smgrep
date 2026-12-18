# Benchmarks: SMGrep retrieval quality (Whisper) and coding-agent experiments

Reproducible side-by-side speed and retrieval quality benchmark evaluated on **104 grounded queries** over [`openai/whisper`](https://github.com/openai/whisper) (pinned commit `86098128c0b4f24f0e2aa2994de830614b474227`).

> **100% Local vs. Cloud Separation:** `rg`, `smgrep`, and `ck` execute completely offline on local hardware after one-time model caching. `mgrep` uploads repository files to Mixedbread's hosted cloud store (`mgrep search -s`) and executes queries over network API calls requiring authentication and account credits.

> **What is in this file**
>
> | Section                                                                                                | What it measures                                                                               | Reproducible by you?                                             |
> | :----------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------- | :--------------------------------------------------------------- |
> | [Retrieval quality on Whisper](#visual-summary) (this part)                                            | Does the right file come back? SMGrep vs. `rg`, `ck`, `mgrep`, `104` queries                   | **Yes**, public repo, one script                                 |
> | [Agent experiments](#agent-experiments-does-the-hybrid-tool-surface-help-a-coding-agent) (second half) | Does a coding agent use less context or time with SMGrep's tools than with shell + file reads? | **No**, private repos; aggregated numbers only, one run per cell |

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

| Tool & Mode                                                                      |  Index Time |      Query p50 |   Query p95 |   All 104 R@5 | Semantic (80) |      EN (40) |      PT (40) | Exact D (24) |        MRR@5 |
| :------------------------------------------------------------------------------- | ----------: | -------------: | ----------: | ------------: | ------------: | -----------: | -----------: | -----------: | -----------: |
| **`rg -F`** (`ripgrep 16.0.0`, exact literal)                                    |      `0.0s` |  **`6.47 ms`** |   `7.01 ms` |      `23.08%` |       `0.00%` |       `0.0%` |       `0.0%` | **`100.0%`** |     `0.2308` |
| **`smgrep -r -F`** (parallel `grep-searcher`)                                    |      `0.0s` |      `6.92 ms` |   `7.98 ms` |      `23.08%` |       `0.00%` |       `0.0%` |       `0.0%` | **`100.0%`** |     `0.2212` |
| **`smgrep --lex`** (Tantivy BM25 only)                                           |  `(shared)` |     `13.67 ms` |  `15.47 ms` |      `89.42%` |      `86.25%` |     `100.0%` |      `72.5%` | **`100.0%`** |     `0.7845` |
| **`smgrep` 1-shot CPU** (`mxbai-xsmall`, Apache-2.0)                             | **`0.97s`** | **`19.62 ms`** |  `20.54 ms` |      `94.23%` |      `93.75%` | **`100.0%`** |      `87.5%` |     `95.83%` |     `0.7764` |
| **`smgrep` 1-shot GPU** (`EmbeddingGemma 2 Q8_0 768d`, `Apache-2.0`)             | **`6.86s`** | **`21.41 ms`** |  `29.12 ms` | **`100.00%`** | **`100.00%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.9359`** |
| **`smgrep --rerank --snippet 5`** (Legacy `Qwen3 + Jina FP16`, **CC-BY-NC-4.0**) |    `54.66s` |    `189.13 ms` | `263.33 ms` |      `98.08%` |      `98.75%` | **`100.0%`** |      `97.5%` |     `95.83%` |     `0.9159` |
| **`ck --hybrid`** (`ck 0.8.1`, `bge-small` CPU)                                  |   `722.77s` |    `565.03 ms` | `881.82 ms` |      `77.88%` |      `71.25%` |      `97.5%` |      `45.0%` | **`100.0%`** |     `0.7059` |

### Cloud / Server-Side Tool

| Tool & Mode                                     | Sync / Upload Time |     Query p50 |     Query p95 |  All 104 R@5 | Semantic (80) | EN (40) |      PT (40) | Exact D (24) |        MRR@5 |
| :---------------------------------------------- | -----------------: | ------------: | ------------: | -----------: | ------------: | ------: | -----------: | -----------: | -----------: |
| **`mgrep` 1-shot** (`0.1.13`, Mixedbread Cloud) |            `73.0s` | `1,238.37 ms` | `1,452.47 ms` | **`99.04%`** |  **`98.75%`** | `97.5%` | **`100.0%`** | **`100.0%`** | **`0.9856`** |

> **Note on `mgrep --agentic`:** Executed 7 queries (`7/7` hits, `p50 = 3,412.94 ms`) before failing on query 8 (`q08`) with `403 Your credits are depleted. Request more credits or upgrade your plan.`, so it is excluded from the 104-query accuracy table above. Local `smgrep` modes ran all 104 queries with zero external dependencies or credit limits.

> **Read the `Index Time` column with care.** The tools did not index the same amount of text: `smgrep` indexed `155` chunks (its default noise guard skips `*.tiktoken` vocab tables and heavy notebooks), `mgrep` synced `1,981` and `ck` indexed `10,037`. The `smgrep` noise rules were also tuned while looking at this same corpus. See Key Takeaways, item 4.

---

## Category Breakdown (`R@5` %)

| Tool                                     | `A_short` (26) | `B_specific` (30) | `C_flow` (24) | `D_exact` (24) | `--snippet 5` Critical-Line Hit |
| :--------------------------------------- | -------------: | ----------------: | ------------: | -------------: | ------------------------------: |
| `rg -F`                                  |        `0.00%` |           `0.00%` |       `0.00%` |   **`100.0%`** |                               — |
| `smgrep -r`                              |        `0.00%` |           `0.00%` |       `0.00%` |   **`100.0%`** |                               — |
| `smgrep --lex`                           |       `76.92%` |          `90.00%` |      `91.67%` |   **`100.0%`** |                               — |
| `smgrep` CPU (`mxbai-xsmall`)            |       `92.31%` |          `90.00%` |  **`100.0%`** |       `95.83%` |                               — |
| `smgrep` GPU (`embeddinggemma-2-q8-768`) |   **`100.0%`** |      **`100.0%`** |  **`100.0%`** |   **`100.0%`** |                               — |
| `smgrep --rerank --snippet 5` (legacy)   |       `96.15%` |      **`100.0%`** |  **`100.0%`** |       `95.83%` |                        `60.78%` |
| `ck --hybrid`                            |       `73.08%` |          `70.00%` |      `70.83%` |   **`100.0%`** |                               — |
| `mgrep` (Cloud 1-shot)                   |   **`96.15%`** |      **`100.0%`** |  **`100.0%`** |   **`100.0%`** |                               — |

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

## Agent Experiments: Does the Hybrid Tool Surface Help a Coding Agent?

The Whisper benchmark above measures **retrieval** (does the right file come back?). It does not say whether a coding agent finishes real work with less context or time. The experiments below test that across four stages. Each step exists because the previous one left a gap.

> [!IMPORTANT]
> These runs use two **private** repositories (and `smgrep` itself for the `58`-file Rust CLI micro-benchmarks), so only aggregated numbers and per-run telemetry tables are published and **nobody else can reproduce the private-repo runs**. Unless `n > 1` is shown, each `cli-hybrid` cell is a **single run (`n = 1` per arm)**; run-to-run variance was not measured for those single runs. Read [Limitations](#limitations-read-before-quoting-any-number) before quoting any number.

### Experiments at a glance

| #                | Question                                                                                                                                   | What we ran                                                                                                                            | Runs | Result in one line                                                                                                                                                                                                                                               |
| :--------------- | :----------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------- | ---: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Round 1**   | Does `search` + `grep` + `execute` cut context and time on multi-file investigation tasks?                                                 | 6 read-only tasks, prompts **named** identifiers, repos A (`1,238` files) and B (`930` files)                                          |   12 | Repo A (TypeScript, LSP active): `-39.1%` wall time, `-47.4%` fresh tokens. Repo B (Kotlin/JNI, no LSP): `-34.1%` fresh tokens but `+16.3%` **slower**.                                                                                                          |
| **2. Round 2**   | (a) With **no identifier** in the prompt, does the agent start with `search`? (b) Do `rename` / `diag` / `edit` help on real code changes? | 3 zero-identifier reads (`S1`-`S3`) + 2 TypeScript edits (`W1`-`W2`) checked with `tsc` + `vitest`                                     |   10 | (a) `search` started `3/3` when instructed, but reads tied on time (`+15.8%` fresh). (b) Edits matched correctness with `-37.8%` calls and `-50.3%` payload, tie on wall time.                                                                                   |
| **3. Follow-up** | Round 2 exposed two avoidable mistakes (a useless `repoMap`, files read twice). Does rewriting the skill fix them?                         | `S1` re-run + one new task (`S4`) on repo A (`1,238` files)                                                                            |    4 | Hybrid finished faster on both (`-18.4%`, `-23.1%`). Encouraging, **not proven** (single runs, reused Raw baseline).                                                                                                                                             |
| **4. Exp. 4**    | Does free adoption (`Round 3`) keep Round 1's gains, and how does shipped `--toolset cli-hybrid` compare vs. `Raw`?                        | `Round 3` (`30` runs, `9d8f097`) + prototype `Mini` (`4`) / `Phase 4 v1–v4` (`7`) + **shipped `v5`/`v4` (`4` single runs, `f0478a2`)** |   45 | Free-adoption `Round 3` fell to `-5.1%` fresh (`+1.6%` wall). Shipped `cli-hybrid` `v5`/`v4` had mixed `n = 1` results: `R1` `-2.3%` fresh, `-48.3%` cache, `17 vs 28` turns, `+9.4%` wall; `W2` `+23.0%` fresh, `+37.1%` cache, `17 vs 17` turns, `+7.8%` wall. |

### Setup shared by the experiments

**The arms**

| Arm                        | What the agent may use                                                                                                                                                                                                 |
| :------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Raw Native**             | Built-in tools only: shell (`rg`, `find`, ...), `read_file`, `edit_file`. `smgrep` is forbidden.                                                                                                                       |
| **SMGrep 3-Tool Hybrid**   | `search`, `grep`, `execute` (9 `smg.*` incl. `smg.read`), plus `read_file`/`edit_file`/shell. Forced in Exp. 1–3 (`rg` forbidden); **unforced free adoption** in Round 3.                                              |
| **`--toolset cli-hybrid`** | 2-tool `cli` + lean `execute` (no `smg.read`; opt-in, mixed single-run `n = 1` results). Prototype `Mini` & `Phase 4 v1–v3` still exposed `cli read`; **shipped `v4`/`v5` (`f0478a2`) disables `read`/`read-symbol`**. |

Same model within each paired experiment, fresh conversation, semantic index already built. The telemetry script flags any arm that breaks rule constraints; none did.

**The repositories** (names, paths and symbols are intentionally omitted)

| Repo            | Stack and snapshot reconciliation                                                                                                   | Index                                | LSP available to `smg.refs` / `rename` / `diag`                                                                                      |
| :-------------- | :---------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------- |
| **A (`1,238`)** | Exp. 1–3: TypeScript / Next.js monorepo live working tree (`1,238` tracked + `3` untracked local helper/test files, `5,675` chunks) | `71.2 MB`, `embeddinggemma-2-q8-768` | Yes (TypeScript)                                                                                                                     |
| **A (`1,235`)** | Exp. 4: Clean git checkout `d3efd47` of the same Repo A (`1,235` tracked files, excluding those `3` untracked local files)          | `71.2 MB`, `embeddinggemma-2-q8-768` | Yes (TypeScript)                                                                                                                     |
| **B**           | Android Kotlin / Java + JNI C++ / Rust app, `930` files, `3,042` chunks                                                             | `37.5 MB`, `embeddinggemma-2-q8-768` | No in Round 1 (no Kotlin adapter; `jdtls` / `clangd` were not installed yet), so `smg.refs` failed and the agent fell back to `grep` |
| **Rust CLI**    | CLI/LSP latency micro-benchmarks only: `smgrep` itself at `9d8f097` (`58` Rust files)                                               | `embeddinggemma-2-q8-768`            | `rust-analyzer`                                                                                                                      |

**How to read the columns**

| Column               | Meaning                                                                                                                                                                |
| :------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Wall                 | Seconds from the first to the last step of the run.                                                                                                                    |
| Turns                | Number of model responses.                                                                                                                                             |
| Calls (task / total) | Tool calls. "Task" leaves out the `4`-`5` reads of skill and schema files that a fresh Hybrid agent does once (`~10-15 KB`, called _meta reads_); "total" counts them. |
| Payload KB           | Bytes of tool output handed back to the model (task / total).                                                                                                          |
| Fresh input tokens   | Input tokens **not** served from the prompt cache.                                                                                                                     |
| Cache-read tokens    | Tokens re-read from the cache on every turn; grows with turns times context size.                                                                                      |
| Output tokens        | Tokens the model wrote, including tool arguments.                                                                                                                      |

**Task names**: `A1`-`A3` / `B1`-`B3` = Round 1. `S1`-`S4` = read-only questions with no identifier in the prompt. `W1`-`W2` = code changes. `v1` / `v2` = before / after the skill rewrite in experiment 3.

---

### Experiment 1 (Round 1): named identifiers, read-only

**Need:** check that the hybrid surface saves context on real multi-file investigations.

**What we did:** `6` tasks, each run once per arm (`12` runs). Prompts told the agent which identifiers mattered (a duplicate-detection trace, a shared formatter and its UI consumers, a constant lookup, a managed + native pipeline trace, a retry state machine, a storage repository with threshold constants).

> [!NOTE]
> Because the prompts named identifiers, exact `grep` was the natural first move; only `16` of `296` Hybrid calls (`5.4%`) were `search`. This round says nothing about semantic retrieval quality. Do not compare that `5.4%` with the first-call numbers in experiment 2: it is a share of all calls on a different kind of prompt.

![Agentic benchmark: SMGrep Hybrid vs. Raw Native on two held-out repositories](../assets/benchmark-agentic.svg)

| Slice                       | Arm               |          Total wall | Median wall |           Turns |   Calls (task / total) |      Payload KB (task / total) |   Fresh input tokens |      Cache-read tokens |      Output tokens |
| :-------------------------- | :---------------- | ------------------: | ----------: | --------------: | ---------------------: | -----------------------------: | -------------------: | ---------------------: | -----------------: |
| **All 6 tasks** (`12` runs) | Raw Native        |              820.0s |      105.0s |             119 |              317 / 317 |              2,092.5 / 2,092.5 |            1,445,249 |             11,133,253 |            127,452 |
|                             | **SMGrep Hybrid** | **656.0s (-20.0%)** |      119.0s | **92 (-22.7%)** | **271 (-14.5%)** / 296 | **1,392.1 (-33.5%)** / 1,471.5 | **844,290 (-41.6%)** | **6,464,561 (-41.9%)** |   142,425 (+11.7%) |
| **Repo A** (`3` tasks)      | Raw Native        |              537.0s |      209.0s |              64 |              166 / 166 |              1,127.7 / 1,127.7 |              813,382 |              6,769,562 |             62,077 |
|                             | **SMGrep Hybrid** | **327.0s (-39.1%)** |  **144.0s** | **42 (-34.4%)** | **112 (-32.5%)** / 125 |     **600.1 (-46.8%)** / 640.2 | **427,699 (-47.4%)** | **2,853,510 (-57.8%)** | **61,538 (-0.9%)** |
| **Repo B** (`3` tasks)      | Raw Native        |              283.0s |      103.0s |              55 |              151 / 151 |                  964.8 / 964.8 |              631,867 |              4,363,691 |             65,375 |
|                             | **SMGrep Hybrid** | 329.0s (**+16.3%**) |      106.0s |  **50 (-9.1%)** |      159 (+5.3%) / 171 |     **792.0 (-17.9%)** / 831.3 | **416,591 (-34.1%)** | **3,611,051 (-17.2%)** |    80,887 (+23.7%) |

<details>
<summary>Per-task rows (Round 1)</summary>

| Task (anonymized)                                                | Arm        |       Wall |  Turns | Task calls (breakdown)                                                | Payload KB (task / total) | Fresh input |    Cache-read |     Output | Result                                   |
| :--------------------------------------------------------------- | :--------- | ---------: | -----: | :-------------------------------------------------------------------- | ------------------------: | ----------: | ------------: | ---------: | :--------------------------------------- |
| **A1** Multi-module deduplication and hashing trace              | Raw        |     286.0s |     25 | 83 (`24` shell, `59` reads)                                           |             502.6 / 502.6 |     496,636 |     2,499,483 |     31,972 | Complete (`16` shared basenames)         |
|                                                                  | **Hybrid** | **144.0s** | **16** | **48** (`3` search, `18` grep, `27` execute; `+4` meta)               |         **247.7** / 260.9 | **183,531** | **1,041,920** | **26,787** | Complete (batched `58` `smg.read` calls) |
| **A2** Shared formatter and its UI consumers                     | Raw        |     209.0s |     32 | 76 (`20` shell, `56` reads)                                           |             593.6 / 593.6 |     274,050 |     4,123,133 |     25,373 | Complete (`6/6` consumers)               |
|                                                                  | **Hybrid** | **146.0s** | **19** | **54** (`5` search, `20` grep, `29` execute w/ `8` `refs`; `+5` meta) |         **320.7** / 334.5 | **167,218** | **1,662,468** |     25,954 | Complete (`6/6` consumers)               |
| **A3** Exact constant lookup (control)                           | Raw        |      42.0s |      7 | 7 (`4` shell, `3` reads)                                              |               31.5 / 31.5 |      42,696 |       146,946 |      4,732 | Complete                                 |
|                                                                  | **Hybrid** |  **37.0s** |      7 | 10 (`1` search, `6` grep, `3` execute; `+4` meta)                     |               31.7 / 44.8 |      76,950 |       149,122 |      8,797 | Complete                                 |
| **B1** Managed + native pipeline trace (Kotlin / Java / JNI C++) | Raw        |      73.0s |     13 | 36 (`9` shell, `27` reads)                                            |             264.0 / 264.0 |     212,100 |       812,838 |     23,546 | Complete                                 |
|                                                                  | **Hybrid** |      91.0s |     14 | 58 (`2` search, `34` grep, `11` execute, `11` reads; `+4` meta)       |             282.7 / 295.8 | **135,879** |     1,032,252 |     30,295 | Complete (many sequential `grep` calls)  |
| **B2** Retry / recovery decision machine and its callers         | Raw        |     103.0s |     18 | 35 (`13` shell, `22` reads)                                           |             306.3 / 306.3 |     121,503 |     1,300,033 |     16,354 | Complete                                 |
|                                                                  | **Hybrid** |     106.0s | **16** | 41 (`3` search, `20` grep, `18` execute; `+4` meta)                   |         **189.0** / 202.1 |     129,561 |   **905,996** |     18,624 | Complete                                 |
| **B3** Storage repository, thresholds and call sites             | Raw        |     107.0s |     24 | 80 (`21` shell, `59` reads)                                           |             394.5 / 394.5 |     298,264 |     2,250,820 |     25,475 | Complete                                 |
|                                                                  | **Hybrid** |     132.0s | **20** | **60** (`2` search, `31` grep, `27` execute; `+4` meta)               |         **320.3** / 333.4 | **151,151** | **1,672,803** |     31,968 | Complete                                 |

</details>

**Reading:**

1. **Less context:** batching `smg.outline` and `smg.read` inside `execute` cut returned bytes and fresh tokens in both repos (`-41.6%` fresh tokens overall).
2. **Repo A (LSP active):** `smg.refs` plus batched reads replaced many exploratory file opens, so wall time fell `39.1%`.
3. **Repo B (no LSP): Hybrid was slower (`+16.3%`).** `smg.refs` returned an error, so reference sweeps became many sequential `grep` calls (`34` in `B1`, `31` in `B3`), and the agent wrote more tool arguments (`+23.7%` output tokens).
4. **`A3` (one constant lookup):** a tie. The fixed cost of reading skill and schema files does not pay off on a one-shot lookup; it is spread out over longer sessions.

---

### Experiment 2 (Round 2): no identifiers in the prompt, plus real code edits

**Need:** Round 1 left two questions open. Does the agent still reach for `search` when the prompt contains no names? And do the LSP write tools (`rename`, `diag`, `edit`) help on actual changes?

**What we did (`10` runs):**

| Task | Repo               | What the agent was asked (no file names or symbols given)                                                                                                                                         |
| :--- | :----------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `S1` | A                  | Explain how duplicate trade fills are avoided while identical partial fills stay separate.                                                                                                        |
| `S2` | B                  | Explain how a live stream drop is handled: retry the same source, switch, or give up.                                                                                                             |
| `S3` | B                  | Explain how stream sources are remembered, how a local network outage is kept from blacklisting them, and how recovery works when every source is bad.                                            |
| `W1` | A (isolated clone) | Rename one exported helper across `8` source and test files, including test labels. Checked with `tsc --noEmit` + `vitest` (`63/63`).                                                             |
| `W2` | A (isolated clone) | Find the maintenance reset helper, make it trim whitespace-only account ids (`400` error / `"all"` / trimmed id), and add `2` regression tests. Checked with `tsc --noEmit` + `vitest` (`25/25`). |

(`W1` names a helper, so a `grep` start is expected there; the other four have no names.)

> [!NOTE]
> **What "`search` first" does and does not show.** The Hybrid arm was _told_ to use the smgrep tools and forbidden from shell search. So this round shows how the agent splits work **among** `search`, `grep` and `execute`. It does **not** show that an agent would pick smgrep over `rg` on its own. That question was not tested.

![Agentic benchmark Round 2](../assets/benchmark-agentic-round2.svg)

| Slice                           | Arm           |         Total wall | Median wall |  Turns | Calls (task / total) | Payload KB (task / total) | Fresh input tokens |     Cache-read tokens |      Output tokens | First smgrep call                        |
| :------------------------------ | :------------ | -----------------: | ----------: | -----: | -------------------: | ------------------------: | -----------------: | --------------------: | -----------------: | :--------------------------------------- |
| **Reads** `S1`-`S3` (`3` tasks) | Raw Native    |         **289.0s** |      101.0s |     46 |        **119** / 119 |             787.9 / 787.9 |        **499,990** |             2,928,671 |         **34,621** | n/a (shell `rg` / `find` first in `3/3`) |
|                                 | SMGrep Hybrid |     300.0s (+3.8%) |   **94.0s** |     46 |            142 / 151 | **735.3 (-6.7%)** / 775.5 |   578,888 (+15.8%) | **2,784,925 (-4.9%)** |    41,164 (+18.9%) | `search` in `3/3`                        |
| **Edits** `W1`-`W2` (`2` tasks) | Raw Native    |             153.0s |       76.5s | **21** |              45 / 45 |             141.9 / 141.9 |        **136,653** |               720,358 |             12,924 | n/a                                      |
|                                 | SMGrep Hybrid | **150.0s (-2.0%)** |   **75.0s** |     22 | **28 (-37.8%)** / 33 |  **70.5 (-50.3%)** / 95.7 |   152,999 (+12.0%) |  **627,492 (-12.9%)** | **12,693 (-1.8%)** | `W1`: `grep`; `W2`: `search`             |

<details>
<summary>Per-task rows (Round 2)</summary>

| Task   | Arm         |       Wall |  Turns | Task calls (ops)                                                                                          | Payload KB (task / total) | Fresh input |  Cache-read |     Output | Check                                                           |
| :----- | :---------- | ---------: | -----: | :-------------------------------------------------------------------------------------------------------- | ------------------------: | ----------: | ----------: | ---------: | :-------------------------------------------------------------- |
| **S1** | Raw         | **103.0s** | **17** | **43** (`9` shell, `34` reads)                                                                            |         **234.8** / 234.8 | **189,302** | **993,273** | **12,085** | Complete                                                        |
|        | Hybrid `v1` |     120.0s |     19 | 57 (`3` search, `14` grep, `12` exec w/ `39` `smg.read`, `28` reads; `+4` meta)                           |             280.1 / 295.1 |     229,430 |   1,282,193 |     15,482 | Complete (`1` wrong-path probe, recovered)                      |
| **S2** | Raw         |     101.0s |     15 | 38 (`11` shell, `27` reads)                                                                               |             246.8 / 246.8 | **117,436** |     981,328 |     12,360 | Complete                                                        |
|        | **Hybrid**  |  **86.0s** | **11** | **36** (`3` search, `6` grep, `3` exec, `24` reads; `+4` meta)                                            |         **197.3** / 212.3 |     154,959 | **487,753** | **11,559** | Complete (`-50.3%` cache reads, `-14.9%` wall)                  |
| **S3** | Raw         |  **85.0s** | **14** | **38** (`12` shell, `26` reads)                                                                           |             306.3 / 306.3 | **193,252** | **954,070** | **10,176** | Complete                                                        |
|        | Hybrid      |      94.0s |     16 | 49 (`4` search, `18` grep, `27` reads; `+1` meta)                                                         |         **257.9** / 268.1 |     194,499 |   1,014,979 |     14,123 | Complete (never called `execute`)                               |
| **W1** | Raw         |  **68.0s** |  **9** | 26 (`6` shell, `12` reads, `8` edits)                                                                     |               61.8 / 61.8 |  **55,588** | **264,719** |      5,353 | `tsc` + `63/63` pass                                            |
|        | Hybrid      |      76.0s |     12 | **13** (`5` grep, `4` exec [`rename`, `edit`, `diag`, `refs`, `outline`], `1` read, `3` shell; `+4` meta) |           **20.1** / 35.1 |      68,458 |     331,214 |  **5,098** | `tsc` + `63/63` pass; same code as Raw apart from line wrapping |
| **W2** | Raw         |      85.0s |     12 | 19 (`8` shell, `8` reads, `3` edits)                                                                      |               80.1 / 80.1 |  **81,065** |     455,639 |      7,571 | `tsc` + `25/25` pass                                            |
|        | **Hybrid**  |  **74.0s** | **10** | **15** (`1` search, `1` grep, `4` exec, `4` reads, `2` edits, `3` shell; `+1` meta)                       |           **50.4** / 60.6 |      84,541 | **296,278** |      7,595 | `tsc` + `25/25` pass                                            |

</details>

**Reading:**

1. **Edits are where Code Mode paid off.** One `smg.rename(..., { line })` updated `8` files (`22` edits) and one `smg.diag` checked them together. Result: `-37.8%` calls and `-50.3%` task payload (`-32.6%` if the meta reads are counted), same compiler and test results. Wall time was a tie: `W1` was `11.8%` **slower** with Hybrid, `W2` was `12.9%` faster.
2. **Reads were not a win.** Total time `289s` vs `300s`, `+15.8%` fresh tokens, `+18.9%` output tokens. Only `S2` was clearly better.
3. **What the transcripts show in `S1` and `S3`:** in `S1` the agent ran `smg.repoMap` in its first step next to two `search` calls, and later read some files more than once (for example through `smg.read` and then `read_file`). In `S3` it called `execute` zero times and read large files with `read_file` ranges of `400+` lines, so it paid the cold-start cost without using the batching that saves bytes. These are the two behaviors experiment 3 tries to remove.

---

### Experiment 3 (follow-up): did the skill rewrite fix `S1` and `S3`?

**Need:** the two mistakes above looked like missing guidance, not a tool problem.

**What changed between `v1` and `v2`:**

- **Skill text:** use native `read_file` when the path is known; skip `repoMap` if `search` already found the files; never read the same slice with both `smg.read` and `read_file`; batch `smg.outline` first on large files.
- **Code:** `smg.read(path, ["sym1", "sym2"])` now reads several symbols in one call.

**What we ran (`4` runs, repo A only):** `S1` again with the same prompt, plus one new zero-identifier task `S4` (how raw executions become paired trades, how fees and excursion metrics are computed, and how stored trades and user notes survive imports, deletes and resets).

> [!WARNING]
> The batch `smg.read(path, [..])` was called **0 times** in these runs (checked in the transcripts). Any change here comes from the skill text, not from the new read form. The Raw `S1` row is the **same run** as in Round 2 (it was not repeated).

| Task                  | Arm               |                Wall |           Turns | Task calls (ops)                                                            |  Payload KB (task / total) |          Fresh input |             Cache-read |         Output | Errors |
| :-------------------- | :---------------- | ------------------: | --------------: | :-------------------------------------------------------------------------- | -------------------------: | -------------------: | ---------------------: | -------------: | -----: |
| **S1**                | Raw (Round 2 run) |              103.0s |              17 | 43 (`9` shell, `34` reads)                                                  |              234.8 / 234.8 |              189,302 |            **993,273** |     **12,085** |      0 |
|                       | Hybrid `v1`       |              120.0s |              19 | 57                                                                          |              280.1 / 295.1 |              229,430 |              1,282,193 |         15,482 |      1 |
|                       | **Hybrid `v2`**   |           **84.0s** |          **16** | 46 (`3` search, `6` grep, `2` exec, `35` reads; `+4` meta)                  |          **226.0** / 241.9 |          **119,692** |              1,075,516 |         12,299 |      0 |
| **S4**                | Raw               |              160.0s |              32 | 72 (`14` shell, `58` reads)                                                 |              454.5 / 454.5 |              212,636 |              3,552,824 |         18,842 |      1 |
|                       | **Hybrid `v2`**   |          **123.0s** |          **20** | **67** (`4` search, `16` grep, `1` exec [`repoMap`], `46` reads; `+4` meta) |          **369.1** / 385.0 |          **185,045** |          **1,981,064** |     **18,810** |      0 |
| **`S1` + `S4` total** | Raw               |              263.0s |              49 | 115 / 115                                                                   |              689.3 / 689.3 |              401,938 |              4,546,097 |         30,927 |      1 |
|                       | **Hybrid `v2`**   | **207.0s (-21.3%)** | **36 (-26.5%)** | **113 (-1.7%)** / 121                                                       | **595.1 (-13.7%)** / 626.9 | **304,737 (-24.2%)** | **3,056,580 (-32.8%)** | 31,109 (+0.6%) |      0 |

**Reading:**

1. `S1` improved from `120s` (`v1`) to `84s` (`v2`) and from `229k` to `120k` fresh tokens, and the wrong-path error disappeared. That is consistent with the skill fix, but it is a **single run**; part of it can be run-to-run variation.
2. `S1 v2` against Raw: faster (`-18.4%`) and fewer fresh tokens (`-36.8%`), but **more calls (`+7%`) and more cache reads (`+8.3%`)**. The combined cache-read saving (`-32.8%`) comes mostly from `S4`, where Raw needed `32` turns.
3. `S4` had one failed tool step in Raw and none in Hybrid.

---

### Limitations (read before quoting any number)

- **Single runs in Exp. 1–3, `Mini`, and `Phase 4` (`cli-hybrid`).** Agent runs vary; only `Round 3` (`n = 3` per cell) measured run-to-run variance, where most task metrics overlapped. Single-run differences should be read as directional and exploratory, not established wins.
- **Changing baselines & tool surfaces.** Exp. 1–3 used `Repo A`'s `1,238`-file working tree with forced `3-tool` prompts; `Round 3` (`3-tool`, free adoption) and `cli-hybrid` (`Mini`, `Phase 4`) used clean checkout `d3efd47` (`1,235` tracked files) and different `SKILL.md` / server caps across commits `9d8f097..f0478a2`.
- **Reused baseline.** Raw `S1` in Experiment 3 is the Round 2 run; `CH-R1-Raw` / `CH-W2-Raw` in Experiment 4 serve as the shared `XHigh` baselines across `Phase 4 v1–v5`.
- **No automated grader for read tasks.** Correctness of edit tasks (`W1` / `W2` / `CH-W2-*` / `MINI-W1-*`) is checked by `tsc` and `vitest`; read answers (`A`, `B`, `S`, `R1`–`R3`) used manual or blind rubrics rather than compiler suites.
- **Private repos.** Aggregates and anonymized run tables only; not reproducible by third parties. For reproducible retrieval numbers use the Whisper section above.
- **Cold start is counted unevenly.** In Exp. 1–3, "Task" columns exclude `~10-15 KB` of schema/skill meta-reads; `Exp. 4` reports exact session turns, fresh input tokens, cache-read tokens, `read_file` call counts, wall time, and error counts directly from agent transcripts.

---

## Experiment 4: CLI-Hybrid and Round 3 Evolution

**Need:** Two questions remained after Experiment 3: (1) under **free adoption** (nothing forbidden, `SKILL.md` v2 telling agents to use host `read_file`), do Round 1's token/time gains hold across repetitions? (2) does replacing standalone MCP reads with the `--toolset cli-hybrid` batch locator (`<=150L` cascade auto-inline + native `read_file` + lean `execute`) eliminate multi-turn `grep` bloat and `9,500`-byte truncation retries?

### Final Cli-Hybrid Single Runs

These are the **shipped `--toolset cli-hybrid`** runs (`smgrep` commit `f0478a2`, where standalone `read`/`read-symbol` are disabled in MCP `cli` and `smg.read` is omitted from `execute`), evaluated on clean `Repo A` checkout `d3efd47` (`1,235` tracked files, single run per arm — **exploratory, not statistically established**):

| ID                                     | Toolset                    | `cli read`? | Skill version                   | Model / effort    |   n |  Turns |   Fresh |    Cache-read | `read_file` | Wall time | Errors | Result / Note                                                                                                                                      |
| :------------------------------------- | :------------------------- | :---------- | :------------------------------ | :---------------- | --: | -----: | ------: | ------------: | ----------: | --------: | -----: | :------------------------------------------------------------------------------------------------------------------------------------------------- |
| <a id="exp4-ch-r1-raw"></a>`CH-R1-Raw` | `Raw Native`               | `n/a`       | `none`                          | G4 Hydrogen XHigh |   1 |     28 | 186,799 |     2,659,910 |          56 |   159.0 s |      1 | Multi-file dedup audit (`R1`, shell `rg` + `read_file`)                                                                                            |
| <a id="exp4-ch-r1-v5"></a>`CH-R1-v5`   | **`--toolset cli-hybrid`** | **No**      | **`cli-hybrid v5` (`f0478a2`)** | G4 Hydrogen XHigh |   1 | **17** | 182,587 | **1,374,148** |          43 |   174.0 s |  **0** | **Mixed single run:** `-2.3%` fresh (`182,587 vs 186,799`), `-48.3%` cache, `17 vs 28` turns, `43 vs 56` `read_file`, slower wall (`174s vs 159s`) |
| <a id="exp4-ch-w2-raw"></a>`CH-W2-Raw` | `Raw Native`               | `n/a`       | `none`                          | G4 Hydrogen XHigh |   1 |     17 |  71,946 |       655,268 |          12 |   102.0 s |      0 | Reset helper fix (`W2`, `tsc` + `26/26` Vitest + `5/5` hidden pass)                                                                                |
| <a id="exp4-ch-w2-v4"></a>`CH-W2-v4`   | **`--toolset cli-hybrid`** | **No**      | `cli-hybrid v4` (pre-`f0478a2`) | G4 Hydrogen XHigh |   1 |     17 |  88,510 |       898,288 |          15 |   110.0 s |      1 | **Mixed single run:** `+23.0%` fresh (`88,510 vs 71,946`), `+37.1%` cache (`898,288 vs 655,268`), `17 vs 17` turns, `+8.0 s` wall, gates pass      |

**Reading the final shipped runs honestly (`n = 1` per cell):**

- On multi-file investigation (`CH-R1-v5`), shipped `--toolset cli-hybrid` had **`-2.3%` fresh** (`182,587` vs. `186,799`), **`-48.3%` cache-read** (`1,374,148` vs. `2,659,910`), **`17` vs. `28` turns**, `43` vs. `56` `read_file` calls, `0` vs. `1` error, and slower wall clock (`174.0 s` vs. `159.0 s`, `+9.4%`).
- On the code-editing task (`CH-W2-v4`), both arms finished in `17` turns and passed `tsc` + `26/26` Vitest + `5` hidden acceptance tests, while `cli-hybrid` was worse on fresh tokens (`+23.0%`: `88,510` vs. `71,946`), cache-read tokens (`+37.1%`: `898,288` vs. `655,268`), `read_file` count (`15` vs. `12`), and wall clock (`110.0 s` vs. `102.0 s`, `+7.8%`).

### Historical Prototyping Runs

Early single-run iterations built while evolving `cli-hybrid` (before removing `read`/`read-symbol` from MCP `cli` and landing `v5` partial-path tolerance in `f0478a2`):

| ID                                               | Toolset                           | `cli read`?    | Skill version            | Model / effort     |   n | Turns | Fresh (`NetFresh`) | Cache-read |  `read_file` | Wall time | Errors | Result / Note                                                                                                      |
| :----------------------------------------------- | :-------------------------------- | :------------- | :----------------------- | :----------------- | --: | ----: | -----------------: | ---------: | -----------: | --------: | -----: | :----------------------------------------------------------------------------------------------------------------- |
| <a id="exp4-ch-r1-v1"></a>`CH-R1-v1`             | `cli-hybrid` (early `9.5 KB` cap) | `Yes (in cli)` | `cli-hybrid v1`          | G4 Hydrogen XHigh  |   1 |    38 |            156,029 |  2,831,505 | 0 (`71 smg`) |   205.0 s |      0 | **`+10` turns vs. `CH-R1-Raw` (`38 vs 28`):** `9,500 B` cap chopped `execute` `smg.read` retries; resolved by `v5` |
| <a id="exp4-ch-r1-v2"></a>`CH-R1-v2`             | `cli-hybrid` (prototype)          | `Yes (unused)` | `cli-hybrid v2` (`40L`)  | G4 Hydrogen XHigh  |   1 |    20 |            156,886 |  1,541,291 |           48 |   125.0 s |      1 | Water-filling + `40L` auto-inline prototype                                                                        |
| <a id="exp4-ch-r1-v3"></a>`CH-R1-v3`             | `cli-hybrid` (prototype)          | `Yes (unused)` | `cli-hybrid v3` (`150L`) | G4 Hydrogen XHigh  |   1 |    22 |            158,880 |  2,034,192 |           49 |   143.0 s |      0 | `150L` cascade + multi-path `regex` prototype                                                                      |
| <a id="exp4-ch-r1-v4"></a>`CH-R1-v4`             | `--toolset cli-hybrid`            | `No`           | `cli-hybrid v4`          | G4 Hydrogen XHigh  |   1 |    24 |            169,488 |  2,088,391 |           45 |   152.0 s |      3 | Strict missing-subpath errors before `v5` partial-path tolerance                                                   |
| <a id="exp4-ch-w2-v1"></a>`CH-W2-v1`             | `cli-hybrid` (early `9.5 KB` cap) | `Yes (in cli)` | `cli-hybrid v1`          | G4 Hydrogen XHigh  |   1 |    21 |             82,894 |    870,467 |           14 |   113.0 s |      1 | `tsc` + `26/26` + `5/5` hidden pass (`1` truncation)                                                               |
| <a id="exp4-ch-w2-v2"></a>`CH-W2-v2`             | `cli-hybrid` (prototype)          | `Yes (unused)` | `cli-hybrid v2`          | G4 Hydrogen XHigh  |   1 |    18 |             79,727 |    806,053 |           11 |   130.0 s |      1 | Clean checkout; verify log not captured                                                                            |
| <a id="exp4-ch-w2-v3"></a>`CH-W2-v3`             | `cli-hybrid` (prototype)          | `Yes (unused)` | `cli-hybrid v3`          | G4 Hydrogen XHigh  |   1 |    19 |            149,775 |    782,933 |           14 |   133.0 s |      1 | `tsc` + `26/26` + `5/5` hidden pass                                                                                |
| <a id="exp4-mini-r1-r"></a>`MINI-R1-R`           | `Raw Native`                      | `n/a`          | `none`                   | G4 Hydrogen Medium |   1 |    11 |             57,640 |    328,164 |            9 |    40.0 s |      0 | Short `R1` baseline (`74.0 KB` non-meta payload)                                                                   |
| <a id="exp4-mini-r1-clih"></a>`MINI-R1-CliH`     | `cli-hybrid` (early `v1`)         | `Yes (in cli)` | `cli-hybrid draft`       | G4 Hydrogen Medium |   1 |    12 |  91,053 (`50,509`) |    299,898 |            0 |    40.0 s |      0 | `cli` still exposed `read`/`read-symbol` (`52.2 KB` payload, `+40,544` cache miss, `-8.6%` cache-read)             |
| <a id="exp4-mini-w1-shell"></a>`MINI-W1-Shell`   | `Shell CLI + mcp execute`         | `Yes (OS CLI)` | `none`                   | G4 Hydrogen Medium |   1 |     8 |             40,431 |    149,251 |            1 |    41.0 s |      0 | Rename across `8` TS files (`13.7 KB` non-meta, `tsc` + `63/63` pass)                                              |
| <a id="exp4-mini-w1-mcpcli"></a>`MINI-W1-McpCli` | `cli-hybrid` (early `v1`)         | `Yes (in cli)` | `cli-hybrid draft`       | G4 Hydrogen Medium |   1 |     7 |             36,866 |    135,007 |            0 |    46.0 s |      0 | Rename across `8` TS files (`12.9 KB` non-meta, `-8.8%` fresh, `-9.5%` cache-read, `tsc` + `63/63` pass)           |

### CLI and 58-File Rust Micro-Benchmarks

Measured directly via OS CLI and `execute` on `smgrep` itself at `9d8f097` (`58` Rust files) and clean `Repo A` `d3efd47` (`1,235` TS files) with `embeddinggemma-2-q8-768`:

- **Cold shell vs. warm daemon `search`:** `search --no-daemon -m 5` / ephemeral-sandbox cold start took `1,905–2,396 ms`, vs. **`21.1 ms`** (`58` Rust) and **`28.4 ms`** (`1,235` TS) warm (`~10 ms` for `search --lex`).
- **Unbounded `--content -m 20` vs. regex:** `search --content -m 20` returned `52.1 KB` (`1,313` lines) in Rust and `52.4 KB` (`1,192` lines) in TS (~`70–85%` tail noise). Alternated `smgrep -r "A|B|C|D" -m 30` finished in `5.2 ms` (`58` Rust) and `20.6 ms` (`1,235` TS) with zero embeddings.
- **LSP latency (`execute` on `58` Rust files, `rust-analyzer`):** `smg.refs` took `6,968 ms` (`~7.0 s`) and `smg.diag` took `3,513 ms` (`~3.5 s`), motivating fast alternated `regex` for text sweeps and reserving `execute` for typed LSP operations (`smg.refs`, `smg.rename`, `smg.diag`, `smg.edit`).

### Round 3 Baseline

`30` paired runs (`3` reps x `5` tasks x `2` arms) at `smgrep` `9d8f097` on clean `Repo A` checkout `d3efd47` (`1,235` tracked files, `Gemini 4 Hydrogen XHigh`). Unlike Experiments 1–3, the `3-tool hybrid` arm had **free adoption** (nothing forbidden) and used `SKILL.md` `v2` (`9d8f097`, advising direct host `read_file`). Task IDs are prefixed `R3-` so they do not collide with Experiment 2's `W1`.

| ID                                     | Toolset                        | `cli read`? | Skill version    | Model / effort    |   n | Turns |     Fresh | Cache-read | `read_file` | Wall time | Errors | Result / Note                                                                             |
| :------------------------------------- | :----------------------------- | :---------- | :--------------- | :---------------- | --: | ----: | --------: | ---------: | ----------: | --------: | -----: | :---------------------------------------------------------------------------------------- |
| <a id="exp4-r3-total-raw"></a>`R3-Raw` | `Raw Native` (sum, `15` runs)  | `n/a`       | `none`           | G4 Hydrogen XHigh |  15 |   261 | 1,893,811 | 22,616,437 |         492 | 1,785.0 s |      4 | `6/6` edit gates pass; `2/15` vs `15/15` smgrep adoption                                  |
| <a id="exp4-r3-total"></a>`R3-Total`   | `3-tool hybrid` (sum, `15` r.) | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |  15 |   242 | 1,796,546 | 18,913,033 |         480 | 1,814.0 s |      9 | **`-5.1%` fresh**, `-16.4%` cache-read, `+1.6%` wall; `10/15` read `SKILL.md`, `6/6` pass |

<details>
<summary>Round 3 per-run rows (30 runs: R3-R1 through R3-W2)</summary>

| ID                                     | Toolset         | `cli read`? | Skill version    | Model / effort    |   n | Turns |   Fresh | Cache-read | `read_file` | Wall time | Errors | Result / Note   |
| :------------------------------------- | :-------------- | :---------- | :--------------- | :---------------- | --: | ----: | ------: | ---------: | ----------: | --------: | -----: | :-------------- |
| <a id="exp4-r3-r1-r-1"></a>`R3-R1-R-1` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    21 | 184,360 |  2,261,735 |          61 |   138.0 s |      0 | `8/8` rubric    |
| <a id="exp4-r3-r1-h-1"></a>`R3-R1-H-1` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    20 | 160,816 |  1,998,716 |          59 |   132.0 s |      0 | `8/8` rubric    |
| <a id="exp4-r3-r1-r-2"></a>`R3-R1-R-2` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    36 | 195,585 |  3,930,697 |          69 |   211.0 s |      1 | `8/8` rubric    |
| <a id="exp4-r3-r1-h-2"></a>`R3-R1-H-2` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    21 | 223,656 |  2,468,847 |          77 |   155.0 s |      1 | `8/8` rubric    |
| <a id="exp4-r3-r1-r-3"></a>`R3-R1-R-3` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    23 | 219,880 |  2,807,448 |          69 |   139.0 s |      0 | `8/8` rubric    |
| <a id="exp4-r3-r1-h-3"></a>`R3-R1-H-3` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    19 | 159,658 |  1,751,476 |          53 |   130.0 s |      1 | `8/8` rubric    |
| <a id="exp4-r3-r2-r-1"></a>`R3-R2-R-1` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    21 | 187,739 |  2,159,276 |          47 |   202.0 s |      0 | `8/10` rubric   |
| <a id="exp4-r3-r2-h-1"></a>`R3-R2-H-1` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    22 | 222,982 |  2,826,519 |          56 |   182.0 s |      0 | `9/10` rubric   |
| <a id="exp4-r3-r2-r-2"></a>`R3-R2-R-2` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    26 | 206,265 |  3,379,690 |          60 |   186.0 s |      0 | `9/10` rubric   |
| <a id="exp4-r3-r2-h-2"></a>`R3-R2-H-2` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    19 | 200,663 |  2,463,901 |          61 |   160.0 s |      0 | `8/10` rubric   |
| <a id="exp4-r3-r2-r-3"></a>`R3-R2-R-3` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    25 | 214,237 |  3,469,592 |          70 |   178.0 s |      1 | `9/10` rubric   |
| <a id="exp4-r3-r2-h-3"></a>`R3-R2-H-3` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    20 | 169,500 |  1,948,848 |          60 |   152.0 s |      0 | `8/10` rubric   |
| <a id="exp4-r3-r3-r-1"></a>`R3-R3-R-1` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |     7 |  59,499 |    260,492 |          14 |    59.0 s |      0 | `8/8` rubric    |
| <a id="exp4-r3-r3-h-1"></a>`R3-R3-H-1` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    11 |  96,506 |    580,819 |          17 |   107.0 s |      1 | `8/8` rubric    |
| <a id="exp4-r3-r3-r-2"></a>`R3-R3-R-2` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    12 |  64,955 |    530,495 |          17 |    86.0 s |      0 | `8/8` rubric    |
| <a id="exp4-r3-r3-h-2"></a>`R3-R3-H-2` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    13 |  55,770 |    539,079 |          17 |    71.0 s |      0 | `8/8` rubric    |
| <a id="exp4-r3-r3-r-3"></a>`R3-R3-R-3` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    12 |  63,232 |    502,190 |          14 |    84.0 s |      0 | `8/8` rubric    |
| <a id="exp4-r3-r3-h-3"></a>`R3-R3-H-3` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    11 |  61,214 |    490,980 |          11 |    86.0 s |      0 | `8/8` rubric    |
| <a id="exp4-r3-w1-r-1"></a>`R3-W1-R-1` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    14 | 141,767 |    573,712 |          18 |    92.0 s |      0 | Write gate pass |
| <a id="exp4-r3-w1-h-1"></a>`R3-W1-H-1` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    11 |  72,758 |    370,290 |           5 |    93.0 s |      1 | Write gate pass |
| <a id="exp4-r3-w1-r-2"></a>`R3-W1-R-2` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    11 |  53,854 |    443,293 |          10 |    77.0 s |      0 | Write gate pass |
| <a id="exp4-r3-w1-h-2"></a>`R3-W1-H-2` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    13 |  83,085 |    461,366 |           7 |    84.0 s |      1 | Write gate pass |
| <a id="exp4-r3-w1-r-3"></a>`R3-W1-R-3` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    11 |  50,662 |    408,447 |          11 |    62.0 s |      0 | Write gate pass |
| <a id="exp4-r3-w1-h-3"></a>`R3-W1-H-3` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    13 |  55,382 |    581,179 |          20 |   107.0 s |      1 | Write gate pass |
| <a id="exp4-r3-w2-r-1"></a>`R3-W2-R-1` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    15 | 139,658 |    675,678 |          12 |    92.0 s |      0 | Write gate pass |
| <a id="exp4-r3-w2-h-1"></a>`R3-W2-H-1` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    16 |  81,464 |    751,898 |          12 |   104.0 s |      1 | Write gate pass |
| <a id="exp4-r3-w2-r-2"></a>`R3-W2-R-2` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    13 |  54,792 |    567,079 |           8 |    87.0 s |      1 | Write gate pass |
| <a id="exp4-r3-w2-h-2"></a>`R3-W2-H-2` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    17 |  87,596 |    883,905 |          13 |   126.0 s |      1 | Write gate pass |
| <a id="exp4-r3-w2-r-3"></a>`R3-W2-R-3` | `Raw Native`    | `n/a`       | `none`           | G4 Hydrogen XHigh |   1 |    14 |  57,326 |    646,613 |          12 |    92.0 s |      1 | Write gate pass |
| <a id="exp4-r3-w2-h-3"></a>`R3-W2-H-3` | `3-tool hybrid` | `n/a`       | `v2` (`9d8f097`) | G4 Hydrogen XHigh |   1 |    16 |  65,496 |    795,210 |          12 |   125.0 s |      1 | Write gate pass |

</details>

### Addendum H3: Shell `smgrep cli` Cascade vs. Shell No-Cascade vs. MCP `cli` (Exploratory, `n = 1`, Inconclusive)

**Scope and binary provenance:** Exploratory single-run check (`n = 1` per arm, **inconclusive**) testing whether exposing the cascade engine via an experimental OS subcommand (`smgrep cli "<batch>"`, built on top of `86a7d97` in the `exp/h3-cli-cascade` working tree with deterministic byte-for-byte parity later verified in [`mcp_cli_matches_shell_cli_direct_byte_for_byte_e2e`](../crates/smgrep-mcp/tests/mcp_stdio_e2e.rs)) behaves comparably to MCP `cli`. All `3` arms ran **in parallel** on clean `Repo A` `d3efd47` (`1,235` tracked files, `embeddinggemma-2-q8-768`) sharing an already-warm daemon (`Gemini 4 Hydrogen XHigh`, `SMGREP_MAX_OUTPUT_BYTES=9500` in both cascade arms, `R1` prompt body, arm-specific usage instructions rather than identical word-for-word preambles).

| ID                                 | Tool surface                                   | Cap       | Model / effort    |   n | Turns |   Fresh | Cache-read | `smgrep` calls | `read_file` | Task payload | Wall time | Errors | Result / Note                                                                                                           |
| :--------------------------------- | :--------------------------------------------- | :-------- | :---------------- | --: | ----: | ------: | ---------: | -------------: | ----------: | -----------: | --------: | -----: | :---------------------------------------------------------------------------------------------------------------------- |
| <a id="exp4-h3-a-r1"></a>`H3-A-R1` | Shell `smgrep` (`search`/`-r`, no cascade)     | default   | G4 Hydrogen XHigh |   1 |    20 | 161,179 |  1,682,711 |             26 |          50 |     325.8 KB |   148.0 s |      0 | Baseline without cascade (`491` words, `26,181` output tok; omitted `seenSignatures` symbol name)                       |
| <a id="exp4-h3-b-r1"></a>`H3-B-R1` | Experimental shell `smgrep cli` (cascade `&&`) | `9,500 B` | G4 Hydrogen XHigh |   1 |    17 | 135,131 |  1,227,000 |             12 |          34 |     264.2 KB |   115.0 s |      0 | `-16.2%` fresh vs `A`, `-27.1%` cache, `-22.3%` wall, `-53.8%` search calls; used `outline` + line-bounded reads        |
| <a id="exp4-h3-c-r1"></a>`H3-C-R1` | MCP `smgrep:cli` (`--toolset cli-hybrid`)      | `9,500 B` | G4 Hydrogen XHigh |   1 |    18 | 162,936 |  1,438,294 |             13 |          38 |     317.2 KB |   133.0 s |      0 | **`+1.1%` fresh vs `A`** (`-14.5%` cache, `-10.1%` wall, `1` `meta_read` `1,236 B`); skipped `outline`, read full files |

**Round 3 `R1` single-arm noise band (`n = 3`, rows [`R3-R1-R-1`](#exp4-r3-r1-r-1)–[`R3-R1-H-3`](#exp4-r3-r1-h-3) above):**

| Round 3 `R1` arm (`n = 3`) | Metric         | Min – Max               | Mean ± SD (`CV`)             | Spread `(max-min)/mean` |
| :------------------------- | :------------- | :---------------------- | :--------------------------- | ----------------------: |
| `R1-R` (`Raw Native`)      | `fresh_in_tok` | `184,360`–`219,880`     | `199,942 ± 18,156` (`9.1%`)  |                 `17.8%` |
| `R1-R` (`Raw Native`)      | `cache_in_tok` | `2,261,735`–`3,930,697` | `3.00M ± 850,973` (`28.4%`)  |                 `55.6%` |
| `R1-R` (`Raw Native`)      | `read_file`    | `61`–`69`               | `66.3 ± 4.6` (`7.0%`)        |                 `12.1%` |
| `R1-R` (`Raw Native`)      | `wall_s`       | `138.0`–`211.0 s`       | `162.7 ± 41.9 s` (`25.7%`)   |                 `44.9%` |
| `R1-H` (`3-tool free`)     | `fresh_in_tok` | `159,658`–`223,656`     | `181,377 ± 36,620` (`20.2%`) |                 `35.3%` |
| `R1-H` (`3-tool free`)     | `cache_in_tok` | `1,751,476`–`2,468,847` | `2.07M ± 364,411` (`17.6%`)  |                 `34.6%` |
| `R1-H` (`3-tool free`)     | `read_file`    | `53`–`77`               | `63.0 ± 12.5` (`19.8%`)      |                 `38.1%` |
| `R1-H` (`3-tool free`)     | `wall_s`       | `130.0`–`155.0 s`       | `139.0 ± 13.9 s` (`10.0%`)   |                 `18.0%` |

**Why H3 is inconclusive (`n = 1`):**

- `H3-C-R1` (with cascade via MCP `cli`) finished **`+1.1%` fresh tokens** vs. `H3-A-R1` (`162,936` vs. `161,179`); only `H3-B-R1` reduced fresh tokens (`135,131`), while both cascade arms reduced search calls (`12` and `13` vs. `26`) and `read_file` calls (`34` and `38` vs. `50`).
- The **`H3-B-R1` vs. `H3-C-R1` gap** (`135,131` vs. `162,936` = **`-17.1%` fresh**, `264.2 KB` vs. `317.2 KB` task payload) occurs on **identical underlying cascade code** and is slightly larger than the observed **`H3-B-R1` vs. `H3-A-R1` delta (`-16.2%`)**. Both fall comfortably inside the single-arm `R1` fresh noise band (`17.8%–35.3%` spread, `9.1%–20.2%` `CV` in Round 3).
- No causal separation between **cascade batching** and **MCP/daemon transport** can be drawn from `n = 1` parallel runs with non-identical preambles. Attributing any token or latency effect is deferred to a future pre-registered **Experiment 5** (`>= 5` runs per arm on held-out tasks, sequential execution in randomized order with isolated/standardized daemon state, identical word-for-word preambles/skills varying only the tool surface, and blind automated identifier-checklist grading). Until then, `smgrep cli` is documented solely as an experimental surface verified by deterministic output parity against MCP `cli`.
