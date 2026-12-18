# Benchmarks: SMGrep retrieval quality (Whisper)

Reproducible side-by-side speed and retrieval quality benchmark evaluated on **104 grounded queries** over [`openai/whisper`](https://github.com/openai/whisper) (pinned commit `86098128c0b4f24f0e2aa2994de830614b474227`).

> **100% Local vs. Cloud Separation:** `rg`, `smgrep`, and `ck` execute completely offline on local hardware after one-time model caching. `mgrep` uploads repository files to Mixedbread's hosted cloud store (`mgrep search -s`) and executes queries over network API calls requiring authentication and account credits.

> **What is in this file**
>
> | Section                                                                                  | What it measures                                                             | Reproducible by you?             |
> | :--------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------- | :------------------------------- |
> | [Retrieval quality on Whisper](#visual-summary)                                          | Does the right file come back? SMGrep vs. `rg`, `ck`, `mgrep`, `104` queries | **Yes**, public repo, one script |
> | [Agentic Benchmarks (Pending Experiment 5)](#agentic-benchmarks-pending-controlled-runs) | End-to-end token cost & wall time in coding-agent runs                       | Private held-out repo; pending   |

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

## Chunking & Boundary-Expansion Ablation (Whisper, 104 Queries)

Controlled comparison on `openai/whisper` (`86098128c0b4f24f0e2aa2994de830614b474227`, `embeddinggemma-2-q8-768` GPU, `104` queries) comparing the default `lines65` index against opt-in `SMGREP_CHUNK_MODE=ast`, contextual `title:` overrides (`path :: Parent.symbol`, **rejected and reverted**), and display-time boundary expansion (`s3_expand_cut`, `<=150L`, skipping container kinds `class`/`impl`/`mod`/`module`/`trait`/`namespace`):

| Configuration                                       |  `R@1` (104) | `R@1` (Sem. 80) |      `MRR@5` | Top-1 Overlap | Top-1 Full `>=95%` |    Top-1 IoU |  Avg Lines |     Chunks / Size |
| :-------------------------------------------------- | -----------: | --------------: | -----------: | ------------: | -----------------: | -----------: | ---------: | ----------------: |
| **`lines65`** (default index)                       | **`89.42%`** |    **`91.25%`** | **`0.9359`** |      `76.92%` |           `55.77%` |     `0.2951` |     `65.2` | `155` / `1.66 MB` |
| `lines65_titled` (`SMGREP_TITLE_CONTEXT`, reverted) |     `88.46%` |        `88.75%` |     `0.9319` |      `74.04%` |           `52.88%` |     `0.3003` |     `65.0` | `155` / `1.65 MB` |
| `ast` (`SMGREP_CHUNK_MODE=ast`, opt-in)             |     `86.54%` |        `87.50%` |     `0.9231` |      `75.00%` |           `40.38%` | **`0.4068`** | **`36.6`** | `222` / `1.91 MB` |
| `ast_titled` (reverted)                             |     `85.58%` |        `85.00%` |     `0.9167` |      `70.19%` |           `36.54%` |     `0.3802` |     `35.1` | `222` / `1.91 MB` |
| `lines65` + `s3_expand_cut` (`<=150L`, offline sim) | **`89.42%`** |    **`91.25%`** | **`0.9359`** |  **`78.85%`** |       **`63.46%`** |     `0.2842` |     `79.9` | `155` / `1.66 MB` |

- **Key caveats (honest limits):**
  - `s3_expand_cut` improves `Full >=95%` from `55.77%` to `63.46%` without hurting `R@1`, but **`36.54%` of Top-1 responses remain incomplete** on multi-function or `>150L` spans. It is a free border-stitch improvement, not a complete fix for function-level selection.
  - Injecting `:: Parent.symbol` into embedding `title:` hurt semantic `R@1` by `-2.50 pp` on both chunkers (while improving literal `D_exact` `R@1` from `83.3%` to `87.5%`), so it was reverted.
  - Shrinking `lines65` chunks down to a single symbol by line overlap (`S1`) or query-token overlap (`S2`) dropped Top-1 overlap from `76.92%` to `54.81%` / `59.62%` (failing on cross-language PT→EN queries) and was discarded.
  - `lines65` stays default and `SMGREP_CHUNK_MODE=ast` remains opt-in for reproducibility; Whisper is a small Python corpus, so large TypeScript/Rust/C# repositories with `>150L` functions and large classes require separate validation.

---

## Agentic Benchmarks (Pending Controlled Runs)

Prior exploratory single-run and mixed-toolset experiments have been removed from this document so surface design choices are anchored only by controlled multi-run measurements. The next pre-registered evaluation will test held-out tasks sequentially across three isolated arms (`>= 5` runs per arm, identical prompts/grading, randomized order):

1. **Raw Native:** shell (`rg`/`find`) + native `read_file`
2. **Pure Search (`mgrep`-style) + Free `read_file`:** `smgrep` returning file paths (`-o`) / compact pointers (`--no-inline`) + `outline` + native `read_file`
3. **Search + Bounded AST Symbols:** `<=150L` cascade auto-inline + multi-file complete AST symbol reads (`symbol path:sym1,sym2`) without full-file dumps
