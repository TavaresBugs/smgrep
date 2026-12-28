# SMGrep Phase 1 Benchmark Guide

Single reproducible benchmark harness in [`benchmarks/run.py`](run.py). Do not create ad-hoc scripts in `.workbench/`, `benchmarks/`, or `/tmp/`.

## Surfaces

| Surface         | Invocation                                      | Budget Cap  | Role     |
| :-------------- | :---------------------------------------------- | :---------- | :------- |
| `mcp-cli-24576` | `smgrep mcp --toolset cli-hybrid` -> `cli` tool | `24,576 B`  | Official |
| `brief`         | `smgrep -- "<q1>" ... ["<q4>"]` (warm daemon)   | `16,000 ch` | Official |

`legacy` mode (`--corpus ... --tools ...`) remains intact for the Whisper suite and `make svgs-check`. Product tests and `SMGREP_MAX_OUTPUT_BYTES` continue to enforce custom byte caps (including `9,500 B`).

> **Note on `benchmarks/baselines/main.json`:** That saved baseline (`mcp-cli-24576 = 38.75%` = `155/400`, vs `brief = 75.0%` = `300/400`) is a **pre-parity** snapshot recorded before MCP `cli` flagless `search` adopted `brief.rs` parity. Do not compare it directly against post-parity `mcp-cli-24576` runs.

## Subcommands

All live subcommands of `benchmarks/run.py`:

| Subcommand   | Purpose                                                                                |
| :----------- | :------------------------------------------------------------------------------------- |
| `density`    | Inspect candidate repo static/AST density (no index, no search)                        |
| `setup`      | Clone and checkout pinned repos declared in a suite JSON                               |
| `validate`   | Validate suite schema, SHA-256, symbol leaks, command checks, and exact AST gold spans |
| `eval`       | Run mechanical Phase 1 benchmark (`mcp-cli-24576`, `brief`)                            |
| `compare`    | Diff a candidate summary JSON against a saved baseline JSON (paired 95% CI)            |
| `chart-data` | Build deterministic `chart_data.json` and concrete examples from saved run directories |
| `legacy`     | Original Whisper benchmark (also invoked by passing `--corpus`/`--tools` directly)     |

## Daily Commands

```bash
# 1. Inspect candidate repo density (static files + --no-daemon outline only; NO index/search)
python3 benchmarks/run.py density --candidates-dir /tmp/smgrep-bench-candidates

# 2. Clone and detach pinned commits declared in a frozen suite
python3 benchmarks/run.py setup --suite benchmarks/suite_v1.json --repos-dir /tmp/smgrep-bench-repos

# 3. Validate schema, SHA-256, symbol leaks, command checks, and exact AST gold spans
python3 benchmarks/run.py validate --suite benchmarks/suite_v1.json --repos-dir /tmp/smgrep-bench-repos

# 4. Run mechanical eval (1..4 phrase combinations, optional --env flags)
python3 benchmarks/run.py eval \
  --suite benchmarks/suite_v1.json \
  --repos-dir /tmp/smgrep-bench-repos \
  --all-combinations \
  --env SMGREP_EXP_CHUNK_HEADER=1 \
  --out benchmarks/runs/latest/summary.json \
  --raw-out benchmarks/runs/latest/raw.json

# 5. Diff any candidate summary against a baseline (prints paired 95% CI per function)
python3 benchmarks/run.py compare benchmarks/baselines/main.json benchmarks/runs/latest/summary.json --fail-on-regression

# 6. Build chart_data.json deterministically from saved run directories (no GPU/eval)
python3 benchmarks/run.py chart-data --runs-dir benchmarks/runs/official-v1 --arms base,A,A_leftover --out benchmarks/chart_data.json

# Smoke check only the first N targets per repo (cannot be combined with --save-baseline)
python3 benchmarks/run.py eval --suite benchmarks/suite_v1.json --limit-targets 2 --out benchmarks/runs/smoke/summary.json
```

## Suite Contract (`suite_v1.json` + `suite_v1.sha256`)

- **2 public repos**, pinned full commits, disposable clones only, explicit ignore globs if needed.
- **50 target functions per repo** (100 total), stratified across short (`<=50L`), medium (`51-150L`), and long (`>150L`).
- **4 English query styles per target** with **zero symbol names** leaked: `conversational`, `behavior` (`<=20` words, single idea), `keywords` (`4-7` words), `bug_symptom` (`<=25` words, single symptom). Metrics are reported overall and separately per style.
- **Command checks per repo** inside MCP `cli`: at least one `outline`, `symbol`, `regex`, and `chain` (`&&`-chained batch).
- **Independent review before searching:** a separate agent audits 20 gold targets before freezing `<suite>.sha256` and running the first `eval`.

## Phase 4 Validation Criteria (`suite_v2`)

Pre-registered before running any `index`, `search`, or `eval` on `suite_v2`:

- **Frozen suite:** [`suite_v2.json`](suite_v2.json) (`cargo`, `sqlalchemy`, `prometheus`; `300` targets: `102 short`, `102 medium`, `96 long`; `1,200` English queries; `21` `command_checks`).
- **Frozen SHA-256 ([`suite_v2.sha256`](suite_v2.sha256)):** `4351820d9548fc40d83ab042258ea0fd8643a7503904df0b8641ebe094c2cf38`.
- **Primary decision criterion:** `1` phrase (`k=1`), surface `mcp-cli-24576`, paired 95% CI per function (`benchmarks/run.py compare`).
- **`A` vs `base` (`SMGREP_EXP_CHUNK_HEADER=1`):**
  - `long` (`n=96`): paired 95% CI strictly above zero (`lower_bound > 0.0 pp`).
  - `short` (`n=102`) and `medium` (`n=102`): max loss `-1.0 pp` each (`diff >= -1.0 pp`).
- **`A+sobra` vs `A` (`SMGREP_EXP_LEFTOVER_FILL=1`):**
  - overall (`n=300`): paired 95% CI strictly above zero (`lower_bound > 0.0 pp`).
  - `bytes p50`: at most `+10%` vs `A`.
- **4-phrase guardrail (`k=4`):** neither `A` (vs `base`) nor `A+sobra` (vs `A`) may have fewer `ok_full`.
- **Operational guardrails:** `0` `tool_error`, `0` MCP budget violations, no `command_checks` regression, and never tune engine or search logic from `suite_v2` outputs.
- **Superseded earlier run (`benchmarks/runs/v2/base`):** A `base`-only run completed on `2026-12-28 00:51 -0300` against the pre-audit `suite_v2.json` SHA-256 `b5f8f42581e33500812883d7e18651ae88f90dc97ec9cd3688dd6221886cf587` and stopped before Arm `A` due to runtime. After the 21 post-FIX independent audit fixes updated the frozen SHA-256 to `4351820d9548fc40d83ab042258ea0fd8643a7503904df0b8641ebe094c2cf38`, that run is superseded and must not be reused or mixed with fresh `suite_v2` runs.

## Outcomes & Metrics

Every search `(target, style)` lands in exactly one mutually exclusive bucket:

| Outcome          | Meaning                                                                            |
| :--------------- | :--------------------------------------------------------------------------------- |
| `ok_full`        | 100% of non-blank lines in `[start_line, end_line]` appear in returned code        |
| `cut_partial`    | Some non-blank target lines appear in code, but the function is incomplete         |
| `ref_only`       | Target range/symbol appears only as a pointer (no printed code lines for target)   |
| `wrong_span`     | Target file has printed code or pointers, but a different symbol/span was returned |
| `retrieval_miss` | Target file does not appear in returned code or pointers                           |
| `tool_error`     | Process error, timeout, or MCP protocol/tool error (never dropped)                 |

Also recorded: `critical_ok` (all non-blank lines in `critical_lines` covered), UTF-8 response bytes (`p50`, `p95`, `max`, `total`), warm latency in `ms` (`p50`, `p95`, `max`), truncation count, and MCP budget violations.

## Hygiene Rules

- Never index or search source repos in `--repos-dir`; `eval` copies each repo to a temp dir and verifies `manifest.json` SHA-256 stays unchanged.
- Strip all inherited `SMGREP_*` env vars before every call (pass opt-in flags via `--env KEY=VAL`; set `SMGREP_MAX_OUTPUT_BYTES` only for MCP caps).
- Run strictly one process at a time, after 2 warmup calls per surface.
- Commit compact summaries (`benchmarks/baselines/<tag>.json`) without raw stdout; raw logs stay in gitignored `benchmarks/runs/`.
- Do not modify a frozen suite without re-running all compared arms under a new suite version.
