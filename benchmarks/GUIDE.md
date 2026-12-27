# SMGrep Phase 1 Benchmark Guide

Single reproducible benchmark harness in [`benchmarks/run.py`](run.py). Do not create ad-hoc scripts in `.workbench/`, `benchmarks/`, or `/tmp/`.

## Surfaces

| Surface         | Invocation                                       | Budget Cap  | Role      |
| :-------------- | :----------------------------------------------- | :---------- | :-------- |
| `mcp-cli-9500`  | `smgrep mcp --toolset cli-hybrid` -> `cli` tool  | `9,500 B`   | Primary   |
| `mcp-cli-24576` | `smgrep mcp --toolset cli-hybrid` -> `cli` tool  | `24,576 B`  | Primary   |
| `brief`         | `smgrep "<query>"` (warm daemon, default output) | `16,000 ch` | Reference |

`legacy` mode (`--corpus ... --tools ...`) remains intact for the Whisper suite and `make svgs-check`.

## Daily Commands

```bash
# 1. Inspect candidate repo density (static files + --no-daemon outline only; NO index/search)
python3 benchmarks/run.py density --candidates-dir /tmp/smgrep-bench-candidates

# 2. Clone and detach pinned commits declared in a frozen suite
python3 benchmarks/run.py setup --suite benchmarks/suite_v1.json --repos-dir /tmp/smgrep-bench-repos

# 3. Validate schema, SHA-256, symbol leaks, command checks, and exact AST gold spans
python3 benchmarks/run.py validate --suite benchmarks/suite_v1.json --repos-dir /tmp/smgrep-bench-repos

# 4. Run mechanical eval (writes compact summary + optional baseline + raw outputs under runs/)
python3 benchmarks/run.py eval \
  --suite benchmarks/suite_v1.json \
  --repos-dir /tmp/smgrep-bench-repos \
  --out benchmarks/runs/latest/summary.json \
  --raw-out benchmarks/runs/latest/raw.json \
  --baseline benchmarks/baselines/main.json \
  --fail-on-regression

# 5. Diff any candidate summary against a saved baseline (fails if any (target, style) leaves ok_full)
python3 benchmarks/run.py compare benchmarks/baselines/main.json benchmarks/runs/latest/summary.json --fail-on-regression

# Smoke check only the first N targets per repo (cannot be combined with --save-baseline)
python3 benchmarks/run.py eval --suite benchmarks/suite_v1.json --limit-targets 2 --out benchmarks/runs/smoke/summary.json
```

## Suite Contract (`suite_v1.json` + `suite_v1.sha256`)

- **2 public repos**, pinned full commits, disposable clones only, explicit ignore globs if needed.
- **50 target functions per repo** (100 total), stratified across short (`<=50L`), medium (`51-150L`), and long (`>150L`).
- **4 English query styles per target** with **zero symbol names** leaked: `conversational`, `behavior` (`<=20` words, single idea), `keywords` (`4-7` words), `bug_symptom` (`<=25` words, single symptom). Metrics are reported overall and separately per style.
- **Command checks per repo** inside MCP `cli`: at least one `outline`, `symbol`, `regex`, and `chain` (`&&`-chained batch).
- **Independent review before searching:** a separate agent audits 20 gold targets before freezing `<suite>.sha256` and running the first `eval`.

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
- Strip all inherited `SMGREP_*` env vars before every call (setting only `SMGREP_MAX_OUTPUT_BYTES` for MCP caps).
- Run strictly one process at a time, after 2 warmup calls per surface.
- Commit compact summaries (`benchmarks/baselines/<tag>.json`) without raw stdout; raw logs stay in gitignored `benchmarks/runs/`.
- Do not modify a frozen suite without re-running all compared arms under a new suite version.
