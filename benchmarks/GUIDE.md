# Benchmark guide

One harness, [`run.py`](run.py), and one published result, [`results.json`](results.json). [`usage.json`](usage.json) holds the counts of how the way you search changes that result; separate scripts measured it. What the numbers mean is in [docs/BENCHMARK.md](../docs/BENCHMARK.md); ideas that were tried and dropped are in [docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md).

## Repeat the published result

Needs `smgrep` installed, about 1 GB of disk and, on a laptop GPU, about 20 minutes. Use a folder that is not in memory (`/tmp` often is).

```bash
python3 benchmarks/run.py setup --suite benchmarks/suite_v2.json --repos-dir ~/smgrep-bench
python3 benchmarks/run.py eval --suite benchmarks/suite_v2.json --repos-dir ~/smgrep-bench \
  --eval-both --out benchmarks/runs/mine/summary.json --raw-out benchmarks/runs/mine/raw.json
python3 benchmarks/run.py report benchmarks/runs/mine/summary.json --out benchmarks/runs/mine/results.json
```

`eval` removes every `SMGREP_*` variable before it runs, so it always measures the default settings. Add `--repos prometheus` for one project, or `--limit-targets 5` for a quick check.

## Suites

| Suite                            | Projects                            | Functions | Role                                                                                                                                        |
| :------------------------------- | :---------------------------------- | --------: | :------------------------------------------------------------------------------------------------------------------------------------------ |
| [`suite_v2.json`](suite_v2.json) | `cargo`, `sqlalchemy`, `prometheus` |       300 | The published result. Never used to tune the engine                                                                                         |
| [`suite_v1.json`](suite_v1.json) | `typeorm`, `cli`                    |       100 | Development. An easier suite, and the defaults were chosen on it, so scores are higher ([why](../docs/BENCHMARK.md#why-older-notes-say-90)) |

Each function has 4 English descriptions that never contain its full name: a question, a behavior, keywords and a bug symptom. The `.sha256` file next to a suite freezes it. A changed suite is a new version.

## What each search counts as

| Outcome          | Meaning                                            |
| :--------------- | :------------------------------------------------- |
| `ok_full`        | The whole function was printed                     |
| `cut_partial`    | Part of it was printed                             |
| `ref_only`       | It was listed by name and lines, without code      |
| `wrong_span`     | The right file appeared, but not this function     |
| `retrieval_miss` | The file did not appear                            |
| `tool_error`     | Error or timeout. Counted as a miss, never dropped |

The published number is `ok_full`. "Shown or listed" adds `cut_partial` and `ref_only`, because one `smgrep symbol file:name` finishes those.

## Trying an idea

1. Write down what counts as a win before running anything.
2. Put the idea on a branch, behind a temporary variable, and pass it with `--env KEY=VAL`.
3. Measure on `suite_v1` with `eval --eval-both` and compare with `run.py compare <before> <after>`, which prints the 95% interval per function.
4. If it wins, make it the default and delete the variable. If not, delete the code. Either way add a line to [docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md).

`suite_v2` has now been seen. An engine change that is chosen by looking at it needs a new suite before its number can be published.

## Rules

- Never index inside `--repos-dir`; `eval` copies each project to a temporary folder.
- One benchmark at a time, on an idle machine, if you want to quote times.
- Raw outputs stay in `benchmarks/runs/`, which Git ignores.
