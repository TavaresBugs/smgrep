# Contributing to SMGrep

Contributions are welcome!

## Development Setup

```bash
git clone https://github.com/TavaresBugs/smgrep.git
cd smgrep
make check   # runs fmt, prettier, typos, cargo deny, cargo audit (requires cargo-audit; run in CI), clippy -D warnings, cargo test, SVG check, and repo hygiene check
```

> **Note:** `llama-server` (from `llama.cpp`) is only required at runtime for real embeddings and indexing; no ONNX Runtime or CUDA SDK is needed to build or run `cargo test --workspace`.

## Pull Request Guidelines

1. Keep changes focused and modular across `smgrep-core`, `smgrep-engine`, `smgrep-sandbox`, `smgrep-mcp`, and `smgrep-cli`.
2. Add or update unit/integration tests for any behavior change (`cargo test --workspace` must pass). A test that needs an external tool is marked `#[ignore = "needs ..."]` and fails when the tool is missing, instead of returning early; CI runs those on Linux with `-- --ignored`.
3. Keep `smgrep-core`, `smgrep-engine`, `smgrep-sandbox`, `smgrep-mcp`, and `smgrep-cli` compatible with Apache-2.0 — do not introduce non-commercial runtime dependencies as required defaults.
4. Ensure all user-facing docs, [docs/CAPABILITIES.md](docs/CAPABILITIES.md), CLI flags, and MCP `EXECUTE_TOOL_DESCRIPTION` remain synchronized with actual implementations (`cargo test -p smgrep-mcp` checks MCP schema bounds and `docs/CAPABILITIES.md` contract parity).

## Regenerating Images

All visual assets live under `docs/images/`:

- **Benchmark charts (`docs/images/benchmark/`):** generated deterministically from `benchmarks/results.json` and `benchmarks/chart_data.json`.
  ```bash
  python3 benchmarks/render_svgs.py
  ```
- **Terminal demos (`docs/images/demos/`):** all demo SVGs are generated deterministically from spec files in `docs/images/demos/specs/*.demo.txt`. Never type or edit captured output by hand; mark omissions explicitly. Capture with the default settings from an index built with them: `env -u SMGREP_EXP_CHUNK_HEADER -u SMGREP_EXP_LEFTOVER_FILL smgrep --no-daemon index --force`.
  ```bash
  python3 scripts/render_demos.py
  ```
- **Static diagrams and logo (`docs/images/logo.svg`, `docs/images/overview.svg`, `docs/images/architecture.svg`)** are versioned directly as SVGs.

CI verifies deterministic output with:

```bash
make svgs-check
```
