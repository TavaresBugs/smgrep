# Contributing to SMGrep

Contributions are welcome!

## Development Setup

```bash
git clone https://github.com/TavaresBugs/smgrep.git
cd smgrep
make check   # runs cargo fmt, prettier, typos, cargo deny, clippy -D warnings, cargo test, SVG check, and repo hygiene check
```

> **Note:** Building `smgrep-engine` for the first time invokes `ort-sys`, which downloads prebuilt ONNX Runtime binaries unless configured via environment overrides.

## Pull Request Guidelines

1. Keep changes focused and modular across `smgrep-core`, `smgrep-engine`, `smgrep-sandbox`, `smgrep-mcp`, and `smgrep-cli`.
2. Add or update unit/integration tests for any behavior change (`cargo test --workspace` must pass).
3. Keep `smgrep-core`, `smgrep-engine`, `smgrep-sandbox`, `smgrep-mcp`, and `smgrep-cli` compatible with Apache-2.0 — do not introduce non-commercial runtime dependencies as required defaults.
4. Ensure all user-facing docs, [CAPABILITIES.md](CAPABILITIES.md), CLI flags, and MCP `EXECUTE_TOOL_DESCRIPTION` remain synchronized with actual implementations (`cargo test -p smgrep-mcp` checks MCP schema bounds and `CAPABILITIES.md` contract parity).
