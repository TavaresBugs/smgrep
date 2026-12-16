# Changelog

## v1.0.0

Initial public release of **SMGrep** (`smgrep`):

- Local hybrid code search engine combining `Qwen3-Embedding-0.6B-GGUF` (via managed `llama-server`) or CPU-only `mxbai-embed-xsmall-v1` with Tantivy BM25 and Weighted RRF (`k = 60`).
- Coherent Tree-sitter chunking (~65 lines) and code-first pre/post hygiene filters.
- Optional opt-in cross-encoder reranking (`jina-reranker-v2-base-multilingual` FP16 ONNX, CUDA EP with CPU fallback; `CC-BY-NC-4.0`) and sensitive `--snippet N` anchor windows.
- `mgrep`-style direct CLI (`smgrep "<query>"`) and built-in deterministic regex mode (`smgrep -r "<pattern>"`).
- Single-tool QuickJS Code Mode MCP server (`smgrep mcp`, `execute` tool with `smg.*` namespace) and on-demand `serena` LSP bridge.
- Multi-workspace loopback daemon with `0600` bearer token auth, idle shutdown timers, secret redaction, and path traversal protection.
