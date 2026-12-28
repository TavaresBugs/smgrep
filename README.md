<div align="center">

<img src="docs/images/logo.svg" alt="SMGrep — Local semantic code search for you and your coding agent" width="680" />

[![Status of the automatic checks](https://github.com/TavaresBugs/smgrep/actions/workflows/ci.yml/badge.svg)](https://github.com/TavaresBugs/smgrep/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat)](LICENSE)
[![Built with Rust](https://img.shields.io/badge/built%20with-Rust-orange?style=flat)](Cargo.toml)
[![MCP server included](https://img.shields.io/badge/MCP-server%20included-6E56CF?style=flat)](docs/HOW_TO_USE.md)

</div>

# SMGrep

Find code by what it does, not by its name. Describe it in your own words and SMGrep prints the code of the best files, so you or your coding agent can read the answer right away. The index and the model stay on your machine: no account, no API key, no uploads.

![Terminal: smgrep gets two descriptions and prints the numbered code that does each one](docs/images/demos/hero.svg)

![You or your agent ask, the local index ranks by meaning and by words, and the best code comes back](docs/images/overview.svg)

One command, one answer. See [how it is built](#architecture).

## Quick start

Needs [Rust](https://rustup.rs), or a ready binary from [Releases](https://github.com/TavaresBugs/smgrep/releases/latest). The first use downloads the model once, then it works offline. With an NVIDIA GPU, set up the [GPU model](docs/HOW_TO_USE.md#gpu-setup): it finds the right file far more often.

![Terminal: the commands that install smgrep, index a project and run the first search](docs/images/demos/quick-start.svg)

<details>
<summary>Copy the commands</summary>

```sh
cargo install --locked --git https://github.com/TavaresBugs/smgrep smgrep-cli
cd your-project
smgrep index
smgrep "where do we validate file paths"
```

</details>

To use it from a coding agent, add [a few lines to its instructions](docs/HOW_TO_USE.md#teach-your-agent-when-to-use-it) or connect the [MCP server](docs/HOW_TO_USE.md#5-mcp-server-setup---toolset-cli---with-lsp---toolset-hybrid).

## Features

| Only the paths                                                                            | Exact text, no model                                                                               |
| :---------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------- |
| ![Terminal: a search by meaning that prints only file paths](docs/images/demos/paths.svg) | ![Terminal: an exact text search with the function around each match](docs/images/demos/regex.svg) |
| **The map of a file**                                                                     | **One whole function**                                                                             |
| ![Terminal: the symbols of a file with their line ranges](docs/images/demos/outline.svg)  | ![Terminal: the full code of one function, read by its name](docs/images/demos/symbol.svg)         |

## How to use

Run these inside your project. The [full guide](docs/HOW_TO_USE.md) covers agents, the GPU model, configuration, images and audio.

| Command                            | Does                                                                  |
| :--------------------------------- | :-------------------------------------------------------------------- |
| `smgrep "one part" "another part"` | Prints the code of the 5 best files and lists 10 more (up to 4 parts) |
| `smgrep -o "what it does"`         | Prints only the file paths                                            |
| `smgrep -m 5 "what it does"`       | Prints the 5 best locations, without code                             |
| `smgrep -r "TODO\|FIXME"`          | Searches exact text or regex, no index needed                         |
| `smgrep outline src/main.rs`       | Lists the symbols of a file and their lines                           |
| `smgrep symbol src/auth.ts:login`  | Prints one whole function or type                                     |
| `smgrep doctor`                    | Checks the installation                                               |

## Results

A coding agent answered 10 questions about a codebase twice, once with `grep` and once starting with the default output of SMGrep:

| Measure               |  `grep` |      SMGrep |
| :-------------------- | ------: | ----------: |
| Total tokens          | 690,301 | **424,649** |
| Complete answers      | 10 / 10 |     10 / 10 |
| Commands per question |     2.5 |         1.9 |
| Average time          |  14.7 s |      15.1 s |

That is **38.5% fewer tokens** (95% interval: 21.0% to 53.1%), but no time saved. The agent used the GPU model and was told to start with SMGrep. The test ran on the prototype of this output, which picks the same files.

The model matters. Over 30 questions by meaning, the right file was in the first 5 results 77% of the time with the GPU model and 20% with the CPU default. [Every test, including the ones that failed, and the limits](docs/BENCHMARK.md#agentic-benchmarks).

## Architecture

![The command line, the MCP server and its sandbox use the engine, which reads the index on disk and a local model](docs/images/architecture.svg)

Main dependencies only. More in [Architecture](docs/ARCHITECTURE.md).

| Concern       | How                                                                                | Decision                                                                                                        |
| :------------ | :--------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------- |
| Output        | [Code of 5 files in the first answer](crates/smgrep-engine/src/brief.rs)           | AST-aligned chunks and budget-driven whole-symbol allocation (`MAX_CODE_CHARS = 16,000`) cut extra agent rounds |
| Ranking       | [Meaning + words + optional Qwen3 reranker](crates/smgrep-engine/src/search.rs)    | `Qwen3-Reranker-0.6B-Q8_0` is opt-in (`SMGREP_RERANK=1` / `--rerank`, `4,096` chars)                            |
| Several parts | [The 2 best files of each part go first](crates/smgrep-engine/src/brief.rs)        | One part of the question cannot push out another                                                                |
| Speed         | [A local background process](crates/smgrep-engine/src/daemon/server.rs)            | The model loads once, not on every search                                                                       |
| Exact text    | [Search without index or model](crates/smgrep-engine/src/regex_search.rs)          | When you know the name, loading a model is a waste                                                              |
| Agents        | [MCP tools, with an optional sandbox](crates/smgrep-mcp/src/lib.rs)                | Small scripts can join several steps without access to your disk or network                                     |
| Secrets       | [`.env` files are never indexed or read](crates/smgrep-engine/src/ignore_rules.rs) | Search results end up in an agent's conversation, so secrets must not get there                                 |

## License

[Apache-2.0](LICENSE), including the default embedders and optional `Qwen3-Reranker-0.6B-Q8_0` reranker. See also [Capabilities](docs/CAPABILITIES.md) and [Security](SECURITY.md).
