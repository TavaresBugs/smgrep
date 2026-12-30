<div align="center">

<img src="docs/images/logo.svg" alt="SMGrep — Local semantic code search for you and your coding agent" width="680" />

[![Status of the automatic checks](https://github.com/TavaresBugs/smgrep/actions/workflows/ci.yml/badge.svg)](https://github.com/TavaresBugs/smgrep/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat)](LICENSE)
[![Built with Rust](https://img.shields.io/badge/built%20with-Rust-orange?style=flat)](Cargo.toml)
[![MCP server included](https://img.shields.io/badge/MCP-server%20included-6E56CF?style=flat)](docs/HOW_TO_USE.md)

</div>

# SMGrep

Find code by what it does, not by its name. Describe it in your own words and SMGrep prints the code of the best files, so you or your coding agent can read the answer right away. The index and the model stay on your machine: no account, no API key, no uploads.

![Terminal: smgrep gets a question and a behavior and prints the whole function, with line numbers](docs/images/demos/hero.svg)

![You or your agent ask, the local index ranks by meaning and by words, and the best code comes back](docs/images/overview.svg)

One command, one answer. See [how it is built](#architecture).

## Quick start

Needs [Rust](https://rustup.rs), or a prebuilt binary for Linux (x86-64; the `v2.0.0` one needs glibc 2.38 or newer, such as Ubuntu 24.04 or Debian 13), macOS (Apple silicon) or Windows (x86-64) from [Releases](https://github.com/TavaresBugs/smgrep/releases), and **`llama-server`** from [`llama.cpp`](https://github.com/ggml-org/llama.cpp), which runs the same `EmbeddingGemma 2` model on **both CPU and GPU**:

- **macOS:** `brew install llama.cpp`
- **Linux:** `brew install llama.cpp` or place a prebuilt binary from `llama.cpp` Releases into `~/.cache/smgrep/bin/llama-server` (or `PATH`)
- **Windows:** `winget install ggml.llamacpp` or place a prebuilt binary in `PATH` (or `%USERPROFILE%\.cache\smgrep\bin\llama-server.exe`)

The first index checks for `llama-server`, downloads `EmbeddingGemma 2` once (~296 MB), and then works offline. See [llama-server setup (CPU & GPU)](docs/HOW_TO_USE.md#llama-server-setup-cpu--gpu) for GPU offloading and CPU mode (`SMGREP_LLAMA_NGL=0`).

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

In Claude Code, install the plugin. It tells the agent when to use SMGrep, so you do not have to:

```sh
claude plugin marketplace add TavaresBugs/smgrep
claude plugin install smgrep@smgrep
```

For other agents, add [a few lines to their instructions](docs/HOW_TO_USE.md#teach-your-agent-when-to-use-it) or connect the [MCP server](docs/HOW_TO_USE.md#5-mcp-server-setup).

## Features

| Only the paths                                                                            | Exact text, no model                                                                               |
| :---------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------- |
| ![Terminal: a search by meaning that prints only file paths](docs/images/demos/paths.svg) | ![Terminal: an exact text search with the function around each match](docs/images/demos/regex.svg) |
| **The map of a file**                                                                     | **One whole function**                                                                             |
| ![Terminal: the symbols of a file with their line ranges](docs/images/demos/outline.svg)  | ![Terminal: the full code of one function, read by its name](docs/images/demos/symbol.svg)         |

## How to use

Run these inside your project. The [full guide](docs/HOW_TO_USE.md) covers agents, `llama-server` (CPU & GPU), configuration, images and audio.

| Command                              | Does                                                                                                   |
| :----------------------------------- | :----------------------------------------------------------------------------------------------------- |
| `smgrep "a question" "what it does"` | Prints the code of the best files, then 10 more candidates. Describe the same thing from 2 to 4 angles |
| `smgrep -o "what it does"`           | Prints only the file paths                                                                             |
| `smgrep -m 5 "what it does"`         | Prints the 5 best locations, without code                                                              |
| `smgrep -r "TODO\|FIXME"`            | Searches exact text or regex, no index needed                                                          |
| `smgrep outline src/main.rs`         | Lists the symbols of a file and their lines                                                            |
| `smgrep symbol src/auth.ts:login`    | Prints one whole function or type                                                                      |
| `smgrep doctor`                      | Checks the installation                                                                                |

## Results

You describe a function without naming it. Is the whole function in the first answer? Measured on 300 functions of `cargo`, `sqlalchemy` and `prometheus`, with the settings you get after installing, 68% come back whole with four descriptions and 90% are at least listed by name. How you search changes that a lot:

![From a vague request to the right file: share of functions returned whole](docs/images/benchmark/aim.svg)

1. **Clean:** run `smgrep init` once, so docs, translations and generated files do not compete with your code.
2. **Describe:** say the same thing from 2 to 4 angles. A few loose words miss three times out of four.
3. **Aim:** add `--path` with the folder or the file, if you know it.

- **Long functions are the weak spot.** Over 150 lines, 44% come back whole. `smgrep symbol file:name` prints the rest.
- **A coding agent used 46% fewer tokens than with `grep`** (95% interval: 36% to 53%) and found the right function as often, 12 of 12. Most of that is cached text: the estimated cost fell about 20%.

[Get better results](docs/HOW_TO_USE.md#get-better-results) · [How it was measured, the limits and how to repeat it](docs/BENCHMARK.md) · [What we tried and dropped](docs/EXPERIMENTS.md)

## Architecture

![The command line, the MCP server and its sandbox use the engine, which reads the index on disk and a local model](docs/images/architecture.svg)

Main dependencies only. More in [Architecture](docs/ARCHITECTURE.md).

| Concern       | How                                                                                      | Decision                                                                                                                                                                                                |
| :------------ | :--------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Output        | [Up to 5 code blocks across >=3 files when available](crates/smgrep-engine/src/brief.rs) | AST-aligned chunks and budget-driven whole-symbol allocation (`MAX_CODE_CHARS = 16,000`) cut extra agent rounds                                                                                         |
| Ranking       | [1-shot hybrid EmbeddingGemma 2 + BM25](crates/smgrep-engine/src/search.rs)              | Dense `EmbeddingGemma 2` + Tantivy BM25 joined via weighted RRF (`k = 60`) with docs/data/boilerplate/test hygiene multipliers                                                                          |
| Several parts | [The 2 best files of each part go first](crates/smgrep-engine/src/brief.rs)              | One part of the question cannot push out another                                                                                                                                                        |
| Speed         | [A local background process](crates/smgrep-engine/src/daemon/server.rs)                  | The model loads once, not on every search                                                                                                                                                               |
| Exact text    | [Search without index or model](crates/smgrep-engine/src/regex_search.rs)                | When you know the name, loading a model is a waste                                                                                                                                                      |
| Agents        | [MCP tools, with an optional sandbox](crates/smgrep-mcp/src/lib.rs)                      | Small scripts can join several steps without access to your disk or network                                                                                                                             |
| Secrets       | [Secret files blocked & diffs redacted](crates/smgrep-engine/src/ignore_rules.rs)        | Blocks `.env*` (except `.env.example`/`.sample`/`.template`), SSH keys (`id_rsa`/`id_ed25519`/`id_ecdsa`/`id_dsa`), `.pem`/`.key`/`.p12`/`.pfx`/`.jks`/`.keystore`/`.kdbx`; redacts Git and patch diffs |

## License

[Apache-2.0](LICENSE) (see [NOTICE](NOTICE)), including the default `EmbeddingGemma 2` embedder and optional `mmproj-BF16` multimodal projector (no reranker). See also [Capabilities](docs/CAPABILITIES.md) and [Security](SECURITY.md).
