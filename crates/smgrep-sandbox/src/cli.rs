//! Closed read-only CLI batch dispatcher (`cli` MCP tool) connected to the warm daemon backend.
//!
//! Parses an explicit, shell-free subset of read-only `smgrep` commands directly against
//! [`SandboxRunner`], preventing OS shell injection, unbounded content dumps, and cross-root escapes.

use crate::{
    execute_outline_flat, execute_status_flat,
    render::{enforce_byte_budget, fence_block, render_compact_output},
    resolve_target_root, DirectGrepOpts, DirectSearchOpts, SandboxRunner, UNAUTHORIZED_ROOT_ERR,
};
use anyhow::{bail, Result};
use smgrep_core::{
    GitDiffOptions, GitRecentOptions, PathFilter, SearchMode, DEFAULT_MAX_OUTPUT_BYTES,
    WORKSPACE_ESCAPE_ERR,
};
use smgrep_engine::repo_map::RepoMapOptions;

pub const MAX_CLI_BATCH_CMDS: usize = 8;

/// Input for [`SandboxRunner::cli_direct`].
#[derive(Debug, Clone, Default)]
pub struct DirectCliOpts {
    pub command: String,
    pub root: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParsedCliCmd {
    Search {
        query: String,
        root: Option<String>,
        paths: Vec<String>,
        mode: SearchMode,
        limit: Option<usize>,
        snippet_lines: Option<usize>,
        content: bool,
        lookup: bool,
        strict: bool,
        inline_max_lines: Option<usize>,
    },
    Regex {
        pattern: String,
        root: Option<String>,
        paths: Vec<String>,
        glob: Option<String>,
        fixed: bool,
        case_insensitive: bool,
        word: bool,
        files_only: bool,
        context: Option<usize>,
        limit: Option<usize>,
        inline_max_lines: Option<usize>,
    },
    Files {
        root: Option<String>,
        path: Option<String>,
        glob: Option<String>,
        limit: Option<usize>,
    },
    Outline {
        root: Option<String>,
        paths: Vec<String>,
    },
    RepoMap {
        root: Option<String>,
        scope: Option<String>,
        max_tokens: Option<usize>,
        max_sigs: Option<usize>,
    },
    Status {
        root: Option<String>,
    },
    Diff {
        root: Option<String>,
        base: Option<String>,
        staged: bool,
        path: Option<String>,
        patch: bool,
        limit: Option<usize>,
    },
    Recent {
        root: Option<String>,
        limit: Option<usize>,
        path: Option<String>,
        files: bool,
    },
}

const BLOCKED_LSP_OR_WRITE_CMDS: &[&str] =
    &["refs", "def", "diag", "rename", "edit", "patch", "hover"];
const BLOCKED_HOST_ONLY_CMDS: &[&str] = &[
    "index", "clean", "trust", "daemon", "verify", "mcp", "doctor", "init",
];
const BLOCKED_READ_CMDS: &[&str] = &["read", "read-symbol", "readSymbol", "read_symbol"];
const KNOWN_SHELL_BINARIES: &[&str] = &[
    "cat", "ls", "find", "rg", "sed", "awk", "head", "tail", "rm", "mv", "cp", "git", "cargo",
    "npm", "pnpm", "yarn", "python", "python3", "bash", "sh", "zsh", "tsc", "vitest", "pytest",
];

fn split_and_tokenize_cli(input: &str) -> Result<Vec<(String, Vec<String>)>> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        bail!("cli: `command` cannot be empty");
    }

    let mut commands: Vec<(String, Vec<String>)> = Vec::new();
    let mut cur_tokens: Vec<String> = Vec::new();
    let mut cur_raw = String::new();
    let mut tok = String::new();
    let mut has_tok = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = trimmed.chars().peekable();

    let flush_tok = |tok: &mut String, has_tok: &mut bool, cur_tokens: &mut Vec<String>| {
        if *has_tok || !tok.is_empty() {
            cur_tokens.push(std::mem::take(tok));
            *has_tok = false;
        }
    };

    let flush_cmd = |cur_tokens: &mut Vec<String>,
                     cur_raw: &mut String,
                     commands: &mut Vec<(String, Vec<String>)>| {
        if !cur_tokens.is_empty() {
            if cur_tokens.first().is_some_and(|t| t == "smgrep") {
                cur_tokens.remove(0);
            }
            if !cur_tokens.is_empty() {
                let raw_label = cur_raw.trim().to_string();
                commands.push((raw_label, std::mem::take(cur_tokens)));
            } else {
                cur_tokens.clear();
            }
        }
        cur_raw.clear();
    };

    while let Some(c) = chars.next() {
        if in_single {
            cur_raw.push(c);
            if c == '\'' {
                in_single = false;
            } else {
                tok.push(c);
                has_tok = true;
            }
            continue;
        }
        if in_double {
            cur_raw.push(c);
            if c == '"' {
                in_double = false;
            } else if c == '\\' {
                if let Some(&next) = chars.peek() {
                    if matches!(next, '"' | '\\') {
                        cur_raw.push(chars.next().unwrap());
                        tok.push(next);
                        has_tok = true;
                        continue;
                    }
                }
                tok.push(c);
                has_tok = true;
            } else {
                tok.push(c);
                has_tok = true;
            }
            continue;
        }

        match c {
            '\'' => {
                in_single = true;
                has_tok = true;
                cur_raw.push(c);
            }
            '"' => {
                in_double = true;
                has_tok = true;
                cur_raw.push(c);
            }
            '\\' => {
                if let Some(next) = chars.next() {
                    cur_raw.push(c);
                    cur_raw.push(next);
                    if next != '\n' {
                        tok.push(next);
                        has_tok = true;
                    }
                }
            }
            '|' | '>' | '<' | '`' => {
                bail!(
                    "MCP cli executes read-only smgrep commands without shell pipes/redirection (`{c}`). Put regex alternation inside quotes (e.g. `regex \"foo|bar\"`) and chain commands with `&&` or newlines."
                );
            }
            '$' if chars.peek() == Some(&'(') => {
                bail!("Command substitution `$(...)` is not allowed in MCP cli.");
            }
            '\n' | ';' => {
                flush_tok(&mut tok, &mut has_tok, &mut cur_tokens);
                flush_cmd(&mut cur_tokens, &mut cur_raw, &mut commands);
            }
            '&' => {
                if chars.peek() == Some(&'&') {
                    chars.next();
                    flush_tok(&mut tok, &mut has_tok, &mut cur_tokens);
                    flush_cmd(&mut cur_tokens, &mut cur_raw, &mut commands);
                } else {
                    bail!("Background operator `&` is not allowed in MCP cli; use `&&` or newlines to sequence commands.");
                }
            }
            w if w.is_ascii_whitespace() => {
                flush_tok(&mut tok, &mut has_tok, &mut cur_tokens);
                cur_raw.push(' ');
            }
            other => {
                tok.push(other);
                has_tok = true;
                cur_raw.push(other);
            }
        }
    }

    if in_single || in_double {
        bail!("Unclosed quote in cli command.");
    }
    flush_tok(&mut tok, &mut has_tok, &mut cur_tokens);
    flush_cmd(&mut cur_tokens, &mut cur_raw, &mut commands);

    if commands.is_empty() {
        bail!("cli: no smgrep subcommands found in `command`");
    }
    if commands.len() > MAX_CLI_BATCH_CMDS {
        bail!(
            "cli: too many chained subcommands ({} > max {MAX_CLI_BATCH_CMDS}); split into smaller batches.",
            commands.len()
        );
    }
    Ok(commands)
}

fn split_flag_eq(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (arg, None),
    }
}

fn next_flag_val<'a>(
    flag: &str,
    inline: Option<&'a str>,
    tokens: &'a [String],
    idx: &mut usize,
) -> Result<&'a str> {
    if let Some(v) = inline {
        return Ok(v);
    }
    *idx += 1;
    tokens
        .get(*idx)
        .map(String::as_str)
        .ok_or_else(|| anyhow::anyhow!("cli: `{flag}` expects a value"))
}

fn next_flag_usize(
    flag: &str,
    inline: Option<&str>,
    tokens: &[String],
    idx: &mut usize,
) -> Result<usize> {
    let raw = next_flag_val(flag, inline, tokens, idx)?;
    raw.parse::<usize>()
        .map_err(|_| anyhow::anyhow!("cli: `{flag}` expected integer, got `{raw}`"))
}

fn parse_cli_tokens(tokens: &[String]) -> Result<ParsedCliCmd> {
    let mut global_root: Option<String> = None;
    let mut cleaned: Vec<String> = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        let (flag, inline) = split_flag_eq(&tokens[i]);
        if flag == "--root" {
            let val = next_flag_val(flag, inline, tokens, &mut i)?;
            global_root = Some(val.to_string());
        } else if flag == "--no-daemon" || flag == "--json" || flag == "--jsonl" {
            // Ignored harmlessly: MCP cli runs against the warm daemon and emits compact Markdown.
        } else {
            cleaned.push(tokens[i].clone());
        }
        i += 1;
    }

    if cleaned.is_empty() {
        bail!("cli: missing subcommand or query");
    }

    let head = cleaned[0].as_str();
    if BLOCKED_LSP_OR_WRITE_CMDS.contains(&head) {
        bail!("`{head}` requires AST/LSP or code mutation: use the `execute` tool instead.");
    }
    if BLOCKED_HOST_ONLY_CMDS.contains(&head) {
        bail!("`{head}` is not exposed in read-only MCP `cli`; run it in a shell if authorized.");
    }
    if BLOCKED_READ_CMDS.contains(&head) {
        bail!("`{head}` is disabled in MCP `cli`: `search` and `regex` already cascade-inline short symbols (<=150L) during lookup; read files directly with the host's native file reader.");
    }

    match head {
        "search" => parse_search_args(&cleaned[1..], global_root),
        "regex" => parse_regex_args(&cleaned[1..], global_root),
        "grep" => parse_regex_args(&cleaned[1..], global_root),
        "files" => parse_files_args(&cleaned[1..], global_root),
        "outline" => parse_outline_args(&cleaned[1..], global_root),
        "repo-map" | "repoMap" | "repo_map" => parse_repo_map_args(&cleaned[1..], global_root),
        "status" => {
            if cleaned.len() > 1 {
                bail!(
                    "cli status: unexpected arguments `{}`",
                    cleaned[1..].join(" ")
                );
            }
            Ok(ParsedCliCmd::Status { root: global_root })
        }
        "diff" => parse_diff_args(&cleaned[1..], global_root),
        "recent" => parse_recent_args(&cleaned[1..], global_root),
        tok if tok.starts_with('-') => {
            let has_rx = cleaned.iter().any(|t| {
                t == "-r"
                    || t == "--regex"
                    || (t.starts_with('-') && !t.starts_with("--") && t.contains('r'))
            });
            if has_rx {
                let mut stripped = Vec::with_capacity(cleaned.len());
                for t in &cleaned {
                    if t == "-r" || t == "--regex" {
                        continue;
                    }
                    if t.starts_with('-') && !t.starts_with("--") && t.contains('r') {
                        let rest: String = t.chars().filter(|&ch| ch != 'r').collect();
                        if rest.len() > 1 {
                            stripped.push(rest);
                        }
                        continue;
                    }
                    stripped.push(t.clone());
                }
                parse_regex_args(&stripped, global_root)
            } else {
                parse_search_args(&cleaned, global_root)
            }
        }
        tok if KNOWN_SHELL_BINARIES.contains(&tok) && cleaned.len() > 1 => {
            bail!(
                "Unknown MCP cli subcommand `{tok}` (no OS shell). Use read-only smgrep subcommands: search, regex, files, outline, repo-map, status, diff, recent."
            );
        }
        _ => parse_search_args(&cleaned, global_root),
    }
}

fn parse_search_args(args: &[String], mut root: Option<String>) -> Result<ParsedCliCmd> {
    let mut query_parts = Vec::new();
    let mut paths = Vec::new();
    let mut mode = SearchMode::Hybrid;
    let mut limit = None;
    let mut snippet_lines = None;
    let mut content = false;
    let mut lookup = false;
    let mut strict = false;
    let mut inline_max_lines = None;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag_eq(&args[i]);
        match flag {
            "--root" => root = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "--path" => paths.push(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "-m" | "--limit" => limit = Some(next_flag_usize(flag, inline, args, &mut i)?),
            "--snippet" => snippet_lines = Some(next_flag_usize(flag, inline, args, &mut i)?),
            "--inline-max" => inline_max_lines = Some(next_flag_usize(flag, inline, args, &mut i)?),
            "--no-inline" => inline_max_lines = Some(0),
            "--mode" => {
                let v = next_flag_val(flag, inline, args, &mut i)?;
                mode = match v {
                    "hybrid" => SearchMode::Hybrid,
                    "sem" => SearchMode::Sem,
                    "lex" => SearchMode::Lex,
                    other => {
                        bail!("cli search: invalid --mode `{other}` (expected hybrid|sem|lex)")
                    }
                };
            }
            "--sem" => mode = SearchMode::Sem,
            "--lex" => mode = SearchMode::Lex,
            "--content" => content = true,
            "--lookup" => lookup = true,
            "--strict" => strict = true,
            "--rerank" | "--json" | "--jsonl" => {}
            "--rerank-top" | "--per-file" => {
                let _ = next_flag_usize(flag, inline, args, &mut i)?;
            }
            unknown if unknown.starts_with('-') => {
                bail!("cli search: unsupported option `{unknown}`");
            }
            pos => query_parts.push(pos.to_string()),
        }
        i += 1;
    }

    let query = query_parts.join(" ").trim().to_string();
    if query.is_empty() {
        bail!("cli search: query cannot be empty");
    }

    Ok(ParsedCliCmd::Search {
        query,
        root,
        paths,
        mode,
        limit,
        snippet_lines,
        content,
        lookup,
        strict,
        inline_max_lines,
    })
}

fn parse_regex_args(args: &[String], mut root: Option<String>) -> Result<ParsedCliCmd> {
    let mut pos = Vec::new();
    let mut paths = Vec::new();
    let mut glob = None;
    let mut fixed = false;
    let mut case_insensitive = false;
    let mut word = false;
    let mut files_only = false;
    let mut context = None;
    let mut limit = None;
    let mut inline_max_lines = None;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag_eq(&args[i]);
        match flag {
            "--root" => root = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "--path" => {
                let raw = next_flag_val(flag, inline, args, &mut i)?;
                for part in raw.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        paths.push(trimmed.to_string());
                    }
                }
            }
            "--glob" => glob = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "-m" | "--limit" => limit = Some(next_flag_usize(flag, inline, args, &mut i)?),
            "-C" | "--context" => context = Some(next_flag_usize(flag, inline, args, &mut i)?),
            "--inline-max" => inline_max_lines = Some(next_flag_usize(flag, inline, args, &mut i)?),
            "--no-inline" => inline_max_lines = Some(0),
            "-F" | "--fixed" | "--fixed-strings" => fixed = true,
            "-i" | "--case-insensitive" => case_insensitive = true,
            "-w" | "--word" | "--word-regexp" => word = true,
            "-l" | "--files-only" | "--files-with-matches" => files_only = true,
            "-n" | "--line-number" => {}
            short if short.starts_with('-') && !short.starts_with("--") && short.len() > 2 => {
                // Handle compact short flags like `-iF`, `-m20`, `-C2`.
                let rest = &short[1..];
                if let Some(num) = rest.strip_prefix('m') {
                    limit = Some(
                        num.parse::<usize>()
                            .map_err(|_| anyhow::anyhow!("cli regex: invalid {short}"))?,
                    );
                } else if let Some(num) = rest.strip_prefix('C') {
                    context = Some(
                        num.parse::<usize>()
                            .map_err(|_| anyhow::anyhow!("cli regex: invalid {short}"))?,
                    );
                } else {
                    for ch in rest.chars() {
                        match ch {
                            'F' => fixed = true,
                            'i' => case_insensitive = true,
                            'w' => word = true,
                            'l' => files_only = true,
                            'n' => {}
                            other => {
                                bail!("cli regex: unsupported short flag `-{other}` in `{short}`")
                            }
                        }
                    }
                }
            }
            unknown if unknown.starts_with('-') => {
                bail!("cli regex: unsupported option `{unknown}`");
            }
            val => pos.push(val.to_string()),
        }
        i += 1;
    }

    if pos.is_empty() {
        bail!("cli regex: missing pattern");
    }
    let pattern = pos.remove(0);
    for trailing in pos {
        for part in trailing.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                paths.push(trimmed.to_string());
            }
        }
    }

    Ok(ParsedCliCmd::Regex {
        pattern,
        root,
        paths,
        glob,
        fixed,
        case_insensitive,
        word,
        files_only,
        context,
        limit,
        inline_max_lines,
    })
}

fn parse_files_args(args: &[String], mut root: Option<String>) -> Result<ParsedCliCmd> {
    let mut path = None;
    let mut glob = None;
    let mut limit = None;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag_eq(&args[i]);
        match flag {
            "--root" => root = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "--path" => path = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "--glob" => glob = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "-m" | "--limit" => limit = Some(next_flag_usize(flag, inline, args, &mut i)?),
            unknown if unknown.starts_with('-') => {
                bail!("cli files: unsupported option `{unknown}`");
            }
            pos if path.is_none() => path = Some(pos.to_string()),
            extra => bail!("cli files: unexpected positional argument `{extra}`"),
        }
        i += 1;
    }
    Ok(ParsedCliCmd::Files {
        root,
        path,
        glob,
        limit,
    })
}

fn parse_outline_args(args: &[String], mut root: Option<String>) -> Result<ParsedCliCmd> {
    let mut paths = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag_eq(&args[i]);
        match flag {
            "--root" => root = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            unknown if unknown.starts_with('-') => {
                bail!("cli outline: unsupported option `{unknown}`");
            }
            p => paths.push(p.to_string()),
        }
        i += 1;
    }
    if paths.is_empty() {
        bail!("cli outline: expected at least one `<path>`");
    }
    Ok(ParsedCliCmd::Outline { root, paths })
}

fn parse_repo_map_args(args: &[String], mut root: Option<String>) -> Result<ParsedCliCmd> {
    let mut scope = None;
    let mut max_tokens = None;
    let mut max_sigs = None;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag_eq(&args[i]);
        match flag {
            "--root" => root = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "--scope" => scope = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "--max-tokens" => max_tokens = Some(next_flag_usize(flag, inline, args, &mut i)?),
            "--max-sigs" => max_sigs = Some(next_flag_usize(flag, inline, args, &mut i)?),
            unknown if unknown.starts_with('-') => {
                bail!("cli repo-map: unsupported option `{unknown}`");
            }
            pos if scope.is_none() => scope = Some(pos.to_string()),
            extra => bail!("cli repo-map: unexpected argument `{extra}`"),
        }
        i += 1;
    }
    Ok(ParsedCliCmd::RepoMap {
        root,
        scope,
        max_tokens,
        max_sigs,
    })
}

fn parse_diff_args(args: &[String], mut root: Option<String>) -> Result<ParsedCliCmd> {
    let mut base = None;
    let mut staged = false;
    let mut path = None;
    let mut patch = false;
    let mut limit = None;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag_eq(&args[i]);
        match flag {
            "--root" => root = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "--base" => base = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "--staged" => staged = true,
            "--path" => path = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "--patch" => patch = true,
            "-m" | "--limit" => limit = Some(next_flag_usize(flag, inline, args, &mut i)?),
            unknown if unknown.starts_with('-') => {
                bail!("cli diff: unsupported option `{unknown}`");
            }
            pos => bail!("cli diff: unexpected positional argument `{pos}`"),
        }
        i += 1;
    }
    Ok(ParsedCliCmd::Diff {
        root,
        base,
        staged,
        path,
        patch,
        limit,
    })
}

fn parse_recent_args(args: &[String], mut root: Option<String>) -> Result<ParsedCliCmd> {
    let mut limit = None;
    let mut path = None;
    let mut files = false;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag_eq(&args[i]);
        match flag {
            "--root" => root = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "--path" => path = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "--files" => files = true,
            "-n" | "-m" | "--limit" => limit = Some(next_flag_usize(flag, inline, args, &mut i)?),
            unknown if unknown.starts_with('-') => {
                bail!("cli recent: unsupported option `{unknown}`");
            }
            pos => bail!("cli recent: unexpected positional argument `{pos}`"),
        }
        i += 1;
    }
    Ok(ParsedCliCmd::Recent {
        root,
        limit,
        path,
        files,
    })
}

fn effective_root(
    runner: &SandboxRunner,
    cmd_root: Option<&str>,
    top_root: Option<&str>,
) -> Result<std::path::PathBuf> {
    let requested = cmd_root.or(top_root);
    resolve_target_root(
        &runner.default_root,
        &runner.config.allowed_roots,
        requested,
    )
}

async fn execute_parsed_cli_cmd(
    runner: &SandboxRunner,
    cmd: ParsedCliCmd,
    top_root: Option<&str>,
    section_budget: usize,
) -> Result<String> {
    match cmd {
        ParsedCliCmd::Search {
            query,
            root,
            paths,
            mode,
            limit,
            snippet_lines,
            content,
            lookup,
            strict,
            inline_max_lines,
        } => {
            let eff_root = effective_root(runner, root.as_deref(), top_root)?;
            let eff_limit = if lookup {
                limit.unwrap_or(3).clamp(1, 6)
            } else if content {
                // Hard cap `--content` in cli batches so agents cannot dump 50+ KB of tail noise.
                limit.unwrap_or(4).clamp(1, 6)
            } else {
                limit.unwrap_or(5).clamp(1, 15)
            };
            let eff_snippet = if content || lookup {
                None
            } else {
                Some(snippet_lines.unwrap_or(3))
            };
            runner
                .search_direct_with_budget(
                    DirectSearchOpts {
                        query,
                        root: Some(eff_root.to_string_lossy().into_owned()),
                        path: PathFilter::from_vec(paths),
                        mode,
                        limit: Some(eff_limit),
                        content,
                        snippet_lines: eff_snippet,
                        strict,
                        lookup,
                        inline_max_lines,
                    },
                    section_budget,
                )
                .await
        }
        ParsedCliCmd::Regex {
            pattern,
            root,
            paths,
            glob,
            fixed,
            case_insensitive,
            word,
            files_only,
            context,
            limit,
            inline_max_lines,
        } => {
            let eff_root = effective_root(runner, root.as_deref(), top_root)?;
            runner
                .grep_direct_with_budget(
                    DirectGrepOpts {
                        pattern: Some(pattern),
                        root: Some(eff_root.to_string_lossy().into_owned()),
                        path: None,
                        paths,
                        glob,
                        fixed,
                        case_insensitive,
                        word,
                        files_only,
                        context,
                        limit: Some(limit.unwrap_or(20).clamp(1, 100)),
                        inline_max_lines,
                    },
                    section_budget,
                )
                .await
        }
        ParsedCliCmd::Files {
            root,
            path,
            glob,
            limit,
        } => {
            let eff_root = effective_root(runner, root.as_deref(), top_root)?;
            runner
                .grep_direct_with_budget(
                    DirectGrepOpts {
                        pattern: None,
                        root: Some(eff_root.to_string_lossy().into_owned()),
                        path,
                        glob,
                        limit: Some(limit.unwrap_or(60).clamp(1, 200)),
                        ..DirectGrepOpts::default()
                    },
                    section_budget,
                )
                .await
        }
        ParsedCliCmd::Outline { root, paths } => {
            let eff_root = effective_root(runner, root.as_deref(), top_root)?;
            let flat = execute_outline_flat(runner.backend.as_ref(), &eff_root, &paths).await?;
            let val = serde_json::to_value(flat)?;
            Ok(render_compact_output(&val, &[], section_budget))
        }
        ParsedCliCmd::RepoMap {
            root,
            scope,
            max_tokens,
            max_sigs,
        } => {
            let eff_root = effective_root(runner, root.as_deref(), top_root)?;
            let res = runner
                .backend
                .repo_map(
                    &eff_root,
                    RepoMapOptions {
                        scope,
                        max_tokens,
                        max_sigs,
                    },
                )
                .await?;
            let (head, rest) = res.text.split_once('\n').unwrap_or((&res.text, ""));
            let formatted = if rest.is_empty() {
                head.to_string()
            } else {
                format!("{head}\n{}", fence_block("text", rest))
            };
            Ok(enforce_byte_budget(formatted, section_budget))
        }
        ParsedCliCmd::Status { root } => {
            let eff_root = effective_root(runner, root.as_deref(), top_root)?;
            let flat = execute_status_flat(runner.backend.as_ref(), &eff_root).await?;
            let val = serde_json::to_value(flat)?;
            Ok(render_compact_output(&val, &[], section_budget))
        }
        ParsedCliCmd::Diff {
            root,
            base,
            staged,
            path,
            patch,
            limit,
        } => {
            let eff_root = effective_root(runner, root.as_deref(), top_root)?;
            let res = runner
                .backend
                .git_diff(
                    &eff_root,
                    GitDiffOptions {
                        base,
                        staged,
                        path,
                        patch,
                        limit: limit.unwrap_or(30),
                    },
                )
                .await?;
            let val = serde_json::to_value(res)?;
            Ok(render_compact_output(&val, &[], section_budget))
        }
        ParsedCliCmd::Recent {
            root,
            limit,
            path,
            files,
        } => {
            let eff_root = effective_root(runner, root.as_deref(), top_root)?;
            let res = runner
                .backend
                .git_recent(
                    &eff_root,
                    GitRecentOptions {
                        limit: limit.unwrap_or(10).clamp(1, 30),
                        path,
                        files,
                    },
                )
                .await?;
            let val = serde_json::to_value(res)?;
            Ok(render_compact_output(&val, &[], section_budget))
        }
    }
}

/// Runs a batch of closed, read-only `smgrep` CLI subcommands against the warm daemon backend.
pub(crate) async fn run_cli_batch(runner: &SandboxRunner, opts: DirectCliOpts) -> Result<String> {
    // Validate top-level root first even if commands override per-subcommand.
    let _ = resolve_target_root(
        &runner.default_root,
        &runner.config.allowed_roots,
        opts.root.as_deref(),
    )?;

    let raw_cmds = split_and_tokenize_cli(&opts.command)?;
    let mut parsed_cmds = Vec::with_capacity(raw_cmds.len());
    for (raw_label, tokens) in raw_cmds {
        let cmd = parse_cli_tokens(&tokens)?;
        parsed_cmds.push((raw_label, cmd));
    }

    let total_budget = runner
        .config
        .max_output_bytes
        .max(1024)
        .min(DEFAULT_MAX_OUTPUT_BYTES.max(runner.config.max_output_bytes));
    let n = parsed_cmds.len();
    if n == 1 {
        let (_, cmd) = parsed_cmds.remove(0);
        return execute_parsed_cli_cmd(runner, cmd, opts.root.as_deref(), total_budget).await;
    }

    let mut sections = Vec::with_capacity(n);
    let mut remaining_budget = total_budget.saturating_sub(n * 40);
    let mut any_ok = false;
    let mut first_nonfatal_err: Option<String> = None;
    let weights: Vec<usize> = parsed_cmds
        .iter()
        .map(|(_, c)| cmd_budget_weight(c))
        .collect();
    for (idx, (label, cmd)) in parsed_cmds.into_iter().enumerate() {
        let remaining_weight: usize = weights[idx..].iter().sum::<usize>().max(1);
        let cmd_budget =
            ((remaining_budget * weights[idx]) / remaining_weight).clamp(1024, total_budget);
        match execute_parsed_cli_cmd(runner, cmd, opts.root.as_deref(), cmd_budget).await {
            Ok(rendered) => {
                any_ok = true;
                remaining_budget = remaining_budget.saturating_sub(rendered.len());
                sections.push((format!("=== [{}/{n}] {label} ===", idx + 1), rendered));
            }
            Err(err) => {
                let msg = err.to_string();
                if is_fatal_cli_batch_error(&msg) {
                    return Err(err);
                }
                if first_nonfatal_err.is_none() {
                    first_nonfatal_err = Some(msg.clone());
                }
                let note = format!("[error] {msg}");
                remaining_budget = remaining_budget.saturating_sub(note.len());
                sections.push((format!("=== [{}/{n}] {label} ===", idx + 1), note));
            }
        }
    }
    if !any_ok {
        bail!(
            "{}",
            first_nonfatal_err.unwrap_or_else(|| "cli batch failed".to_string())
        );
    }

    let body_lens: Vec<usize> = sections.iter().map(|(_, b)| b.len()).collect();
    let raw_total: usize = sections.iter().map(|(h, b)| h.len() + b.len() + 3).sum();
    let joined = if raw_total <= total_budget {
        sections
            .into_iter()
            .map(|(h, b)| format!("{h}\n{b}"))
            .collect::<Vec<_>>()
            .join("\n\n")
    } else {
        let fixed_overhead: usize =
            sections.iter().map(|(h, _)| h.len() + 1).sum::<usize>() + 2 * (n - 1);
        let content_budget = total_budget.saturating_sub(fixed_overhead);
        let caps = allocate_section_budgets(&body_lens, content_budget);
        sections
            .into_iter()
            .zip(caps)
            .map(|((h, b), cap)| {
                let capped = enforce_byte_budget(b, cap);
                format!("{h}\n{capped}")
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    };

    Ok(enforce_byte_budget(joined, total_budget))
}

fn is_fatal_cli_batch_error(msg: &str) -> bool {
    msg.contains(UNAUTHORIZED_ROOT_ERR)
        || msg.contains(WORKSPACE_ESCAPE_ERR)
        || msg.starts_with("Access denied:")
        || msg.starts_with("Invalid workspace")
}

fn cmd_budget_weight(cmd: &ParsedCliCmd) -> usize {
    match cmd {
        ParsedCliCmd::Status { .. } => 1,
        ParsedCliCmd::Files { .. }
        | ParsedCliCmd::Outline { .. }
        | ParsedCliCmd::Diff { .. }
        | ParsedCliCmd::Recent { .. } => 3,
        ParsedCliCmd::Search { .. } | ParsedCliCmd::Regex { .. } | ParsedCliCmd::RepoMap { .. } => {
            10
        }
    }
}

/// Allocates byte budgets across batch sections via water-filling so small outputs
/// keep 100% of their text and leftover slack flows to larger sections up to `total_budget`.
fn allocate_section_budgets(sizes: &[usize], total_budget: usize) -> Vec<usize> {
    let n = sizes.len();
    if n == 0 {
        return Vec::new();
    }
    let mut budgets = vec![0usize; n];
    let mut undecided: Vec<usize> = (0..n).collect();
    let mut remaining = total_budget;

    loop {
        if undecided.is_empty() {
            break;
        }
        let share = remaining / undecided.len();
        let mut locked_any = false;
        let mut next_undecided = Vec::with_capacity(undecided.len());
        for idx in undecided {
            if sizes[idx] <= share {
                budgets[idx] = sizes[idx];
                remaining = remaining.saturating_sub(sizes[idx]);
                locked_any = true;
            } else {
                next_undecided.push(idx);
            }
        }
        undecided = next_undecided;
        if !locked_any {
            let count = undecided.len().max(1);
            let base = remaining / count;
            let extra = remaining % count;
            for (pos, idx) in undecided.into_iter().enumerate() {
                budgets[idx] = (base + usize::from(pos < extra)).max(256);
            }
            break;
        }
    }
    budgets
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_and_parses_batched_cli_commands_preserving_regex_pipes() {
        let raw = r#"
smgrep search "how auth works" --snippet 3 -m 4
smgrep -r "validateToken|verifySession" --path src/ -m 20 && smgrep outline src/auth.ts src/errors.ts
"#;
        let cmds = split_and_tokenize_cli(raw).unwrap();
        assert_eq!(cmds.len(), 3);
        let p0 = parse_cli_tokens(&cmds[0].1).unwrap();
        assert!(matches!(
            p0,
            ParsedCliCmd::Search {
                query,
                limit: Some(4),
                snippet_lines: Some(3),
                ..
            } if query == "how auth works"
        ));
        let p1 = parse_cli_tokens(&cmds[1].1).unwrap();
        assert!(matches!(
            p1,
            ParsedCliCmd::Regex {
                pattern,
                paths,
                limit: Some(20),
                ..
            } if pattern == "validateToken|verifySession" && paths == vec!["src/"]
        ));
        let multi = split_and_tokenize_cli(r#"regex "foo" a.ts b.ts src/"#).unwrap();
        assert!(matches!(
            parse_cli_tokens(&multi[0].1).unwrap(),
            ParsedCliCmd::Regex {
                pattern,
                paths,
                ..
            } if pattern == "foo" && paths == vec!["a.ts", "b.ts", "src/"]
        ));
        let p2 = parse_cli_tokens(&cmds[2].1).unwrap();
        assert!(matches!(
            p2,
            ParsedCliCmd::Outline {
                paths,
                ..
            } if paths == vec!["src/auth.ts", "src/errors.ts"]
        ));
    }

    #[test]
    fn rejects_shell_pipes_redirection_and_write_commands() {
        assert!(split_and_tokenize_cli("search foo | head -n 5").is_err());
        assert!(split_and_tokenize_cli("search foo > out.txt").is_err());
        assert!(split_and_tokenize_cli("search $(cat /etc/passwd)").is_err());

        let cmds = split_and_tokenize_cli("rename src/a.rs foo bar").unwrap();
        let err = parse_cli_tokens(&cmds[0].1).unwrap_err().to_string();
        assert!(err.contains("execute"));

        let cat_cmds = split_and_tokenize_cli("cat /etc/passwd").unwrap();
        let err = parse_cli_tokens(&cat_cmds[0].1).unwrap_err().to_string();
        assert!(err.contains("Unknown MCP cli subcommand"));

        let read_cmds = split_and_tokenize_cli("read src/a.rs 1 50").unwrap();
        let read_err = parse_cli_tokens(&read_cmds[0].1).unwrap_err().to_string();
        assert!(read_err.contains("native file reader"));

        let rsym_cmds = split_and_tokenize_cli("read-symbol src/a.ts foo").unwrap();
        let rsym_err = parse_cli_tokens(&rsym_cmds[0].1).unwrap_err().to_string();
        assert!(rsym_err.contains("native file reader"));

        let no_inline_cmds = split_and_tokenize_cli("regex foo --no-inline").unwrap();
        assert!(matches!(
            parse_cli_tokens(&no_inline_cmds[0].1).unwrap(),
            ParsedCliCmd::Regex {
                inline_max_lines: Some(0),
                ..
            }
        ));
        let cap_inline_cmds = split_and_tokenize_cli("search foo --inline-max 25").unwrap();
        assert!(matches!(
            parse_cli_tokens(&cap_inline_cmds[0].1).unwrap(),
            ParsedCliCmd::Search {
                inline_max_lines: Some(25),
                ..
            }
        ));
    }

    #[test]
    fn waterfill_preserves_small_sections_and_allocates_slack_to_large_section() {
        let caps = allocate_section_budgets(&[300, 400, 900, 2000, 6500], 9200);
        assert_eq!(caps[0..4], [300, 400, 900, 2000]);
        assert_eq!(caps[4], 5600);
    }
}
