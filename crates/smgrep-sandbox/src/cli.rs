//! Closed read-only CLI batch dispatcher (`cli` MCP tool) connected to the warm daemon backend.
//!
//! Parses an explicit, shell-free subset of read-only `smgrep` commands directly against
//! [`SandboxRunner`], preventing OS shell injection, unbounded content dumps, and cross-root escapes.

use crate::{
    cascade::{execute_lookup, execute_read_symbols_partial_with_budget, is_unindexed_error},
    execute_outline_flat_with_warning, execute_status_flat,
    render::{enforce_byte_budget, render_compact_output},
    resolve_target_root, DirectGrepOpts, DirectSearchOpts, JsLookupOpts, SandboxRunner,
    UNAUTHORIZED_ROOT_ERR,
};
use anyhow::{bail, Result};
use smgrep_core::{
    PathFilter, SearchMode, SearchOptions, DEFAULT_MAX_OUTPUT_BYTES, WORKSPACE_ESCAPE_ERR,
};
use smgrep_engine::brief::{execute_brief_search, BriefRenderOptions};

pub const MAX_CLI_BATCH_CMDS: usize = 8;

/// Input for [`SandboxRunner::cli_direct`].
#[derive(Debug, Clone, Default)]
pub struct DirectCliOpts {
    pub command: String,
    pub root: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CliToken {
    value: String,
    quoted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParsedCliCmd {
    Search {
        queries: Vec<String>,
        root: Option<String>,
        paths: Vec<String>,
        mode: Option<SearchMode>,
        limit: Option<usize>,
        snippet_lines: Option<usize>,
        files_only: bool,
        content: bool,
        lookup: bool,
        strict: bool,
        inline_max_lines: Option<usize>,
        rerank: bool,
        rerank_top: Option<usize>,
        per_file: Option<usize>,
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
    Symbol {
        root: Option<String>,
        targets: Vec<(String, Vec<String>)>,
        start_line: Option<usize>,
        max_lines: Option<usize>,
    },
    Status {
        root: Option<String>,
    },
}

const BLOCKED_LSP_OR_WRITE_CMDS: &[&str] =
    &["refs", "def", "diag", "rename", "edit", "patch", "hover"];
const BLOCKED_HOST_ONLY_CMDS: &[&str] = &[
    "index", "clean", "trust", "daemon", "verify", "mcp", "doctor", "init", "diff", "recent",
    "repo-map", "repoMap", "repo_map",
];
const BLOCKED_READ_CMDS: &[&str] = &["read", "read-symbol", "readSymbol", "read_symbol"];
const KNOWN_SHELL_BINARIES: &[&str] = &[
    "cat", "ls", "find", "rg", "sed", "awk", "head", "tail", "rm", "mv", "cp", "git", "cargo",
    "npm", "pnpm", "yarn", "python", "python3", "bash", "sh", "zsh", "tsc", "vitest", "pytest",
];

fn split_and_tokenize_cli(input: &str) -> Result<Vec<(String, Vec<CliToken>)>> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        bail!("cli: `command` cannot be empty");
    }

    let mut commands: Vec<(String, Vec<CliToken>)> = Vec::new();
    let mut cur_tokens: Vec<CliToken> = Vec::new();
    let mut cur_raw = String::new();
    let mut tok = String::new();
    let mut has_tok = false;
    let mut tok_quoted = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = trimmed.chars().peekable();

    let flush_tok = |tok: &mut String,
                     has_tok: &mut bool,
                     tok_quoted: &mut bool,
                     cur_tokens: &mut Vec<CliToken>| {
        if *has_tok || !tok.is_empty() {
            cur_tokens.push(CliToken {
                value: std::mem::take(tok),
                quoted: *tok_quoted,
            });
            *has_tok = false;
            *tok_quoted = false;
        }
    };

    let flush_cmd = |cur_tokens: &mut Vec<CliToken>,
                     cur_raw: &mut String,
                     commands: &mut Vec<(String, Vec<CliToken>)>| {
        if !cur_tokens.is_empty() {
            if cur_tokens
                .first()
                .is_some_and(|t| !t.quoted && t.value == "smgrep")
            {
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
                tok_quoted = true;
                cur_raw.push(c);
            }
            '"' => {
                in_double = true;
                has_tok = true;
                tok_quoted = true;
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
                flush_tok(&mut tok, &mut has_tok, &mut tok_quoted, &mut cur_tokens);
                flush_cmd(&mut cur_tokens, &mut cur_raw, &mut commands);
            }
            '&' => {
                if chars.peek() == Some(&'&') {
                    chars.next();
                    flush_tok(&mut tok, &mut has_tok, &mut tok_quoted, &mut cur_tokens);
                    flush_cmd(&mut cur_tokens, &mut cur_raw, &mut commands);
                } else {
                    bail!("Background operator `&` is not allowed in MCP cli; use `&&` or newlines to sequence commands.");
                }
            }
            w if w.is_ascii_whitespace() => {
                flush_tok(&mut tok, &mut has_tok, &mut tok_quoted, &mut cur_tokens);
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
    flush_tok(&mut tok, &mut has_tok, &mut tok_quoted, &mut cur_tokens);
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

fn parse_cli_tokens(tokens: &[CliToken]) -> Result<ParsedCliCmd> {
    let raw_vals: Vec<String> = tokens.iter().map(|t| t.value.clone()).collect();
    let mut global_root: Option<String> = None;
    let mut cleaned: Vec<CliToken> = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        let (flag, inline) = split_flag_eq(&tokens[i].value);
        if !tokens[i].quoted && flag == "--root" {
            let val = next_flag_val(flag, inline, &raw_vals, &mut i)?;
            global_root = Some(val.to_string());
        } else if !tokens[i].quoted
            && (flag == "--no-daemon" || flag == "--json" || flag == "--jsonl")
        {
            // Ignored harmlessly: MCP cli runs against the warm daemon and emits compact Markdown.
        } else {
            cleaned.push(tokens[i].clone());
        }
        i += 1;
    }

    if cleaned.is_empty() {
        bail!("cli: missing subcommand or query");
    }

    let cleaned_vals: Vec<String> = cleaned.iter().map(|t| t.value.clone()).collect();
    let head = cleaned[0].value.as_str();
    if !cleaned[0].quoted {
        if BLOCKED_LSP_OR_WRITE_CMDS.contains(&head) {
            bail!("`{head}` requires AST/LSP or code mutation: use the `execute` tool instead.");
        }
        if BLOCKED_HOST_ONLY_CMDS.contains(&head) {
            bail!("`{head}` is not exposed in `cli`; use git/host shell or `search`/`regex`/`outline`/`symbol`.");
        }
        if head == "read" {
            bail!("`read` is disabled in `cli`: use `symbol path:sym1,sym2` for complete AST symbols (byte-bounded) or host `read_file` for arbitrary ranges.");
        }
        if BLOCKED_READ_CMDS.contains(&head) {
            bail!("Use `symbol path:sym1,sym2` in `cli` for complete AST symbols (byte-bounded), or host `read_file`.");
        }
    }

    if cleaned[0].quoted {
        return parse_search_args(&cleaned, global_root);
    }

    match head {
        "search" => parse_search_args(&cleaned[1..], global_root),
        "regex" | "grep" => parse_regex_args(&cleaned_vals[1..], global_root),
        "files" => parse_files_args(&cleaned_vals[1..], global_root),
        "outline" => parse_outline_args(&cleaned_vals[1..], global_root),
        "symbol" => parse_symbol_args(&cleaned_vals[1..], global_root),
        "status" => {
            if cleaned_vals.len() > 1 {
                bail!(
                    "cli status: unexpected arguments `{}`",
                    cleaned_vals[1..].join(" ")
                );
            }
            Ok(ParsedCliCmd::Status { root: global_root })
        }
        tok if tok.starts_with('-') => {
            let has_rx = cleaned.iter().any(|t| {
                !t.quoted
                    && (t.value == "-r"
                        || t.value == "--regex"
                        || (t.value.starts_with('-')
                            && !t.value.starts_with("--")
                            && t.value.contains('r')))
            });
            if has_rx {
                let mut stripped = Vec::with_capacity(cleaned.len());
                for t in &cleaned {
                    if !t.quoted && (t.value == "-r" || t.value == "--regex") {
                        continue;
                    }
                    if !t.quoted
                        && t.value.starts_with('-')
                        && !t.value.starts_with("--")
                        && t.value.contains('r')
                    {
                        let rest: String = t.value.chars().filter(|&ch| ch != 'r').collect();
                        if rest.len() > 1 {
                            stripped.push(rest);
                        }
                        continue;
                    }
                    stripped.push(t.value.clone());
                }
                parse_regex_args(&stripped, global_root)
            } else {
                parse_search_args(&cleaned, global_root)
            }
        }
        tok if KNOWN_SHELL_BINARIES.contains(&tok) && cleaned.len() > 1 => {
            bail!(
                "Unknown `cli` subcommand `{tok}` (no OS shell). Use read-only smgrep subcommands: search, regex, files, outline, symbol, status."
            );
        }
        _ => parse_search_args(&cleaned, global_root),
    }
}

fn parse_search_args(args: &[CliToken], mut root: Option<String>) -> Result<ParsedCliCmd> {
    let raw_vals: Vec<String> = args.iter().map(|t| t.value.clone()).collect();
    let mut queries = Vec::new();
    let mut unquoted_buf: Vec<String> = Vec::new();
    let mut paths = Vec::new();
    let mut mode: Option<SearchMode> = None;
    let mut limit = None;
    let mut snippet_lines = None;
    let mut content = false;
    let mut files_only = false;
    let mut lookup = false;
    let mut strict = false;
    let mut inline_max_lines = None;
    let mut rerank = false;
    let mut rerank_top = None;
    let mut per_file = None;

    let flush_unquoted = |buf: &mut Vec<String>, queries: &mut Vec<String>| {
        if !buf.is_empty() {
            let joined = buf.join(" ");
            let trimmed = joined.trim();
            if !trimmed.is_empty() {
                queries.push(trimmed.to_string());
            }
            buf.clear();
        }
    };

    let mut i = 0;
    while i < args.len() {
        if args[i].quoted {
            flush_unquoted(&mut unquoted_buf, &mut queries);
            let trimmed = args[i].value.trim();
            if !trimmed.is_empty() {
                queries.push(trimmed.to_string());
            }
            i += 1;
            continue;
        }
        let (flag, inline) = split_flag_eq(&args[i].value);
        match flag {
            "--root" => root = Some(next_flag_val(flag, inline, &raw_vals, &mut i)?.to_string()),
            "--path" => paths.push(next_flag_val(flag, inline, &raw_vals, &mut i)?.to_string()),
            "-m" | "--limit" => limit = Some(next_flag_usize(flag, inline, &raw_vals, &mut i)?),
            "--snippet" => snippet_lines = Some(next_flag_usize(flag, inline, &raw_vals, &mut i)?),
            "--inline-max" => {
                inline_max_lines = Some(next_flag_usize(flag, inline, &raw_vals, &mut i)?)
            }
            "--no-inline" => inline_max_lines = Some(0),
            "--mode" => {
                let v = next_flag_val(flag, inline, &raw_vals, &mut i)?;
                mode = Some(match v {
                    "hybrid" => SearchMode::Hybrid,
                    "sem" => SearchMode::Sem,
                    "lex" => SearchMode::Lex,
                    other => {
                        bail!("cli search: invalid --mode `{other}` (expected hybrid|sem|lex)")
                    }
                });
            }
            "--hybrid" => mode = Some(SearchMode::Hybrid),
            "--sem" => mode = Some(SearchMode::Sem),
            "--lex" => mode = Some(SearchMode::Lex),
            "-o" | "--files-only" => files_only = true,
            "-c" | "--content" => content = true,
            "--lookup" => lookup = true,
            "--strict" => strict = true,
            "--rerank" => rerank = true,
            "--rerank-top" => rerank_top = Some(next_flag_usize(flag, inline, &raw_vals, &mut i)?),
            "--per-file" => per_file = Some(next_flag_usize(flag, inline, &raw_vals, &mut i)?),
            "--json" | "--jsonl" => {}
            unknown if unknown.starts_with('-') => {
                bail!("cli search: unsupported option `{unknown}`");
            }
            pos => unquoted_buf.push(pos.to_string()),
        }
        i += 1;
    }
    flush_unquoted(&mut unquoted_buf, &mut queries);

    if queries.is_empty() {
        bail!("cli search: query cannot be empty");
    }

    Ok(ParsedCliCmd::Search {
        queries,
        root,
        paths,
        mode,
        limit,
        snippet_lines,
        files_only,
        content,
        lookup,
        strict,
        inline_max_lines,
        rerank,
        rerank_top,
        per_file,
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
            "-l" | "-o" | "--files-only" | "--files-with-matches" => files_only = true,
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
                            'l' | 'o' => files_only = true,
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

fn parse_symbol_args(args: &[String], mut root: Option<String>) -> Result<ParsedCliCmd> {
    let mut positional = Vec::new();
    let mut start_line = None;
    let mut max_lines = None;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag_eq(&args[i]);
        match flag {
            "--root" => root = Some(next_flag_val(flag, inline, args, &mut i)?.to_string()),
            "--start-line" => {
                let val = next_flag_usize(flag, inline, args, &mut i)?;
                if val == 0 {
                    bail!("cli symbol: --start-line must be >= 1");
                }
                start_line = Some(val);
            }
            "--max-lines" => {
                max_lines = Some(next_flag_usize(flag, inline, args, &mut i)?.max(1));
            }
            unknown if unknown.starts_with('-') => {
                bail!("cli symbol: unsupported option `{unknown}`");
            }
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }
    let targets = smgrep_core::parse_symbol_targets(&positional)?;
    Ok(ParsedCliCmd::Symbol {
        root,
        targets,
        start_line,
        max_lines,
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
            queries,
            root,
            paths,
            mode,
            limit,
            snippet_lines,
            files_only,
            content,
            lookup,
            strict,
            inline_max_lines,
            rerank,
            rerank_top,
            per_file,
        } => {
            let eff_root = effective_root(runner, root.as_deref(), top_root)?;
            let uses_brief_mode = mode.is_none()
                && limit.is_none()
                && snippet_lines.is_none()
                && !files_only
                && !content
                && !lookup
                && !strict
                && inline_max_lines.is_none()
                && !rerank
                && rerank_top.is_none()
                && per_file.is_none();
            if uses_brief_mode {
                let base_opts = SearchOptions {
                    path: PathFilter::from_vec(paths.clone()),
                    rerank: smgrep_engine::reranker::is_rerank_env_enabled(),
                    ..SearchOptions::default()
                };
                match execute_brief_search(
                    &eff_root,
                    &queries,
                    &base_opts,
                    BriefRenderOptions {
                        max_output_bytes: Some(section_budget),
                    },
                    |text, sem_opts, hyb_opts| {
                        let root_ref = &eff_root;
                        async move {
                            runner
                                .backend
                                .search_pair(root_ref, &text, sem_opts, hyb_opts)
                                .await
                        }
                    },
                )
                .await
                {
                    Ok(rendered) => return Ok(rendered),
                    Err(err) if is_unindexed_error(&err) => {
                        let flat = execute_lookup(
                            runner.backend.as_ref(),
                            &eff_root,
                            &queries.join(" "),
                            JsLookupOpts {
                                limit: Some(5),
                                path: PathFilter::from_vec(paths),
                                root: None,
                            },
                        )
                        .await?;
                        return Ok(render_compact_output(
                            &serde_json::to_value(flat)?,
                            &[],
                            section_budget,
                        ));
                    }
                    Err(err) => return Err(err),
                }
            }

            let eff_limit = if lookup {
                limit.unwrap_or(3).clamp(1, 6)
            } else if files_only {
                limit.unwrap_or(10).clamp(1, 30)
            } else if content {
                // Hard cap `-c`/`--content` in cli batches so agents cannot dump 50+ KB of tail noise.
                limit.unwrap_or(4).clamp(1, 6)
            } else {
                limit.unwrap_or(5).clamp(1, 15)
            };
            let eff_snippet = if content || lookup || files_only {
                None
            } else {
                snippet_lines.filter(|&n| n > 0)
            };
            runner
                .search_direct_with_budget(
                    DirectSearchOpts {
                        query: queries.join(" "),
                        root: Some(eff_root.to_string_lossy().into_owned()),
                        path: PathFilter::from_vec(paths),
                        mode: mode.unwrap_or(SearchMode::Hybrid),
                        limit: Some(eff_limit),
                        content,
                        snippet_lines: eff_snippet,
                        files_only,
                        strict,
                        lookup,
                        inline_max_lines,
                        rerank,
                        rerank_top,
                        per_file,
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
            let (flat, warning) =
                execute_outline_flat_with_warning(runner.backend.as_ref(), &eff_root, &paths)
                    .await?;
            let val = serde_json::to_value(flat)?;
            let logs: Vec<String> = warning.into_iter().collect();
            Ok(render_compact_output(&val, &logs, section_budget))
        }
        ParsedCliCmd::Symbol {
            root,
            targets,
            start_line,
            max_lines,
        } => {
            let eff_root = effective_root(runner, root.as_deref(), top_root)?;
            let total_targets: usize = targets.iter().map(|(_, s)| s.len()).sum();
            let hint = if total_targets == 1 { start_line } else { None };
            let mut all_results = Vec::new();
            let mut warnings = Vec::new();
            let mut remaining_budget = section_budget;
            let mut targets_iter = targets.into_iter();
            while let Some((path, syms)) = targets_iter.next() {
                if remaining_budget == 0 {
                    let mut skipped = vec![format!("{path}:{}", syms.join(","))];
                    for (rem_path, rem_syms) in targets_iter {
                        skipped.push(format!("{rem_path}:{}", rem_syms.join(",")));
                    }
                    warnings.push(format!(
                        "Stopped symbol batch: output budget ({section_budget} bytes) reached; skipped: {}",
                        skipped.join(", ")
                    ));
                    break;
                }
                let (mut part, errs) = execute_read_symbols_partial_with_budget(
                    runner.backend.as_ref(),
                    &eff_root,
                    &path,
                    &syms,
                    hint,
                    max_lines,
                    remaining_budget,
                )
                .await?;
                let consumed: usize = part
                    .iter()
                    .map(|res| res.content.len().saturating_add(96))
                    .sum();
                remaining_budget = remaining_budget.saturating_sub(consumed);
                all_results.append(&mut part);
                for err_msg in errs {
                    if is_fatal_cli_batch_error(&err_msg) {
                        bail!("{err_msg}");
                    }
                    warnings.push(err_msg);
                }
            }
            if all_results.is_empty() && !warnings.is_empty() {
                bail!("{}", warnings.join("; "));
            }
            let val = serde_json::to_value(all_results)?;
            Ok(render_compact_output(&val, &warnings, section_budget))
        }
        ParsedCliCmd::Status { root } => {
            let eff_root = effective_root(runner, root.as_deref(), top_root)?;
            let flat = execute_status_flat(runner.backend.as_ref(), &eff_root).await?;
            let val = serde_json::to_value(flat)?;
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
    let header_reserve: usize = parsed_cmds
        .iter()
        .enumerate()
        .map(|(i, (lbl, _))| format!("[{}/{n}] {lbl}\n", i + 1).len() + 2)
        .sum();
    let mut remaining_budget = total_budget.saturating_sub(header_reserve);
    let mut any_ok = false;
    let mut first_nonfatal_err: Option<String> = None;
    let weights: Vec<usize> = parsed_cmds
        .iter()
        .map(|(_, c)| cmd_budget_weight(c))
        .collect();
    for (idx, (label, cmd)) in parsed_cmds.into_iter().enumerate() {
        let remaining_weight: usize = weights[idx..].iter().sum::<usize>().max(1);
        let cmd_budget = ((remaining_budget * weights[idx]) / remaining_weight)
            .min(remaining_budget)
            .max(1);
        match execute_parsed_cli_cmd(runner, cmd, opts.root.as_deref(), cmd_budget).await {
            Ok(rendered) => {
                any_ok = true;
                remaining_budget = remaining_budget.saturating_sub(rendered.len());
                sections.push((format!("[{}/{n}] {label}", idx + 1), rendered));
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
                sections.push((format!("[{}/{n}] {label}", idx + 1), note));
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
        ParsedCliCmd::Files { .. } | ParsedCliCmd::Outline { .. } => 3,
        ParsedCliCmd::Symbol { .. } => 8,
        ParsedCliCmd::Search { .. } | ParsedCliCmd::Regex { .. } => 10,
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
                budgets[idx] = base + usize::from(pos < extra);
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
                queries,
                limit: Some(4),
                snippet_lines: Some(3),
                ..
            } if queries == vec!["how auth works"]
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
        assert!(err.contains("Unknown `cli` subcommand"));

        let read_cmds = split_and_tokenize_cli("read src/a.rs 1 50").unwrap();
        let read_err = parse_cli_tokens(&read_cmds[0].1).unwrap_err().to_string();
        assert!(read_err.contains("host `read_file`"));

        let rsym_cmds = split_and_tokenize_cli("read-symbol src/a.ts foo").unwrap();
        let rsym_err = parse_cli_tokens(&rsym_cmds[0].1).unwrap_err().to_string();
        assert!(rsym_err.contains("Use `symbol path:sym1,sym2`"));

        let sym_cmds =
            split_and_tokenize_cli("symbol src/a.ts:fnA,fnB src/b.ts:fnC --max-lines 500").unwrap();
        assert!(matches!(
            parse_cli_tokens(&sym_cmds[0].1).unwrap(),
            ParsedCliCmd::Symbol {
                targets,
                max_lines: Some(500),
                ..
            } if targets.len() == 2
        ));
        let sym_default_cmds = split_and_tokenize_cli("symbol src/a.ts:fnA").unwrap();
        assert!(matches!(
            parse_cli_tokens(&sym_default_cmds[0].1).unwrap(),
            ParsedCliCmd::Symbol {
                max_lines: None,
                ..
            }
        ));

        let files_only_cmds = split_and_tokenize_cli("search -o \"auth flow\"").unwrap();
        assert!(matches!(
            parse_cli_tokens(&files_only_cmds[0].1).unwrap(),
            ParsedCliCmd::Search {
                files_only: true,
                snippet_lines: None,
                queries,
                ..
            } if queries == vec!["auth flow"]
        ));
        let default_search_cmds = split_and_tokenize_cli("search \"auth flow\"").unwrap();
        assert!(matches!(
            parse_cli_tokens(&default_search_cmds[0].1).unwrap(),
            ParsedCliCmd::Search {
                snippet_lines: None,
                inline_max_lines: None,
                mode: None,
                queries,
                ..
            } if queries == vec!["auth flow"]
        ));

        let rm_cmds = split_and_tokenize_cli("repo-map").unwrap();
        let rm_err = parse_cli_tokens(&rm_cmds[0].1).unwrap_err().to_string();
        assert!(rm_err.contains("not exposed in `cli`"));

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

    #[test]
    fn p1_09_10_11_31_cli_flags_and_tight_budget_work() {
        // #09: cli symbol --start-line
        let sym_cmds = split_and_tokenize_cli("symbol src/foo.rs Foo --start-line 10").unwrap();
        assert!(matches!(
            parse_cli_tokens(&sym_cmds[0].1).unwrap(),
            ParsedCliCmd::Symbol {
                start_line: Some(10),
                ..
            }
        ));
        let sym_zero = split_and_tokenize_cli("symbol src/foo.rs Foo --start-line 0").unwrap();
        assert!(parse_cli_tokens(&sym_zero[0].1).is_err());

        // #10: cli search preserves --rerank, --rerank-top, --per-file
        let s_cmds =
            split_and_tokenize_cli("search \"auth\" --rerank --rerank-top 7 --per-file 1").unwrap();
        assert!(matches!(
            parse_cli_tokens(&s_cmds[0].1).unwrap(),
            ParsedCliCmd::Search {
                rerank: true,
                rerank_top: Some(7),
                per_file: Some(1),
                ..
            }
        ));

        // #11: cli regex -io
        let rx_cmds = split_and_tokenize_cli("regex needle -io").unwrap();
        assert!(matches!(
            parse_cli_tokens(&rx_cmds[0].1).unwrap(),
            ParsedCliCmd::Regex {
                case_insensitive: true,
                files_only: true,
                ..
            }
        ));

        // #31: tight water-filling budget never exceeds total_budget
        let caps = allocate_section_budgets(&[500, 500, 500, 500, 500], 800);
        let sum: usize = caps.iter().sum();
        assert!(sum <= 800, "budget sum {sum} exceeded 800: {caps:?}");
    }

    #[tokio::test]
    async fn cli_symbol_batch_stops_outer_file_loop_when_budget_exhausted() {
        use crate::{SandboxBackend, SandboxConfig};
        use async_trait::async_trait;
        use smgrep_core::{
            DiagOptions, DiagnosticItem, FileEntry, FilesOptions, GitCommitEntry, GitDiffOptions,
            GitDiffResult, GitRecentOptions, IndexStatus, LspEditResult, LspRenameResult,
            PatchOptions, PatchResult, ReadSymbolResult, RegexMatch, RegexOptions, SearchHit,
            SearchOptions, SymbolOutline,
        };
        use smgrep_engine::repo_map::{RepoMapOptions, RepoMapResult};
        use smgrep_engine::verify::{VerifyOptions, VerifyResult};
        use std::path::Path;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct SymbolCountBackend(AtomicUsize);

        #[async_trait]
        impl SandboxBackend for SymbolCountBackend {
            async fn search(&self, _: &Path, _: &str, _: SearchOptions) -> Result<Vec<SearchHit>> {
                Ok(Vec::new())
            }
            async fn regex(&self, _: &Path, _: &str, _: RegexOptions) -> Result<Vec<RegexMatch>> {
                Ok(Vec::new())
            }
            async fn files(&self, _: &Path, _: FilesOptions) -> Result<Vec<FileEntry>> {
                Ok(Vec::new())
            }
            async fn outline(&self, _: &Path, _: &str) -> Result<Vec<SymbolOutline>> {
                Ok(Vec::new())
            }
            async fn read(&self, _: &Path, _: &str, _: usize, _: usize) -> Result<String> {
                Ok(String::new())
            }
            async fn read_symbol(
                &self,
                _: &Path,
                path: &str,
                symbol: &str,
                _: Option<usize>,
                _: Option<usize>,
            ) -> Result<ReadSymbolResult> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(ReadSymbolResult {
                    path: path.to_string(),
                    symbol: symbol.to_string(),
                    kind: "function".to_string(),
                    start: 1,
                    end: 1,
                    total_lines: 1,
                    truncated: false,
                    content: "z".repeat(4 * 1024),
                })
            }
            async fn status(&self, _: &Path) -> Result<IndexStatus> {
                unimplemented!()
            }
            async fn lsp_refs(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: usize,
            ) -> Result<Vec<RegexMatch>> {
                Ok(Vec::new())
            }
            async fn lsp_def(&self, _: &Path, _: &str, _: &str) -> Result<Vec<SearchHit>> {
                Ok(Vec::new())
            }
            async fn edit_symbol(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
                _: Option<usize>,
            ) -> Result<LspEditResult> {
                unimplemented!()
            }
            async fn lsp_diag(
                &self,
                _: &Path,
                _: Vec<String>,
                _: DiagOptions,
            ) -> Result<Vec<DiagnosticItem>> {
                Ok(Vec::new())
            }
            async fn lsp_rename(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
                _: Option<usize>,
            ) -> Result<LspRenameResult> {
                unimplemented!()
            }
            async fn lsp_hover(&self, _: &Path, _: &str, _: &str) -> Result<Option<String>> {
                Ok(None)
            }
            async fn repo_map(&self, _: &Path, _: RepoMapOptions) -> Result<RepoMapResult> {
                unimplemented!()
            }
            async fn verify(&self, _: &Path, _: VerifyOptions) -> Result<VerifyResult> {
                unimplemented!()
            }
            async fn patch(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
                _: PatchOptions,
            ) -> Result<PatchResult> {
                unimplemented!()
            }
            async fn git_diff(&self, _: &Path, _: GitDiffOptions) -> Result<GitDiffResult> {
                unimplemented!()
            }
            async fn git_recent(
                &self,
                _: &Path,
                _: GitRecentOptions,
            ) -> Result<Vec<GitCommitEntry>> {
                Ok(Vec::new())
            }
        }

        let dir = tempfile::TempDir::new().unwrap();
        let backend = Arc::new(SymbolCountBackend(AtomicUsize::new(0)));
        let runner = SandboxRunner::new(
            backend.clone(),
            dir.path().to_path_buf(),
            SandboxConfig {
                max_output_bytes: 5 * 1024,
                ..SandboxConfig::default()
            },
        );
        let cmd = ParsedCliCmd::Symbol {
            root: None,
            targets: vec![
                ("src/a.rs".into(), vec!["sym1".into(), "sym2".into()]),
                ("src/b.rs".into(), vec!["sym3".into()]),
                ("src/c.rs".into(), vec!["sym4".into()]),
            ],
            start_line: None,
            max_lines: None,
        };
        let rendered = execute_parsed_cli_cmd(&runner, cmd, None, 5 * 1024)
            .await
            .unwrap();
        assert_eq!(
            backend.0.load(Ordering::SeqCst),
            2,
            "expected outer loop to stop before src/b.rs and src/c.rs"
        );
        assert!(rendered.contains("src/a.rs:1-1 [function sym1]"));
        assert!(!rendered.contains("src/b.rs:1-1"));
    }

    #[tokio::test]
    async fn search_brief_parity_dispatch_and_mode_flag_gating() {
        use crate::{SandboxBackend, SandboxConfig};
        use async_trait::async_trait;
        use smgrep_core::{
            DiagOptions, DiagnosticItem, FileEntry, FilesOptions, GitCommitEntry, GitDiffOptions,
            GitDiffResult, GitRecentOptions, IndexStatus, LspEditResult, LspRenameResult,
            PatchOptions, PatchResult, ReadSymbolResult, RegexMatch, RegexOptions, SearchHit,
            SearchOptions, SymbolOutline,
        };
        use smgrep_engine::repo_map::{RepoMapOptions, RepoMapResult};
        use smgrep_engine::verify::{VerifyOptions, VerifyResult};
        use std::path::Path;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        fn is_brief_cmd(raw: &str) -> bool {
            let cmds = split_and_tokenize_cli(raw).unwrap();
            match parse_cli_tokens(&cmds[0].1).unwrap() {
                ParsedCliCmd::Search {
                    mode,
                    limit,
                    snippet_lines,
                    files_only,
                    content,
                    lookup,
                    strict,
                    inline_max_lines,
                    rerank,
                    rerank_top,
                    per_file,
                    ..
                } => {
                    mode.is_none()
                        && limit.is_none()
                        && snippet_lines.is_none()
                        && !files_only
                        && !content
                        && !lookup
                        && !strict
                        && inline_max_lines.is_none()
                        && !rerank
                        && rerank_top.is_none()
                        && per_file.is_none()
                }
                other => panic!("expected Search for {raw}, got {other:?}"),
            }
        }

        // Quoted multi-description and unquoted queries preserve brief semantics.
        let multi = split_and_tokenize_cli("search \"auth flow\" \"token refresh\"").unwrap();
        assert!(matches!(
            parse_cli_tokens(&multi[0].1).unwrap(),
            ParsedCliCmd::Search { queries, mode: None, .. }
                if queries == vec!["auth flow", "token refresh"]
        ));
        let unq = split_and_tokenize_cli("search how auth works").unwrap();
        assert!(matches!(
            parse_cli_tokens(&unq[0].1).unwrap(),
            ParsedCliCmd::Search { queries, mode: None, .. }
                if queries == vec!["how auth works"]
        ));
        let quoted_dash = split_and_tokenize_cli("search \"--literal\"").unwrap();
        assert!(matches!(
            parse_cli_tokens(&quoted_dash[0].1).unwrap(),
            ParsedCliCmd::Search { queries, mode: None, .. }
                if queries == vec!["--literal"]
        ));

        assert!(is_brief_cmd("search \"auth flow\""));
        assert!(is_brief_cmd("search \"auth flow\" --path src/"));
        assert!(is_brief_cmd("\"auth flow\""));
        for flagged in [
            "search \"auth\" -o",
            "search \"auth\" -c",
            "search \"auth\" -m 3",
            "search \"auth\" --snippet 2",
            "search \"auth\" --lex",
            "search \"auth\" --sem",
            "search \"auth\" --hybrid",
            "search \"auth\" --mode hybrid",
            "search \"auth\" --no-inline",
            "search \"auth\" --inline-max 20",
            "search \"auth\" --lookup",
            "search \"auth\" --strict",
            "search \"auth\" --rerank",
            "search \"auth\" --rerank-top 10",
            "search \"auth\" --per-file 1",
        ] {
            assert!(!is_brief_cmd(flagged), "expected non-brief for: {flagged}");
        }

        struct PairSpyBackend {
            search_calls: AtomicUsize,
            pair_calls: AtomicUsize,
            hit_content: String,
        }

        #[async_trait]
        impl SandboxBackend for PairSpyBackend {
            async fn search(&self, _: &Path, _: &str, _: SearchOptions) -> Result<Vec<SearchHit>> {
                self.search_calls.fetch_add(1, Ordering::SeqCst);
                Ok(vec![SearchHit {
                    path: "src/auth.rs".into(),
                    start_line: 1,
                    end_line: 3,
                    symbol: Some("verify".into()),
                    kind: Some("function".into()),
                    signature: None,
                    score: 0.1,
                    match_pct: Some(92.0),
                    snippet: None,
                    content: Some(self.hit_content.clone()),
                }])
            }
            async fn search_pair(
                &self,
                _: &Path,
                _: &str,
                _: SearchOptions,
                _: SearchOptions,
            ) -> Result<(Vec<SearchHit>, Vec<SearchHit>)> {
                self.pair_calls.fetch_add(1, Ordering::SeqCst);
                let h = SearchHit {
                    path: "src/auth.rs".into(),
                    start_line: 1,
                    end_line: 3,
                    symbol: Some("verify".into()),
                    kind: Some("function".into()),
                    signature: None,
                    score: 0.1,
                    match_pct: Some(92.0),
                    snippet: None,
                    content: Some(self.hit_content.clone()),
                };
                Ok((vec![h.clone()], vec![h]))
            }
            async fn regex(&self, _: &Path, _: &str, _: RegexOptions) -> Result<Vec<RegexMatch>> {
                Ok(Vec::new())
            }
            async fn files(&self, _: &Path, _: FilesOptions) -> Result<Vec<FileEntry>> {
                Ok(Vec::new())
            }
            async fn outline(&self, _: &Path, _: &str) -> Result<Vec<SymbolOutline>> {
                Ok(Vec::new())
            }
            async fn read(&self, _: &Path, _: &str, _: usize, _: usize) -> Result<String> {
                Ok(String::new())
            }
            async fn read_symbol(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: Option<usize>,
                _: Option<usize>,
            ) -> Result<ReadSymbolResult> {
                unimplemented!()
            }
            async fn status(&self, _: &Path) -> Result<IndexStatus> {
                unimplemented!()
            }
            async fn lsp_refs(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: usize,
            ) -> Result<Vec<RegexMatch>> {
                Ok(Vec::new())
            }
            async fn lsp_def(&self, _: &Path, _: &str, _: &str) -> Result<Vec<SearchHit>> {
                Ok(Vec::new())
            }
            async fn edit_symbol(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
                _: Option<usize>,
            ) -> Result<LspEditResult> {
                unimplemented!()
            }
            async fn lsp_diag(
                &self,
                _: &Path,
                _: Vec<String>,
                _: DiagOptions,
            ) -> Result<Vec<DiagnosticItem>> {
                Ok(Vec::new())
            }
            async fn lsp_rename(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
                _: Option<usize>,
            ) -> Result<LspRenameResult> {
                unimplemented!()
            }
            async fn lsp_hover(&self, _: &Path, _: &str, _: &str) -> Result<Option<String>> {
                Ok(None)
            }
            async fn repo_map(&self, _: &Path, _: RepoMapOptions) -> Result<RepoMapResult> {
                unimplemented!()
            }
            async fn verify(&self, _: &Path, _: VerifyOptions) -> Result<VerifyResult> {
                unimplemented!()
            }
            async fn patch(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
                _: PatchOptions,
            ) -> Result<PatchResult> {
                unimplemented!()
            }
            async fn git_diff(&self, _: &Path, _: GitDiffOptions) -> Result<GitDiffResult> {
                unimplemented!()
            }
            async fn git_recent(
                &self,
                _: &Path,
                _: GitRecentOptions,
            ) -> Result<Vec<GitCommitEntry>> {
                Ok(Vec::new())
            }
        }

        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        let src = "pub fn verify(tok: &str) -> bool {\n    tok.len() >= 8\n}\n";
        std::fs::write(dir.path().join("src/auth.rs"), src).unwrap();

        let backend = Arc::new(PairSpyBackend {
            search_calls: AtomicUsize::new(0),
            pair_calls: AtomicUsize::new(0),
            hit_content: src.to_string(),
        });
        let runner = SandboxRunner::new(
            backend.clone(),
            dir.path().to_path_buf(),
            SandboxConfig {
                max_output_bytes: 24_576,
                ..SandboxConfig::default()
            },
        );

        let brief_out = runner
            .cli_direct(DirectCliOpts {
                command: "search \"verify token\"".into(),
                root: None,
            })
            .await
            .unwrap();
        let expected_brief = execute_brief_search(
            dir.path(),
            &["verify token".to_string()],
            &SearchOptions::default(),
            BriefRenderOptions {
                max_output_bytes: Some(24_576),
            },
            |text, sem_opts, hyb_opts| {
                let b = backend.clone();
                let r = dir.path().to_path_buf();
                async move { b.search_pair(&r, &text, sem_opts, hyb_opts).await }
            },
        )
        .await
        .unwrap();
        assert_eq!(brief_out, expected_brief);
        assert!(brief_out.contains("Check: ranking is a guess."));
        assert!(!brief_out.contains("```"));
        assert_eq!(backend.pair_calls.load(Ordering::SeqCst), 2);
        assert_eq!(backend.search_calls.load(Ordering::SeqCst), 0);

        let files_only_out = runner
            .cli_direct(DirectCliOpts {
                command: "search \"verify token\" -o".into(),
                root: None,
            })
            .await
            .unwrap();
        assert!(
            files_only_out.contains("src/auth.rs")
                && !files_only_out.contains("Check: ranking is a guess."),
            "unexpected -o output: {files_only_out}"
        );
        assert_eq!(backend.search_calls.load(Ordering::SeqCst), 1);

        let _ = runner
            .cli_direct(DirectCliOpts {
                command: "search \"verify token\" -m 3".into(),
                root: None,
            })
            .await
            .unwrap();
        assert_eq!(backend.search_calls.load(Ordering::SeqCst), 2);
    }
}
