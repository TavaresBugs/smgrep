//! Compact CLI text, JSON, and JSONL output formatters.

use anyhow::Result;
use smgrep_engine::embedder::LlamaServerCapabilities;
use smgrep_engine::read::DEFAULT_READ_MAX_LINES;
use smgrep_engine::repo_config::InitReport;
use smgrep_engine::store::IndexReport;
use smgrep_engine::trust::{TrustRecord, TrustStatus};

pub(crate) fn write_compact_json<W: std::io::Write, T: serde::Serialize>(
    w: &mut W,
    value: &T,
) -> Result<()> {
    writeln!(w, "{}", serde_json::to_string(value)?)?;
    Ok(())
}

pub(crate) fn print_compact_json<T: serde::Serialize>(value: &T) -> Result<()> {
    let mut out = std::io::stdout().lock();
    write_compact_json(&mut out, value)
}

pub(crate) fn write_jsonl<W: std::io::Write, T: serde::Serialize>(
    w: &mut W,
    items: &[T],
) -> Result<()> {
    for item in items {
        writeln!(w, "{}", serde_json::to_string(item)?)?;
    }
    Ok(())
}

fn format_regex_header(m: &smgrep_core::RegexMatch) -> String {
    let prefix = if m.path.starts_with("./") { "" } else { "./" };
    let kind = m
        .symbol_kind
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let sym = m.symbol.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let len_tag = m
        .symbol_range
        .filter(|[rs, re]| *rs > 0 && *re >= *rs)
        .map(|[rs, re]| format!(" ({}L)", re.saturating_sub(rs) + 1))
        .unwrap_or_default();
    let sym_tag = match (kind, sym) {
        (Some(k), Some(s)) => format!(" [{k} {s}]"),
        (None, Some(s)) => format!(" [{s}]"),
        _ => String::new(),
    };
    format!("{prefix}{}:{}{len_tag}{sym_tag}", m.path, m.line)
}

pub(crate) fn render_regex_to<W: std::io::Write>(
    w: &mut W,
    matches: &[smgrep_core::RegexMatch],
    files_only: bool,
    json: bool,
    jsonl: bool,
) -> Result<()> {
    if json {
        write_compact_json(w, &matches)?;
    } else if jsonl {
        write_jsonl(w, matches)?;
    } else if files_only {
        for m in matches {
            writeln!(w, "./{}", m.path)?;
        }
    } else {
        let has_context = matches
            .iter()
            .any(|m| !m.before.is_empty() || !m.after.is_empty());
        for (idx, m) in matches.iter().enumerate() {
            if has_context && idx > 0 {
                writeln!(w, "--")?;
            }
            writeln!(w, "{}", format_regex_header(m))?;
            if has_context {
                for ctx in &m.before {
                    writeln!(w, "  {} | {}", ctx.line, ctx.text)?;
                }
                writeln!(w, "  {} | {}", m.line, m.text)?;
                for ctx in &m.after {
                    writeln!(w, "  {} | {}", ctx.line, ctx.text)?;
                }
            } else {
                writeln!(w, "  {}", m.text)?;
            }
        }
    }
    Ok(())
}

pub(crate) fn render_regex_output(
    matches: &[smgrep_core::RegexMatch],
    files_only: bool,
    json: bool,
    jsonl: bool,
) -> Result<()> {
    let mut out = std::io::stdout().lock();
    render_regex_to(&mut out, matches, files_only, json, jsonl)
}

pub(crate) fn print_index_report(report: &IndexReport, json: bool) -> Result<()> {
    if json {
        print_compact_json(report)?;
    } else {
        let secs = report.elapsed_ms as f64 / 1000.0;
        println!(
            "indexed {} files ({} chunks added, {} total files, {} total chunks, {}d {}) in {:.2}s",
            report.files_indexed,
            report.chunks_added,
            report.total_files,
            report.total_chunks,
            report.dimensions,
            report.model,
            secs
        );
        if report.files_skipped > 0 || report.files_removed > 0 {
            println!(
                "  skipped={} removed={}",
                report.files_skipped, report.files_removed
            );
        }
    }
    for w in &report.warnings {
        eprintln!("warning: {w}");
    }
    Ok(())
}

pub(crate) fn render_files_output(entries: &[smgrep_core::FileEntry], json: bool) -> Result<()> {
    let mut out = std::io::stdout().lock();
    render_files_to(&mut out, entries, json)
}

pub(crate) fn render_files_to<W: std::io::Write>(
    w: &mut W,
    entries: &[smgrep_core::FileEntry],
    json: bool,
) -> Result<()> {
    if json {
        return write_compact_json(w, &entries);
    }
    for entry in entries {
        writeln!(w, "{}", entry.path)?;
    }
    Ok(())
}

pub(crate) fn render_outline_to<W: std::io::Write>(
    w: &mut W,
    groups: &[(String, Vec<smgrep_core::SymbolOutline>)],
    json: bool,
) -> Result<()> {
    if json {
        if groups.len() == 1 {
            return write_compact_json(w, &groups[0].1);
        }
        let mapped: Vec<_> = groups
            .iter()
            .map(|(file, symbols)| serde_json::json!({ "path": file, "symbols": symbols }))
            .collect();
        return write_compact_json(w, &mapped);
    }
    for (idx, (file, symbols)) in groups.iter().enumerate() {
        if idx > 0 {
            writeln!(w)?;
        }
        if symbols.is_empty() {
            writeln!(w, "{file} (0 symbols)")?;
            continue;
        }
        let noun = if symbols.len() == 1 {
            "symbol"
        } else {
            "symbols"
        };
        writeln!(
            w,
            "{file} ({} {noun})\n{}",
            symbols.len(),
            smgrep_core::format_symbol_outline_rows(symbols)
        )?;
    }
    Ok(())
}

pub(crate) fn render_outline_outputs(
    groups: &[(String, Vec<smgrep_core::SymbolOutline>)],
    json: bool,
) -> Result<()> {
    let mut out = std::io::stdout().lock();
    render_outline_to(&mut out, groups, json)
}

pub(crate) fn cap_read_end(start_line: usize, end_line: usize, full: bool) -> usize {
    if full {
        end_line
    } else {
        end_line.min(start_line.saturating_add(DEFAULT_READ_MAX_LINES - 1))
    }
}

pub(crate) fn render_read_to<W: std::io::Write>(
    w: &mut W,
    file: &str,
    start_line: usize,
    requested_end: usize,
    capped_end: usize,
    snippet: &str,
    json: bool,
) -> Result<()> {
    let line_count = snippet.lines().count();
    let actual_end = if line_count == 0 {
        start_line
    } else {
        start_line + line_count - 1
    };
    let truncated = requested_end > capped_end && line_count >= DEFAULT_READ_MAX_LINES;
    if json {
        return write_compact_json(
            w,
            &serde_json::json!({
                "path": file,
                "start": start_line,
                "end": actual_end,
                "truncated": truncated,
                "content": snippet,
            }),
        );
    }
    let truncated_note = if truncated {
        " (truncated to 150 lines; pass --full or smaller range)"
    } else {
        ""
    };
    if snippet.is_empty() {
        writeln!(
            w,
            "{file}:{start_line}-{actual_end}{truncated_note}\n(empty)"
        )?;
    } else {
        writeln!(
            w,
            "{file}:{start_line}-{actual_end}{truncated_note}\n{}",
            smgrep_core::format_numbered_lines(snippet, start_line)
        )?;
    }
    Ok(())
}

pub(crate) fn render_read_output(
    file: &str,
    start_line: usize,
    requested_end: usize,
    capped_end: usize,
    snippet: &str,
    json: bool,
) -> Result<()> {
    let mut out = std::io::stdout().lock();
    render_read_to(
        &mut out,
        file,
        start_line,
        requested_end,
        capped_end,
        snippet,
        json,
    )
}

pub(crate) fn render_read_symbol_outputs(
    results: &[smgrep_core::ReadSymbolResult],
    json: bool,
) -> Result<()> {
    if json {
        if results.len() == 1 {
            return print_compact_json(&results[0]);
        }
        return print_compact_json(&results);
    }
    for (idx, res) in results.iter().enumerate() {
        if idx > 0 {
            println!();
        }
        let suffix = if res.truncated {
            format!(" (truncated, total {} lines)", res.total_lines)
        } else {
            String::new()
        };
        let prefix = if res.path.starts_with("./") { "" } else { "./" };
        let lines = res.end.saturating_sub(res.start) + 1;
        let numbered = smgrep_core::format_numbered_lines(&res.content, res.start);
        println!(
            "{prefix}{}:{}-{} ({lines}L) [{} {}]{suffix}\n{numbered}",
            res.path, res.start, res.end, res.kind, res.symbol
        );
    }
    Ok(())
}

pub(crate) fn render_status_output(st: &smgrep_core::IndexStatus, json: bool) -> Result<()> {
    if json {
        return print_compact_json(st);
    }
    println!("{}", smgrep_core::format_index_status(st));
    Ok(())
}

pub(crate) fn render_clean_to<W: std::io::Write>(
    w: &mut W,
    report: &smgrep_core::CleanReport,
    json: bool,
) -> Result<()> {
    if json {
        return write_compact_json(w, report);
    }
    if report.removed {
        writeln!(w, "removed index at {}", report.path)?;
    } else {
        writeln!(w, "no index found at {}", report.path)?;
    }
    Ok(())
}

pub(crate) fn render_clean_output(report: &smgrep_core::CleanReport, json: bool) -> Result<()> {
    let mut out = std::io::stdout().lock();
    render_clean_to(&mut out, report, json)
}

pub(crate) fn render_diff_to<W: std::io::Write>(
    w: &mut W,
    res: &smgrep_core::GitDiffResult,
    json: bool,
) -> Result<()> {
    if json {
        return write_compact_json(w, res);
    }
    if res.clean || res.files.is_empty() {
        writeln!(w, "branch={} | clean", res.branch)?;
    } else {
        writeln!(w, "branch={} | {} changed", res.branch, res.files.len())?;
        for f in &res.files {
            writeln!(
                w,
                "  {}  {} (+{}/-{})",
                f.status, f.path, f.added, f.deleted
            )?;
        }
    }
    if let Some(patch) = &res.patch {
        let trimmed = patch.trim_end();
        if !trimmed.is_empty() {
            writeln!(w, "{trimmed}")?;
        }
    }
    Ok(())
}

pub(crate) fn render_diff_output(res: &smgrep_core::GitDiffResult, json: bool) -> Result<()> {
    let mut out = std::io::stdout().lock();
    render_diff_to(&mut out, res, json)
}

pub(crate) fn render_recent_to<W: std::io::Write>(
    w: &mut W,
    commits: &[smgrep_core::GitCommitEntry],
    json: bool,
) -> Result<()> {
    if json {
        return write_compact_json(w, &commits);
    }
    if commits.is_empty() {
        writeln!(w, "(no commits)")?;
        return Ok(());
    }
    for c in commits {
        let files: Vec<&str> = c.files.iter().map(String::as_str).collect();
        writeln!(
            w,
            "{}",
            smgrep_core::format_git_commit_entry(&c.hash, &c.date, &c.author, &c.subject, &files)
        )?;
    }
    Ok(())
}

pub(crate) fn render_recent_output(
    commits: &[smgrep_core::GitCommitEntry],
    json: bool,
) -> Result<()> {
    let mut out = std::io::stdout().lock();
    render_recent_to(&mut out, commits, json)
}

pub(crate) fn format_doctor_llama_state(bin: &str, caps: LlamaServerCapabilities) -> String {
    format!(
        "ok ({bin}) [--pooling mean: {}, -fa on: {}, -mm: {}]",
        if caps.pooling_mean {
            "ok"
        } else {
            "unsupported"
        },
        if caps.flash_attn { "ok" } else { "unsupported" },
        if caps.mmproj { "ok" } else { "unsupported" },
    )
}

pub(crate) fn render_search_hits_to<W: std::io::Write>(
    w: &mut W,
    hits: &[smgrep_core::SearchHit],
    files_only: bool,
    json: bool,
    jsonl: bool,
) -> Result<()> {
    if json {
        write_compact_json(w, &hits)?;
    } else if jsonl {
        write_jsonl(w, hits)?;
    } else if files_only {
        let mut seen = std::collections::HashSet::new();
        for h in hits {
            let clean = h.path.strip_prefix("./").unwrap_or(&h.path);
            if !clean.is_empty() && seen.insert(clean.to_string()) {
                writeln!(w, "./{clean}")?;
            }
        }
    } else {
        for h in hits {
            if let Some(visual_header) = smgrep_core::format_visual_hit_header(
                &h.path,
                h.start_line,
                h.symbol.as_deref(),
                h.signature.as_deref(),
                h.kind.as_deref(),
                h.score,
                h.match_pct,
            ) {
                writeln!(w, "{visual_header}")?;
                continue;
            }
            let display_path = if h.path.starts_with("./") {
                h.path.clone()
            } else {
                format!("./{}", h.path)
            };
            let len_tag = if h.start_line > 0 && h.end_line >= h.start_line {
                format!(" ({}L)", h.end_line.saturating_sub(h.start_line) + 1)
            } else {
                String::new()
            };
            let sym_tag = h
                .symbol
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| format!(" [{s}]"))
                .unwrap_or_default();
            if let Some(pct) = h.match_pct {
                writeln!(
                    w,
                    "{display_path}:{}-{}{len_tag}{sym_tag} ({pct:.1}%)",
                    h.start_line, h.end_line
                )?;
            } else {
                writeln!(
                    w,
                    "{display_path}:{}-{}{len_tag}{sym_tag} ({:.3})",
                    h.start_line, h.end_line, h.score
                )?;
            }
            if let Some(snip) = &h.snippet {
                writeln!(w, "{snip}")?;
            }
            if let Some(code) = &h.content {
                let lang = smgrep_core::fence_lang_from_path(&h.path);
                let numbered = smgrep_core::format_numbered_lines(code.trim_end(), h.start_line);
                writeln!(w, "```{lang}\n{numbered}\n```")?;
            }
        }
    }
    Ok(())
}

pub(crate) fn render_search_hits(
    hits: &[smgrep_core::SearchHit],
    files_only: bool,
    json: bool,
    jsonl: bool,
) -> Result<()> {
    let mut out = std::io::stdout().lock();
    render_search_hits_to(&mut out, hits, files_only, json, jsonl)
}

pub(crate) fn render_init_report(report: &InitReport, json: bool) -> Result<()> {
    if json {
        return print_compact_json(report);
    }
    println!("stacks: {}", report.detected_stacks.join(", "));
    if !report.noisy_dirs.is_empty() {
        println!("noisy dirs: {}", report.noisy_dirs.join(", "));
    }
    let state = |created: bool| {
        if created {
            "created"
        } else {
            "kept (use --force to overwrite)"
        }
    };
    println!("  {}: {}", report.ignore_path, state(report.created_ignore));
    println!("  {}: {}", report.config_path, state(report.created_config));
    if report.created_config {
        println!(
            "  next: review .smgrep.toml and run `smgrep trust` to allow verify/custom LSP commands"
        );
    }
    Ok(())
}

pub(crate) fn render_trust_list(entries: &[(String, TrustRecord)], json: bool) -> Result<()> {
    if json {
        let mapped: std::collections::BTreeMap<_, _> = entries.iter().cloned().collect();
        return print_compact_json(&mapped);
    }
    if entries.is_empty() {
        println!("No trusted workspaces recorded.");
    } else {
        for (path, rec) in entries {
            let sha = rec.config_sha256.as_deref().unwrap_or("none");
            println!("{path} (.smgrep.toml sha256={sha})");
        }
    }
    Ok(())
}

pub(crate) fn render_trust_status(st: &TrustStatus, json: bool, newly_trusted: bool) -> Result<()> {
    if json {
        return print_compact_json(st);
    }
    if newly_trusted {
        println!("Trusted workspace: {}", st.root);
        if let Some(ref sha) = st.config_sha256 {
            println!("  .smgrep.toml sha256: {sha}");
        } else {
            println!("  .smgrep.toml: absent");
        }
    } else {
        println!(
            "trust: {} ({})",
            if st.trusted { "trusted" } else { "untrusted" },
            st.reason
        );
        println!("  root: {}", st.root);
    }
    if !st.verify_commands.is_empty() {
        println!("  [verify].commands: {}", st.verify_commands.join("; "));
    }
    if !st.custom_lsp_servers.is_empty() {
        println!("  [lsp.*]: {}", st.custom_lsp_servers.join("; "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_regex_outline_read_and_search_format_text_and_json() {
        let matches = vec![
            smgrep_core::RegexMatch {
                path: "src/lib.rs".into(),
                line: 10,
                column: 1,
                text: "let a = token;".into(),
                symbol: Some("verify".into()),
                symbol_kind: Some("function".into()),
                symbol_range: Some([8, 20]),
                before: vec![smgrep_core::RegexContextLine {
                    line: 9,
                    text: "// check".into(),
                }],
                after: Vec::new(),
            },
            smgrep_core::RegexMatch {
                path: "src/lib.rs".into(),
                line: 12,
                column: 1,
                text: "return a;".into(),
                symbol: Some("verify".into()),
                symbol_kind: Some("function".into()),
                symbol_range: Some([8, 20]),
                before: Vec::new(),
                after: Vec::new(),
            },
        ];
        let mut rx_buf = Vec::new();
        render_regex_to(&mut rx_buf, &matches, false, false, false).unwrap();
        let rx_text = String::from_utf8(rx_buf).unwrap();
        assert!(rx_text.contains(
            "./src/lib.rs:10 (13L) [function verify]\n  9 | // check\n  10 | let a = token;\n"
        ));
        assert!(
            rx_text.contains("\n--\n./src/lib.rs:12 (13L) [function verify]\n  12 | return a;\n")
        );

        let mut rx_files = Vec::new();
        render_regex_to(&mut rx_files, &matches, true, false, false).unwrap();
        assert_eq!(
            String::from_utf8(rx_files).unwrap(),
            "./src/lib.rs\n./src/lib.rs\n"
        );

        let mut rx_jsonl = Vec::new();
        render_regex_to(&mut rx_jsonl, &matches, false, false, true).unwrap();
        assert_eq!(String::from_utf8(rx_jsonl).unwrap().lines().count(), 2);

        let mut out_buf = Vec::new();
        render_outline_to(
            &mut out_buf,
            &[
                (
                    "src/a.rs".into(),
                    vec![smgrep_core::SymbolOutline {
                        name: "alpha".into(),
                        kind: "function".into(),
                        start_line: 1,
                        end_line: 3,
                        signature: Some("pub fn alpha()".into()),
                    }],
                ),
                ("src/empty.rs".into(), Vec::new()),
            ],
            false,
        )
        .unwrap();
        let out_txt = String::from_utf8(out_buf).unwrap();
        assert!(out_txt.contains("src/a.rs (1 symbol)"));
        assert!(out_txt.contains("\n\nsrc/empty.rs (0 symbols)\n"));

        let long_body = (1..=DEFAULT_READ_MAX_LINES)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let mut read_buf = Vec::new();
        render_read_to(
            &mut read_buf,
            "src/a.rs",
            1,
            300,
            DEFAULT_READ_MAX_LINES,
            &long_body,
            false,
        )
        .unwrap();
        let read_txt = String::from_utf8(read_buf).unwrap();
        assert!(read_txt.contains("truncated to 150 lines"));
        assert!(read_txt.contains("150 | line 150"));

        let mut empty_read = Vec::new();
        render_read_to(&mut empty_read, "src/empty.rs", 1, 10, 10, "", false).unwrap();
        assert_eq!(
            String::from_utf8(empty_read).unwrap(),
            "src/empty.rs:1-1\n(empty)\n"
        );

        let hits = vec![
            smgrep_core::SearchHit {
                path: "assets/arch.png".into(),
                start_line: 1,
                end_line: 1,
                symbol: None,
                kind: Some("visual:image".into()),
                signature: Some("800x600".into()),
                score: 0.9,
                match_pct: Some(92.4),
                snippet: None,
                content: None,
            },
            smgrep_core::SearchHit {
                path: "src/lib.rs".into(),
                start_line: 4,
                end_line: 6,
                symbol: Some("verify".into()),
                kind: Some("function".into()),
                signature: None,
                score: 0.775,
                match_pct: None,
                snippet: Some("   4 | pub fn verify() {}".into()),
                content: Some("pub fn verify() {}".into()),
            },
        ];
        let mut search_buf = Vec::new();
        render_search_hits_to(&mut search_buf, &hits, false, false, false).unwrap();
        let search_txt = String::from_utf8(search_buf).unwrap();
        assert!(search_txt.contains("./assets/arch.png [visual 800x600] (92.4%)"));
        assert!(search_txt.contains("./src/lib.rs:4-6 (3L) [verify] (0.775)"));
        assert!(search_txt.contains("```rs\n4 | pub fn verify() {}\n```"));

        let mut files_buf = Vec::new();
        render_search_hits_to(&mut files_buf, &hits, true, false, false).unwrap();
        assert_eq!(
            String::from_utf8(files_buf).unwrap(),
            "./assets/arch.png\n./src/lib.rs\n"
        );

        let mut clean_buf = Vec::new();
        render_clean_to(
            &mut clean_buf,
            &smgrep_core::CleanReport {
                ok: true,
                removed: false,
                path: ".smgrep".into(),
            },
            false,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(clean_buf).unwrap(),
            "no index found at .smgrep\n"
        );

        let mut diff_buf = Vec::new();
        render_diff_to(
            &mut diff_buf,
            &smgrep_core::GitDiffResult {
                branch: "main".into(),
                clean: false,
                files: vec![smgrep_core::GitDiffFile {
                    path: "src/lib.rs".into(),
                    status: "M".into(),
                    added: 3,
                    deleted: 1,
                }],
                patch: Some("+line\n".into()),
            },
            false,
        )
        .unwrap();
        let diff_txt = String::from_utf8(diff_buf).unwrap();
        assert!(diff_txt.contains("branch=main | 1 changed\n  M  src/lib.rs (+3/-1)\n+line\n"));

        let mut recent_buf = Vec::new();
        render_recent_to(&mut recent_buf, &[], false).unwrap();
        assert_eq!(String::from_utf8(recent_buf).unwrap(), "(no commits)\n");
    }
}
