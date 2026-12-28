//! Compact text auto-renderer (`mgrep` style) and output byte-budget guardrail (`24 KB` default).
//!
//! Converts QuickJS (`smg.*`) script return values directly into readable compact text
//! for AI agent context windows and user output, without JSON envelopes or repeated keys.

use serde_json::{Map, Value};
use smgrep_core::strip_empty_json;

/// Measures the byte size a compact-rendered JSON value will occupy before budget enforcement.
pub(crate) fn measure_compact_output_bytes(value: &Value) -> usize {
    render_value(value).len()
}

/// Renders a QuickJS script value plus optional logs as compact text,
/// enforcing the `max_bytes` guardrail **after** rendering.
///
/// Any `warn:` log lines (e.g. truncation warnings from `smg.outline`, `smg.refs`, `smg.diag`)
/// are placed **before** the rendered result so tail truncation past `max_bytes` never drops them.
pub fn render_compact_output(value: &Value, logs: &[String], max_bytes: usize) -> String {
    let mut warns: Vec<&str> = Vec::new();
    let mut other_logs: Vec<&str> = Vec::new();
    for line in logs {
        if line.starts_with("warn:") {
            warns.push(line.as_str());
        } else {
            other_logs.push(line.as_str());
        }
    }

    let body = render_value(value);
    let mut out = String::new();

    if !warns.is_empty() {
        out.push_str(&warns.join("\n"));
    }

    if !body.is_empty() && body != "(empty)" {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&body);
    }

    if !other_logs.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str("## logs\n");
        out.push_str(&other_logs.join("\n"));
    }

    if out.is_empty() {
        out.push_str("(empty)");
    }

    enforce_byte_budget(out, max_bytes)
}

fn render_value(value: &Value) -> String {
    match value {
        Value::Null => "(empty)".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        Value::Array(items) => render_array(items),
        Value::Object(map) => render_object(map),
    }
}

/// Wraps multi-line text in a Markdown fenced code block so line breaks and
/// JSX/generic angle brackets (`<span ...>`, `<T>`) are never mangled by UI renderers.
pub(crate) fn fence_block(lang: &str, body: &str) -> String {
    let trimmed = body.trim_end_matches('\n');
    let fence = if trimmed.contains("```") {
        "````"
    } else {
        "```"
    };
    format!("{fence}{lang}\n{trimmed}\n{fence}")
}

/// Infers a clean Markdown code-fence language tag from a workspace file path.
pub(crate) fn fence_lang_from_path(path: &str) -> &'static str {
    smgrep_core::fence_lang_from_path(path)
}

fn render_array(items: &[Value]) -> String {
    if items.is_empty() {
        return "(empty)".to_string();
    }

    // 1. string[] (ex.: smg.files)
    if items.iter().all(|v| v.is_string()) {
        let body = items
            .iter()
            .filter_map(|v| v.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        return fence_block("text", &body);
    }

    // 1a. GitCommitEntry[] (ex.: smg.recent)
    if items
        .iter()
        .all(|v| v.as_object().is_some_and(is_git_commit_obj))
    {
        let body = items
            .iter()
            .filter_map(|v| v.as_object())
            .map(format_git_commit)
            .collect::<Vec<_>>()
            .join("\n");
        return fence_block("text", &body);
    }

    // 1b. Diag[] (ex.: smg.diag)
    if items.iter().all(is_diag_obj) {
        let body = items
            .iter()
            .filter_map(|v| v.as_object())
            .map(format_diag)
            .collect::<Vec<_>>()
            .join("\n");
        return fence_block("text", &body);
    }

    // 2. Match[] (ex.: smg.regex, smg.refs) -> grouped by file with extension syntax highlight
    if items.iter().all(is_match_obj) {
        return format_match_list(items);
    }

    // 3. Hit[] (ex.: smg.search, smg.def)
    if items.iter().all(is_hit_obj) {
        return items
            .iter()
            .filter_map(|v| v.as_object())
            .map(format_hit)
            .collect::<Vec<_>>()
            .join("\n\n");
    }

    // 4. Sym[] (ex.: smg.outline)
    if items.iter().all(is_sym_obj) {
        return format_sym_list(items);
    }

    // 5. ReadSymbol[] (ex.: smg.read(path, ["symA", "symB"]))
    if items
        .iter()
        .all(|v| v.as_object().is_some_and(is_read_symbol_obj))
    {
        return items
            .iter()
            .filter_map(|v| v.as_object())
            .map(format_read_symbol)
            .collect::<Vec<_>>()
            .join("\n\n");
    }

    // Fallback: minified JSON without nulls/empties
    let cleaned = strip_empty_json(Value::Array(items.to_vec()));
    serde_json::to_string(&cleaned).unwrap_or_else(|_| "[]".to_string())
}

fn render_object(map: &Map<String, Value>) -> String {
    if map.is_empty() {
        return "(empty)".to_string();
    }

    // 1. Status (ex.: smg.status)
    if is_status_obj(map) {
        return format_status(map);
    }

    // 1a. Symbol read result (ex.: smg.readSymbol)
    if is_read_symbol_obj(map) {
        return format_read_symbol(map);
    }

    // 1b. Symbolic edit result (e.g. smg.edit)
    if is_edit_symbol_obj(map) {
        return format_edit_symbol(map);
    }

    // 1c. Empty diagnostics (smg.diag with zero errors/warnings)
    if map.get("__smg_empty_diag").and_then(|v| v.as_bool()) == Some(true) {
        return "ok (0 diagnostics)".to_string();
    }

    // 1e. Symbolic rename result (e.g. smg.rename)
    if is_lsp_rename_obj(map) {
        return format_lsp_rename(map);
    }

    // 1f. Surgical literal patch result (e.g. smg.patch)
    if is_patch_result_obj(map) {
        return format_patch_result(map);
    }

    // 1g. Skim-first Git diff result (smg.diff)
    if is_git_diff_obj(map) {
        return format_git_diff(map);
    }

    // 1h. Single Hit or Diag object returned directly
    if is_hit_obj_map(map) {
        return format_hit(map);
    }
    if is_diag_obj_map(map) {
        return fence_block("text", &format_diag(map));
    }

    // 2. Grouping object combining multiple results (arrays, structured objects, or multiline code reads)
    let looks_grouped = map.values().any(|v| {
        v.is_array()
            || v.as_str()
                .is_some_and(|s| s.contains('\n') || s.contains("```"))
            || v.as_object().is_some_and(is_known_structured_obj)
    });
    if looks_grouped {
        let mut sections = Vec::with_capacity(map.len());
        for (key, val) in map {
            match val {
                Value::Array(arr) => {
                    let body = render_array(arr);
                    sections.push(format!("## {key} ({})\n{body}", arr.len()));
                }
                other => {
                    let body = render_value(other);
                    sections.push(format!("## {key}\n{body}"));
                }
            }
        }
        return sections.join("\n\n");
    }

    // 3. Flat single-line scalar object -> `key: value` (omitting null/empty)
    let all_scalar = map.values().all(|v| match v {
        Value::Null | Value::Bool(_) | Value::Number(_) => true,
        Value::String(s) => !s.contains('\n') && !s.contains("```"),
        _ => false,
    });
    if all_scalar {
        let lines: Vec<String> = map
            .iter()
            .filter_map(|(k, v)| match v {
                Value::Null => None,
                Value::String(s) if s.is_empty() => None,
                Value::String(s) => Some(format!("{k}: {s}")),
                Value::Bool(b) => Some(format!("{k}: {b}")),
                Value::Number(n) => Some(format!("{k}: {n}")),
                _ => None,
            })
            .collect();
        if lines.is_empty() {
            return "(empty)".to_string();
        }
        return lines.join("\n");
    }

    // Fallback: JSON minificado sem campos vazios/nulos
    let cleaned = strip_empty_json(Value::Object(map.clone()));
    serde_json::to_string(&cleaned).unwrap_or_else(|_| "{}".to_string())
}

fn is_read_symbol_obj(map: &Map<String, Value>) -> bool {
    map.get("path").is_some_and(|v| v.is_string())
        && map.get("symbol").is_some_and(|v| v.is_string())
        && map.get("start").is_some_and(|v| v.is_number())
        && map.get("end").is_some_and(|v| v.is_number())
        && map.get("content").is_some_and(|v| v.is_string())
        && map.get("truncated").is_some_and(|v| v.is_boolean())
}

fn format_read_symbol(map: &Map<String, Value>) -> String {
    let path = map.get("path").and_then(|v| v.as_str()).unwrap_or("");
    let symbol = map.get("symbol").and_then(|v| v.as_str()).unwrap_or("");
    let kind = map.get("kind").and_then(|v| v.as_str()).unwrap_or("symbol");
    let start = map.get("start").and_then(|v| v.as_u64()).unwrap_or(1);
    let end = map.get("end").and_then(|v| v.as_u64()).unwrap_or(start);
    let total = map
        .get("totalLines")
        .and_then(|v| v.as_u64())
        .unwrap_or(end.saturating_sub(start) + 1);
    let truncated = map
        .get("truncated")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let content = map.get("content").and_then(|v| v.as_str()).unwrap_or("");
    let suffix = if truncated {
        let sym_end = start.saturating_add(total.saturating_sub(1));
        let next_line = end.saturating_add(1);
        let resume = if next_line <= sym_end {
            format!("; continues at {next_line}-{sym_end}")
        } else {
            String::new()
        };
        format!(" (truncated at line {end}, total {total} lines{resume})")
    } else {
        String::new()
    };
    if content.is_empty() {
        format!("{path}:{start}-{end} [{kind} {symbol}]{suffix}")
    } else {
        let lang = fence_lang_from_path(path);
        format!(
            "{path}:{start}-{end} [{kind} {symbol}]{suffix}\n{}",
            fence_block(lang, content)
        )
    }
}

fn is_edit_symbol_obj(map: &Map<String, Value>) -> bool {
    map.get("ok").is_some_and(|v| v.is_boolean())
        && map.get("path").is_some_and(|v| v.is_string())
        && map.get("symbol").is_some_and(|v| v.is_string())
        && map.get("linesChanged").is_some_and(|v| v.is_number())
}

fn format_edit_symbol(map: &Map<String, Value>) -> String {
    let ok = map.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    let path = map.get("path").and_then(|v| v.as_str()).unwrap_or("");
    let symbol = map.get("symbol").and_then(|v| v.as_str()).unwrap_or("");
    let changed = map
        .get("linesChanged")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let diff = map.get("diff").and_then(|v| v.as_str()).unwrap_or("");
    let syntax_delta = map
        .get("syntaxErrorsDelta")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let status = if ok { "edited" } else { "failed" };
    let mut out = format!("{status} {path} [{symbol}] ({changed} lines changed)");
    if syntax_delta > 0 {
        out.push_str(&format!(
            "\nwarn: +{syntax_delta} syntax error(s) detected by tree-sitter"
        ));
    }
    if !diff.is_empty() {
        out.push_str(
            "
```diff
",
        );
        out.push_str(diff.trim_end());
        out.push_str(
            "
```",
        );
    }
    out
}

fn is_status_obj(map: &Map<String, Value>) -> bool {
    map.get("ready").is_some_and(|v| v.is_boolean())
        && map.get("model").is_some_and(|v| v.is_string())
        && map.get("dims").is_some_and(|v| v.is_number())
        && map.get("files").is_some_and(|v| v.is_number())
        && map.get("chunks").is_some_and(|v| v.is_number())
        && map.get("sizeMb").is_some_and(|v| v.is_number())
}

fn format_status(map: &Map<String, Value>) -> String {
    let ready = map.get("ready").and_then(|v| v.as_bool()).unwrap_or(false);
    let model = map.get("model").and_then(|v| v.as_str()).unwrap_or("none");
    let dims = map.get("dims").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let files = map.get("files").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let chunks = map.get("chunks").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let size_mb = map.get("sizeMb").and_then(|v| v.as_f64()).unwrap_or(0.0);
    if map.get("unsupportedModel").and_then(|v| v.as_bool()) == Some(true) {
        return smgrep_core::format_unsupported_model_status_line(
            model, dims, files, chunks, size_mb,
        );
    }
    let stale_files = map.get("staleFiles").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    smgrep_core::format_status_line_with_stale(
        ready,
        model,
        dims,
        files,
        chunks,
        size_mb,
        stale_files,
    )
}

fn is_known_structured_obj(map: &Map<String, Value>) -> bool {
    is_status_obj(map)
        || is_git_diff_obj(map)
        || is_patch_result_obj(map)
        || is_edit_symbol_obj(map)
        || is_read_symbol_obj(map)
        || is_lsp_rename_obj(map)
        || is_hit_obj_map(map)
        || is_diag_obj_map(map)
        || map.get("__smg_empty_diag").and_then(|v| v.as_bool()) == Some(true)
}

fn is_diag_obj_map(m: &Map<String, Value>) -> bool {
    m.get("path").is_some_and(|x| x.is_string())
        && m.get("line").is_some_and(|x| x.is_number())
        && m.get("severity").is_some_and(|x| x.is_string())
        && m.get("message").is_some_and(|x| x.is_string())
}

fn is_diag_obj(v: &Value) -> bool {
    v.as_object().is_some_and(is_diag_obj_map)
}

fn format_diag(m: &Map<String, Value>) -> String {
    let path = m.get("path").and_then(|v| v.as_str()).unwrap_or("");
    let line = m.get("line").and_then(|v| v.as_u64()).unwrap_or(0);
    let col = m.get("col").and_then(|v| v.as_u64()).unwrap_or(0);
    let sev = m
        .get("severity")
        .and_then(|v| v.as_str())
        .unwrap_or("error");
    let code = m.get("code").and_then(|v| v.as_str()).unwrap_or("");
    let msg = m.get("message").and_then(|v| v.as_str()).unwrap_or("");
    let loc = if col > 0 {
        format!("{path}:{line}:{col}")
    } else {
        format!("{path}:{line}")
    };
    if code.is_empty() {
        format!("{loc} [{sev}] {msg}")
    } else {
        format!("{loc} [{sev}] ({code}) {msg}")
    }
}

fn is_lsp_rename_obj(map: &Map<String, Value>) -> bool {
    map.get("ok").is_some_and(|v| v.is_boolean())
        && map.get("symbol").is_some_and(|v| v.is_string())
        && map.get("newName").is_some_and(|v| v.is_string())
        && map.get("filesChanged").is_some_and(|v| v.is_number())
        && map.get("edits").is_some_and(|v| v.is_array())
}

fn format_lsp_rename(map: &Map<String, Value>) -> String {
    let sym = map.get("symbol").and_then(|v| v.as_str()).unwrap_or("");
    let new_name = map.get("newName").and_then(|v| v.as_str()).unwrap_or("");
    let files = map
        .get("filesChanged")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let header = format!("renamed {sym} -> {new_name} ({files} files)");
    let mut edit_lines = Vec::new();
    if let Some(edits) = map.get("edits").and_then(|v| v.as_array()) {
        for item in edits {
            if let Some(obj) = item.as_object() {
                let p = obj.get("path").and_then(|v| v.as_str()).unwrap_or("");
                let c = obj.get("count").and_then(|v| v.as_u64()).unwrap_or(1);
                if !p.is_empty() {
                    edit_lines.push(format!("{p} ({c} edits)"));
                }
            }
        }
    }
    if edit_lines.is_empty() {
        header
    } else {
        format!("{header}\n{}", fence_block("text", &edit_lines.join("\n")))
    }
}

fn is_patch_result_obj(map: &Map<String, Value>) -> bool {
    map.get("ok").is_some_and(|v| v.is_boolean())
        && map.get("path").is_some_and(|v| v.is_string())
        && map.get("replacements").is_some_and(|v| v.is_number())
        && map.get("linesChanged").is_some_and(|v| v.is_number())
}

fn format_patch_result(map: &Map<String, Value>) -> String {
    let ok = map.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    let path = map.get("path").and_then(|v| v.as_str()).unwrap_or("");
    let reps = map
        .get("replacements")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let changed = map
        .get("linesChanged")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let diff = map.get("diff").and_then(|v| v.as_str()).unwrap_or("");
    let syntax_delta = map
        .get("syntaxErrorsDelta")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let status = if ok { "patched" } else { "failed" };
    let mut out = format!("{status} {path} ({reps} replacements, {changed} lines changed)");
    if syntax_delta > 0 {
        out.push_str(&format!(
            "\nwarn: +{syntax_delta} syntax error(s) detected by tree-sitter"
        ));
    }
    if !diff.is_empty() {
        out.push_str("\n```diff\n");
        out.push_str(diff.trim_end());
        out.push_str("\n```");
    }
    out
}

fn is_match_obj(v: &Value) -> bool {
    let Some(m) = v.as_object() else {
        return false;
    };
    m.get("path").is_some_and(|x| x.is_string())
        && m.get("line").is_some_and(|x| x.is_number())
        && m.get("text").is_some_and(|x| x.is_string())
}

#[derive(Debug, Clone)]
struct MatchRow {
    line: u64,
    is_context: bool,
    text: String,
    symbol_header: Option<String>,
}

fn format_sandbox_symbol_header(
    path: &str,
    sym: Option<&str>,
    kind: Option<&str>,
    range: Option<[usize; 2]>,
) -> Option<String> {
    let clean_sym = sym.map(str::trim).filter(|s| !s.is_empty())?;
    let clean_kind = kind.map(str::trim).filter(|s| !s.is_empty());
    let prefix = if path.starts_with("./") { "" } else { "./" };
    let (range_part, len_part) = match range.filter(|[rs, re]| *rs > 0 && *re >= *rs) {
        Some([rs, re]) => (
            format!(":{rs}-{re}"),
            format!(" ({}L)", re.saturating_sub(rs) + 1),
        ),
        None => (String::new(), String::new()),
    };
    let tag = match clean_kind {
        Some(k) => format!(" [{k} {clean_sym}]"),
        None => format!(" [{clean_sym}]"),
    };
    Some(format!("{prefix}{path}{range_part}{len_part}{tag}"))
}

fn format_match_list(items: &[Value]) -> String {
    let mut groups: Vec<(String, Vec<MatchRow>)> = Vec::new();
    for item in items {
        let Some(m) = item.as_object() else {
            continue;
        };
        let path = m
            .get("path")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let line = m.get("line").and_then(|v| v.as_u64()).unwrap_or(0);
        let text = m
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim_end()
            .to_string();

        let symbol_header = {
            let sym = m.get("symbol").and_then(|v| v.as_str());
            let kind = m
                .get("symbolKind")
                .or_else(|| m.get("symbol_kind"))
                .and_then(|v| v.as_str());
            let range = m
                .get("symbolRange")
                .or_else(|| m.get("symbol_range"))
                .and_then(|v| v.as_array())
                .and_then(|arr| {
                    if arr.len() == 2 {
                        Some([arr[0].as_u64()? as usize, arr[1].as_u64()? as usize])
                    } else {
                        None
                    }
                });
            format_sandbox_symbol_header(&path, sym, kind, range)
        };

        let rows = if let Some((_, existing)) = groups.iter_mut().find(|(p, _)| *p == path) {
            existing
        } else {
            groups.push((path, Vec::new()));
            &mut groups.last_mut().expect("pushed group").1
        };

        let push_ctx = |rows: &mut Vec<MatchRow>, arr_key: &str, owner_header: Option<&str>| {
            if let Some(ctx_arr) = m.get(arr_key).and_then(|v| v.as_array()) {
                for ctx in ctx_arr {
                    if let (Some(cl), Some(ct)) = (
                        ctx.get("line").and_then(|v| v.as_u64()),
                        ctx.get("text").and_then(|v| v.as_str()),
                    ) {
                        if !rows.iter().any(|r| r.line == cl) {
                            rows.push(MatchRow {
                                line: cl,
                                is_context: true,
                                text: ct.trim_end().to_string(),
                                symbol_header: owner_header.map(str::to_string),
                            });
                        }
                    }
                }
            }
        };

        let owner_header = symbol_header.as_deref();
        push_ctx(rows, "before", owner_header);
        if let Some(existing) = rows.iter_mut().find(|r| r.line == line) {
            existing.is_context = false;
            existing.text = text;
            existing.symbol_header = symbol_header.clone();
        } else {
            rows.push(MatchRow {
                line,
                is_context: false,
                text,
                symbol_header: symbol_header.clone(),
            });
        }
        push_ctx(rows, "after", symbol_header.as_deref());
    }

    groups
        .into_iter()
        .map(|(path, mut rows)| {
            rows.sort_by_key(|r| r.line);
            let count = rows.iter().filter(|r| !r.is_context).count();
            let noun = if count == 1 { "match" } else { "matches" };
            let max_width = rows
                .iter()
                .map(|r| r.line.to_string().len())
                .max()
                .unwrap_or(1);
            let inferred = fence_lang_from_path(&path);
            let lang = if inferred.is_empty() {
                "text"
            } else {
                inferred
            };

            let mut unique_headers: Vec<&str> = Vec::new();
            for r in &rows {
                if !r.is_context {
                    if let Some(h) = r.symbol_header.as_deref() {
                        if !unique_headers.contains(&h) {
                            unique_headers.push(h);
                        }
                    }
                }
            }

            if unique_headers.len() == 1
                && rows
                    .iter()
                    .filter(|r| !r.is_context)
                    .all(|r| r.symbol_header.is_some())
            {
                let body = rows
                    .iter()
                    .map(|r| format!("{:>max_width$} | {}", r.line, r.text))
                    .collect::<Vec<_>>()
                    .join("\n");
                let suffix = if count > 1 {
                    format!(" ({count} {noun})")
                } else {
                    String::new()
                };
                format!(
                    "{}{suffix}\n{}",
                    unique_headers[0],
                    fence_block(lang, &body)
                )
            } else if unique_headers.is_empty() {
                let body = rows
                    .iter()
                    .map(|r| format!("{:>max_width$} | {}", r.line, r.text))
                    .collect::<Vec<_>>()
                    .join("\n");
                format!("{path} ({count} {noun})\n{}", fence_block(lang, &body))
            } else {
                // Multi-symbol file: keep each symbol header cleanly above its own matches and context
                let mut sections: Vec<(Option<String>, Vec<String>)> = Vec::new();
                for r in &rows {
                    let line_str = format!("{:>max_width$} | {}", r.line, r.text);
                    if sections.last().is_none_or(|(h, _)| h != &r.symbol_header) {
                        sections.push((r.symbol_header.clone(), Vec::new()));
                    }
                    sections
                        .last_mut()
                        .expect("section exists")
                        .1
                        .push(line_str);
                }
                sections
                    .into_iter()
                    .map(|(hdr, lines)| {
                        let header = hdr.unwrap_or_else(|| {
                            let prefix = if path.starts_with("./") { "" } else { "./" };
                            format!("{prefix}{path}")
                        });
                        format!("{header}\n{}", fence_block(lang, &lines.join("\n")))
                    })
                    .collect::<Vec<_>>()
                    .join("\n\n")
            }
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn is_hit_obj_map(m: &Map<String, Value>) -> bool {
    m.get("path").is_some_and(|x| x.is_string())
        && m.get("start").is_some_and(|x| x.is_number())
        && m.get("end").is_some_and(|x| x.is_number())
        && m.get("score").is_some_and(|x| x.is_number())
}

fn is_hit_obj(v: &Value) -> bool {
    v.as_object().is_some_and(is_hit_obj_map)
}

fn format_hit(m: &Map<String, Value>) -> String {
    let path = m.get("path").and_then(|v| v.as_str()).unwrap_or("");
    let start = m.get("start").and_then(|v| v.as_u64()).unwrap_or(0);
    let end = m.get("end").and_then(|v| v.as_u64()).unwrap_or(0);
    let score = m.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let match_pct = m
        .get("matchPct")
        .or_else(|| m.get("match_pct"))
        .and_then(|v| v.as_f64());
    let kind = m
        .get("kind")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    let symbol = m
        .get("symbol")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    let sig = m
        .get("sig")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    let snippet = m
        .get("snippet")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    let content = m
        .get("content")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());

    if let Some(visual_header) = smgrep_core::format_visual_hit_header(
        path,
        start as usize,
        symbol,
        sig,
        kind,
        score as f32,
        match_pct.map(|v| v as f32),
    ) {
        return visual_header;
    }

    let lang = fence_lang_from_path(path);
    let len_tag = if start > 0 && end >= start {
        format!(" ({}L)", end.saturating_sub(start) + 1)
    } else {
        String::new()
    };
    let mut out = if let Some(pct) = match_pct {
        let display_path = if path.starts_with("./") {
            path.to_string()
        } else {
            format!("./{path}")
        };
        let sym_tag = symbol.map(|s| format!(" [{s}]")).unwrap_or_default();
        format!("{display_path}:{start}-{end}{len_tag}{sym_tag} ({pct:.1}%)")
    } else {
        let tag = match (kind, symbol) {
            (Some(k), Some(s)) => format!(" [{k} {s}]"),
            (Some(k), None) => format!(" [{k}]"),
            (None, Some(s)) => format!(" [{s}]"),
            (None, None) => String::new(),
        };
        let mut s = format!("{path}:{start}-{end}{len_tag}{tag} ({score:.3})");
        if let Some(sig) = sig {
            let sig_first = sig
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("");
            let redundant =
                content.is_some_and(|code| !sig_first.is_empty() && code.contains(sig_first));
            if !redundant {
                let sig_lang = if lang.is_empty() { "text" } else { lang };
                s.push('\n');
                s.push_str(&fence_block(sig_lang, sig));
            }
        }
        s
    };

    if content.is_none() {
        if let Some(snip) = snippet {
            out.push('\n');
            out.push_str(&fence_block(lang, snip.trim_end()));
        }
    }
    if let Some(code) = content {
        out.push('\n');
        out.push_str(&fence_block(lang, code.trim_end()));
    }
    out
}

fn is_sym_obj(v: &Value) -> bool {
    let Some(m) = v.as_object() else {
        return false;
    };
    m.get("kind").is_some_and(|x| x.is_string())
        && m.get("name").is_some_and(|x| x.is_string())
        && m.get("start").is_some_and(|x| x.is_number())
        && m.get("end").is_some_and(|x| x.is_number())
        && !m.contains_key("score")
        && !m.contains_key("symbol")
        && !m.contains_key("content")
}

fn format_sym_list(items: &[Value]) -> String {
    type SymbolRows = Vec<(String, String)>;
    let mut groups: Vec<(Option<String>, SymbolRows)> = Vec::new();

    for item in items {
        let Some(m) = item.as_object() else {
            continue;
        };
        let path_key = m
            .get("path")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let start = m.get("start").and_then(|v| v.as_u64()).unwrap_or(0);
        let end = m.get("end").and_then(|v| v.as_u64()).unwrap_or(0);
        let range = format!("{start}-{end}");

        let kind = m.get("kind").and_then(|v| v.as_str()).unwrap_or("");
        let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let sig = m
            .get("sig")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let text = match sig {
            Some(s) => s.to_string(),
            None if !kind.is_empty() && !name.is_empty() => format!("{kind} {name}"),
            None if !name.is_empty() => name.to_string(),
            None => kind.to_string(),
        };

        if let Some((_, rows)) = groups.iter_mut().find(|(p, _)| *p == path_key) {
            rows.push((range, text));
        } else {
            groups.push((path_key, vec![(range, text)]));
        }
    }

    groups
        .into_iter()
        .map(|(path_opt, rows)| {
            let max_range_width = rows.iter().map(|(r, _)| r.len()).max().unwrap_or(1);
            let count = rows.len();
            let body = rows
                .into_iter()
                .map(|(range, text)| format!("{range:>max_range_width$} | {text}"))
                .collect::<Vec<_>>()
                .join("\n");
            let lang = path_opt
                .as_deref()
                .map(fence_lang_from_path)
                .filter(|s| !s.is_empty())
                .unwrap_or("text");
            let fenced = fence_block(lang, &body);
            match path_opt {
                Some(p) => {
                    let noun = if count == 1 { "symbol" } else { "symbols" };
                    format!("{p} ({count} {noun})\n{fenced}")
                }
                None => fenced,
            }
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

pub(crate) fn enforce_byte_budget(text: String, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text;
    }
    let orig_len = text.len();
    let base_notice = format!(
        "\n\n[truncated: {orig_len} bytes > {max_bytes} bytes limit — narrow limit/path or read target lines directly via host read_file]"
    );
    let reserve = base_notice.len() + 32;
    let keep_budget = max_bytes.saturating_sub(reserve);
    let mut cut = keep_budget.min(text.len());
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    // Prefer breaking at a newline to keep truncated output readable.
    if let Some(nl) = text[..cut].rfind('\n') {
        if nl > cut / 2 {
            cut = nl;
        }
    }
    let last_line_note = text[..cut]
        .lines()
        .rev()
        .find_map(|line| {
            let (num, _) = line.split_once(" | ")?;
            num.trim().parse::<usize>().ok()
        })
        .map(|ln| format!(" (stopped at line {ln})"))
        .unwrap_or_default();
    let notice = format!(
        "\n\n[truncated{last_line_note}: {orig_len} bytes > {max_bytes} bytes limit — narrow limit/path or read target lines directly via host read_file]"
    );
    // If notice alone exceeds `max_bytes`, clamp cleanly on a UTF-8 char boundary.
    if notice.len() >= max_bytes {
        let mut end = max_bytes.min(notice.len());
        while end > 0 && !notice.is_char_boundary(end) {
            end -= 1;
        }
        return notice[..end].to_string();
    }
    // If notice was shorter than reserved slack, we still strictly obey `max_bytes`.
    if cut + notice.len() > max_bytes {
        let tight = max_bytes.saturating_sub(notice.len());
        cut = tight.min(text.len());
        while cut > 0 && !text.is_char_boundary(cut) {
            cut -= 1;
        }
    }
    let mut truncated = text[..cut].to_string();
    truncated.push_str(&notice);
    truncated
}

fn is_git_diff_obj(map: &Map<String, Value>) -> bool {
    map.get("branch").is_some_and(|v| v.is_string())
        && map.get("clean").is_some_and(|v| v.is_boolean())
        && map.get("files").is_some_and(|v| v.is_array())
}

fn format_git_diff(map: &Map<String, Value>) -> String {
    let branch = map.get("branch").and_then(|v| v.as_str()).unwrap_or("HEAD");
    let clean = map.get("clean").and_then(|v| v.as_bool()).unwrap_or(false);
    let files = map
        .get("files")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let mut parts = Vec::new();
    if clean || files.is_empty() {
        parts.push(format!("branch={branch} | clean"));
    } else {
        let mut file_lines = Vec::new();
        for f in &files {
            if let Some(obj) = f.as_object() {
                let status = obj.get("status").and_then(|v| v.as_str()).unwrap_or("M");
                let path = obj.get("path").and_then(|v| v.as_str()).unwrap_or("");
                let added = obj.get("added").and_then(|v| v.as_u64()).unwrap_or(0);
                let deleted = obj.get("deleted").and_then(|v| v.as_u64()).unwrap_or(0);
                file_lines.push(format!("{status}  {path} (+{added}/-{deleted})"));
            }
        }
        parts.push(format!(
            "branch={branch} | {} changed\n{}",
            files.len(),
            fence_block("text", &file_lines.join("\n"))
        ));
    }

    if let Some(patch) = map.get("patch").and_then(|v| v.as_str()) {
        let trimmed = patch.trim_end();
        if !trimmed.is_empty() {
            parts.push(fence_block("diff", trimmed));
        }
    }

    parts.join("\n")
}

fn is_git_commit_obj(map: &Map<String, Value>) -> bool {
    map.get("hash").is_some_and(|v| v.is_string())
        && map.get("date").is_some_and(|v| v.is_string())
        && map.get("author").is_some_and(|v| v.is_string())
        && map.get("subject").is_some_and(|v| v.is_string())
}

fn format_git_commit(map: &Map<String, Value>) -> String {
    let hash = map.get("hash").and_then(|v| v.as_str()).unwrap_or("");
    let date = map.get("date").and_then(|v| v.as_str()).unwrap_or("");
    let author = map.get("author").and_then(|v| v.as_str()).unwrap_or("");
    let subject = map.get("subject").and_then(|v| v.as_str()).unwrap_or("");
    let files: Vec<&str> = map
        .get("files")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    smgrep_core::format_git_commit_entry(hash, date, author, subject, &files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn renders_all_compact_types_and_omits_empty_logs() {
        // Match[]
        let matches = json!([
            {"path": "src/a.rs", "line": 12, "col": 5, "text": "pub fn foo()"}
        ]);
        assert_eq!(
            render_compact_output(&matches, &[], 8192),
            "src/a.rs (1 match)\n```rs\n12 | pub fn foo()\n```"
        );

        // Hit[] skim-first (sem content, e.g. smg.def)
        let hits = json!([
            {"path": "src/read.rs", "start": 10, "end": 28, "symbol": "read_lines", "kind": "function", "sig": "pub fn read_lines()", "score": 0.875}
        ]);
        assert_eq!(
            render_compact_output(&hits, &[], 8192),
            "src/read.rs:10-28 (19L) [function read_lines] (0.875)\n```rs\npub fn read_lines()\n```"
        );

        // Diag[] includes column when col > 0
        let diags = json!([
            {"path": "src/lib.rs", "line": 42, "col": 7, "severity": "error", "code": "E0308", "message": "mismatched types"}
        ]);
        assert_eq!(
            render_compact_output(&diags, &[], 8192),
            "```text\nsrc/lib.rs:42:7 [error] (E0308) mismatched types\n```"
        );

        // Hit[] com content: true
        let hits_content = json!([
            {"path": "src/read.rs", "start": 10, "end": 12, "symbol": "read_lines", "kind": "function", "sig": "pub fn read_lines()", "score": 0.875, "content": "pub fn read_lines() {}"}
        ]);
        assert!(render_compact_output(&hits_content, &[], 8192)
            .contains("```rs\npub fn read_lines() {}\n```"));

        // Sym[] (sem e com path)
        let syms_no_path = json!([
            {"kind": "function", "name": "read_lines", "start": 10, "end": 28, "sig": "pub fn read_lines()"}
        ]);
        assert_eq!(
            render_compact_output(&syms_no_path, &[], 8192),
            "```text\n10-28 | pub fn read_lines()\n```"
        );
        let syms_with_path = json!([
            {"path": "src/read.rs", "kind": "function", "name": "read_lines", "start": 9, "end": 28, "sig": "pub fn read_lines()"},
            {"path": "src/read.rs", "kind": "module", "name": "tests", "start": 100, "end": 120}
        ]);
        assert_eq!(
            render_compact_output(&syms_with_path, &[], 8192),
            "src/read.rs (2 symbols)\n```rs\n   9-28 | pub fn read_lines()\n100-120 | module tests\n```"
        );

        // string[]
        let files = json!(["src/a.rs", "src/b.rs"]);
        assert_eq!(
            render_compact_output(&files, &[], 8192),
            "```text\nsrc/a.rs\nsrc/b.rs\n```"
        );

        // Status
        let status = json!({
            "ready": true, "model": "embeddinggemma-2-q8-768", "dims": 768, "files": 37, "chunks": 468, "sizeMb": 2.2
        });
        assert_eq!(
            render_compact_output(&status, &[], 8192),
            "ready | model=embeddinggemma-2-q8-768 (768d) | files=37 | chunks=468 | index=2.2MB"
        );
        let stale_status = json!({
            "ready": true, "model": "embeddinggemma-2-q8-768", "dims": 768, "files": 10, "chunks": 40, "sizeMb": 1.0, "staleFiles": 3
        });
        assert_eq!(
            render_compact_output(&stale_status, &[], 8192),
            "ready | model=embeddinggemma-2-q8-768 (768d) | files=10 | chunks=40 | index=1.0MB | stale=3 (reindex needed: smgrep index)"
        );
        let removed_model_status = json!({
            "ready": true, "model": "mxbai-xsmall", "dims": 384, "files": 10, "chunks": 40, "sizeMb": 1.0, "staleFiles": 3, "unsupportedModel": true
        });
        assert_eq!(
            render_compact_output(&removed_model_status, &[], 8192),
            "not-ready | model=mxbai-xsmall (384d) | files=10 | chunks=40 | index=1.0MB | unsupported model (rebuild needed: smgrep index --switch-model)"
        );
    }

    #[test]
    fn renders_grouped_object_conditional_logs_and_truncation() {
        let grouped = json!({
            "daemon": [{"path": "src/daemon.rs", "line": 42, "col": 1, "text": "pub async fn start_daemon"}],
            "emptyList": []
        });
        let rendered = render_compact_output(&grouped, &[], 8192);
        assert!(rendered.contains(
            "## daemon (1)\nsrc/daemon.rs (1 match)\n```rs\n42 | pub async fn start_daemon"
        ));
        assert!(rendered.contains("## emptyList (0)\n(empty)"));
        assert!(!rendered.contains("## logs"));

        let with_logs = render_compact_output(&grouped, &["step 1 ok".to_string()], 8192);
        assert!(with_logs.contains("## logs\nstep 1 ok"));

        // Truncamento em 8 KB (ou budget menor)
        let huge: Vec<Value> = (0..300)
            .map(|i| {
                json!(format!(
                    "crates/smgrep-engine/src/very_long_file_name_{i:04}.rs"
                ))
            })
            .collect();
        let out = render_compact_output(&Value::Array(huge), &[], 512);
        assert!(out.len() <= 512);
        assert!(out.contains("[truncated:"));
    }

    #[test]
    fn warn_logs_appear_before_result_and_survive_24kb_truncation() {
        let big_body = Value::String("x".repeat(30 * 1024));
        let logs = vec![
            "step 1 ok".to_string(),
            "warn: smg.diag processed first 25 of 28 paths (3 skipped)".to_string(),
            "warn: smg.diag reached limit 25".to_string(),
        ];
        let out = render_compact_output(&big_body, &logs, smgrep_core::DEFAULT_MAX_OUTPUT_BYTES);
        assert!(out.len() <= smgrep_core::DEFAULT_MAX_OUTPUT_BYTES);
        assert!(out.contains("[truncated:"));
        assert!(
            out.starts_with(
                "warn: smg.diag processed first 25 of 28 paths (3 skipped)\nwarn: smg.diag reached limit 25\n\n"
            ),
            "warnings must precede result: {:?}",
            &out[..out.len().min(160)]
        );
        assert!(
            !out.contains("## logs\nstep 1 ok"),
            "trailing non-warn logs should be truncated with the tail past 24 KB"
        );
    }

    #[test]
    fn renders_calibrated_match_pct_and_centered_snippet() {
        let hits = json!([
            {
                "path": "src/search.rs",
                "start": 10,
                "end": 42,
                "score": 1.15,
                "matchPct": 72.8,
                "snippet": "  10 | pub fn hybrid_search() {\n  ...\n  25 |   let score = 0.60 * z_score;"
            },
            {
                "path": "src/auth.rs",
                "start": 1,
                "end": 12,
                "symbol": "verify_token",
                "kind": "function",
                "score": 1.05,
                "matchPct": 68.4,
                "snippet": "   1 | pub fn verify_token(tok: &str) -> bool {"
            }
        ]);
        let rendered = render_compact_output(&hits, &[], 8192);
        assert!(rendered.starts_with("./src/search.rs:10-42 (33L) (72.8%)\n"));
        assert!(rendered.contains("./src/auth.rs:1-12 (12L) [verify_token] (68.4%)\n"));
        assert!(rendered.contains("25 |   let score = 0.60 * z_score;"));
        assert!(rendered.contains("```rs\n"));
    }

    #[test]
    fn renders_read_symbol_array_as_compact_blocks() {
        let items = json!([
            {
                "path": "src/a.kt",
                "symbol": "alpha",
                "kind": "function",
                "start": 10,
                "end": 12,
                "truncated": false,
                "content": "10 | fun alpha() = 1"
            },
            {
                "path": "src/a.kt",
                "symbol": "beta",
                "kind": "function",
                "start": 20,
                "end": 22,
                "truncated": false,
                "content": "20 | fun beta() = 2"
            }
        ]);
        let rendered = render_compact_output(&items, &[], 8192);
        assert!(
            rendered.contains("src/a.kt:10-12 [function alpha]\n```kotlin\n10 | fun alpha() = 1")
        );
        assert!(rendered.contains("src/a.kt:20-22 [function beta]\n```kotlin\n20 | fun beta() = 2"));
    }

    #[test]
    fn infers_fence_language_from_extension() {
        assert_eq!(fence_lang_from_path("apps/web/src/lib/utils.ts"), "ts");
        assert_eq!(fence_lang_from_path("apps/web/src/app/page.tsx"), "tsx");
        assert_eq!(
            fence_lang_from_path("crates/smgrep-engine/src/lsp.rs"),
            "rs"
        );
        assert_eq!(fence_lang_from_path("scripts/run.py"), "py");
        assert_eq!(
            fence_lang_from_path("app/src/LiveRecoveryPolicy.kt"),
            "kotlin"
        );
        assert_eq!(fence_lang_from_path("app/build.gradle.kts"), "kotlin");
        assert_eq!(fence_lang_from_path("README"), "");
    }

    #[test]
    fn renders_visual_and_pdf_hits_cleanly_without_binary_snippets() {
        let hits = json!([
            {
                "path": "docs/architecture.pdf",
                "start": 2,
                "end": 3,
                "symbol": "page 2/3",
                "kind": "visual:pdf_page",
                "sig": "1120x865",
                "score": 0.91,
                "matchPct": 84.2
            },
            {
                "path": "./assets/diagram.png",
                "start": 1,
                "end": 1,
                "symbol": "1120x487",
                "kind": "visual:image",
                "sig": "1120x487",
                "score": 0.88,
                "matchPct": 89.1
            },
            {
                "path": "calls/reuniao.mp3",
                "start": 30,
                "end": 60,
                "symbol": "30-60",
                "kind": "audio:clip",
                "sig": "16000Hz",
                "score": 0.88,
                "matchPct": 89.1
            }
        ]);
        let rendered = render_compact_output(&hits, &[], 8192);
        assert_eq!(
            rendered,
            "./docs/architecture.pdf [page 2, visual] (84.2%)\n\n./assets/diagram.png [visual 1120x487] (89.1%)\n\n./calls/reuniao.mp3 [00:30-01:00, audio] (89.1%)"
        );

        // Object containing only multiline read strings uses `## key` sections consistently
        let reads_only = json!({
            "hygiene": "crates/smgrep-engine/src/search.rs:360-362\n```rs\n360 | pub fn hygiene()\n```",
            "other": "crates/smgrep-engine/src/models.rs:1-2\n```rs\n1 | pub const X: usize = 1;\n```"
        });
        let reads_rendered = render_compact_output(&reads_only, &[], 8192);
        assert!(
            reads_rendered.starts_with("## hygiene\ncrates/smgrep-engine/src/search.rs:360-362\n")
        );
        assert!(reads_rendered.contains("## other\ncrates/smgrep-engine/src/models.rs:1-2\n"));

        // Grouping object containing a single Hit + Status renders sections instead of minified JSON
        let single_hit_group = json!({
            "best": {
                "path": "src/auth.rs",
                "start": 10,
                "end": 22,
                "symbol": "check_token",
                "score": 0.92,
                "matchPct": 88.0
            },
            "status": {
                "ready": true,
                "model": "embeddinggemma-2-q8-768",
                "dims": 768,
                "files": 12,
                "chunks": 48,
                "sizeMb": 0.4
            }
        });
        let grouped_hit = render_compact_output(&single_hit_group, &[], 8192);
        assert!(grouped_hit.contains("## best\n./src/auth.rs:10-22 (13L) [check_token] (88.0%)"));
        assert!(grouped_hit.contains("## status\nready | model=embeddinggemma-2-q8-768 (768d)"));
    }

    #[test]
    fn renders_multi_file_outline_and_grep_context_cleanly() {
        let multi_syms = json!([
            { "path": "src/a.rs", "kind": "function", "name": "foo", "start": 1, "end": 4, "sig": "pub fn foo()" },
            { "path": "src/b.kt", "kind": "class", "name": "Policy", "start": 3, "end": 12, "sig": "class Policy" }
        ]);
        let syms_out = render_compact_output(&multi_syms, &[], 8192);
        assert!(syms_out.contains("src/a.rs (1 symbol)\n```rs\n1-4 | pub fn foo()"));
        assert!(syms_out.contains("src/b.kt (1 symbol)\n```kotlin\n3-12 | class Policy"));

        let ctx_matches = json!([
            {
                "path": "src/a.rs",
                "line": 10,
                "col": 1,
                "text": "let ok = verify();",
                "symbol": "check",
                "symbolKind": "function",
                "symbolRange": [8, 12],
                "before": [{ "line": 9, "text": "// check token" }],
                "after": [{ "line": 11, "text": "return ok;" }]
            }
        ]);
        let ctx_out = render_compact_output(&ctx_matches, &[], 8192);
        assert!(ctx_out.contains("./src/a.rs:8-12 (5L) [function check]\n```rs\n 9 | // check token\n10 | let ok = verify();\n11 | return ok;\n```"));
    }

    #[test]
    fn truncated_read_symbol_and_byte_budget_report_stopped_line() {
        let sym = json!({
            "path": "src/giant.rs",
            "symbol": "giant_fn",
            "kind": "function",
            "start": 120,
            "end": 519,
            "totalLines": 1000,
            "truncated": true,
            "content": "120 | pub fn giant_fn() {\n519 |     let x = 399;"
        });
        let rendered = render_compact_output(&sym, &[], 8192);
        assert!(
            rendered.contains("truncated at line 519, total 1000 lines; continues at 520-1119"),
            "{rendered}"
        );

        let numbered = (120..=220)
            .map(|i| format!("{i} | let value_{i} = \"abcdefghijklmnopqrstuvwxyz\";"))
            .collect::<Vec<_>>()
            .join("\n");
        let capped = enforce_byte_budget(numbered, 400);
        assert!(capped.len() <= 400, "len={} > 400", capped.len());
        assert!(
            capped.contains("truncated (stopped at line "),
            "expected stopped line in notice: {capped}"
        );
    }

    #[test]
    fn p0_06_multi_symbol_context_lines_stay_under_owning_symbol_header() {
        let matches = json!([
            {
                "path": "src/multi.rs",
                "line": 10,
                "col": 1,
                "text": "let a = needle();",
                "symbol": "alpha",
                "symbolKind": "function",
                "symbolRange": [8, 12],
                "before": [{ "line": 9, "text": "// alpha before" }],
                "after": [{ "line": 11, "text": "// alpha after" }]
            },
            {
                "path": "src/multi.rs",
                "line": 20,
                "col": 1,
                "text": "let b = needle();",
                "symbol": "beta",
                "symbolKind": "function",
                "symbolRange": [18, 22],
                "before": [{ "line": 19, "text": "// beta before" }],
                "after": [{ "line": 21, "text": "// beta after" }]
            }
        ]);
        let out = render_compact_output(&matches, &[], 8192);
        let alpha_pos = out.find("[function alpha]").expect("alpha header missing");
        let beta_pos = out.find("[function beta]").expect("beta header missing");
        let beta_before_pos = out
            .find("// beta before")
            .expect("beta before context missing");
        assert!(
            beta_before_pos > beta_pos && alpha_pos < beta_pos,
            "beta's leading context leaked under alpha's header!\n{out}"
        );
        let alpha_after_pos = out
            .find("// alpha after")
            .expect("alpha after context missing");
        assert!(
            alpha_after_pos > alpha_pos && alpha_after_pos < beta_pos,
            "alpha's trailing context leaked under beta's header!\n{out}"
        );
    }

    #[test]
    fn p1_20_enforce_byte_budget_never_exceeds_tiny_max_bytes() {
        let out = enforce_byte_budget("x".repeat(200), 20);
        assert!(
            out.len() <= 20,
            "enforce_byte_budget exceeded max_bytes=20: len={} out={out:?}",
            out.len()
        );
        let utf8 = enforce_byte_budget("ééééééééééééééé".repeat(10), 7);
        assert!(utf8.len() <= 7);
    }

    #[test]
    fn deduplicates_sig_fence_when_contained_in_content() {
        let with_content = json!([{
            "path": "src/auth.rs",
            "start": 10,
            "end": 12,
            "symbol": "verify_token",
            "kind": "function",
            "sig": "pub fn verify_token(tok: &str) -> bool",
            "score": 0.95,
            "content": "10 | pub fn verify_token(tok: &str) -> bool {\n11 |     true\n12 | }"
        }]);
        let rendered = render_compact_output(&with_content, &[], 8192);
        assert_eq!(
            rendered.matches("```").count(),
            2,
            "expected single fenced block when content already includes sig:\n{rendered}"
        );

        let without_content = json!([{
            "path": "src/auth.rs",
            "start": 10,
            "end": 12,
            "symbol": "verify_token",
            "kind": "function",
            "sig": "pub fn verify_token(tok: &str) -> bool",
            "score": 0.95
        }]);
        let rendered_sig_only = render_compact_output(&without_content, &[], 8192);
        assert_eq!(rendered_sig_only.matches("```").count(), 2);
        assert!(rendered_sig_only.contains("pub fn verify_token(tok: &str) -> bool"));

        let distinct_sig = json!([{
            "path": "src/auth.rs",
            "start": 10,
            "end": 12,
            "symbol": "verify_token",
            "kind": "function",
            "sig": "pub fn verify_token(tok: &str) -> bool",
            "score": 0.95,
            "content": "11 |     true\n12 | }"
        }]);
        let rendered_both = render_compact_output(&distinct_sig, &[], 8192);
        assert_eq!(
            rendered_both.matches("```").count(),
            4,
            "expected both sig and content fences when sig is absent from content:\n{rendered_both}"
        );
    }
}
