use super::file_uri_to_path;
use crate::patch::{
    check_path_allowed_for_write, commit_atomic_edit, encode_preserving_format,
    load_file_preserving_format, sha256_bytes,
};
use anyhow::{bail, Context, Result};
use serde_json::Value;
use smgrep_core::{normalize_rel_path, LspRenameResult, RenameFileEdit};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
struct TextEditSpan {
    start_line: usize,
    start_char: usize,
    end_line: usize,
    end_char: usize,
    new_text: String,
}

fn collect_text_edits(val: &Value, symbol: &str, out: &mut Vec<TextEditSpan>) -> Result<()> {
    let Some(arr) = val.as_array() else {
        bail!("Malformed LSP WorkspaceEdit: expected edits array for '{symbol}'.");
    };
    for item in arr {
        let Some(obj) = item.as_object() else {
            bail!("Malformed LSP WorkspaceEdit: edit item is not an object for '{symbol}'.");
        };
        let Some(range) = obj.get("range") else {
            bail!("Malformed LSP WorkspaceEdit: missing edit range for '{symbol}'.");
        };
        let Some(start) = range.get("start") else {
            bail!("Malformed LSP WorkspaceEdit: missing range.start for '{symbol}'.");
        };
        let Some(end) = range.get("end") else {
            bail!("Malformed LSP WorkspaceEdit: missing range.end for '{symbol}'.");
        };
        let (Some(start_line), Some(start_char), Some(end_line), Some(end_char)) = (
            start.get("line").and_then(|v| v.as_u64()),
            start.get("character").and_then(|v| v.as_u64()),
            end.get("line").and_then(|v| v.as_u64()),
            end.get("character").and_then(|v| v.as_u64()),
        ) else {
            bail!("Malformed LSP WorkspaceEdit: invalid range coordinates for '{symbol}'.");
        };
        let Some(new_text) = obj.get("newText").and_then(|v| v.as_str()) else {
            bail!("Malformed LSP WorkspaceEdit: missing newText string for '{symbol}'.");
        };
        out.push(TextEditSpan {
            start_line: start_line as usize,
            start_char: start_char as usize,
            end_line: end_line as usize,
            end_char: end_char as usize,
            new_text: new_text.to_string(),
        });
    }
    Ok(())
}

fn build_line_starts(text_lf: &str) -> Vec<usize> {
    let mut starts = vec![0usize];
    for (idx, b) in text_lf.bytes().enumerate() {
        if b == b'\n' {
            starts.push(idx + 1);
        }
    }
    starts
}

fn line_col_to_byte_offset(
    text_lf: &str,
    line_starts: &[usize],
    line0: usize,
    utf16_char0: usize,
    has_bom: bool,
) -> usize {
    let Some(&line_start) = line_starts.get(line0) else {
        return text_lf.len();
    };
    let line_end = match line_starts.get(line0 + 1) {
        Some(&next_start) => next_start.saturating_sub(1),
        None => text_lf.len(),
    };
    let line_str = &text_lf[line_start..line_end];
    // LSP servers see raw disk/didOpen text including UTF-8 BOM (1 UTF-16 code unit on line 0),
    // while `load_file_preserving_format` strips BOM from `text_lf` and restores it on write.
    let target_units = if has_bom && line0 == 0 {
        utf16_char0.saturating_sub(1)
    } else {
        utf16_char0
    };

    let mut units = 0usize;
    for (byte_idx, ch) in line_str.char_indices() {
        if units >= target_units {
            return line_start + byte_idx;
        }
        units += ch.len_utf16();
    }
    line_end
}

#[derive(Clone, Copy)]
pub(super) enum RenamePersistPhase {
    Commit,
    Rollback,
}

struct StagedRenameFile {
    canon_target: PathBuf,
    rel: String,
    orig_sha256: [u8; 32],
    orig_bytes: Vec<u8>,
    final_sha256: [u8; 32],
    final_bytes: Vec<u8>,
    edit_count: usize,
}

fn collect_workspace_edit_targets(
    workspace_edit: &Value,
    symbol: &str,
) -> Result<Vec<(PathBuf, Vec<TextEditSpan>)>> {
    if workspace_edit.is_null() {
        bail!("LSP rename returned null WorkspaceEdit for '{symbol}'.");
    }

    let mut targets: Vec<(PathBuf, Vec<TextEditSpan>)> = Vec::new();
    let mut had_doc_changes = false;

    if let Some(doc_changes) = workspace_edit
        .get("documentChanges")
        .and_then(|v| v.as_array())
    {
        had_doc_changes = true;
        for dc in doc_changes {
            if !dc.is_object() {
                bail!(
                    "Malformed LSP WorkspaceEdit: documentChanges entry is not an object for '{symbol}'."
                );
            }
            if let Some(kind) = dc.get("kind").and_then(|v| v.as_str()) {
                bail!(
                    "LSP rename returned unsupported workspace operation '{kind}' for '{symbol}'."
                );
            }
            let Some(uri) = dc
                .get("textDocument")
                .and_then(|td| td.get("uri"))
                .and_then(|u| u.as_str())
            else {
                bail!("Malformed LSP WorkspaceEdit: missing textDocument.uri for '{symbol}'.");
            };
            let Some(abs) = file_uri_to_path(uri) else {
                bail!("Malformed LSP WorkspaceEdit: invalid file URI '{uri}' for '{symbol}'.");
            };
            let Some(edits_val) = dc.get("edits") else {
                bail!("Malformed LSP WorkspaceEdit: missing edits array for '{uri}'.");
            };
            let mut spans = Vec::new();
            collect_text_edits(edits_val, symbol, &mut spans)?;
            if !spans.is_empty() {
                targets.push((abs, spans));
            }
        }
    }

    // Per LSP spec, fall back to `changes` only when `documentChanges` is absent or empty.
    if targets.is_empty() && !had_doc_changes {
        if let Some(changes) = workspace_edit.get("changes").and_then(|v| v.as_object()) {
            for (uri, edits_val) in changes {
                let Some(abs) = file_uri_to_path(uri) else {
                    bail!("Malformed LSP WorkspaceEdit: invalid file URI '{uri}' for '{symbol}'.");
                };
                let mut spans = Vec::new();
                collect_text_edits(edits_val, symbol, &mut spans)?;
                if !spans.is_empty() {
                    targets.push((abs, spans));
                }
            }
        }
    }

    Ok(targets)
}

#[cfg(test)]
pub(super) fn apply_workspace_edit(
    workspace_root: &Path,
    symbol: &str,
    new_name: &str,
    workspace_edit: &Value,
) -> Result<LspRenameResult> {
    apply_workspace_edit_with_hooks(
        workspace_root,
        symbol,
        new_name,
        workspace_edit,
        &HashMap::new(),
        |_, _, _| {},
    )
}

/// Validates pre-LSP file hashes, workspace boundaries, and non-overlapping O(n)
/// byte ranges across every `WorkspaceEdit` target in memory before committing each
/// file atomically; rolls back already-written files in reverse on any failure.
pub(super) fn apply_workspace_edit_with_hooks<F>(
    workspace_root: &Path,
    symbol: &str,
    new_name: &str,
    workspace_edit: &Value,
    expected_hashes: &HashMap<PathBuf, [u8; 32]>,
    mut before_persist_hook: F,
) -> Result<LspRenameResult>
where
    F: FnMut(RenamePersistPhase, usize, &Path),
{
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
    let raw_targets = collect_workspace_edit_targets(workspace_edit, symbol)?;

    // Phase 1a: Canonicalize, enforce workspace boundaries/write guards, and merge by canonical path.
    let mut per_canon_file: BTreeMap<PathBuf, Vec<TextEditSpan>> = BTreeMap::new();
    for (abs_path, spans) in raw_targets {
        let canon_target = abs_path
            .canonicalize()
            .with_context(|| format!("Invalid rename target {}", abs_path.display()))?;
        if !canon_target.starts_with(&canon_root) {
            bail!("Write blocked outside workspace ({})", abs_path.display());
        }
        check_path_allowed_for_write(&canon_root, &canon_target)?;
        per_canon_file
            .entry(canon_target)
            .or_default()
            .extend(spans);
    }

    if per_canon_file.is_empty() {
        bail!("LSP rename returned zero edits for '{symbol}'.");
    }

    // Phase 1b: Load every target file, check pre-LSP hash consistency, map O(n) offsets,
    // verify spans do not invert or overlap, and encode all writes in memory.
    let mut staged: Vec<StagedRenameFile> = Vec::with_capacity(per_canon_file.len());
    for (canon_target, mut spans) in per_canon_file {
        let rel = normalize_rel_path(&canon_root, &canon_target)?;
        let loaded = load_file_preserving_format(&canon_target, &rel)?;

        // Pre-LSP hash check covers all already-opened docs; unopened targets still undergo
        // commit-time SHA-256 anti-TOCTOU verification in `commit_atomic_edit`.
        if let Some(expected_sha256) = expected_hashes.get(&canon_target) {
            if loaded.raw_sha256 != *expected_sha256 {
                bail!(
                    "Concurrency conflict: '{rel}' changed while LSP was computing rename. Retry the operation."
                );
            }
        }

        for sp in &spans {
            if sp.end_line < sp.start_line
                || (sp.end_line == sp.start_line && sp.end_char < sp.start_char)
            {
                bail!("Invalid inverted LSP edit range in '{rel}' for '{symbol}'.");
            }
        }

        // Sort reverse by start position so byte replacements apply cleanly back-to-front.
        spans.sort_by(|a, b| {
            b.start_line
                .cmp(&a.start_line)
                .then_with(|| b.start_char.cmp(&a.start_char))
                .then_with(|| b.end_line.cmp(&a.end_line))
                .then_with(|| b.end_char.cmp(&a.end_char))
        });

        let line_starts = build_line_starts(&loaded.text_lf);
        let mut resolved_ranges: Vec<(usize, usize, String)> = Vec::with_capacity(spans.len());
        let mut prev_start_b: Option<usize> = None;
        for sp in &spans {
            let start_b = line_col_to_byte_offset(
                &loaded.text_lf,
                &line_starts,
                sp.start_line,
                sp.start_char,
                loaded.has_bom,
            );
            let end_b = line_col_to_byte_offset(
                &loaded.text_lf,
                &line_starts,
                sp.end_line,
                sp.end_char,
                loaded.has_bom,
            );
            if end_b < start_b {
                bail!("Invalid LSP edit byte range in '{rel}' for '{symbol}'.");
            }
            if let Some(prev_start) = prev_start_b {
                if end_b > prev_start {
                    bail!("Overlapping LSP edit ranges in '{rel}' for '{symbol}'.");
                }
            }
            resolved_ranges.push((start_b, end_b, sp.new_text.replace("\r\n", "\n")));
            prev_start_b = Some(start_b);
        }

        let mut content = loaded.text_lf;
        for (start_b, end_b, new_lf) in resolved_ranges {
            content.replace_range(start_b..end_b, &new_lf);
        }

        let final_bytes = encode_preserving_format(&content, loaded.has_bom, loaded.uses_crlf);
        let final_sha256 = sha256_bytes(&final_bytes);
        staged.push(StagedRenameFile {
            canon_target,
            rel,
            orig_sha256: loaded.raw_sha256,
            orig_bytes: loaded.raw_bytes,
            final_sha256,
            final_bytes,
            edit_count: spans.len(),
        });
    }

    // Phase 2: Commit staged files atomically; roll back already-written files in reverse on any failure.
    let mut committed: Vec<usize> = Vec::with_capacity(staged.len());
    let mut file_edits: Vec<RenameFileEdit> = Vec::with_capacity(staged.len());
    for (idx, file) in staged.iter().enumerate() {
        let res = commit_atomic_edit(
            &file.canon_target,
            &file.rel,
            &file.orig_sha256,
            &file.final_bytes,
            |p| before_persist_hook(RenamePersistPhase::Commit, idx, p),
        );
        match res {
            Ok(()) => {
                committed.push(idx);
                file_edits.push(RenameFileEdit {
                    path: file.rel.clone(),
                    count: file.edit_count,
                });
            }
            Err(err) => {
                let mut rolled_back = 0usize;
                let mut rollback_errs = Vec::new();
                for &prev_idx in committed.iter().rev() {
                    let prev = &staged[prev_idx];
                    match commit_atomic_edit(
                        &prev.canon_target,
                        &prev.rel,
                        &prev.final_sha256,
                        &prev.orig_bytes,
                        |p| before_persist_hook(RenamePersistPhase::Rollback, prev_idx, p),
                    ) {
                        Ok(()) => rolled_back += 1,
                        Err(rb_err) => rollback_errs.push(format!("{}: {rb_err}", prev.rel)),
                    }
                }
                if rollback_errs.is_empty() {
                    return Err(err.context(format!(
                        "Rename aborted at '{}' (rolled back {rolled_back} file(s))",
                        file.rel
                    )));
                }
                return Err(err.context(format!(
                    "Rename aborted at '{}'; rollback failed after restoring {rolled_back} file(s): {}",
                    file.rel,
                    rollback_errs.join("; ")
                )));
            }
        }
    }

    Ok(LspRenameResult {
        ok: true,
        symbol: symbol.to_string(),
        new_name: new_name.to_string(),
        files_changed: file_edits.len(),
        edits: file_edits,
    })
}

#[cfg(test)]
mod bom_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn p0_07_utf8_bom_line0_coordinates_do_not_corrupt_rename() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("index.ts");
        let code_no_bom = "export function foo(): number { return 1; }\nexport const x = foo();\n";
        let mut raw = vec![0xEFu8, 0xBB, 0xBF];
        raw.extend_from_slice(code_no_bom.as_bytes());
        std::fs::write(&file, &raw).unwrap();

        let uri = super::super::path_to_file_uri(&file.canonicalize().unwrap());
        // Exact WorkspaceEdit returned by real typescript-language-server on BOM-prefixed file:
        let workspace_edit = json!({
            "changes": {
                uri: [
                    { "newText": "bar", "range": { "start": { "line": 0, "character": 17 }, "end": { "line": 0, "character": 20 } } },
                    { "newText": "bar", "range": { "start": { "line": 1, "character": 17 }, "end": { "line": 1, "character": 20 } } }
                ]
            }
        });

        let res = apply_workspace_edit(dir.path(), "foo", "bar", &workspace_edit).unwrap();
        assert!(res.ok);
        let after = std::fs::read(&file).unwrap();
        assert!(after.starts_with(&[0xEF, 0xBB, 0xBF]), "UTF-8 BOM lost");
        let after_str = std::str::from_utf8(&after[3..]).unwrap();
        assert_eq!(
            after_str, "export function bar(): number { return 1; }\nexport const x = bar();\n",
            "line 0 rename corrupted under UTF-8 BOM"
        );
    }

    #[test]
    fn p1_21_malformed_document_changes_fails_closed_without_partial_write() {
        let dir = tempfile::TempDir::new().unwrap();
        let good = dir.path().join("good.ts");
        std::fs::write(&good, "export const foo = 1;\n").unwrap();
        let uri = super::super::path_to_file_uri(&good.canonicalize().unwrap());

        let workspace_edit = json!({
            "documentChanges": [
                {
                    "textDocument": { "uri": uri },
                    "edits": [
                        { "newText": "bar", "range": { "start": { "line": 0, "character": 13 }, "end": { "line": 0, "character": 16 } } }
                    ]
                },
                {
                    "textDocument": {},
                    "edits": [
                        { "newText": "x", "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 1 } } }
                    ]
                }
            ]
        });

        let err = apply_workspace_edit(dir.path(), "foo", "bar", &workspace_edit)
            .expect_err("malformed/remote URI in documentChanges must fail closed");
        assert!(!err.to_string().is_empty());
        assert_eq!(
            std::fs::read_to_string(&good).unwrap(),
            "export const foo = 1;\n",
            "partial write happened despite malformed sibling entry!"
        );
    }

    #[test]
    fn p1_21_file_uri_rejects_remote_host_and_allows_localhost() {
        assert!(super::super::file_uri_to_path("file://evil.example/etc/passwd").is_none());
        assert_eq!(
            super::super::file_uri_to_path("file://localhost/tmp/a.rs"),
            Some(PathBuf::from("/tmp/a.rs"))
        );
        assert_eq!(
            super::super::file_uri_to_path("file:///tmp/a.rs"),
            Some(PathBuf::from("/tmp/a.rs"))
        );
    }
}
