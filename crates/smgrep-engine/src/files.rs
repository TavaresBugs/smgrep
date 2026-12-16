//! Fast workspace file listing (`smg.files`) honoring `.gitignore`, `.ckignore`, and `.smgrepignore`.

use crate::ignore_rules::build_walker;
use crate::language::Language;
use anyhow::{Context, Result};
use globset::{Glob, GlobMatcher};
use smgrep_core::{normalize_rel_path, resolve_workspace_path, FileEntry, FilesOptions};
use std::path::Path;

pub fn list_files(workspace_root: &Path, opts: &FilesOptions) -> Result<Vec<FileEntry>> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;

    let search_root = match opts.path.as_deref() {
        Some(rel) if !rel.is_empty() && rel != "." => resolve_workspace_path(&canon_root, rel)?,
        _ => canon_root.clone(),
    };

    let glob_matcher: Option<GlobMatcher> = match opts.glob.as_deref() {
        Some(pattern) if !pattern.is_empty() => Some(
            Glob::new(pattern)
                .context("Invalid glob pattern")?
                .compile_matcher(),
        ),
        _ => None,
    };

    let limit = if opts.limit == 0 { 200 } else { opts.limit };
    let walker = build_walker(&canon_root, &search_root).build();
    let mut entries = Vec::new();

    for dent in walker.flatten() {
        let Some(ft) = dent.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }

        let path = dent.path();
        let rel = match normalize_rel_path(&canon_root, path) {
            Ok(r) if !r.is_empty() => r,
            _ => continue,
        };

        if let Some(ref matcher) = glob_matcher {
            if !matcher.is_match(&rel) {
                continue;
            }
        }

        let size_bytes = dent.metadata().map(|m| m.len()).unwrap_or(0);
        let language = Language::from_path(path).as_str().map(String::from);

        entries.push(FileEntry {
            path: rel,
            size_bytes,
            language,
        });

        if entries.len() >= limit {
            break;
        }
    }

    Ok(entries)
}
