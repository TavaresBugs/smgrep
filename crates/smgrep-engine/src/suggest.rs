//! Central helper for self-correcting error suggestions ("Did you mean...?").
//!
//! - Missing file **inside** workspace: suggests up to 3 closest relative paths
//!   honoring `.gitignore`, `.ckignore`, and `.smgrepignore` (`Closest: ...`).
//! - **Strict security rule**: NEVER suggests paths on path traversal attempts
//!   (`../`, external absolute paths, or external symlinks).
//! - Missing symbol in `path`: queries local `extract_outline` via Tree-sitter and lists
//!   up to 8 available/closest symbols with line ranges (`Available: ...`).

use crate::files::list_files;
use crate::outline::extract_outline;
use anyhow::{anyhow, bail, Result};
use smgrep_core::{
    resolve_workspace_path_checked, validate_rel_path_lexical, FilesOptions, SymbolOutline,
    WorkspacePathError, WORKSPACE_ESCAPE_ERR,
};
use std::path::{Path, PathBuf};

/// Checks whether a raw path string tries to escape the workspace root using the canonical lexical validator.
pub fn is_traversal_attempt(_canon_root: &Path, raw_path: &str) -> bool {
    validate_rel_path_lexical(raw_path).is_err()
}

/// Resolves a relative path inside the workspace via `smgrep-core`'s canonical validator,
/// adding autocorrective suggestions (`Closest: ...`) only when missing **inside** the repo.
pub fn resolve_workspace_path_with_suggestions(
    workspace_root: &Path,
    raw_path: &str,
) -> Result<PathBuf> {
    match resolve_workspace_path_checked(workspace_root, raw_path) {
        Ok(canon_target) => Ok(canon_target),
        Err(WorkspacePathError::Escape) => bail!("{WORKSPACE_ESCAPE_ERR}"),
        Err(WorkspacePathError::InvalidWorkspace(msg)) => bail!("{msg}"),
        Err(WorkspacePathError::NotFound { rel }) => {
            let canon_root = workspace_root
                .canonicalize()
                .map_err(|e| anyhow!("Invalid workspace '{}': {e}", workspace_root.display()))?;
            let closest = suggest_closest_files(&canon_root, &rel, 3);
            if closest.is_empty() {
                bail!("File not found: {rel}.");
            } else {
                bail!("File not found: {rel}. Closest: {}.", closest.join(", "));
            }
        }
    }
}

/// Finds up to `max_suggestions` closest relative paths inside the workspace
/// honoring `.gitignore`, `.ckignore`, and `.smgrepignore`.
pub fn suggest_closest_files(
    canon_root: &Path,
    missing_rel: &str,
    max_suggestions: usize,
) -> Vec<String> {
    let opts = FilesOptions {
        glob: None,
        path: None,
        limit: 5000,
    };
    let Ok(entries) = list_files(canon_root, &opts) else {
        return Vec::new();
    };
    if entries.is_empty() {
        return Vec::new();
    }

    let needle = missing_rel
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_lowercase();
    let needle_base = Path::new(&needle)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&needle)
        .to_string();
    let needle_tokens = split_path_tokens(&needle);

    let mut scored: Vec<(i32, String)> = entries
        .into_iter()
        .filter_map(|e| {
            if let Some(fname) = Path::new(&e.path).file_name().and_then(|s| s.to_str()) {
                if crate::ignore_rules::is_secret_filename(fname) {
                    return None;
                }
            }
            let cand_lower = e.path.to_lowercase();
            let cand_base = Path::new(&cand_lower)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&cand_lower);

            let mut score: i32 = 0;

            // Exact basename match (highest priority)
            if !needle_base.is_empty() && cand_base == needle_base {
                score += 120;
            } else if !needle_base.is_empty()
                && (cand_base.contains(&needle_base) || needle_base.contains(cand_base))
            {
                score += 65;
            } else if !needle_base.is_empty() {
                let dist = levenshtein(&needle_base, cand_base);
                if dist <= 3 {
                    score += 55 - (dist as i32 * 12);
                }
            }

            // Path suffix (e.g. "src/read.rs" matches "crates/.../src/read.rs")
            if cand_lower.ends_with(&format!("/{needle}")) || cand_lower == needle {
                score += 100;
            }

            // Path token overlap
            let cand_tokens = split_path_tokens(&cand_lower);
            let shared = needle_tokens
                .iter()
                .filter(|t| cand_tokens.iter().any(|ct| ct == *t))
                .count() as i32;
            score += shared * 15;

            if score >= 30 {
                // Slightly penalize much longer paths for clean tie-breaking
                let len_penalty = (cand_lower.len() as i32) / 25;
                Some((score - len_penalty, e.path))
            } else {
                None
            }
        })
        .collect();

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored
        .into_iter()
        .take(max_suggestions)
        .map(|(_, p)| p)
        .collect()
}

/// Generates an autocorrective error message listing up to 8 symbols available in `rel_path` via Tree-sitter.
pub fn suggest_symbol_not_found(canon_root: &Path, rel_path: &str, symbol: &str) -> String {
    let syms = extract_outline(canon_root, rel_path).unwrap_or_default();
    if syms.is_empty() {
        return format!("Symbol '{symbol}' not found in {rel_path}.");
    }

    let needle_norm = normalize_ident(symbol);
    let mut ranked: Vec<(i32, &SymbolOutline)> = syms
        .iter()
        .map(|s| {
            let cand_norm = normalize_ident(&s.name);
            let mut score = 0i32;
            if cand_norm == needle_norm {
                score += 120;
            } else if cand_norm.contains(&needle_norm) || needle_norm.contains(&cand_norm) {
                score += 70;
            } else {
                let dist = levenshtein(&needle_norm, &cand_norm);
                score += (40 - (dist as i32 * 5)).max(0);
            }
            (score, s)
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.start_line.cmp(&b.1.start_line))
    });

    let avail: Vec<String> = ranked
        .into_iter()
        .take(8)
        .map(|(_, s)| format!("{} ({}-{})", s.name, s.start_line, s.end_line))
        .collect();

    format!(
        "Symbol '{symbol}' not found in {rel_path}. Available: {}.",
        avail.join(", ")
    )
}

/// Quickly checks via local Tree-sitter whether `symbol` appears to exist in `rel_path`.
/// Returns `Some(false)` only when the file has extracted AST symbols and none
/// matches the requested name (avoids spawning Serena on obvious typos like `readLines`).
pub fn check_symbol_in_local_outline(
    canon_root: &Path,
    rel_path: &str,
    symbol: &str,
) -> Option<bool> {
    // Hierarchical Serena/qualified paths (`Struct/method`, `Class.method`, `Type::method`) or wildcards defer to LSP
    if symbol.contains('/') || symbol.contains('*') || symbol.contains('.') || symbol.contains("::")
    {
        return None;
    }
    let syms = extract_outline(canon_root, rel_path).ok()?;
    if syms.is_empty() {
        return None;
    }
    let exists = syms.iter().any(|s| s.name == symbol);
    Some(exists)
}

fn split_path_tokens(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 2)
        .map(|t| t.to_lowercase())
        .collect()
}

fn normalize_ident(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

pub fn levenshtein(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let (m, n) = (a_chars.len(), b_chars.len());
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(a_chars[i - 1] != b_chars[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

#[cfg(test)]
mod p1_22_tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn p1_22_check_symbol_defers_dot_and_double_colon_qualifiers() {
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("lib.rs");
        std::fs::write(&src, "pub struct Foo;\nimpl Foo { pub fn bar(&self) {} }\n").unwrap();

        assert_eq!(
            check_symbol_in_local_outline(dir.path(), "lib.rs", "Foo.bar"),
            None
        );
        assert_eq!(
            check_symbol_in_local_outline(dir.path(), "lib.rs", "Foo::bar"),
            None
        );
        assert_eq!(
            check_symbol_in_local_outline(dir.path(), "lib.rs", "missing_fn"),
            Some(false)
        );
        assert_eq!(
            check_symbol_in_local_outline(dir.path(), "lib.rs", "bar"),
            Some(true)
        );
    }
}
