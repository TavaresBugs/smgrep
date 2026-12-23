//! Universal multi-language AST repository map (`smgrep repo-map` / `smg.repoMap`).
//!
//! Builds a cross-file import/dependency graph (TS/JS, Rust, Python, Go), ranks files
//! by reference centrality, extracts top-level Tree-sitter signatures via `outline.rs`,
//! and caps output to a hard token budget (default: 1500 tokens).

use crate::ignore_rules::build_walker;
use crate::language::Language;
use crate::outline::extract_outline_from_str;
use crate::repo_config::RepoConfig;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use smgrep_core::normalize_rel_path;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

const MAX_FILE_BYTES_FOR_MAP: u64 = 512 * 1024;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RepoMapOptions {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_sigs: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RepoMapEntry {
    pub path: String,
    pub lines: usize,
    pub refs: usize,
    pub signatures: Vec<String>,
    pub total_symbols: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RepoMapResult {
    pub total_files: usize,
    pub shown_files: usize,
    pub estimated_tokens: usize,
    pub items: Vec<RepoMapEntry>,
    pub text: String,
}

struct FileAnalysis {
    lines: usize,
    imports: Vec<String>,
    signatures: Vec<String>,
}

/// Builds a token-bounded AST repository map ranked by import graph centrality.
pub fn build_repo_map(workspace_root: &Path, opts: &RepoMapOptions) -> Result<RepoMapResult> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Invalid workspace: {}", workspace_root.display()))?;
    let cfg = RepoConfig::load(&canon_root);
    let max_tokens = opts
        .max_tokens
        .unwrap_or(cfg.repo_map_max_tokens)
        .clamp(150, 8000);
    let max_sigs = opts.max_sigs.unwrap_or(cfg.repo_map_max_sigs).clamp(1, 20);
    let scope_norm = opts
        .scope
        .as_deref()
        .map(|s| {
            s.trim()
                .trim_start_matches("./")
                .trim_end_matches('/')
                .to_string()
        })
        .filter(|s| !s.is_empty());

    let mut all_files: Vec<(String, Language)> = Vec::new();
    for entry in build_walker(&canon_root, &canon_root).build().flatten() {
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let path = entry.path();
        if entry
            .metadata()
            .map(|m| m.len() > MAX_FILE_BYTES_FOR_MAP)
            .unwrap_or(false)
        {
            continue;
        }
        let lang = Language::from_path(path);
        if matches!(lang, Language::Unknown | Language::Markdown) {
            continue;
        }
        if let Ok(rel) = normalize_rel_path(&canon_root, path) {
            all_files.push((rel, lang));
        }
    }

    let file_set: HashSet<String> = all_files.iter().map(|(r, _)| r.clone()).collect();
    let mut in_degree: HashMap<String, usize> =
        all_files.iter().map(|(r, _)| (r.clone(), 0)).collect();
    let mut analyzed: HashMap<String, FileAnalysis> = HashMap::with_capacity(all_files.len());

    for (rel, lang) in &all_files {
        let abs = canon_root.join(rel);
        let Ok(raw) = fs::read(&abs) else {
            continue;
        };
        let text = String::from_utf8_lossy(&raw);
        let imports = extract_internal_imports(rel, *lang, &text, &file_set);
        for target in &imports {
            if let Some(cnt) = in_degree.get_mut(target) {
                *cnt += 1;
            }
        }
        let signatures = extract_outline_from_str(*lang, &text)
            .unwrap_or_default()
            .into_iter()
            .map(|s| {
                s.signature
                    .unwrap_or_else(|| format!("{} {}", s.kind, s.name))
            })
            .collect();
        let lines = text.lines().count();
        analyzed.insert(
            rel.clone(),
            FileAnalysis {
                lines,
                imports,
                signatures,
            },
        );
    }

    let scoped: Vec<String> = all_files
        .into_iter()
        .map(|(r, _)| r)
        .filter(|r| {
            scope_norm.as_ref().is_none_or(|sc| {
                let trimmed = sc.trim_end_matches('/');
                r == trimmed || r.starts_with(&format!("{trimmed}/"))
            })
        })
        .collect();

    let mut ranked: Vec<(i64, RepoMapEntry)> = scoped
        .iter()
        .filter_map(|rel| {
            let info = analyzed.get(rel)?;
            let refs = *in_degree.get(rel).unwrap_or(&0);
            let is_entry = usize::from(
                rel.ends_with("/index.ts")
                    || rel.ends_with("/index.tsx")
                    || rel.ends_with("/mod.rs")
                    || rel.ends_with("/lib.rs")
                    || rel.ends_with("/main.rs")
                    || rel.ends_with("/__init__.py"),
            );
            let total_symbols = info.signatures.len();
            let sigs: Vec<String> = info
                .signatures
                .iter()
                .take(max_sigs)
                .map(|s| compact_sig(s, 88))
                .collect();
            let score = (refs as i64) * 10
                + (is_entry as i64) * 3
                + (total_symbols.min(5) as i64)
                + (info.imports.len().min(3) as i64);
            Some((
                score,
                RepoMapEntry {
                    path: rel.clone(),
                    lines: info.lines,
                    refs,
                    signatures: sigs,
                    total_symbols,
                },
            ))
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.refs.cmp(&a.1.refs))
            .then_with(|| a.1.path.cmp(&b.1.path))
    });

    let char_budget = max_tokens * 4;
    let scope_note = scope_norm
        .as_deref()
        .map(|s| format!(" in {s}"))
        .unwrap_or_default();
    let header = format!(
        "# Repo Map ({} files{scope_note}, budget <= {max_tokens} tok)",
        scoped.len()
    );
    let mut out_lines = vec![header.clone()];
    let mut used_chars = header.len() + 1;
    let mut items = Vec::new();

    for (_, item) in ranked {
        let sig_part = if item.signatures.is_empty() {
            String::new()
        } else {
            let extra = if item.total_symbols > item.signatures.len() {
                format!(" (+{})", item.total_symbols - item.signatures.len())
            } else {
                String::new()
            };
            format!(" | {}{extra}", item.signatures.join("; "))
        };
        let row = format!(
            "{} [refs:{} L:{}]{sig_part}",
            item.path, item.refs, item.lines
        );
        if used_chars + row.len() + 1 > char_budget {
            break;
        }
        used_chars += row.len() + 1;
        out_lines.push(row);
        items.push(item);
    }

    if items.len() < scoped.len() {
        out_lines.push(format!(
            "... (+{} lower-centrality files omitted by token cap)",
            scoped.len() - items.len()
        ));
    }

    Ok(RepoMapResult {
        total_files: scoped.len(),
        shown_files: items.len(),
        estimated_tokens: used_chars.div_ceil(4),
        items,
        text: out_lines.join("\n"),
    })
}

fn compact_sig(s: &str, max_chars: usize) -> String {
    let one = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if one.chars().count() <= max_chars {
        one
    } else {
        let cut: String = one.chars().take(max_chars.saturating_sub(3)).collect();
        format!("{cut}...")
    }
}

fn extract_internal_imports(
    from_rel: &str,
    lang: Language,
    text: &str,
    file_set: &HashSet<String>,
) -> Vec<String> {
    let mut targets = HashSet::new();
    match lang {
        Language::TypeScript | Language::Tsx | Language::JavaScript => {
            for line in text.lines() {
                let t = line.trim();
                if !(t.starts_with("import ") || t.starts_with("export ") || t.contains("require("))
                {
                    continue;
                }
                for spec in extract_quoted_literals(t) {
                    if let Some(resolved) = resolve_ts_import(from_rel, &spec, file_set) {
                        if resolved != from_rel {
                            targets.insert(resolved);
                        }
                    }
                }
            }
        }
        Language::Rust => {
            for line in text.lines() {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("use crate::") {
                    let seg = rest
                        .split(&[':', ';', '{', ' '][..])
                        .find(|s| !s.is_empty())
                        .unwrap_or("");
                    if !seg.is_empty() {
                        let src_root = if let Some((pkg_root, _)) = from_rel.split_once("/src/") {
                            Some(format!("{pkg_root}/src"))
                        } else if from_rel.starts_with("src/") {
                            Some("src".to_string())
                        } else {
                            None
                        };
                        if let Some(root) = src_root {
                            for cand in [format!("{root}/{seg}.rs"), format!("{root}/{seg}/mod.rs")]
                            {
                                if file_set.contains(&cand) && cand != from_rel {
                                    targets.insert(cand);
                                }
                            }
                        }
                    }
                } else if let Some(rest) = t.strip_prefix("mod ") {
                    let mod_name = rest.trim_end_matches(';').trim();
                    if let Some(dir) = Path::new(from_rel).parent() {
                        let dir_s = dir.to_string_lossy().replace('\\', "/");
                        let prefix = if dir_s.is_empty() {
                            String::new()
                        } else {
                            format!("{dir_s}/")
                        };
                        for cand in [
                            format!("{prefix}{mod_name}.rs"),
                            format!("{prefix}{mod_name}/mod.rs"),
                        ] {
                            if file_set.contains(&cand) && cand != from_rel {
                                targets.insert(cand);
                            }
                        }
                    }
                }
            }
        }
        Language::Python => {
            for line in text.lines() {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("from ") {
                    if let Some((mod_path, _)) = rest.split_once(" import ") {
                        let rel_mod = mod_path.trim().trim_start_matches('.').replace('.', "/");
                        if !rel_mod.is_empty() {
                            for cand in [
                                format!("{rel_mod}.py"),
                                format!("src/{rel_mod}.py"),
                                format!("{rel_mod}/__init__.py"),
                            ] {
                                if file_set.contains(&cand) && cand != from_rel {
                                    targets.insert(cand);
                                }
                            }
                        }
                    }
                }
            }
        }
        Language::Go => {
            let mut in_import_block = false;
            for line in text.lines() {
                let t = line.trim();
                let spec_line = if in_import_block {
                    if t.starts_with(')') {
                        in_import_block = false;
                        continue;
                    }
                    Some(t)
                } else if let Some(rest) = t.strip_prefix("import ") {
                    let rest = rest.trim();
                    if rest.starts_with('(') {
                        if !rest.contains(')') {
                            in_import_block = true;
                        }
                        continue;
                    }
                    Some(rest)
                } else {
                    None
                };
                let Some(raw) = spec_line else {
                    continue;
                };
                for pkg in extract_quoted_literals(raw) {
                    let pkg = pkg.trim_matches('/');
                    if pkg.is_empty() {
                        continue;
                    }
                    // Try full import path, then progressively shorter suffixes (e.g. strip module host).
                    let parts: Vec<&str> = pkg.split('/').filter(|s| !s.is_empty()).collect();
                    let mut matched = false;
                    for start in 0..parts.len() {
                        let cand = parts[start..].join("/");
                        let suffix = format!("/{cand}/");
                        let prefix = format!("{cand}/");
                        let mut matches: Vec<&String> = file_set
                            .iter()
                            .filter(|f| {
                                f.ends_with(".go")
                                    && !f.ends_with("_test.go")
                                    && *f != from_rel
                                    && (f.starts_with(&prefix) || f.contains(&suffix))
                            })
                            .collect();
                        if !matches.is_empty() {
                            matches.sort();
                            for hit in matches.into_iter().take(3) {
                                targets.insert(hit.clone());
                            }
                            matched = true;
                            break;
                        }
                    }
                    let _ = matched;
                }
            }
        }
        Language::Kotlin | Language::Java => {
            for line in text.lines() {
                let t = line.trim();
                let Some(rest) = t.strip_prefix("import ") else {
                    continue;
                };
                if let Some(resolved) = resolve_jvm_import(from_rel, rest, file_set) {
                    if resolved != from_rel {
                        targets.insert(resolved);
                    }
                }
            }
        }
        _ => {}
    }
    targets.into_iter().collect()
}

fn resolve_jvm_import(
    from_rel: &str,
    raw_spec: &str,
    file_set: &HashSet<String>,
) -> Option<String> {
    let spec = raw_spec
        .trim()
        .strip_prefix("static ")
        .unwrap_or(raw_spec.trim())
        .split(" as ")
        .next()?
        .trim()
        .trim_end_matches(';');
    if spec.is_empty() || spec.ends_with(".*") || !spec.contains('.') {
        return None;
    }
    if [
        "java.",
        "javax.",
        "kotlin.",
        "kotlinx.",
        "android.",
        "androidx.",
        "org.junit.",
        "org.json.",
    ]
    .iter()
    .any(|p| spec.starts_with(p))
    {
        return None;
    }
    let rel_path = spec.replace('.', "/");
    let mut candidates = vec![rel_path.clone()];
    if let Some((parent, _)) = rel_path.rsplit_once('/') {
        if parent.contains('/') {
            candidates.push(parent.to_string());
        }
    }
    let module_prefix = from_rel.find("/src/").map(|idx| &from_rel[..idx + 5]);
    for cand in candidates {
        for ext in ["kt", "kts", "java"] {
            let exact = format!("{cand}.{ext}");
            if file_set.contains(&exact) {
                return Some(exact);
            }
            let suffix = format!("/{cand}.{ext}");
            if let Some(prefix) = module_prefix {
                if let Some(hit) = file_set
                    .iter()
                    .filter(|f| f.starts_with(prefix) && f.ends_with(&suffix))
                    .min_by_key(|f| (f.len(), f.as_str()))
                {
                    return Some(hit.clone());
                }
            }
            if let Some(hit) = file_set
                .iter()
                .filter(|f| f.ends_with(&suffix))
                .min_by_key(|f| (f.len(), f.as_str()))
            {
                return Some(hit.clone());
            }
        }
    }
    None
}

fn extract_quoted_literals(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let q = bytes[i];
        if q == b'\'' || q == b'"' {
            if let Some(end) = line[i + 1..].find(q as char) {
                out.push(line[i + 1..i + 1 + end].to_string());
                i += 1 + end + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn resolve_ts_import(from_rel: &str, spec: &str, file_set: &HashSet<String>) -> Option<String> {
    let base = if let Some(rest) = spec.strip_prefix("@/") {
        if file_set.iter().any(|f| f.starts_with("apps/web/src/")) {
            format!("apps/web/src/{rest}")
        } else {
            format!("src/{rest}")
        }
    } else if spec.starts_with('.') {
        let dir = Path::new(from_rel)
            .parent()
            .unwrap_or_else(|| Path::new(""));
        normalize_posix_join(dir, spec)
    } else {
        return None;
    };

    let stripped = base
        .strip_suffix(".mjs")
        .or_else(|| base.strip_suffix(".cjs"))
        .or_else(|| base.strip_suffix(".js"))
        .or_else(|| base.strip_suffix(".jsx"))
        .unwrap_or(&base);

    for b in if stripped == base {
        vec![base.as_str()]
    } else {
        vec![base.as_str(), stripped]
    } {
        for ext in [
            "",
            ".ts",
            ".tsx",
            ".mts",
            ".cts",
            ".js",
            ".jsx",
            "/index.ts",
            "/index.tsx",
        ] {
            let cand = format!("{b}{ext}");
            if file_set.contains(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

fn normalize_posix_join(base_dir: &Path, rel: &str) -> String {
    let mut stack: Vec<String> = base_dir
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(s) => Some(s.to_string_lossy().to_string()),
            _ => None,
        })
        .collect();
    for part in rel.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            other => stack.push(other.to_string()),
        }
    }
    stack.join("/")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn repo_map_ranks_referenced_modules_and_respects_token_cap() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("src/core.ts"),
            "export function coreHelper(x: number): number { return x * 2; }\n",
        )
        .unwrap();
        fs::write(
            root.join("src/a.ts"),
            "import { coreHelper } from './core';\nexport const runA = () => coreHelper(1);\n",
        )
        .unwrap();
        fs::write(
            root.join("src/b.ts"),
            "import { coreHelper } from './core';\nexport function runB() { return coreHelper(2); }\n",
        )
        .unwrap();

        let res = build_repo_map(
            root,
            &RepoMapOptions {
                scope: None,
                max_tokens: Some(400),
                max_sigs: None,
            },
        )
        .unwrap();
        assert_eq!(res.total_files, 3);
        assert_eq!(res.items[0].path, "src/core.ts");
        assert_eq!(res.items[0].refs, 2);
        assert!(res.estimated_tokens <= 400);
        assert!(res.text.contains("coreHelper"));
    }

    #[test]
    fn repo_map_ranks_kotlin_modules_by_jvm_imports() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("app/src/main/java/demo/net")).unwrap();
        fs::write(
            root.join("app/src/main/java/demo/net/Policy.kt"),
            "package demo.net\nclass Policy {\n    enum class Drop { NETWORK }\n    fun decide(): Int = 1\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("app/src/main/java/demo/net/Player.kt"),
            "package demo.net\nimport demo.net.Policy.Drop\nfun runPlayer(): Drop = Drop.NETWORK\n",
        )
        .unwrap();

        let res = build_repo_map(
            root,
            &RepoMapOptions {
                scope: None,
                max_tokens: Some(400),
                max_sigs: Some(4),
            },
        )
        .unwrap();
        assert_eq!(res.total_files, 2);
        assert_eq!(res.items[0].path, "app/src/main/java/demo/net/Policy.kt");
        assert_eq!(res.items[0].refs, 1);
        assert!(res.text.contains("class Policy"));
    }

    #[test]
    fn p1_12_repo_map_scope_enforces_segment_boundary() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src/app")).unwrap();
        fs::create_dir_all(root.join("src/app2")).unwrap();
        fs::write(root.join("src/app/one.rs"), "pub fn one() {}\n").unwrap();
        fs::write(root.join("src/app2/two.rs"), "pub fn two() {}\n").unwrap();

        let res = build_repo_map(
            root,
            &RepoMapOptions {
                scope: Some("src/app".to_string()),
                max_tokens: Some(400),
                max_sigs: Some(4),
            },
        )
        .unwrap();
        let paths: Vec<&str> = res.items.iter().map(|i| i.path.as_str()).collect();
        assert_eq!(paths, vec!["src/app/one.rs"]);
    }

    #[test]
    fn p1_29_root_rust_and_go_imports_are_resolved() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/helper.rs"), "pub fn help() {}\n").unwrap();
        fs::write(
            root.join("src/main.rs"),
            "use crate::helper::help;\nfn main() { help(); }\n",
        )
        .unwrap();
        fs::create_dir_all(root.join("internal/auth")).unwrap();
        fs::write(
            root.join("internal/auth/token.go"),
            "package auth\nfunc Check() {}\n",
        )
        .unwrap();
        fs::write(
            root.join("main.go"),
            "package main\nimport (\n  \"example.com/app/internal/auth\"\n)\nfunc main() { auth.Check() }\n",
        )
        .unwrap();

        let res = build_repo_map(
            root,
            &RepoMapOptions {
                scope: None,
                max_tokens: Some(600),
                max_sigs: Some(4),
            },
        )
        .unwrap();
        let helper = res
            .items
            .iter()
            .find(|i| i.path == "src/helper.rs")
            .expect("src/helper.rs missing");
        assert_eq!(helper.refs, 1, "root Rust crate import not resolved");
        let token = res
            .items
            .iter()
            .find(|i| i.path == "internal/auth/token.go")
            .expect("internal/auth/token.go missing");
        assert_eq!(token.refs, 1, "Go import edge not resolved");
    }
}
