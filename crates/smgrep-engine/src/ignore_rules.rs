//! Unified ignore-rule loader (`.gitignore`, `.ckignore`, `.smgrepignore`, `.osgrepignore`).
//! Always ignores `.smgrep/` and `.git/` across the entire stack.

use ignore::gitignore::{Gitignore, GitignoreBuilder};
use ignore::WalkBuilder;
use std::path::Path;

/// Additional ignore files supported across the stack (`files`, `regex`, `index`, and `FileWatcher`).
pub const CUSTOM_IGNORE_FILES: &[&str] = &[".smgrepignore", ".ckignore", ".osgrepignore"];

/// Internal directories always ignored even without `.gitignore` entries.
pub const ALWAYS_IGNORED_DIRS: &[&str] = &[".smgrep", ".git"];

/// Large lockfiles ignored by default during scanning and indexing.
pub const DEFAULT_IGNORED_LOCKFILES: &[&str] = &[
    "Cargo.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "bun.lockb",
    "poetry.lock",
    "uv.lock",
];

/// Framework/build/dependency directories ignored by default so dev servers and
/// generated caches never pollute code search, AST maps, or file watchers.
pub const DEFAULT_NOISE_DIRS: &[&str] = &[
    "node_modules",
    "vendor",
    "target",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".turbo",
    ".vite",
    ".parcel-cache",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
];

/// Binary, media, font, archive, database, and source-map extensions skipped by default.
pub const DEFAULT_NOISE_EXTENSIONS: &[&str] = &[
    "png",
    "jpg",
    "jpeg",
    "gif",
    "bmp",
    "svg",
    "ico",
    "webp",
    "tiff",
    "woff",
    "woff2",
    "ttf",
    "otf",
    "eot",
    "mp4",
    "avi",
    "mov",
    "mkv",
    "webm",
    "mp3",
    "wav",
    "flac",
    "ogg",
    "m4a",
    "aac",
    "opus",
    "exe",
    "dll",
    "so",
    "dylib",
    "a",
    "lib",
    "o",
    "obj",
    "wasm",
    "zip",
    "tar",
    "gz",
    "tgz",
    "rar",
    "7z",
    "bz2",
    "db",
    "sqlite",
    "sqlite3",
    "parquet",
    "arrow",
    "pdf",
    "tsbuildinfo",
    "map",
    "tiktoken",
    "tsv",
    "m3u",
    "m3u8",
    "pls",
    "aar",
    "jar",
    "apk",
    "har",
];

/// Returns true if a directory or file entry is non-code noise (framework caches,
/// lockfiles, minified bundles, binary/media assets) that should be skipped by default.
pub fn is_default_noise_entry(file_name: &str, is_dir: bool) -> bool {
    if ALWAYS_IGNORED_DIRS.contains(&file_name) {
        return true;
    }
    if is_dir {
        return DEFAULT_NOISE_DIRS.contains(&file_name);
    }
    if DEFAULT_IGNORED_LOCKFILES.contains(&file_name) || file_name == "next-env.d.ts" {
        return true;
    }
    let lower = file_name.to_ascii_lowercase();
    if lower.ends_with(".min.js")
        || lower.ends_with(".min.cjs")
        || lower.ends_with(".min.mjs")
        || lower.ends_with(".min.css")
    {
        return true;
    }
    if let Some((_, ext)) = lower.rsplit_once('.') {
        return DEFAULT_NOISE_EXTENSIONS.contains(&ext);
    }
    false
}

/// Builds a `WalkBuilder` configured consistently for `files()`, `regex()`, and indexing.
pub fn build_walker(workspace_root: &Path, search_root: &Path) -> WalkBuilder {
    let mut builder = build_fast_regex_walker(workspace_root, search_root);
    builder.sort_by_file_path(|a, b| a.cmp(b));
    builder
}

/// Unsorted `WalkBuilder` sharing identical ignore rules so `regex_search` can walk in parallel
/// without upfront full-tree sorting overhead.
pub fn build_fast_regex_walker(workspace_root: &Path, search_root: &Path) -> WalkBuilder {
    let mut builder = WalkBuilder::new(search_root);
    builder
        .hidden(true)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .require_git(false)
        .follow_links(false)
        .filter_entry(|entry| {
            let name = entry.file_name().to_string_lossy();
            let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
            if is_default_noise_entry(name.as_ref(), is_dir) {
                return false;
            }
            if !is_dir && is_secret_filename(name.as_ref()) {
                return false;
            }
            true
        });

    for filename in CUSTOM_IGNORE_FILES {
        builder.add_custom_ignore_filename(filename);
    }

    if search_root != workspace_root {
        for filename in CUSTOM_IGNORE_FILES {
            let root_ignore = workspace_root.join(filename);
            if root_ignore.is_file() {
                let _ = builder.add_ignore(root_ignore);
            }
        }
        let root_gitignore = workspace_root.join(".gitignore");
        if root_gitignore.is_file() {
            let _ = builder.add_ignore(root_gitignore);
        }
    }

    builder
}

/// Builds a unified `Gitignore` matcher for `FileWatcher`.
pub fn build_ignore_matcher(workspace_root: &Path) -> Option<Gitignore> {
    let mut builder = GitignoreBuilder::new(workspace_root);
    let gitignore_path = workspace_root.join(".gitignore");
    if gitignore_path.is_file() {
        let _ = builder.add(gitignore_path);
    }
    for filename in CUSTOM_IGNORE_FILES {
        let p = workspace_root.join(filename);
        if p.is_file() {
            let _ = builder.add(p);
        }
    }
    builder.build().ok()
}

/// Returns whether a path should be ignored by the file watcher (internal dirs + ignore files).
pub fn is_ignored_by_watcher(
    workspace_root: &Path,
    path: &Path,
    matcher: Option<&Gitignore>,
) -> bool {
    if let Ok(rel) = path.strip_prefix(workspace_root) {
        for comp in rel.components() {
            let s = comp.as_os_str().to_string_lossy();
            if ALWAYS_IGNORED_DIRS.contains(&s.as_ref()) || DEFAULT_NOISE_DIRS.contains(&s.as_ref())
            {
                return true;
            }
        }
    }
    if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
        if is_default_noise_entry(fname, path.is_dir())
            || (!path.is_dir() && is_secret_filename(fname))
        {
            return true;
        }
    }
    if let Some(m) = matcher {
        if m.matched_path_or_any_parents(path, path.is_dir())
            .is_ignore()
        {
            return true;
        }
    }
    if path.starts_with(workspace_root) {
        return is_ignored_for_read(workspace_root, path);
    }
    false
}

/// Returns whether a filename matches a standard secret file (`.env`, `.env.*` excluding
/// safe templates `.env.example`, `.env.sample`, `.env.template`), SSH private key
/// basenames (`id_rsa`, `id_ed25519`, `id_ecdsa`, `id_dsa`), or key/keystore extensions
/// (`.pem`, `.key`, `.p12`, `.pfx`, `.jks`, `.keystore`, `.kdbx`).
pub fn is_secret_filename(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    if lower == ".env" {
        return true;
    }
    if lower.starts_with(".env.") {
        return !matches!(
            lower.as_str(),
            ".env.example" | ".env.sample" | ".env.template"
        );
    }
    if matches!(
        lower.as_str(),
        "id_rsa" | "id_ed25519" | "id_ecdsa" | "id_dsa"
    ) {
        return true;
    }
    if let Some((_, ext)) = lower.rsplit_once('.') {
        if matches!(
            ext,
            "pem" | "key" | "p12" | "pfx" | "jks" | "keystore" | "kdbx"
        ) {
            return true;
        }
    }
    false
}

/// Returns whether the user explicitly enabled reading gitignored files via env.
pub fn allow_ignored_read_from_env() -> bool {
    std::env::var("SMGREP_ALLOW_IGNORED_READ")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

/// Enforces a consistent access policy for `read`, `outline`, and `regex` explicit targets:
/// - Always blocks `.git/**`, `.smgrep/**`, and secret files matched by [`is_secret_filename`];
/// - Honors `.gitignore`, `.ckignore`, `.smgrepignore`, and `.osgrepignore`
///   (unless `allow_ignored` is explicitly enabled).
pub fn check_path_allowed_for_read(
    canon_root: &Path,
    canon_target: &Path,
    allow_ignored: bool,
) -> anyhow::Result<()> {
    let rel_path = canon_target
        .strip_prefix(canon_root)
        .unwrap_or(canon_target);
    let rel_display = smgrep_core::normalize_rel_path(canon_root, canon_target)?;

    // 1. Protected internal directories (.git/** and .smgrep/**)
    for comp in rel_path.components() {
        let s = comp.as_os_str().to_string_lossy();
        if ALWAYS_IGNORED_DIRS.contains(&s.as_ref()) {
            anyhow::bail!("Access denied: protected internal path ({rel_display})");
        }
    }

    // 2. Standard secret files (.env*, SSH private keys, and key/keystore extensions)
    if let Some(fname) = canon_target.file_name().and_then(|s| s.to_str()) {
        if is_secret_filename(fname) {
            anyhow::bail!("Access denied: secret file blocked by default ({rel_display})");
        }
    }

    // 3. Ignore rules (nested + root .gitignore, .git/info/exclude, global gitignore, and custom ignores)
    if !allow_ignored && is_ignored_for_read(canon_root, canon_target) {
        anyhow::bail!("Access denied: file ignored by workspace rules ({rel_display})");
    }

    Ok(())
}

fn is_ignored_for_read(canon_root: &Path, canon_target: &Path) -> bool {
    let is_dir = canon_target.is_dir();

    // Walk ancestor directories from inside workspace up to root to honor nested .gitignore
    let mut ancestors = Vec::new();
    let mut cur = canon_target.parent();
    while let Some(dir) = cur {
        if !dir.starts_with(canon_root) {
            break;
        }
        ancestors.push(dir.to_path_buf());
        if dir == canon_root {
            break;
        }
        cur = dir.parent();
    }

    // Evaluate from most specific (nearest to file) to workspace root
    for dir in &ancestors {
        let mut builder = GitignoreBuilder::new(dir);
        for filename in [".gitignore"]
            .into_iter()
            .chain(CUSTOM_IGNORE_FILES.iter().copied())
        {
            let p = dir.join(filename);
            if p.is_file() {
                let _ = builder.add(p);
            }
        }
        if let Ok(matcher) = builder.build() {
            let m = matcher.matched_path_or_any_parents(canon_target, is_dir);
            if m.is_ignore() {
                return true;
            }
            if m.is_whitelist() {
                return false;
            }
        }
    }

    let exclude_path = canon_root.join(".git/info/exclude");
    if exclude_path.is_file() {
        let mut builder = GitignoreBuilder::new(canon_root);
        let _ = builder.add(exclude_path);
        if let Ok(matcher) = builder.build() {
            if matcher
                .matched_path_or_any_parents(canon_target, is_dir)
                .is_ignore()
            {
                return true;
            }
        }
    }

    let (global_matcher, _) = Gitignore::global();
    if !global_matcher.is_empty() {
        let rel = canon_target
            .strip_prefix(canon_root)
            .unwrap_or(canon_target);
        let probe = if global_matcher.path().as_os_str().is_empty()
            || canon_target.starts_with(global_matcher.path())
        {
            canon_target.to_path_buf()
        } else {
            global_matcher.path().join(rel)
        };
        if global_matcher
            .matched_path_or_any_parents(&probe, is_dir)
            .is_ignore()
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn walker_skips_framework_caches_minified_and_media_by_default() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join(".next/server")).unwrap();
        fs::create_dir_all(root.join("public/icons")).unwrap();
        fs::write(root.join("src/app.ts"), "export const x = 1;").unwrap();
        fs::write(root.join(".next/server/chunk.js"), "console.log(1);").unwrap();
        fs::write(root.join("next-env.d.ts"), "/// <reference types='next' />").unwrap();
        fs::write(root.join("public/icons/a.svg"), "<svg/>").unwrap();
        fs::write(root.join("public/logo.png"), b"PNG").unwrap();
        fs::write(root.join("src/vendor.min.js"), "function a(){}").unwrap();
        fs::write(root.join("public/gpt2.tiktoken"), "IQ== 0\n").unwrap();
        fs::write(root.join("public/episodes.tsv"), "a\tb\n").unwrap();
        fs::write(root.join("public/channels.m3u"), "#EXTM3U\n").unwrap();
        fs::write(root.join("public/decoder.aar"), "PK\x03\x04").unwrap();
        fs::write(root.join("public/capture.har"), "{\"log\":{}}").unwrap();

        let files: Vec<String> = build_walker(root, root)
            .build()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_some_and(|ft| ft.is_file()))
            .map(|e| {
                e.path()
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        assert_eq!(files, vec!["src/app.ts"]);
    }

    #[test]
    fn walker_and_watcher_ignore_root_and_nested_vendor_dirs() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("vendor")).unwrap();
        fs::create_dir_all(root.join("packages/vela/vendor/locales")).unwrap();
        fs::write(root.join("src/index.ts"), "export const ok = true;").unwrap();
        fs::write(root.join("vendor/lib.js"), "function v() {}").unwrap();
        fs::write(
            root.join("packages/vela/vendor/locales/pt-BR.js"),
            "export default {};",
        )
        .unwrap();

        let files: Vec<String> = build_walker(root, root)
            .build()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_some_and(|ft| ft.is_file()))
            .map(|e| {
                e.path()
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        assert_eq!(files, vec!["src/index.ts"]);
        assert!(is_ignored_by_watcher(
            root,
            &root.join("packages/vela/vendor/locales/pt-BR.js"),
            None
        ));
        assert!(!is_ignored_by_watcher(
            root,
            &root.join("src/index.ts"),
            None
        ));
    }

    #[test]
    fn secret_filename_rules_and_walker_filter() {
        for secret in [
            ".env",
            ".env.local",
            "server.pem",
            "TLS.KEY",
            "cert.p12",
            "store.pfx",
            "trust.jks",
            "app.keystore",
            "vault.kdbx",
            "id_rsa",
            "id_ed25519",
            "id_ecdsa",
            "id_dsa",
        ] {
            assert!(is_secret_filename(secret), "expected secret: {secret}");
        }

        for allowed in [
            ".env.example",
            ".env.sample",
            ".env.template",
            "server.pem.example",
            "id_rsa.pub",
            "keys.rs",
        ] {
            assert!(!is_secret_filename(allowed), "expected allowed: {allowed}");
        }

        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("certs")).unwrap();
        fs::write(root.join("src/keys.rs"), "pub const K: &str = \"ok\";\n").unwrap();
        fs::write(root.join("certs/server.pem"), "SECRET_PEM").unwrap();
        fs::write(root.join("certs/server.pem.example"), "EXAMPLE_PEM").unwrap();
        fs::write(root.join("id_rsa"), "SECRET_SSH").unwrap();

        let files: Vec<String> = build_walker(root, root)
            .build()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_some_and(|ft| ft.is_file()))
            .map(|e| {
                e.path()
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        assert_eq!(files, vec!["certs/server.pem.example", "src/keys.rs"]);
        assert!(
            is_ignored_by_watcher(root, &root.join("certs/server.pem"), None),
            "watcher must ignore secret files"
        );
        assert!(
            is_ignored_by_watcher(root, &root.join(".env"), None),
            "watcher must ignore .env"
        );
        assert!(
            !is_ignored_by_watcher(root, &root.join(".env.example"), None),
            "watcher must allow .env.example"
        );
    }
}
