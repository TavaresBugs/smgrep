//! Carregador unificado de regras de ignore (.gitignore, .ckignore, .smgrepignore, .osgrepignore).
//! Auto-ignora sempre `.smgrep/` e `.git/` em toda a pilha.

use ignore::gitignore::{Gitignore, GitignoreBuilder};
use ignore::WalkBuilder;
use std::path::Path;

/// Arquivos de ignore adicionais suportados em toda a pilha (files, regex, index e FileWatcher).
pub const CUSTOM_IGNORE_FILES: &[&str] = &[".smgrepignore", ".ckignore", ".osgrepignore"];

/// Diretórios internos sempre ignorados mesmo sem entrada no `.gitignore`.
pub const ALWAYS_IGNORED_DIRS: &[&str] = &[".smgrep", ".git"];

/// Lockfiles volumosos ignorados por padrão na varredura e indexação.
pub const DEFAULT_IGNORED_LOCKFILES: &[&str] = &[
    "Cargo.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "bun.lockb",
    "poetry.lock",
    "uv.lock",
];

/// Cria um `WalkBuilder` configurado de forma consistente para `files()`, `regex()` e indexação.
pub fn build_walker(workspace_root: &Path, search_root: &Path) -> WalkBuilder {
    let mut builder = WalkBuilder::new(search_root);
    builder
        .hidden(true)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .require_git(false)
        .follow_links(false)
        .sort_by_file_path(|a, b| a.cmp(b))
        .filter_entry(|entry| {
            let name = entry.file_name().to_string_lossy();
            !ALWAYS_IGNORED_DIRS.contains(&name.as_ref())
                && !DEFAULT_IGNORED_LOCKFILES.contains(&name.as_ref())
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

/// Constrói um matcher `Gitignore` unificado para uso no `FileWatcher`.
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

/// Verifica se um caminho deve ser ignorado pelo watcher (diretórios internos + ignore files).
pub fn is_ignored_by_watcher(
    workspace_root: &Path,
    path: &Path,
    matcher: Option<&Gitignore>,
) -> bool {
    if let Ok(rel) = path.strip_prefix(workspace_root) {
        for comp in rel.components() {
            let s = comp.as_os_str().to_string_lossy();
            if ALWAYS_IGNORED_DIRS.contains(&s.as_ref())
                || matches!(s.as_ref(), "target" | "node_modules")
            {
                return true;
            }
        }
    }
    if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
        if DEFAULT_IGNORED_LOCKFILES.contains(&fname) {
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

/// Verifica se o nome de arquivo corresponde a um arquivo de segredo padrão (`.env`, `.env.*`),
/// exceto exemplos seguros (`.env.example`, `.env.sample`, `.env.template`).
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
    false
}

/// Verifica se o usuário habilitou explicitamente leitura de arquivos ignorados via env/config.
pub fn allow_ignored_read_from_env() -> bool {
    std::env::var("SMGREP_ALLOW_IGNORED_READ")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

/// Valida política consistente de acesso para `read` e `outline`:
/// - Bloqueia sempre `.git/**`, `.smgrep/**` e segredos padrão (`.env`, `.env.*` exceto `.env.example`/`.env.sample`/`.env.template`);
/// - Respeita `.gitignore`, `.ckignore`, `.smgrepignore` e `.osgrepignore`
///   (salvo se `allow_ignored` estiver explicitamente habilitado).
pub fn check_path_allowed_for_read(
    canon_root: &Path,
    canon_target: &Path,
    allow_ignored: bool,
) -> anyhow::Result<()> {
    let rel_path = canon_target
        .strip_prefix(canon_root)
        .unwrap_or(canon_target);
    let rel_display = smgrep_core::normalize_rel_path(canon_root, canon_target)?;

    // 1. Diretórios internos protegidos (.git/** e .smgrep/**)
    for comp in rel_path.components() {
        let s = comp.as_os_str().to_string_lossy();
        if ALWAYS_IGNORED_DIRS.contains(&s.as_ref()) {
            anyhow::bail!("Acesso negado: caminho interno protegido ({rel_display})");
        }
    }

    // 2. Arquivos de segredo padrão (.env, .env.* exceto .env.example/.env.sample/.env.template)
    if let Some(fname) = canon_target.file_name().and_then(|s| s.to_str()) {
        if is_secret_filename(fname) {
            anyhow::bail!("Acesso negado: arquivo de segredo bloqueado por padrão ({rel_display})");
        }
    }

    // 3. Regras de ignore (.gitignore aninhados + raiz, .git/info/exclude, gitignore global e ignores customizados)
    if !allow_ignored && is_ignored_for_read(canon_root, canon_target) {
        anyhow::bail!("Acesso negado: arquivo ignorado pelas regras do workspace ({rel_display})");
    }

    Ok(())
}

fn is_ignored_for_read(canon_root: &Path, canon_target: &Path) -> bool {
    let is_dir = canon_target.is_dir();

    // Caminha dos diretórios ancestrais dentro do workspace até a raiz para respeitar .gitignore aninhado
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

    // Avalia do mais específico (próximo ao arquivo) para a raiz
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
