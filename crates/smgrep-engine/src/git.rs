//! Módulo Git defensivo (`smg.diff` e `smg.recent`) — Etapa 4B.
//!
//! Executa `git` diretamente via `tokio::process::Command` (zero `libgit2`, zero shell):
//! - `.kill_on_drop(true)` + timeout rígido (`5 s`);
//! - Cap estrito de leitura em stdout/stderr (`256 KiB` brutos);
//! - Flags defensivas obrigatórias (`--no-pager`, `--no-optional-locks`, `--no-textconv`,
//!   `--no-ext-diff`, `-c core.fsmonitor=false`, `-c core.hooksPath=/dev/null` ou `NUL`,
//!   `GIT_CONFIG_NOSYSTEM=1`, `GIT_TERMINAL_PROMPT=0`, `--end-of-options`, `--`);
//! - Validação estrita de `base`/ref (rejeita `-*`, whitespace, NUL e caracteres de controle);
//! - Redação automática de diffs de arquivos de segredo (`.env`, `.env.*` exceto templates).

use crate::ignore_rules::is_secret_filename;
use anyhow::{bail, Context, Result};
use smgrep_core::{
    validate_rel_path_lexical, GitCommitEntry, GitDiffFile, GitDiffOptions, GitDiffResult,
    GitRecentOptions,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

pub const GIT_TIMEOUT_SECS: u64 = 5;
pub const GIT_MAX_OUTPUT_BYTES: usize = 256 * 1024;
pub const DEFAULT_DIFF_LIMIT: usize = 30;
pub const MAX_DIFF_LIMIT: usize = 200;
pub const DEFAULT_RECENT_LIMIT: usize = 10;
pub const MAX_RECENT_LIMIT: usize = 30;

#[derive(Debug)]
struct GitOutput {
    status_code: Option<i32>,
    success: bool,
    stdout: String,
    stderr: String,
    truncated: bool,
}

/// Valida uma revisão ou range Git (`HEAD~3`, `main..HEAD`, `v1.0.0`).
/// Rejeita qualquer valor vazio, começando com `-`, contendo whitespace, bytes NUL ou controle.
pub fn validate_git_ref(reference: &str) -> Result<&str> {
    if reference.is_empty() {
        bail!("Referência Git inválida: valor vazio.");
    }
    if reference.starts_with('-') {
        bail!(
            "Referência Git rejeitada por segurança ('{reference}'): referências não podem começar com '-'."
        );
    }
    if reference
        .chars()
        .any(|c| c.is_whitespace() || c == '\0' || c.is_control())
    {
        bail!(
            "Referência Git inválida ('{reference}'): espaços, NUL e caracteres de controle não são permitidos."
        );
    }
    Ok(reference)
}

/// Normaliza e valida filtro opcional de `path` usando o validador léxico único.
fn validate_git_path_filter(path: Option<&str>) -> Result<Option<String>> {
    match path.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(None),
        Some(raw) => {
            let rel = validate_rel_path_lexical(raw)?;
            let normalized = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            if normalized.is_empty() {
                Ok(None)
            } else {
                Ok(Some(normalized))
            }
        }
    }
}

async fn read_bounded<R: AsyncRead + Unpin>(mut reader: R, max_bytes: usize) -> Result<(Vec<u8>, bool)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut truncated = false;
    loop {
        let n = reader.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        let remaining = max_bytes.saturating_sub(buf.len());
        if remaining > 0 {
            let take = remaining.min(n);
            buf.extend_from_slice(&chunk[..take]);
        }
        if n > remaining {
            truncated = true;
            break;
        }
    }
    Ok((buf, truncated))
}

async fn run_git_defensive(canon_root: &Path, subcommand_args: &[String]) -> Result<GitOutput> {
    let hooks_null = if cfg!(windows) { "NUL" } else { "/dev/null" };

    let mut cmd = Command::new("git");
    cmd.current_dir(canon_root)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_TERMINAL_PROMPT", "0")
        .arg("--no-pager")
        .arg("--no-optional-locks")
        .arg("-c")
        .arg("core.fsmonitor=false")
        .arg("-c")
        .arg(format!("core.hooksPath={hooks_null}"))
        .args(subcommand_args);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            bail!("Git não encontrado no PATH. Instale o `git` para usar smg.diff() e smg.recent().");
        }
        Err(e) => {
            return Err(e).context("Falha ao iniciar processo `git`");
        }
    };

    let stdout_pipe = child
        .stdout
        .take()
        .context("Falha ao capturar stdout do `git`")?;
    let stderr_pipe = child
        .stderr
        .take()
        .context("Falha ao capturar stderr do `git`")?;

    let io_future = async {
        let (out_res, err_res) = tokio::join!(
            read_bounded(stdout_pipe, GIT_MAX_OUTPUT_BYTES),
            read_bounded(stderr_pipe, GIT_MAX_OUTPUT_BYTES)
        );
        let (out_bytes, out_trunc) = out_res?;
        let (err_bytes, err_trunc) = err_res?;
        if out_trunc || err_trunc {
            let _ = child.kill().await;
        }
        let status = child.wait().await?;
        Ok::<GitOutput, anyhow::Error>(GitOutput {
            status_code: status.code(),
            success: status.success() || out_trunc,
            stdout: String::from_utf8_lossy(&out_bytes).into_owned(),
            stderr: String::from_utf8_lossy(&err_bytes).into_owned(),
            truncated: out_trunc,
        })
    };

    match tokio::time::timeout(Duration::from_secs(GIT_TIMEOUT_SECS), io_future).await {
        Ok(res) => res,
        Err(_) => {
            let _ = child.kill().await;
            bail!(
                "Comando `git` excedeu o timeout rígido de {}s e foi encerrado.",
                GIT_TIMEOUT_SECS
            );
        }
    }
}

fn check_git_repo_error(stderr: &str) -> Option<anyhow::Error> {
    let low = stderr.to_lowercase();
    if low.contains("not a git repository") {
        return Some(anyhow::anyhow!(
            "Workspace não é um repositório Git (execute `git init` ou abra um repositório Git)."
        ));
    }
    None
}

async fn resolve_branch_and_verify_repo(canon_root: &Path) -> Result<String> {
    let inside = run_git_defensive(
        canon_root,
        &[
            "rev-parse".into(),
            "--is-inside-work-tree".into(),
        ],
    )
    .await?;

    if !inside.success {
        if let Some(err) = check_git_repo_error(&inside.stderr) {
            return Err(err);
        }
        bail!(
            "Workspace não é um repositório Git: {}",
            inside.stderr.trim()
        );
    }

    let branch_out = run_git_defensive(
        canon_root,
        &[
            "symbolic-ref".into(),
            "--short".into(),
            "HEAD".into(),
        ],
    )
    .await?;
    if branch_out.success {
        let name = branch_out.stdout.trim();
        if !name.is_empty() {
            return Ok(name.to_string());
        }
    }

    let rev = run_git_defensive(
        canon_root,
        &["rev-parse".into(), "--short".into(), "HEAD".into()],
    )
    .await?;
    if rev.success {
        let sha = rev.stdout.trim();
        if !sha.is_empty() {
            return Ok(format!("detached@{sha}"));
        }
    }

    Ok("HEAD".to_string())
}

fn is_secret_rel_path(rel_path: &str) -> bool {
    let fname = rel_path.rsplit('/').next().unwrap_or(rel_path);
    is_secret_filename(fname)
}

/// Redige qualquer hunk de diff pertencente a arquivos de segredo (`.env`, `.env.*` exceto templates).
pub fn redact_secret_patch(raw_patch: &str) -> String {
    if raw_patch.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(raw_patch.len());
    let mut current_secret = false;

    for line in raw_patch.split_inclusive('\n') {
        if line.starts_with("diff --git ") {
            // Formato: diff --git a/<path> b/<path>
            let parts: Vec<&str> = line.trim_end().split_whitespace().collect();
            let path_a = parts.get(2).map(|s| s.trim_start_matches("a/")).unwrap_or("");
            let path_b = parts.get(3).map(|s| s.trim_start_matches("b/")).unwrap_or("");
            current_secret = is_secret_rel_path(path_a) || is_secret_rel_path(path_b);
            out.push_str(line);
            if current_secret {
                out.push_str("[redacted secret diff]\n");
            }
        } else if !current_secret {
            out.push_str(line);
        }
    }
    out
}

/// Executa `smg.diff({ base?, staged?, path?, patch?, limit? })` de forma defensiva e skim-first.
pub async fn git_diff(workspace_root: &Path, opts: &GitDiffOptions) -> Result<GitDiffResult> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Workspace inválido: {}", workspace_root.display()))?;

    let base = match opts.base.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(r) => Some(validate_git_ref(r)?.to_string()),
        None => None,
    };
    let path_filter = validate_git_path_filter(opts.path.as_deref())?;
    let limit = if opts.limit == 0 {
        DEFAULT_DIFF_LIMIT
    } else {
        opts.limit.min(MAX_DIFF_LIMIT)
    };

    let branch = resolve_branch_and_verify_repo(&canon_root).await?;

    let build_diff_args = |mode_flags: &[&str]| -> Vec<String> {
        let mut args: Vec<String> = vec![
            "diff".into(),
            "--no-textconv".into(),
            "--no-ext-diff".into(),
        ];
        for f in mode_flags {
            args.push((*f).to_string());
        }
        if opts.staged {
            args.push("--cached".into());
        }
        args.push("--end-of-options".into());
        if let Some(ref b) = base {
            args.push(b.clone());
        }
        args.push("--".into());
        if let Some(ref p) = path_filter {
            args.push(p.clone());
        }
        args
    };

    // 1. Status por arquivo (--name-status)
    let ns_out = run_git_defensive(&canon_root, &build_diff_args(&["--name-status"])).await?;
    if !ns_out.success {
        if let Some(err) = check_git_repo_error(&ns_out.stderr) {
            return Err(err);
        }
        bail!(
            "git diff falhou (exit {:?}): {}",
            ns_out.status_code,
            ns_out.stderr.trim()
        );
    }

    // 2. Linhas adicionadas/removidas (--numstat)
    let num_out = run_git_defensive(&canon_root, &build_diff_args(&["--numstat"])).await?;

    let mut files_map: BTreeMap<String, GitDiffFile> = BTreeMap::new();

    for line in ns_out.stdout.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 2 {
            continue;
        }
        let raw_status = cols[0].trim();
        let status = raw_status.chars().next().unwrap_or('M').to_string();
        // Em rename (R100\told\tnew), usamos o caminho de destino
        let file_path = if cols.len() >= 3 && (status == "R" || status == "C") {
            cols[2].replace('\\', "/")
        } else {
            cols[1].replace('\\', "/")
        };
        files_map.insert(
            file_path.clone(),
            GitDiffFile {
                path: file_path,
                status,
                added: 0,
                deleted: 0,
            },
        );
    }

    if num_out.success {
        for line in num_out.stdout.lines() {
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 3 {
                continue;
            }
            let added = cols[0].trim().parse::<usize>().unwrap_or(0);
            let deleted = cols[1].trim().parse::<usize>().unwrap_or(0);
            let raw_path = cols[2].replace('\\', "/");
            // Em rename com numstat pode vir `old => new`; tenta match direto primeiro
            if let Some(entry) = files_map.get_mut(&raw_path) {
                entry.added = added;
                entry.deleted = deleted;
            } else {
                // Tenta casar pelo sufixo após " => " se houver
                let clean_path = if let Some((_, rhs)) = raw_path.rsplit_once(" => ") {
                    rhs.trim_end_matches('}').to_string()
                } else {
                    raw_path.clone()
                };
                if let Some(entry) = files_map.get_mut(&clean_path) {
                    entry.added = added;
                    entry.deleted = deleted;
                }
            }
        }
    }

    // 3. No modo working tree (sem base e sem staged), incluir arquivos untracked (`?`)
    if base.is_none() && !opts.staged {
        let mut st_args = vec![
            "status".into(),
            "--porcelain=v1".into(),
            "--untracked-files=normal".into(),
            "--".into(),
        ];
        if let Some(ref p) = path_filter {
            st_args.push(p.clone());
        }
        let st_out = run_git_defensive(&canon_root, &st_args).await?;
        if st_out.success {
            for line in st_out.stdout.lines() {
                if let Some(rest) = line.strip_prefix("?? ") {
                    let p = rest.trim().trim_matches('"').replace('\\', "/");
                    if !p.is_empty() && !p.starts_with(".smgrep/") && p != ".smgrep" && !files_map.contains_key(&p) {
                        files_map.insert(
                            p.clone(),
                            GitDiffFile {
                                path: p,
                                status: "?".into(),
                                added: 0,
                                deleted: 0,
                            },
                        );
                    }
                }
            }
        }
    }

    let mut files: Vec<GitDiffFile> = files_map.into_values().collect();
    files.truncate(limit);
    let clean = files.is_empty();

    // 4. Patch completo somente quando `patch: true`
    let patch = if opts.patch {
        let p_out = run_git_defensive(&canon_root, &build_diff_args(&["--unified=3"])).await?;
        if !p_out.success {
            bail!(
                "git diff --patch falhou (exit {:?}): {}",
                p_out.status_code,
                p_out.stderr.trim()
            );
        }
        let mut redacted = redact_secret_patch(&p_out.stdout);
        if p_out.truncated {
            redacted.push_str("\n... (raw git diff capped at 256 KiB)");
        }
        if redacted.trim().is_empty() {
            None
        } else {
            Some(redacted)
        }
    } else {
        None
    };

    Ok(GitDiffResult {
        branch,
        clean,
        files,
        patch,
    })
}

/// Executa `smg.recent({ limit?, path?, files? })` de forma defensiva.
pub async fn git_recent(
    workspace_root: &Path,
    opts: &GitRecentOptions,
) -> Result<Vec<GitCommitEntry>> {
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Workspace inválido: {}", workspace_root.display()))?;

    let path_filter = validate_git_path_filter(opts.path.as_deref())?;
    let limit = if opts.limit == 0 {
        DEFAULT_RECENT_LIMIT
    } else {
        opts.limit.min(MAX_RECENT_LIMIT)
    };

    let _ = resolve_branch_and_verify_repo(&canon_root).await?;

    let mut args: Vec<String> = vec![
        "log".into(),
        "--no-textconv".into(),
        "--no-ext-diff".into(),
        format!("-n{limit}"),
        "--date=short".into(),
        "--format=%x1e%h%x1f%ad%x1f%an%x1f%s".into(),
    ];
    if opts.files {
        args.push("--name-only".into());
    }
    args.push("--end-of-options".into());
    args.push("--".into());
    if let Some(ref p) = path_filter {
        args.push(p.clone());
    }

    let out = run_git_defensive(&canon_root, &args).await?;
    if !out.success {
        let low = out.stderr.to_lowercase();
        if low.contains("does not have any commits yet") || low.contains("bad default revision") {
            return Ok(Vec::new());
        }
        if let Some(err) = check_git_repo_error(&out.stderr) {
            return Err(err);
        }
        bail!(
            "git log falhou (exit {:?}): {}",
            out.status_code,
            out.stderr.trim()
        );
    }

    let mut commits = Vec::new();
    for rec in out.stdout.split('\x1e') {
        let rec = rec.trim();
        if rec.is_empty() {
            continue;
        }
        let mut lines = rec.lines();
        let Some(header) = lines.next() else {
            continue;
        };
        let fields: Vec<&str> = header.split('\x1f').collect();
        if fields.len() < 4 {
            continue;
        }
        let mut files = Vec::new();
        if opts.files {
            for fl in lines {
                let fl = fl.trim();
                if !fl.is_empty() {
                    files.push(fl.replace('\\', "/"));
                }
            }
        }
        commits.push(GitCommitEntry {
            hash: fields[0].trim().to_string(),
            date: fields[1].trim().to_string(),
            author: fields[2].trim().to_string(),
            subject: fields[3].trim().to_string(),
            files,
        });
    }

    Ok(commits)
}
