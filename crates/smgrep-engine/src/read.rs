//! Leitura cirúrgica por intervalo de linhas (`code.read`) com trava estrita contra path traversal e symlinks.

use crate::suggest::resolve_workspace_path_with_suggestions;
use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Lê as linhas `start_line..=end_line` (1-indexed, inclusivo) de `path` dentro de `workspace_root`.
///
/// Bloqueia qualquer tentativa de escape da raiz do workspace (`../`, caminhos absolutos externos
/// ou symlinks apontando para fora do repositório).
pub fn read_lines(
    workspace_root: &Path,
    path: &str,
    start_line: usize,
    end_line: usize,
) -> Result<String> {
    if start_line == 0 || end_line == 0 {
        bail!("start_line e end_line são 1-indexed e devem ser >= 1");
    }
    if end_line < start_line {
        bail!("end_line ({end_line}) deve ser >= start_line ({start_line})");
    }

    let resolved = resolve_workspace_path_with_suggestions(workspace_root, path)?;
    let canon_root = workspace_root.canonicalize()?;
    crate::ignore_rules::check_path_allowed_for_read(
        &canon_root,
        &resolved,
        crate::ignore_rules::allow_ignored_read_from_env(),
    )?;
    if !resolved.is_file() {
        bail!("Caminho não é um arquivo regular: {path}");
    }

    let file = File::open(&resolved).with_context(|| format!("Falha ao abrir arquivo: {path}"))?;
    let mut reader = BufReader::new(file);

    let mut selected = Vec::new();
    let mut raw_buf = Vec::new();
    let mut line_no = 0usize;
    loop {
        raw_buf.clear();
        let n = reader
            .read_until(b'\n', &mut raw_buf)
            .with_context(|| format!("Falha ao ler linha {} de {path}", line_no + 1))?;
        if n == 0 {
            break;
        }
        line_no += 1;
        if line_no < start_line {
            continue;
        }
        if line_no > end_line {
            break;
        }
        while matches!(raw_buf.last(), Some(b'\n' | b'\r')) {
            raw_buf.pop();
        }
        selected.push(String::from_utf8_lossy(&raw_buf).into_owned());
    }

    Ok(selected.join("\n"))
}
