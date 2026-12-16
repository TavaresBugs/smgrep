//! Edição cirúrgica e simbólica nativa em Rust (`smg.patch` e `smg.edit`) — Etapa 4A endurecida.
//!
//! Compartilha o mesmo pipeline atômico endurecido entre `smg.patch` e `smg.edit` (via Tree-sitter):
//! - Validador único de caminho (`smgrep-core`) + sugestões autocorretivas (`suggest.rs`);
//! - Bloqueio incondicional de escrita em `.git/**`, `.smgrep/**` e segredos padrão (`.env`, `.env.*`
//!   exceto `.env.example`/`.env.sample`/`.env.template`), independente de `allow_ignored_read`;
//! - Normalização CRLF/LF na comparação preservando BOM UTF-8 (`\u{FEFF}`) e EOL original na gravação;
//! - Escrita atômica via `NamedTempFile::new_in(parent)` + `sync_all()` (`fsync`) + preservação de
//!   permissões Unix + resolução segura de symlinks internos (sem sobrescrever symlink virando arquivo comum);
//! - Proteção anti-TOCTOU via SHA-256 verificado imediatamente antes do `persist`;
//! - Validação sintática pós-edição via Tree-sitter (`syntax_errors_delta` contando nós `ERROR`/`MISSING`);
//! - Helper único `compute_compact_diff` compartilhado.

use crate::ignore_rules::{is_secret_filename, ALWAYS_IGNORED_DIRS};
use crate::language::Language;
use crate::outline::{extract_outline_from_str, load_ts_language};
use crate::suggest::{
    levenshtein, resolve_workspace_path_with_suggestions, suggest_symbol_not_found,
};
use anyhow::{bail, Context, Result};
use smgrep_core::{normalize_rel_path, LspEditResult, PatchOptions, PatchResult};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::Path;
use tempfile::NamedTempFile;
use tree_sitter::{Node, Parser};

const UTF8_BOM: &[u8] = &[0xEF, 0xBB, 0xBF];

/// Bloqueio rígido de escrita em diretórios internos (`.git/**`, `.smgrep/**`) e segredos padrão,
/// aplicado incondicionalmente independente de `allow_ignored_read`.
pub fn check_path_allowed_for_write(canon_root: &Path, canon_target: &Path) -> Result<()> {
    let rel_path = canon_target.strip_prefix(canon_root).unwrap_or(canon_target);
    let rel_display = normalize_rel_path(canon_root, canon_target)?;

    for comp in rel_path.components() {
        let s = comp.as_os_str().to_string_lossy();
        if ALWAYS_IGNORED_DIRS.contains(&s.as_ref()) {
            bail!("Escrita bloqueada em caminho interno protegido ({rel_display})");
        }
    }

    if let Some(fname) = canon_target.file_name().and_then(|s| s.to_str()) {
        if is_secret_filename(fname) {
            bail!("Escrita bloqueada em arquivo de segredo ({rel_display})");
        }
    }

    Ok(())
}

/// Calcula diff unificado compacto e quantidade aproximada de linhas alteradas.
/// Compartilhado entre `smg.patch`, `smg.edit` e `lsp.rs`.
pub fn compute_compact_diff(before: &str, after: &str) -> (usize, String) {
    let b_lines: Vec<&str> = before.lines().collect();
    let a_lines: Vec<&str> = after.lines().collect();

    let mut prefix = 0usize;
    while prefix < b_lines.len() && prefix < a_lines.len() && b_lines[prefix] == a_lines[prefix] {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix < b_lines.len().saturating_sub(prefix)
        && suffix < a_lines.len().saturating_sub(prefix)
        && b_lines[b_lines.len() - 1 - suffix] == a_lines[a_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let b_mid = &b_lines[prefix..b_lines.len() - suffix];
    let a_mid = &a_lines[prefix..a_lines.len() - suffix];
    let changed = b_mid.len().max(a_mid.len());
    if changed == 0 {
        return (0, String::new());
    }

    let mut out = Vec::new();
    out.push(format!(
        "@@ -{},{} +{},{} @@",
        prefix + 1,
        b_mid.len(),
        prefix + 1,
        a_mid.len()
    ));
    let max_preview = 24usize;
    for l in b_mid.iter().take(max_preview) {
        out.push(format!("-{l}"));
    }
    if b_mid.len() > max_preview {
        out.push(format!("-... ({} more lines)", b_mid.len() - max_preview));
    }
    for l in a_mid.iter().take(max_preview) {
        out.push(format!("+{l}"));
    }
    if a_mid.len() > max_preview {
        out.push(format!("+... ({} more lines)", a_mid.len() - max_preview));
    }
    (changed, out.join("\n"))
}

struct LoadedFile {
    raw_sha256: [u8; 32],
    has_bom: bool,
    uses_crlf: bool,
    text_lf: String,
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    let digest = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn load_file_preserving_format(path: &Path, rel: &str) -> Result<LoadedFile> {
    let raw = std::fs::read(path)
        .with_context(|| format!("Falha ao ler arquivo '{rel}' para edição"))?;
    let raw_sha256 = sha256_bytes(&raw);
    let has_bom = raw.starts_with(UTF8_BOM);
    let body_bytes = if has_bom { &raw[UTF8_BOM.len()..] } else { &raw };
    let text = String::from_utf8(body_bytes.to_vec())
        .with_context(|| format!("Arquivo '{rel}' não é UTF-8 válido"))?;

    let crlf_count = text.matches("\r\n").count();
    let total_lf = text.bytes().filter(|&b| b == b'\n').count();
    let lone_lf_count = total_lf.saturating_sub(crlf_count);
    let uses_crlf = crlf_count > 0 && crlf_count >= lone_lf_count;

    let text_lf = if crlf_count > 0 {
        text.replace("\r\n", "\n")
    } else {
        text
    };

    Ok(LoadedFile {
        raw_sha256,
        has_bom,
        uses_crlf,
        text_lf,
    })
}

fn encode_preserving_format(text_lf: &str, has_bom: bool, uses_crlf: bool) -> Vec<u8> {
    let final_text = if uses_crlf {
        text_lf.replace('\n', "\r\n")
    } else {
        text_lf.to_string()
    };
    let mut out = Vec::with_capacity(final_text.len() + if has_bom { 3 } else { 0 });
    if has_bom {
        out.extend_from_slice(UTF8_BOM);
    }
    out.extend_from_slice(final_text.as_bytes());
    out
}

/// Conta nós `ERROR` e `MISSING` na AST Tree-sitter (0 para linguagens sem gramática suportada).
fn count_syntax_errors(language: Language, source: &str) -> usize {
    if language == Language::Markdown {
        return 0;
    }
    let Some(ts_lang) = load_ts_language(language) else {
        return 0;
    };
    let mut parser = Parser::new();
    if parser.set_language(&ts_lang).is_err() {
        return 0;
    }
    let Some(tree) = parser.parse(source, None) else {
        return 0;
    };
    count_error_nodes(tree.root_node())
}

fn count_error_nodes(node: Node) -> usize {
    let mut count = usize::from(node.is_error() || node.is_missing());
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        count += count_error_nodes(child);
    }
    count
}

/// Efetiva escrita atômica endurecida via `NamedTempFile::new_in`, `fsync`, preservação de
/// permissões Unix e verificação SHA-256 anti-TOCTOU imediatamente antes do `persist`.
fn commit_atomic_edit<F>(
    canon_target: &Path,
    rel: &str,
    initial_sha256: &[u8; 32],
    final_bytes: &[u8],
    before_persist_hook: F,
) -> Result<()>
where
    F: FnOnce(&Path),
{
    let parent = canon_target
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Diretório pai inválido para '{rel}'"))?;

    let orig_perms = std::fs::metadata(canon_target)
        .with_context(|| format!("Falha ao ler metadados de '{rel}'"))?
        .permissions();

    let mut tmp = NamedTempFile::new_in(parent)
        .with_context(|| format!("Falha ao criar arquivo temporário atômico para '{rel}'"))?;
    tmp.write_all(final_bytes)
        .with_context(|| format!("Falha ao gravar conteúdo temporário para '{rel}'"))?;
    tmp.as_file()
        .sync_all()
        .with_context(|| format!("Falha no fsync do arquivo temporário para '{rel}'"))?;
    std::fs::set_permissions(tmp.path(), orig_perms)
        .with_context(|| format!("Falha ao preservar permissões em '{rel}'"))?;

    // Hook determinístico para testes anti-TOCTOU (no-op em produção)
    before_persist_hook(canon_target);

    // Verificação anti-TOCTOU imediatamente antes do persist
    let current_bytes = std::fs::read(canon_target)
        .with_context(|| format!("Falha ao re-ler '{rel}' para validação anti-TOCTOU"))?;
    if sha256_bytes(&current_bytes) != *initial_sha256 {
        bail!(
            "Conflito de concorrência (anti-TOCTOU): '{rel}' foi modificado externamente durante a edição. Releia o arquivo e tente novamente."
        );
    }

    tmp.persist(canon_target)
        .map_err(|e| anyhow::anyhow!("Falha no persist atômico para '{rel}': {}", e.error))?;
    Ok(())
}

/// Aplica substituição exata e atômica de `old_text` por `new_text` em `path`.
pub fn patch_file(
    workspace_root: &Path,
    path: &str,
    old_text: &str,
    new_text: &str,
    opts: &PatchOptions,
) -> Result<PatchResult> {
    patch_file_with_hook(workspace_root, path, old_text, new_text, opts, |_| {})
}

/// Variante com hook pré-`persist` usada em testes determinísticos de proteção anti-TOCTOU.
pub fn patch_file_with_hook<F>(
    workspace_root: &Path,
    path: &str,
    old_text: &str,
    new_text: &str,
    opts: &PatchOptions,
    before_persist_hook: F,
) -> Result<PatchResult>
where
    F: FnOnce(&Path),
{
    if old_text.is_empty() {
        bail!("oldText não pode ser vazio em smg.patch().");
    }

    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Workspace inválido: {}", workspace_root.display()))?;
    // Validador único resolve symlinks internos para o alvo real dentro do workspace e bloqueia externos
    let canon_target = resolve_workspace_path_with_suggestions(&canon_root, path)?;
    check_path_allowed_for_write(&canon_root, &canon_target)?;
    let rel = normalize_rel_path(&canon_root, &canon_target)?;

    let loaded = load_file_preserving_format(&canon_target, &rel)?;
    let old_lf = old_text.replace("\r\n", "\n");
    let new_lf = new_text.replace("\r\n", "\n");

    let mut match_lines: Vec<usize> = Vec::new();
    let mut search_from = 0usize;
    while let Some(pos) = loaded.text_lf[search_from..].find(&old_lf) {
        let abs_pos = search_from + pos;
        let line_no = loaded.text_lf[..abs_pos]
            .bytes()
            .filter(|&b| b == b'\n')
            .count()
            + 1;
        match_lines.push(line_no);
        search_from = abs_pos + old_lf.len();
    }

    if match_lines.is_empty() {
        if let Some((closest_line, text)) = find_closest_line(&loaded.text_lf, &old_lf) {
            let start = closest_line.saturating_sub(3).max(1);
            let end = closest_line + 5;
            bail!(
                "oldText not found in {rel}. Closest line {closest_line}: {text} (use smg.read(\"{rel}\", {start}, {end}))."
            );
        }
        bail!("oldText not found in {rel}. Use smg.read(\"{rel}\", 1, 50) to inspect.");
    }

    if match_lines.len() > 1 && !opts.replace_all {
        let lines_str: Vec<String> = match_lines.iter().map(|n| n.to_string()).collect();
        bail!(
            "oldText matched {} times in {rel} (lines {}). Provide more surrounding context or pass {{ replaceAll: true }}.",
            match_lines.len(),
            lines_str.join(", ")
        );
    }

    let (after_lf, replacements) = if opts.replace_all {
        (
            loaded.text_lf.replace(&old_lf, &new_lf),
            match_lines.len(),
        )
    } else {
        (loaded.text_lf.replacen(&old_lf, &new_lf, 1), 1)
    };

    let lang = Language::from_path(&canon_target);
    let before_errs = count_syntax_errors(lang, &loaded.text_lf);
    let after_errs = count_syntax_errors(lang, &after_lf);
    let syntax_errors_delta = after_errs.saturating_sub(before_errs);

    let final_bytes = encode_preserving_format(&after_lf, loaded.has_bom, loaded.uses_crlf);
    commit_atomic_edit(
        &canon_target,
        &rel,
        &loaded.raw_sha256,
        &final_bytes,
        before_persist_hook,
    )?;

    let (lines_changed, diff) = compute_compact_diff(&loaded.text_lf, &after_lf);

    Ok(PatchResult {
        ok: true,
        path: rel,
        replacements,
        lines_changed,
        diff,
        syntax_errors_delta,
    })
}

/// Edição simbólica 100% nativa em Rust via Tree-sitter (`smg.edit`), sem depender do `serena`.
///
/// Reutiliza exatamente o mesmo pipeline atômico endurecido de `smg.patch` (bloqueio `.git/**`/`.smgrep/**`/segredos,
/// preservação de BOM e EOL, `NamedTempFile::new_in` + `fsync` + permissões, anti-TOCTOU,
/// validação sintática Tree-sitter e `compute_compact_diff`).
pub fn edit_symbol_native(
    workspace_root: &Path,
    path: &str,
    symbol: &str,
    new_body: &str,
    start_line: Option<usize>,
) -> Result<LspEditResult> {
    let trimmed_sym = symbol.trim();
    if trimmed_sym.is_empty() {
        bail!("symbol não pode ser vazio em smg.edit().");
    }

    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("Workspace inválido: {}", workspace_root.display()))?;
    let canon_target = resolve_workspace_path_with_suggestions(&canon_root, path)?;
    check_path_allowed_for_write(&canon_root, &canon_target)?;
    let rel = normalize_rel_path(&canon_root, &canon_target)?;

    let loaded = load_file_preserving_format(&canon_target, &rel)?;
    let lang = Language::from_path(&canon_target);
    let syms = extract_outline_from_str(lang, &loaded.text_lf).with_context(|| {
        format!("Edição simbólica Tree-sitter não suportada para '{rel}'. Use smg.patch().")
    })?;

    // Suporta busca por nome exato ou sufixo após `/` (ex.: `Struct/method` -> `method`)
    let leaf_name = trimmed_sym.rsplit('/').next().unwrap_or(trimmed_sym);
    let matching: Vec<_> = syms
        .iter()
        .filter(|s| s.name == trimmed_sym || s.name == leaf_name)
        .collect();

    if matching.is_empty() {
        bail!("{}", suggest_symbol_not_found(&canon_root, &rel, trimmed_sym));
    }

    let chosen = if matching.len() == 1 {
        let sym = matching[0];
        if let Some(req_line) = start_line {
            if req_line < sym.start_line || req_line > sym.end_line {
                bail!(
                    "Symbol '{trimmed_sym}' in {rel} is at lines {}-{}, not line {req_line}.",
                    sym.start_line,
                    sym.end_line
                );
            }
        }
        sym
    } else {
        // Desambiguação via `startLine`
        if let Some(req_line) = start_line {
            let exact: Vec<_> = matching
                .iter()
                .copied()
                .filter(|s| s.start_line == req_line)
                .collect();
            if exact.len() == 1 {
                exact[0]
            } else {
                let containing: Vec<_> = matching
                    .iter()
                    .copied()
                    .filter(|s| req_line >= s.start_line && req_line <= s.end_line)
                    .collect();
                if containing.len() == 1 {
                    containing[0]
                } else {
                    let list = format_ambiguous_symbols(&matching);
                    bail!(
                        "Symbol '{trimmed_sym}' is ambiguous in {rel} (startLine {req_line} did not uniquely match): {list}. Pass {{ startLine: <line> }}."
                    );
                }
            }
        } else {
            let list = format_ambiguous_symbols(&matching);
            bail!(
                "Symbol '{trimmed_sym}' matched {} times in {rel}: {list}. Pass {{ startLine: <line> }} to disambiguate.",
                matching.len()
            );
        }
    };

    // Substitui o intervalo de linhas [start_line..=end_line] (1-indexed, inclusivo)
    let had_trailing_nl = loaded.text_lf.ends_with('\n');
    let lines: Vec<&str> = loaded.text_lf.lines().collect();
    let start_idx = chosen.start_line.saturating_sub(1).min(lines.len());
    let end_idx = chosen.end_line.min(lines.len());

    let new_body_lf = new_body.replace("\r\n", "\n");
    let replacement_trimmed = new_body_lf.trim_end_matches('\n');

    let mut rebuilt: Vec<&str> = Vec::with_capacity(lines.len() + 16);
    rebuilt.extend_from_slice(&lines[..start_idx]);
    if !replacement_trimmed.is_empty() {
        rebuilt.extend(replacement_trimmed.lines());
    }
    if end_idx < lines.len() {
        rebuilt.extend_from_slice(&lines[end_idx..]);
    }

    let mut after_lf = rebuilt.join("\n");
    if had_trailing_nl && !after_lf.ends_with('\n') {
        after_lf.push('\n');
    }

    let before_errs = count_syntax_errors(lang, &loaded.text_lf);
    let after_errs = count_syntax_errors(lang, &after_lf);
    let syntax_errors_delta = after_errs.saturating_sub(before_errs);

    let final_bytes = encode_preserving_format(&after_lf, loaded.has_bom, loaded.uses_crlf);
    commit_atomic_edit(
        &canon_target,
        &rel,
        &loaded.raw_sha256,
        &final_bytes,
        |_| {},
    )?;

    let (lines_changed, diff) = compute_compact_diff(&loaded.text_lf, &after_lf);

    Ok(LspEditResult {
        ok: true,
        path: rel,
        symbol: trimmed_sym.to_string(),
        lines_changed,
        diff,
        syntax_errors_delta,
    })
}

fn format_ambiguous_symbols(matching: &[&smgrep_core::SymbolOutline]) -> String {
    matching
        .iter()
        .map(|s| {
            let sig = s
                .signature
                .as_deref()
                .map(|sg| format!(" `{sg}`"))
                .unwrap_or_default();
            format!("line {}-{}{sig}", s.start_line, s.end_line)
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn find_closest_line(content: &str, old_text: &str) -> Option<(usize, String)> {
    let needle = old_text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())?
        .to_lowercase();
    let needle_tokens: Vec<&str> = needle
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 2)
        .collect();

    let mut best: Option<(i32, usize, String)> = None;
    for (idx, raw_line) in content.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_lowercase();
        let mut score = 0i32;
        if lower.contains(&needle) || needle.contains(&lower) {
            score += 80;
        }
        for tok in &needle_tokens {
            if lower.contains(tok) {
                score += 20;
            }
        }
        if needle.len() <= 80 && lower.len() <= 80 {
            let dist = levenshtein(&needle, &lower);
            score += (30 - dist as i32).max(0);
        }
        if score >= 20 {
            let replace = match &best {
                None => true,
                Some((best_score, _, _)) => score > *best_score,
            };
            if replace {
                let preview: String = trimmed.chars().take(120).collect();
                best = Some((score, idx + 1, preview));
            }
        }
    }
    best.map(|(_, line, text)| (line, text))
}
