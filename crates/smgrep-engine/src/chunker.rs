//! Chunker coerente estilo mgrep (~65 linhas: min=30, target=65, max=100, overlap=10)
//! preservando fronteiras de funções/classes/headings AST (Tree-sitter + fallback estrutural)
//! e metadados de símbolo para boosts léxicos e `--snippet`.

use crate::language::Language;
use crate::outline::extract_outline_from_str;
use smgrep_core::SymbolOutline;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;

/// Mínimo de linhas antes de aceitar uma fronteira de fechamento de chunk.
pub const DEFAULT_MIN_CHUNK_LINES: usize = 30;
/// Alvo de linhas por chunk (~65 linhas estilo mgrep).
pub const DEFAULT_TARGET_CHUNK_LINES: usize = 65;
/// Máximo de linhas por chunk antes de quebrar na fronteira mais próxima do alvo.
pub const DEFAULT_MAX_CHUNK_LINES: usize = 100;
/// Linhas de sobreposição entre chunks consecutivos de arquivos longos.
pub const DEFAULT_OVERLAP_LINES: usize = 10;
/// Teto de segurança de caracteres por chunk (evita estouro em linhas minificadas longas).
pub const DEFAULT_MAX_CHUNK_CHARS: usize = 8000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeChunk {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub symbol: Option<String>,
    pub kind: Option<String>,
    pub signature: Option<String>,
    pub content: String,
}

#[derive(Debug, Clone, Copy)]
pub struct ChunkerConfig {
    pub min_lines: usize,
    pub target_lines: usize,
    pub max_lines: usize,
    pub overlap_lines: usize,
    pub max_chunk_chars: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            min_lines: DEFAULT_MIN_CHUNK_LINES,
            target_lines: DEFAULT_TARGET_CHUNK_LINES,
            max_lines: DEFAULT_MAX_CHUNK_LINES,
            overlap_lines: DEFAULT_OVERLAP_LINES,
            max_chunk_chars: DEFAULT_MAX_CHUNK_CHARS,
        }
    }
}

/// Segmenta um arquivo em chunks coerentes de ~65 linhas (`min_lines=30..max_lines=100`, `overlap=10`),
/// agrupando definições pequenas adjacentes e preservando fronteiras AST / estruturais sempre que possível.
pub fn chunk_file_content(
    rel_path: &str,
    source: &str,
    cfg: ChunkerConfig,
) -> Vec<CodeChunk> {
    if source.trim().is_empty() {
        return Vec::new();
    }

    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let n = lines.len();
    let max_lines = cfg.max_lines.max(cfg.min_lines).max(1);
    let min_lines = cfg.min_lines.min(max_lines).max(1);
    let target_lines = cfg.target_lines.clamp(min_lines, max_lines);
    let overlap_lines = cfg.overlap_lines.min(max_lines.saturating_sub(1));
    let max_chars = cfg.max_chunk_chars.max(256);

    let lang = Language::from_path(Path::new(rel_path));
    let raw_symbols = extract_outline_from_str(lang, source).unwrap_or_default();
    let has_methods = raw_symbols.iter().any(|s| s.kind == "method");
    let symbols: Vec<SymbolOutline> = raw_symbols
        .into_iter()
        .filter(|s| !(s.kind == "impl" && has_methods))
        .collect();

    // Arquivo inteiro cabe em 1 chunk coerente (<= 100 linhas e <= teto de caracteres).
    if n <= max_lines && source.len() <= max_chars {
        let content = lines.join("\n");
        if content.trim().is_empty() {
            return Vec::new();
        }
        let meta = pick_chunk_metadata(&symbols, lang, 1, n);
        return vec![CodeChunk {
            path: rel_path.to_string(),
            start_line: 1,
            end_line: n,
            symbol: meta.symbol,
            kind: meta.kind,
            signature: meta.signature,
            content,
        }];
    }

    // Coleta fronteiras estruturais (0-based): símbolos AST + declarações de topo/baixa indentação.
    let mut b_set: BTreeSet<usize> = BTreeSet::new();
    b_set.insert(0);
    for sym in &symbols {
        let idx = sym.start_line.saturating_sub(1);
        if idx > 0 && idx < n {
            b_set.insert(idx);
        }
    }
    for (idx, line) in lines.iter().enumerate().skip(1) {
        let stripped = line.trim_start();
        let indent = line.len().saturating_sub(stripped.len());
        if indent <= 4 && looks_like_structural_boundary(stripped) {
            b_set.insert(idx);
        }
    }
    let boundaries: Vec<usize> = b_set.into_iter().collect();

    let mut chunks = Vec::new();
    let mut i = 0usize;
    while i < n {
        let remaining = n - i;
        let mut end = if remaining <= max_lines {
            n
        } else {
            let ideal = i + target_lines;
            let lo = i + min_lines;
            let hi = (i + max_lines).min(n);

            // Prefere fronteira estrutural (AST/bloco) dentro de [i + min_lines, i + max_lines] mais próxima do alvo.
            let best_boundary = boundaries
                .iter()
                .copied()
                .filter(|&b| b >= lo && b <= hi)
                .min_by_key(|&b| b.abs_diff(ideal));

            if let Some(b) = best_boundary {
                b
            } else {
                // Fallback: linha em branco próxima do alvo dentro de [lo, hi].
                let best_blank = (lo..hi)
                    .filter(|&idx| lines[idx].trim().is_empty())
                    .min_by_key(|&idx| idx.abs_diff(ideal));
                match best_blank {
                    Some(idx) => (idx + 1).min(n),
                    None => ideal.min(n),
                }
            }
        };

        if end <= i {
            end = (i + target_lines).min(n);
        }

        // Garante que o trecho não estoure o teto de caracteres em arquivos de linhas longas/minificadas.
        let mut chars = 0usize;
        for (offset, line) in lines[i..end].iter().enumerate() {
            chars += line.len() + 1;
            if chars > max_chars && offset > 0 {
                end = i + offset;
                break;
            }
        }

        let content = lines[i..end].join("\n");
        if !content.trim().is_empty() {
            let start_line = i + 1;
            let end_line = end;
            let meta = pick_chunk_metadata(&symbols, lang, start_line, end_line);
            chunks.push(CodeChunk {
                path: rel_path.to_string(),
                start_line,
                end_line,
                symbol: meta.symbol,
                kind: meta.kind,
                signature: meta.signature,
                content,
            });
        }

        if end >= n {
            break;
        }

        let mut next_i = end.saturating_sub(overlap_lines).max(i + 1);
        if let Some(snap) = boundaries
            .iter()
            .copied()
            .find(|&b| b >= next_i && b <= end.min(next_i + 3))
        {
            next_i = snap;
        }
        i = next_i;
    }

    chunks
}

struct ChunkMeta {
    symbol: Option<String>,
    kind: Option<String>,
    signature: Option<String>,
}

fn pick_chunk_metadata(
    symbols: &[SymbolOutline],
    lang: Language,
    start_line: usize,
    end_line: usize,
) -> ChunkMeta {
    // 1. Prefere o símbolo que começa dentro do chunk (ou com maior interseção com o intervalo).
    let starting_inside = symbols
        .iter()
        .filter(|s| s.start_line >= start_line && s.start_line <= end_line)
        .max_by_key(|s| {
            let ov_start = s.start_line.max(start_line);
            let ov_end = s.end_line.min(end_line);
            let overlap = ov_end.saturating_sub(ov_start) + 1;
            (overlap, std::cmp::Reverse(s.start_line))
        });

    let chosen = starting_inside.or_else(|| {
        symbols
            .iter()
            .filter(|s| s.start_line <= end_line && s.end_line >= start_line)
            .max_by_key(|s| {
                let ov_start = s.start_line.max(start_line);
                let ov_end = s.end_line.min(end_line);
                ov_end.saturating_sub(ov_start) + 1
            })
    });

    if let Some(sym) = chosen {
        return ChunkMeta {
            symbol: Some(sym.name.clone()),
            kind: Some(sym.kind.clone()),
            signature: sym.signature.clone(),
        };
    }

    ChunkMeta {
        symbol: None,
        kind: if lang == Language::Markdown {
            Some("markdown".to_string())
        } else {
            Some("block".to_string())
        },
        signature: None,
    }
}

fn looks_like_structural_boundary(stripped: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "export ",
        "async function ",
        "function ",
        "class ",
        "interface ",
        "enum ",
        "def ",
        "async def ",
        "pub fn ",
        "pub async fn ",
        "fn ",
        "async fn ",
        "pub struct ",
        "struct ",
        "pub enum ",
        "pub trait ",
        "trait ",
        "impl ",
        "CREATE TABLE ",
        "CREATE INDEX ",
        "CREATE VIEW ",
        "# ",
        "## ",
        "### ",
        "#### ",
    ];
    if PREFIXES.iter().any(|p| stripped.starts_with(p)) {
        return true;
    }
    if (stripped.starts_with("type ") || stripped.starts_with("pub type "))
        && stripped.contains('=')
    {
        return true;
    }
    if (stripped.starts_with("const ") || stripped.starts_with("let "))
        && (stripped.contains("=>") || stripped.contains("async ("))
    {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_adjacent_small_functions_into_coherent_65_line_chunks() {
        // 24 funções pequenas de ~7 linhas cada = ~192 linhas
        let mut src = String::new();
        for idx in 0..24 {
            src.push_str(&format!(
                "export function handleRule{idx}(price: number): number {{\n  const base = price * 1.{idx};\n  const guard = base > 0 ? base : 0;\n  const delta = guard - 0.5;\n  return Math.max(0, delta);\n}}\n\n"
            ));
        }

        let chunks = chunk_file_content("src/rules.ts", &src, ChunkerConfig::default());
        assert!(
            chunks.len() >= 2 && chunks.len() <= 6,
            "Esperava 2..6 chunks coerentes (~65 linhas), gerou {}",
            chunks.len()
        );
        for (idx, ch) in chunks.iter().enumerate() {
            let span = ch.end_line - ch.start_line + 1;
            assert!(
                span <= DEFAULT_MAX_CHUNK_LINES,
                "Chunk {idx} excedeu max_lines ({span} > {DEFAULT_MAX_CHUNK_LINES})"
            );
            if idx + 1 < chunks.len() {
                assert!(
                    span >= DEFAULT_MIN_CHUNK_LINES,
                    "Chunk não-final {idx} ficou micro ({span} < {DEFAULT_MIN_CHUNK_LINES})"
                );
            }
        }
    }

    #[test]
    fn single_file_under_100_lines_stays_coherent_without_micro_splitting() {
        let mut src = String::new();
        for idx in 0..10 {
            src.push_str(&format!(
                "pub fn helper_{idx}(x: i32) -> i32 {{\n    let y = x + {idx};\n    y * 2\n}}\n\n"
            ));
        }
        let chunks = chunk_file_content("src/helpers.rs", &src, ChunkerConfig::default());
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].start_line, 1);
        assert!(chunks[0].symbol.is_some());
    }
}
