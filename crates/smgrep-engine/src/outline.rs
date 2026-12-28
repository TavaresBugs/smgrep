//! Instant AST symbol outline extraction (`smg.outline`) via native Tree-sitter
//! (13 programming languages including Kotlin plus Markdown via `tree-sitter-md`, without LSP or function bodies).

use crate::language::Language;
use crate::suggest::resolve_workspace_path_with_suggestions;
use anyhow::{bail, Context, Result};
use smgrep_core::SymbolOutline;
use std::fs;
use std::path::Path;
use tree_sitter::{Language as TsLanguage, Node, Parser};

const MAX_SIGNATURE_CHARS: usize = 160;

pub fn extract_outline(workspace_root: &Path, path: &str) -> Result<Vec<SymbolOutline>> {
    extract_outline_with_allow_ignored(
        workspace_root,
        path,
        crate::ignore_rules::allow_ignored_read_from_env(),
    )
}

pub fn extract_outline_with_allow_ignored(
    workspace_root: &Path,
    path: &str,
    allow_ignored: bool,
) -> Result<Vec<SymbolOutline>> {
    let resolved = resolve_workspace_path_with_suggestions(workspace_root, path)?;
    let canon_root = workspace_root.canonicalize()?;
    crate::ignore_rules::check_path_allowed_for_read(&canon_root, &resolved, allow_ignored)?;
    if !resolved.is_file() {
        bail!("Path is not a regular file: {path}");
    }

    let language = Language::from_path(&resolved);
    let raw_bytes = fs::read(&resolved).with_context(|| format!("Failed to read file: {path}"))?;
    let source = String::from_utf8_lossy(&raw_bytes);

    extract_outline_from_str(language, &source)
        .with_context(|| format!("Tree-sitter outline unsupported for {path}"))
}

/// Extracts AST symbols directly from a string (reused by the AST chunker).
pub fn extract_outline_from_str(language: Language, source: &str) -> Result<Vec<SymbolOutline>> {
    let Some(ts_lang) = load_ts_language(language) else {
        bail!("No supported Tree-sitter grammar for language: {language:?}");
    };

    let mut parser = Parser::new();
    parser
        .set_language(&ts_lang)
        .context("Failed to configure Tree-sitter grammar")?;

    let tree = parser
        .parse(source, None)
        .context("Failed to parse AST for file")?;

    let mut symbols = Vec::new();
    if language == Language::Markdown {
        collect_markdown_sections(tree.root_node(), source.as_bytes(), &mut symbols);
    } else {
        collect_symbols(tree.root_node(), source.as_bytes(), language, &mut symbols);
    }
    Ok(symbols)
}

/// Resolves the exact UTF-8 byte span `(start_byte, end_byte)` for a previously extracted
/// `SymbolOutline`, reusing the same Tree-sitter definition/span rules as `extract_outline_from_str`.
pub(crate) fn extract_symbol_byte_span(
    language: Language,
    source: &str,
    target: &SymbolOutline,
) -> Option<(usize, usize)> {
    let ts_lang = load_ts_language(language)?;
    let mut parser = Parser::new();
    parser.set_language(&ts_lang).ok()?;
    let tree = parser.parse(source, None)?;
    if language == Language::Markdown {
        find_markdown_section_span(tree.root_node(), source.as_bytes(), target)
    } else {
        find_symbol_span(tree.root_node(), source.as_bytes(), language, target)
    }
}

fn find_markdown_section_span(
    node: Node,
    source: &[u8],
    target: &SymbolOutline,
) -> Option<(usize, usize)> {
    if node.kind() == "section" {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if matches!(child.kind(), "atx_heading" | "setext_heading") {
                if let Some((level, title, _)) = parse_markdown_heading(child, source) {
                    let start_line = node.start_position().row + 1;
                    let mut end_line = node.end_position().row + 1;
                    if node.end_position().column == 0 && end_line > start_line {
                        end_line -= 1;
                    }
                    if title == target.name
                        && format!("h{level}") == target.kind
                        && start_line == target.start_line
                        && end_line == target.end_line
                    {
                        return Some((node.start_byte(), node.end_byte()));
                    }
                }
                break;
            }
        }
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if let Some(span) = find_markdown_section_span(child, source, target) {
            return Some(span);
        }
    }
    None
}

fn find_symbol_span(
    node: Node,
    source: &[u8],
    lang: Language,
    target: &SymbolOutline,
) -> Option<(usize, usize)> {
    if let Some(kind_label) = classify_definition(node, lang) {
        if let Some(name) = extract_name(node, source, lang) {
            let span_node = outer_js_const_span(node);
            let start_line = span_node.start_position().row + 1;
            let end_line = span_node.end_position().row + 1;
            if name == target.name
                && kind_label == target.kind
                && start_line == target.start_line
                && end_line == target.end_line
            {
                return Some((span_node.start_byte(), span_node.end_byte()));
            }
        }
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if let Some(span) = find_symbol_span(child, source, lang, target) {
            return Some(span);
        }
    }
    None
}

pub(crate) fn load_ts_language(lang: Language) -> Option<TsLanguage> {
    match lang {
        Language::Rust => Some(tree_sitter_rust::LANGUAGE.into()),
        Language::Python => Some(tree_sitter_python::LANGUAGE.into()),
        Language::JavaScript => Some(tree_sitter_javascript::LANGUAGE.into()),
        Language::TypeScript => Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()),
        Language::Tsx => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
        Language::Go => Some(tree_sitter_go::LANGUAGE.into()),
        Language::Java => Some(tree_sitter_java::LANGUAGE.into()),
        Language::Kotlin => Some(tree_sitter_kotlin_ng::LANGUAGE.into()),
        Language::C => Some(tree_sitter_c::LANGUAGE.into()),
        Language::Cpp => Some(tree_sitter_cpp::LANGUAGE.into()),
        Language::CSharp => Some(tree_sitter_c_sharp::LANGUAGE.into()),
        Language::Ruby => Some(tree_sitter_ruby::LANGUAGE.into()),
        Language::Php => Some(tree_sitter_php::LANGUAGE_PHP.into()),
        Language::Shell => Some(tree_sitter_bash::LANGUAGE.into()),
        Language::Markdown => Some(tree_sitter_md::LANGUAGE.into()),
        _ => None,
    }
}

/// Walks `tree-sitter-md` `section` nodes to extract h1..h6 headings with full section line spans.
fn collect_markdown_sections(node: Node, source: &[u8], out: &mut Vec<SymbolOutline>) {
    if node.kind() == "section" {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if matches!(child.kind(), "atx_heading" | "setext_heading") {
                if let Some((level, title, sig)) = parse_markdown_heading(child, source) {
                    let start_line = node.start_position().row + 1;
                    let mut end_line = node.end_position().row + 1;
                    if node.end_position().column == 0 && end_line > start_line {
                        end_line -= 1;
                    }
                    out.push(SymbolOutline {
                        name: title,
                        kind: format!("h{level}"),
                        start_line,
                        end_line,
                        signature: Some(sig),
                    });
                }
                break;
            }
        }
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_markdown_sections(child, source, out);
    }
}

fn parse_markdown_heading(node: Node, source: &[u8]) -> Option<(usize, String, String)> {
    let raw = node.utf8_text(source).ok()?.trim();
    if raw.is_empty() {
        return None;
    }

    if node.kind() == "atx_heading" {
        let hashes = raw.chars().take_while(|&c| c == '#').count().clamp(1, 6);
        let title = raw[hashes..].trim().trim_end_matches('#').trim();
        if title.is_empty() {
            return None;
        }
        let sig = truncate_sig(raw);
        return Some((hashes, title.to_string(), sig));
    }

    // setext_heading (title line + === or ---)
    let mut lines = raw.lines();
    let title = lines.next()?.trim();
    let underline = lines.next().unwrap_or("").trim();
    let level = if underline.starts_with('=') { 1 } else { 2 };
    if title.is_empty() {
        return None;
    }
    Some((level, title.to_string(), truncate_sig(title)))
}

fn outer_js_const_span(node: Node) -> Node {
    if node.kind() != "variable_declarator" {
        return node;
    }
    if let Some(decl) = node.parent() {
        if matches!(decl.kind(), "lexical_declaration" | "variable_declaration")
            && decl.named_child_count() == 1
        {
            if let Some(exp) = decl.parent() {
                if exp.kind() == "export_statement" {
                    return exp;
                }
            }
            return decl;
        }
    }
    node
}

fn collect_symbols(node: Node, source: &[u8], lang: Language, out: &mut Vec<SymbolOutline>) {
    if let Some(kind_label) = classify_definition(node, lang) {
        if let Some(name) = extract_name(node, source, lang) {
            let span_node = outer_js_const_span(node);
            let start_line = span_node.start_position().row + 1;
            let end_line = span_node.end_position().row + 1;
            let signature = extract_signature(node, source, lang);
            out.push(SymbolOutline {
                name,
                kind: kind_label.to_string(),
                start_line,
                end_line,
                signature,
            });
        }
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_symbols(child, source, lang, out);
    }
}

fn classify_definition(node: Node, lang: Language) -> Option<&'static str> {
    let k = node.kind();
    match lang {
        Language::Rust => match k {
            "function_item" => {
                if has_ancestor(node, "impl_item") || has_ancestor(node, "trait_item") {
                    Some("method")
                } else {
                    Some("function")
                }
            }
            "function_signature_item" => Some("method"),
            "struct_item" => Some("struct"),
            "enum_item" => Some("enum"),
            "trait_item" => Some("trait"),
            "impl_item" => Some("impl"),
            "type_item" => Some("type"),
            "mod_item" => Some("module"),
            "const_item" => Some("const"),
            _ => None,
        },
        Language::Python => match k {
            "function_definition" => {
                if has_ancestor(node, "class_definition") {
                    Some("method")
                } else {
                    Some("function")
                }
            }
            "class_definition" => Some("class"),
            _ => None,
        },
        Language::JavaScript | Language::TypeScript | Language::Tsx => match k {
            "function_declaration" => Some("function"),
            "variable_declarator" => {
                let val_kind = node.child_by_field_name("value").map(|v| v.kind());
                if matches!(
                    val_kind,
                    Some("arrow_function" | "function_expression" | "function")
                ) {
                    Some("function")
                } else if is_module_level_js_const(node) {
                    Some("const")
                } else {
                    None
                }
            }
            "method_definition" => Some("method"),
            "class_declaration" => Some("class"),
            "interface_declaration" => Some("interface"),
            "type_alias_declaration" => Some("type"),
            "enum_declaration" => Some("enum"),
            _ => None,
        },
        Language::Go => match k {
            "function_declaration" => Some("function"),
            "method_declaration" => Some("method"),
            "type_spec" => Some("type"),
            _ => None,
        },
        Language::Java | Language::CSharp => match k {
            "class_declaration" => Some("class"),
            "interface_declaration" => Some("interface"),
            "struct_declaration" => Some("struct"),
            "enum_declaration" => Some("enum"),
            "method_declaration" | "constructor_declaration" => Some("method"),
            _ => None,
        },
        Language::Kotlin => match k {
            "class_declaration" => Some(classify_kotlin_class(node)),
            "object_declaration" | "companion_object" => Some("object"),
            "type_alias" => Some("type"),
            "secondary_constructor" => Some("method"),
            "function_declaration" => Some(if is_kotlin_member_function(node) {
                "method"
            } else {
                "function"
            }),
            _ => None,
        },
        Language::C | Language::Cpp => match k {
            "function_definition" => Some("function"),
            "struct_specifier" => Some("struct"),
            "class_specifier" => Some("class"),
            "enum_specifier" => Some("enum"),
            _ => None,
        },
        Language::Ruby => match k {
            "method" | "singleton_method" => Some("method"),
            "class" => Some("class"),
            "module" => Some("module"),
            _ => None,
        },
        Language::Php => match k {
            "function_definition" => Some("function"),
            "method_declaration" => Some("method"),
            "class_declaration" => Some("class"),
            "interface_declaration" => Some("interface"),
            "trait_declaration" => Some("trait"),
            _ => None,
        },
        Language::Shell => match k {
            "function_definition" => Some("function"),
            _ => None,
        },
        _ => None,
    }
}

fn is_module_level_js_const(node: Node) -> bool {
    if node.kind() != "variable_declarator" {
        return false;
    }
    if !node
        .child_by_field_name("name")
        .is_some_and(|n| n.kind() == "identifier")
    {
        return false;
    }
    let Some(decl) = node.parent() else {
        return false;
    };
    if decl.kind() != "lexical_declaration" || !decl.child(0).is_some_and(|c| c.kind() == "const") {
        return false;
    }
    let Some(parent) = decl.parent() else {
        return false;
    };
    if parent.kind() == "program" {
        return true;
    }
    parent.kind() == "export_statement" && parent.parent().is_some_and(|gp| gp.kind() == "program")
}

fn has_ancestor(mut node: Node, kind: &str) -> bool {
    while let Some(parent) = node.parent() {
        if parent.kind() == kind {
            return true;
        }
        node = parent;
    }
    false
}

fn classify_kotlin_class(node: Node) -> &'static str {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.kind() == "interface" {
            return "interface";
        }
        if child.kind() == "modifiers" {
            let mut m_cursor = child.walk();
            for mod_node in child.children(&mut m_cursor) {
                if mod_node.kind() == "class_modifier"
                    && (0..mod_node.child_count())
                        .any(|i| mod_node.child(i).is_some_and(|c| c.kind() == "enum"))
                {
                    return "enum";
                }
            }
        }
    }
    "class"
}

fn is_kotlin_member_function(mut node: Node) -> bool {
    while let Some(parent) = node.parent() {
        match parent.kind() {
            "class_body" | "enum_class_body" => return true,
            "function_body" | "block" | "lambda_literal" => return false,
            _ => node = parent,
        }
    }
    false
}

fn find_child_by_kind<'a>(node: Node<'a>, kinds: &[&str]) -> Option<Node<'a>> {
    (0..node.child_count())
        .filter_map(|i| node.child(i))
        .find(|child| kinds.contains(&child.kind()))
}

fn extract_name(node: Node, source: &[u8], lang: Language) -> Option<String> {
    if lang == Language::Kotlin {
        match node.kind() {
            "type_alias" => {
                if let Some(ty) = node.child_by_field_name("type") {
                    let trimmed = ty.utf8_text(source).ok()?.trim();
                    if !trimmed.is_empty() {
                        return Some(trimmed.to_string());
                    }
                }
            }
            "companion_object" => {
                let explicit = node
                    .child_by_field_name("name")
                    .and_then(|n| n.utf8_text(source).ok())
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                return Some(explicit.unwrap_or("Companion").to_string());
            }
            "secondary_constructor" => return Some("constructor".to_string()),
            _ => {}
        }
    }

    if lang == Language::Rust && node.kind() == "impl_item" {
        let ty = node
            .child_by_field_name("type")
            .and_then(|n| n.utf8_text(source).ok())
            .map(str::trim)?;
        if let Some(tr) = node
            .child_by_field_name("trait")
            .and_then(|n| n.utf8_text(source).ok())
            .map(str::trim)
        {
            return Some(format!("{tr} for {ty}"));
        }
        return Some(ty.to_string());
    }

    if let Some(name_node) = node.child_by_field_name("name") {
        if let Ok(text) = name_node.utf8_text(source) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }

    if let Some(decl) = node.child_by_field_name("declarator") {
        if let Some(id) = find_first_identifier(decl, source) {
            return Some(id);
        }
    }

    None
}

fn find_first_identifier(node: Node, source: &[u8]) -> Option<String> {
    if matches!(
        node.kind(),
        "identifier" | "field_identifier" | "type_identifier"
    ) {
        return node.utf8_text(source).ok().map(|s| s.trim().to_string());
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if let Some(found) = find_first_identifier(child, source) {
            return Some(found);
        }
    }
    None
}

fn extract_signature(node: Node, source: &[u8], lang: Language) -> Option<String> {
    let span_node = outer_js_const_span(node);
    let start_byte = span_node.start_byte();
    let end_byte = node
        .child_by_field_name("body")
        .or_else(|| {
            node.child_by_field_name("value")
                .and_then(|v| v.child_by_field_name("body"))
        })
        .or_else(|| {
            if lang == Language::Kotlin {
                find_child_by_kind(
                    node,
                    &["class_body", "enum_class_body", "function_body", "block"],
                )
            } else {
                None
            }
        })
        .map(|b| b.start_byte())
        .unwrap_or_else(|| span_node.end_byte());

    if end_byte <= start_byte || end_byte > source.len() {
        return None;
    }

    let raw = std::str::from_utf8(&source[start_byte..end_byte]).ok()?;
    let mut compact = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");

    if let Some(stripped) = compact.strip_suffix('{') {
        compact = stripped.trim_end().to_string();
    } else if let Some(stripped) = compact.strip_suffix(':') {
        compact = stripped.trim_end().to_string();
    }

    if compact.is_empty() {
        return None;
    }

    Some(truncate_sig(&compact))
}

fn truncate_sig(s: &str) -> String {
    if s.chars().count() <= MAX_SIGNATURE_CHARS {
        return s.to_string();
    }
    let mut out: String = s.chars().take(MAX_SIGNATURE_CHARS - 3).collect();
    out.push_str("...");
    out
}

/// Resolves a single `SymbolOutline` by name (or `Parent/member` leaf) with optional `start_line` disambiguation.
pub fn resolve_symbol_outline(
    canon_root: &Path,
    rel: &str,
    syms: &[SymbolOutline],
    symbol: &str,
    start_line: Option<usize>,
) -> Result<SymbolOutline> {
    let trimmed_sym = symbol.trim();
    if trimmed_sym.is_empty() {
        bail!("symbol cannot be empty.");
    }
    let leaf_name = trimmed_sym
        .rsplit("::")
        .next()
        .unwrap_or(trimmed_sym)
        .rsplit(&['/', '.'][..])
        .next()
        .unwrap_or(trimmed_sym);
    let matching: Vec<&SymbolOutline> = syms
        .iter()
        .filter(|s| s.name == trimmed_sym || s.name == leaf_name)
        .collect();

    if matching.is_empty() {
        bail!(
            "{}",
            crate::suggest::suggest_symbol_not_found(canon_root, rel, trimmed_sym)
        );
    }

    if matching.len() == 1 {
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
        return Ok(sym.clone());
    }

    let format_matches = |list: &[&SymbolOutline]| {
        list.iter()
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
    };

    if let Some(req_line) = start_line {
        let exact: Vec<&SymbolOutline> = matching
            .iter()
            .copied()
            .filter(|s| s.start_line == req_line)
            .collect();
        if exact.len() == 1 {
            return Ok(exact[0].clone());
        }
        let containing: Vec<&SymbolOutline> = matching
            .iter()
            .copied()
            .filter(|s| req_line >= s.start_line && req_line <= s.end_line)
            .collect();
        if containing.len() == 1 {
            return Ok(containing[0].clone());
        }
        let list = format_matches(&matching);
        bail!(
            "Symbol '{trimmed_sym}' is ambiguous in {rel} (startLine {req_line} did not uniquely match): {list}. Pass {{ startLine: <line> }}."
        );
    }

    let list = format_matches(&matching);
    bail!(
        "Symbol '{trimmed_sym}' matched {} times in {rel}: {list}. Pass {{ startLine: <line> }} to disambiguate.",
        matching.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outline_extracts_module_level_ts_consts_without_locals() {
        let src = r#"export const EDGE_SCORE_VERSION = 2;

export const EDGE_SCORE_WEIGHTS: Record<string, number> = {
  winRate: 15,
  profitFactor: 25,
};

const { destructured } = EDGE_SCORE_WEIGHTS;

export const computeScore = (x: number): number => {
  const localHelper = x * 2;
  return localHelper;
};
"#;
        let syms = extract_outline_from_str(Language::TypeScript, src).unwrap();
        let summary: Vec<(&str, &str)> = syms
            .iter()
            .map(|s| (s.kind.as_str(), s.name.as_str()))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("const", "EDGE_SCORE_VERSION"),
                ("const", "EDGE_SCORE_WEIGHTS"),
                ("function", "computeScore"),
            ]
        );
        let weights = syms
            .iter()
            .find(|s| s.name == "EDGE_SCORE_WEIGHTS")
            .unwrap();
        assert_eq!(weights.start_line, 3);
        assert_eq!(weights.end_line, 6);
    }

    #[test]
    fn outline_extracts_exported_ts_arrow_functions() {
        let src = "export const cn = (...inputs: string[]) => inputs.join(' ');\nexport const fmt = (v: number): string => {\n  return String(v);\n};\n";
        let syms = extract_outline_from_str(Language::TypeScript, src).unwrap();
        assert_eq!(syms.len(), 2);
        assert_eq!(syms[0].name, "cn");
        assert_eq!(syms[0].kind, "function");
        assert_eq!(syms[0].start_line, 1);
        assert_eq!(syms[1].name, "fmt");
        assert_eq!(syms[1].start_line, 2);
        assert_eq!(syms[1].end_line, 4);
    }

    #[test]
    fn outline_extracts_kotlin_classes_interfaces_objects_and_functions() {
        let src = r#"package demo.player

typealias DropReason = String

interface SourceSwitch {
    fun canSwitch(): Boolean
}

enum class DropKind {
    NETWORK,
    OTHER,
}

class LivePolicy(private val creditMs: Long = 30_000L) {
    companion object {
        const val DEFAULT_MS = 30_000L
    }

    constructor(flag: Boolean) : this(if (flag) 10_000L else 30_000L)

    fun onDrop(nowMs: Long): Int {
        fun helper(): Int = 1
        return helper()
    }
}

object Registry {
    fun topReset() = Unit
}

suspend fun topLevelLoad(url: String) = url
"#;
        let syms = extract_outline_from_str(Language::Kotlin, src).unwrap();
        let summary: Vec<(&str, &str)> = syms
            .iter()
            .map(|s| (s.kind.as_str(), s.name.as_str()))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("type", "DropReason"),
                ("interface", "SourceSwitch"),
                ("method", "canSwitch"),
                ("enum", "DropKind"),
                ("class", "LivePolicy"),
                ("object", "Companion"),
                ("method", "constructor"),
                ("method", "onDrop"),
                ("function", "helper"),
                ("object", "Registry"),
                ("method", "topReset"),
                ("function", "topLevelLoad"),
            ]
        );
        let policy = syms.iter().find(|s| s.name == "LivePolicy").unwrap();
        assert_eq!(
            policy.signature.as_deref(),
            Some("class LivePolicy(private val creditMs: Long = 30_000L)")
        );
        let expr_fn = syms.iter().find(|s| s.name == "topLevelLoad").unwrap();
        assert_eq!(
            expr_fn.signature.as_deref(),
            Some("suspend fun topLevelLoad(url: String)")
        );
    }

    #[test]
    fn p1_31_resolve_symbol_outline_supports_rust_double_colon() {
        let dir = tempfile::TempDir::new().unwrap();
        let syms = vec![SymbolOutline {
            kind: "method".to_string(),
            name: "bar".to_string(),
            start_line: 3,
            end_line: 5,
            signature: Some("pub fn bar()".to_string()),
        }];
        let resolved = resolve_symbol_outline(dir.path(), "src/lib.rs", &syms, "Foo::bar", None)
            .expect("Foo::bar should resolve leaf method bar");
        assert_eq!(resolved.name, "bar");
    }
}
