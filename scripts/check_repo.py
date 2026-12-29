#!/usr/bin/env python3
"""Deterministic, offline repository hygiene checks (JSON, TOML, Markdown links, Python compile, skill zip)."""

from __future__ import annotations

import json
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tempfile
import tomllib
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "target", "dist", ".smgrep", ".closeout", ".workbench", "__pycache__", "node_modules"}
FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
MD_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
HTML_ANCHOR_RE = re.compile(r'<a\s+id=["\']([^"\']+)["\']\s*>', re.IGNORECASE)
EDGES_PATH_PREFIXES = ("crates/", "docs/", "skills/", "configs/", "scripts/", "benchmarks/", "assets/")


def collect_md_anchors(md_path: Path) -> set[str]:
    text = FENCED_BLOCK_RE.sub("", md_path.read_text(encoding="utf-8"))
    anchors = {m.group(1) for m in HTML_ANCHOR_RE.finditer(text)}
    seen: dict[str, int] = {}
    for match in MD_HEADING_RE.finditer(text):
        heading = re.sub(r"`([^`]*)`", r"\1", match.group(1).strip())
        slug = re.sub(r"[^a-z0-9 -]", "", heading.lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return anchors


def iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        rel = path.relative_to(REPO_ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if rel.parts[:2] == ("benchmarks", "runs"):
            continue
        if path.is_file():
            files.append(path)
    return files


def check_json_files(files: list[Path], errors: list[str]) -> int:
    count = 0
    for path in files:
        if path.suffix != ".json":
            continue
        count += 1
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid JSON {path.relative_to(REPO_ROOT)}: {exc}")
    return count


def check_toml_files(files: list[Path], errors: list[str]) -> int:
    count = 0
    for path in files:
        if path.suffix != ".toml":
            continue
        count += 1
        try:
            tomllib.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid TOML {path.relative_to(REPO_ROOT)}: {exc}")
    return count


def check_markdown_links(files: list[Path], errors: list[str]) -> int:
    checked = 0
    anchor_cache: dict[Path, set[str]] = {}
    for path in files:
        if path.suffix != ".md":
            continue
        raw = path.read_text(encoding="utf-8")
        stripped = INLINE_CODE_RE.sub("", FENCED_BLOCK_RE.sub("", raw))
        for match in MD_LINK_RE.finditer(stripped):
            target = match.group(1).strip()
            if (
                not target
                or "://" in target
                or target.startswith("mailto:")
                or target.startswith("<")
            ):
                continue
            rel_part, _, frag = target.partition("#")
            rel_target = rel_part.split("?", 1)[0]
            if not rel_target and not frag:
                continue
            checked += 1
            resolved = path if not rel_target else (path.parent / rel_target).resolve()
            if not resolved.exists():
                errors.append(
                    f"broken relative link in {path.relative_to(REPO_ROOT)}: {target}"
                )
                continue
            if frag and resolved.suffix == ".md":
                anchors = anchor_cache.setdefault(resolved, collect_md_anchors(resolved))
                if frag not in anchors:
                    errors.append(
                        f"broken anchor in {path.relative_to(REPO_ROOT)}: {target}"
                    )
    return checked


def check_edges_invariants(errors: list[str]) -> int:
    edges_path = REPO_ROOT / "docs" / "EDGES.md"
    edges = edges_path.read_text(encoding="utf-8")
    checked = 0
    for token in INLINE_CODE_RE.findall(edges):
        inner = token[1:-1].strip().rstrip("/")
        if any(inner.startswith(p) for p in EDGES_PATH_PREFIXES) and "*" not in inner:
            checked += 1
            if not (REPO_ROOT / inner).exists():
                errors.append(f"docs/EDGES.md references missing path `{inner}`")

    checks = [
        ("crates/smgrep-sandbox/src/cli.rs", r"MAX_CLI_BATCH_CMDS:\s*usize\s*=\s*(\d+)", "8"),
        ("crates/smgrep-sandbox/src/cascade.rs", r"DEFAULT_SMART_INLINE_MAX_LINES:\s*usize\s*=\s*(\d+)", "150"),
        ("crates/smgrep-engine/src/read.rs", r"DEFAULT_READ_MAX_LINES:\s*usize\s*=\s*(\d+)", "150"),
        ("crates/smgrep-core/src/lib.rs", r"DEFAULT_MAX_OUTPUT_BYTES:\s*usize\s*=\s*([\d_]+)", "24_576"),
        ("crates/smgrep-engine/src/daemon/server.rs", r"fn\s+(handle_search)\b", "handle_search"),
        ("crates/smgrep-engine/src/daemon/pool.rs", r"fn\s+(get_or_load_embedder)\b", "get_or_load_embedder"),
        ("crates/smgrep-cli/src/render.rs", r"fn\s+(cap_read_end)\b", "cap_read_end"),
    ]
    for rel_file, pattern, expected in checks:
        checked += 1
        src = (REPO_ROOT / rel_file).read_text(encoding="utf-8")
        m = re.search(pattern, src)
        if not m or m.group(1) != expected:
            errors.append(f"invariant mismatch in {rel_file} for `{pattern}` (expected {expected})")
            continue
        prose_needle = f"{int(expected.replace('_', '')) // 1024} KB" if expected == "24_576" else expected
        if prose_needle not in edges:
            errors.append(f"docs/EDGES.md missing expected value/symbol `{prose_needle}`")
    return checked


def check_plugin_version(errors: list[str]) -> str:
    """Claude Code only offers an update when the plugin version changes, so it must follow the release."""
    cargo = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    release = cargo["workspace"]["package"]["version"]
    manifest = REPO_ROOT / "skills" / ".claude-plugin" / "plugin.json"
    plugin = json.loads(manifest.read_text(encoding="utf-8")).get("version")
    if plugin != release:
        errors.append(f"{manifest.relative_to(REPO_ROOT)} has version {plugin}, Cargo.toml has {release}")
    return release


def check_python_syntax(files: list[Path], tmpdir: Path, errors: list[str]) -> int:
    count = 0
    for path in files:
        if path.suffix != ".py":
            continue
        cfile = tmpdir / f"{count}_{path.stem}.pyc"
        count += 1
        try:
            py_compile.compile(str(path), cfile=str(cfile), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"Python syntax error in {path.relative_to(REPO_ROOT)}: {exc}")
    return count


def check_skill_packaging(tmpdir: Path, errors: list[str]) -> int:
    out_zip = tmpdir / "smgrep.skill"
    script = REPO_ROOT / "scripts" / "package-skill.py"
    proc = subprocess.run(
        [sys.executable, "-B", str(script), "--out", str(out_zip)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        errors.append(
            f"package-skill.py failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
        return 0
    try:
        with zipfile.ZipFile(out_zip, "r") as zf:
            names = set(zf.namelist())
    except Exception as exc:
        errors.append(f"invalid skill archive produced: {exc}")
        return 0

    required = {
        "smgrep/SKILL.md",
        "smgrep/references/cli-hybrid.md",
        "smgrep/references/workflows.md",
    }
    missing = sorted(required - names)
    if missing:
        errors.append(f"skill archive missing entries: {', '.join(missing)}")
    return len(names)


def main() -> int:
    files = iter_repo_files()
    errors: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        json_count = check_json_files(files, errors)
        toml_count = check_toml_files(files, errors)
        link_count = check_markdown_links(files, errors)
        py_count = check_python_syntax(files, tmpdir, errors)
        skill_entries = check_skill_packaging(tmpdir, errors)
        edges_checks = check_edges_invariants(errors)
        plugin_version = check_plugin_version(errors)

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"repo-check OK: {json_count} json, {toml_count} toml, {link_count} md links, "
        f"{py_count} python, {skill_entries} skill entries, {edges_checks} edge invariants, plugin {plugin_version}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
