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
SKIP_DIRS = {".git", "target", "dist", ".smgrep", ".closeout", "__pycache__", "node_modules"}
FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        rel = path.relative_to(REPO_ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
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
    for path in files:
        if path.suffix != ".md":
            continue
        raw = path.read_text(encoding="utf-8")
        stripped = INLINE_CODE_RE.sub("", FENCED_BLOCK_RE.sub("", raw))
        for match in MD_LINK_RE.finditer(stripped):
            target = match.group(1).strip()
            if (
                not target
                or target.startswith("#")
                or "://" in target
                or target.startswith("mailto:")
                or target.startswith("<")
            ):
                continue
            rel_target = target.split("#", 1)[0].split("?", 1)[0]
            if not rel_target:
                continue
            checked += 1
            resolved = (path.parent / rel_target).resolve()
            if not resolved.exists():
                errors.append(
                    f"broken relative link in {path.relative_to(REPO_ROOT)}: {target}"
                )
    return checked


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

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"repo-check OK: {json_count} json, {toml_count} toml, {link_count} md links, "
        f"{py_count} python, {skill_entries} skill entries"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
