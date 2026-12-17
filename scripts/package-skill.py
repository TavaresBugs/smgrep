#!/usr/bin/env python3
"""Package skills/smgrep/ into a reproducible .skill archive (zip)."""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = REPO_ROOT / "skills" / "smgrep"
DEFAULT_OUT = REPO_ROOT / "dist" / "smgrep.skill"

IGNORED_NAMES = {".DS_Store", "__pycache__"}


def build_archive(skill_dir: Path, out_path: Path) -> int:
    if not (skill_dir / "SKILL.md").is_file():
        raise FileNotFoundError(f"Missing SKILL.md under {skill_dir}")

    files = sorted(
        p
        for p in skill_dir.rglob("*")
        if p.is_file() and not any(part in IGNORED_NAMES for part in p.parts)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files:
            arcname = f"smgrep/{file_path.relative_to(skill_dir).as_posix()}"
            info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, file_path.read_bytes())
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description="Package skills/smgrep into a .skill file")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output .skill path")
    args = parser.parse_args()
    count = build_archive(SKILL_DIR, args.out)
    print(f"Packaged {count} file(s) -> {args.out}")


if __name__ == "__main__":
    main()
