#!/usr/bin/env python3
"""
Renders terminal demo SVGs in docs/images/demos/ from small .demo.txt spec files in
docs/images/demos/specs/, matching the visual style of docs/images/demos/hero.svg.

Every rendered demo is deterministic (sorted spec order, no timestamps, LF endings)
and truncates overly wide lines explicitly with " ... [line truncated]".
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPECS_DIR = ROOT / "docs" / "images" / "demos" / "specs"
DEFAULT_OUT_DIR = ROOT / "docs" / "images" / "demos"

WIDTH = 1200
PADDING_X = 28
TOP_Y = 78
CMD_GAP = 36
LINE_STEP = 27
BOTTOM_PAD = 28
MAX_CHARS = 118
TRUNC_SUFFIX = " ... [line truncated]"
TAB_SIZE = 4

FONT_FAMILY = "ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace"
FONT_SIZE = "15.2"

HIT_HEADER_RE = re.compile(
    r"^(\./\S+?)(\s+\([^)]+\))(\s+\[[^\]]+\])(.*)$"
)
NUM_LINE_RE = re.compile(r"^(\s*\d+\s+\|\s)(.*)$")
CUT_LINE_RE = re.compile(r"^\.\.\.(\s.*)?$")


def _parse_line_set(raw: str) -> set[int]:
    result: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            for n in range(int(start_s.strip()), int(end_s.strip()) + 1):
                result.add(n)
        else:
            result.add(int(part))
    return result


def parse_spec(spec_path: Path) -> dict[str, object]:
    text = spec_path.read_text(encoding="utf-8")
    if "\n---\n" not in text:
        raise ValueError(f"{spec_path}: missing '---' separator between metadata and body")
    meta_raw, body_raw = text.split("\n---\n", 1)

    meta: dict[str, str] = {}
    for line in meta_raw.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"{spec_path}: invalid metadata line: {line!r}")
        key, val = line.split(":", 1)
        meta[key.strip().lower()] = val.strip()

    for required in ("title", "header", "command"):
        if not meta.get(required):
            raise ValueError(f"{spec_path}: missing required key {required!r}")

    output_name = meta.get("output") or f"{spec_path.name.removesuffix('.demo.txt')}.svg"
    body_lines = body_raw.rstrip("\n").splitlines()

    return {
        "title": meta["title"],
        "header": meta["header"],
        "command": meta["command"],
        "output": output_name,
        "highlight": _parse_line_set(meta.get("highlight", "")),
        "highlight_warn": _parse_line_set(meta.get("highlight-warn", "")),
        "lines": body_lines,
    }


def _truncate_display(line: str) -> str:
    expanded = line.expandtabs(TAB_SIZE)
    if len(expanded) <= MAX_CHARS:
        return expanded
    keep = max(0, MAX_CHARS - len(TRUNC_SUFFIX))
    return expanded[:keep] + TRUNC_SUFFIX


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _render_tspan(text: str, fill: str, weight: str | None = None) -> str:
    attrs = f'fill="{fill}"'
    if weight:
        attrs += f' font-weight="{weight}"'
    return f"<tspan {attrs}>{_esc(text)}</tspan>"


def _render_command_line(y: int, command: str) -> str:
    display = _truncate_display(f"$ {command}")
    if display.startswith("$ "):
        body = display[2:]
        return (
            f'<text x="{PADDING_X}" y="{y}" font-family="{FONT_FAMILY}" font-size="{FONT_SIZE}" xml:space="preserve">'
            f'{_render_tspan("$", "#30D158", "700")}{_render_tspan(" " + body, "#F5F5F7", "500")}'
            "</text>"
        )
    return (
        f'<text x="{PADDING_X}" y="{y}" font-family="{FONT_FAMILY}" font-size="{FONT_SIZE}" '
        f'fill="#F5F5F7" font-weight="500" xml:space="preserve">{_esc(display)}</text>'
    )


def _render_body_line(y: int, raw_line: str, is_warn: bool) -> str:
    line = _truncate_display(raw_line)
    if not line.strip():
        return ""

    if CUT_LINE_RE.match(line.strip()):
        return (
            f'<text x="{PADDING_X}" y="{y}" font-family="{FONT_FAMILY}" font-size="{FONT_SIZE}" '
            f'fill="#6E6E73" xml:space="preserve">{_esc(line)}</text>'
        )

    if line.startswith("# "):
        return (
            f'<text x="{PADDING_X}" y="{y}" font-family="{FONT_FAMILY}" font-size="{FONT_SIZE}" '
            f'fill="#A1A1AA" xml:space="preserve">{_esc(line)}</text>'
        )

    m_hit = HIT_HEADER_RE.match(line)
    if m_hit:
        path_part, span_part, sym_part, rest_part = m_hit.groups()
        sym_color = "#FFBD2E" if is_warn else "#30D158"
        parts = [
            _render_tspan(path_part, "#64D2FF"),
            _render_tspan(span_part, "#6E6E73"),
            _render_tspan(sym_part, sym_color, "600" if is_warn else None),
        ]
        if rest_part:
            if is_warn and "[matched " in rest_part:
                idx = rest_part.find("[matched ")
                end_idx = rest_part.find("]", idx)
                if end_idx != -1:
                    end_idx += 1
                    parts.append(_render_tspan(rest_part[:idx], "#6E6E73"))
                    parts.append(_render_tspan(rest_part[idx:end_idx], "#FFBD2E"))
                    parts.append(_render_tspan(rest_part[end_idx:], "#A1A1AA"))
                else:
                    parts.append(_render_tspan(rest_part, "#6E6E73"))
            else:
                parts.append(_render_tspan(rest_part, "#6E6E73"))
        return (
            f'<text x="{PADDING_X}" y="{y}" font-family="{FONT_FAMILY}" font-size="{FONT_SIZE}" xml:space="preserve">'
            + "".join(parts)
            + "</text>"
        )

    m_num = NUM_LINE_RE.match(line)
    if m_num:
        prefix, code = m_num.groups()
        stripped = code.lstrip()
        code_color = "#A1A1AA" if stripped.startswith(("//", "///")) else "#F5F5F7"
        return (
            f'<text x="{PADDING_X}" y="{y}" font-family="{FONT_FAMILY}" font-size="{FONT_SIZE}" xml:space="preserve">'
            f'{_render_tspan(prefix, "#6E6E73")}{_render_tspan(code, code_color)}'
            "</text>"
        )

    return (
        f'<text x="{PADDING_X}" y="{y}" font-family="{FONT_FAMILY}" font-size="{FONT_SIZE}" '
        f'fill="#F5F5F7" xml:space="preserve">{_esc(line)}</text>'
    )


def _group_ranges(lines: set[int]) -> list[tuple[int, int]]:
    if not lines:
        return []
    ordered = sorted(lines)
    ranges: list[tuple[int, int]] = []
    start = prev = ordered[0]
    for n in ordered[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append((start, prev))
            start = prev = n
    ranges.append((start, prev))
    return ranges


def render_demo(spec: dict[str, object], out_path: Path) -> None:
    title = str(spec["title"])
    header = str(spec["header"])
    command = str(spec["command"])
    body_lines: list[str] = spec["lines"]  # type: ignore[assignment]
    highlight: set[int] = spec["highlight"]  # type: ignore[assignment]
    highlight_warn: set[int] = spec["highlight_warn"]  # type: ignore[assignment]

    first_body_y = TOP_Y + CMD_GAP
    height = first_body_y + max(len(body_lines) - 1, 0) * LINE_STEP + BOTTOM_PAD

    out_lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img" aria-labelledby="title">',
        f'<title id="title">{_esc(title)}</title>',
        '<defs><style>text{font-variant-ligatures:none;font-feature-settings:"liga" 0,"calt" 0;}</style></defs>',
        f'<rect x="1" y="1" width="{WIDTH - 2}" height="{height - 2}" rx="14" fill="#0A0A0C" stroke="#27272A" stroke-width="1.5"/>',
        '<circle cx="28" cy="24" r="6" fill="#FF5F56"/>',
        '<circle cx="48" cy="24" r="6" fill="#FFBD2E"/>',
        '<circle cx="68" cy="24" r="6" fill="#27C93F"/>',
        f'<text x="1172" y="29" text-anchor="end" font-family="{FONT_FAMILY}" font-size="13.5" fill="#A1A1AA">{_esc(header)}</text>',
        '<line x1="22" y1="44" x2="1178" y2="44" stroke="#27272A" stroke-width="1"/>',
    ]

    for start, end in _group_ranges(highlight):
        y_top = first_body_y + (start - 1) * LINE_STEP - 18
        h_box = (end - start + 1) * LINE_STEP - 2
        out_lines.append(
            f'<rect x="18" y="{y_top}" width="{WIDTH - 36}" height="{h_box}" rx="6" fill="#102218" stroke="#1F4D34" stroke-width="1"/>'
        )
        out_lines.append(
            f'<rect x="18" y="{y_top}" width="3.5" height="{h_box}" rx="2" fill="#30D158"/>'
        )

    for start, end in _group_ranges(highlight_warn):
        y_top = first_body_y + (start - 1) * LINE_STEP - 18
        h_box = (end - start + 1) * LINE_STEP - 2
        out_lines.append(
            f'<rect x="18" y="{y_top}" width="{WIDTH - 36}" height="{h_box}" rx="6" fill="#241B0D" stroke="#5C4218" stroke-width="1"/>'
        )
        out_lines.append(
            f'<rect x="18" y="{y_top}" width="3.5" height="{h_box}" rx="2" fill="#FFBD2E"/>'
        )

    out_lines.append(_render_command_line(TOP_Y, command))

    for idx, raw_line in enumerate(body_lines, start=1):
        y = first_body_y + (idx - 1) * LINE_STEP
        rendered = _render_body_line(y, raw_line, is_warn=(idx in highlight_warn))
        if rendered:
            out_lines.append(rendered)

    out_lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render terminal demo SVGs from .demo.txt specs.")
    parser.add_argument("--specs-dir", type=Path, default=DEFAULT_SPECS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    spec_paths = sorted(args.specs_dir.glob("*.demo.txt"))
    if not spec_paths:
        raise SystemExit(f"No .demo.txt specs found in {args.specs_dir}")

    rendered: list[Path] = []
    for spec_path in spec_paths:
        spec = parse_spec(spec_path)
        out_path = args.out_dir / str(spec["output"])
        render_demo(spec, out_path)
        rendered.append(out_path)

    print(f"Rendered demos -> {', '.join(str(p) for p in rendered)}")


if __name__ == "__main__":
    main()
