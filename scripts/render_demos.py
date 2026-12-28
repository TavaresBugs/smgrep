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
BARE_PATH_RE = re.compile(r"^\./\S+$")
OUTLINE_HEADER_RE = re.compile(r"^([^\s]+\.[A-Za-z0-9_]+)(\s+\(\d+\s+symbols?\))$")
NUM_LINE_RE = re.compile(r"^(\s*\d+(?:-\d+)?\s+\|\s)(.*)$")
CUT_LINE_RE = re.compile(r"^\.\.\.(\s.*)?$")


def _card_chrome(width: int) -> dict[str, object]:
    if width < 1000:
        return {
            "padding_x": 26,
            "dot_r": 5.5,
            "dot_xs": (26, 44, 62),
            "header_y": 28,
            "header_font_size": "12",
            "top_y": 76,
            "cmd_gap": 32,
            "divider_pad": 20,
        }
    return {
        "padding_x": 28,
        "dot_r": 6,
        "dot_xs": (28, 48, 68),
        "header_y": 29,
        "header_font_size": "13.5",
        "top_y": 78,
        "cmd_gap": 36,
        "divider_pad": 22,
    }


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

    for required in ("title", "header"):
        if not meta.get(required):
            raise ValueError(f"{spec_path}: missing required key {required!r}")

    output_name = meta.get("output") or f"{spec_path.name.removesuffix('.demo.txt')}.svg"
    body_lines = body_raw.rstrip("\n").splitlines()
    command = meta.get("command", "")
    if not command and not any(line.startswith("$ ") for line in body_lines):
        raise ValueError(f"{spec_path}: missing required key 'command' (or any '$ ' line in body)")

    width = int(meta["width"]) if meta.get("width") else WIDTH
    min_height = int(meta["min-height"]) if meta.get("min-height") else 0
    font_size = meta.get("font-size") or FONT_SIZE
    line_step = int(meta["line-step"]) if meta.get("line-step") else LINE_STEP
    chrome = _card_chrome(width)
    padding_x = int(chrome["padding_x"])  # type: ignore[arg-type]
    if meta.get("max-chars"):
        max_chars = int(meta["max-chars"])
    elif width == WIDTH and font_size == FONT_SIZE:
        max_chars = MAX_CHARS
    else:
        max_chars = int((width - 2 * padding_x) / (float(font_size) * 0.605))

    return {
        "title": meta["title"],
        "header": meta["header"],
        "command": command,
        "output": output_name,
        "width": width,
        "min_height": min_height,
        "font_size": font_size,
        "line_step": line_step,
        "max_chars": max_chars,
        "highlight": _parse_line_set(meta.get("highlight", "")),
        "highlight_warn": _parse_line_set(meta.get("highlight-warn", "")),
        "lines": body_lines,
    }


def _truncate_display(line: str, max_chars: int = MAX_CHARS) -> str:
    expanded = line.expandtabs(TAB_SIZE)
    if len(expanded) <= max_chars:
        return expanded
    keep = max(0, max_chars - len(TRUNC_SUFFIX))
    return expanded[:keep] + TRUNC_SUFFIX


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _render_tspan(text: str, fill: str, weight: str | None = None) -> str:
    attrs = f'fill="{fill}"'
    if weight:
        attrs += f' font-weight="{weight}"'
    return f"<tspan {attrs}>{_esc(text)}</tspan>"


def _render_command_line(
    y: int,
    command: str,
    padding_x: int = PADDING_X,
    font_size: str = FONT_SIZE,
    max_chars: int = MAX_CHARS,
) -> str:
    display = _truncate_display(f"$ {command}", max_chars)
    if display.startswith("$ "):
        body = display[2:]
        return (
            f'<text x="{padding_x}" y="{y}" font-family="{FONT_FAMILY}" font-size="{font_size}" xml:space="preserve">'
            f'{_render_tspan("$", "#30D158", "700")}{_render_tspan(" " + body, "#F5F5F7", "500")}'
            "</text>"
        )
    return (
        f'<text x="{padding_x}" y="{y}" font-family="{FONT_FAMILY}" font-size="{font_size}" '
        f'fill="#F5F5F7" font-weight="500" xml:space="preserve">{_esc(display)}</text>'
    )


def _render_body_line(
    y: int,
    raw_line: str,
    is_warn: bool,
    padding_x: int = PADDING_X,
    font_size: str = FONT_SIZE,
    max_chars: int = MAX_CHARS,
) -> str:
    if raw_line.startswith("$ "):
        return _render_command_line(y, raw_line[2:], padding_x, font_size, max_chars)

    line = _truncate_display(raw_line, max_chars)
    if not line.strip():
        return ""

    if CUT_LINE_RE.match(line.strip()):
        return (
            f'<text x="{padding_x}" y="{y}" font-family="{FONT_FAMILY}" font-size="{font_size}" '
            f'fill="#6E6E73" xml:space="preserve">{_esc(line)}</text>'
        )

    if line.startswith("# "):
        return (
            f'<text x="{padding_x}" y="{y}" font-family="{FONT_FAMILY}" font-size="{font_size}" '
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
            f'<text x="{padding_x}" y="{y}" font-family="{FONT_FAMILY}" font-size="{font_size}" xml:space="preserve">'
            + "".join(parts)
            + "</text>"
        )

    if BARE_PATH_RE.match(line):
        return (
            f'<text x="{padding_x}" y="{y}" font-family="{FONT_FAMILY}" font-size="{font_size}" '
            f'fill="#64D2FF" xml:space="preserve">{_esc(line)}</text>'
        )

    m_outline = OUTLINE_HEADER_RE.match(line)
    if m_outline:
        path_part, count_part = m_outline.groups()
        return (
            f'<text x="{padding_x}" y="{y}" font-family="{FONT_FAMILY}" font-size="{font_size}" xml:space="preserve">'
            f'{_render_tspan(path_part, "#64D2FF")}{_render_tspan(count_part, "#6E6E73")}'
            "</text>"
        )

    m_num = NUM_LINE_RE.match(line)
    if m_num:
        prefix, code = m_num.groups()
        stripped = code.lstrip()
        code_color = "#A1A1AA" if stripped.startswith(("//", "///")) else "#F5F5F7"
        return (
            f'<text x="{padding_x}" y="{y}" font-family="{FONT_FAMILY}" font-size="{font_size}" xml:space="preserve">'
            f'{_render_tspan(prefix, "#6E6E73")}{_render_tspan(code, code_color)}'
            "</text>"
        )

    return (
        f'<text x="{padding_x}" y="{y}" font-family="{FONT_FAMILY}" font-size="{font_size}" '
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
    width = int(spec["width"])  # type: ignore[arg-type]
    min_height = int(spec["min_height"])  # type: ignore[arg-type]
    font_size = str(spec["font_size"])
    line_step = int(spec["line_step"])  # type: ignore[arg-type]
    max_chars = int(spec["max_chars"])  # type: ignore[arg-type]
    body_lines: list[str] = spec["lines"]  # type: ignore[assignment]
    highlight: set[int] = spec["highlight"]  # type: ignore[assignment]
    highlight_warn: set[int] = spec["highlight_warn"]  # type: ignore[assignment]

    chrome = _card_chrome(width)
    padding_x = int(chrome["padding_x"])  # type: ignore[arg-type]
    dot_r = chrome["dot_r"]
    dot_xs: tuple[int, int, int] = chrome["dot_xs"]  # type: ignore[assignment]
    header_y = int(chrome["header_y"])  # type: ignore[arg-type]
    header_font_size = str(chrome["header_font_size"])
    top_y = int(chrome["top_y"])  # type: ignore[arg-type]
    cmd_gap = int(chrome["cmd_gap"])  # type: ignore[arg-type]
    divider_pad = int(chrome["divider_pad"])  # type: ignore[arg-type]

    first_body_y = top_y + cmd_gap if command else top_y
    height = max(min_height, first_body_y + max(len(body_lines) - 1, 0) * line_step + BOTTOM_PAD)

    out_lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="title">',
        f'<title id="title">{_esc(title)}</title>',
        '<defs><style>text{font-variant-ligatures:none;font-feature-settings:"liga" 0,"calt" 0;}</style></defs>',
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="14" fill="#0A0A0C" stroke="#27272A" stroke-width="1.5"/>',
        f'<circle cx="{dot_xs[0]}" cy="24" r="{dot_r}" fill="#FF5F56"/>',
        f'<circle cx="{dot_xs[1]}" cy="24" r="{dot_r}" fill="#FFBD2E"/>',
        f'<circle cx="{dot_xs[2]}" cy="24" r="{dot_r}" fill="#27C93F"/>',
        f'<text x="{width - padding_x}" y="{header_y}" text-anchor="end" font-family="{FONT_FAMILY}" font-size="{header_font_size}" fill="#A1A1AA">{_esc(header)}</text>',
        f'<line x1="{divider_pad}" y1="44" x2="{width - divider_pad}" y2="44" stroke="#27272A" stroke-width="1"/>',
    ]

    for start, end in _group_ranges(highlight):
        y_top = first_body_y + (start - 1) * line_step - 18
        h_box = (end - start + 1) * line_step - 2
        out_lines.append(
            f'<rect x="18" y="{y_top}" width="{width - 36}" height="{h_box}" rx="6" fill="#102218" stroke="#1F4D34" stroke-width="1"/>'
        )
        out_lines.append(
            f'<rect x="18" y="{y_top}" width="3.5" height="{h_box}" rx="2" fill="#30D158"/>'
        )

    for start, end in _group_ranges(highlight_warn):
        y_top = first_body_y + (start - 1) * line_step - 18
        h_box = (end - start + 1) * line_step - 2
        out_lines.append(
            f'<rect x="18" y="{y_top}" width="{width - 36}" height="{h_box}" rx="6" fill="#241B0D" stroke="#5C4218" stroke-width="1"/>'
        )
        out_lines.append(
            f'<rect x="18" y="{y_top}" width="3.5" height="{h_box}" rx="2" fill="#FFBD2E"/>'
        )

    if command:
        out_lines.append(_render_command_line(top_y, command, padding_x, font_size, max_chars))

    for idx, raw_line in enumerate(body_lines, start=1):
        y = first_body_y + (idx - 1) * line_step
        rendered = _render_body_line(
            y,
            raw_line,
            is_warn=(idx in highlight_warn),
            padding_x=padding_x,
            font_size=font_size,
            max_chars=max_chars,
        )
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
