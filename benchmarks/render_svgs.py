#!/usr/bin/env python3
"""
Generates docs/images/benchmark/results.svg from benchmarks/results.json and aim.svg from
benchmarks/usage.json, so every number in the charts is a measured one and the images stay
deterministic.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results.json"
OUT = ROOT / "docs" / "images" / "benchmark" / "results.svg"
USAGE = ROOT / "benchmarks" / "usage.json"
AIM_OUT = ROOT / "docs" / "images" / "benchmark" / "aim.svg"
AIM_STEPS = (
    ("vague", "A Vague Request", "4 loose words"),
    ("one", "One Description", "average of the 4 kinds"),
    ("pair", "Question + What It Does", "the whole project"),
    ("folder", "+ The Right Folder", "--path src/net"),
    ("file", "+ The Right File", "--path src/net/client.ts"),
)


def _ref_t(
    x: int,
    y: int,
    s: str,
    size: float = 11.5,
    fill: str = "#A1A1AA",
    w: int = 400,
    font: str = "-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif",
    extra: str = "",
) -> str:
    return (
        f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" '
        f'font-weight="{w}" fill="{fill}" {extra}>{html.escape(s)}</text>'
    )


def _ref_rect(x: int, y: int, w: float, h: int, r: int, fill: str, extra: str = "") -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" {extra}/>'


def _ref_line(y: int, x1: int = 36, x2: int = 984) -> str:
    return f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="#1F1F24"/>'


def _render_retrieval_chart(
    out_path: Path,
    title: str,
    right: str,
    heroes: list[tuple[str, str]],
    head: str,
    rows: list[tuple[str, str, float, str, float, str]],
    foot: str,
) -> None:
    sans = "-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif"
    mono = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
    green, white, dim, faint = "#30D158", "#F5F5F7", "#A1A1AA", "#6E6E73"
    h = 222 + len(rows) * 64 + 50
    o = [
        f'<svg width="1020" height="{h}" viewBox="0 0 1020 {h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(title)}">',
        _ref_rect(1, 1, 1018, h - 2, 16, "#0A0A0C", 'stroke="#27272A" stroke-width="1.5"'),
        _ref_t(36, 34, "BENCHMARK", 10.5, faint, 600, mono, 'letter-spacing="1.2"'),
        _ref_t(36, 59, title, 21, white, 600, sans),
        _ref_t(984, 58, right, 11.2, faint, 400, mono, 'text-anchor="end"'),
        _ref_rect(36, 80, 948, 76, 12, "#111114", 'stroke="#1F1F24"'),
    ]
    for i, (big, label) in enumerate(heroes):
        x = 64 + i * 316
        if i:
            o.append(f'<line x1="{x - 28}" y1="96" x2="{x - 28}" y2="140" stroke="#27272A"/>')
        o += [
            _ref_t(x, 118, big, 26, green if i == 0 else white, 700, sans),
            _ref_t(x, 141, label, 11.5, dim, 400, sans),
        ]
    o += [
        _ref_t(36, 190, head, 11.5, dim, 600, sans),
        _ref_rect(752, 182, 8, 8, 4, "#636366"),
        _ref_t(768, 190, "1 description", 11.5, dim, 400, sans),
        _ref_rect(876, 182, 8, 8, 4, green),
        _ref_t(892, 190, "4 descriptions", 11.5, dim, 400, sans),
        _ref_line(202),
    ]
    for i, (label, sub, old, oc, new, nc) in enumerate(rows):
        y = 222 + i * 64
        o += [
            _ref_t(36, y + 14, label, 13.2, white, 600, sans),
            _ref_t(36, y + 31, sub, 9.8, faint, 400, mono),
        ]
        for dy, v, c, col, tc in ((0, old, oc, "#636366", dim), (22, new, nc, green, green)):
            o += [
                _ref_rect(230, y + dy + 4, 600, 8, 4, "#1C1C20"),
                _ref_rect(230, y + dy + 4, round(v * 6, 1), 8, 4, col),
                _ref_t(846, y + dy + 12, f"{v:.1f}%", 11.5, tc, 600, mono),
                _ref_t(984, y + dy + 12, c, 9.8, faint, 400, mono, 'text-anchor="end"'),
            ]
    o += [_ref_line(h - 42), _ref_t(36, h - 20, foot, 10, faint, 400, mono), "</svg>"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(o) + "\n", encoding="utf-8")


def _render_aim_chart(out_path: Path, usage: dict[str, Any]) -> None:
    sans = "-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif"
    mono = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
    title = "The Closer You Aim, the More You Find"
    n = usage["rows"]["pair"]["n"]
    h = 96 + len(AIM_STEPS) * 52 + 50
    o = [
        f'<svg width="1020" height="{h}" viewBox="0 0 1020 {h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(title)}">',
        _ref_rect(1, 1, 1018, h - 2, 16, "#0A0A0C", 'stroke="#27272A" stroke-width="1.5"'),
        _ref_t(36, 34, "HOW YOU SEARCH", 10.5, "#6E6E73", 600, mono, 'letter-spacing="1.2"'),
        _ref_t(36, 59, title, 21, "#F5F5F7", 600, sans),
        _ref_t(984, 58, "Whole function in the first answer", 11.5, "#A1A1AA", 400, sans, 'text-anchor="end"'),
        _ref_line(78),
    ]
    for i, (key, label, sub) in enumerate(AIM_STEPS):
        y = 98 + i * 52
        pct = _pct(usage["rows"][key])
        green = key in ("pair", "folder", "file")
        o += [
            _ref_t(36, y + 14, label, 13.2, "#F5F5F7", 600, sans),
            _ref_t(36, y + 31, sub, 9.8, "#6E6E73", 400, mono),
            _ref_rect(250, y + 9, 640, 12, 6, "#1C1C20"),
            _ref_rect(250, y + 9, round(pct * 6.4, 1), 12, 6, "#30D158" if green else "#636366"),
            _ref_t(984, y + 21, f"{pct:.0f}%", 17, "#30D158" if green else "#A1A1AA", 700, sans, 'text-anchor="end"'),
        ]
    foot = f"{n} functions of cargo, sqlalchemy and prometheus · {usage['suite']} · best case: the folder or file is the right one"
    o += [_ref_line(h - 42), _ref_t(36, h - 20, foot, 10, "#6E6E73", 400, mono), "</svg>"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(o) + "\n", encoding="utf-8")


def _pct(cell: dict[str, int]) -> float:
    return 100.0 * cell["whole"] / cell["n"]


def _row(label: str, sub: str, cells: dict[str, Any]) -> tuple[str, str, float, str, float, str]:
    one, four = cells["1"], cells["4"]
    return (label, sub, _pct(one), f"{one['whole']}/{one['n']}", _pct(four), f"{four['whole']}/{four['n']}")


def main() -> None:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    total = data["overall"]
    rows = [_row(name, f"{cells['4']['n']} functions", cells) for name, cells in data["by_project"].items()]
    rows += [_row(f"{size.capitalize()} functions", span, data["by_size"][size]) for size, span in data["sizes"].items()]
    _render_retrieval_chart(
        OUT,
        "Was the Whole Function in the First Answer?",
        f"{total['4']['n']} functions · {len(data['by_project'])} public projects",
        [
            (f"{_pct(total['4']):.0f}%", "With 4 Descriptions of the Target"),
            (f"{_pct(total['1']):.0f}%", "With 1 Description"),
            (f"{100.0 * total['4']['named'] / total['4']['n']:.0f}%", "Shown or Listed by Name, 4 Descriptions"),
        ],
        "Whole Function in the First Answer",
        rows,
        f"smgrep {data['version']} · default settings · {data['suite']}",
    )
    print(f"Rendered {OUT.relative_to(ROOT)}")
    _render_aim_chart(AIM_OUT, json.loads(USAGE.read_text(encoding="utf-8")))
    print(f"Rendered {AIM_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
