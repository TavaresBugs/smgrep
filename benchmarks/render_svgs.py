#!/usr/bin/env python3
"""
Generates assets/benchmark-console.svg and assets/benchmark-chart.svg directly from
benchmarks/results.json so every displayed command, latency, and metric is verbatim
from measured benchmark outputs and stays 100% deterministic.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = ROOT / "benchmarks" / "results.json"
DEFAULT_CONSOLE_SVG = ROOT / "assets" / "benchmark-console.svg"
DEFAULT_CHART_SVG = ROOT / "assets" / "benchmark-chart.svg"
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def round_half_up(value: float, digits: int = 1) -> str:
    fmt = "1." + ("0" * digits) if digits > 0 else "1"
    return str(Decimal(str(value)).quantize(Decimal(fmt), rounding=ROUND_HALF_UP))


def fmt_ms(ms: float) -> str:
    if ms < 10.0:
        return f"{round_half_up(ms, 1)} ms"
    if ms < 100.0:
        return f"{round_half_up(ms, 1)} ms"
    return f"{round_half_up(ms, 0)} ms"


def truncate_line(s: str, max_chars: int = 68, word_boundary: bool = False) -> str:
    s = ANSI_RE.sub("", s)
    s = "".join(ch for ch in s if ch >= " " or ch == "\t")
    s = s.replace("\t", "  ")
    if len(s) <= max_chars:
        return s
    cutoff = max_chars - 3
    if word_boundary:
        trimmed = s[:cutoff]
        last_space = trimmed.rfind(" ")
        if last_space >= cutoff // 2:
            return trimmed[:last_space].rstrip() + "..."
    return s[:cutoff] + "..."


def compute_vram_label(key: str, tdata: dict[str, Any]) -> str:
    if key in ("smgrep-gpu", "smgrep-rerank"):
        idx = tdata.get("index", {})
        idle = idx.get("vram_idle_mb")
        peak = idx.get("vram_peak_query_mb") or idx.get("vram_peak_index_mb")
        if isinstance(idle, int) and isinstance(peak, int) and peak > idle:
            return f"+{peak - idle} MiB VRAM"
    if key in ("rg", "smgrep-regex"):
        return "0 index / CPU"
    if tdata.get("deployment") == "cloud":
        return "Cloud API"
    return "CPU RAM only"


def render_console_svg(data: dict[str, Any], out_path: Path, sample_id: str = "q22") -> None:
    results: dict[str, Any] = data.get("results", {})
    queries_meta = data.get("benchmark", {})
    commit = str(queries_meta.get("commit", ""))[:7]

    card_specs = [
        ("rg", "ripgrep (-F)", "LOCAL", "#22C55E"),
        ("ck-hybrid", "ck --hybrid (CPU)", "LOCAL", "#22C55E"),
        ("mgrep-1shot", "mgrep (Cloud API)", "CLOUD", "#60A5FA"),
        ("smgrep-gpu", "smgrep 1-shot (GPU)", "LOCAL GPU", "#10B981"),
    ]

    active_cards = []
    for key, title, badge, badge_color in card_specs:
        if key in results:
            active_cards.append((key, results[key], title, badge, badge_color))

    if not active_cards:
        raise RuntimeError("No matching tool results found for benchmark-console.svg")

    sample_query = ""
    first_tool = active_cards[0][1]
    for rec in first_tool.get("per_query", []):
        if rec.get("id") == sample_id:
            sample_query = rec.get("query", "")
            break

    w = 1020
    card_w = 488
    card_h = 220
    gap_x = 18
    gap_y = 18
    pad_x = 13
    header_h = 56
    footer_h = 30
    rows = (len(active_cards) + 1) // 2
    h = header_h + rows * card_h + (rows - 1) * gap_y + footer_h

    lines: list[str] = [
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Console speed and output comparison across ripgrep, ck, mgrep, and SMGrep on openai/whisper">',
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="14" fill="#0D0E12" stroke="#27272A" stroke-width="1.5"/>',
        f'  <text x="20" y="27" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="14" font-weight="700" fill="#F4F4F5">Same Cross-Language Query on <tspan fill="#60A5FA">openai/whisper@{html.escape(commit)}</tspan> (PT -&gt; English Python · EmbeddingGemma 2 GPU)</text>',
        f'  <text x="20" y="46" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="12" fill="#A1A1AA">Query [{html.escape(sample_id)}]: &quot;{html.escape(truncate_line(sample_query, 90, word_boundary=True))}&quot;</text>',
    ]

    for idx, (key, tdata, title, badge, badge_color) in enumerate(active_cards):
        col = idx % 2
        row = idx // 2
        cx = pad_x + col * (card_w + gap_x)
        cy = header_h + row * (card_h + gap_y)
        sample = tdata.get("samples", {}).get(sample_id, {})
        cmd_str = truncate_line(sample.get("command", f"{key} ..."), 70, word_boundary=True)
        p50_ms = float(tdata.get("latency_ms", {}).get("p50", 0.0))
        q_ms = float(sample.get("plain_latency_ms", sample.get("latency_ms", p50_ms)))
        r5_sem = float(tdata.get("metrics", {}).get("semantic_only", {}).get("r_at_5", 0.0))
        mrr_all = float(tdata.get("metrics", {}).get("all", {}).get("mrr_at_5", 0.0))
        stdout_raw = sample.get("stdout", "").splitlines()

        is_hero = key == "smgrep-gpu"
        card_stroke = "#10B981" if is_hero else "#27272A"
        card_stroke_op = "0.55" if is_hero else "1"
        lines.append(
            f'  <rect x="{cx}" y="{cy}" width="{card_w}" height="{card_h}" rx="10" fill="#13151C" stroke="{card_stroke}" stroke-opacity="{card_stroke_op}" stroke-width="1"/>'
        )
        lines.append(f'  <circle cx="{cx + 18}" cy="{cy + 18}" r="4.5" fill="#FF5F56"/>')
        lines.append(f'  <circle cx="{cx + 32}" cy="{cy + 18}" r="4.5" fill="#FFBD2E"/>')
        lines.append(f'  <circle cx="{cx + 46}" cy="{cy + 18}" r="4.5" fill="#27C93F"/>')
        lines.append(
            f'  <text x="{cx + 60}" y="{cy + 22}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="12" font-weight="600" fill="#E4E4E7">{html.escape(title)}</text>'
        )

        pill_txt = f"{badge} | p50 {fmt_ms(p50_ms)}"
        pill_w = max(124, len(pill_txt) * 6.5 + 16)
        px = cx + card_w - pill_w - 10
        lines.append(
            f'  <rect x="{px:.1f}" y="{cy + 8}" width="{pill_w:.1f}" height="20" rx="5" fill="#18181B" stroke="{badge_color}" stroke-width="0.9"/>'
        )
        lines.append(
            f'  <text x="{px + pill_w / 2:.1f}" y="{cy + 21.5}" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="10.5" font-weight="600" fill="{badge_color}">{html.escape(pill_txt)}</text>'
        )

        lines.append(
            f'  <text x="{cx + 14}" y="{cy + 47}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="10.2"><tspan fill="#22C55E" font-weight="700">$</tspan><tspan fill="#F4F4F5" dx="6">{html.escape(cmd_str)}</tspan></text>'
        )
        lines.append(
            f'  <line x1="{cx + 12}" y1="{cy + 56}" x2="{cx + card_w - 12}" y2="{cy + 56}" stroke="#27272A" stroke-width="1"/>'
        )

        if not stdout_raw:
            lines.append(
                f'  <text x="{cx + 14}" y="{cy + 78}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="11.2" fill="#71717A">(0 matches — literal string not present in codebase)</text>'
            )
        else:
            max_out_lines = 7
            for li, raw_line in enumerate(stdout_raw[:max_out_lines]):
                ly = cy + 76 + li * 17.0
                txt = truncate_line(raw_line, 70)
                color = "#E4E4E7"
                if txt.startswith("./") or txt.startswith("whisper/"):
                    color = "#60A5FA"
                elif txt.strip() == "..." or ("(" in txt and "% match)" in txt):
                    color = "#A1A1AA"
                lines.append(
                    f'  <text x="{cx + 14}" y="{ly:.1f}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="10.8" fill="{color}" xml:space="preserve">{html.escape(txt)}</text>'
                )

        fy = cy + card_h - 12
        lines.append(
            f'  <text x="{cx + 14}" y="{fy}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="10.3" fill="#71717A">This call: <tspan fill="#E4E4E7">{fmt_ms(q_ms)}</tspan>  |  Sem R@5: <tspan fill="{badge_color}">{round_half_up(r5_sem, 1)}%</tspan>  |  MRR: <tspan fill="#E4E4E7">{round_half_up(mrr_all, 3)}</tspan></text>'
        )

    gpu_idx = results.get("smgrep-gpu", {}).get("index", {})
    gpu_idx_s = round_half_up(float(gpu_idx.get("index_sec", 0.0)), 1)
    gpu_chunks = gpu_idx.get("total_chunks", 155)
    footer_y = h - 10
    lines.append(
        f'  <text x="20" y="{footer_y}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11" fill="#71717A">Verbatim stdout from benchmarks/results.json (104 queries). GPU: EmbeddingGemma 2 (768d, {gpu_idx_s}s idx, {gpu_chunks} chunks; *.tiktoken skipped). Cloud requires auth.</text>'
    )
    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_chart_svg(data: dict[str, Any], out_path: Path) -> None:
    results: dict[str, Any] = data.get("results", {})
    meta = data.get("benchmark", {})
    hw = meta.get("hardware", {})
    commit = str(meta.get("commit", ""))[:7]
    gpu_name = hw.get("gpu_name", "GPU")

    # Hero chart rows (legacy --rerank kept in docs/BENCHMARK.md full table)
    order = [
        ("rg", "rg -F (exact only)", "local", "#71717A"),
        ("smgrep-regex", "smgrep -r -F (exact only)", "local", "#A1A1AA"),
        ("smgrep-lex", "smgrep --lex (BM25)", "local", "#38BDF8"),
        ("smgrep-cpu", "smgrep 1-shot (CPU)", "local", "#3B82F6"),
        ("smgrep-gpu", "smgrep 1-shot (GPU · 768d)", "local", "#10B981"),
        ("ck-hybrid", "ck --hybrid (CPU)", "local", "#FB923C"),
        ("mgrep-1shot", "mgrep (Cloud API)", "cloud", "#60A5FA"),
    ]
    rows_data = []
    for key, label, dep, color in order:
        if key in results:
            rows_data.append((key, label, dep, color, results[key]))

    w = 1020
    header_h = 64
    row_h = 36
    footer_h = 50
    body_h = len(rows_data) * row_h + 44
    h = header_h + body_h + footer_h

    left_label_x = 20
    left_bar_x = 220
    left_bar_max_w = 160

    right_bar_x = 456
    right_bar_max_w = 178

    mrr_x = 890
    res_x = 1000

    max_p50 = max((t["latency_ms"]["p50"] for _, _, _, _, t in rows_data), default=100.0)
    max_lat_sqrt = (max_p50 ** 0.5) or 1.0

    lines: list[str] = [
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Speed, Semantic Recall@5, MRR@5, and Footprint benchmark comparison across local and cloud tools on openai/whisper">',
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="14" fill="#0D0E12" stroke="#27272A" stroke-width="1.5"/>',
        f'  <text x="20" y="28" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="15" font-weight="700" fill="#F4F4F5">Benchmark Summary: <tspan fill="#10B981">100% Local</tspan> vs. <tspan fill="#60A5FA">Cloud</tspan> on openai/whisper@{html.escape(commit)} (104 queries)</text>',
        f'  <text x="20" y="48" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11.5" fill="#A1A1AA">Hardware: {html.escape(str(gpu_name))} | 80 natural-language queries (40 EN + 40 PT) + 24 exact symbol queries</text>',
        f'  <text x="{left_bar_x}" y="{header_h + 18}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11.5" font-weight="700" fill="#E4E4E7">Query p50 (ms, lower is faster)</text>',
        f'  <text x="{right_bar_x}" y="{header_h + 18}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11.5" font-weight="700" fill="#E4E4E7">Semantic R@5 — 80 PT+EN (%)</text>',
        f'  <text x="{mrr_x}" y="{header_h + 18}" text-anchor="end" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11.5" font-weight="700" fill="#E4E4E7">MRR@5</text>',
        f'  <text x="{res_x}" y="{header_h + 18}" text-anchor="end" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11.5" font-weight="700" fill="#E4E4E7">Footprint</text>',
        f'  <line x1="20" y1="{header_h + 26}" x2="{w - 20}" y2="{header_h + 26}" stroke="#27272A" stroke-width="1"/>',
    ]

    first_cloud_drawn = False
    y0 = header_h + 45
    for idx, (key, label, dep, color, tdata) in enumerate(rows_data):
        ry = y0 + idx * row_h
        if dep == "cloud" and not first_cloud_drawn:
            first_cloud_drawn = True
            sep_y = ry - 14
            lines.append(
                f'  <line x1="20" y1="{sep_y}" x2="{w - 20}" y2="{sep_y}" stroke="#3F3F46" stroke-dasharray="4 4" stroke-width="1"/>'
            )

        is_hero = key == "smgrep-gpu"
        if is_hero:
            lines.append(
                f'  <rect x="12" y="{ry - 14}" width="{w - 24}" height="29" rx="6" fill="#10B981" fill-opacity="0.10" stroke="#10B981" stroke-opacity="0.45" stroke-width="1"/>'
            )

        p50 = float(tdata["latency_ms"]["p50"])
        sem_r5 = float(tdata["metrics"]["semantic_only"]["r_at_5"])
        pt_r5 = float(tdata["metrics"]["semantic_pt"]["r_at_5"])
        en_r5 = float(tdata["metrics"]["semantic_en"]["r_at_5"])
        exact_r5 = float(tdata["metrics"]["D_exact"]["r_at_5"])
        mrr_all = float(tdata["metrics"]["all"]["mrr_at_5"])
        footprint = compute_vram_label(key, tdata)

        lat_w = max(4.0, ((p50 ** 0.5) / max_lat_sqrt) * left_bar_max_w)
        rec_w = max(2.0, (sem_r5 / 100.0) * right_bar_max_w)

        lbl_color = "#6EE7B7" if is_hero else "#E4E4E7"
        lbl_weight = ' font-weight="700"' if is_hero else ""
        lines.append(
            f'  <text x="{left_label_x}" y="{ry + 5}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="11.2"{lbl_weight} fill="{lbl_color}">{html.escape(label)}</text>'
        )
        lines.append(
            f'  <rect x="{left_bar_x}" y="{ry - 7}" width="{left_bar_max_w}" height="15" rx="3" fill="#18181B"/>'
        )
        lines.append(
            f'  <rect x="{left_bar_x}" y="{ry - 7}" width="{lat_w:.1f}" height="15" rx="3" fill="{color}"/>'
        )
        lines.append(
            f'  <text x="{left_bar_x + left_bar_max_w + 8}" y="{ry + 4.5}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="10.8" fill="{lbl_color}">{fmt_ms(p50)}</text>'
        )

        lines.append(
            f'  <rect x="{right_bar_x}" y="{ry - 7}" width="{right_bar_max_w}" height="15" rx="3" fill="#18181B"/>'
        )
        lines.append(
            f'  <rect x="{right_bar_x}" y="{ry - 7}" width="{rec_w:.1f}" height="15" rx="3" fill="{color}"/>'
        )
        if key in ("rg", "smgrep-regex"):
            rec_label = f"{round_half_up(sem_r5, 1)}% sem ({round_half_up(exact_r5, 0)}% exact)"
        else:
            rec_label = f"{round_half_up(sem_r5, 1)}% (EN {round_half_up(en_r5, 0)}% / PT {round_half_up(pt_r5, 0)}%)"
        lines.append(
            f'  <text x="{right_bar_x + right_bar_max_w + 8}" y="{ry + 4.5}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="10.3" fill="{lbl_color}">{html.escape(rec_label)}</text>'
        )
        lines.append(
            f'  <text x="{mrr_x}" y="{ry + 4.5}" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="10.8"{lbl_weight} fill="{lbl_color}">{round_half_up(mrr_all, 3)}</text>'
        )
        fp_color = "#6EE7B7" if is_hero else "#A1A1AA"
        lines.append(
            f'  <text x="{res_x}" y="{ry + 4.5}" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="10.3" fill="{fp_color}">{html.escape(footprint)}</text>'
        )

    idx_bits = []
    for k, short in [
        ("smgrep-gpu", "smgrep GPU"),
        ("smgrep-cpu", "smgrep CPU"),
        ("ck-hybrid", "ck"),
        ("mgrep-1shot", "mgrep cloud"),
    ]:
        if k in results:
            sec = results[k].get("index", {}).get("index_sec")
            if sec is not None:
                idx_bits.append(f"{short}: {round_half_up(float(sec), 1)}s")
    footer_1 = "Full Index / Sync Time -> " + "  |  ".join(idx_bits)
    lines.append(
        f'  <line x1="20" y1="{h - 42}" x2="{w - 20}" y2="{h - 42}" stroke="#27272A" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="20" y="{h - 24}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="11" fill="#A1A1AA">{html.escape(footer_1)}</text>'
    )
    lines.append(
        f'  <text x="20" y="{h - 9}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="10.5" fill="#71717A">Latency bars use sqrt scale. Dashed line separates local tools from cloud APIs. Default smgrep noise guard skips *.tiktoken (155 vs. 1,981 raw chunks). Legacy --rerank is in docs/BENCHMARK.md.</text>'
    )
    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--console-out", type=Path, default=DEFAULT_CONSOLE_SVG)
    parser.add_argument("--chart-out", type=Path, default=DEFAULT_CHART_SVG)
    parser.add_argument("--sample-id", type=str, default="q22")
    args = parser.parse_args()

    data = json.loads(args.results.read_text(encoding="utf-8"))
    render_console_svg(data, args.console_out, sample_id=args.sample_id)
    render_chart_svg(data, args.chart_out)
    print(f"Rendered SVGs -> {args.console_out}, {args.chart_out}")


if __name__ == "__main__":
    main()
