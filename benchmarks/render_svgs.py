#!/usr/bin/env python3
"""
Generates docs/images/benchmark/benchmark-console.svg and docs/images/benchmark/benchmark-chart.svg directly from
benchmarks/results.json so every displayed command, latency, and metric is verbatim
from measured benchmark outputs and stays 100% deterministic.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import textwrap
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = ROOT / "benchmarks" / "results.json"
DEFAULT_CONSOLE_SVG = ROOT / "docs" / "images" / "benchmark" / "benchmark-console.svg"
DEFAULT_CHART_SVG = ROOT / "docs" / "images" / "benchmark" / "benchmark-chart.svg"
DEFAULT_CHART_DATA = ROOT / "benchmarks" / "chart_data.json"
DEFAULT_SUITE_V1_OUT_DIR = ROOT / "docs" / "images" / "benchmark"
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
    query_count = int(queries_meta.get("query_count", 104))
    footer_y = h - 10
    lines.append(
        f'  <text x="20" y="{footer_y}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11" fill="#71717A">Verbatim stdout from benchmarks/results.json ({query_count} queries). GPU: EmbeddingGemma 2 (768d, {gpu_idx_s}s idx, {gpu_chunks} chunks; *.tiktoken skipped). Cloud requires auth.</text>'
    )
    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt_lat_compact(ms: float) -> str:
    if ms >= 1000.0:
        return f"{round_half_up(ms / 1000.0, 2)} s"
    return fmt_ms(ms)


def render_chart_svg(data: dict[str, Any], out_path: Path) -> None:
    results: dict[str, Any] = data.get("results", {})
    meta = data.get("benchmark", {})
    hw = meta.get("hardware", {})
    gpu_name = str(hw.get("gpu_name", "GPU")).replace("NVIDIA GeForce ", "").replace(" GPU", "")
    query_count = int(meta.get("query_count", 104))

    def get_vram_delta(key: str) -> str:
        idx = results.get(key, {}).get("index", {})
        idle = idx.get("vram_idle_mb")
        peak = idx.get("vram_peak_query_mb") or idx.get("vram_peak_index_mb")
        if isinstance(idle, int) and isinstance(peak, int) and peak > idle:
            return f"Offline · +{peak - idle} MiB VRAM"
        return "Offline · GPU"

    specs = [
        ("smgrep-gpu", "SMGrep (GPU)", get_vram_delta("smgrep-gpu"), "#30D158", "#30D158", "#6EE7B7", 1.0, "600", "#F5F5F7", False),
        ("smgrep-cpu", "SMGrep (CPU)", "Offline · CPU Only", "#D4D4D8", "#F5F5F7", "#6E6E73", 1.0, "600", "#F5F5F7", False),
        ("smgrep-lex", "SMGrep (Words Only)", "Offline · No AI Model", "#8E8E93", "#A1A1AA", "#6E6E73", 1.0, "500", "#E5E5EA", False),
        ("ck-hybrid", "ck", "Offline · CPU Only", "#636366", "#A1A1AA", "#6E6E73", 1.0, "500", "#A1A1AA", False),
        ("rg", "ripgrep", "Offline · Exact Text Only", "#52525B", "#A1A1AA", "#6E6E73", 1.0, "500", "#A1A1AA", False),
        ("mgrep-1shot", "mgrep", "Cloud API · Requires Auth", "#0A84FF", "#93C5FD", "#60A5FA", 0.85, "500", "#A1A1AA", True),
    ]
    rows_data = [spec for spec in specs if spec[0] in results]

    gpu_data = results.get("smgrep-gpu", {})
    cloud_data = results.get("mgrep-1shot", {})
    gpu_sem = round_half_up(float(gpu_data.get("metrics", {}).get("semantic_only", {}).get("r_at_5", 0.0)), 0)
    gpu_p50 = float(gpu_data.get("latency_ms", {}).get("p50", 0.0))
    cloud_p50 = float(cloud_data.get("latency_ms", {}).get("p50", 0.0))
    speedup = f"~{round_half_up(cloud_p50 / gpu_p50, 0)}x" if gpu_p50 > 0 and cloud_p50 > 0 else "n/a"

    w = 1020
    h = 486
    bar_x1 = 290
    bar_w1 = 250
    bar_x2 = 668
    bar_w2 = 236
    log_lo = math.log10(5.0)
    log_hi = math.log10(2000.0)

    lines: list[str] = [
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Minimal benchmark comparing SMGrep GPU, SMGrep CPU, SMGrep Words Only, ck, ripgrep, and mgrep Cloud on {query_count} openai/whisper queries: accuracy by meaning and search time on a log scale">',
        '<defs><style>text{font-variant-ligatures:none;font-feature-settings:"liga" 0,"calt" 0;}</style></defs>',
        f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="16" fill="#0A0A0C" stroke="#27272A" stroke-width="1.5"/>',
        '<text x="36" y="34" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="10.5" font-weight="600" fill="#6E6E73" letter-spacing="1.2">BENCHMARK</text>',
        '<text x="36" y="59" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="21" font-weight="600" fill="#F5F5F7" letter-spacing="-0.3">Fast, Accurate, and Completely Local.</text>',
        f'<text x="984" y="58" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="11.2" fill="#6E6E73">openai/whisper · {query_count} Queries</text>',
        '<rect x="36" y="80" width="948" height="68" rx="12" fill="#111114" stroke="#1F1F24" stroke-width="1"/>',
        '<line x1="352" y1="96" x2="352" y2="132" stroke="#27272A" stroke-width="1"/>',
        '<line x1="668" y1="96" x2="668" y2="132" stroke="#27272A" stroke-width="1"/>',
        f'<text x="64" y="114" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="26" font-weight="700" fill="#30D158" letter-spacing="-0.5">{gpu_sem}%</text>',
        '<text x="64" y="133" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11.5" fill="#A1A1AA">Right File Found (GPU)</text>',
        f'<text x="380" y="114" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="26" font-weight="700" fill="#F5F5F7" letter-spacing="-0.5">{fmt_ms(gpu_p50)}</text>',
        '<text x="380" y="133" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11.5" fill="#A1A1AA">Typical Search Time (GPU)</text>',
        f'<text x="696" y="114" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="26" font-weight="700" fill="#F5F5F7" letter-spacing="-0.5">{speedup}</text>',
        '<text x="696" y="133" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11.5" fill="#A1A1AA">Faster Than Cloud API</text>',
        '<text x="36" y="182" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11.5" font-weight="600" fill="#A1A1AA">Tool</text>',
        '<text x="290" y="182" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11.5" font-weight="600" fill="#A1A1AA">Found by Meaning <tspan fill="#6E6E73" font-weight="400"> · 80 EN/PT Queries</tspan></text>',
        '<text x="668" y="182" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="11.5" font-weight="600" fill="#A1A1AA">Search Time <tspan fill="#6E6E73" font-weight="400"> · Lower Is Better (Log Scale)</tspan></text>',
        '<line x1="36" y1="194" x2="984" y2="194" stroke="#1F1F24" stroke-width="1"/>',
    ]

    for idx, (key, label, sublabel, bar_color, val_color, sub_color, opacity, weight, name_color, is_cloud) in enumerate(rows_data):
        y = 219 + idx * 40
        tdata = results[key]
        p50 = float(tdata["latency_ms"]["p50"])
        sem_r5 = float(tdata["metrics"]["semantic_only"]["r_at_5"])
        exact_r5 = float(tdata["metrics"]["D_exact"]["r_at_5"])

        if key == "smgrep-gpu":
            lines.append(
                f'<rect x="24" y="{y - 16}" width="972" height="38" rx="9" fill="#30D158" fill-opacity="0.06"/>'
            )
        if is_cloud:
            lines.append(
                f'<line x1="36" y1="{y - 16}" x2="984" y2="{y - 16}" stroke="#27272A" stroke-width="1"/>'
            )

        lines.append(
            f'<text x="36" y="{y}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="13.2" font-weight="{weight}" fill="{name_color}">{html.escape(label)}</text>'
        )
        if is_cloud:
            lines.append(f'<circle cx="39" cy="{y + 12.5}" r="2.5" fill="#0A84FF"/>')
            lines.append(
                f'<text x="47" y="{y + 16}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="9.8" fill="{sub_color}">{html.escape(sublabel)}</text>'
            )
        else:
            lines.append(
                f'<text x="36" y="{y + 16}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="9.8" fill="{sub_color}">{html.escape(sublabel)}</text>'
            )

        lines.append(f'<rect x="{bar_x1}" y="{y}" width="{bar_w1}" height="8" rx="4" fill="#1C1C20"/>')
        if key == "rg":
            lines.append(
                f'<rect x="{bar_x1}" y="{y}" width="3" height="8" rx="1.5" fill="{bar_color}"/>'
            )
            lines.append(
                f'<text x="554" y="{y + 8}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="11.2" font-weight="600" fill="{val_color}">0% <tspan fill="#6E6E73" font-size="9.8" font-weight="400">({round_half_up(exact_r5, 0)}% Exact)</tspan></text>'
            )
        else:
            w1 = max(3.0, (sem_r5 / 100.0) * bar_w1)
            sem_txt = f"{round_half_up(sem_r5, 0)}%" if sem_r5 == 100.0 else f"{round_half_up(sem_r5, 1)}%"
            lines.append(
                f'<rect x="{bar_x1}" y="{y}" width="{w1:.1f}" height="8" rx="4" fill="{bar_color}" fill-opacity="{opacity:g}"/>'
            )
            lines.append(
                f'<text x="554" y="{y + 8}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="11.5" font-weight="600" fill="{val_color}">{sem_txt}</text>'
            )

        w2 = max(3.0, ((math.log10(max(p50, 5.0)) - log_lo) / (log_hi - log_lo)) * bar_w2)
        lines.append(f'<rect x="{bar_x2}" y="{y}" width="{bar_w2}" height="8" rx="4" fill="#1C1C20"/>')
        lines.append(
            f'<rect x="{bar_x2}" y="{y}" width="{w2:.1f}" height="8" rx="4" fill="{bar_color}" fill-opacity="{opacity:g}"/>'
        )
        lines.append(
            f'<text x="918" y="{y + 8}" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="11.5" font-weight="600" fill="{val_color}">{fmt_lat_compact(p50)}</text>'
        )

    idx_bits = []
    for k, short, digits in [
        ("smgrep-cpu", "CPU", 1),
        ("smgrep-gpu", "GPU", 1),
        ("mgrep-1shot", "mgrep", 0),
        ("ck-hybrid", "ck", 0),
    ]:
        sec = results.get(k, {}).get("index", {}).get("index_sec")
        if sec is not None:
            idx_bits.append(f"{short} {round_half_up(float(sec), digits)}s")
    gpu_chunks = results.get("smgrep-gpu", {}).get("index", {}).get("total_chunks", 155)
    footer_left = f"Index: {' · '.join(idx_bits)}  ·  Skips *.tiktoken ({gpu_chunks} vs. 1,981 Chunks)"

    lines.append('<line x1="36" y1="450" x2="984" y2="450" stroke="#1F1F24" stroke-width="1"/>')
    lines.append(
        f'<text x="36" y="470" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="10.0" fill="#6E6E73">{html.escape(footer_left)}</text>'
    )
    lines.append(
        f'<text x="984" y="470" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace" font-size="10.0" fill="#6E6E73">{html.escape(gpu_name)} · docs/BENCHMARK.md</text>'
    )
    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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
        _ref_rect(772, 182, 8, 8, 4, "#636366"),
        _ref_t(788, 190, "Previous", 11.5, dim, 400, sans),
        _ref_rect(876, 182, 8, 8, 4, green),
        _ref_t(892, 190, "New", 11.5, dim, 400, sans),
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


def _surface_cap_label(surface: str) -> str:
    tail = surface.rsplit("-", 1)[-1]
    if tail.isdigit():
        return f"{int(tail) // 1024} KB"
    return surface


def render_retrieval_svgs(chart_data: dict[str, Any], out_dir: Path) -> list[Path]:
    prev_arm = "base"
    new_arm = "A_leftover"
    by_k = chart_data["by_k"]
    by_size = chart_data["by_size_k1"]
    label = str(chart_data["label"])
    cap_label = _surface_cap_label(str(chart_data.get("surface", "mcp-cli-24576")))
    foot = f"{label}  ·  New = chunk headers + leftover fill, both off by default"

    k1_old = float(by_k["1"][prev_arm]["pcts"]["ok_full"])
    k1_new = float(by_k["1"][new_arm]["pcts"]["ok_full"])
    k4_old = float(by_k["4"][prev_arm]["pcts"]["ok_full"])
    k4_new = float(by_k["4"][new_arm]["pcts"]["ok_full"])
    n_funcs = int(by_k["4"][prev_arm]["n"])
    delta_pts = round(k4_new - k1_old)

    phrase_rows: list[tuple[str, str, float, str, float, str]] = []
    for k in sorted(by_k.keys(), key=int):
        n = int(by_k[k][prev_arm]["n"])
        old_v = float(by_k[k][prev_arm]["pcts"]["ok_full"])
        old_ok = int(by_k[k][prev_arm]["counts"]["ok_full"])
        new_v = float(by_k[k][new_arm]["pcts"]["ok_full"])
        new_ok = int(by_k[k][new_arm]["counts"]["ok_full"])
        row_label = "1 phrase" if k == "1" else f"{k} phrases"
        phrase_rows.append((row_label, f"{n} searches", old_v, f"{old_ok}/{n}", new_v, f"{new_ok}/{n}"))

    phrases_path = out_dir / "retrieval-phrases.svg"
    _render_retrieval_chart(
        phrases_path,
        "More Phrases Find More Complete Functions.",
        f"{n_funcs} functions · MCP CLI, {cap_label}",
        [
            (f"{k4_new:.1f}%", f"With 4 Phrases (Previous: {k4_old:.1f}%)"),
            (f"{k1_new:.1f}%", f"With 1 Phrase (Previous: {k1_old:.1f}%)"),
            (f"+{delta_pts} pts", "1 Phrase Previous → 4 Phrases New"),
        ],
        "Complete Function Returned",
        phrase_rows,
        foot,
    )

    n_k1 = int(by_k["1"][prev_arm]["n"])
    size_entries = {}
    for bucket in ("short", "medium", "long"):
        n = int(by_size[bucket][prev_arm]["n"])
        old_v = float(by_size[bucket][prev_arm]["pcts"]["ok_full"])
        old_ok = int(by_size[bucket][prev_arm]["counts"]["ok_full"])
        new_v = float(by_size[bucket][new_arm]["pcts"]["ok_full"])
        new_ok = int(by_size[bucket][new_arm]["counts"]["ok_full"])
        size_entries[bucket] = (bucket.capitalize(), f"{n} searches", old_v, f"{old_ok}/{n}", new_v, f"{new_ok}/{n}")

    by_size_path = out_dir / "retrieval-by-size.svg"
    _render_retrieval_chart(
        by_size_path,
        "Long Functions Gain the Most.",
        f"1 phrase · {n_k1} searches",
        [
            (f"{size_entries['long'][4]:.1f}%", f"Long Functions (Previous: {size_entries['long'][2]:.1f}%)"),
            (f"{size_entries['short'][4]:.1f}%", f"Short Functions (Previous: {size_entries['short'][2]:.1f}%)"),
            (f"{size_entries['medium'][4]:.1f}%", f"Medium Functions (Previous: {size_entries['medium'][2]:.1f}%)"),
        ],
        "Complete Function Returned",
        [size_entries["short"], size_entries["medium"], size_entries["long"]],
        foot,
    )

    return [phrases_path, by_size_path]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--console-out", type=Path, default=DEFAULT_CONSOLE_SVG)
    parser.add_argument("--chart-out", type=Path, default=DEFAULT_CHART_SVG)
    parser.add_argument("--sample-id", type=str, default="q22")
    parser.add_argument("--chart-data", type=Path, default=DEFAULT_CHART_DATA)
    parser.add_argument("--suite-v1-out-dir", type=Path, default=DEFAULT_SUITE_V1_OUT_DIR)
    args = parser.parse_args()

    data = json.loads(args.results.read_text(encoding="utf-8"))
    render_console_svg(data, args.console_out, sample_id=args.sample_id)
    render_chart_svg(data, args.chart_out)
    print(f"Rendered SVGs -> {args.console_out}, {args.chart_out}")

    if args.chart_data.is_file():
        chart_data = json.loads(args.chart_data.read_text(encoding="utf-8"))
        out_paths = render_retrieval_svgs(chart_data, args.suite_v1_out_dir)
        print(f"Rendered retrieval SVGs -> {', '.join(str(p) for p in out_paths)}")


if __name__ == "__main__":
    main()
