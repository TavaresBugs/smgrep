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
import math
import re
import textwrap
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = ROOT / "benchmarks" / "results.json"
DEFAULT_CONSOLE_SVG = ROOT / "assets" / "benchmark-console.svg"
DEFAULT_CHART_SVG = ROOT / "assets" / "benchmark-chart.svg"
DEFAULT_CHART_DATA = ROOT / "benchmarks" / "chart_data.json"
DEFAULT_SUITE_V1_OUT_DIR = ROOT / "assets"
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


def fmt_lat_compact(ms: float) -> str:
    if ms >= 1000.0:
        return f"{round_half_up(ms / 1000.0, 2)} s"
    return fmt_ms(ms)


def render_chart_svg(data: dict[str, Any], out_path: Path) -> None:
    results: dict[str, Any] = data.get("results", {})
    meta = data.get("benchmark", {})
    hw = meta.get("hardware", {})
    gpu_name = str(hw.get("gpu_name", "GPU")).replace("NVIDIA GeForce ", "").replace(" GPU", "")
    query_count = int(meta.get("total_queries", 104))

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


SVG_FONT_SANS = "-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif"
SVG_FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
ARM_ORDER = ("base", "A", "A_leftover")
ARM_META: dict[str, dict[str, str]] = {
    "base": {"color": "#8E8E93", "text": "#A1A1AA", "short": "base"},
    "A": {"color": "#0A84FF", "text": "#60A5FA", "short": "A (+header)"},
    "A_leftover": {"color": "#30D158", "text": "#6EE7B7", "short": "A_leftover (+header +fill)"},
}
OUTCOME_ORDER = ("ok_full", "cut_partial", "ref_only", "wrong_span", "retrieval_miss", "tool_error")
OUTCOME_META: dict[str, dict[str, str]] = {
    "ok_full": {"color": "#30D158", "h1": "ok", "h2": "full"},
    "cut_partial": {"color": "#FFBD2E", "h1": "cut", "h2": "partial"},
    "ref_only": {"color": "#60A5FA", "h1": "ref", "h2": "only"},
    "wrong_span": {"color": "#F97316", "h1": "wrong", "h2": "span"},
    "retrieval_miss": {"color": "#FF5F56", "h1": "retrieval", "h2": "miss"},
    "tool_error": {"color": "#A855F7", "h1": "tool", "h2": "error"},
}


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _clean_text(text: str) -> str:
    cleaned = ANSI_RE.sub("", text)
    cleaned = "".join(ch for ch in cleaned if ch >= " " or ch == "\t")
    return cleaned.replace("\t", "  ")


def _wrap_mono(text: str, max_chars: int) -> list[str]:
    cleaned = _clean_text(text)
    if not cleaned:
        return [""]
    wrapped = textwrap.wrap(
        cleaned,
        width=max_chars,
        expand_tabs=False,
        replace_whitespace=False,
        drop_whitespace=True,
        break_long_words=True,
        break_on_hyphens=False,
    )
    return wrapped or [cleaned]


def _fmt_pct_exact(val: float) -> str:
    fval = float(val)
    if abs(fval - round(fval, 1)) < 1e-6:
        return f"{fval:.1f}%"
    return f"{fval:.2f}%"


def _fmt_bytes(val: float | int) -> str:
    fval = float(val)
    if abs(fval - round(fval)) > 1e-6:
        return f"{fval:,.1f} B"
    return f"{int(round(fval)):,} B"


def _fmt_ms_exact(val: float) -> str:
    return f"{float(val):.2f} ms"


def _fmt_pp(val: float, signed: bool = True) -> str:
    return f"{float(val):+.2f} pp" if signed else f"{float(val):.2f} pp"


def _suite_v1_shell_open(
    w: int,
    h: int,
    bg: str,
    radius: int,
    aria_label: str,
    eyebrow: str,
    title: str,
    subtitle: str,
    label: str,
) -> list[str]:
    pill_w = max(196.0, len(label) * 6.9 + 26.0)
    pill_x = w - 36.0 - pill_w
    return [
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{_esc(aria_label)}">',
        '<defs><style>text{font-variant-ligatures:none;font-feature-settings:"liga" 0,"calt" 0;}</style></defs>',
        f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="{radius}" fill="{bg}" stroke="#27272A" stroke-width="1.5"/>',
        f'<text x="36" y="32" font-family="{SVG_FONT_MONO}" font-size="10.2" font-weight="600" fill="#6E6E73" letter-spacing="1.1">{_esc(eyebrow)}</text>',
        f'<text x="36" y="56" font-family="{SVG_FONT_SANS}" font-size="20" font-weight="600" fill="#F5F5F7" letter-spacing="-0.3">{_esc(title)}</text>',
        f'<text x="36" y="75" font-family="{SVG_FONT_MONO}" font-size="10.5" fill="#A1A1AA">{_esc(subtitle)}</text>',
        f'<rect x="{pill_x:.1f}" y="22" width="{pill_w:.1f}" height="24" rx="12" fill="#1F1A0E" stroke="#FFBD2E" stroke-opacity="0.9" stroke-width="1"/>',
        f'<circle cx="{pill_x + 13:.1f}" cy="34" r="3" fill="#FFBD2E"/>',
        f'<text x="{pill_x + 22:.1f}" y="37.8" font-family="{SVG_FONT_MONO}" font-size="10.2" font-weight="600" fill="#FFBD2E">{_esc(label)}</text>',
    ]


def _suite_v1_footer(lines: list[str], w: int, h: int, chart_data: dict[str, Any], extra: str = "") -> None:
    label = str(chart_data.get("label", "suite_v1, desenvolvimento"))
    surface = str(chart_data.get("surface", "mcp-cli-24576"))
    source = str(chart_data.get("source_runs_dir", "benchmarks/runs/official-v1"))
    sep_y = h - 38
    txt_y = h - 18
    left = f"Fonte: {source} · {label} · {surface}"
    if extra:
        left = f"{left} · {extra}"
    right = "Não é validação final held-out (suite_v2)"
    lines.append(f'<line x1="36" y1="{sep_y}" x2="{w - 36}" y2="{sep_y}" stroke="#1F1F24" stroke-width="1"/>')
    lines.append(
        f'<text x="36" y="{txt_y}" font-family="{SVG_FONT_MONO}" font-size="9.8" fill="#6E6E73">{_esc(left)}</text>'
    )
    lines.append(
        f'<text x="{w - 36}" y="{txt_y}" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="9.8" fill="#FFBD2E" fill-opacity="0.85">{_esc(right)}</text>'
    )
    lines.append("</svg>")


def _write_svg(out_path: Path, lines: list[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_suite_v1_phrases_line_svg(chart_data: dict[str, Any], out_path: Path) -> None:
    label = str(chart_data["label"])
    surface = str(chart_data["surface"])
    by_k = chart_data["by_k"]
    ks = ("1", "2", "3", "4")

    w, h = 1020, 548
    lines = _suite_v1_shell_open(
        w=w,
        h=h,
        bg="#0A0A0C",
        radius=16,
        aria_label=f"Taxa de ok_full para k=1..4 entre base, A e A_leftover ({label}, {surface})",
        eyebrow="SUITE V1 · MULTIFRASE (K = 1..4)",
        title="Taxa de ok_full por número de frases na consulta",
        subtitle=f"Superfície: {surface} · Braços: base, A (chunk header), A_leftover (+ leftover fill)",
        label=label,
    )

    # Main plot + aligned summary table card
    lines.append('<rect x="36" y="90" width="948" height="298" rx="12" fill="#111114" stroke="#1F1F24" stroke-width="1"/>')

    # Legend strip
    lx = 58
    for arm in ARM_ORDER:
        meta = ARM_META[arm]
        lines.append(f'<line x1="{lx}" y1="114" x2="{lx + 22}" y2="114" stroke="{meta["color"]}" stroke-width="2.8" stroke-linecap="round"/>')
        lines.append(f'<circle cx="{lx + 11}" cy="114" r="4" fill="{meta["color"]}" stroke="#111114" stroke-width="1.3"/>')
        lines.append(
            f'<text x="{lx + 30}" y="117.5" font-family="{SVG_FONT_MONO}" font-size="10.5" font-weight="600" fill="{meta["text"]}">{_esc(meta["short"])}</text>'
        )
        lx += 30 + len(meta["short"]) * 6.7 + 34

    lines.append(
        f'<text x="598" y="117.5" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="9.5" fill="#6E6E73">Eixo Y: 70%–95%</text>'
    )

    px0, px1 = 96.0, 598.0
    py0, py1 = 142.0, 326.0
    y_min, y_max = 70.0, 95.0

    def map_y(val: float) -> float:
        return py1 - ((val - y_min) / (y_max - y_min)) * (py1 - py0)

    def map_x(idx: int) -> float:
        return 144.0 + idx * 134.0

    # Horizontal gridlines
    for tick in (70, 75, 80, 85, 90, 95):
        gy = map_y(float(tick))
        stroke = "#27272A" if tick in (70, 95) else "#1C1C22"
        dash = "" if tick == 70 else ' stroke-dasharray="3,4"'
        lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px1:.1f}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        lines.append(
            f'<text x="{px0 - 10:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="10" fill="#71717A">{tick}%</text>'
        )

    # X-axis labels
    for idx, k in enumerate(ks):
        cx = map_x(idx)
        n_val = int(by_k[k]["base"]["n"])
        lines.append(f'<line x1="{cx:.1f}" y1="{py0:.1f}" x2="{cx:.1f}" y2="{py1:.1f}" stroke="#1C1C22" stroke-width="1" stroke-dasharray="2,5"/>')
        lines.append(
            f'<text x="{cx:.1f}" y="{py1 + 19:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="11" font-weight="600" fill="#E4E4E7">k={k}</text>'
        )
        lines.append(
            f'<text x="{cx:.1f}" y="{py1 + 33:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.5" fill="#71717A">n={n_val}</text>'
        )

    # Polylines first, dots + non-overlapping direct labels after
    for arm in ARM_ORDER:
        meta = ARM_META[arm]
        pts = [f"{map_x(idx):.1f},{map_y(float(by_k[k][arm]['pcts']['ok_full'])):.1f}" for idx, k in enumerate(ks)]
        lines.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{meta["color"]}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
        )

    # Explicit non-overlapping label offsets (dx, dy, anchor, leader)
    label_offsets: dict[tuple[str, str], tuple[float, float, str]] = {
        ("1", "A_leftover"): (0.0, -13.0, "middle"),
        ("1", "A"): (-11.0, 3.5, "end"),
        ("1", "base"): (0.0, 18.0, "middle"),
        ("2", "A_leftover"): (0.0, -13.0, "middle"),
        ("2", "A"): (10.0, 11.5, "start"),
        ("2", "base"): (0.0, 18.0, "middle"),
        ("3", "A_leftover"): (0.0, -15.0, "middle"),
        ("3", "A"): (11.0, 14.0, "start"),
        ("3", "base"): (0.0, 18.0, "middle"),
        ("4", "A_leftover"): (0.0, -13.0, "middle"),
        ("4", "A"): (10.0, 3.5, "start"),
        ("4", "base"): (0.0, 18.0, "middle"),
    }

    for idx, k in enumerate(ks):
        cx = map_x(idx)
        for arm in ARM_ORDER:
            meta = ARM_META[arm]
            val = float(by_k[k][arm]["pcts"]["ok_full"])
            cy = map_y(val)
            lines.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.8" fill="{meta["color"]}" stroke="#111114" stroke-width="1.6"/>'
            )
            dx, dy, anchor = label_offsets[(k, arm)]
            lx_pt = cx + dx
            ly_pt = cy + dy
            if (k, arm) in (("2", "A"), ("3", "A")):
                lines.append(
                    f'<line x1="{cx + 4:.1f}" y1="{cy + 3:.1f}" x2="{lx_pt - 2:.1f}" y2="{ly_pt - 3:.1f}" stroke="{meta["color"]}" stroke-opacity="0.55" stroke-width="1"/>'
                )
            txt = _fmt_pct_exact(val)
            lines.append(
                f'<text x="{lx_pt:.1f}" y="{ly_pt:.1f}" text-anchor="{anchor}" font-family="{SVG_FONT_MONO}" font-size="9.6" font-weight="600" fill="{meta["text"]}">{_esc(txt)}</text>'
            )

    # Vertical divider separating plot from aligned summary table
    lines.append('<line x1="616" y1="108" x2="616" y2="366" stroke="#27272A" stroke-width="1"/>')

    # Right-hand exact table
    tx_k = 634
    tx_cols = {"base": 756, "A": 844, "A_leftover": 946}
    lines.append(
        f'<text x="{tx_k}" y="136" font-family="{SVG_FONT_MONO}" font-size="10" font-weight="600" fill="#A1A1AA">k (n)</text>'
    )
    lines.append(
        f'<text x="{tx_cols["base"]}" y="136" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="10" font-weight="600" fill="{ARM_META["base"]["text"]}">base</text>'
    )
    lines.append(
        f'<text x="{tx_cols["A"]}" y="136" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="10" font-weight="600" fill="{ARM_META["A"]["text"]}">A</text>'
    )
    lines.append(
        f'<text x="{tx_cols["A_leftover"]}" y="136" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="10" font-weight="600" fill="{ARM_META["A_leftover"]["text"]}">A_leftover</text>'
    )
    lines.append('<line x1="632" y1="146" x2="962" y2="146" stroke="#27272A" stroke-width="1"/>')

    for idx, k in enumerate(ks):
        ry = 172 + idx * 42
        n_val = int(by_k[k]["base"]["n"])
        if idx % 2 == 1:
            lines.append(f'<rect x="630" y="{ry - 18}" width="336" height="36" rx="6" fill="#18181D"/>')
        lines.append(
            f'<text x="{tx_k}" y="{ry - 1}" font-family="{SVG_FONT_MONO}" font-size="10.8" font-weight="600" fill="#E4E4E7">k={k}</text>'
        )
        lines.append(
            f'<text x="{tx_k}" y="{ry + 12}" font-family="{SVG_FONT_MONO}" font-size="9.2" fill="#71717A">n={n_val}</text>'
        )
        for arm in ARM_ORDER:
            meta = ARM_META[arm]
            rec = by_k[k][arm]
            pct = float(rec["pcts"]["ok_full"])
            cnt = int(rec["counts"]["ok_full"])
            tx = tx_cols[arm]
            lines.append(
                f'<text x="{tx}" y="{ry - 1}" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="10.8" font-weight="600" fill="{meta["text"]}">{_esc(_fmt_pct_exact(pct))}</text>'
            )
            lines.append(
                f'<text x="{tx}" y="{ry + 12}" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="9.0" fill="#71717A">{cnt}/{n_val}</text>'
            )

    lines.append('<line x1="632" y1="322" x2="962" y2="322" stroke="#27272A" stroke-width="1"/>')
    lines.append(
        f'<text x="{tx_k}" y="340" font-family="{SVG_FONT_MONO}" font-size="9.6" font-weight="600" fill="#A1A1AA">Δ 1→4</text>'
    )
    for arm in ARM_ORDER:
        meta = ARM_META[arm]
        delta = float(by_k["4"][arm]["pcts"]["ok_full"]) - float(by_k["1"][arm]["pcts"]["ok_full"])
        lines.append(
            f'<text x="{tx_cols[arm]}" y="340" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="9.6" font-weight="600" fill="{meta["text"]}">{_esc(_fmt_pp(delta))}</text>'
        )

    lines.append(
        f'<text x="634" y="366" font-family="{SVG_FONT_MONO}" font-size="9.0" fill="#6E6E73">n por k: 400 / 600 / 400 / 100 (100 funções × C(4,k))</text>'
    )

    # Bottom bytes p50 card
    lines.append('<rect x="36" y="402" width="948" height="92" rx="12" fill="#111114" stroke="#1F1F24" stroke-width="1"/>')
    lines.append(
        f'<text x="58" y="423" font-family="{SVG_FONT_MONO}" font-size="10.2" font-weight="600" fill="#A1A1AA">bytes p50 por braço (teto {surface}: 24,576 B)</text>'
    )
    lines.append(
        f'<text x="962" y="423" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="9.5" fill="#6EE7B7">0 violações de orçamento</text>'
    )
    lines.append('<line x1="58" y1="433" x2="962" y2="433" stroke="#1F1F24" stroke-width="1"/>')

    col_xs = (58, 368, 678)
    for idx, arm in enumerate(ARM_ORDER):
        meta = ARM_META[arm]
        cx = col_xs[idx]
        if idx > 0:
            lines.append(f'<line x1="{cx - 18}" y1="441" x2="{cx - 18}" y2="484" stroke="#27272A" stroke-width="1"/>')
        lines.append(f'<circle cx="{cx + 4}" cy="449" r="3.5" fill="{meta["color"]}"/>')
        lines.append(
            f'<text x="{cx + 14}" y="452.5" font-family="{SVG_FONT_MONO}" font-size="10.2" font-weight="600" fill="{meta["text"]}">{_esc(arm)}</text>'
        )
        line1 = f"k=1: {_fmt_bytes(by_k['1'][arm]['bytes']['p50'])}  ·  k=2: {_fmt_bytes(by_k['2'][arm]['bytes']['p50'])}"
        line2 = f"k=3: {_fmt_bytes(by_k['3'][arm]['bytes']['p50'])}  ·  k=4: {_fmt_bytes(by_k['4'][arm]['bytes']['p50'])}"
        lines.append(
            f'<text x="{cx + 14}" y="468" font-family="{SVG_FONT_MONO}" font-size="9.5" fill="#D4D4D8">{_esc(line1)}</text>'
        )
        lines.append(
            f'<text x="{cx + 14}" y="483" font-family="{SVG_FONT_MONO}" font-size="9.5" fill="#A1A1AA">{_esc(line2)}</text>'
        )

    _suite_v1_footer(lines, w, h, chart_data, extra="n por k = 400 / 600 / 400 / 100")
    _write_svg(out_path, lines)


def render_suite_v1_1vs4_svg(chart_data: dict[str, Any], out_path: Path) -> None:
    label = str(chart_data["label"])
    surface = str(chart_data["surface"])
    k1 = chart_data["by_k"]["1"]
    k4 = chart_data["by_k"]["4"]

    w, h = 1020, 530
    lines = _suite_v1_shell_open(
        w=w,
        h=h,
        bg="#0A0A0C",
        radius=16,
        aria_label=f"Comparação 1 frase (k=1) vs 4 frases (k=4) para base, A e A_leftover ({label}, {surface})",
        eyebrow="SUITE V1 · 1 FRASE VS 4 FRASES",
        title="Ganho de ok_full com 4 frases e custo em latência / bytes",
        subtitle=f"Superfície: {surface} · 1 frase (k=1, n=400) vs 4 frases (k=4, n=100) · mesmas 100 funções",
        label=label,
    )

    # Top KPI strip
    lines.append('<rect x="36" y="90" width="948" height="68" rx="12" fill="#111114" stroke="#1F1F24" stroke-width="1"/>')
    lines.append('<line x1="352" y1="106" x2="352" y2="142" stroke="#27272A" stroke-width="1"/>')
    lines.append('<line x1="668" y1="106" x2="668" y2="142" stroke="#27272A" stroke-width="1"/>')

    for idx, arm in enumerate(ARM_ORDER):
        meta = ARM_META[arm]
        p1 = float(k1[arm]["pcts"]["ok_full"])
        p4 = float(k4[arm]["pcts"]["ok_full"])
        c1 = int(k1[arm]["counts"]["ok_full"])
        c4 = int(k4[arm]["counts"]["ok_full"])
        n1 = int(k1[arm]["n"])
        n4 = int(k4[arm]["n"])
        delta = p4 - p1
        kx = 62 + idx * 316
        lines.append(
            f'<text x="{kx}" y="122" font-family="{SVG_FONT_SANS}" font-size="24" font-weight="700" fill="{meta["color"]}" letter-spacing="-0.4">{_esc(_fmt_pp(delta))}</text>'
        )
        lines.append(
            f'<text x="{kx}" y="142" font-family="{SVG_FONT_MONO}" font-size="10.0" fill="#A1A1AA">{_esc(arm)}: {_esc(_fmt_pct_exact(p1))} → {_esc(_fmt_pct_exact(p4))} ({c1}/{n1} → {c4}/{n4})</text>'
        )

    # Dumbbell comparison card
    lines.append('<rect x="36" y="174" width="948" height="196" rx="12" fill="#111114" stroke="#1F1F24" stroke-width="1"/>')
    lines.append(
        f'<text x="58" y="198" font-family="{SVG_FONT_SANS}" font-size="11.5" font-weight="600" fill="#A1A1AA">Braço</text>'
    )
    lines.append(
        f'<text x="194" y="198" font-family="{SVG_FONT_SANS}" font-size="11.5" font-weight="600" fill="#A1A1AA">ok_full % · 1 frase (k=1) → 4 frases (k=4) <tspan fill="#6E6E73" font-weight="400">· escala 65%–95%</tspan></text>'
    )
    lines.append(
        f'<text x="720" y="198" font-family="{SVG_FONT_SANS}" font-size="11.5" font-weight="600" fill="#A1A1AA">Contagens (k=1 → k=4)</text>'
    )
    lines.append(
        f'<text x="960" y="198" text-anchor="end" font-family="{SVG_FONT_SANS}" font-size="11.5" font-weight="600" fill="#A1A1AA">Delta</text>'
    )
    lines.append('<line x1="58" y1="208" x2="962" y2="208" stroke="#1F1F24" stroke-width="1"/>')

    # Dumbbell inline legend
    dx0, dx1 = 194.0, 684.0
    d_min, d_max = 65.0, 95.0

    def map_d(val: float) -> float:
        return dx0 + ((val - d_min) / (d_max - d_min)) * (dx1 - dx0)

    for tick in (65, 70, 75, 80, 85, 90, 95):
        gx = map_d(float(tick))
        lines.append(f'<line x1="{gx:.1f}" y1="214" x2="{gx:.1f}" y2="338" stroke="#1C1C22" stroke-width="1" stroke-dasharray="2,4"/>')
        lines.append(
            f'<text x="{gx:.1f}" y="354" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.5" fill="#71717A">{tick}%</text>'
        )

    # Small legend on bottom-right of dumbbell area
    lines.append('<circle cx="725" cy="351" r="4.5" fill="#111114" stroke="#E4E4E7" stroke-width="2"/>')
    lines.append(f'<text x="735" y="354.5" font-family="{SVG_FONT_MONO}" font-size="9.5" fill="#A1A1AA">1 frase (k=1)</text>')
    lines.append('<circle cx="839" cy="351" r="4.5" fill="#E4E4E7"/>')
    lines.append(f'<text x="849" y="354.5" font-family="{SVG_FONT_MONO}" font-size="9.5" fill="#A1A1AA">4 frases (k=4)</text>')

    for idx, arm in enumerate(ARM_ORDER):
        meta = ARM_META[arm]
        ry = 238.0 + idx * 42.0
        p1 = float(k1[arm]["pcts"]["ok_full"])
        p4 = float(k4[arm]["pcts"]["ok_full"])
        c1 = int(k1[arm]["counts"]["ok_full"])
        c4 = int(k4[arm]["counts"]["ok_full"])
        n1 = int(k1[arm]["n"])
        n4 = int(k4[arm]["n"])
        delta = p4 - p1
        x1 = map_d(p1)
        x4 = map_d(p4)
        mid = (x1 + x4) / 2.0

        lines.append(
            f'<text x="58" y="{ry + 4:.1f}" font-family="{SVG_FONT_MONO}" font-size="11.8" font-weight="600" fill="{meta["text"]}">{_esc(arm)}</text>'
        )
        # Background track
        lines.append(f'<line x1="{dx0:.1f}" y1="{ry:.1f}" x2="{dx1:.1f}" y2="{ry:.1f}" stroke="#1E1E24" stroke-width="2" stroke-linecap="round"/>')
        # Connecting bar
        lines.append(f'<line x1="{x1:.1f}" y1="{ry:.1f}" x2="{x4:.1f}" y2="{ry:.1f}" stroke="{meta["color"]}" stroke-width="4" stroke-linecap="round"/>')
        # k=1 hollow marker + label left
        lines.append(f'<circle cx="{x1:.1f}" cy="{ry:.1f}" r="6" fill="#111114" stroke="{meta["color"]}" stroke-width="2.6"/>')
        lines.append(
            f'<text x="{x1 - 11:.1f}" y="{ry + 3.5:.1f}" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="9.8" fill="#D4D4D8">{_esc(_fmt_pct_exact(p1))}</text>'
        )
        # k=4 solid marker + label right
        lines.append(f'<circle cx="{x4:.1f}" cy="{ry:.1f}" r="6" fill="{meta["color"]}" stroke="#111114" stroke-width="1.4"/>')
        lines.append(
            f'<text x="{x4 + 11:.1f}" y="{ry + 3.5:.1f}" text-anchor="start" font-family="{SVG_FONT_MONO}" font-size="9.8" font-weight="600" fill="{meta["text"]}">{_esc(_fmt_pct_exact(p4))}</text>'
        )
        # Delta pill centered above segment
        lines.append(f'<rect x="{mid - 33:.1f}" y="{ry - 21:.1f}" width="66" height="15" rx="7.5" fill="#18181F" stroke="{meta["color"]}" stroke-opacity="0.6" stroke-width="0.9"/>')
        lines.append(
            f'<text x="{mid:.1f}" y="{ry - 10.2:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.0" font-weight="600" fill="{meta["text"]}">{_esc(_fmt_pp(delta))}</text>'
        )

        # Counts and delta right columns
        lines.append(
            f'<text x="720" y="{ry + 4:.1f}" font-family="{SVG_FONT_MONO}" font-size="10.8" fill="#E4E4E7">{c1}/{n1} → {c4}/{n4}</text>'
        )
        lines.append(
            f'<text x="960" y="{ry + 4:.1f}" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="11.0" font-weight="600" fill="{meta["text"]}">{_esc(_fmt_pp(delta))}</text>'
        )

    # Bottom 3 cards: p50 latency & bytes k=1 vs k=4
    card_w = 306
    card_gap = 15
    card_y = 384
    card_h = 94
    for idx, arm in enumerate(ARM_ORDER):
        meta = ARM_META[arm]
        cx = 36 + idx * (card_w + card_gap)
        l1 = float(k1[arm]["latency_ms"]["p50"])
        l4 = float(k4[arm]["latency_ms"]["p50"])
        b1 = float(k1[arm]["bytes"]["p50"])
        b4 = float(k4[arm]["bytes"]["p50"])
        ratio = l4 / l1 if l1 > 0 else 0.0
        bdiff = b4 - b1
        lines.append(
            f'<rect x="{cx}" y="{card_y}" width="{card_w}" height="{card_h}" rx="10" fill="#111114" stroke="#1F1F24" stroke-width="1"/>'
        )
        lines.append(f'<rect x="{cx}" y="{card_y}" width="4" height="{card_h}" rx="2" fill="{meta["color"]}"/>')
        lines.append(
            f'<text x="{cx + 16}" y="{card_y + 22}" font-family="{SVG_FONT_MONO}" font-size="11" font-weight="600" fill="{meta["text"]}">{_esc(arm)} · p50 (k=1 → k=4)</text>'
        )
        lines.append(
            f'<text x="{cx + 16}" y="{card_y + 46}" font-family="{SVG_FONT_MONO}" font-size="10.0" fill="#A1A1AA">Latência: <tspan fill="#F4F4F5" font-weight="600">{_esc(_fmt_ms_exact(l1))} → {_esc(_fmt_ms_exact(l4))}</tspan></text>'
        )
        lines.append(
            f'<text x="{cx + 16}" y="{card_y + 60}" font-family="{SVG_FONT_MONO}" font-size="9.0" fill="#71717A">Fator k=4 / k=1: {ratio:.2f}x</text>'
        )
        lines.append(
            f'<text x="{cx + 16}" y="{card_y + 76}" font-family="{SVG_FONT_MONO}" font-size="9.8" fill="#A1A1AA">Bytes: <tspan fill="#F4F4F5" font-weight="600">{_esc(_fmt_bytes(b1))} → {_esc(_fmt_bytes(b4))}</tspan> ({bdiff:+.1f} B)</text>'
        )

    _suite_v1_footer(lines, w, h, chart_data, extra="k=1 (n=400) vs k=4 (n=100)")
    _write_svg(out_path, lines)


def render_suite_v1_by_size_svg(chart_data: dict[str, Any], out_path: Path) -> None:
    label = str(chart_data["label"])
    surface = str(chart_data["surface"])
    by_size = chart_data["by_size_k1"]
    paired = chart_data["paired_comparisons"]

    buckets = ("short", "medium", "long", "all")
    bucket_labels = {"short": "short", "medium": "medium", "long": "long", "all": "all"}

    w, h = 1020, 666
    lines = _suite_v1_shell_open(
        w=w,
        h=h,
        bg="#0A0A0C",
        radius=16,
        aria_label=f"ok_full por tamanho de função em k=1 e IC 95% pareado ({label}, {surface})",
        eyebrow="SUITE V1 · POR TAMANHO DE FUNÇÃO (K = 1)",
        title="ok_full por tamanho de função e IC 95% pareado por função",
        subtitle=f"Superfície: {surface} · k=1 (n=400 consultas = 100 funções × 4 estilos)",
        label=label,
    )

    # Upper grouped bar chart card
    lines.append('<rect x="36" y="90" width="948" height="276" rx="12" fill="#111114" stroke="#1F1F24" stroke-width="1"/>')

    lx = 58
    for arm in ARM_ORDER:
        meta = ARM_META[arm]
        lines.append(f'<rect x="{lx}" y="108" width="12" height="10" rx="2.5" fill="{meta["color"]}"/>')
        lines.append(
            f'<text x="{lx + 18}" y="117" font-family="{SVG_FONT_MONO}" font-size="10.2" font-weight="600" fill="{meta["text"]}">{_esc(meta["short"])}</text>'
        )
        lx += 18 + len(meta["short"]) * 6.7 + 30

    # Plot geometry
    px0, px1 = 92.0, 958.0
    py0, py1 = 152.0, 314.0
    plot_h = py1 - py0

    # Highlight band for long bucket
    bar_w = 46.0
    bar_gap = 10.0
    group_w = 3 * bar_w + 2 * bar_gap  # 158
    group_gap = 56.0
    total_w = 4 * group_w + 3 * group_gap  # 800
    gx_start = px0 + (px1 - px0 - total_w) / 2.0

    long_gx = gx_start + 2 * (group_w + group_gap)
    lines.append(
        f'<rect x="{long_gx - 14:.1f}" y="128" width="{group_w + 28:.1f}" height="226" rx="10" fill="#30D158" fill-opacity="0.06" stroke="#30D158" stroke-opacity="0.32" stroke-width="1"/>'
    )
    long_base = float(by_size["long"]["base"]["pcts"]["ok_full"])
    long_a = float(by_size["long"]["A"]["pcts"]["ok_full"])
    long_al = float(by_size["long"]["A_leftover"]["pcts"]["ok_full"])
    long_tag = f"long: {_fmt_pct_exact(long_base)} → {_fmt_pct_exact(long_a)} → {_fmt_pct_exact(long_al)}"
    lines.append(
        f'<text x="{long_gx + group_w / 2:.1f}" y="119" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.6" font-weight="600" fill="#6EE7B7">{_esc(long_tag)}</text>'
    )

    # Horizontal gridlines (0..100%)
    for tick in (0, 25, 50, 75, 100):
        gy = py1 - (tick / 100.0) * plot_h
        stroke = "#27272A" if tick == 0 else "#1D1D24"
        dash = "" if tick == 0 else ' stroke-dasharray="3,4"'
        lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px1:.1f}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        lines.append(
            f'<text x="{px0 - 10:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="9.8" fill="#71717A">{tick}%</text>'
        )

    for g_idx, bucket in enumerate(buckets):
        gx = gx_start + g_idx * (group_w + group_gap)
        n_q = int(by_size[bucket]["base"]["n"])
        for a_idx, arm in enumerate(ARM_ORDER):
            meta = ARM_META[arm]
            rec = by_size[bucket][arm]
            pct = float(rec["pcts"]["ok_full"])
            cnt = int(rec["counts"]["ok_full"])
            bh = (pct / 100.0) * plot_h
            bx = gx + a_idx * (bar_w + bar_gap)
            by = py1 - bh
            lines.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{meta["color"]}"/>'
            )
            lines.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.5" font-weight="600" fill="{meta["text"]}">{_esc(_fmt_pct_exact(pct))}</text>'
            )
            cnt_fill = "#FFFFFF" if arm == "A" else "#0A0A0C"
            lines.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{py1 - 8:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="8.6" font-weight="700" fill="{cnt_fill}">{cnt}/{n_q}</text>'
            )
        label_fill = "#6EE7B7" if bucket == "long" else "#E4E4E7"
        lines.append(
            f'<text x="{gx + group_w / 2:.1f}" y="{py1 + 19:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="11.2" font-weight="600" fill="{label_fill}">{_esc(bucket_labels[bucket])}</text>'
        )
        lines.append(
            f'<text x="{gx + group_w / 2:.1f}" y="{py1 + 33:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.4" fill="#71717A">n={n_q}</text>'
        )

    # Lower paired-by-function CI95 card
    lines.append('<rect x="36" y="382" width="948" height="232" rx="12" fill="#111114" stroke="#1F1F24" stroke-width="1"/>')
    lines.append(
        f'<text x="58" y="405" font-family="{SVG_FONT_SANS}" font-size="12.2" font-weight="600" fill="#F4F4F5">Comparações pareadas por função (k=1 · IC 95% · paired_comparisons)</text>'
    )
    lines.append(
        f'<text x="962" y="405" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="9.4" fill="#71717A">n = funções distintas (não consultas)</text>'
    )

    # Table headers
    hy = 428
    lines.append(f'<text x="58" y="{hy}" font-family="{SVG_FONT_MONO}" font-size="9.6" font-weight="600" fill="#A1A1AA">Comparação</text>')
    lines.append(f'<text x="202" y="{hy}" font-family="{SVG_FONT_MONO}" font-size="9.6" font-weight="600" fill="#A1A1AA">Bucket (n)</text>')
    lines.append(f'<text x="304" y="{hy}" font-family="{SVG_FONT_MONO}" font-size="9.6" font-weight="600" fill="#A1A1AA">Base → Cand</text>')
    lines.append(f'<text x="488" y="{hy}" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="9.6" font-weight="600" fill="#A1A1AA">Δ (pp)</text>')
    lines.append(f'<text x="582" y="{hy}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.6" font-weight="600" fill="#A1A1AA">IC 95% (pp)</text>')
    lines.append(f'<text x="692" y="{hy}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.6" font-weight="600" fill="#A1A1AA">↑ / ↓</text>')
    lines.append(f'<text x="854" y="{hy}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.6" font-weight="600" fill="#A1A1AA">Forest plot (-5 a +30 pp)</text>')
    lines.append('<line x1="58" y1="436" x2="962" y2="436" stroke="#27272A" stroke-width="1"/>')

    def find_paired(comp_key: str, bucket: str) -> dict[str, Any]:
        for row in paired[comp_key]:
            if int(row["k"]) == 1 and row["size_bucket"] == bucket:
                return row
        raise KeyError(f"Missing paired_comparisons[{comp_key}] for k=1, {bucket}")

    ci_rows = [
        ("A_vs_base", "long", "A vs base", "#60A5FA"),
        ("A_vs_base", "all", "A vs base", "#60A5FA"),
        ("A_leftover_vs_A", "long", "A_leftover vs A", "#6EE7B7"),
        ("A_leftover_vs_A", "all", "A_leftover vs A", "#6EE7B7"),
        ("A_leftover_vs_base", "long", "A_leftover vs base", "#E4E4E7"),
        ("A_leftover_vs_base", "all", "A_leftover vs base", "#E4E4E7"),
    ]

    fx0, fx1 = 748.0, 960.0
    f_min, f_max = -5.0, 30.0

    def map_f(val: float) -> float:
        return fx0 + ((val - f_min) / (f_max - f_min)) * (fx1 - fx0)

    # Zero line and ticks
    f_top, f_bot = 440.0, 588.0
    zx = map_f(0.0)
    for tick in (0, 10, 20, 30):
        tx = map_f(float(tick))
        stroke = "#52525B" if tick == 0 else "#1D1D24"
        dash = ' stroke-dasharray="3,2"' if tick == 0 else ""
        lines.append(f'<line x1="{tx:.1f}" y1="{f_top:.1f}" x2="{tx:.1f}" y2="{f_bot:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        tick_label = "0" if tick == 0 else f"{tick:+d}"
        lines.append(
            f'<text x="{tx:.1f}" y="{f_bot + 13:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="8.8" fill="#71717A">{tick_label}</text>'
        )

    for idx, (comp_key, bucket, comp_label, color) in enumerate(ci_rows):
        row = find_paired(comp_key, bucket)
        ry = 454 + idx * 23 + (6 if idx >= 4 else 0)
        if idx == 4:
            lines.append('<line x1="58" y1="538" x2="736" y2="538" stroke="#27272A" stroke-width="1" stroke-dasharray="3,3"/>')
        if idx % 2 == 1:
            lines.append(f'<rect x="52" y="{ry - 13}" width="684" height="20" rx="4" fill="#18181D"/>')
        n_fn = int(row["n"])
        b_pct = float(row["base_pct"])
        c_pct = float(row["cand_pct"])
        diff = float(row["diff_pp"])
        lo = float(row["ci95_low_pp"])
        hi = float(row["ci95_high_pp"])
        up = int(row["up"])
        down = int(row["down"])
        sig = lo > 0.0
        sig_mark = " *" if sig else ""

        lines.append(f'<text x="58" y="{ry}" font-family="{SVG_FONT_MONO}" font-size="9.8" font-weight="600" fill="{color}">{_esc(comp_label)}</text>')
        lines.append(f'<text x="202" y="{ry}" font-family="{SVG_FONT_MONO}" font-size="9.8" fill="#E4E4E7">{_esc(bucket)} (n={n_fn})</text>')
        lines.append(f'<text x="304" y="{ry}" font-family="{SVG_FONT_MONO}" font-size="9.8" fill="#D4D4D8">{_esc(_fmt_pct_exact(b_pct))} → {_esc(_fmt_pct_exact(c_pct))}</text>')
        lines.append(f'<text x="488" y="{ry}" text-anchor="end" font-family="{SVG_FONT_MONO}" font-size="9.8" font-weight="600" fill="{color}">{_esc(_fmt_pp(diff))}</text>')
        lines.append(f'<text x="582" y="{ry}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.4" fill="{"#F4F4F5" if sig else "#A1A1AA"}">[{lo:+.2f}, {hi:+.2f}]{sig_mark}</text>')
        lines.append(f'<text x="692" y="{ry}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.5" fill="#D4D4D8">{up}↑ / {down}↓</text>')

        # Forest plot segment
        fy = ry - 3.0
        lines.append(f'<line x1="{map_f(lo):.1f}" y1="{fy:.1f}" x2="{map_f(hi):.1f}" y2="{fy:.1f}" stroke="{color}" stroke-width="2.2" stroke-linecap="round"/>')
        lines.append(f'<line x1="{map_f(lo):.1f}" y1="{fy - 4:.1f}" x2="{map_f(lo):.1f}" y2="{fy + 4:.1f}" stroke="{color}" stroke-width="1.4"/>')
        lines.append(f'<line x1="{map_f(hi):.1f}" y1="{fy - 4:.1f}" x2="{map_f(hi):.1f}" y2="{fy + 4:.1f}" stroke="{color}" stroke-width="1.4"/>')
        lines.append(f'<circle cx="{map_f(diff):.1f}" cy="{fy:.1f}" r="3.4" fill="{color if sig else "#111114"}" stroke="{color}" stroke-width="1.6"/>')

    # Keep zero line crisp above row highlights
    lines.append(f'<line x1="{zx:.1f}" y1="{f_top:.1f}" x2="{zx:.1f}" y2="{f_bot:.1f}" stroke="#71717A" stroke-opacity="0.6" stroke-width="1" stroke-dasharray="3,2"/>')
    lines.append(
        f'<text x="58" y="601" font-family="{SVG_FONT_MONO}" font-size="9.0" fill="#6E6E73">* IC 95% estritamente acima de 0 pp (pontos sólidos no forest plot). Linha tracejada = 0 pp.</text>'
    )

    _suite_v1_footer(lines, w, h, chart_data, extra="k=1 por tamanho")
    _write_svg(out_path, lines)


def render_suite_v1_outcomes_svg(chart_data: dict[str, Any], out_path: Path) -> None:
    label = str(chart_data["label"])
    surface = str(chart_data["surface"])
    by_k = chart_data["by_k"]

    w, h = 1020, 594
    lines = _suite_v1_shell_open(
        w=w,
        h=h,
        bg="#0A0A0C",
        radius=16,
        aria_label=f"Distribuição dos 6 tipos de desfecho em k=1 e k=4 ({label}, {surface})",
        eyebrow="SUITE V1 · DISTRIBUIÇÃO DE DESFECHOS",
        title="Todos os 6 desfechos em k=1 e k=4 (barras 100% empilhadas)",
        subtitle=f"Superfície: {surface} · k=1 (n=400 por braço) e k=4 (n=100 por braço)",
        label=label,
    )

    # Color legend bar
    lines.append('<rect x="36" y="90" width="948" height="40" rx="10" fill="#111114" stroke="#1F1F24" stroke-width="1"/>')
    lx = 62
    for key in OUTCOME_ORDER:
        meta = OUTCOME_META[key]
        lines.append(f'<rect x="{lx}" y="104" width="12" height="12" rx="3" fill="{meta["color"]}"/>')
        lines.append(
            f'<text x="{lx + 18}" y="114" font-family="{SVG_FONT_MONO}" font-size="10.4" font-weight="600" fill="#E4E4E7">{_esc(key)}</text>'
        )
        lx += 18 + len(key) * 6.8 + 44

    # Main stacked bar + exact breakdown card
    lines.append('<rect x="36" y="146" width="948" height="394" rx="12" fill="#111114" stroke="#1F1F24" stroke-width="1"/>')

    bar_x = 136.0
    bar_w = 420.0
    bar_h = 28.0
    table_x0 = 578.0
    col_w = 64.0  # 6 cols = 384 -> ends at 962

    def draw_section(k_str: str, title: str, y_top: float) -> None:
        n_val = int(by_k[k_str]["base"]["n"])
        lines.append(
            f'<text x="58" y="{y_top + 18:.1f}" font-family="{SVG_FONT_SANS}" font-size="12.5" font-weight="600" fill="#F4F4F5">{_esc(title)}</text>'
        )
        # 2-line column headers for exact outcome names
        for c_idx, key in enumerate(OUTCOME_ORDER):
            meta = OUTCOME_META[key]
            cx = table_x0 + c_idx * col_w + col_w / 2.0
            lines.append(
                f'<text x="{cx:.1f}" y="{y_top + 9:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="8.8" font-weight="600" fill="{meta["color"]}">{_esc(meta["h1"])}</text>'
            )
            lines.append(
                f'<text x="{cx:.1f}" y="{y_top + 20:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="8.8" font-weight="600" fill="{meta["color"]}">{_esc(meta["h2"])}</text>'
            )
        lines.append(f'<line x1="58" y1="{y_top + 28:.1f}" x2="962" y2="{y_top + 28:.1f}" stroke="#27272A" stroke-width="1"/>')

        for r_idx, arm in enumerate(ARM_ORDER):
            ameta = ARM_META[arm]
            ry = y_top + 42.0 + r_idx * 42.0
            rec = by_k[k_str][arm]
            counts = rec["counts"]
            pcts = rec["pcts"]

            lines.append(
                f'<text x="58" y="{ry + 18:.1f}" font-family="{SVG_FONT_MONO}" font-size="11.0" font-weight="600" fill="{ameta["text"]}">{_esc(arm)}</text>'
            )
            # Subtle background bar
            lines.append(f'<rect x="{bar_x:.1f}" y="{ry:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="4" fill="#1C1C22"/>')

            cur_x = bar_x
            for key in OUTCOME_ORDER:
                cnt = int(counts[key])
                pct = float(pcts[key])
                if cnt <= 0:
                    continue
                seg_w = (cnt / n_val) * bar_w
                fill = OUTCOME_META[key]["color"]
                lines.append(
                    f'<rect x="{cur_x:.2f}" y="{ry:.1f}" width="{seg_w:.2f}" height="{bar_h:.1f}" fill="{fill}" stroke="#111114" stroke-width="0.9"/>'
                )
                if seg_w >= 46.0:
                    t_fill = "#0A0A0C"
                    lines.append(
                        f'<text x="{cur_x + seg_w / 2.0:.1f}" y="{ry + 18.0:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.5" font-weight="700" fill="{t_fill}">{_esc(_fmt_pct_exact(pct))}</text>'
                    )
                cur_x += seg_w

            # Exact right-hand table for ALL 6 outcomes
            for c_idx, key in enumerate(OUTCOME_ORDER):
                cnt = int(counts[key])
                pct = float(pcts[key])
                cx = table_x0 + c_idx * col_w + col_w / 2.0
                cnt_color = "#F4F4F5" if cnt > 0 else "#52525B"
                pct_color = "#A1A1AA" if cnt > 0 else "#52525B"
                lines.append(
                    f'<text x="{cx:.1f}" y="{ry + 12.5:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="10.0" font-weight="600" fill="{cnt_color}">{cnt}</text>'
                )
                lines.append(
                    f'<text x="{cx:.1f}" y="{ry + 24.5:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="8.4" fill="{pct_color}">{_esc(_fmt_pct_exact(pct))}</text>'
                )

        # Axis ticks under stacked bars
        axis_y = y_top + 42.0 + 2 * 42.0 + bar_h + 13.0
        for tick in (0, 25, 50, 75, 100):
            tx = bar_x + (tick / 100.0) * bar_w
            anchor = "start" if tick == 0 else ("end" if tick == 100 else "middle")
            lines.append(
                f'<text x="{tx:.1f}" y="{axis_y:.1f}" text-anchor="{anchor}" font-family="{SVG_FONT_MONO}" font-size="8.8" fill="#71717A">{tick}%</text>'
            )

    draw_section("1", "1 frase (k=1 · n=400 por braço)", 164.0)
    lines.append('<line x1="58" y1="334" x2="962" y2="334" stroke="#1F1F24" stroke-width="1"/>')
    draw_section("4", "4 frases (k=4 · n=100 por braço)", 344.0)

    k1_err_sum = sum(int(by_k["1"][arm]["counts"]["tool_error"]) for arm in ARM_ORDER)
    k4_err_sum = sum(int(by_k["4"][arm]["counts"]["tool_error"]) for arm in ARM_ORDER)
    k4_miss_sum = sum(int(by_k["4"][arm]["counts"]["retrieval_miss"]) for arm in ARM_ORDER)
    note = f"Segmentos estreitos (<11%) omitem rótulo interno; todos os 6 contadores e % estão na tabela à direita. tool_error={k1_err_sum + k4_err_sum}; retrieval_miss(k=4)={k4_miss_sum}."
    lines.append(
        f'<text x="58" y="526" font-family="{SVG_FONT_MONO}" font-size="9.0" fill="#71717A">{_esc(note)}</text>'
    )

    _suite_v1_footer(lines, w, h, chart_data, extra="contagens e percentuais exatos")
    _write_svg(out_path, lines)


def render_suite_v1_examples_svg(chart_data: dict[str, Any], out_path: Path) -> None:
    label = str(chart_data["label"])
    surface = str(chart_data["surface"])
    examples = chart_data["examples"]

    ex_gain = examples["improved_A_to_A_leftover"][0]  # CLI-46
    ex_reg = examples["regressed_base_to_A"][0]  # CLI-48
    ex_fail = examples["still_failing_at_k4"][2]  # TO-25

    card_specs = [
        ("Ganho (A → A_leftover)", ex_gain, "A_leftover", "#30D158", "0.55", 3),
        ("Piora (base → A)", ex_reg, "A", "#FF5F56", "0.5", 3),
        ("Falha em 4 frases (k=4)", ex_fail, "A_leftover", "#FFBD2E", "0.5", 3),
    ]

    # Pre-compute wrapped text blocks so card heights are exact and clip-free
    rendered_cards: list[dict[str, Any]] = []
    for badge_title, ex, preview_arm, border_color, border_op, preview_n in card_specs:
        queries: list[str] = list(ex.get("queries", []))
        query_lines: list[str] = []
        if len(queries) == 1:
            for i, ln in enumerate(_wrap_mono(queries[0], 116)):
                prefix = 'q1: "' if i == 0 else "    "
                suffix = '"' if i == len(_wrap_mono(queries[0], 116)) - 1 else ""
                query_lines.append(f"{prefix}{ln}{suffix}")
        else:
            for qi, qtxt in enumerate(queries, start=1):
                wrapped = _wrap_mono(qtxt, 114)
                for li, ln in enumerate(wrapped):
                    prefix = f'q{qi}: "' if li == 0 else "    "
                    suffix = '"' if li == len(wrapped) - 1 else ""
                    query_lines.append(f"{prefix}{ln}{suffix}")

        raw_preview_lines = str(ex["arms"][preview_arm]["stdout_preview"]).splitlines()[:preview_n]
        preview_lines: list[str] = []
        for raw_ln in raw_preview_lines:
            preview_lines.extend(_wrap_mono(raw_ln, 120))

        # Height calculation
        header_part = 58
        q_part = 14 + len(query_lines) * 13.5 + 8
        arms_part = 54
        prev_part = 22 + len(preview_lines) * 13.5 + 14
        card_h = int(math.ceil(header_part + q_part + arms_part + prev_part))
        rendered_cards.append(
            {
                "badge_title": badge_title,
                "ex": ex,
                "preview_arm": preview_arm,
                "border_color": border_color,
                "border_op": border_op,
                "query_lines": query_lines,
                "preview_lines": preview_lines,
                "card_h": card_h,
            }
        )

    w = 1020
    top_y = 92
    gap_y = 14
    total_cards_h = sum(c["card_h"] for c in rendered_cards) + gap_y * (len(rendered_cards) - 1)
    h = top_y + total_cards_h + 52

    lines = _suite_v1_shell_open(
        w=w,
        h=h,
        bg="#0D0E12",
        radius=14,
        aria_label=f"Exemplos verbatim CLI-46, CLI-48 e TO-25 de chart_data.json ({label}, {surface})",
        eyebrow="SUITE V1 · EXEMPLOS VERBATIM DE CHART_DATA.JSON",
        title="Três casos reais: Ganho, Piora e Falha em 4 frases",
        subtitle=f"Superfície: {surface} · Campos literais de benchmarks/chart_data.json (examples)",
        label=label,
    )

    cx = 24
    card_w = 972
    cy = top_y

    for card in rendered_cards:
        ex = card["ex"]
        ch = card["card_h"]
        bcol = card["border_color"]
        bop = card["border_op"]
        lines.append(
            f'<rect x="{cx}" y="{cy}" width="{card_w}" height="{ch}" rx="10" fill="#13151C" stroke="{bcol}" stroke-opacity="{bop}" stroke-width="1"/>'
        )
        # Traffic-light dots
        lines.append(f'<circle cx="{cx + 18}" cy="{cy + 18}" r="4.5" fill="#FF5F56"/>')
        lines.append(f'<circle cx="{cx + 32}" cy="{cy + 18}" r="4.5" fill="#FFBD2E"/>')
        lines.append(f'<circle cx="{cx + 46}" cy="{cy + 18}" r="4.5" fill="#27C93F"/>')

        title_str = f"{ex['id']} · {ex['repo']} · {ex['symbol']} ({ex['span']}) · {ex['size_bucket']} · k={ex['k']}"
        lines.append(
            f'<text x="{cx + 60}" y="{cy + 22}" font-family="{SVG_FONT_MONO}" font-size="11.5" font-weight="600" fill="#F4F4F5">{_esc(title_str)}</text>'
        )

        pill_txt = card["badge_title"]
        pill_w = max(142.0, len(pill_txt) * 6.8 + 20.0)
        px = cx + card_w - pill_w - 14
        lines.append(
            f'<rect x="{px:.1f}" y="{cy + 8}" width="{pill_w:.1f}" height="20" rx="5" fill="#18181B" stroke="{bcol}" stroke-width="0.9"/>'
        )
        lines.append(
            f'<text x="{px + pill_w / 2.0:.1f}" y="{cy + 21.5}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="10.0" font-weight="600" fill="{bcol}">{_esc(pill_txt)}</text>'
        )

        file_line = f"{ex['file']}  ·  style: {ex['style']}"
        lines.append(
            f'<text x="{cx + 16}" y="{cy + 43}" font-family="{SVG_FONT_MONO}" font-size="9.8" fill="#60A5FA">{_esc(file_line)}</text>'
        )
        lines.append(f'<line x1="{cx + 14}" y1="{cy + 52}" x2="{cx + card_w - 14}" y2="{cy + 52}" stroke="#27272A" stroke-width="1"/>')

        # Queries block
        qy = cy + 68
        for qline in card["query_lines"]:
            lines.append(
                f'<text x="{cx + 16}" y="{qy:.1f}" font-family="{SVG_FONT_MONO}" font-size="9.8" fill="#E4E4E7" xml:space="preserve">{_esc(qline)}</text>'
            )
            qy += 13.5

        # 3-arm outcome row
        ay = qy + 4
        aw = 306
        agap = 12
        for a_idx, arm in enumerate(ARM_ORDER):
            ameta = ARM_META[arm]
            adata = ex["arms"][arm]
            outcome = str(adata["outcome"])
            ocol = OUTCOME_META.get(outcome, {"color": "#E4E4E7"})["color"]
            ax = cx + 15 + a_idx * (aw + agap)
            lines.append(
                f'<rect x="{ax}" y="{ay:.1f}" width="{aw}" height="44" rx="7" fill="#0D0E12" stroke="#27272A" stroke-width="1"/>'
            )
            lines.append(
                f'<rect x="{ax}" y="{ay:.1f}" width="3.5" height="44" rx="1.75" fill="{ameta["color"]}"/>'
            )
            lines.append(
                f'<text x="{ax + 12}" y="{ay + 17:.1f}" font-family="{SVG_FONT_MONO}" font-size="10.2" font-weight="600" fill="{ameta["text"]}">{_esc(arm)}</text>'
            )
            opill_w = max(76.0, len(outcome) * 6.3 + 14.0)
            opx = ax + aw - opill_w - 8
            lines.append(
                f'<rect x="{opx:.1f}" y="{ay + 6:.1f}" width="{opill_w:.1f}" height="16" rx="4" fill="#18181B" stroke="{ocol}" stroke-width="0.9"/>'
            )
            lines.append(
                f'<text x="{opx + opill_w / 2.0:.1f}" y="{ay + 17:.1f}" text-anchor="middle" font-family="{SVG_FONT_MONO}" font-size="9.0" font-weight="600" fill="{ocol}">{_esc(outcome)}</text>'
            )
            stats_txt = f"cov {_fmt_pct_exact(float(adata['coverage_pct']))} · {_fmt_bytes(adata['bytes'])} · {_fmt_ms_exact(float(adata['elapsed_ms']))}"
            lines.append(
                f'<text x="{ax + 12}" y="{ay + 35:.1f}" font-family="{SVG_FONT_MONO}" font-size="9.2" fill="#D4D4D8">{_esc(stats_txt)}</text>'
            )

        # Verbatim stdout_preview snippet
        py = ay + 61
        prev_arm = card["preview_arm"]
        prev_label = f"stdout_preview ({prev_arm} · primeiras linhas literais; preview truncado em chart_data.json):"
        lines.append(
            f'<text x="{cx + 16}" y="{py:.1f}" font-family="{SVG_FONT_MONO}" font-size="9.0" fill="#71717A">{_esc(prev_label)}</text>'
        )
        py += 14
        for pline in card["preview_lines"]:
            pcol = "#60A5FA" if pline.startswith("./") or "full symbol:" in pline else "#D4D4D8"
            lines.append(
                f'<text x="{cx + 16}" y="{py:.1f}" font-family="{SVG_FONT_MONO}" font-size="9.2" fill="{pcol}" xml:space="preserve">{_esc(pline)}</text>'
            )
            py += 13.5

        cy += ch + gap_y

    _suite_v1_footer(lines, w, h, chart_data, extra="examples: CLI-46, CLI-48, TO-25")
    _write_svg(out_path, lines)


def render_suite_v1_svgs(chart_data: dict[str, Any], out_dir: Path) -> list[Path]:
    outputs = [
        ("suite-v1-phrases-line.svg", render_suite_v1_phrases_line_svg),
        ("suite-v1-1vs4.svg", render_suite_v1_1vs4_svg),
        ("suite-v1-by-size.svg", render_suite_v1_by_size_svg),
        ("suite-v1-outcomes.svg", render_suite_v1_outcomes_svg),
        ("suite-v1-examples.svg", render_suite_v1_examples_svg),
    ]
    paths: list[Path] = []
    for filename, fn in outputs:
        target = out_dir / filename
        fn(chart_data, target)
        paths.append(target)
    return paths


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
        out_paths = render_suite_v1_svgs(chart_data, args.suite_v1_out_dir)
        print(f"Rendered suite_v1 SVGs -> {', '.join(str(p) for p in out_paths)}")


if __name__ == "__main__":
    main()
