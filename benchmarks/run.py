#!/usr/bin/env python3
"""
Reproducible code-search benchmark on openai/whisper comparing local tools
(rg, smgrep -r, ck --hybrid, smgrep CPU, smgrep GPU, smgrep --rerank --snippet 5)
against cloud search (mgrep 1-shot, mgrep --agentic).

Usage:
  python3 benchmarks/run.py --corpus /tmp/bench_whisper --tools rg,smgrep-regex,smgrep-cpu,smgrep-gpu,smgrep-rerank
  python3 benchmarks/run.py --corpus /tmp/bench_whisper --tools mgrep-1shot,mgrep-agentic --mgrep-index-sec 73.0
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUERIES = ROOT / "benchmarks" / "queries.json"
DEFAULT_OUTPUT = ROOT / "benchmarks" / "results.json"

MGREP_LINE_RE = re.compile(
    r"^\.?/?([^\s:(]+?)(?::(\d+)-(\d+))?\s+\(([0-9.]+)%\s+match\)\s*$"
)
SMGREP_PLAIN_RE = re.compile(
    r"^\.?/?([^\s:(]+?)(?::(\d+)-(\d+))?\s+\(([0-9.]+)%\s+match\)\s*$"
)
RG_LINE_RE = re.compile(r"^\.?/?([^:]+):(\d+):(.*)$")
SNIPPET_LINE_NO_RE = re.compile(r"^\s*(\d+)\s*\|", re.MULTILINE)


def normalize_rel_path(raw: str, corpus_dir: Path) -> str:
    p = raw.strip().replace("\\", "/")
    corpus_str = str(corpus_dir.resolve()).replace("\\", "/").rstrip("/") + "/"
    raw_corpus_str = str(corpus_dir).replace("\\", "/").rstrip("/") + "/"
    for prefix in (corpus_str, raw_corpus_str, "./"):
        if p.startswith(prefix):
            p = p[len(prefix) :]
    return p.lstrip("/")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * p
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def read_gpu_info() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
        if not out:
            return {}
        line = out.splitlines()[0]
        name, total_mb, used_mb = [x.strip() for x in line.split(",")]
        return {
            "gpu_name": name,
            "vram_total_mb": int(total_mb),
            "vram_used_mb": int(used_mb),
        }
    except Exception:
        return {}


class VramMonitor:
    def __init__(self, interval_sec: float = 0.15) -> None:
        self.interval_sec = interval_sec
        self.baseline_mb = read_gpu_info().get("vram_used_mb", 0)
        self.peak_mb = self.baseline_mb
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            used = read_gpu_info().get("vram_used_mb")
            if used is not None and used > self.peak_mb:
                self.peak_mb = used
            self._stop.wait(self.interval_sec)

    def stop(self) -> tuple[int, int]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        end_mb = read_gpu_info().get("vram_used_mb", self.peak_mb)
        return self.peak_mb, end_mb


def run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    timeout: int = 180,
) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, proc.stdout, proc.stderr, elapsed_ms


def ensure_isolated_copy(src: Path, dst: Path) -> Path:
    if dst.exists():
        return dst
    shutil.copytree(src, dst, symlinks=True)
    return dst


def score_query(q: dict[str, Any], hits: list[dict[str, Any]]) -> dict[str, Any]:
    expected = q["expected_files"]
    expected_set = set(expected)
    seen_files: list[str] = []
    for h in hits:
        path = h["path"]
        if path not in seen_files:
            seen_files.append(path)
        if len(seen_files) >= 5:
            break

    hit_at_5 = any(p in expected_set for p in seen_files)
    multi_recall = (
        len(expected_set.intersection(seen_files)) / len(expected_set)
        if expected_set
        else 0.0
    )
    mrr = 0.0
    for idx, p in enumerate(seen_files, start=1):
        if p in expected_set:
            mrr = 1.0 / idx
            break

    snippet_checked = False
    snippet_hit = False
    crit_map: dict[str, list[list[int]]] = q.get("critical_lines", {})
    for h in hits[:5]:
        path = h["path"]
        snippet = h.get("snippet")
        if path in expected_set and snippet:
            snippet_checked = True
            shown_lines = [int(n) for n in SNIPPET_LINE_NO_RE.findall(snippet)]
            ranges = crit_map.get(path, [])
            if any(lo <= ln <= hi for ln in shown_lines for lo, hi in ranges):
                snippet_hit = True
                break

    return {
        "hit_at_5": hit_at_5,
        "multi_recall_at_5": multi_recall,
        "mrr_at_5": mrr,
        "top5_files": seen_files,
        "snippet_checked": snippet_checked,
        "snippet_hit": snippet_hit,
    }


def summarize_tool_records(
    tool_key: str,
    label: str,
    deployment: str,
    index_meta: dict[str, Any],
    records: list[dict[str, Any]],
    samples: dict[str, Any],
) -> dict[str, Any]:
    def metrics_for(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {"n": 0, "r_at_5": 0.0, "multi_r_at_5": 0.0, "mrr_at_5": 0.0}
        return {
            "n": n,
            "r_at_5": round(100.0 * sum(1 for r in subset if r["hit_at_5"]) / n, 2),
            "multi_r_at_5": round(
                100.0 * sum(r["multi_recall_at_5"] for r in subset) / n, 2
            ),
            "mrr_at_5": round(sum(r["mrr_at_5"] for r in subset) / n, 4),
        }

    latencies = [r["latency_ms"] for r in records]
    semantic = [r for r in records if r["category"] != "D_exact"]
    en_sem = [r for r in semantic if r["lang"] == "en"]
    pt_sem = [r for r in semantic if r["lang"] == "pt"]
    cat_a = [r for r in records if r["category"] == "A_short"]
    cat_b = [r for r in records if r["category"] == "B_specific"]
    cat_c = [r for r in records if r["category"] == "C_flow"]
    cat_d = [r for r in records if r["category"] == "D_exact"]

    snip_checked = [r for r in records if r["snippet_checked"]]
    snip_pct = (
        round(
            100.0
            * sum(1 for r in snip_checked if r["snippet_hit"])
            / len(snip_checked),
            2,
        )
        if snip_checked
        else None
    )

    return {
        "tool": tool_key,
        "label": label,
        "deployment": deployment,
        "index": index_meta,
        "latency_ms": {
            "p50": round(percentile(latencies, 0.50), 2),
            "p95": round(percentile(latencies, 0.95), 2),
            "mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "min": round(min(latencies), 2) if latencies else 0.0,
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
        "metrics": {
            "all": metrics_for(records),
            "semantic_only": metrics_for(semantic),
            "semantic_en": metrics_for(en_sem),
            "semantic_pt": metrics_for(pt_sem),
            "A_short": metrics_for(cat_a),
            "B_specific": metrics_for(cat_b),
            "C_flow": metrics_for(cat_c),
            "D_exact": metrics_for(cat_d),
            "snippet_hit_pct": snip_pct,
            "snippet_checked_n": len(snip_checked),
        },
        "samples": samples,
        "per_query": records,
    }


def parse_rg_output(stdout: str, corpus_dir: Path) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    seen = set()
    for line in stdout.splitlines():
        m = RG_LINE_RE.match(line)
        if not m:
            continue
        rel = normalize_rel_path(m.group(1), corpus_dir)
        ln = int(m.group(2))
        if rel in seen:
            continue
        seen.add(rel)
        hits.append({"path": rel, "start_line": ln, "end_line": ln})
        if len(hits) >= 5:
            break
    return hits


def parse_smgrep_regex_output(stdout: str, corpus_dir: Path) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    seen = set()
    for line in stdout.splitlines():
        m = RG_LINE_RE.match(line)
        if not m:
            continue
        rel = normalize_rel_path(m.group(1), corpus_dir)
        ln = int(m.group(2))
        if rel in seen:
            continue
        seen.add(rel)
        hits.append({"path": rel, "start_line": ln, "end_line": ln})
        if len(hits) >= 5:
            break
    return hits


def parse_ck_jsonl(stdout: str, corpus_dir: Path) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        span = obj.get("span") or {}
        hits.append(
            {
                "path": normalize_rel_path(obj.get("file", ""), corpus_dir),
                "start_line": span.get("line_start"),
                "end_line": span.get("line_end"),
                "score": obj.get("score"),
            }
        )
    return hits


def parse_mgrep_plain(stdout: str, corpus_dir: Path) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        m = MGREP_LINE_RE.match(line.strip())
        if not m:
            continue
        hits.append(
            {
                "path": normalize_rel_path(m.group(1), corpus_dir),
                "start_line": int(m.group(2)) if m.group(2) else None,
                "end_line": int(m.group(3)) if m.group(3) else None,
                "match_pct": float(m.group(4)),
            }
        )
    return hits


def benchmark_rg(
    queries: list[dict[str, Any]], corpus: Path, sample_ids: set[str]
) -> dict[str, Any]:
    work = ensure_isolated_copy(corpus, Path("/tmp/bench_whisper_rg"))
    for q in queries[:2]:
        run_cmd(["rg", "-F", "-n", "--no-heading", q["query"], "."], cwd=work)

    records = []
    samples: dict[str, Any] = {}
    for q in queries:
        cmd = ["rg", "-F", "-n", "--no-heading", "--max-count", "3", q["query"], "."]
        rc, stdout, _, ms = run_cmd(cmd, cwd=work)
        hits = parse_rg_output(stdout, work) if rc in (0, 1) else []
        scored = score_query(q, hits)
        records.append({**q, **scored, "latency_ms": round(ms, 2)})
        if q["id"] in sample_ids:
            samples[q["id"]] = {
                "command": f'rg -F -n "{q["query"]}"',
                "latency_ms": round(ms, 2),
                "stdout": "\n".join(stdout.splitlines()[:8]),
            }
    return summarize_tool_records(
        "rg",
        "ripgrep 16.0.0 (-F literal baseline)",
        "local",
        {"index_sec": 0.0, "notes": "No index required"},
        records,
        samples,
    )


def benchmark_smgrep_regex(
    queries: list[dict[str, Any]], corpus: Path, sample_ids: set[str]
) -> dict[str, Any]:
    work = ensure_isolated_copy(corpus, Path("/tmp/bench_whisper_rg"))
    for q in queries[:2]:
        run_cmd(["smgrep", "-r", "-F", "-m", "5", q["query"]], cwd=work)

    records = []
    samples: dict[str, Any] = {}
    for q in queries:
        cmd = ["smgrep", "-r", "-F", "-m", "5", q["query"]]
        rc, stdout, _, ms = run_cmd(cmd, cwd=work)
        hits = parse_smgrep_regex_output(stdout, work) if rc == 0 else []
        scored = score_query(q, hits)
        records.append({**q, **scored, "latency_ms": round(ms, 2)})
        if q["id"] in sample_ids:
            samples[q["id"]] = {
                "command": f'smgrep -r -F -m 5 "{q["query"]}"',
                "latency_ms": round(ms, 2),
                "stdout": "\n".join(stdout.splitlines()[:8]),
            }
    return summarize_tool_records(
        "smgrep-regex",
        "smgrep -r -F (built-in Rust regex)",
        "local",
        {"index_sec": 0.0, "notes": "No index required"},
        records,
        samples,
    )


def benchmark_ck_hybrid(
    queries: list[dict[str, Any]],
    corpus: Path,
    sample_ids: set[str],
    pre_index_sec: float | None,
) -> dict[str, Any]:
    work = ensure_isolated_copy(corpus, Path("/tmp/bench_whisper_ck"))
    ck_marker = work / ".ckignore"
    index_sec = pre_index_sec
    if not ck_marker.exists():
        t0 = time.perf_counter()
        rc, _, stderr, _ = run_cmd(["ck", "--index", str(work)], timeout=1200)
        index_sec = round(time.perf_counter() - t0, 2)
        if rc != 0:
            raise RuntimeError(f"ck --index failed: {stderr[-400:]}")
    elif index_sec is None:
        index_sec = 0.0

    for q in queries[:2]:
        run_cmd(["ck", "--quiet", "--hybrid", "--topk", "5", "--json-v1", q["query"], str(work)])

    records = []
    samples: dict[str, Any] = {}
    for q in queries:
        cmd = [
            "ck",
            "--quiet",
            "--hybrid",
            "--topk",
            "5",
            "--json-v1",
            q["query"],
            str(work),
        ]
        rc, stdout, _, ms = run_cmd(cmd, timeout=60)
        hits = parse_ck_jsonl(stdout, work) if rc == 0 else []
        scored = score_query(q, hits)
        records.append({**q, **scored, "latency_ms": round(ms, 2)})
        if q["id"] in sample_ids:
            _, p_out, _, p_ms = run_cmd(
                ["ck", "--quiet", "--hybrid", "--topk", "5", "--scores", q["query"], str(work)],
                timeout=60,
            )
            samples[q["id"]] = {
                "command": f'ck --hybrid --topk 5 --scores "{q["query"]}"',
                "latency_ms": round(ms, 2),
                "plain_latency_ms": round(p_ms, 2),
                "stdout": "\n".join(p_out.splitlines()[:8]),
            }

    return summarize_tool_records(
        "ck-hybrid",
        "ck 0.8.1 (--hybrid, bge-small CPU)",
        "local",
        {
            "index_sec": index_sec,
            "model": "BAAI/bge-small-en-v1.5",
            "notes": "In-process CLI loads ONNX model per query invocation; embeds .tiktoken & >5MB .ipynb files unless manually ignored.",
        },
        records,
        samples,
    )


def benchmark_smgrep_suite(
    mode: str,
    queries: list[dict[str, Any]],
    corpus: Path,
    sample_ids: set[str],
    run_rerank: bool = False,
    run_lex: bool = False,
) -> dict[str, dict[str, Any]]:
    if mode == "cpu":
        work = ensure_isolated_copy(corpus, Path("/tmp/bench_whisper_cpu"))
        rt = Path("/tmp/bench_rt_cpu")
        model = "mxbai-xsmall"
    else:
        work = ensure_isolated_copy(corpus, Path("/tmp/bench_whisper_gpu"))
        rt = Path("/tmp/bench_rt_gpu")
        model = "embeddinggemma-2-q8-768"

    rt.mkdir(parents=True, exist_ok=True)
    run_cmd(["smgrep", "--runtime-dir", str(rt), "daemon", "stop"])

    vram_mon = VramMonitor()
    vram_idle = vram_mon.baseline_mb
    vram_mon.start()
    idx_rc, idx_out, idx_err, idx_ms = run_cmd(
        [
            "smgrep",
            "--runtime-dir",
            str(rt),
            "--root",
            str(work),
            "index",
            "--force",
            "--json",
            "--model",
            model,
        ],
        timeout=600,
    )
    peak_idx_vram, after_idx_vram = vram_mon.stop()
    if idx_rc != 0:
        raise RuntimeError(f"smgrep index ({model}) failed: {idx_err}\n{idx_out}")

    idx_info = json.loads(idx_out)
    # Warmup
    for q in queries[:2]:
        run_cmd(
            [
                "smgrep",
                "--runtime-dir",
                str(rt),
                "--root",
                str(work),
                "-m",
                "5",
                "--json",
                q["query"],
            ]
        )

    out_results: dict[str, dict[str, Any]] = {}

    # 1-shot run
    records_1shot = []
    samples_1shot: dict[str, Any] = {}
    q_mon = VramMonitor()
    q_mon.start()
    for q in queries:
        cmd = [
            "smgrep",
            "--runtime-dir",
            str(rt),
            "--root",
            str(work),
            "-m",
            "5",
            "--json",
            q["query"],
        ]
        rc, stdout, _, ms = run_cmd(cmd, timeout=60)
        hits = []
        if rc == 0 and stdout.strip().startswith("["):
            for item in json.loads(stdout):
                hits.append(
                    {
                        "path": normalize_rel_path(item["path"], work),
                        "start_line": item.get("start_line"),
                        "end_line": item.get("end_line"),
                        "match_pct": item.get("match_pct"),
                    }
                )
        scored = score_query(q, hits)
        records_1shot.append({**q, **scored, "latency_ms": round(ms, 2)})
        if q["id"] in sample_ids:
            _, p_out, _, p_ms = run_cmd(
                [
                    "smgrep",
                    "--runtime-dir",
                    str(rt),
                    "--root",
                    str(work),
                    "-m",
                    "5",
                    q["query"],
                ],
                timeout=60,
            )
            samples_1shot[q["id"]] = {
                "command": f'smgrep -m 5 "{q["query"]}"',
                "latency_ms": round(ms, 2),
                "plain_latency_ms": round(p_ms, 2),
                "stdout": "\n".join(p_out.splitlines()[:8]),
            }
    peak_q_vram, _ = q_mon.stop()

    key_1shot = "smgrep-cpu" if mode == "cpu" else "smgrep-gpu"
    label_1shot = (
        "smgrep 1-shot CPU (mxbai-xsmall, Apache-2.0)"
        if mode == "cpu"
        else "smgrep 1-shot GPU (EmbeddingGemma 2 Q8_0 768d, Apache-2.0)"
    )
    out_results[key_1shot] = summarize_tool_records(
        key_1shot,
        label_1shot,
        "local",
        {
            "index_sec": round(idx_ms / 1000.0, 2),
            "engine_elapsed_ms": idx_info.get("elapsed_ms"),
            "total_files": idx_info.get("total_files"),
            "total_chunks": idx_info.get("total_chunks"),
            "dimensions": idx_info.get("dimensions"),
            "model": idx_info.get("model"),
            "vram_idle_mb": vram_idle,
            "vram_after_index_mb": after_idx_vram,
            "vram_peak_index_mb": peak_idx_vram,
            "vram_peak_query_mb": peak_q_vram,
        },
        records_1shot,
        samples_1shot,
    )

    if run_rerank:
        for q in queries[:2]:
            run_cmd(
                [
                    "smgrep",
                    "--runtime-dir",
                    str(rt),
                    "--root",
                    str(work),
                    "--rerank",
                    "--snippet",
                    "5",
                    "-m",
                    "5",
                    "--json",
                    q["query"],
                ]
            )
        records_rr = []
        samples_rr: dict[str, Any] = {}
        rr_mon = VramMonitor()
        rr_mon.start()
        for q in queries:
            cmd = [
                "smgrep",
                "--runtime-dir",
                str(rt),
                "--root",
                str(work),
                "--rerank",
                "--snippet",
                "5",
                "-m",
                "5",
                "--json",
                q["query"],
            ]
            rc, stdout, _, ms = run_cmd(cmd, timeout=60)
            hits = []
            if rc == 0 and stdout.strip().startswith("["):
                for item in json.loads(stdout):
                    hits.append(
                        {
                            "path": normalize_rel_path(item["path"], work),
                            "start_line": item.get("start_line"),
                            "end_line": item.get("end_line"),
                            "match_pct": item.get("match_pct"),
                            "snippet": item.get("snippet"),
                        }
                    )
            scored = score_query(q, hits)
            records_rr.append({**q, **scored, "latency_ms": round(ms, 2)})
            if q["id"] in sample_ids:
                _, p_out, _, p_ms = run_cmd(
                    [
                        "smgrep",
                        "--runtime-dir",
                        str(rt),
                        "--root",
                        str(work),
                        "--rerank",
                        "--snippet",
                        "5",
                        "-m",
                        "5",
                        q["query"],
                    ],
                    timeout=60,
                )
                samples_rr[q["id"]] = {
                    "command": f'smgrep --rerank --snippet 5 -m 5 "{q["query"]}"',
                    "latency_ms": round(ms, 2),
                    "plain_latency_ms": round(p_ms, 2),
                    "stdout": "\n".join(p_out.splitlines()[:14]),
                }
        peak_rr_vram, _ = rr_mon.stop()
        out_results["smgrep-rerank"] = summarize_tool_records(
            "smgrep-rerank",
            "smgrep --rerank --snippet 5 GPU (Jina v2 FP16, CC-BY-NC-4.0)",
            "local",
            {
                "index_sec": round(idx_ms / 1000.0, 2),
                "total_files": idx_info.get("total_files"),
                "total_chunks": idx_info.get("total_chunks"),
                "dimensions": idx_info.get("dimensions"),
                "model": f"{idx_info.get('model')} + jina-reranker-v2-base-multilingual (fp16)",
                "vram_idle_mb": vram_idle,
                "vram_peak_query_mb": peak_rr_vram,
            },
            records_rr,
            samples_rr,
        )

    if run_lex:
        for q in queries[:2]:
            run_cmd(
                [
                    "smgrep",
                    "--runtime-dir",
                    str(rt),
                    "--root",
                    str(work),
                    "--lex",
                    "-m",
                    "5",
                    "--json",
                    q["query"],
                ]
            )
        records_lex = []
        samples_lex: dict[str, Any] = {}
        for q in queries:
            cmd = [
                "smgrep",
                "--runtime-dir",
                str(rt),
                "--root",
                str(work),
                "--lex",
                "-m",
                "5",
                "--json",
                q["query"],
            ]
            rc, stdout, _, ms = run_cmd(cmd, timeout=60)
            hits = []
            if rc == 0 and stdout.strip().startswith("["):
                for item in json.loads(stdout):
                    hits.append(
                        {
                            "path": normalize_rel_path(item["path"], work),
                            "start_line": item.get("start_line"),
                            "end_line": item.get("end_line"),
                            "match_pct": item.get("match_pct"),
                        }
                    )
            scored = score_query(q, hits)
            records_lex.append({**q, **scored, "latency_ms": round(ms, 2)})
            if q["id"] in sample_ids:
                _, p_out, _, p_ms = run_cmd(
                    [
                        "smgrep",
                        "--runtime-dir",
                        str(rt),
                        "--root",
                        str(work),
                        "--lex",
                        "-m",
                        "5",
                        q["query"],
                    ],
                    timeout=60,
                )
                samples_lex[q["id"]] = {
                    "command": f'smgrep --lex -m 5 "{q["query"]}"',
                    "latency_ms": round(ms, 2),
                    "plain_latency_ms": round(p_ms, 2),
                    "stdout": "\n".join(p_out.splitlines()[:8]),
                }
        out_results["smgrep-lex"] = summarize_tool_records(
            "smgrep-lex",
            "smgrep --lex (BM25 only, zero embedder)",
            "local",
            {
                "index_sec": round(idx_ms / 1000.0, 2),
                "total_files": idx_info.get("total_files"),
                "total_chunks": idx_info.get("total_chunks"),
                "model": "Tantivy BM25 (lexical-only)",
            },
            records_lex,
            samples_lex,
        )

    run_cmd(["smgrep", "--runtime-dir", str(rt), "daemon", "stop"])
    return out_results


def benchmark_mgrep(
    mode: str,
    queries: list[dict[str, Any]],
    corpus: Path,
    sample_ids: set[str],
    mgrep_index_sec: float | None,
) -> dict[str, Any]:
    work = ensure_isolated_copy(corpus, Path("/tmp/bench_whisper_mgrep"))
    index_sec = mgrep_index_sec if mgrep_index_sec is not None else 0.0

    extra = ["--agentic"] if mode == "agentic" else []
    for q in queries[:1]:
        run_cmd(["mgrep", "search", *extra, "-m", "5", q["query"]], cwd=work, timeout=60)

    records = []
    samples: dict[str, Any] = {}
    for q in queries:
        cmd = ["mgrep", "search", *extra, "-m", "5", q["query"]]
        rc, stdout, _, ms = run_cmd(cmd, cwd=work, timeout=60)
        hits = parse_mgrep_plain(stdout, work) if rc == 0 else []
        scored = score_query(q, hits)
        records.append({**q, **scored, "latency_ms": round(ms, 2)})
        if q["id"] in sample_ids:
            samples[q["id"]] = {
                "command": f'mgrep search {" ".join(extra + ["-m", "5"])} "{q["query"]}"'.replace("  ", " "),
                "latency_ms": round(ms, 2),
                "stdout": "\n".join(stdout.splitlines()[:8]),
            }

    key = "mgrep-agentic" if mode == "agentic" else "mgrep-1shot"
    label = (
        "mgrep 0.1.13 (--agentic, Mixedbread Cloud)"
        if mode == "agentic"
        else "mgrep 0.1.13 (1-shot, Mixedbread Cloud)"
    )
    return summarize_tool_records(
        key,
        label,
        "cloud",
        {
            "index_sec": index_sec,
            "notes": "Requires Mixedbread authentication and uploading repository files to cloud store.",
        },
        records,
        samples,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SMGrep benchmark runner on openai/whisper")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--corpus", type=Path, default=Path("/tmp/bench_whisper"))
    parser.add_argument(
        "--tools",
        type=str,
        default="rg,smgrep-regex,ck-hybrid,smgrep-cpu,smgrep-gpu",
        help="Comma-separated tool keys to run and merge into output JSON.",
    )
    parser.add_argument("--ck-index-sec", type=float, default=None)
    parser.add_argument("--mgrep-index-sec", type=float, default=None)
    parser.add_argument("--sample-ids", type=str, default="q02,q17,q22,q38")
    args = parser.parse_args()

    payload = json.loads(args.queries.read_text(encoding="utf-8"))
    queries: list[dict[str, Any]] = payload["queries"]
    selected = [t.strip() for t in args.tools.split(",") if t.strip()]
    sample_ids = {s.strip() for s in args.sample_ids.split(",") if s.strip()}

    if args.output.exists():
        results = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        results = {"results": {}}

    gpu_info = read_gpu_info()
    bench_meta = results.setdefault("benchmark", {})
    bench_meta.update(
        {
            "corpus": payload.get("corpus"),
            "commit": payload.get("commit"),
            "query_count": len(queries),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hardware": {
                "platform": platform.platform(),
                "cpu": platform.processor() or os.uname().machine,
                "cpu_cores": os.cpu_count(),
                **gpu_info,
            },
        }
    )

    tool_map = results.setdefault("results", {})

    def flush_results() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if "rg" in selected:
        tool_map["rg"] = benchmark_rg(queries, args.corpus, sample_ids)
        flush_results()
    if "smgrep-regex" in selected:
        tool_map["smgrep-regex"] = benchmark_smgrep_regex(queries, args.corpus, sample_ids)
        flush_results()
    if "ck-hybrid" in selected:
        tool_map["ck-hybrid"] = benchmark_ck_hybrid(
            queries, args.corpus, sample_ids, args.ck_index_sec
        )
        flush_results()
    if "smgrep-cpu" in selected:
        tool_map.update(
            benchmark_smgrep_suite("cpu", queries, args.corpus, sample_ids, run_rerank=False)
        )
        flush_results()
    if "smgrep-gpu" in selected or "smgrep-rerank" in selected or "smgrep-lex" in selected:
        tool_map.update(
            benchmark_smgrep_suite(
                "gpu",
                queries,
                args.corpus,
                sample_ids,
                run_rerank=("smgrep-rerank" in selected),
                run_lex=("smgrep-lex" in selected),
            )
        )
        flush_results()
    if "mgrep-1shot" in selected:
        tool_map["mgrep-1shot"] = benchmark_mgrep(
            "1shot", queries, args.corpus, sample_ids, args.mgrep_index_sec
        )
        flush_results()
    if "mgrep-agentic" in selected:
        tool_map["mgrep-agentic"] = benchmark_mgrep(
            "agentic", queries, args.corpus, sample_ids, args.mgrep_index_sec
        )
        flush_results()

    flush_results()
    print(f"Saved benchmark results ({list(tool_map.keys())}) -> {args.output}")


if __name__ == "__main__":
    main()
