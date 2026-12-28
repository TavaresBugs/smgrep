#!/usr/bin/env python3
"""
Unified SMGrep benchmark runner in benchmarks/.

Subcommands (Phase 1 mechanical harness — no agent runner):
  density   Measure static file/function/container density (NO index, NO search).
  setup     Clone/checkout pinned benchmark repos declared in a suite JSON.
  validate  Validate suite schema, SHA-256, symbol leaks, and AST gold spans.
  eval      Run mechanical eval across mcp-cli-24576 and brief.
  compare   Diff a candidate summary JSON against a saved baseline JSON.
  legacy    Run the original Whisper retrieval benchmark (--corpus/--tools).

Legacy Whisper flags (e.g. --corpus ... --tools ...) remain supported directly.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import re
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUERIES = ROOT / "benchmarks" / "queries.json"
DEFAULT_OUTPUT = ROOT / "benchmarks" / "results.json"
DEFAULT_REPOS_DIR = Path("/tmp/smgrep-bench-repos")
DEFAULT_CANDIDATES_DIR = Path("/tmp/smgrep-bench-candidates")

SUITE_SCHEMA = "smgrep-bench-suite-v1"
QUERY_STYLES = ("conversational", "behavior", "keywords", "bug_symptom")
MAX_BEHAVIOR_WORDS = 20
MAX_BUG_SYMPTOM_WORDS = 25
KEYWORDS_WORD_RANGE = (4, 7)
OUTCOME_ORDER = (
    "ok_full",
    "cut_partial",
    "ref_only",
    "wrong_span",
    "retrieval_miss",
    "tool_error",
)
DEFAULT_SURFACES = ("mcp-cli-24576", "brief")
COMMAND_CHECK_KINDS = ("outline", "symbol", "regex", "chain")
MCP_CLI_BUDGETS = {"mcp-cli-24576": 24576}

CODE_EXTENSIONS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".rs",
    ".go",
    ".java",
    ".kt",
    ".cs",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".rb",
    ".php",
}
SKIP_WALK_DIRS = {
    ".git",
    ".smgrep",
    "node_modules",
    "vendor",
    "dist",
    "build",
    "target",
    ".venv",
    "__pycache__",
    ".next",
    "coverage",
}
TEST_OR_DOC_SEGMENTS = {
    "test",
    "tests",
    "__tests__",
    "spec",
    "specs",
    "fixture",
    "fixtures",
    "testdata",
    "examples",
    "example",
    "docs",
    "docs_src",
    "doc",
    "benches",
    "bench",
    "benchmarks",
    "migrations",
    "generated",
}
MAX_INSPECT_FILE_BYTES = 2 * 1024 * 1024
OUTLINE_BATCH_SIZE = 50
SUBCOMMANDS = (
    "density",
    "setup",
    "validate",
    "eval",
    "dump-candidates",
    "replay",
    "compare",
    "chart-data",
    "legacy",
)

MGREP_LINE_RE = re.compile(
    r"^\.?/?([^\s:(]+?)(?::(\d+)-(\d+))?\s+\(([0-9.]+)%\s+match\)\s*$"
)
SMGREP_PLAIN_RE = re.compile(
    r"^\.?/?([^\s:(]+?)(?::(\d+)-(\d+))?\s+\(([0-9.]+)%\s+match\)\s*$"
)
RG_LINE_RE = re.compile(r"^\.?/?([^:]+):(\d+):(.*)$")
SNIPPET_LINE_NO_RE = re.compile(r"^\s*(\d+)\s*\|", re.MULTILINE)
NUMBERED_LINE_RE = re.compile(r"^\s*(\d+)\s*\|(.*)$")
FENCE_RE = re.compile(r"^(`{3,})(.*)$")
BLOCK_HEADER_RE = re.compile(r"^\.?/?([^\s:]+):(\d+)-(\d+)\b(.*)$")
TAG_RE = re.compile(r"\[([^\]]+)\]")
MATCHED_RANGE_RE = re.compile(r"\[matched\s+([^\]]+)\]")
RANGE_PAIR_RE = re.compile(r"(\d+)-(\d+)")
OTHER_FUNC_RE = re.compile(r"^\s+(\S+)\s+(\d+)-(\d+)\s*$")
OUTLINE_HEADER_RE = re.compile(r"^\.?/?([^\s]+)\s+\((\d+)\s+symbols?\)\s*$")
OUTLINE_ROW_RE = re.compile(r"^\s*(\d+)-(\d+)\s*\|\s*(.*)$")
REGEX_FILE_HEADER_RE = re.compile(r"^\.?/?([^\s]+)\s+\((\d+)\s+match(?:es)?\)\s*$")
CHAIN_SECTION_RE = re.compile(r"^\[(\d+)/(\d+)\]\s+(.*)$", re.MULTILINE)
GO_RECEIVER_RE = re.compile(r"^func\s*\(\s*(?:\w+\s+)?\*?([A-Za-z_]\w*)")
RUST_IMPL_FOR_RE = re.compile(r"\bimpl\b(?:<[^>]*>)?\s+.*?\bfor\s+([A-Za-z_][\w:]*)")
RUST_IMPL_PLAIN_RE = re.compile(r"\bimpl\b(?:<[^>]*>)?\s+([A-Za-z_][\w:]*)")

BRIEF_MORE_HDR = "# More candidates, code not shown"
BRIEF_OTHER_HDR = "# Other functions in shown files"
BRIEF_CHECK_NOTE = "Check: ranking is a guess."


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


def legacy_main(argv: list[str] | None = None) -> None:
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
    args = parser.parse_args(argv)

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


# ---------------------------------------------------------------------------
# Phase 1 unified mechanical benchmark (no agent runner)
# ---------------------------------------------------------------------------


def clean_smgrep_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SMGREP_")}
    if extra:
        env.update(extra)
    return env


def run_cmd_env(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 180,
) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return proc.returncode, proc.stdout, proc.stderr, elapsed_ms
    except subprocess.TimeoutExpired:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return 124, "", f"timeout after {timeout}s", elapsed_ms


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_binary_sha256(binary_cmd: str) -> str | None:
    cand = Path(binary_cmd)
    if cand.is_file():
        return sha256_file(cand.resolve())
    found = shutil.which(binary_cmd)
    if found:
        return sha256_file(Path(found).resolve())
    return None


def suite_sha_path(suite_path: Path) -> Path:
    return suite_path.with_suffix(".sha256")


def verify_suite_sha(suite_path: Path, required: bool = False) -> tuple[str, bool, str | None]:
    actual = sha256_file(suite_path)
    sha_file = suite_sha_path(suite_path)
    if not sha_file.exists():
        if required:
            return actual, False, f"missing SHA-256 lock file: {sha_file}"
        return actual, True, None
    first = sha_file.read_text(encoding="utf-8").strip().split()
    if not first:
        return actual, False, f"empty SHA-256 lock file: {sha_file}"
    expected = first[0]
    if actual != expected:
        return actual, False, f"SHA-256 mismatch for {suite_path.name}: {actual} != {expected}"
    return actual, True, None


def git_head(repo_dir: Path) -> str:
    rc, out, _, _ = run_cmd_env(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], timeout=15)
    return out.strip() if rc == 0 else ""


def is_test_filename(name: str) -> bool:
    low = name.lower()
    if low.startswith("test_") and low.endswith(".py"):
        return True
    if low.endswith(("_test.py", "_test.go", "_test.rs", "_spec.rb")):
        return True
    if re.search(r"\.(test|spec)\.(ts|tsx|js|jsx|mjs|cjs)$", low):
        return True
    if re.search(r"(^test.*|.*tests?)\.(java|kt|cs)$", low):
        return True
    return False


def is_prod_code_path(rel_path: str) -> bool:
    p = Path(rel_path)
    if any(part.lower() in TEST_OR_DOC_SEGMENTS for part in p.parts[:-1]):
        return False
    return not is_test_filename(p.name)


def list_code_files(repo_dir: Path) -> list[str]:
    rels: list[str] = []
    rc, out, _, _ = run_cmd_env(["git", "-C", str(repo_dir), "ls-files"], timeout=30)
    if rc == 0 and out.strip():
        candidates = out.splitlines()
    else:
        candidates = []
        for dirpath, dirnames, filenames in os.walk(repo_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_WALK_DIRS)
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                candidates.append(str(full.relative_to(repo_dir)).replace("\\", "/"))
    for raw in candidates:
        rel = raw.strip().replace("\\", "/")
        if not rel:
            continue
        p = Path(rel)
        if p.suffix.lower() not in CODE_EXTENSIONS:
            continue
        if any(part in SKIP_WALK_DIRS for part in p.parts[:-1]):
            continue
        full = repo_dir / rel
        if not full.is_file() or full.is_symlink():
            continue
        try:
            if full.stat().st_size > MAX_INSPECT_FILE_BYTES:
                continue
        except OSError:
            continue
        rels.append(rel)
    return sorted(set(rels))


def read_file_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def extract_outlines_no_daemon(
    binary: str, repo_dir: Path, rel_paths: list[str], batch_size: int = OUTLINE_BATCH_SIZE
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    outlines: dict[str, list[dict[str, Any]]] = {}
    warnings: list[str] = []
    env = clean_smgrep_env()

    def parse_outline_payload(raw: str, requested: list[str]) -> bool:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return False
        if isinstance(data, list):
            if data and isinstance(data[0], dict) and "symbols" in data[0]:
                for item in data:
                    rel = normalize_rel_path(str(item.get("path", "")), repo_dir)
                    syms = item.get("symbols")
                    if rel and isinstance(syms, list):
                        outlines[rel] = syms
                return True
            if len(requested) == 1 and (not data or "start_line" in data[0]):
                outlines[requested[0]] = data
                return True
        elif isinstance(data, dict) and "symbols" in data:
            rel = normalize_rel_path(str(data.get("path", requested[0])), repo_dir)
            syms = data.get("symbols")
            if rel and isinstance(syms, list):
                outlines[rel] = syms
            return True
        return False

    for i in range(0, len(rel_paths), batch_size):
        batch = rel_paths[i : i + batch_size]
        cmd = [binary, "--no-daemon", "--root", str(repo_dir), "outline", "--json", *batch]
        rc, stdout, stderr, _ = run_cmd_env(cmd, cwd=repo_dir, env=env, timeout=120)
        if rc == 0 and parse_outline_payload(stdout, batch):
            continue
        for rel in batch:
            one_cmd = [binary, "--no-daemon", "--root", str(repo_dir), "outline", "--json", rel]
            o_rc, o_out, o_err, _ = run_cmd_env(one_cmd, cwd=repo_dir, env=env, timeout=60)
            if o_rc == 0 and parse_outline_payload(o_out, [rel]):
                continue
            warnings.append(f"outline failed for {rel}: {(o_err or o_out).strip()[:160]}")
    return outlines, warnings


def normalize_impl_target(sym: dict[str, Any]) -> str | None:
    sig = str(sym.get("signature") or sym.get("name") or "").strip()
    if not sig:
        return None
    first_line = sig.splitlines()[0].strip()
    m = RUST_IMPL_FOR_RE.search(first_line)
    if m:
        return m.group(1).split("::")[-1]
    m = RUST_IMPL_PLAIN_RE.search(first_line)
    if m:
        return m.group(1).split("::")[-1]
    raw_name = str(sym.get("name") or "").strip()
    return raw_name.split("::")[-1] if raw_name else None


def extract_go_receiver(sym: dict[str, Any]) -> str | None:
    sig = str(sym.get("signature") or "").strip()
    if not sig:
        return None
    m = GO_RECEIVER_RE.match(sig)
    return m.group(1) if m else None


def inspect_repo_density(name: str, repo_dir: Path, binary: str) -> dict[str, Any]:
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"candidate repo directory not found: {repo_dir}")
    had_smgrep = (repo_dir / ".smgrep").exists()
    commit = git_head(repo_dir)
    all_code = list_code_files(repo_dir)
    prod_code = [r for r in all_code if is_prod_code_path(r)]

    prod_loc = 0
    files_ge_500 = 0
    files_ge_1000 = 0
    max_file_lines = 0
    max_file_path = ""
    for rel in prod_code:
        nlines = len(read_file_lines(repo_dir / rel))
        prod_loc += nlines
        if nlines >= 500:
            files_ge_500 += 1
        if nlines >= 1000:
            files_ge_1000 += 1
        if nlines > max_file_lines:
            max_file_lines = nlines
            max_file_path = rel

    outlines, warnings = extract_outlines_no_daemon(binary, repo_dir, prod_code)
    if not had_smgrep and (repo_dir / ".smgrep").exists():
        raise RuntimeError(f"outline unexpectedly created .smgrep/ in {repo_dir}")

    fns_total = 0
    fns_le_50 = 0
    fns_51_150 = 0
    fns_gt_150 = 0
    fns_gt_300 = 0
    max_fn_lines = 0
    max_fn_label = ""
    containers: dict[tuple[str, str], set[tuple[int, int, str]]] = {}

    for rel in prod_code:
        syms = outlines.get(rel, [])
        classes = [
            s
            for s in syms
            if s.get("kind") == "class"
            and isinstance(s.get("start_line"), int)
            and isinstance(s.get("end_line"), int)
        ]
        impls = [
            s
            for s in syms
            if s.get("kind") == "impl"
            and isinstance(s.get("start_line"), int)
            and isinstance(s.get("end_line"), int)
        ]
        is_go = rel.endswith(".go")

        for s in syms:
            kind = s.get("kind")
            ss = s.get("start_line")
            se = s.get("end_line")
            sname = str(s.get("name") or "")
            if not isinstance(ss, int) or not isinstance(se, int) or se < ss or ss < 1:
                continue
            if kind in ("function", "method"):
                span = se - ss + 1
                fns_total += 1
                if span <= 50:
                    fns_le_50 += 1
                elif span <= 150:
                    fns_51_150 += 1
                else:
                    fns_gt_150 += 1
                if span > 300:
                    fns_gt_300 += 1
                if span > max_fn_lines:
                    max_fn_lines = span
                    max_fn_label = f"{rel}:{sname}"

            if kind == "method":
                enc_classes = [
                    c for c in classes if c["start_line"] <= ss and se <= c["end_line"]
                ]
                if enc_classes:
                    owner = min(enc_classes, key=lambda c: c["end_line"] - c["start_line"])
                    key = (rel, f"class {owner.get('name', '?')}")
                    containers.setdefault(key, set()).add((ss, se, sname))
                    continue
                enc_impls = [
                    im for im in impls if im["start_line"] <= ss and se <= im["end_line"]
                ]
                if enc_impls:
                    owner = min(enc_impls, key=lambda im: im["end_line"] - im["start_line"])
                    target = normalize_impl_target(owner)
                    if target:
                        key = (rel, f"impl {target}")
                        containers.setdefault(key, set()).add((ss, se, sname))
                        continue
                if is_go:
                    recv = extract_go_receiver(s)
                    if recv:
                        parent = str(Path(rel).parent).replace("\\", "/")
                        key = (parent, f"type {recv}")
                        containers.setdefault(key, set()).add((ss, se, sname))

    c_ge_10 = sum(1 for methods in containers.values() if len(methods) >= 10)
    c_ge_20 = sum(1 for methods in containers.values() if len(methods) >= 20)
    max_methods = 0
    max_methods_label = ""
    for (loc, label), methods in containers.items():
        if len(methods) > max_methods:
            max_methods = len(methods)
            max_methods_label = f"{loc} ({label})"

    return {
        "name": name,
        "path": str(repo_dir),
        "commit": commit,
        "total_code_files": len(all_code),
        "prod_code_files": len(prod_code),
        "prod_loc": prod_loc,
        "files_ge_500": files_ge_500,
        "files_ge_1000": files_ge_1000,
        "max_file_lines": max_file_lines,
        "max_file_path": max_file_path,
        "fns_total": fns_total,
        "fns_le_50": fns_le_50,
        "fns_51_150": fns_51_150,
        "fns_gt_150": fns_gt_150,
        "fns_gt_300": fns_gt_300,
        "max_fn_lines": max_fn_lines,
        "max_fn_label": max_fn_label,
        "containers_total": len(containers),
        "containers_ge_10_methods": c_ge_10,
        "containers_ge_20_methods": c_ge_20,
        "max_methods": max_methods,
        "max_methods_label": max_methods_label,
        "outline_warnings": len(warnings),
    }


def cmd_density(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks/run.py density",
        description="Inspect candidate repo density using static line counts + --no-daemon outline only.",
    )
    parser.add_argument("--candidates-dir", type=Path, default=None)
    parser.add_argument(
        "--repo",
        action="append",
        default=[],
        help="Explicit repo spec NAME=PATH (repeatable).",
    )
    parser.add_argument("--binary", type=str, default="smgrep")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    targets: list[tuple[str, Path]] = []
    for spec in args.repo:
        if "=" not in spec:
            parser.error(f"--repo expects NAME=PATH, got: {spec}")
        name, raw_path = spec.split("=", 1)
        targets.append((name.strip(), Path(raw_path.strip())))

    if args.candidates_dir is not None:
        if not args.candidates_dir.is_dir():
            print(f"Error: candidates dir not found: {args.candidates_dir}", file=sys.stderr)
            return 1
        for child in sorted(args.candidates_dir.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                targets.append((child.name, child))

    if not targets:
        if DEFAULT_CANDIDATES_DIR.is_dir():
            for child in sorted(DEFAULT_CANDIDATES_DIR.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    targets.append((child.name, child))
        if not targets:
            print("Error: no candidate repos supplied (use --candidates-dir or --repo NAME=PATH)", file=sys.stderr)
            return 1

    rows = [inspect_repo_density(name, path, args.binary) for name, path in targets]

    print(
        "| Repo | Commit | Total Files | Prod Files | Prod LOC | Files >=500L | Files >=1000L | Fns Total | Fns <=50L | Fns 51-150L | Fns >150L | Fns >300L | Containers >=10m | Containers >=20m | Max File | Max Fn | Max Methods |"
    )
    print(
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |"
    )
    for r in rows:
        print(
            f"| `{r['name']}` | `{r['commit'][:8]}` | {r['total_code_files']} | {r['prod_code_files']} "
            f"| {r['prod_loc']} | {r['files_ge_500']} | {r['files_ge_1000']} | {r['fns_total']} "
            f"| {r['fns_le_50']} | {r['fns_51_150']} | {r['fns_gt_150']} | {r['fns_gt_300']} "
            f"| {r['containers_ge_10_methods']} | {r['containers_ge_20_methods']} "
            f"| {r['max_file_lines']}L (`{r['max_file_path']}`) "
            f"| {r['max_fn_lines']}L (`{r['max_fn_label']}`) "
            f"| {r['max_methods']} (`{r['max_methods_label']}`) |"
        )
    warn_total = sum(r["outline_warnings"] for r in rows)
    if warn_total:
        print(f"\nOutline warnings: {warn_total} file(s) skipped across candidates.", file=sys.stderr)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"candidates": rows}, indent=2), encoding="utf-8")
        print(f"\nSaved density report -> {args.out}")
    return 0


def cmd_setup(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks/run.py setup",
        description="Clone and checkout pinned benchmark repositories declared in a suite JSON.",
    )
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS_DIR)
    args = parser.parse_args(argv)

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    repos: dict[str, dict[str, Any]] = suite.get("repos", {})
    if not repos:
        print("Error: suite has no repos entries", file=sys.stderr)
        return 1

    args.repos_dir.mkdir(parents=True, exist_ok=True)
    for name, info in repos.items():
        url = info["url"]
        commit = info["commit"]
        dest = args.repos_dir / name
        if not dest.exists():
            print(f"Cloning {name} from {url}...")
            rc, _, err, _ = run_cmd_env(["git", "clone", "--no-checkout", url, str(dest)], timeout=600)
            if rc != 0:
                print(f"Error cloning {name}: {err}", file=sys.stderr)
                return 1
        head = git_head(dest)
        has_worktree = any(p.name != ".git" for p in dest.iterdir())
        if head != commit or not has_worktree:
            print(f"Fetching/checking out {name} @ {commit[:12]}...")
            rc, _, err, _ = run_cmd_env(
                ["git", "-C", str(dest), "fetch", "--depth", "1", "origin", commit],
                timeout=300,
            )
            if rc != 0:
                rc2, _, err2, _ = run_cmd_env(["git", "-C", str(dest), "fetch", "origin"], timeout=600)
                if rc2 != 0:
                    print(f"Error fetching {name}: {err}\n{err2}", file=sys.stderr)
                    return 1
            rc, _, err, _ = run_cmd_env(
                ["git", "-C", str(dest), "checkout", "--detach", "--force", commit],
                timeout=120,
            )
            if rc != 0:
                print(f"Error checking out {name}@{commit}: {err}", file=sys.stderr)
                return 1
            rc, _, err, _ = run_cmd_env(["git", "-C", str(dest), "reset", "--hard", commit], timeout=60)
            if rc != 0:
                print(f"Error resetting {name}@{commit}: {err}", file=sys.stderr)
                return 1
        if (dest / ".smgrep").exists():
            print(f"Error: source repo {dest} contains .smgrep/ — keep source repos clean", file=sys.stderr)
            return 1
        print(f"Ready: {name} @ {git_head(dest)[:12]} ({dest})")
    return 0


def symbol_leak_patterns(symbol: str) -> list[str]:
    candidates: list[str] = []
    parts = [symbol]
    if "." in symbol:
        parts.append(symbol.rsplit(".", 1)[-1])
    if "::" in symbol:
        parts.append(symbol.rsplit("::", 1)[-1])
    for part in parts:
        clean = part.strip()
        if len(clean) >= 3 and clean not in candidates:
            candidates.append(clean)
        stripped = clean.lstrip("_")
        if len(stripped) >= 3 and stripped not in candidates:
            candidates.append(stripped)
    return candidates


def check_symbol_leak(symbol: str, query_text: str) -> list[str]:
    leaks: list[str] = []
    for cand in symbol_leak_patterns(symbol):
        if re.search(rf"\b{re.escape(cand)}\b", query_text, re.IGNORECASE):
            leaks.append(cand)
    return leaks


def validate_suite_data(
    suite_path: Path,
    suite: dict[str, Any],
    repos_dir: Path | None,
    binary: str,
    verify_sha: bool = True,
) -> list[str]:
    errors: list[str] = []
    if verify_sha:
        _, sha_ok, sha_msg = verify_suite_sha(suite_path, required=False)
        if not sha_ok and sha_msg:
            errors.append(sha_msg)

    if suite.get("schema") != SUITE_SCHEMA:
        errors.append(f"invalid schema: expected {SUITE_SCHEMA!r}, got {suite.get('schema')!r}")

    repos = suite.get("repos")
    targets = suite.get("targets")
    checks = suite.get("command_checks")
    if not isinstance(repos, dict) or not repos:
        errors.append("suite.repos must be a non-empty object")
        return errors
    if not isinstance(targets, list) or not targets:
        errors.append("suite.targets must be a non-empty list")
        return errors
    if not isinstance(checks, list):
        errors.append("suite.command_checks must be a list")
        return errors

    seen_ids: set[str] = set()
    outline_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    repo_on_disk: dict[str, Path] = {}

    if repos_dir is not None:
        for rname, rinfo in repos.items():
            rdir = repos_dir / rname
            if not rdir.is_dir():
                continue
            repo_on_disk[rname] = rdir
            head = git_head(rdir)
            if head and head != rinfo.get("commit"):
                errors.append(f"repo {rname}: HEAD {head} != pinned {rinfo.get('commit')}")
            if (rdir / ".smgrep").exists():
                errors.append(f"repo {rname}: unexpected .smgrep/ present in {rdir}")

    # Group files needing outline validation per repo
    files_by_repo: dict[str, set[str]] = {}
    for t in targets:
        rname = t.get("repo")
        rel = t.get("file")
        if rname in repo_on_disk and isinstance(rel, str):
            files_by_repo.setdefault(rname, set()).add(rel)

    for rname, rels in files_by_repo.items():
        rdir = repo_on_disk[rname]
        existing = [r for r in sorted(rels) if (rdir / r).is_file()]
        if existing:
            outlines, warns = extract_outlines_no_daemon(binary, rdir, existing)
            for w in warns:
                errors.append(f"repo {rname}: {w}")
            for r, syms in outlines.items():
                outline_cache[(rname, r)] = syms

    for idx, t in enumerate(targets):
        tid = t.get("id")
        if not isinstance(tid, str) or not tid.strip():
            errors.append(f"target[{idx}]: missing id")
            tid = f"target[{idx}]"
        elif tid in seen_ids:
            errors.append(f"{tid}: duplicate target id")
        seen_ids.add(tid)

        rname = t.get("repo")
        if rname not in repos:
            errors.append(f"{tid}: unknown repo {rname!r}")
        rel = t.get("file")
        sym = t.get("symbol")
        sl = t.get("start_line")
        el = t.get("end_line")
        if not isinstance(rel, str) or not rel:
            errors.append(f"{tid}: missing file")
        if not isinstance(sym, str) or not sym:
            errors.append(f"{tid}: missing symbol")
        if not isinstance(sl, int) or not isinstance(el, int) or sl < 1 or el < sl:
            errors.append(f"{tid}: invalid start_line/end_line ({sl}, {el})")

        queries = t.get("queries")
        if not isinstance(queries, dict):
            errors.append(f"{tid}: missing queries dict")
        else:
            for style in QUERY_STYLES:
                qval = queries.get(style)
                if not isinstance(qval, str) or not qval.strip():
                    errors.append(f"{tid}: missing/empty query style {style!r}")
                else:
                    wc = len(qval.split())
                    if style == "behavior" and wc > MAX_BEHAVIOR_WORDS:
                        errors.append(
                            f"{tid} [behavior]: {wc} words exceeds max {MAX_BEHAVIOR_WORDS}: {qval!r}"
                        )
                    elif style == "bug_symptom" and wc > MAX_BUG_SYMPTOM_WORDS:
                        errors.append(
                            f"{tid} [bug_symptom]: {wc} words exceeds max {MAX_BUG_SYMPTOM_WORDS}: {qval!r}"
                        )
                    elif style == "keywords" and not (
                        KEYWORDS_WORD_RANGE[0] <= wc <= KEYWORDS_WORD_RANGE[1]
                    ):
                        errors.append(
                            f"{tid} [keywords]: {wc} words outside {KEYWORDS_WORD_RANGE[0]}..{KEYWORDS_WORD_RANGE[1]}: {qval!r}"
                        )
                    if isinstance(sym, str) and sym:
                        leaks = check_symbol_leak(sym, qval)
                        if leaks:
                            errors.append(
                                f"{tid} [{style}]: symbol leak {leaks} in query {qval!r}"
                            )

        if rname in repo_on_disk and isinstance(rel, str) and isinstance(sl, int) and isinstance(el, int):
            fpath = repo_on_disk[rname] / rel
            if not fpath.is_file():
                errors.append(f"{tid}: target file missing: {rname}/{rel}")
            else:
                total_lines = len(read_file_lines(fpath))
                if el > total_lines:
                    errors.append(f"{tid}: end_line {el} > file total_lines {total_lines}")
                crit = t.get("critical_lines")
                if crit is not None:
                    for span in crit:
                        if (
                            not isinstance(span, list)
                            or len(span) != 2
                            or not all(isinstance(x, int) for x in span)
                            or span[0] < sl
                            or span[1] > el
                            or span[1] < span[0]
                        ):
                            errors.append(f"{tid}: invalid critical_lines span {span} (outside {sl}-{el})")
                if isinstance(sym, str) and sym:
                    syms = outline_cache.get((rname, rel), [])
                    matched = any(
                        s.get("name") == sym
                        and s.get("start_line") == sl
                        and s.get("end_line") == el
                        for s in syms
                    )
                    if not matched:
                        near = [
                            f"{s.get('name')}@{s.get('start_line')}-{s.get('end_line')}"
                            for s in syms
                            if s.get("name") == sym
                            or (
                                isinstance(s.get("start_line"), int)
                                and isinstance(s.get("end_line"), int)
                                and s["start_line"] <= el
                                and s["end_line"] >= sl
                            )
                        ][:5]
                        errors.append(
                            f"{tid}: outline mismatch for {sym} at {rel}:{sl}-{el} (found: {near})"
                        )

    kinds_by_repo: dict[str, set[str]] = {r: set() for r in repos}
    check_ids: set[str] = set()
    for idx, chk in enumerate(checks):
        cid = chk.get("id")
        if not isinstance(cid, str) or not cid.strip():
            errors.append(f"command_checks[{idx}]: missing id")
            cid = f"check[{idx}]"
        elif cid in check_ids:
            errors.append(f"command_check {cid}: duplicate id")
        check_ids.add(cid)

        rname = chk.get("repo")
        kind = chk.get("kind")
        command = chk.get("command")
        if rname not in repos:
            errors.append(f"command_check {cid}: unknown repo {rname!r}")
        if kind not in COMMAND_CHECK_KINDS:
            errors.append(f"command_check {cid}: invalid kind {kind!r}")
        else:
            if rname in kinds_by_repo:
                kinds_by_repo[rname].add(kind)
        if not isinstance(command, str) or not command.strip():
            errors.append(f"command_check {cid}: missing command")
        elif kind == "chain" and "&&" not in command:
            errors.append(f"command_check {cid}: kind 'chain' must contain '&&'")

    for rname, seen_kinds in kinds_by_repo.items():
        missing = [k for k in COMMAND_CHECK_KINDS if k not in seen_kinds]
        if missing:
            errors.append(f"repo {rname}: missing command_check kinds {missing}")

    return errors


def cmd_validate(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks/run.py validate",
        description="Validate suite schema, SHA-256 lock, symbol leaks, command checks, and AST gold spans.",
    )
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--binary", type=str, default="smgrep")
    parser.add_argument("--write-sha", action="store_true")
    args = parser.parse_args(argv)

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    errors = validate_suite_data(
        args.suite,
        suite,
        args.repos_dir if args.repos_dir.is_dir() else None,
        args.binary,
        verify_sha=not args.write_sha,
    )
    if errors:
        print(f"VALIDATION FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if args.write_sha:
        digest = sha256_file(args.suite)
        sha_path = suite_sha_path(args.suite)
        sha_path.write_text(f"{digest}  {args.suite.name}\n", encoding="utf-8")
        print(f"Wrote {sha_path} ({digest[:12]})")

    repos_n = len(suite.get("repos", {}))
    targets_n = len(suite.get("targets", []))
    checks_n = len(suite.get("command_checks", []))
    print(f"OK: {args.suite} valid ({repos_n} repos, {targets_n} targets, {targets_n * len(QUERY_STYLES)} queries, {checks_n} command checks)")
    return 0


# ---------------------------------------------------------------------------
# Output parsers & scorers (exact match with brief.rs and render.rs)
# ---------------------------------------------------------------------------


def non_blank_line_set(lines: list[str], start: int, end: int) -> set[int]:
    if not lines or start < 1 or end < start:
        return set()
    hi = min(end, len(lines))
    nb = {ln for ln in range(start, hi + 1) if lines[ln - 1].strip()}
    if nb:
        return nb
    return set(range(start, hi + 1))


def _norm_path(raw: str) -> str:
    return raw.strip().replace("\\", "/").removeprefix("./").lstrip("/")


def parse_brief_output(text: str) -> dict[str, Any]:
    printed_lines: dict[str, set[int]] = {}
    ref_ranges: dict[str, list[tuple[int, int]]] = {}
    ref_symbols: dict[str, set[str]] = {}

    stripped = text.split(BRIEF_CHECK_NOTE, 1)[0]
    if BRIEF_OTHER_HDR in stripped:
        before_other, other_sec = stripped.split(BRIEF_OTHER_HDR, 1)
    else:
        before_other, other_sec = stripped, ""
    if BRIEF_MORE_HDR in before_other:
        code_sec, more_sec = before_other.split(BRIEF_MORE_HDR, 1)
    else:
        code_sec, more_sec = before_other, ""

    cur_path: str | None = None
    for raw in code_sec.splitlines():
        if not raw.strip():
            continue
        m_num = NUMBERED_LINE_RE.match(raw)
        if m_num and cur_path is not None:
            printed_lines.setdefault(cur_path, set()).add(int(m_num.group(1)))
            continue
        if raw.startswith((" ", "\t", "...")):
            continue
        m_hdr = BLOCK_HEADER_RE.match(raw)
        if m_hdr:
            cur_path = _norm_path(m_hdr.group(1))
            printed_lines.setdefault(cur_path, set())

    for raw in more_sec.splitlines():
        line = raw.strip()
        if not line:
            continue
        m_hdr = BLOCK_HEADER_RE.match(line)
        if not m_hdr:
            continue
        path = _norm_path(m_hdr.group(1))
        lo, hi = int(m_hdr.group(2)), int(m_hdr.group(3))
        rest = m_hdr.group(4)
        ref_ranges.setdefault(path, []).append((lo, hi))
        for matched_txt in MATCHED_RANGE_RE.findall(rest):
            for rs, re_s in RANGE_PAIR_RE.findall(matched_txt):
                ref_ranges.setdefault(path, []).append((int(rs), int(re_s)))
        for tag in TAG_RE.findall(rest):
            tclean = tag.strip()
            if tclean.startswith(("matched ", "full symbol:", "possible forwarder")):
                continue
            ref_symbols.setdefault(path, set()).add(tclean.split()[-1])

    cur_other_file: str | None = None
    for raw in other_sec.splitlines():
        if not raw.strip():
            continue
        if not raw.startswith(" ") and raw.rstrip().endswith(":"):
            cur_other_file = _norm_path(raw.rstrip()[:-1])
        elif cur_other_file is not None:
            m_sym = OTHER_FUNC_RE.match(raw)
            if m_sym:
                ref_symbols.setdefault(cur_other_file, set()).add(m_sym.group(1))
                ref_ranges.setdefault(cur_other_file, []).append(
                    (int(m_sym.group(2)), int(m_sym.group(3)))
                )

    return {
        "printed_lines": printed_lines,
        "ref_ranges": ref_ranges,
        "ref_symbols": ref_symbols,
        "truncated": "[truncated" in text,
    }


def parse_mcp_cli_search_output(text: str) -> dict[str, Any]:
    printed_lines: dict[str, set[int]] = {}
    ref_ranges: dict[str, list[tuple[int, int]]] = {}
    ref_symbols: dict[str, set[str]] = {}

    lines = text.splitlines()
    i = 0
    section_mode = "code"
    cur_other_file: str | None = None
    chain_line_re = re.compile(r"^\[(\d+)/(\d+)\]\s+")

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if chain_line_re.match(raw):
            section_mode = "code"
            cur_other_file = None
            i += 1
            continue
        if stripped == BRIEF_MORE_HDR:
            section_mode = "more"
            cur_other_file = None
            i += 1
            continue
        if stripped == BRIEF_OTHER_HDR:
            section_mode = "other"
            cur_other_file = None
            i += 1
            continue
        if stripped.startswith(BRIEF_CHECK_NOTE):
            section_mode = "done"
            cur_other_file = None
            i += 1
            continue

        if section_mode == "done":
            i += 1
            continue

        if section_mode == "more":
            if not stripped:
                i += 1
                continue
            m_hdr = BLOCK_HEADER_RE.match(stripped)
            if m_hdr:
                path = _norm_path(m_hdr.group(1))
                lo, hi = int(m_hdr.group(2)), int(m_hdr.group(3))
                rest = m_hdr.group(4)
                ref_ranges.setdefault(path, []).append((lo, hi))
                for matched_txt in MATCHED_RANGE_RE.findall(rest):
                    for rs, re_s in RANGE_PAIR_RE.findall(matched_txt):
                        ref_ranges.setdefault(path, []).append((int(rs), int(re_s)))
                for tag in TAG_RE.findall(rest):
                    tclean = tag.strip()
                    if tclean.startswith(("matched ", "full symbol:", "possible forwarder")):
                        continue
                    ref_symbols.setdefault(path, set()).add(tclean.split()[-1])
            i += 1
            continue

        if section_mode == "other":
            if not stripped:
                i += 1
                continue
            if not raw.startswith(" ") and raw.rstrip().endswith(":"):
                cur_other_file = _norm_path(raw.rstrip()[:-1])
            elif cur_other_file is not None:
                m_sym = OTHER_FUNC_RE.match(raw)
                if m_sym:
                    ref_symbols.setdefault(cur_other_file, set()).add(m_sym.group(1))
                    ref_ranges.setdefault(cur_other_file, []).append(
                        (int(m_sym.group(2)), int(m_sym.group(3)))
                    )
            i += 1
            continue

        m_hdr = BLOCK_HEADER_RE.match(stripped)
        if not m_hdr or raw.startswith((" ", "\t")):
            i += 1
            continue
        path = _norm_path(m_hdr.group(1))
        lo, hi = int(m_hdr.group(2)), int(m_hdr.group(3))
        rest = m_hdr.group(4)

        tags = [t.strip() for t in TAG_RE.findall(rest)]
        sym_name: str | None = None
        for tag in tags:
            if not tag.startswith(("full symbol:", "possible forwarder", "matched ")):
                sym_name = tag.split()[-1]
                break

        found_numbered = False
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1

        if j < len(lines) and FENCE_RE.match(lines[j].strip()):
            # Fenced Markdown blocks (symbol, regex, mode-flagged search; skipping sig-only fences).
            while j < len(lines):
                nxt = lines[j].strip()
                if not nxt:
                    j += 1
                    continue
                m_fence = FENCE_RE.match(nxt)
                if not m_fence:
                    break
                fence_len = len(m_fence.group(1))
                close_pat = re.compile(rf"^`{{{fence_len},}}\s*$")
                j += 1
                while j < len(lines) and not close_pat.match(lines[j].strip()):
                    m_num = NUMBERED_LINE_RE.match(lines[j])
                    if m_num:
                        printed_lines.setdefault(path, set()).add(int(m_num.group(1)))
                        found_numbered = True
                    j += 1
                j += 1
        else:
            # Unfenced brief-format lines (default flagless cli search, Option A).
            k = j
            while k < len(lines):
                raw_k = lines[k]
                strip_k = raw_k.strip()
                if not strip_k:
                    k += 1
                    continue
                if (
                    chain_line_re.match(raw_k)
                    or strip_k == BRIEF_MORE_HDR
                    or strip_k == BRIEF_OTHER_HDR
                    or strip_k.startswith(BRIEF_CHECK_NOTE)
                    or FENCE_RE.match(strip_k)
                ):
                    break
                m_num = NUMBERED_LINE_RE.match(raw_k)
                if m_num:
                    printed_lines.setdefault(path, set()).add(int(m_num.group(1)))
                    found_numbered = True
                    k += 1
                    continue
                if raw_k.startswith((" ", "\t", "...")):
                    k += 1
                    continue
                break
            if found_numbered:
                j = k

        if not found_numbered:
            ref_ranges.setdefault(path, []).append((lo, hi))
            if sym_name:
                ref_symbols.setdefault(path, set()).add(sym_name)
        i = j

    return {
        "printed_lines": printed_lines,
        "ref_ranges": ref_ranges,
        "ref_symbols": ref_symbols,
        "truncated": (
            ("[truncated" in text)
            or ("(truncated at line" in text)
            or ("(truncated to byte limit)" in text)
        ),
    }


def _ranges_overlap(a1: int, a2: int, b1: int, b2: int) -> bool:
    return a1 <= b2 and b1 <= a2


def size_bucket(start_line: int, end_line: int) -> str:
    span = end_line - start_line + 1
    if span <= 50:
        return "short"
    if span <= 150:
        return "medium"
    return "long"


def classify_search_outcome(
    parsed: dict[str, Any],
    target: dict[str, Any],
    file_lines: list[str],
    is_error: bool,
) -> dict[str, Any]:
    if is_error:
        return {
            "outcome": "tool_error",
            "critical_ok": False,
            "coverage_pct": 0.0,
            "truncated": bool(parsed.get("truncated", False)),
        }

    path = _norm_path(target["file"])
    sl, el = int(target["start_line"]), int(target["end_line"])
    sym = str(target["symbol"])
    req = non_blank_line_set(file_lines, sl, el)
    shown = parsed.get("printed_lines", {}).get(path, set())
    covered = req & shown
    coverage_pct = round(100.0 * len(covered) / len(req), 2) if req else 0.0

    crit_spans = target.get("critical_lines")
    if crit_spans:
        crit_req: set[int] = set()
        for cs, ce in crit_spans:
            crit_req |= non_blank_line_set(file_lines, int(cs), int(ce))
        critical_ok = bool(crit_req) and crit_req.issubset(shown)
    else:
        critical_ok = bool(req) and covered == req

    if req and covered == req:
        outcome = "ok_full"
    elif len(covered) > 0:
        outcome = "cut_partial"
    else:
        rr = parsed.get("ref_ranges", {}).get(path, [])
        rsyms = parsed.get("ref_symbols", {}).get(path, set())
        sym_tail = sym.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
        if any(_ranges_overlap(a, b, sl, el) for a, b in rr) or (
            not rr and (sym in rsyms or sym_tail in rsyms)
        ):
            outcome = "ref_only"
        elif bool(shown) or bool(rr):
            outcome = "wrong_span"
        else:
            outcome = "retrieval_miss"

    return {
        "outcome": outcome,
        "critical_ok": critical_ok,
        "coverage_pct": coverage_pct,
        "truncated": bool(parsed.get("truncated", False)),
    }


def parse_outline_text(text: str) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m_hdr = OUTLINE_HEADER_RE.match(lines[i].strip())
        if not m_hdr:
            i += 1
            continue
        path = _norm_path(m_hdr.group(1))
        rows = result.setdefault(path, [])
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines):
            m_fence = FENCE_RE.match(lines[j].strip())
            if m_fence:
                fence_len = len(m_fence.group(1))
                close_pat = re.compile(rf"^`{{{fence_len},}}\s*$")
                j += 1
                while j < len(lines) and not close_pat.match(lines[j].strip()):
                    m_row = OUTLINE_ROW_RE.match(lines[j])
                    if m_row:
                        rows.append(
                            {
                                "start_line": int(m_row.group(1)),
                                "end_line": int(m_row.group(2)),
                                "text": m_row.group(3),
                            }
                        )
                    j += 1
                j += 1
        i = j
    return result


def parse_chain_sections(text: str) -> list[tuple[int, int, str, str]]:
    matches = list(CHAIN_SECTION_RE.finditer(text))
    sections: list[tuple[int, int, str, str]] = []
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append((int(m.group(1)), int(m.group(2)), m.group(3).strip(), body))
    return sections


def _norm_expected_range(entry: Any) -> tuple[str, int, int]:
    if isinstance(entry, dict):
        return _norm_path(entry["file"]), int(entry["start_line"]), int(entry["end_line"])
    return _norm_path(str(entry[0])), int(entry[1]), int(entry[2])


def evaluate_command_check(
    check: dict[str, Any],
    text: str,
    is_error: bool,
    cap_bytes: int,
    repo_dir: Path | None,
    elapsed_ms: float = 0.0,
) -> dict[str, Any]:
    kind = check["kind"]
    bytes_len = len(text.encode("utf-8"))
    budget_ok = bytes_len <= cap_bytes
    truncated = ("[truncated" in text) or ("(truncated at line" in text)
    failures: list[str] = []

    if is_error:
        failures.append("tool returned error")
    if not budget_ok:
        failures.append(f"output {bytes_len} bytes exceeds cap {cap_bytes}")

    ok_full = True
    exp_file = _norm_path(check["expected_file"]) if check.get("expected_file") else None

    if not is_error:
        if kind == "outline":
            parsed = parse_outline_text(text)
            if exp_file and exp_file not in parsed:
                failures.append(f"outline missing expected file {exp_file}")
            rows = parsed.get(exp_file, []) if exp_file else [r for rs in parsed.values() for r in rs]
            for entry in check.get("expected_symbols", []):
                if isinstance(entry, str):
                    if not any(re.search(rf"\b{re.escape(entry)}\b", r["text"]) for r in rows):
                        failures.append(f"outline missing symbol {entry}")
                elif isinstance(entry, dict):
                    ename = entry["name"]
                    esl = entry.get("start_line")
                    eel = entry.get("end_line")
                    found = any(
                        re.search(rf"\b{re.escape(ename)}\b", r["text"])
                        and (esl is None or r["start_line"] == esl)
                        and (eel is None or r["end_line"] == eel)
                        for r in rows
                    )
                    if not found:
                        failures.append(f"outline missing symbol {ename} ({esl}-{eel})")

        elif kind == "symbol":
            parsed = parse_mcp_cli_search_output(text)
            ok_full = True
            for raw_rng in check.get("expected_ranges", []):
                rpath, sl, el = _norm_expected_range(raw_rng)
                if repo_dir is not None and (repo_dir / rpath).is_file():
                    req = non_blank_line_set(read_file_lines(repo_dir / rpath), sl, el)
                else:
                    req = set(range(sl, el + 1))
                shown = parsed["printed_lines"].get(rpath, set())
                if not req or not req.issubset(shown):
                    ok_full = False
                    missing_cnt = len(req - shown)
                    failures.append(f"symbol {rpath}:{sl}-{el} incomplete ({missing_cnt} non-blank lines missing)")
            for sub in check.get("expected_substrings", []):
                if sub not in text:
                    failures.append(f"symbol missing substring {sub!r}")

        elif kind == "regex":
            if check.get("expect_zero_hit_fallback"):
                if "0 exact matches for" not in text:
                    failures.append("regex missing zero-hit fallback banner")
                if exp_file and exp_file not in text:
                    failures.append(f"regex zero-hit fallback missing file {exp_file}")
            else:
                parsed = parse_mcp_cli_search_output(text)
                if exp_file:
                    has_file = (
                        exp_file in parsed["printed_lines"]
                        or exp_file in parsed["ref_ranges"]
                        or any(
                            _norm_path(m.group(1)) == exp_file
                            for m in REGEX_FILE_HEADER_RE.finditer(text)
                        )
                    )
                    if not has_file:
                        failures.append(f"regex missing expected file {exp_file}")
                for ln in check.get("expected_lines", []):
                    shown = parsed["printed_lines"].get(exp_file, set()) if exp_file else {
                        x for s in parsed["printed_lines"].values() for x in s
                    }
                    if int(ln) not in shown:
                        failures.append(f"regex missing expected line {ln}")
                for raw_rng in check.get("expected_ranges", []):
                    rpath, sl, el = _norm_expected_range(raw_rng)
                    shown = parsed["printed_lines"].get(rpath, set())
                    if not any(sl <= ln <= el for ln in shown):
                        failures.append(f"regex missing hit in {rpath}:{sl}-{el}")
            for sub in check.get("expected_substrings", []):
                if sub not in text:
                    failures.append(f"regex missing substring {sub!r}")

        elif kind == "chain":
            sections = parse_chain_sections(text)
            expected_n = check.get("expected_sections")
            if expected_n is not None and len(sections) != int(expected_n):
                failures.append(f"chain expected {expected_n} sections, got {len(sections)}")
            allowed_errs = {int(x) for x in check.get("expected_error_sections", [])}
            for sec_idx, _, _, sec_body in sections:
                if sec_body.lstrip().startswith("[error]") and sec_idx not in allowed_errs:
                    failures.append(f"chain section {sec_idx} had unexpected error: {sec_body[:120]}")
            for sym_name in check.get("expected_symbols", []):
                if isinstance(sym_name, str) and sym_name not in text:
                    failures.append(f"chain missing symbol {sym_name!r}")
            parsed_code = parse_mcp_cli_search_output(text)
            for raw_rng in check.get("expected_ranges", []):
                rpath, sl, el = _norm_expected_range(raw_rng)
                if repo_dir is not None and (repo_dir / rpath).is_file():
                    req = non_blank_line_set(read_file_lines(repo_dir / rpath), sl, el)
                else:
                    req = set(range(sl, el + 1))
                shown = parsed_code["printed_lines"].get(rpath, set())
                if not req or not req.issubset(shown):
                    ok_full = False
                    failures.append(f"chain missing full range {rpath}:{sl}-{el}")
            for sub in check.get("expected_substrings", []):
                if sub not in text:
                    failures.append(f"chain missing substring {sub!r}")
    else:
        ok_full = False

    return {
        "id": check["id"],
        "repo": check["repo"],
        "kind": kind,
        "ok": len(failures) == 0,
        "ok_full": (not is_error) and ok_full,
        "budget_ok": budget_ok,
        "truncated": truncated,
        "is_error": is_error,
        "bytes": bytes_len,
        "elapsed_ms": round(elapsed_ms, 2),
        "failures": failures,
    }


class McpCliSession:
    """Newline-delimited stdio JSON-RPC client for `smgrep mcp --toolset cli-hybrid`."""

    def __init__(
        self,
        binary: str,
        runtime_dir: Path,
        work_dir: Path,
        max_bytes: int,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.binary = binary
        self.runtime_dir = runtime_dir
        self.work_dir = work_dir
        self.max_bytes = max_bytes
        self.extra_env = dict(extra_env or {})
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_file: Any = None
        self._next_id = 1

    def __enter__(self) -> "McpCliSession":
        self._stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
        env = clean_smgrep_env({**self.extra_env, "SMGREP_MAX_OUTPUT_BYTES": str(self.max_bytes)})
        self._proc = subprocess.Popen(
            [
                self.binary,
                "--runtime-dir",
                str(self.runtime_dir),
                "--root",
                str(self.work_dir),
                "mcp",
                "--toolset",
                "cli-hybrid",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        init_resp = self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "smgrep-bench", "version": "1.0"},
            },
        )
        if "error" in init_resp:
            raise RuntimeError(f"MCP initialize failed: {init_resp['error']}")
        self._notify("notifications/initialized", {})
        list_resp = self._request("tools/list", {})
        tools = list_resp.get("result", {}).get("tools", [])
        names = sorted(str(t.get("name", "")) for t in tools)
        if names != ["cli", "execute"]:
            raise RuntimeError(f"Expected cli-hybrid tools ['cli', 'execute'], got {names}")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
        if self._stderr_file is not None:
            self._stderr_file.close()
            self._stderr_file = None

    def _send(self, payload: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _read_response(self, req_id: int, timeout: float = 120.0) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        deadline = time.monotonic() + timeout
        fd = self._proc.stdout.fileno()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {"error": {"message": f"timeout waiting for MCP response id={req_id}"}}
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                return {"error": {"message": f"timeout waiting for MCP response id={req_id}"}}
            line = self._proc.stdout.readline()
            if not line:
                return {"error": {"message": "MCP server closed stdout unexpectedly"}}
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") == req_id:
                return msg

    def _request(self, method: str, params: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        return self._read_response(req_id, timeout=timeout)

    def call_cli(self, command: str, timeout: float = 120.0) -> tuple[str, bool, float]:
        t0 = time.perf_counter()
        resp = self._request(
            "tools/call",
            {"name": "cli", "arguments": {"command": command, "root": str(self.work_dir)}},
            timeout=timeout,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if "error" in resp:
            return json.dumps(resp["error"]), True, elapsed_ms
        result = resp.get("result", {})
        is_error = bool(result.get("isError"))
        content = result.get("content", [])
        text = "\n".join(
            str(item.get("text", "")) for item in content if item.get("type") == "text"
        )
        return text, is_error, elapsed_ms


def _escape_dq(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def summarize_search_records(
    records: list[dict[str, Any]], cap_bytes: int | None = None
) -> dict[str, Any]:
    n = len(records)
    counts = {k: 0 for k in OUTCOME_ORDER}
    for r in records:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    pcts = {k: (round(100.0 * counts[k] / n, 2) if n else 0.0) for k in OUTCOME_ORDER}
    byte_vals = [float(r["bytes"]) for r in records]
    lat_vals = [float(r["elapsed_ms"]) for r in records]
    crit_ok = sum(1 for r in records if r.get("critical_ok"))
    truncated_n = sum(1 for r in records if r.get("truncated"))
    budget_viol = (
        sum(1 for r in records if r["bytes"] > cap_bytes) if cap_bytes is not None else 0
    )
    return {
        "n": n,
        "counts": counts,
        "pcts": pcts,
        "critical_ok_pct": round(100.0 * crit_ok / n, 2) if n else 0.0,
        "truncated_count": truncated_n,
        "budget_violations": budget_viol,
        "bytes": {
            "p50": round(percentile(byte_vals, 0.50), 1),
            "p95": round(percentile(byte_vals, 0.95), 1),
            "max": int(max(byte_vals)) if byte_vals else 0,
            "total": int(sum(byte_vals)),
        },
        "latency_ms": {
            "p50": round(percentile(lat_vals, 0.50), 2),
            "p95": round(percentile(lat_vals, 0.95), 2),
            "max": round(max(lat_vals), 2) if lat_vals else 0.0,
        },
    }


def summarize_command_checks(checks: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        passed = sum(1 for c in sub if c["ok"])
        ok_full = sum(1 for c in sub if c.get("ok_full"))
        bvals = [float(c["bytes"]) for c in sub]
        lvals = [float(c["elapsed_ms"]) for c in sub]
        return {
            "n": n,
            "passed": passed,
            "pass_pct": round(100.0 * passed / n, 2) if n else 0.0,
            "ok_full": ok_full,
            "ok_full_pct": round(100.0 * ok_full / n, 2) if n else 0.0,
            "budget_violations": sum(1 for c in sub if not c.get("budget_ok", True)),
            "bytes": {
                "p50": round(percentile(bvals, 0.50), 1),
                "max": int(max(bvals)) if bvals else 0,
            },
            "latency_ms": {
                "p50": round(percentile(lvals, 0.50), 2),
                "p95": round(percentile(lvals, 0.95), 2),
            },
        }

    return {
        "overall": _agg(checks),
        "by_kind": {k: _agg([c for c in checks if c["kind"] == k]) for k in COMMAND_CHECK_KINDS},
    }


def build_surface_summary(
    records: list[dict[str, Any]],
    checks: list[dict[str, Any]],
    styles: list[str],
    repos: list[str],
    cap_bytes: int | None,
) -> dict[str, Any]:
    return {
        "cap_bytes": cap_bytes,
        "overall": summarize_search_records(records, cap_bytes),
        "by_style": {
            st: summarize_search_records([r for r in records if r["style"] == st], cap_bytes)
            for st in styles
        },
        "by_size": {
            sz: summarize_search_records([r for r in records if r["size_bucket"] == sz], cap_bytes)
            for sz in ("short", "medium", "long")
        },
        "by_repo": {
            rn: summarize_search_records([r for r in records if r["repo"] == rn], cap_bytes)
            for rn in repos
        },
        "command_checks": summarize_command_checks(checks) if checks else None,
        "records": records,
        "command_check_records": checks,
    }


def cmd_eval(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks/run.py eval",
        description="Run Phase 1 mechanical benchmark across mcp-cli-24576 and brief.",
    )
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--binary", type=str, default="smgrep")
    parser.add_argument("--surfaces", type=str, default=",".join(DEFAULT_SURFACES))
    parser.add_argument("--styles", type=str, default=",".join(QUERY_STYLES))
    parser.add_argument("--repos", type=str, default="")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--raw-out", type=Path, default=None)
    parser.add_argument("--save-baseline", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--allow-unfrozen", action="store_true")
    parser.add_argument("--keep-worktrees", action="store_true")
    parser.add_argument(
        "--limit-targets",
        type=int,
        default=None,
        help="Evaluate only the first N targets per repo (smoke test only; disallowed with --save-baseline).",
    )
    parser.add_argument(
        "--combine-styles",
        action="store_true",
        help="Send all selected --styles per target in one flagless call (e.g. 4 angles -> 100 searches; disallowed with --save-baseline).",
    )
    parser.add_argument(
        "--skip-command-checks",
        action="store_true",
        help="Skip command_checks (outline/symbol/regex/chain) during eval.",
    )
    parser.add_argument(
        "--eval-both",
        action="store_true",
        help="Run both single-phrase styles (400) and combined 4-phrase queries (100) on the same index/session.",
    )
    parser.add_argument(
        "--all-combinations",
        action="store_true",
        help="Run all non-empty combinations of selected --styles (e.g. 4+6+4+1=15 per target) on the same index/session.",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Extra environment variable passed through clean_smgrep_env (repeatable; e.g. SMGREP_EXP_FUNC_AGG=1).",
    )
    args = parser.parse_args(argv)

    if args.limit_targets is not None:
        if args.limit_targets < 1:
            print("Error: --limit-targets must be >= 1", file=sys.stderr)
            return 1
        if args.save_baseline is not None:
            print("Error: --limit-targets cannot be combined with --save-baseline", file=sys.stderr)
            return 1
    if args.combine_styles and args.save_baseline is not None:
        print("Error: --combine-styles cannot be combined with --save-baseline", file=sys.stderr)
        return 1
    if args.eval_both and (args.save_baseline is not None or args.combine_styles):
        print("Error: --eval-both cannot be combined with --save-baseline or --combine-styles", file=sys.stderr)
        return 1
    if args.all_combinations and (
        args.save_baseline is not None or args.combine_styles or args.eval_both
    ):
        print(
            "Error: --all-combinations cannot be combined with --save-baseline, --combine-styles, or --eval-both",
            file=sys.stderr,
        )
        return 1

    extra_env: dict[str, str] = {}
    for item in args.env:
        if "=" not in item:
            print(f"Error: --env expects KEY=VAL, got {item!r}", file=sys.stderr)
            return 1
        k, v = item.split("=", 1)
        extra_env[k.strip()] = v

    binary_cmd = str(Path(args.binary).resolve()) if Path(args.binary).exists() else args.binary
    binary_sha = resolve_binary_sha256(binary_cmd)

    suite_sha, sha_ok, sha_msg = verify_suite_sha(args.suite, required=not args.allow_unfrozen)
    if not sha_ok and not args.allow_unfrozen:
        print(f"Error: {sha_msg} (pass --allow-unfrozen to override)", file=sys.stderr)
        return 1

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in DEFAULT_SURFACES:
            print(f"Error: unknown surface {s!r} (valid: {DEFAULT_SURFACES})", file=sys.stderr)
            return 1
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    for s in styles:
        if s not in QUERY_STYLES:
            print(f"Error: unknown style {s!r} (valid: {QUERY_STYLES})", file=sys.stderr)
            return 1
    combined_label = f"combined_{len(styles)}"
    combo_specs: list[tuple[int, str, tuple[str, ...]]] = []
    if args.all_combinations:
        for k in range(1, len(styles) + 1):
            for combo in itertools.combinations(styles, k):
                label = combo[0] if k == 1 else "+".join(combo)
                combo_specs.append((k, label, combo))
        eval_styles = [label for _, label, _ in combo_specs]
    else:
        eval_styles = [combined_label] if args.combine_styles else styles

    all_repo_names = list(suite.get("repos", {}).keys())
    selected_repos = (
        [r.strip() for r in args.repos.split(",") if r.strip()]
        if args.repos.strip()
        else all_repo_names
    )

    records_by_surface: dict[str, list[dict[str, Any]]] = {s: [] for s in surfaces}
    combined_records_by_surface: dict[str, list[dict[str, Any]]] = {s: [] for s in surfaces}
    checks_by_surface: dict[str, list[dict[str, Any]]] = {s: [] for s in surfaces}
    stdout_by_surface: dict[str, dict[str, str]] = {s: {} for s in surfaces}
    raw_store: dict[str, Any] = {
        "suite_sha256": suite_sha,
        "binary": binary_cmd,
        "binary_sha256": binary_sha,
        **({"env": extra_env} if extra_env else {}),
        "surfaces": {s: {} for s in surfaces},
    }
    index_meta: dict[str, dict[str, Any]] = {}

    for repo_name in selected_repos:
        repo_info = suite["repos"][repo_name]
        src_dir = args.repos_dir / repo_name
        if not src_dir.is_dir():
            print(f"Error: repo {repo_name} missing at {src_dir}; run setup first", file=sys.stderr)
            return 1
        repo_targets = [t for t in suite["targets"] if t["repo"] == repo_name]
        if args.limit_targets is not None:
            repo_targets = repo_targets[: args.limit_targets]
        repo_checks = [c for c in suite.get("command_checks", []) if c["repo"] == repo_name]
        if not repo_targets:
            continue

        work_dir = Path(tempfile.mkdtemp(prefix=f"smgrep-bench-{repo_name}-"))
        rt_dir = Path(tempfile.mkdtemp(prefix=f"smgrep-rt-{repo_name}-"))
        try:
            shutil.copytree(
                src_dir,
                work_dir,
                dirs_exist_ok=True,
                symlinks=True,
                ignore=shutil.ignore_patterns(".git", ".smgrep"),
            )
            ignores = repo_info.get("ignore") or []
            if ignores:
                ign_path = work_dir / ".smgrepignore"
                existing = ign_path.read_text(encoding="utf-8") if ign_path.exists() else ""
                sep = "\n" if existing and not existing.endswith("\n") else ""
                ign_path.write_text(existing + sep + "\n".join(ignores) + "\n", encoding="utf-8")

            env = clean_smgrep_env(extra_env)
            idx_rc, idx_out, idx_err, idx_ms = run_cmd_env(
                [
                    binary_cmd,
                    "--runtime-dir",
                    str(rt_dir),
                    "--root",
                    str(work_dir),
                    "index",
                    "--force",
                    "--json",
                ],
                cwd=work_dir,
                env=env,
                timeout=900,
            )
            if idx_rc != 0:
                raise RuntimeError(f"smgrep index failed on {repo_name}: {idx_err}\n{idx_out}")
            idx_info = json.loads(idx_out)
            if not idx_info.get("total_files") or not idx_info.get("total_chunks"):
                raise RuntimeError(
                    f"Empty index on {repo_name}: total_files={idx_info.get('total_files')}, "
                    f"total_chunks={idx_info.get('total_chunks')}"
                )
            manifest_path = work_dir / ".smgrep" / "manifest.json"
            manifest_sha = sha256_file(manifest_path) if manifest_path.exists() else ""
            index_meta[repo_name] = {
                "commit": repo_info["commit"],
                "index_sec": round(idx_ms / 1000.0, 2),
                "total_files": idx_info.get("total_files"),
                "total_chunks": idx_info.get("total_chunks"),
                "model": idx_info.get("model"),
                "dimensions": idx_info.get("dimensions"),
            }

            d_rc, _, d_err, _ = run_cmd_env(
                [binary_cmd, "--runtime-dir", str(rt_dir), "--root", str(work_dir), "daemon", "start"],
                cwd=work_dir,
                env=env,
                timeout=120,
            )
            if d_rc != 0:
                raise RuntimeError(f"daemon start failed on {repo_name}: {d_err}")

            file_lines_cache: dict[str, list[str]] = {}
            for t in repo_targets:
                rel = _norm_path(t["file"])
                if rel not in file_lines_cache and (work_dir / rel).is_file():
                    file_lines_cache[rel] = read_file_lines(work_dir / rel)

            warmup_qargs = (
                [str(repo_targets[0]["queries"][st]) for st in styles]
                if args.combine_styles
                else [str(repo_targets[0]["queries"][styles[0]])]
            )
            warmup_cli_cmd = "search " + " ".join(f'"{_escape_dq(q)}"' for q in warmup_qargs)

            for surface in surfaces:
                if surface in MCP_CLI_BUDGETS:
                    cap = MCP_CLI_BUDGETS[surface]
                    with McpCliSession(binary_cmd, rt_dir, work_dir, cap, extra_env=extra_env) as session:
                        for _ in range(2):
                            session.call_cli(warmup_cli_cmd)
                        for t in repo_targets:
                            flines = file_lines_cache.get(_norm_path(t["file"]), [])
                            sb = size_bucket(t["start_line"], t["end_line"])
                            batches = (
                                [
                                    (label, [str(t["queries"][st]) for st in combo])
                                    for _, label, combo in combo_specs
                                ]
                                if args.all_combinations
                                else (
                                    [(combined_label, [str(t["queries"][st]) for st in styles])]
                                    if args.combine_styles
                                    else [(st, [str(t["queries"][st])]) for st in styles]
                                )
                            )
                            if args.eval_both:
                                batches.append((combined_label, [str(t["queries"][st]) for st in styles]))
                            for st_label, qargs in batches:
                                cmd_str = "search " + " ".join(f'"{_escape_dq(q)}"' for q in qargs)
                                text, is_err, ms = session.call_cli(cmd_str)
                                parsed = parse_mcp_cli_search_output(text)
                                scored = classify_search_outcome(parsed, t, flines, is_err)
                                rec = {
                                    "id": t["id"],
                                    "repo": repo_name,
                                    "style": st_label,
                                    **({"k": len(qargs)} if args.all_combinations else {}),
                                    "size_bucket": sb,
                                    "outcome": scored["outcome"],
                                    "critical_ok": scored["critical_ok"],
                                    "coverage_pct": scored["coverage_pct"],
                                    "bytes": len(text.encode("utf-8")),
                                    "elapsed_ms": round(ms, 2),
                                    "truncated": scored["truncated"],
                                }
                                if args.eval_both and st_label == combined_label:
                                    combined_records_by_surface[surface].append(rec)
                                else:
                                    records_by_surface[surface].append(rec)
                                rec_key = f"{t['id']}:{st_label}"
                                stdout_by_surface[surface][rec_key] = text
                                if args.raw_out:
                                    raw_store["surfaces"][surface][rec_key] = {
                                        "command": cmd_str,
                                        "queries": qargs,
                                        "is_error": is_err,
                                        "stdout": text,
                                    }
                        if not args.skip_command_checks:
                            for chk in repo_checks:
                                text, is_err, ms = session.call_cli(chk["command"])
                                ev = evaluate_command_check(chk, text, is_err, cap, work_dir, ms)
                                checks_by_surface[surface].append(ev)
                                if args.raw_out:
                                    raw_store["surfaces"][surface][f"check:{chk['id']}"] = {
                                        "command": chk["command"],
                                        "is_error": is_err,
                                        "stdout": text,
                                    }
                else:
                    for _ in range(2):
                        run_cmd_env(
                            [binary_cmd, "--runtime-dir", str(rt_dir), "--root", str(work_dir), "--", *warmup_qargs],
                            cwd=work_dir,
                            env=env,
                            timeout=120,
                        )
                    for t in repo_targets:
                        flines = file_lines_cache.get(_norm_path(t["file"]), [])
                        sb = size_bucket(t["start_line"], t["end_line"])
                        batches = (
                            [
                                (label, [str(t["queries"][st]) for st in combo])
                                for _, label, combo in combo_specs
                            ]
                            if args.all_combinations
                            else (
                                [(combined_label, [str(t["queries"][st]) for st in styles])]
                                if args.combine_styles
                                else [
                                    (
                                        st,
                                        t["queries"][st]
                                        if isinstance(t["queries"][st], list)
                                        else [str(t["queries"][st])],
                                    )
                                    for st in styles
                                ]
                            )
                        )
                        if args.eval_both:
                            batches.append((combined_label, [str(t["queries"][st]) for st in styles]))
                        for st_label, qargs in batches:
                            rc, stdout, stderr, ms = run_cmd_env(
                                [binary_cmd, "--runtime-dir", str(rt_dir), "--root", str(work_dir), "--", *qargs],
                                cwd=work_dir,
                                env=env,
                                timeout=120,
                            )
                            is_err = rc != 0
                            parsed = (
                                parse_brief_output(stdout)
                                if not is_err
                                else {
                                    "printed_lines": {},
                                    "ref_ranges": {},
                                    "ref_symbols": {},
                                    "truncated": False,
                                }
                            )
                            scored = classify_search_outcome(parsed, t, flines, is_err)
                            rec = {
                                "id": t["id"],
                                "repo": repo_name,
                                "style": st_label,
                                **({"k": len(qargs)} if args.all_combinations else {}),
                                "size_bucket": sb,
                                "outcome": scored["outcome"],
                                "critical_ok": scored["critical_ok"],
                                "coverage_pct": scored["coverage_pct"],
                                "bytes": len(stdout.encode("utf-8")),
                                "elapsed_ms": round(ms, 2),
                                "truncated": scored["truncated"],
                            }
                            if args.eval_both and st_label == combined_label:
                                combined_records_by_surface[surface].append(rec)
                            else:
                                records_by_surface[surface].append(rec)
                            rec_key = f"{t['id']}:{st_label}"
                            stdout_by_surface[surface][rec_key] = stdout
                            if args.raw_out:
                                raw_store["surfaces"][surface][rec_key] = {
                                    "query": qargs,
                                    "is_error": is_err,
                                    "stderr": stderr,
                                    "stdout": stdout,
                                }

            if manifest_sha and manifest_path.exists():
                after_sha = sha256_file(manifest_path)
                if after_sha != manifest_sha:
                    raise RuntimeError(f"manifest.json drifted during eval on {repo_name}: {after_sha} != {manifest_sha}")
        finally:
            run_cmd_env(
                [binary_cmd, "--runtime-dir", str(rt_dir), "daemon", "stop"],
                cwd=work_dir,
                env=clean_smgrep_env(),
                timeout=30,
            )
            shutil.rmtree(rt_dir, ignore_errors=True)
            if not args.keep_worktrees:
                shutil.rmtree(work_dir, ignore_errors=True)

    parity_vs_brief: dict[str, Any] = {}
    if "brief" in stdout_by_surface:
        br_map = stdout_by_surface["brief"]
        for surface in surfaces:
            if surface == "brief":
                continue
            s_map = stdout_by_surface[surface]
            common_keys = sorted(set(br_map) & set(s_map))
            diffs = [
                {
                    "key": k,
                    "brief_bytes": len(br_map[k].encode("utf-8")),
                    "mcp_bytes": len(s_map[k].encode("utf-8")),
                }
                for k in common_keys
                if s_map[k] != br_map[k]
            ]
            parity_vs_brief[surface] = {
                "total": len(common_keys),
                "identical_byte_for_byte": len(common_keys) - len(diffs),
                "diff_count": len(diffs),
                "diff_keys": diffs,
            }

    summary: dict[str, Any] = {
        "schema": "smgrep-bench-summary-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suite": args.suite.name,
        "suite_sha256": suite_sha,
        "binary": binary_cmd,
        "binary_sha256": binary_sha,
        "styles": eval_styles,
        **({"combined_from_styles": styles} if (args.combine_styles or args.eval_both) else {}),
        **(
            {"all_combinations": True, "combination_source_styles": styles}
            if args.all_combinations
            else {}
        ),
        **({"env": extra_env} if extra_env else {}),
        "repos": selected_repos,
        **({"limit_targets": args.limit_targets} if args.limit_targets is not None else {}),
        "index": index_meta,
        "hardware": {
            "platform": platform.platform(),
            "cpu": platform.processor() or os.uname().machine,
            "cpu_cores": os.cpu_count(),
            **read_gpu_info(),
        },
        "surfaces": {
            s: {
                **build_surface_summary(
                    records_by_surface[s],
                    checks_by_surface[s],
                    eval_styles,
                    selected_repos,
                    MCP_CLI_BUDGETS.get(s),
                ),
                **(
                    {
                        "by_k": {
                            str(k): build_surface_summary(
                                [r for r in records_by_surface[s] if r.get("k") == k],
                                [],
                                [lbl for ck, lbl, _ in combo_specs if ck == k],
                                selected_repos,
                                MCP_CLI_BUDGETS.get(s),
                            )
                            for k in range(1, len(styles) + 1)
                        }
                    }
                    if args.all_combinations
                    else {}
                ),
            }
            for s in surfaces
        },
    }
    if args.eval_both:
        summary["combined_surfaces"] = {
            s: build_surface_summary(
                combined_records_by_surface[s],
                [],
                [combined_label],
                selected_repos,
                MCP_CLI_BUDGETS.get(s),
            )
            for s in surfaces
        }
    if parity_vs_brief:
        summary["parity_vs_brief"] = parity_vs_brief
        for surface, pinfo in parity_vs_brief.items():
            print(
                f"Parity {surface} vs brief: "
                f"{pinfo['identical_byte_for_byte']}/{pinfo['total']} identical byte-for-byte "
                f"(diffs={pinfo['diff_count']})"
            )

    exit_code = 0
    if args.baseline:
        base_data = json.loads(args.baseline.read_text(encoding="utf-8"))
        if args.combine_styles:
            summary["vs_single_phrase"] = compare_combined_vs_single(
                base_data, summary, single_styles=styles
            )
        else:
            exit_code = compare_summaries(
                base_data, summary, fail_on_regression=args.fail_on_regression
            )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved summary -> {args.out}")
    if args.save_baseline:
        args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.save_baseline.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved baseline -> {args.save_baseline}")
    if args.raw_out:
        args.raw_out.parent.mkdir(parents=True, exist_ok=True)
        args.raw_out.write_text(json.dumps(raw_store, indent=2), encoding="utf-8")
        print(f"Saved raw output -> {args.raw_out}")

    return exit_code


def compare_combined_vs_single(
    single_summary: dict[str, Any],
    combined_summary: dict[str, Any],
    single_styles: list[str] | None = None,
) -> dict[str, Any]:
    styles = single_styles or list(QUERY_STYLES)
    b_surfs = single_summary.get("surfaces", {})
    c_surfs = combined_summary.get("surfaces", {})
    common = [s for s in DEFAULT_SURFACES if s in b_surfs and s in c_surfs]
    report: dict[str, Any] = {}

    for surf in common:
        bs, cs = b_surfs[surf], c_surfs[surf]
        c_recs = cs.get("records", [])
        b_recs = bs.get("records", [])
        b_by_id: dict[str, dict[str, str]] = {}
        for r in b_recs:
            b_by_id.setdefault(r["id"], {})[r["style"]] = r["outcome"]

        bvals = [float(r["bytes"]) for r in c_recs]
        lvals = [float(r["elapsed_ms"]) for r in c_recs]
        co = cs["overall"]
        n = len(c_recs)
        ok_n = co["counts"]["ok_full"]
        mean_1_100 = 0.0

        improved_targets = 0
        regressed_targets = 0
        tied_targets = 0
        sum_gains = 0.0
        sum_losses = 0.0
        ok_when_none_k1_ok: list[str] = []
        ok_when_some_k1_failed: list[str] = []
        fail_when_some_k1_ok: list[dict[str, Any]] = []
        fail_when_all_k1_ok: list[str] = []
        non_ok_targets: list[dict[str, Any]] = []

        for r in c_recs:
            tid = r["id"]
            st_map = b_by_id.get(tid, {})
            ind_ok = [st for st in styles if st_map.get(st) == "ok_full"]
            ind_fail = [st for st in styles if st_map.get(st) != "ok_full"]
            rate_1 = len(ind_ok) / len(styles) if styles else 0.0
            mean_1_100 += rate_1
            ok_comb = r["outcome"] == "ok_full"
            delta = (1.0 if ok_comb else 0.0) - rate_1
            if delta > 1e-9:
                improved_targets += 1
                sum_gains += delta
            elif delta < -1e-9:
                regressed_targets += 1
                sum_losses += -delta
            else:
                tied_targets += 1

            if ok_comb:
                if not ind_ok:
                    ok_when_none_k1_ok.append(tid)
                elif ind_fail:
                    ok_when_some_k1_failed.append(tid)
            else:
                non_ok_targets.append(
                    {
                        "id": tid,
                        "repo": r["repo"],
                        "size_bucket": r["size_bucket"],
                        "outcome": r["outcome"],
                        "critical_ok": r["critical_ok"],
                        "coverage_pct": r["coverage_pct"],
                        "bytes": r["bytes"],
                    }
                )
                if len(ind_ok) == len(styles):
                    fail_when_all_k1_ok.append(tid)
                elif ind_ok:
                    fail_when_some_k1_ok.append(
                        {
                            "id": tid,
                            "outcome": r["outcome"],
                            "ok_styles": ind_ok,
                            "failed_styles": ind_fail,
                        }
                    )

        vs_each_style: dict[str, Any] = {}
        for st in styles:
            gained_ids = []
            lost_ids = []
            base_ok = 0
            for r in c_recs:
                tid = r["id"]
                b_ok = b_by_id.get(tid, {}).get(st) == "ok_full"
                c_ok = r["outcome"] == "ok_full"
                if b_ok:
                    base_ok += 1
                if c_ok and not b_ok:
                    gained_ids.append(tid)
                elif b_ok and not c_ok:
                    lost_ids.append(tid)
            vs_each_style[st] = {
                "base_ok": base_ok,
                "comb_ok": ok_n,
                "gained": len(gained_ids),
                "lost": len(lost_ids),
                "net": len(gained_ids) - len(lost_ids),
                "gained_ids": gained_ids,
                "lost_ids": lost_ids,
            }

        surf_report = {
            "n_targets": n,
            "ok_full": ok_n,
            "mean_single_phrase_ok_100": round(mean_1_100, 2),
            "outcomes": co["counts"],
            "critical_ok_pct": co["critical_ok_pct"],
            "budget_violations": co.get("budget_violations", 0),
            "by_repo": {k: f"{v['counts']['ok_full']}/{v['n']}" for k, v in cs["by_repo"].items()},
            "by_size": {k: f"{v['counts']['ok_full']}/{v['n']}" for k, v in cs["by_size"].items()},
            "bytes": {
                "mean": round(sum(bvals) / n, 1) if n else 0.0,
                **co["bytes"],
            },
            "latency_ms": {
                "mean": round(sum(lvals) / n, 2) if n else 0.0,
                **co["latency_ms"],
            },
            "vs_mean_single_per_function": {
                "improved_targets": improved_targets,
                "regressed_targets": regressed_targets,
                "tied_targets": tied_targets,
                "sum_gains_100": round(sum_gains, 2),
                "sum_losses_100": round(sum_losses, 2),
                "net_100": round(sum_gains - sum_losses, 2),
                "ok_when_none_k1_ok": ok_when_none_k1_ok,
                "ok_when_some_k1_failed_count": len(ok_when_some_k1_failed),
                "fail_when_some_k1_ok": fail_when_some_k1_ok,
                "fail_when_all_k1_ok": fail_when_all_k1_ok,
            },
            "vs_each_style": vs_each_style,
            "non_ok_targets": non_ok_targets,
        }
        report[surf] = surf_report

        print(f"\n=== Combined ({len(styles)} phrases) Surface: {surf} ===")
        print(
            f"ok_full: {ok_n}/{n} (mean 1-phrase: {mean_1_100:.2f}/100, net: {sum_gains - sum_losses:+.2f}/100) | "
            f"crit_ok: {co['critical_ok_pct']:.2f}% | budget_viol: {co.get('budget_violations', 0)}"
        )
        print("Outcomes:", ", ".join(f"{k}={co['counts'][k]}" for k in OUTCOME_ORDER))
        print(f"By repo: {surf_report['by_repo']} | By size: {surf_report['by_size']}")
        print(
            f"Bytes: mean={surf_report['bytes']['mean']} p50={co['bytes']['p50']} "
            f"p95={co['bytes']['p95']} max={co['bytes']['max']} total={co['bytes']['total']}"
        )
        print(
            f"Latency ms: mean={surf_report['latency_ms']['mean']} p50={co['latency_ms']['p50']} "
            f"p95={co['latency_ms']['p95']} max={co['latency_ms']['max']}"
        )
        print(
            f"Vs 1-phrase mean: improved={improved_targets} (+{sum_gains:.2f}), "
            f"regressed={regressed_targets} (-{sum_losses:.2f}), tied={tied_targets}, "
            f"ok_when_none_k1={ok_when_none_k1_ok}, fail_when_all_k1={fail_when_all_k1_ok}"
        )
        for st in styles:
            vs = vs_each_style[st]
            print(f"  vs {st:14s}: {vs['base_ok']}/100 -> {vs['comb_ok']}/100 (+{vs['gained']} / -{vs['lost']}, net {vs['net']:+d})")

    return report


def _pct_delta(old: float, new: float) -> str:
    if old == 0:
        return "n/a" if new else "0.0%"
    return f"{((new - old) / old) * 100.0:+.1f}%"


def compute_paired_function_ci(
    base_surf: dict[str, Any], cand_surf: dict[str, Any]
) -> list[dict[str, Any]] | None:
    """Compute paired 95% CI of candidate - base ok_full difference, one sample per function."""
    bmap = {(r["id"], r["style"]): r for r in base_surf.get("records", [])}
    cmap = {(r["id"], r["style"]): r for r in cand_surf.get("records", [])}
    if set(bmap) != set(cmap):
        return None

    groups: dict[tuple[int, str, str], list[tuple[bool, bool]]] = {}
    for (tid, style), rec in bmap.items():
        k = rec.get("k") or (int(style.rsplit("_", 1)[1]) if style.startswith("combined_") else 1)
        groups.setdefault((k, rec["size_bucket"], tid), []).append(
            (rec["outcome"] == "ok_full", cmap[(tid, style)]["outcome"] == "ok_full")
        )

    rows: list[dict[str, Any]] = []
    for k in sorted({g[0] for g in groups}):
        for size in ("short", "medium", "long", "all"):
            pairs = [v for g, v in groups.items() if g[0] == k and size in (g[1], "all")]
            n = len(pairs)
            if n < 2:
                continue
            base = [sum(b for b, _ in v) / len(v) for v in pairs]
            cand = [sum(c for _, c in v) / len(v) for v in pairs]
            diffs = [c - b for b, c in zip(base, cand)]
            mean = sum(diffs) / n
            var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
            half = 1.96 * (var / n) ** 0.5
            rows.append(
                {
                    "k": k,
                    "size_bucket": size,
                    "n": n,
                    "base_pct": round(100.0 * sum(base) / n, 2),
                    "cand_pct": round(100.0 * sum(cand) / n, 2),
                    "diff_pp": round(100.0 * mean, 2),
                    "ci95_low_pp": round(100.0 * (mean - half), 2),
                    "ci95_high_pp": round(100.0 * (mean + half), 2),
                    "up": sum(d > 0 for d in diffs),
                    "down": sum(d < 0 for d in diffs),
                }
            )
    return rows


def print_paired_function_ci(base_surf: dict[str, Any], cand_surf: dict[str, Any]) -> None:
    """Paired 95% interval of the candidate - base ok_full difference, one sample per function.

    For each k, a function scores the fraction of its k-phrase combinations returned in full,
    so the 4 styles of one function are never counted as 4 independent samples.
    """
    rows = compute_paired_function_ci(base_surf, cand_surf)
    if rows is None:
        bmap = {(r["id"], r["style"]): r for r in base_surf.get("records", [])}
        cmap = {(r["id"], r["style"]): r for r in cand_surf.get("records", [])}
        print(f"\nPaired CI skipped: record keys differ ({len(set(bmap) ^ set(cmap))} unmatched).")
        return

    print("\nPaired by function (ok_full, percentage points, 95% normal approximation):")
    print("| k | Size | n | base | cand | diff | 95% interval | up / down |")
    print("| ---: | :--- | ---: | ---: | ---: | ---: | :---: | :---: |")
    for row in rows:
        print(
            f"| {row['k']} | {row['size_bucket']} | {row['n']} | {row['base_pct']:.1f} | {row['cand_pct']:.1f} "
            f"| {row['diff_pp']:+.1f} | [{row['ci95_low_pp']:+.1f}, {row['ci95_high_pp']:+.1f}] "
            f"| {row['up']} / {row['down']} |"
        )


def compare_summaries(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    fail_on_regression: bool = False,
) -> int:
    b_surfs = baseline.get("surfaces", {})
    c_surfs = candidate.get("surfaces", {})
    common = [s for s in DEFAULT_SURFACES if s in b_surfs and s in c_surfs]
    if not common:
        print("No common surfaces to compare.", file=sys.stderr)
        return 1

    failed_gate = False
    for surf in common:
        bs, cs = b_surfs[surf], c_surfs[surf]
        bo, co = bs["overall"], cs["overall"]
        print(f"\n=== Surface: {surf} ===")
        ok_delta = co["counts"]["ok_full"] - bo["counts"]["ok_full"]
        pp_delta = co["pcts"]["ok_full"] - bo["pcts"]["ok_full"]
        print(
            f"Overall ok_full: {bo['counts']['ok_full']}/{bo['n']} ({bo['pcts']['ok_full']:.2f}%) "
            f"-> {co['counts']['ok_full']}/{co['n']} ({co['pcts']['ok_full']:.2f}%) "
            f"[{ok_delta:+d}, {pp_delta:+.2f} pp]"
        )
        err_parts = []
        for k in OUTCOME_ORDER:
            d = co["counts"].get(k, 0) - bo["counts"].get(k, 0)
            err_parts.append(f"{k}:{bo['counts'].get(k, 0)}->{co['counts'].get(k, 0)}({d:+d})")
        print("Outcomes: " + " | ".join(err_parts))
        print(
            f"Bytes p50: {bo['bytes']['p50']} -> {co['bytes']['p50']} ({_pct_delta(bo['bytes']['p50'], co['bytes']['p50'])}) | "
            f"total: {bo['bytes']['total']} -> {co['bytes']['total']} ({_pct_delta(bo['bytes']['total'], co['bytes']['total'])})"
        )
        print(
            f"Latency ms p50: {bo['latency_ms']['p50']} -> {co['latency_ms']['p50']} ({_pct_delta(bo['latency_ms']['p50'], co['latency_ms']['p50'])}) | "
            f"p95: {bo['latency_ms']['p95']} -> {co['latency_ms']['p95']} ({_pct_delta(bo['latency_ms']['p95'], co['latency_ms']['p95'])})"
        )

        print("\nBy style:")
        print("| Style | ok_full (base -> cand) | Delta | Bytes p50 | Latency p50 |")
        print("| :--- | :--- | :--- | :--- | :--- |")
        for st in QUERY_STYLES:
            bst = bs.get("by_style", {}).get(st)
            cst = cs.get("by_style", {}).get(st)
            if not bst or not cst:
                continue
            sd = cst["counts"]["ok_full"] - bst["counts"]["ok_full"]
            spp = cst["pcts"]["ok_full"] - bst["pcts"]["ok_full"]
            print(
                f"| `{st}` | {bst['counts']['ok_full']}/{bst['n']} -> {cst['counts']['ok_full']}/{cst['n']} "
                f"| {sd:+d} ({spp:+.1f} pp) "
                f"| {bst['bytes']['p50']} -> {cst['bytes']['p50']} ({_pct_delta(bst['bytes']['p50'], cst['bytes']['p50'])}) "
                f"| {bst['latency_ms']['p50']} -> {cst['latency_ms']['p50']} ({_pct_delta(bst['latency_ms']['p50'], cst['latency_ms']['p50'])}) |"
            )

        bcc = bs.get("command_checks")
        ccc = cs.get("command_checks")
        if bcc and ccc:
            print("\nCommand checks:")
            print("| Kind | Passed (base -> cand) | Delta | Budget Violations |")
            print("| :--- | :--- | :--- | ---: |")
            for k in COMMAND_CHECK_KINDS:
                bk = bcc["by_kind"].get(k, {"n": 0, "passed": 0, "pass_pct": 0.0})
                ck = ccc["by_kind"].get(k, {"n": 0, "passed": 0, "pass_pct": 0.0, "budget_violations": 0})
                print(
                    f"| `{k}` | {bk['passed']}/{bk['n']} -> {ck['passed']}/{ck['n']} "
                    f"| {ck['pass_pct'] - bk['pass_pct']:+.1f} pp | {ck.get('budget_violations', 0)} |"
                )
            b_chk_map = {c["id"]: c for c in bs.get("command_check_records", []) if "id" in c}
            c_chk_map = {c["id"]: c for c in cs.get("command_check_records", []) if "id" in c}
            chk_regressions = []
            for cid in sorted(set(b_chk_map) | set(c_chk_map)):
                if cid in b_chk_map and b_chk_map[cid].get("ok"):
                    if cid not in c_chk_map:
                        chk_regressions.append(f"{cid} (ok -> missing)")
                    elif not c_chk_map[cid].get("ok"):
                        chk_regressions.append(f"{cid} (ok -> fail)")
            if chk_regressions:
                print(
                    f"Command check regressions ({len(chk_regressions)}): {', '.join(chk_regressions)}"
                )
            chk_budget_viol = ccc["overall"].get("budget_violations", 0)
            if (
                ccc["overall"]["pass_pct"] < bcc["overall"]["pass_pct"]
                or chk_regressions
                or chk_budget_viol > 0
            ):
                failed_gate = True

        bmap = {(r["id"], r["style"]): r["outcome"] for r in bs.get("records", [])}
        cmap = {(r["id"], r["style"]): r["outcome"] for r in cs.get("records", [])}
        regressions = []
        improvements = []
        for key in sorted(set(bmap) | set(cmap)):
            if key in bmap and bmap[key] == "ok_full":
                if key not in cmap:
                    regressions.append(f"{key[0]}:{key[1]} (ok_full -> missing)")
                elif cmap[key] != "ok_full":
                    regressions.append(f"{key[0]}:{key[1]} (ok_full -> {cmap[key]})")
            elif key in bmap and key in cmap and bmap[key] != "ok_full" and cmap[key] == "ok_full":
                improvements.append(f"{key[0]}:{key[1]} ({bmap[key]} -> ok_full)")
        print(f"\nRegressions ({len(regressions)}): {', '.join(regressions) if regressions else 'none'}")
        print(f"Improvements ({len(improvements)}): {', '.join(improvements) if improvements else 'none'}")
        print_paired_function_ci(bs, cs)

        if (
            len(regressions) > 0
            or co["counts"]["ok_full"] < bo["counts"]["ok_full"]
            or co["counts"].get("tool_error", 0) > 0
            or co.get("budget_violations", 0) > 0
        ):
            failed_gate = True

    if fail_on_regression and failed_gate:
        print("\nGATE FAILED: regression, tool_error, budget violation, or command-check drop detected.", file=sys.stderr)
        return 1
    return 0


def cmd_dump_candidates(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks/run.py dump-candidates",
        description="Index each repo once and dump raw k=1 brief candidates per (target, style) for offline CPU replay.",
    )
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--binary", type=str, default="smgrep")
    parser.add_argument("--surface", type=str, default="mcp-cli-24576")
    parser.add_argument("--styles", type=str, default=",".join(QUERY_STYLES))
    parser.add_argument("--repos", type=str, default="")
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Extra environment variable passed through clean_smgrep_env (repeatable).",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-unfrozen", action="store_true")
    parser.add_argument("--keep-worktrees", action="store_true")
    args = parser.parse_args(argv)

    if args.surface not in MCP_CLI_BUDGETS:
        print(
            f"Error: dump-candidates supports MCP CLI surfaces {tuple(MCP_CLI_BUDGETS)}, got {args.surface!r}",
            file=sys.stderr,
        )
        return 1
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    for s in styles:
        if s not in QUERY_STYLES:
            print(f"Error: unknown style {s!r} (valid: {QUERY_STYLES})", file=sys.stderr)
            return 1

    extra_env: dict[str, str] = {}
    for item in args.env:
        if "=" not in item:
            print(f"Error: --env expects KEY=VAL, got {item!r}", file=sys.stderr)
            return 1
        k, v = item.split("=", 1)
        extra_env[k.strip()] = v

    binary_cmd = str(Path(args.binary).resolve()) if Path(args.binary).exists() else args.binary
    binary_sha = resolve_binary_sha256(binary_cmd)
    suite_sha, sha_ok, sha_msg = verify_suite_sha(args.suite, required=not args.allow_unfrozen)
    if not sha_ok and not args.allow_unfrozen:
        print(f"Error: {sha_msg} (pass --allow-unfrozen to override)", file=sys.stderr)
        return 1

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    all_repo_names = list(suite.get("repos", {}).keys())
    selected_repos = (
        [r.strip() for r in args.repos.split(",") if r.strip()]
        if args.repos.strip()
        else all_repo_names
    )

    cap = MCP_CLI_BUDGETS[args.surface]
    index_meta: dict[str, dict[str, Any]] = {}
    targets_out: dict[str, dict[str, dict[str, Any]]] = {}

    for repo_name in selected_repos:
        repo_info = suite["repos"][repo_name]
        src_dir = args.repos_dir / repo_name
        if not src_dir.is_dir():
            print(f"Error: repo {repo_name} missing at {src_dir}; run setup first", file=sys.stderr)
            return 1
        if (src_dir / ".smgrep").exists():
            print(f"Error: source repo {src_dir} contains .smgrep/ — keep source repos clean", file=sys.stderr)
            return 1
        repo_targets = [t for t in suite["targets"] if t["repo"] == repo_name]
        if not repo_targets:
            continue

        work_dir = Path(tempfile.mkdtemp(prefix=f"smgrep-dump-{repo_name}-"))
        rt_dir = Path(tempfile.mkdtemp(prefix=f"smgrep-rt-dump-{repo_name}-"))
        dump_file = rt_dir / "candidates_dump.jsonl"
        repo_out: dict[str, dict[str, Any]] = {}
        repo_t0 = time.perf_counter()
        try:
            shutil.copytree(
                src_dir,
                work_dir,
                dirs_exist_ok=True,
                symlinks=True,
                ignore=shutil.ignore_patterns(".git", ".smgrep"),
            )
            ignores = repo_info.get("ignore") or []
            if ignores:
                ign_path = work_dir / ".smgrepignore"
                existing = ign_path.read_text(encoding="utf-8") if ign_path.exists() else ""
                sep = "\n" if existing and not existing.endswith("\n") else ""
                ign_path.write_text(existing + sep + "\n".join(ignores) + "\n", encoding="utf-8")

            env = clean_smgrep_env(extra_env)
            idx_rc, idx_out, idx_err, idx_ms = run_cmd_env(
                [
                    binary_cmd,
                    "--runtime-dir",
                    str(rt_dir),
                    "--root",
                    str(work_dir),
                    "index",
                    "--force",
                    "--json",
                ],
                cwd=work_dir,
                env=env,
                timeout=900,
            )
            if idx_rc != 0:
                raise RuntimeError(f"smgrep index failed on {repo_name}: {idx_err}\n{idx_out}")
            idx_info = json.loads(idx_out)
            if not idx_info.get("total_files") or not idx_info.get("total_chunks"):
                raise RuntimeError(
                    f"Empty index on {repo_name}: total_files={idx_info.get('total_files')}, "
                    f"total_chunks={idx_info.get('total_chunks')}"
                )
            index_meta[repo_name] = {
                "commit": repo_info["commit"],
                "index_sec": round(idx_ms / 1000.0, 2),
                "total_files": idx_info.get("total_files"),
                "total_chunks": idx_info.get("total_chunks"),
                "model": idx_info.get("model"),
                "dimensions": idx_info.get("dimensions"),
            }

            d_rc, _, d_err, _ = run_cmd_env(
                [binary_cmd, "--runtime-dir", str(rt_dir), "--root", str(work_dir), "daemon", "start"],
                cwd=work_dir,
                env=env,
                timeout=120,
            )
            if d_rc != 0:
                raise RuntimeError(f"daemon start failed on {repo_name}: {d_err}")

            warmup_q = str(repo_targets[0]["queries"][styles[0]])
            warmup_cmd = f'search "{_escape_dq(warmup_q)}"'
            session_env = {**extra_env, "SMGREP_DUMP_CANDIDATES": str(dump_file)}
            with McpCliSession(binary_cmd, rt_dir, work_dir, cap, extra_env=session_env) as session:
                for _ in range(2):
                    session.call_cli(warmup_cmd)
                dump_file.write_text("", encoding="utf-8")
                seen_lines = 0
                for t in repo_targets:
                    tid = t["id"]
                    repo_out[tid] = {}
                    for st in styles:
                        q_text = str(t["queries"][st])
                        cmd_str = f'search "{_escape_dq(q_text)}"'
                        text, is_err, ms = session.call_cli(cmd_str)
                        if is_err:
                            raise RuntimeError(f"MCP error during dump on {tid}:{st}: {text[:300]}")
                        raw_lines = [
                            ln for ln in dump_file.read_text(encoding="utf-8").splitlines() if ln.strip()
                        ]
                        if len(raw_lines) != seen_lines + 1:
                            raise RuntimeError(
                                f"Candidate dump line mismatch on {tid}:{st}: expected {seen_lines + 1}, got {len(raw_lines)}"
                            )
                        dumped = json.loads(raw_lines[seen_lines])
                        seen_lines += 1
                        if not isinstance(dumped, list) or len(dumped) != 1:
                            raise RuntimeError(
                                f"Candidate dump shape mismatch on {tid}:{st}: expected 1 DescriptionHits entry"
                            )
                        if dumped[0].get("text") != q_text:
                            raise RuntimeError(
                                f"Candidate dump query text mismatch on {tid}:{st}: "
                                f"{dumped[0].get('text')!r} != {q_text!r}"
                            )
                        repo_out[tid][st] = {
                            "description_hits": dumped,
                            "live_stdout": text,
                            "elapsed_ms": round(ms, 2),
                        }
            targets_out[repo_name] = repo_out
            repo_sec = time.perf_counter() - repo_t0
            print(
                f"Dumped {repo_name}: {len(repo_targets)} targets x {len(styles)} styles "
                f"(index={index_meta[repo_name]['index_sec']:.1f}s, total={repo_sec:.1f}s)"
            )
        finally:
            run_cmd_env(
                [binary_cmd, "--runtime-dir", str(rt_dir), "daemon", "stop"],
                cwd=work_dir,
                env=clean_smgrep_env(),
                timeout=30,
            )
            shutil.rmtree(rt_dir, ignore_errors=True)
            if not args.keep_worktrees:
                shutil.rmtree(work_dir, ignore_errors=True)

    payload: dict[str, Any] = {
        "schema": "smgrep-bench-candidates-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suite": args.suite.name,
        "suite_sha256": suite_sha,
        "binary": binary_cmd,
        "binary_sha256": binary_sha,
        "env": extra_env,
        "surface": args.surface,
        "repos": selected_repos,
        "styles": styles,
        "index": index_meta,
        "targets": targets_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved candidates -> {args.out}")
    return 0


def cmd_replay(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks/run.py replay",
        description="Replay pre-dumped brief candidates on CPU via `smgrep replay-brief`.",
    )
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS_DIR)
    parser.add_argument("--binary", type=str, default="smgrep")
    parser.add_argument("--surfaces", type=str, default="mcp-cli-24576")
    parser.add_argument("--styles", type=str, default=",".join(QUERY_STYLES))
    parser.add_argument("--repos", type=str, default="")
    parser.add_argument("--combine-styles", action="store_true")
    parser.add_argument("--eval-both", action="store_true")
    parser.add_argument("--all-combinations", action="store_true")
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Extra environment variable passed through clean_smgrep_env (repeatable).",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--raw-out", type=Path, default=None)
    parser.add_argument("--verify-parity", action="store_true")
    parser.add_argument("--allow-unfrozen", action="store_true")
    args = parser.parse_args(argv)

    if args.eval_both and args.combine_styles:
        print("Error: --eval-both cannot be combined with --combine-styles", file=sys.stderr)
        return 1
    if args.all_combinations and (args.combine_styles or args.eval_both):
        print("Error: --all-combinations cannot be combined with --combine-styles or --eval-both", file=sys.stderr)
        return 1

    extra_env: dict[str, str] = {}
    for item in args.env:
        if "=" not in item:
            print(f"Error: --env expects KEY=VAL, got {item!r}", file=sys.stderr)
            return 1
        k, v = item.split("=", 1)
        extra_env[k.strip()] = v

    binary_cmd = str(Path(args.binary).resolve()) if Path(args.binary).exists() else args.binary
    binary_sha = resolve_binary_sha256(binary_cmd)
    suite_sha, sha_ok, sha_msg = verify_suite_sha(args.suite, required=not args.allow_unfrozen)
    if not sha_ok and not args.allow_unfrozen:
        print(f"Error: {sha_msg} (pass --allow-unfrozen to override)", file=sys.stderr)
        return 1

    cand_data = json.loads(args.candidates.read_text(encoding="utf-8"))
    if cand_data.get("schema") != "smgrep-bench-candidates-v1":
        print(
            f"Error: invalid candidates schema: {cand_data.get('schema')!r}",
            file=sys.stderr,
        )
        return 1
    if cand_data.get("suite_sha256") and cand_data["suite_sha256"] != suite_sha and not args.allow_unfrozen:
        print(
            f"Error: candidates suite_sha256 mismatch: {cand_data['suite_sha256']} != {suite_sha}",
            file=sys.stderr,
        )
        return 1

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    for s in surfaces:
        if s not in DEFAULT_SURFACES:
            print(f"Error: unknown surface {s!r} (valid: {DEFAULT_SURFACES})", file=sys.stderr)
            return 1
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    for s in styles:
        if s not in QUERY_STYLES:
            print(f"Error: unknown style {s!r} (valid: {QUERY_STYLES})", file=sys.stderr)
            return 1

    combined_label = f"combined_{len(styles)}"
    combo_specs: list[tuple[int, str, tuple[str, ...]]] = []
    if args.all_combinations:
        for k in range(1, len(styles) + 1):
            for combo in itertools.combinations(styles, k):
                label = combo[0] if k == 1 else "+".join(combo)
                combo_specs.append((k, label, combo))
        eval_styles = [label for _, label, _ in combo_specs]
    else:
        eval_styles = [combined_label] if args.combine_styles else styles

    cand_repos = list(cand_data.get("repos", []))
    selected_repos = (
        [r.strip() for r in args.repos.split(",") if r.strip()]
        if args.repos.strip()
        else cand_repos
    )
    cand_targets = cand_data.get("targets", {})
    cand_surface = cand_data.get("surface")
    merged_env = {**(cand_data.get("env") or {}), **extra_env}

    records_by_surface: dict[str, list[dict[str, Any]]] = {s: [] for s in surfaces}
    combined_records_by_surface: dict[str, list[dict[str, Any]]] = {s: [] for s in surfaces}
    raw_store: dict[str, Any] = {
        "suite_sha256": suite_sha,
        "binary": binary_cmd,
        "binary_sha256": binary_sha,
        "replay_from": str(args.candidates),
        **({"env": merged_env} if merged_env else {}),
        "surfaces": {s: {} for s in surfaces},
    }
    parity_diffs: list[str] = []
    parity_total = 0

    run_env = clean_smgrep_env(extra_env)
    for repo_name in selected_repos:
        src_dir = args.repos_dir / repo_name
        if not src_dir.is_dir():
            print(f"Error: repo {repo_name} missing at {src_dir}", file=sys.stderr)
            return 1
        had_smgrep = (src_dir / ".smgrep").exists()
        repo_targets = [t for t in suite["targets"] if t["repo"] == repo_name]
        if not repo_targets:
            continue

        file_lines_cache: dict[str, list[str]] = {}
        target_map: dict[str, dict[str, Any]] = {}
        for t in repo_targets:
            target_map[t["id"]] = t
            rel = _norm_path(t["file"])
            if rel not in file_lines_cache and (src_dir / rel).is_file():
                file_lines_cache[rel] = read_file_lines(src_dir / rel)

        batch_rows: list[dict[str, Any]] = []
        batch_meta: dict[tuple[str, str], tuple[str, int, list[str]]] = {}
        for t in repo_targets:
            tid = t["id"]
            if tid not in cand_targets.get(repo_name, {}):
                raise RuntimeError(f"Missing target {repo_name}/{tid} in candidates file")
            batches = (
                [(label, list(combo)) for _, label, combo in combo_specs]
                if args.all_combinations
                else (
                    [(combined_label, list(styles))]
                    if args.combine_styles
                    else [(st, [st]) for st in styles]
                )
            )
            if args.eval_both:
                batches.append((combined_label, list(styles)))
            for st_label, qstyles in batches:
                descs: list[dict[str, Any]] = []
                q_texts: list[str] = []
                for st in qstyles:
                    entry = cand_targets[repo_name][tid][st]
                    dh_list = entry["description_hits"]
                    descs.extend(dh_list)
                    q_texts.extend(str(dh.get("text", "")) for dh in dh_list)
                batch_rows.append(
                    {
                        "id": tid,
                        "style": st_label,
                        "k": len(qstyles),
                        "descriptions": descs,
                    }
                )
                batch_meta[(tid, st_label)] = (st_label, len(qstyles), q_texts)

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", encoding="utf-8", delete=False
        ) as tf:
            batch_path = Path(tf.name)
            for row in batch_rows:
                tf.write(json.dumps(row) + "\n")
        try:
            for surface in surfaces:
                cap = MCP_CLI_BUDGETS.get(surface)
                cmd = [
                    binary_cmd,
                    "--root",
                    str(src_dir),
                    "replay-brief",
                    "--input",
                    str(batch_path),
                ]
                if cap is not None:
                    cmd.extend(["--max-bytes", str(cap)])
                rc, stdout, stderr, _ = run_cmd_env(cmd, cwd=src_dir, env=run_env, timeout=300)
                if rc != 0:
                    raise RuntimeError(
                        f"replay-brief failed on {repo_name}/{surface} (rc={rc}): {stderr}"
                    )
                out_rows: dict[tuple[str, str], dict[str, Any]] = {}
                for ln in stdout.splitlines():
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    out_rows[(obj["id"], obj["style"])] = obj
                if len(out_rows) != len(batch_rows):
                    raise RuntimeError(
                        f"replay-brief row count mismatch on {repo_name}/{surface}: "
                        f"{len(out_rows)} != {len(batch_rows)}"
                    )
                for row in batch_rows:
                    key = (row["id"], row["style"])
                    out_obj = out_rows[key]
                    tid, st_label = key
                    t = target_map[tid]
                    flines = file_lines_cache.get(_norm_path(t["file"]), [])
                    sb = size_bucket(t["start_line"], t["end_line"])
                    rendered = out_obj["stdout"]
                    parsed = (
                        parse_brief_output(rendered)
                        if surface == "brief"
                        else parse_mcp_cli_search_output(rendered)
                    )
                    scored = classify_search_outcome(parsed, t, flines, False)
                    _, qk, q_texts = batch_meta[key]
                    rec = {
                        "id": tid,
                        "repo": repo_name,
                        "style": st_label,
                        **({"k": qk} if args.all_combinations else {}),
                        "size_bucket": sb,
                        "outcome": scored["outcome"],
                        "critical_ok": scored["critical_ok"],
                        "coverage_pct": scored["coverage_pct"],
                        "bytes": len(rendered.encode("utf-8")),
                        "elapsed_ms": round(float(out_obj["elapsed_ms"]), 2),
                        "truncated": scored["truncated"],
                    }
                    if args.eval_both and st_label == combined_label:
                        combined_records_by_surface[surface].append(rec)
                    else:
                        records_by_surface[surface].append(rec)
                    rec_key = f"{tid}:{st_label}"
                    if args.raw_out:
                        raw_store["surfaces"][surface][rec_key] = {
                            "queries": q_texts,
                            "is_error": False,
                            "stdout": rendered,
                        }
                    if args.verify_parity and surface == cand_surface and qk == 1 and st_label in styles:
                        parity_total += 1
                        live_stdout = cand_targets[repo_name][tid][st_label]["live_stdout"]
                        if rendered != live_stdout:
                            parity_diffs.append(
                                f"{rec_key} (live={len(live_stdout.encode('utf-8'))}B, replay={len(rendered.encode('utf-8'))}B)"
                            )
        finally:
            batch_path.unlink(missing_ok=True)
        if not had_smgrep and (src_dir / ".smgrep").exists():
            raise RuntimeError(f"replay-brief unexpectedly created .smgrep/ in {src_dir}")

    summary: dict[str, Any] = {
        "schema": "smgrep-bench-summary-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suite": args.suite.name,
        "suite_sha256": suite_sha,
        "binary": binary_cmd,
        "binary_sha256": binary_sha,
        "replay_from": str(args.candidates),
        "styles": eval_styles,
        **({"combined_from_styles": styles} if (args.combine_styles or args.eval_both) else {}),
        **(
            {"all_combinations": True, "combination_source_styles": styles}
            if args.all_combinations
            else {}
        ),
        **({"env": merged_env} if merged_env else {}),
        "repos": selected_repos,
        "index": cand_data.get("index", {}),
        "hardware": {
            "platform": platform.platform(),
            "cpu": platform.processor() or os.uname().machine,
            "cpu_cores": os.cpu_count(),
            **read_gpu_info(),
        },
        "surfaces": {
            s: {
                **build_surface_summary(
                    records_by_surface[s],
                    [],
                    eval_styles,
                    selected_repos,
                    MCP_CLI_BUDGETS.get(s),
                ),
                **(
                    {
                        "by_k": {
                            str(k): build_surface_summary(
                                [r for r in records_by_surface[s] if r.get("k") == k],
                                [],
                                [lbl for ck, lbl, _ in combo_specs if ck == k],
                                selected_repos,
                                MCP_CLI_BUDGETS.get(s),
                            )
                            for k in range(1, len(styles) + 1)
                        }
                    }
                    if args.all_combinations
                    else {}
                ),
            }
            for s in surfaces
        },
    }
    if args.eval_both:
        summary["combined_surfaces"] = {
            s: build_surface_summary(
                combined_records_by_surface[s],
                [],
                [combined_label],
                selected_repos,
                MCP_CLI_BUDGETS.get(s),
            )
            for s in surfaces
        }
    if args.verify_parity:
        summary["replay_parity"] = {
            "total": parity_total,
            "identical_byte_for_byte": parity_total - len(parity_diffs),
            "diff_count": len(parity_diffs),
            "diff_keys": parity_diffs[:50],
        }
        print(
            f"Replay k=1 parity vs live dump: {parity_total - len(parity_diffs)}/{parity_total} "
            f"identical byte-for-byte (diffs={len(parity_diffs)})"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved summary -> {args.out}")
    if args.raw_out:
        args.raw_out.parent.mkdir(parents=True, exist_ok=True)
        args.raw_out.write_text(json.dumps(raw_store, indent=2), encoding="utf-8")
        print(f"Saved raw output -> {args.raw_out}")

    if args.verify_parity and parity_diffs:
        print(
            f"PARITY FAILED ({len(parity_diffs)} mismatch(es)): {parity_diffs[:10]}",
            file=sys.stderr,
        )
        return 1
    return 0


def _truncate_preview(text: str, max_chars: int = 600) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    idx = cut.rfind("\n")
    if idx < max_chars // 2:
        idx = cut.rfind(" ")
    if idx >= max_chars // 2:
        cut = cut[:idx]
    return cut.rstrip() + "\n... [preview truncated]"


def _build_example_entry(
    label: str,
    target: dict[str, Any],
    style: str,
    k: int,
    arm_names: list[str],
    rec_maps: dict[str, dict[tuple[str, str], dict[str, Any]]],
    raw_maps: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    tid = target["id"]
    raw_key = f"{tid}:{style}"
    ref_raw = raw_maps[arm_names[0]].get(raw_key, {})
    arms_out: dict[str, Any] = {}
    for arm in arm_names:
        rec = rec_maps[arm][(tid, style)]
        raw_entry = raw_maps[arm].get(raw_key, {})
        stdout = raw_entry.get("stdout", "")
        arms_out[arm] = {
            "outcome": rec["outcome"],
            "coverage_pct": rec["coverage_pct"],
            "critical_ok": rec["critical_ok"],
            "bytes": rec["bytes"],
            "elapsed_ms": rec["elapsed_ms"],
            "truncated": rec["truncated"],
            "stdout_bytes": len(stdout.encode("utf-8")),
            "stdout_preview": _truncate_preview(stdout, 600),
            "stdout_preview_truncated": len(stdout) > 600,
        }
    return {
        "label": label,
        "id": tid,
        "repo": target["repo"],
        "file": target["file"],
        "symbol": target["symbol"],
        "kind": target["kind"],
        "span": f"{target['start_line']}-{target['end_line']}",
        "size_bucket": target["size_bucket"],
        "style": style,
        "k": k,
        "command": ref_raw.get("command", ""),
        "queries": ref_raw.get("queries", []),
        "arms": arms_out,
    }


def cmd_chart_data(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks/run.py chart-data",
        description="Deterministically build chart_data.json and concrete examples from saved run directories (no GPU/eval).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=ROOT / "benchmarks" / "runs" / "official-v1",
    )
    parser.add_argument(
        "--arms",
        default="base,A,A_leftover",
        help="Comma-separated arm directory names under --runs-dir (default: base,A,A_leftover).",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=ROOT / "benchmarks" / "suite_v1.json",
    )
    parser.add_argument(
        "--surface",
        default="mcp-cli-24576",
    )
    parser.add_argument(
        "--label",
        default="Development suite (v1), not held-out",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "chart_data.json",
    )
    args = parser.parse_args(argv)

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    if len(arm_names) < 2:
        print("Error: --arms requires at least 2 arm names", file=sys.stderr)
        return 2

    suite_data = json.loads(args.suite.read_text(encoding="utf-8"))
    tmap = {t["id"]: t for t in suite_data["targets"]}
    suite_sha_expected = hashlib.sha256(args.suite.read_bytes()).hexdigest()

    summaries: dict[str, dict[str, Any]] = {}
    rec_maps: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    raw_maps: dict[str, dict[str, Any]] = {}

    for arm in arm_names:
        arm_dir = args.runs_dir / arm
        s_path = arm_dir / "summary.json"
        r_path = arm_dir / "raw.json"
        if not s_path.is_file() or not r_path.is_file():
            print(f"Error: missing summary.json or raw.json under {arm_dir}", file=sys.stderr)
            return 2
        s_data = json.loads(s_path.read_text(encoding="utf-8"))
        if s_data.get("suite_sha256") != suite_sha_expected:
            print(
                f"Error: suite_sha256 mismatch for arm {arm!r}: "
                f"{s_data.get('suite_sha256')} != {suite_sha_expected}",
                file=sys.stderr,
            )
            return 2
        if args.surface not in s_data.get("surfaces", {}):
            print(f"Error: surface {args.surface!r} not found in {s_path}", file=sys.stderr)
            return 2
        r_data = json.loads(r_path.read_text(encoding="utf-8"))
        summaries[arm] = s_data
        rec_maps[arm] = {
            (rec["id"], rec["style"]): rec for rec in s_data["surfaces"][args.surface]["records"]
        }
        raw_maps[arm] = r_data.get("surfaces", {}).get(args.surface, {})

    def _compact_bucket(d: dict[str, Any]) -> dict[str, Any]:
        return {
            "n": d["n"],
            "counts": {k: d["counts"][k] for k in OUTCOME_ORDER},
            "pcts": {k: d["pcts"][k] for k in OUTCOME_ORDER},
            "critical_ok_pct": d.get("critical_ok_pct"),
            "truncated_count": d.get("truncated_count"),
            "budget_violations": d.get("budget_violations"),
            "bytes": d.get("bytes"),
            "latency_ms": d.get("latency_ms"),
        }

    k_keys = sorted(summaries[arm_names[0]]["surfaces"][args.surface].get("by_k", {}).keys(), key=int)
    by_k: dict[str, Any] = {}
    for k in k_keys:
        by_k[k] = {
            arm: _compact_bucket(summaries[arm]["surfaces"][args.surface]["by_k"][k]["overall"])
            for arm in arm_names
        }

    by_size_k1: dict[str, Any] = {}
    by_style_k1: dict[str, Any] = {}
    by_repo_k1: dict[str, Any] = {}
    if "1" in k_keys:
        ref_k1 = summaries[arm_names[0]]["surfaces"][args.surface]["by_k"]["1"]
        for sz in ("short", "medium", "long"):
            by_size_k1[sz] = {
                arm: _compact_bucket(summaries[arm]["surfaces"][args.surface]["by_k"]["1"]["by_size"][sz])
                for arm in arm_names
            }
        by_size_k1["all"] = by_k["1"]
        for st in ref_k1["by_style"]:
            by_style_k1[st] = {
                arm: _compact_bucket(summaries[arm]["surfaces"][args.surface]["by_k"]["1"]["by_style"][st])
                for arm in arm_names
            }
        for repo in sorted(ref_k1["by_repo"]):
            by_repo_k1[repo] = {
                arm: _compact_bucket(summaries[arm]["surfaces"][args.surface]["by_k"]["1"]["by_repo"][repo])
                for arm in arm_names
            }

    paired_comparisons: dict[str, Any] = {}
    pairs_to_compare: list[tuple[str, str]] = []
    for i in range(len(arm_names) - 1):
        pairs_to_compare.append((arm_names[i], arm_names[i + 1]))
    if len(arm_names) >= 3:
        pairs_to_compare.append((arm_names[0], arm_names[-1]))
    for b_arm, c_arm in pairs_to_compare:
        paired_comparisons[f"{c_arm}_vs_{b_arm}"] = compute_paired_function_ci(
            summaries[b_arm]["surfaces"][args.surface],
            summaries[c_arm]["surfaces"][args.surface],
        )

    all_k1_keys = sorted(
        [(tid, st) for (tid, st), r in rec_maps[arm_names[0]].items() if r.get("k") == 1],
        key=lambda x: (tmap[x[0]]["repo"], x[0], x[1]),
    )
    size_rank = {"long": 0, "medium": 1, "short": 2}

    def _pick_examples(pred: Any, limit: int, prefer_long: bool = True) -> list[dict[str, Any]]:
        matches = [key for key in all_k1_keys if pred(key)]
        if prefer_long:
            matches.sort(key=lambda x: (size_rank.get(tmap[x[0]]["size_bucket"], 9), tmap[x[0]]["repo"], x[0], x[1]))
        out: list[dict[str, Any]] = []
        seen_targets: set[str] = set()
        for tid, st in matches:
            if tid in seen_targets:
                continue
            seen_targets.add(tid)
            out.append(_build_example_entry(args.label, tmap[tid], st, 1, arm_names, rec_maps, raw_maps))
            if len(out) >= limit:
                break
        return out

    examples: dict[str, Any] = {
        "note": f"Deterministic selection ({args.label}), sorted by size_bucket/repo/id/style; at most 1 style per target per bucket.",
    }
    if len(arm_names) >= 2:
        a0, a1 = arm_names[0], arm_names[1]
        examples[f"improved_{a0}_to_{a1}"] = _pick_examples(
            lambda key: rec_maps[a0][key]["outcome"] != "ok_full" and rec_maps[a1][key]["outcome"] == "ok_full",
            3,
        )
        examples[f"regressed_{a0}_to_{a1}"] = _pick_examples(
            lambda key: rec_maps[a0][key]["outcome"] == "ok_full" and rec_maps[a1][key]["outcome"] != "ok_full",
            2,
        )
    if len(arm_names) >= 3:
        a1, a2 = arm_names[1], arm_names[2]
        examples[f"improved_{a1}_to_{a2}"] = _pick_examples(
            lambda key: rec_maps[a1][key]["outcome"] != "ok_full" and rec_maps[a2][key]["outcome"] == "ok_full",
            3,
        )
        examples[f"regressed_{a1}_to_{a2}"] = _pick_examples(
            lambda key: rec_maps[a1][key]["outcome"] == "ok_full" and rec_maps[a2][key]["outcome"] != "ok_full",
            2,
        )

    last_arm = arm_names[-1]
    k4_keys = sorted(
        [(tid, st) for (tid, st), r in rec_maps[last_arm].items() if r.get("k") == 4],
        key=lambda x: (tmap[x[0]]["repo"], x[0]),
    )
    k1_to_k4: list[dict[str, Any]] = []
    for tid, st4 in k4_keys:
        if rec_maps[last_arm][(tid, st4)]["outcome"] != "ok_full":
            continue
        failed_k1 = [
            st1
            for (t1, st1) in all_k1_keys
            if t1 == tid and rec_maps[last_arm][(t1, st1)]["outcome"] != "ok_full"
        ]
        if failed_k1:
            k1_st = failed_k1[0]
            k1_to_k4.append(
                {
                    "label": args.label,
                    "arm": last_arm,
                    "id": tid,
                    "repo": tmap[tid]["repo"],
                    "file": tmap[tid]["file"],
                    "symbol": tmap[tid]["symbol"],
                    "span": f"{tmap[tid]['start_line']}-{tmap[tid]['end_line']}",
                    "size_bucket": tmap[tid]["size_bucket"],
                    "k1_style": k1_st,
                    "k1": {
                        "outcome": rec_maps[last_arm][(tid, k1_st)]["outcome"],
                        "coverage_pct": rec_maps[last_arm][(tid, k1_st)]["coverage_pct"],
                        "bytes": rec_maps[last_arm][(tid, k1_st)]["bytes"],
                        "queries": raw_maps[last_arm].get(f"{tid}:{k1_st}", {}).get("queries", []),
                        "stdout_preview": _truncate_preview(
                            raw_maps[last_arm].get(f"{tid}:{k1_st}", {}).get("stdout", ""), 400
                        ),
                    },
                    "k4_style": st4,
                    "k4": {
                        "outcome": rec_maps[last_arm][(tid, st4)]["outcome"],
                        "coverage_pct": rec_maps[last_arm][(tid, st4)]["coverage_pct"],
                        "bytes": rec_maps[last_arm][(tid, st4)]["bytes"],
                        "queries": raw_maps[last_arm].get(f"{tid}:{st4}", {}).get("queries", []),
                        "stdout_preview": _truncate_preview(
                            raw_maps[last_arm].get(f"{tid}:{st4}", {}).get("stdout", ""), 400
                        ),
                    },
                }
            )
            if len(k1_to_k4) >= 2:
                break
    examples["multi_phrase_gain_k1_to_k4"] = k1_to_k4

    regressed_ids = {
        item["id"]
        for key, items in examples.items()
        if key.startswith("regressed_") and isinstance(items, list)
        for item in items
    }
    k4_fail_candidates = sorted(
        [
            (tid, st4)
            for (tid, st4) in k4_keys
            if rec_maps[last_arm][(tid, st4)]["outcome"] != "ok_full"
        ],
        key=lambda x: (
            1 if x[0] in regressed_ids else 0,
            size_rank.get(tmap[x[0]]["size_bucket"], 9),
            tmap[x[0]]["repo"],
            x[0],
            x[1],
        ),
    )
    still_failing_k4: list[dict[str, Any]] = []
    seen_k4_fail: set[str] = set()
    for tid, st4 in k4_fail_candidates:
        if tid in seen_k4_fail:
            continue
        seen_k4_fail.add(tid)
        still_failing_k4.append(
            _build_example_entry(args.label, tmap[tid], st4, 4, arm_names, rec_maps, raw_maps)
        )
        if len(still_failing_k4) >= 3:
            break
    examples["still_failing_at_k4"] = still_failing_k4

    payload: dict[str, Any] = {
        "schema": "smgrep-chart-data-v1",
        "label": args.label,
        "caveat": f"{args.label} — do not use as final held-out validation (suite_v2).",
        "suite": args.suite.name,
        "suite_sha256": suite_sha_expected,
        "surface": args.surface,
        "source_runs_dir": str(args.runs_dir.relative_to(ROOT)) if args.runs_dir.is_relative_to(ROOT) else str(args.runs_dir),
        "arms": [
            {
                "name": arm,
                "label": f"{arm} ({args.label})",
                "env": summaries[arm].get("env", {}),
                "generated_at": summaries[arm].get("generated_at"),
                "binary_sha256": summaries[arm].get("binary_sha256"),
                "index": summaries[arm].get("index"),
                "parity_vs_brief": summaries[arm].get("parity_vs_brief"),
                "command_checks": summaries[arm]["surfaces"][args.surface].get("command_checks", {}).get("overall"),
            }
            for arm in arm_names
        ],
        "by_k": by_k,
        "by_size_k1": by_size_k1,
        "by_style_k1": by_style_k1,
        "by_repo_k1": by_repo_k1,
        "paired_comparisons": paired_comparisons,
        "examples": examples,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved chart data ({args.label}) -> {args.out}")
    return 0


def cmd_compare(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks/run.py compare",
        description="Compare a candidate summary JSON against a saved baseline JSON.",
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--fail-on-regression", action="store_true")
    args = parser.parse_args(argv)

    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))
    return compare_summaries(base, cand, fail_on_regression=args.fail_on_regression)


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(
            "Usage: python3 benchmarks/run.py <subcommand> [options]\n"
            "\n"
            "Subcommands:\n"
            "  density   Inspect candidate repo static/AST density (no index, no search)\n"
            "  setup     Clone and checkout pinned repos from a suite JSON\n"
            "  validate  Validate suite schema, SHA-256, symbol leaks, and AST spans\n"
            "  eval             Run mechanical Phase 1 benchmark (mcp-cli-24576, brief)\n"
            "  dump-candidates  Index once per repo and dump raw k=1 candidates for offline replay\n"
            "  replay           Replay pre-dumped candidates on CPU via `smgrep replay-brief`\n"
            "  compare          Diff candidate summary JSON against a saved baseline JSON\n"
            "  chart-data       Build deterministic chart_data.json + examples from saved runs\n"
            "  legacy    Original Whisper benchmark (also invoked by passing --corpus/--tools directly)"
        )
        return

    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "density":
        sys.exit(cmd_density(rest))
    if cmd == "setup":
        sys.exit(cmd_setup(rest))
    if cmd == "validate":
        sys.exit(cmd_validate(rest))
    if cmd == "eval":
        sys.exit(cmd_eval(rest))
    if cmd == "dump-candidates":
        sys.exit(cmd_dump_candidates(rest))
    if cmd == "replay":
        sys.exit(cmd_replay(rest))
    if cmd == "compare":
        sys.exit(cmd_compare(rest))
    if cmd == "chart-data":
        sys.exit(cmd_chart_data(rest))
    if cmd == "legacy":
        legacy_main(rest)
        return
    if cmd.startswith("-"):
        legacy_main(sys.argv[1:])
        return
    print(f"Error: unknown subcommand {cmd!r} (valid: {', '.join(SUBCOMMANDS)})", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main()
