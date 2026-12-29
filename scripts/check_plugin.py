#!/usr/bin/env python3
"""Install the plugin with the real Claude Code and check what its hook makes the model read.

Offline and free: a clean config folder, a dummy key and a local stand-in for the Messages API that
keeps each request. Needs `claude` on PATH. Usage: python3 scripts/check_plugin.py
"""

from __future__ import annotations

import http.server
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

REPO_ROOT = Path(__file__).resolve().parent.parent
START_HINT = 'start with `smgrep "<question>" "<what the code does>" "<keywords>"`'
MISSING_HINT = "The smgrep program is not on PATH"
INSTALL_LINK = "https://github.com/TavaresBugs/smgrep#quick-start"
SKILL_LISTING = "- smgrep:smgrep: Find and read code by meaning"


class MessagesApi(http.server.BaseHTTPRequestHandler):
    """Answers every message with "ok" and keeps the request body (never the headers)."""

    def log_message(self, *_args: object) -> None:
        pass

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.end_headers()

    def do_GET(self) -> None:
        self.send_error(404)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append(body)
        message = {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": body.get("model"),
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        done = {"stop_reason": "end_turn", "stop_sequence": None}
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for event in (
            {"type": "message_start", "message": message},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": done, "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ):
            self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())


def run_claude(claude: str, args: list[str], env: dict[str, str], cwd: Path) -> str:
    proc = subprocess.run(
        [claude, *args],
        env=env,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"ERROR: claude {' '.join(args)} -> {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def model_reads(claude: str, env: dict[str, str], cwd: Path) -> str:
    """Start a session, send one prompt and return all the text of the request the model would get."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MessagesApi)
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = env | {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{server.server_port}"}
    try:
        answer = run_claude(claude, ["-p", "hello", "--model", "haiku"], env, cwd)
    finally:
        server.shutdown()
    if answer.strip() != "ok" or not server.requests:
        raise SystemExit(f"ERROR: the session did not reach the model: {answer!r}")
    parts: list[str] = []
    for message in server.requests[0]["messages"]:
        content = message["content"]
        blocks = content if isinstance(content, list) else [{"text": content}]
        parts += [block.get("text", "") for block in blocks]
    return "\n".join(parts)


def main() -> int:
    claude = shutil.which("claude")
    if not claude:
        raise SystemExit("ERROR: `claude` is not on PATH")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        for name in ("home", "work", "bin"):
            (root / name).mkdir()
        fake_smgrep = root / "bin" / "smgrep"
        fake_smgrep.write_text("#!/bin/sh\n", encoding="utf-8", newline="\n")
        fake_smgrep.chmod(0o755)

        base = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}
        folders = base["PATH"].split(os.pathsep)
        without = os.pathsep.join(d for d in folders if not shutil.which("smgrep", path=d))
        env = base | {
            "HOME": str(root / "home"),
            "CLAUDE_CONFIG_DIR": str(root / "home" / ".claude"),
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "ANTHROPIC_API_KEY": "dummy",
            "PATH": without,
        }
        run_claude(claude, ["plugin", "marketplace", "add", str(REPO_ROOT)], env, root)
        run_claude(claude, ["plugin", "install", "smgrep@smgrep"], env, root)

        installed = model_reads(claude, env | {"PATH": f"{root / 'bin'}{os.pathsep}{without}"}, root / "work")
        missing = model_reads(claude, env, root / "work")

    checks = {
        "smgrep installed: the hint reaches the model once": installed.count(START_HINT) == 1,
        "smgrep installed: no install notice": MISSING_HINT not in installed,
        "smgrep installed: the skill is listed": SKILL_LISTING in installed,
        "smgrep missing: the notice and the link reach the model": MISSING_HINT in missing
        and INSTALL_LINK in missing,
        "smgrep missing: no search hint": START_HINT not in missing,
    }
    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
