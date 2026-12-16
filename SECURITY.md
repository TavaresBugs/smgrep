# Security Policy

## Threat Model & Local Guardrails

SMGrep runs a local HTTP daemon (`127.0.0.1`), an embedded QuickJS sandbox, and filesystem/Git inspection & editing helpers. The following guardrails are enforced by default:

- **Loopback + Bearer Auth (`daemon.json`)**: the daemon binds strictly to loopback hosts (`127.0.0.1` / `localhost`), validates the `Host` header against an allowlist, generates a random 32-byte bearer token on startup, and writes `daemon.json` with `0600` permissions on Unix.
- **Path Traversal Protection**: all relative file paths are resolved through canonical workspace verification (`resolve_workspace_path` / `normalize_rel_path`), blocking `..` segments and symlink escapes outside the workspace root (`WORKSPACE_ESCAPE_ERR`).
- **Protected Paths & Secret Redaction**:
  - Reads, outlines, edits, and patches unconditionally block `.git/**`, `.smgrep/**`, and `.env` / `.env.*` files (except `.env.example`, `.env.sample`, `.env.template`).
  - Diffs redact common credential patterns before returning output.
- **QuickJS Sandbox Isolation**: MCP `execute` scripts run inside `rquickjs` with a 32 MB memory cap, 15 s CPU execution budget, 8 KB rendered output cap, and zero Node/browser/filesystem/network/process globals.

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories for this repository (`Security` → `Advisories` → `Report a vulnerability`) rather than opening a public issue. Include reproduction steps, affected crate/command, and potential impact.
