# Security Policy

## Threat Model & Local Guardrails

SMGrep runs a local HTTP daemon (`127.0.0.1`), an embedded QuickJS sandbox, and filesystem/Git inspection & editing helpers. The following guardrails are enforced by default:

- **Loopback + Bearer Auth (`daemon.json`)**: by default the daemon refuses to bind non-loopback hosts before `TcpListener::bind` (only `localhost` or `IpAddr::is_loopback()` are allowed unless `SMGREP_ALLOW_NON_LOOPBACK=1` is explicitly set), validates the `Host` header against an allowlist, generates a random 32-byte bearer token on startup, and enforces `0700` permissions on the runtime directory and `0600` on `daemon.json` on Unix (aborting token creation if `chmod` fails).
- **Path Traversal Protection**: all relative file paths are resolved through canonical workspace verification (`resolve_workspace_path` / `normalize_rel_path`), blocking `..` segments and symlink escapes outside the workspace root (`WORKSPACE_ESCAPE_ERR`).
- **Protected Paths & Secret Redaction**:
  - Reads and outlines unconditionally block `.git/**`, `.smgrep/**`, and all `is_secret_filename` rules (`crates/smgrep-engine/src/ignore_rules.rs:239-265`): `.env` / `.env.*` (except `.env.example`, `.env.sample`, `.env.template`), SSH private keys (`id_rsa`, `id_ed25519`, `id_ecdsa`, `id_dsa`), and key/cert/vault files (`.pem`, `.key`, `.p12`, `.pfx`, `.jks`, `.keystore`, `.kdbx`).
  - Edits (`smg.edit` AST or `{ oldText, newText }` literal patch) and LSP renames (`smg.rename`) additionally block `.smgrep.toml`, `.smgrepignore`, `node_modules/**`, `.venv/**`, and `venv/**` (and `.smgrep.toml` is confined inside the workspace root against symlink escapes).
  - Both Git diffs (`git.rs`, including `diff --cc` merge-conflict diffs) and patch/edit diffs (`patch.rs:compute_compact_diff`) redact inline credential patterns and PEM private key blocks before returning output. A Git hunk that shows only part of a key is covered too: without `BEGIN`/`END` markers in view, lines that look like a PEM body (48+ characters of mixed-case base64 with digits) become `[redacted possible private key]`, so other base64 data can be redacted as well.
- **Out-of-Repo Workspace Trust (`smgrep trust`)**:
  - Repository command execution (`smgrep verify`, legacy `smg.verify` runtime compat, `.smgrep.toml` `[verify].commands` and `[lsp.*]`, and repo-local `node_modules/.bin/typescript-language-server`) is denied until explicitly approved via `smgrep trust`.
  - Approvals are stored outside the repo (`~/.cache/smgrep/trusted.json`, `0600` on Unix) keyed by canonical workspace path and `.smgrep.toml` SHA-256; any change to `.smgrep.toml` invalidates trust. `/v1/verify` resolves the trust store strictly from the daemon's own process environment (`SMGREP_TRUST_FILE` or `~/.cache/smgrep/trusted.json`) with no HTTP header override; read-only status checks use `discover_healthy_readonly()` so sandboxed probes never unlink host `daemon.json`.
- **QuickJS Sandbox Isolation & Restricted MCP Modes**: MCP `execute` scripts run inside `rquickjs` with a 32 MB memory cap, 15 s CPU execution budget, 24 KB default rendered output cap (`SMGREP_MAX_OUTPUT_BYTES`), and zero Node/browser/filesystem/network/process globals. Pass `--read-only` (`SMGREP_MCP_READ_ONLY`) to disable `edit`/`rename` (and legacy `patch`), and `--no-verify` (`SMGREP_MCP_NO_VERIFY`) to disable legacy `verify`.

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories for this repository (`Security` → `Advisories` → `Report a vulnerability`) rather than opening a public issue. Include reproduction steps, affected crate/command, and potential impact.
