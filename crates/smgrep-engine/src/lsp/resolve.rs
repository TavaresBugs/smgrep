use crate::repo_config::{CustomLspConfig, RepoConfig};
use crate::trust::{check_workspace_trust_at, trust_store_path, workspace_trust_status};
use anyhow::{bail, Result};
use std::path::{Path, PathBuf};
use std::process::Stdio;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum NativeServerKind {
    TypeScript,
    Rust,
    Python,
    Go,
    Clangd,
    Java,
    CSharp,
}

impl NativeServerKind {
    pub(super) const ALL: [Self; 7] = [
        Self::TypeScript,
        Self::Rust,
        Self::Python,
        Self::Go,
        Self::Clangd,
        Self::Java,
        Self::CSharp,
    ];

    pub(super) fn from_path(path: &Path) -> Option<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())?;
        match ext.as_str() {
            "ts" | "tsx" | "mts" | "cts" | "js" | "jsx" | "mjs" | "cjs" => Some(Self::TypeScript),
            "rs" => Some(Self::Rust),
            "py" | "pyi" => Some(Self::Python),
            "go" => Some(Self::Go),
            "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" => Some(Self::Clangd),
            "java" => Some(Self::Java),
            "cs" => Some(Self::CSharp),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::TypeScript => "ts",
            Self::Rust => "rust",
            Self::Python => "python",
            Self::Go => "go",
            Self::Clangd => "c/cpp",
            Self::Java => "java",
            Self::CSharp => "csharp",
        }
    }

    pub(super) fn language_id(path: &Path) -> &'static str {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "ts" | "mts" | "cts" => "typescript",
            "tsx" => "typescriptreact",
            "js" | "mjs" | "cjs" => "javascript",
            "jsx" => "javascriptreact",
            "rs" => "rust",
            "py" | "pyi" => "python",
            "go" => "go",
            "c" | "h" => "c",
            "cc" | "cpp" | "cxx" | "hpp" => "cpp",
            "java" => "java",
            "cs" => "csharp",
            _ => "plaintext",
        }
    }

    pub(super) fn resolve_binary(self, workspace_root: &Path) -> Result<(PathBuf, Vec<String>)> {
        let trust_file = trust_store_path()?;
        self.resolve_binary_with_trust(workspace_root, &trust_file)
    }

    pub(super) fn resolve_binary_with_trust(
        self,
        workspace_root: &Path,
        trust_file: &Path,
    ) -> Result<(PathBuf, Vec<String>)> {
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let mut candidates: Vec<(PathBuf, Vec<String>)> = Vec::new();
        let mut blocked_local_ts = false;
        match self {
            Self::TypeScript => {
                let local_ts = workspace_root.join("node_modules/.bin/typescript-language-server");
                if local_ts.is_file() {
                    if check_workspace_trust_at(workspace_root, trust_file).is_ok() {
                        candidates.push((local_ts, vec!["--stdio".into()]));
                    } else {
                        blocked_local_ts = true;
                    }
                }
                if let Some(bin) = find_in_path("typescript-language-server") {
                    candidates.push((bin, vec!["--stdio".into()]));
                }
                if let Some(ref h) = home {
                    candidates.push((
                        h.join(".local/bin/typescript-language-server"),
                        vec!["--stdio".into()],
                    ));
                    candidates.push((
                        h.join(".serena/language_servers/static/TypeScriptLanguageServer/ts-lsp/node_modules/.bin/typescript-language-server"),
                        vec!["--stdio".into()],
                    ));
                }
            }
            Self::Rust => {
                if let Some(bin) = find_in_path("rust-analyzer") {
                    candidates.push((bin, Vec::new()));
                }
                if let Some(ref h) = home {
                    candidates.push((h.join(".cargo/bin/rust-analyzer"), Vec::new()));
                }
            }
            Self::Python => {
                for bin_name in ["basedpyright-langserver", "pyright-langserver"] {
                    if let Some(bin) = find_in_path(bin_name) {
                        candidates.push((bin, vec!["--stdio".into()]));
                    }
                }
            }
            Self::Go => {
                if let Some(bin) = find_in_path("gopls") {
                    candidates.push((bin, Vec::new()));
                }
                if let Some(ref h) = home {
                    candidates.push((h.join("go/bin/gopls"), Vec::new()));
                    candidates.push((h.join(".local/bin/gopls"), Vec::new()));
                }
            }
            Self::Clangd => {
                if let Some(bin) = find_in_path("clangd") {
                    candidates.push((bin, Vec::new()));
                }
            }
            Self::Java => {
                if let Some(bin) = find_in_path("jdtls") {
                    candidates.push((bin, Vec::new()));
                }
                if let Some(ref h) = home {
                    candidates.push((h.join(".local/bin/jdtls"), Vec::new()));
                }
            }
            Self::CSharp => {
                if let Some(bin) = find_in_path("csharp-ls") {
                    candidates.push((bin, Vec::new()));
                }
                if let Some(ref h) = home {
                    candidates.push((h.join(".dotnet/tools/csharp-ls"), Vec::new()));
                    candidates.push((h.join(".local/bin/csharp-ls"), Vec::new()));
                }
            }
        }

        for (path, args) in candidates {
            if !path.is_file() {
                continue;
            }
            if matches!(self, Self::Rust) && is_uninstalled_rustup_shim(&path) {
                continue;
            }
            return Ok((path, args));
        }

        if blocked_local_ts {
            bail!(
                "Workspace-local 'node_modules/.bin/typescript-language-server' requires workspace trust. Review the workspace and run: smgrep trust --root \"{}\"",
                workspace_root.display()
            );
        }

        let missing = match self {
            Self::TypeScript => "typescript-language-server",
            Self::Rust => "rust-analyzer (install via `rustup component add rust-analyzer`)",
            Self::Python => "basedpyright-langserver / pyright-langserver",
            Self::Go => "gopls (install via `go install golang.org/x/tools/gopls@latest`)",
            Self::Clangd => "clangd",
            Self::Java => "jdtls",
            Self::CSharp => "csharp-ls (install via `dotnet tool install --global csharp-ls`)",
        };
        bail!(
            "Native LSP '{missing}' not found for {} files. Install it on PATH (or set SMGREP_LSP_COMMAND=serena for external fallback).",
            self.label()
        );
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum LspServerSpec {
    Native(NativeServerKind),
    Custom {
        name: String,
        command: String,
        args: Vec<String>,
        language_id: String,
    },
}

impl LspServerSpec {
    pub(super) fn from_custom(cfg: &CustomLspConfig) -> Self {
        Self::Custom {
            name: cfg.name.clone(),
            command: cfg.command.clone(),
            args: cfg.args.clone(),
            language_id: cfg.language_id.clone(),
        }
    }

    /// Resolves the stdio LSP target for `target_path` inside `canon_root`.
    /// Precedence (under native mode): `.smgrep.toml` `[lsp]` > built-in `NativeServerKind`.
    /// (`SMGREP_LSP_COMMAND` external bridge override takes precedence above this in `LspManager`.)
    pub(super) fn resolve(canon_root: &Path, target_path: &Path, rel: &str) -> Result<Self> {
        let repo_cfg = RepoConfig::load(canon_root);
        if let Some(custom) = repo_cfg.find_custom_lsp(target_path) {
            return Ok(Self::from_custom(custom));
        }
        if let Some(kind) = NativeServerKind::from_path(target_path) {
            return Ok(Self::Native(kind));
        }
        bail!(
            "No native LSP adapter for '{rel}' (built-in: TS/JS, Rust, Python, Go, C/C++, Java, C#). Add [lsp.<lang>] to .smgrep.toml or set SMGREP_LSP_COMMAND=serena."
        );
    }

    pub(super) fn label(&self) -> &str {
        match self {
            Self::Native(kind) => kind.label(),
            Self::Custom { name, .. } => name.as_str(),
        }
    }

    pub(super) fn language_id(&self, path: &Path) -> String {
        match self {
            Self::Native(_) => NativeServerKind::language_id(path).to_string(),
            Self::Custom { language_id, .. } => language_id.clone(),
        }
    }

    pub(super) fn resolve_binary(&self, workspace_root: &Path) -> Result<(PathBuf, Vec<String>)> {
        let trust_file = trust_store_path()?;
        self.resolve_binary_with_trust(workspace_root, &trust_file)
    }

    pub(super) fn resolve_binary_with_trust(
        &self,
        workspace_root: &Path,
        trust_file: &Path,
    ) -> Result<(PathBuf, Vec<String>)> {
        match self {
            Self::Native(kind) => kind.resolve_binary_with_trust(workspace_root, trust_file),
            Self::Custom {
                name,
                command,
                args,
                ..
            } => {
                check_workspace_trust_at(workspace_root, trust_file)?;
                resolve_custom_binary(workspace_root, name, command, args)
            }
        }
    }
}

fn resolve_custom_binary(
    workspace_root: &Path,
    name: &str,
    command: &str,
    args: &[String],
) -> Result<(PathBuf, Vec<String>)> {
    let cmd_path = Path::new(command);
    let mut candidates = Vec::new();
    if cmd_path.is_absolute() || command.contains('/') || command.contains('\\') {
        if cmd_path.is_absolute() {
            candidates.push(cmd_path.to_path_buf());
        } else {
            candidates.push(workspace_root.join(cmd_path));
        }
    } else {
        candidates.push(workspace_root.join("node_modules/.bin").join(command));
        if let Some(bin) = find_in_path(command) {
            candidates.push(bin);
        }
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            candidates.push(home.join(".local/bin").join(command));
            candidates.push(home.join(".cargo/bin").join(command));
            candidates.push(home.join("go/bin").join(command));
            candidates.push(home.join(".dotnet/tools").join(command));
        }
    }
    for cand in candidates {
        if cand.is_file() {
            return Ok((cand, args.to_vec()));
        }
    }
    bail!(
        "Custom LSP '{command}' configured in .smgrep.toml ([lsp.{name}]) was not found on PATH or inside workspace."
    );
}

/// Reports detected native LSP server binaries for `smgrep doctor` (never fails when absent).
pub fn detected_native_lsp_servers(workspace_root: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for kind in NativeServerKind::ALL {
        match kind.resolve_binary(workspace_root) {
            Ok((bin, _)) => out.push((kind.label().to_string(), bin.display().to_string())),
            Err(_) => out.push((kind.label().to_string(), "missing".to_string())),
        }
    }
    out
}

/// Reports custom `[lsp.*]` servers configured in `.smgrep.toml` for `smgrep doctor`.
pub fn detected_custom_lsp_servers(workspace_root: &Path) -> Vec<(String, String, Vec<String>)> {
    let repo_cfg = RepoConfig::load(workspace_root);
    let trusted = workspace_trust_status(workspace_root)
        .map(|s| s.trusted)
        .unwrap_or(false);
    let mut out = Vec::new();
    for entry in repo_cfg.lsp_servers.values() {
        let status =
            match resolve_custom_binary(workspace_root, &entry.name, &entry.command, &entry.args) {
                Ok((bin, _)) if trusted => bin.display().to_string(),
                Ok((bin, _)) => format!("untrusted ({}; run `smgrep trust`)", bin.display()),
                Err(_) => format!("missing ({})", entry.command),
            };
        out.push((entry.name.clone(), status, entry.extensions.clone()));
    }
    out
}

fn is_uninstalled_rustup_shim(path: &Path) -> bool {
    let in_cargo_bin = path
        .parent()
        .and_then(|p| p.file_name())
        .is_some_and(|n| n == "bin")
        && path
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.file_name())
            .is_some_and(|n| n == ".cargo");
    if !in_cargo_bin {
        return false;
    }
    !std::process::Command::new(path)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn find_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(bin);
        if cand.is_file() {
            return Some(cand);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{bin}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}
