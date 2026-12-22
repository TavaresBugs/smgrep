//! Multi-repository HTTP daemon (`axum`), shared ONNX/GGUF model pool,
//! per-workspace incremental file watching, and global idle-shutdown policy.

pub mod client;
pub mod discovery;
pub mod pool;
pub mod protocol;
pub mod server;
#[cfg(test)]
mod tests;

pub use client::DaemonClient;
pub use discovery::{
    current_binary_fingerprint, default_runtime_dir, discovery_file_path, generate_auth_token,
    is_daemon_binary_stale, is_pid_alive, read_discovery, remove_discovery_force,
    remove_discovery_if_pid, write_discovery_atomic, DaemonConfig, DEFAULT_DAEMON_HOST,
    DEFAULT_DAEMON_IDLE_SECS, DEFAULT_DAEMON_PORT, DEFAULT_DEBOUNCE_MS, DEFAULT_EMBEDDER_IDLE_SECS,
    DEFAULT_RERANKER_IDLE_SECS, DEFAULT_WORKSPACE_IDLE_SECS,
};
pub use pool::{EmbedderFactory, ModelPool, RerankerFactory};
pub use protocol::{
    FilesRequest, GitDiffRequest, GitRecentRequest, IndexRequest, LspDefRequest, LspDiagRequest,
    LspEditRequest, LspHoverRequest, LspHoverResponse, LspRefsRequest, LspRenameRequest,
    OutlineRequest, PatchRequest, ReadRequest, ReadResponse, ReadSymbolRequest, RegexRequest,
    RepoMapRequest, SearchPairRequest, SearchPairResponse, SearchRequest, ShutdownResponse,
    StatusRequest, VerifyRequest,
};
pub use server::{
    run_daemon_foreground, start_daemon, validate_daemon_bind_host, DaemonState, RunningDaemon,
};
