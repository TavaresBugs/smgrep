//! Testes de integração da Etapa 4B — Módulo Git Defensivo (`smg.diff` e `smg.recent`):
//! - `smg.diff`: repo limpo, arquivos modificados e staged, `patch: true`, redação obrigatória de `.env`
//!   (mantendo `.env.example`), filtro `path`, rejeição de `base` começando com `-` (`--output=/tmp/x`),
//!   suporte a range `HEAD~1..HEAD` e erro limpo fora de repositório Git sem derrubar o daemon.
//! - `smg.recent`: commits reais em repositório Git temporário + filtro `path` + `files: true`.

use smgrep_core::{GitDiffOptions, GitRecentOptions};
use smgrep_engine::daemon::{
    start_daemon, DaemonClient, DaemonConfig, EmbedderFactory, ModelPool, RerankerFactory,
};
use smgrep_engine::embedder::{Embedder, MockEmbedder};
use smgrep_engine::reranker::{MockReranker, Reranker};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use tempfile::TempDir;

fn mock_pool() -> Arc<ModelPool> {
    let emb_factory: EmbedderFactory = Arc::new(|model_id: &str| {
        Ok(Box::new(MockEmbedder::new(model_id, 64)) as Box<dyn Embedder>)
    });
    let rerank_factory: RerankerFactory =
        Arc::new(|| Ok(Box::new(MockReranker) as Box<dyn Reranker>));
    Arc::new(ModelPool::with_factories(emb_factory, rerank_factory))
}

fn run_git(dir: &Path, args: &[&str]) {
    let out = Command::new("git")
        .current_dir(dir)
        .env("GIT_AUTHOR_NAME", "Test Dev")
        .env("GIT_AUTHOR_EMAIL", "dev@example.com")
        .env("GIT_COMMITTER_NAME", "Test Dev")
        .env("GIT_COMMITTER_EMAIL", "dev@example.com")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .args(args)
        .output()
        .expect("git deve estar disponível no ambiente de teste");
    assert!(
        out.status.success(),
        "git {:?} falhou: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn git_diff_and_recent_defensive_full_suite() {
    let runtime = TempDir::new().unwrap();
    let repo_dir = TempDir::new().unwrap();
    let non_git_dir = TempDir::new().unwrap();
    let repo = repo_dir.path();

    // Inicializar repo Git real com 2 commits
    run_git(repo, &["init", "-b", "main"]);
    std::fs::create_dir_all(repo.join("src")).unwrap();
    std::fs::write(repo.join("src/a.rs"), "pub fn alpha() -> i32 { 1 }\n").unwrap();
    std::fs::write(repo.join("src/b.rs"), "pub fn beta() -> i32 { 2 }\n").unwrap();
    std::fs::write(repo.join(".env"), "API_KEY=initial_secret_111\n").unwrap();
    std::fs::write(repo.join(".env.example"), "API_KEY=replace_me\n").unwrap();
    run_git(repo, &["add", "."]);
    run_git(repo, &["commit", "-m", "feat: initial commit"]);

    std::fs::write(repo.join("src/b.rs"), "pub fn beta() -> i32 { 20 }\n").unwrap();
    run_git(repo, &["add", "src/b.rs"]);
    run_git(repo, &["commit", "-m", "fix: update beta return value"]);

    // Subir daemon autenticado
    let daemon = start_daemon(
        DaemonConfig {
            host: "127.0.0.1".into(),
            port: 0,
            auto_port_fallback: true,
            runtime_dir: runtime.path().to_path_buf(),
            debounce_ms: 80,
            daemon_idle_secs: 0,
            reranker_idle_secs: 0,
            workspace_idle_secs: 0,
            idle_check_interval_ms: 200,
            lsp: Default::default(),
        },
        mock_pool(),
    )
    .await
    .unwrap();
    let client = DaemonClient::from_info(&daemon.info);

    // 1. Repo limpo -> clean: true
    let clean_res = client
        .git_diff(repo, GitDiffOptions::default())
        .await
        .unwrap();
    assert_eq!(clean_res.branch, "main");
    assert!(clean_res.clean);
    assert!(clean_res.files.is_empty());
    assert!(clean_res.patch.is_none());

    // 2. Range HEAD~1..HEAD funciona normalmente
    let range_res = client
        .git_diff(
            repo,
            GitDiffOptions {
                base: Some("HEAD~1..HEAD".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(!range_res.clean);
    assert_eq!(range_res.files.len(), 1);
    assert_eq!(range_res.files[0].path, "src/b.rs");
    assert_eq!(range_res.files[0].added, 1);
    assert_eq!(range_res.files[0].deleted, 1);

    // 3. Rejeição estrita de base começando com '-' (argument injection)
    let err_flag = client
        .git_diff(
            repo,
            GitDiffOptions {
                base: Some("--output=/tmp/pwned".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert!(
        err_flag.to_string().contains("rejeitada por segurança")
            || err_flag.to_string().contains("não podem começar com '-'"),
        "Deveria bloquear base começando com '-': {err_flag}"
    );
    assert!(!Path::new("/tmp/pwned").exists());

    // 4. Alterações no working tree (src/a.rs + .env + .env.example) + staged em src/b.rs
    std::fs::write(repo.join("src/a.rs"), "pub fn alpha() -> i32 { 99 }\n").unwrap();
    std::fs::write(repo.join(".env"), "API_KEY=TOP_SECRET_LEAK_999\n").unwrap();
    std::fs::write(repo.join(".env.example"), "API_KEY=your_key_here\n").unwrap();
    std::fs::write(repo.join("src/b.rs"), "pub fn beta() -> i32 { 200 }\n").unwrap();
    run_git(repo, &["add", "src/b.rs"]);

    // 4a. staged: true -> mostra apenas src/b.rs
    let staged_res = client
        .git_diff(
            repo,
            GitDiffOptions {
                staged: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(staged_res.files.len(), 1);
    assert_eq!(staged_res.files[0].path, "src/b.rs");

    // 4b. patch: true no working tree -> redige .env e mantém src/a.rs e .env.example
    let patch_res = client
        .git_diff(
            repo,
            GitDiffOptions {
                patch: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let patch_txt = patch_res.patch.expect("patch deveria estar presente");
    assert!(
        patch_txt.contains("[redacted secret diff]"),
        "Diff de .env deveria ser redigido: {patch_txt}"
    );
    assert!(
        !patch_txt.contains("TOP_SECRET_LEAK_999") && !patch_txt.contains("initial_secret_111"),
        "Segredo de .env vazou no patch: {patch_txt}"
    );
    assert!(
        patch_txt.contains("your_key_here"),
        ".env.example não deveria ser redigido: {patch_txt}"
    );
    assert!(patch_txt.contains("pub fn alpha() -> i32 { 99 }"));

    // 4c. Filtro path: "src/a.rs" -> restringe apenas a src/a.rs
    let filtered = client
        .git_diff(
            repo,
            GitDiffOptions {
                path: Some("src/a.rs".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(filtered.files.len(), 1);
    assert_eq!(filtered.files[0].path, "src/a.rs");

    // 5. smg.recent (todos os commits + filtro path + files: true)
    let recent_all = client
        .git_recent(
            repo,
            GitRecentOptions {
                limit: 10,
                path: None,
                files: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(recent_all.len(), 2);
    assert_eq!(recent_all[0].subject, "fix: update beta return value");
    assert_eq!(recent_all[0].files, vec!["src/b.rs"]);
    assert_eq!(recent_all[1].subject, "feat: initial commit");

    let recent_a = client
        .git_recent(
            repo,
            GitRecentOptions {
                limit: 10,
                path: Some("src/a.rs".into()),
                files: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(recent_a.len(), 1);
    assert_eq!(recent_a[0].subject, "feat: initial commit");

    // 6. Erro limpo fora de repositório Git sem derrubar o daemon
    let non_git_err = client
        .git_diff(non_git_dir.path(), GitDiffOptions::default())
        .await
        .unwrap_err();
    assert!(
        non_git_err.to_string().contains("não é um repositório Git"),
        "Mensagem esperada fora de repo Git: {non_git_err}"
    );
    assert!(client.health().await.unwrap().ok);

    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}
