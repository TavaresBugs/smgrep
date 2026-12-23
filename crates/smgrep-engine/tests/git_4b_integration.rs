//! Integration tests for defensive Git helpers (`smg.diff` and `smg.recent`).

mod common;

use common::{mock_model_pool, run_git, test_daemon_config};
use smgrep_core::{GitDiffOptions, GitRecentOptions};
use smgrep_engine::daemon::{start_daemon, DaemonClient};
use std::path::Path;
use tempfile::TempDir;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn git_diff_and_recent_defensive_full_suite() {
    let runtime = TempDir::new().unwrap();
    let repo_dir = TempDir::new().unwrap();
    let non_git_dir = TempDir::new().unwrap();
    let repo = repo_dir.path();

    run_git(repo, &["init", "-b", "main"]);
    std::fs::create_dir_all(repo.join("src")).unwrap();
    std::fs::create_dir_all(repo.join("café")).unwrap();
    std::fs::create_dir_all(repo.join("dir one two")).unwrap();
    std::fs::create_dir_all(repo.join("certs")).unwrap();
    std::fs::create_dir_all(repo.join("secrets")).unwrap();
    std::fs::write(repo.join("src/a.rs"), "pub fn alpha() -> i32 { 1 }\n").unwrap();
    std::fs::write(repo.join("src/b.rs"), "pub fn beta() -> i32 { 2 }\n").unwrap();
    std::fs::write(repo.join(".env"), "API_KEY=initial_secret_111\n").unwrap();
    std::fs::write(repo.join("café/.env"), "TOKEN=initial_cafe\n").unwrap();
    std::fs::write(repo.join("dir one two/.env"), "TOKEN=initial_space\n").unwrap();
    std::fs::write(repo.join("certs/server.pem"), "initial_pem\n").unwrap();
    std::fs::write(repo.join("secrets/tls.key"), "initial_key\n").unwrap();
    std::fs::write(repo.join(".env.example"), "API_KEY=replace_me\n").unwrap();
    run_git(repo, &["add", "."]);
    run_git(repo, &["commit", "-m", "feat: initial commit"]);

    std::fs::write(repo.join("src/b.rs"), "pub fn beta() -> i32 { 20 }\n").unwrap();
    run_git(repo, &["add", "src/b.rs"]);
    run_git(repo, &["commit", "-m", "fix: update beta return value"]);

    let daemon = start_daemon(test_daemon_config(runtime.path()), mock_model_pool())
        .await
        .unwrap();
    let client = DaemonClient::from_info(&daemon.info);

    // 1. Clean repo -> clean: true
    let clean_res = client
        .git_diff(repo, GitDiffOptions::default())
        .await
        .unwrap();
    assert_eq!(clean_res.branch, "main");
    assert!(clean_res.clean);
    assert!(clean_res.files.is_empty());
    assert!(clean_res.patch.is_none());

    // 2. Range HEAD~1..HEAD works cleanly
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

    // 3. Strict rejection of `base` starting with '-' (argument injection)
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
        err_flag.to_string().contains("rejected for safety")
            || err_flag.to_string().contains("cannot start with '-'"),
        "Should reject base starting with '-': {err_flag}"
    );
    assert!(!Path::new("/tmp/pwned").exists());

    // 4. Working tree edits (src/a.rs + .env + accented/space .env + .pem/.key + .env.example) + staged src/b.rs
    let gh_tok = format!("{}{}", "ghp_", "9876543210ZyXwVuTsRq12");
    let pem_begin = format!("{}PRIVATE KEY-----", "-----BEGIN ");
    let pem_end = format!("{}PRIVATE KEY-----", "-----END ");

    std::fs::write(
        repo.join("src/a.rs"),
        format!(
            "pub fn alpha() -> i32 {{ 99 }}\n\
             const TOK: &str = \"{gh_tok}\";\n\
             const K: &str = \"\n{pem_begin}\nFAKE_INLINE_PEM_BODY_XYZ\n{pem_end}\n\";\n"
        ),
    )
    .unwrap();
    std::fs::write(repo.join(".env"), "API_KEY=TOP_SECRET_LEAK_999\n").unwrap();
    std::fs::write(repo.join("café/.env"), "TOKEN=CAFE_SECRET_LEAK_111\n").unwrap();
    std::fs::write(
        repo.join("dir one two/.env"),
        "TOKEN=SPACE_SECRET_LEAK_222\n",
    )
    .unwrap();
    std::fs::write(repo.join("certs/server.pem"), "PEM_SECRET_LEAK_333\n").unwrap();
    std::fs::write(repo.join("secrets/tls.key"), "KEY_SECRET_LEAK_444\n").unwrap();
    std::fs::write(repo.join(".env.example"), "API_KEY=your_key_here\n").unwrap();
    std::fs::write(repo.join("src/b.rs"), "pub fn beta() -> i32 { 200 }\n").unwrap();
    run_git(repo, &["add", "src/b.rs"]);

    // 4a. staged: true -> shows only src/b.rs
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

    // 4b. patch: true on working tree -> redacts all secret files & inline credentials while keeping src/a.rs and .env.example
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
    let patch_txt = patch_res.patch.expect("patch should be present");
    assert!(
        patch_txt.contains("[redacted secret diff]"),
        ".env diff should be redacted: {patch_txt}"
    );
    for leak in [
        "TOP_SECRET_LEAK_999",
        "initial_secret_111",
        "CAFE_SECRET_LEAK_111",
        "SPACE_SECRET_LEAK_222",
        "PEM_SECRET_LEAK_333",
        "KEY_SECRET_LEAK_444",
        gh_tok.as_str(),
        "FAKE_INLINE_PEM_BODY_XYZ",
    ] {
        assert!(
            !patch_txt.contains(leak),
            "secret leaked into patch output ({leak}): {patch_txt}"
        );
    }
    assert!(patch_txt.contains("[redacted secret]"));
    assert!(patch_txt.contains("[redacted private key]"));
    assert!(
        patch_txt.contains("your_key_here"),
        ".env.example should not be redacted: {patch_txt}"
    );
    assert!(patch_txt.contains("pub fn alpha() -> i32 { 99 }"));

    // 4c. path filter: "src/a.rs" -> restricts diff to src/a.rs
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

    // 5. smg.recent (all commits + path filter + files: true)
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

    // 6. Clean error outside a Git repo without crashing daemon
    let non_git_err = client
        .git_diff(non_git_dir.path(), GitDiffOptions::default())
        .await
        .unwrap_err();
    assert!(
        non_git_err.to_string().contains("not a Git repository"),
        "Expected non-git error message, got: {non_git_err}"
    );
    assert!(client.health().await.unwrap().ok);

    client.shutdown().await.unwrap();
    daemon.join_handle.await.unwrap().unwrap();
}
