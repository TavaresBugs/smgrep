//! Lets a search started in a subfolder use the index at the root of the project.

use crate::store::{IndexManifest, INDEX_DIR_NAME};
use anyhow::Result;
use smgrep_core::{PathFilter, SearchHit, SearchOptions};
use std::path::{Component, Path, PathBuf};

/// The folder a search was started in and the folder whose index answers it.
///
/// Like `grep`, a search covers the folder it starts in and prints paths relative to it, so they
/// open from there.
pub struct IndexScope {
    dir: PathBuf,
    root: PathBuf,
    /// `dir` relative to `root`, one entry per folder. Empty when they are the same.
    sub: Vec<String>,
}

impl IndexScope {
    /// Uses the nearest index from `dir` up to the root of its Git repository. Without one, or
    /// outside Git, only `dir` counts and the search reports the missing index.
    pub fn find(dir: &Path) -> Result<Self> {
        let dir = dir.canonicalize()?;
        let mut indexed = None;
        let mut root = dir.clone();
        for folder in dir.ancestors() {
            if indexed.is_none() && IndexManifest::exists(&folder.join(INDEX_DIR_NAME)) {
                indexed = Some(folder);
            }
            if folder.join(".git").exists() {
                root = indexed.unwrap_or(&dir).to_path_buf();
                break;
            }
        }
        let sub = names(dir.strip_prefix(&root)?);
        Ok(Self { dir, root, sub })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Rewrites the path filters, given relative to `dir`, for the index at `root`.
    pub fn widen(&self, mut opts: SearchOptions) -> Result<SearchOptions> {
        if self.sub.is_empty() {
            return Ok(opts);
        }
        let patterns = opts
            .path
            .take()
            .map(|p| p.to_patterns())
            .unwrap_or_default();
        let mut filters = Vec::with_capacity(patterns.len() + 1);
        if patterns.iter().all(|p| p.starts_with('!')) {
            filters.push(self.sub.join("/"));
        }
        for pattern in &patterns {
            let (not, path) = match pattern.strip_prefix('!') {
                Some(rest) => ("!", rest.trim()),
                None => ("", pattern.as_str()),
            };
            filters.push(format!("{not}{}", self.path_in_index(path)?));
        }
        opts.path = PathFilter::from_vec(filters);
        Ok(opts)
    }

    /// Makes the paths of `hits`, relative to `root`, relative to `dir`.
    pub fn localize(&self, mut hits: Vec<SearchHit>) -> Vec<SearchHit> {
        if !self.sub.is_empty() {
            let prefix = format!("{}/", self.sub.join("/"));
            for hit in &mut hits {
                if let Some(rest) = hit.path.strip_prefix(&prefix) {
                    hit.path = rest.to_string();
                }
            }
        }
        hits
    }

    /// Says that only a part of the project was searched. `root_allowed` adds how to search all of
    /// it, for callers that may use the root of the project.
    pub fn note(&self, root_allowed: bool) -> Option<String> {
        if self.sub.is_empty() {
            return None;
        }
        let mut note = format!("Searched only {}/.", self.sub.join("/"));
        if root_allowed {
            note.push_str(" For the whole project: --root ");
            note.push_str(&self.root.to_string_lossy());
        }
        Some(note)
    }

    fn path_in_index(&self, raw: &str) -> Result<String> {
        let path = Path::new(raw);
        // Before touching the separators: on Windows, `dir` only matches in its own form.
        let inside = path.strip_prefix(&self.dir).unwrap_or(path);
        let slashed = inside.to_string_lossy().replace('\\', "/");
        let mut parts = self.sub.clone();
        for part in Path::new(&slashed).components() {
            match part {
                Component::CurDir => {}
                Component::Normal(name) => parts.push(name.to_string_lossy().into_owned()),
                Component::ParentDir if parts.len() > self.sub.len() => {
                    parts.pop();
                }
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => anyhow::bail!(
                    "`{raw}` is outside {}/, where this search started. Add --root {} and give paths from there",
                    self.sub.join("/"),
                    self.root.display()
                ),
            }
        }
        Ok(parts.join("/"))
    }
}

fn names(path: &Path) -> Vec<String> {
    path.components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Git project with an index at its root and the folder `apps/web`.
    fn project(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("smgrep-scope-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("apps/web")).unwrap();
        std::fs::create_dir_all(root.join(".git")).unwrap();
        IndexManifest::new("any", 1)
            .save(&root.join(INDEX_DIR_NAME))
            .unwrap();
        root.canonicalize().unwrap()
    }

    fn filters(scope: &IndexScope, paths: &[&str]) -> Result<Vec<String>> {
        let opts = SearchOptions {
            path: PathFilter::from_vec(paths.iter().map(|p| p.to_string()).collect()),
            ..SearchOptions::default()
        };
        let widened = scope.widen(opts)?;
        Ok(widened.path.map(|p| p.to_patterns()).unwrap_or_default())
    }

    #[test]
    fn a_subfolder_uses_the_index_of_its_project() {
        let root = project("sub");
        let scope = IndexScope::find(&root.join("apps/web")).unwrap();
        assert_eq!(scope.root(), root);
        assert_eq!(scope.dir(), root.join("apps/web"));
        assert_eq!(scope.note(false).unwrap(), "Searched only apps/web/.");
        assert!(scope.note(true).unwrap().contains("--root"));

        assert_eq!(filters(&scope, &[]).unwrap(), ["apps/web"]);
        assert_eq!(filters(&scope, &["."]).unwrap(), ["apps/web"]);
        assert_eq!(
            filters(&scope, &["./src/,lib", "!src/gen"]).unwrap(),
            ["apps/web/src", "apps/web/lib", "!apps/web/src/gen"]
        );
        assert_eq!(
            filters(&scope, &["!src/gen"]).unwrap(),
            ["apps/web", "!apps/web/src/gen"]
        );
        assert_eq!(filters(&scope, &["src/../lib"]).unwrap(), ["apps/web/lib"]);
        let inside = root.join("apps/web/src");
        assert_eq!(
            filters(&scope, &[inside.to_str().unwrap()]).unwrap(),
            ["apps/web/src"]
        );
        for outside in ["../api", "src/../../api", "/etc"] {
            let err = filters(&scope, &[outside]).unwrap_err().to_string();
            assert!(err.contains("--root"), "{outside}: {err}");
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn at_the_root_nothing_changes() {
        let root = project("root");
        let scope = IndexScope::find(&root).unwrap();
        assert_eq!(scope.root(), root);
        assert!(scope.note(true).is_none());
        assert!(filters(&scope, &[]).unwrap().is_empty());
        assert_eq!(filters(&scope, &["../x"]).unwrap(), ["../x"]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_nearest_index_wins_and_another_repository_is_never_used() {
        let root = project("nested");
        let web = root.join("apps/web");
        IndexManifest::new("any", 1)
            .save(&web.join(INDEX_DIR_NAME))
            .unwrap();
        assert_eq!(IndexScope::find(&web).unwrap().root(), web);

        // A worktree or submodule marks its root with a `.git` file.
        let inner = root.join("inner/src");
        std::fs::create_dir_all(&inner).unwrap();
        std::fs::write(root.join("inner/.git"), "gitdir: elsewhere\n").unwrap();
        assert_eq!(IndexScope::find(&inner).unwrap().root(), inner);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn hits_open_from_the_folder_the_search_started_in() {
        let root = project("hits");
        let scope = IndexScope::find(&root.join("apps/web")).unwrap();
        let hit: SearchHit = serde_json::from_value(serde_json::json!({
            "path": "apps/web/src/a.ts", "start_line": 1, "end_line": 2, "score": 1.0
        }))
        .unwrap();
        assert_eq!(scope.localize(vec![hit])[0].path, "src/a.ts");
        std::fs::remove_dir_all(root).unwrap();
    }
}
