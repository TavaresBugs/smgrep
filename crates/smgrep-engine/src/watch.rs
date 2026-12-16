//! File watcher cross-platform (Linux `inotify`, macOS `FSEvents`, Windows `ReadDirectoryChangesW`).
//!
//! Unifica as regras de ignore (`.gitignore`, `.ckignore`, `.smgrepignore`, `.osgrepignore`)
//! e inclui debounce configurável por workspace.

use crate::ignore_rules::{build_ignore_matcher, is_ignored_by_watcher};
use anyhow::{anyhow, Result};
use ignore::gitignore::Gitignore;
use notify::event::ModifyKind;
use notify::{EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use notify_debouncer_full::{new_debouncer, DebounceEventResult, Debouncer, FileIdMap};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileEvent {
    Modified(PathBuf),
    Deleted(PathBuf),
    Renamed(PathBuf, PathBuf),
}

pub struct FileWatcher {
    root: PathBuf,
    debouncer: Option<Debouncer<RecommendedWatcher, FileIdMap>>,
    receiver: Option<Receiver<DebounceEventResult>>,
    ignore_matcher: Option<Gitignore>,
}

impl FileWatcher {
    pub fn new(root: PathBuf) -> Self {
        let ignore_matcher = build_ignore_matcher(&root);
        Self {
            root,
            debouncer: None,
            receiver: None,
            ignore_matcher,
        }
    }

    /// Inicia monitoramento recursivo com debounce usando o backend nativo do sistema operacional.
    pub fn start(&mut self, debounce_ms: u64) -> Result<()> {
        let (tx, rx) = channel();
        let mut debouncer = new_debouncer(Duration::from_millis(debounce_ms), None, tx)
            .map_err(|e| anyhow!("Falha ao inicializar FileWatcher nativo: {e}"))?;

        debouncer
            .watcher()
            .watch(&self.root, RecursiveMode::Recursive)
            .map_err(|e| anyhow!("Falha ao monitorar diretório {}: {e}", self.root.display()))?;

        self.debouncer = Some(debouncer);
        self.receiver = Some(rx);
        Ok(())
    }

    /// Para o monitoramento liberando descritores de arquivo do SO.
    pub fn stop(&mut self) {
        self.debouncer = None;
        self.receiver = None;
    }

    pub fn is_running(&self) -> bool {
        self.debouncer.is_some()
    }

    /// Drena eventos pendentes filtrados pelas regras unificadas de ignore (não-bloqueante).
    pub fn poll_events(&self) -> Vec<FileEvent> {
        let Some(ref rx) = self.receiver else {
            return Vec::new();
        };

        let mut events = Vec::new();
        while let Ok(res) = rx.try_recv() {
            if let Ok(debounced) = res {
                for ev in debounced {
                    self.translate_event(&ev.event, &mut events);
                }
            }
        }
        events
    }

    fn is_ignored(&self, path: &Path) -> bool {
        is_ignored_by_watcher(&self.root, path, self.ignore_matcher.as_ref())
    }

    fn translate_event(&self, ev: &notify::Event, out: &mut Vec<FileEvent>) {
        match &ev.kind {
            EventKind::Create(_)
            | EventKind::Modify(ModifyKind::Data(_))
            | EventKind::Modify(ModifyKind::Any) => {
                for path in &ev.paths {
                    if !self.is_ignored(path) && path.is_file() {
                        out.push(FileEvent::Modified(path.clone()));
                    }
                }
            }
            EventKind::Remove(_) => {
                for path in &ev.paths {
                    if !self.is_ignored(path) {
                        out.push(FileEvent::Deleted(path.clone()));
                    }
                }
            }
            EventKind::Modify(ModifyKind::Name(_)) if ev.paths.len() == 2 => {
                let from = &ev.paths[0];
                let to = &ev.paths[1];
                if !self.is_ignored(from) || !self.is_ignored(to) {
                    out.push(FileEvent::Renamed(from.clone(), to.clone()));
                }
            }
            EventKind::Modify(ModifyKind::Name(_)) => {
                for path in &ev.paths {
                    if !self.is_ignored(path) {
                        if path.is_file() {
                            out.push(FileEvent::Modified(path.clone()));
                        } else {
                            out.push(FileEvent::Deleted(path.clone()));
                        }
                    }
                }
            }
            _ => {}
        }
    }
}
