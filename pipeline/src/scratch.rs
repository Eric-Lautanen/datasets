//! Root scratch sweep: compiler artifacts that stray `rustc` runs leave
//! in the repo root (`*.exe`, `*.rlib`, `*.rmeta`, `*.pdb`). Only direct
//! child files with one of those extensions are removed; source, data,
//! directories and symlinks are never touched.

use std::path::{Path, PathBuf};

const ARTIFACT_EXTS: [&str; 4] = ["exe", "rlib", "rmeta", "pdb"];

/// Outcome of one sweep: what was removed (or would be, in a dry run)
/// and which files could not be removed (for example a running exe).
pub struct Sweep {
    pub removed: Vec<PathBuf>,
    pub failed: Vec<String>,
}

/// True for a direct child file of `root` with a compiler artifact
/// extension, compared case-insensitively.
pub fn is_scratch_artifact(root: &Path, path: &Path) -> bool {
    if path.parent() != Some(root) {
        return false;
    }
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    ARTIFACT_EXTS
        .iter()
        .any(|artifact| ext.eq_ignore_ascii_case(artifact))
}

/// List root-level compiler artifacts, sorted by path.
pub fn list_scratch(root: &Path) -> Result<Vec<PathBuf>, String> {
    let entries =
        std::fs::read_dir(root).map_err(|e| format!("cannot read {}: {e}", root.display()))?;
    let mut found = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("cannot read {}: {e}", root.display()))?;
        let path = entry.path();
        let is_file = entry.file_type().map(|t| t.is_file()).unwrap_or(false);
        if is_file && is_scratch_artifact(root, &path) {
            found.push(path);
        }
    }
    found.sort();
    Ok(found)
}

/// Remove root-level compiler artifacts. With `dry_run` nothing is
/// deleted and the returned paths are the ones that would be removed.
pub fn sweep_scratch(root: &Path, dry_run: bool) -> Result<Sweep, String> {
    let found = list_scratch(root)?;
    if dry_run {
        return Ok(Sweep {
            removed: found,
            failed: Vec::new(),
        });
    }
    let mut removed = Vec::new();
    let mut failed = Vec::new();
    for path in found {
        match std::fs::remove_file(&path) {
            Ok(()) => removed.push(path),
            Err(e) => failed.push(format!("{}: {e}", path.display())),
        }
    }
    Ok(Sweep { removed, failed })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "datasets-pipeline-scratch-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn sweeps_only_root_compiler_artifacts() {
        let dir = temp_dir("sweep");
        for name in ["a.exe", "b.rlib", "c.rmeta", "d.pdb", "upper.EXE"] {
            std::fs::write(dir.join(name), b"x").expect("write artifact");
        }
        for name in ["keep.rs", "keep.txt", "keep.exe.bak"] {
            std::fs::write(dir.join(name), b"x").expect("write keeper");
        }
        std::fs::create_dir_all(dir.join("sub")).expect("create subdir");
        std::fs::write(dir.join("sub/nested.exe"), b"x").expect("write nested");

        let dry = sweep_scratch(&dir, true).expect("dry run");
        assert_eq!(dry.removed.len(), 5);
        assert!(dry.failed.is_empty());
        assert!(dir.join("a.exe").is_file());

        let sweep = sweep_scratch(&dir, false).expect("sweep");
        assert_eq!(sweep.removed.len(), 5);
        assert!(sweep.failed.is_empty());
        assert!(!dir.join("a.exe").exists());
        assert!(!dir.join("upper.EXE").exists());
        assert!(dir.join("keep.rs").is_file());
        assert!(dir.join("keep.txt").is_file());
        assert!(dir.join("keep.exe.bak").is_file());
        assert!(dir.join("sub/nested.exe").is_file());

        let again = sweep_scratch(&dir, false).expect("second sweep");
        assert!(again.removed.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
