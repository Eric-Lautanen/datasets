//! Stale-binary guard for `pipeline add`.
//!
//! A prebuilt binary can be older than the gate source it is supposed
//! to run. That happened once: a `target/release/pipeline.exe` built
//! before the append code gate accepted rows whose Rust block had a
//! real type error, because the gate code was not in that binary.
//!
//! So `add` asks this module first. If any file that can change the
//! gate is newer than the running executable, the door stays shut and
//! the error says which file and how to rebuild. A fresh binary (one
//! `cargo build` or `cargo run` just made) passes.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

const REBUILD_HINT: &str = "Rebuild it: cargo build --release --manifest-path pipeline/Cargo.toml \
     (or start it with `cargo run --manifest-path pipeline/Cargo.toml -- ...`)";

/// The files whose content decides what the gate does: the manifest and
/// every `.rs` file under `src/`.
fn gate_sources(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let manifest = root.join("Cargo.toml");
    if manifest.is_file() {
        files.push(manifest);
    }
    let mut stack = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                files.push(path);
            }
        }
    }
    files
}

/// Newest source file in `root`, with its time. Errors when there is
/// nothing to compare against, so a wrong path cannot pass as fresh.
pub fn newest_source(root: &Path) -> Result<(PathBuf, SystemTime), String> {
    let mut newest: Option<(PathBuf, SystemTime)> = None;
    for file in gate_sources(root) {
        let time = std::fs::metadata(&file)
            .and_then(|m| m.modified())
            .map_err(|e| format!("cannot read the time of {}: {e}", file.display()))?;
        if newest.as_ref().is_none_or(|(_, best)| time > *best) {
            newest = Some((file, time));
        }
    }
    newest.ok_or_else(|| {
        format!(
            "no gate source found under {} (looked for Cargo.toml and src/*.rs)",
            root.display()
        )
    })
}

/// The rule, as a pure function so it is easy to test: the binary must
/// be at least as new as the newest source file.
pub fn verdict(
    exe: &Path,
    exe_time: SystemTime,
    newest: &Path,
    newest_time: SystemTime,
) -> Result<(), String> {
    if newest_time > exe_time {
        return Err(format!(
            "refusing to add: {} is older than its gate source ({}). \
             A stale binary cannot check fmt, rustc or clippy, so a row \
             could land with broken code. {REBUILD_HINT}",
            exe.display(),
            newest.display()
        ));
    }
    Ok(())
}

/// Compare the running executable with the crate it was built from.
/// When the crate root cannot be found (a copied binary), the check
/// steps aside instead of refusing every add.
pub fn check_exe(exe: &Path) -> Result<(), String> {
    let root = match crate_root_for(exe) {
        Some(r) => r,
        None => return Ok(()),
    };
    let exe_time = std::fs::metadata(exe)
        .and_then(|m| m.modified())
        .map_err(|e| format!("cannot read the time of {}: {e}", exe.display()))?;
    let (newest, newest_time) = newest_source(&root)?;
    verdict(exe, exe_time, &newest, newest_time)
}

/// Same check for the binary now running. `add` calls this before it
/// reads a single row.
pub fn check_running_binary() -> Result<(), String> {
    let exe =
        std::env::current_exe().map_err(|e| format!("cannot find the running binary: {e}"))?;
    check_exe(&exe)
}

/// Walk up from the executable to the crate root: the nearest folder
/// that holds both `Cargo.toml` and `src/` (target/debug or
/// target/release sit two levels below it).
fn crate_root_for(exe: &Path) -> Option<PathBuf> {
    let mut dir = exe.parent()?;
    for _ in 0..4 {
        if dir.join("Cargo.toml").is_file() && dir.join("src").is_dir() {
            return Some(dir.to_path_buf());
        }
        dir = dir.parent()?;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime};

    /// A fresh folder per test, removed when the test ends.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Scratch {
            let dir = std::env::temp_dir().join(format!("pipeline-fresh-{name}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }

        fn write(&self, rel: &str, text: &str) -> PathBuf {
            let path = self.0.join(rel);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(&path, text).unwrap();
            path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn stale_binary_is_refused_with_the_file_and_the_fix() {
        let now = SystemTime::now();
        let err = verdict(
            Path::new("target/release/pipeline.exe"),
            now,
            Path::new("src/corpus.rs"),
            now + Duration::from_secs(5),
        )
        .unwrap_err();
        assert!(err.contains("refusing to add"), "{err}");
        assert!(err.contains("src/corpus.rs"), "{err}");
        assert!(err.contains("cargo build --release"), "{err}");
    }

    #[test]
    fn a_binary_as_new_as_its_source_passes() {
        let now = SystemTime::now();
        let ok = verdict(
            Path::new("target/debug/pipeline.exe"),
            now,
            Path::new("src/corpus.rs"),
            now,
        );
        assert!(ok.is_ok(), "{ok:?}");
    }

    #[test]
    fn a_binary_newer_than_its_source_passes() {
        let now = SystemTime::now();
        let ok = verdict(
            Path::new("target/debug/pipeline.exe"),
            now + Duration::from_secs(60),
            Path::new("src/corpus.rs"),
            now,
        );
        assert!(ok.is_ok(), "{ok:?}");
    }

    #[test]
    fn newest_source_walks_src_and_the_manifest() {
        let dir = Scratch::new("newest");
        dir.write("src/main.rs", "fn main() {}\n");
        std::thread::sleep(Duration::from_millis(30));
        dir.write("Cargo.toml", "[package]\nname = \"x\"\n");
        std::thread::sleep(Duration::from_millis(30));
        let last = dir.write("src/nested/deep.rs", "// last\n");
        let (newest, _) = newest_source(&dir.0).unwrap();
        assert_eq!(newest, last);
    }

    #[test]
    fn an_empty_crate_root_is_an_error_not_a_pass() {
        let dir = Scratch::new("empty");
        let err = newest_source(&dir.0).unwrap_err();
        assert!(err.contains("no gate source"), "{err}");
    }

    #[test]
    fn crate_root_is_found_two_levels_above_the_binary() {
        let dir = Scratch::new("root");
        dir.write("Cargo.toml", "[package]\nname = \"pipeline\"\n");
        dir.write("src/main.rs", "fn main() {}\n");
        let exe = dir.write("target/debug/pipeline.exe", "");
        let root = crate_root_for(&exe).unwrap();
        assert_eq!(root, dir.0);
    }

    #[test]
    fn a_copied_binary_without_a_crate_steps_aside() {
        let dir = Scratch::new("nocratesrc");
        let exe = dir.write("pipeline.exe", "");
        assert_eq!(crate_root_for(&exe), None);
        assert!(check_exe(&exe).is_ok());
    }
}
