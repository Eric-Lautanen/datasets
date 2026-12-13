//! `check-rust`: every Rust example we ship must be rustfmt-clean and
//! compile warnings-free. Snippets are complete units (a `fn main`
//! program or a library-style block), never fragments, so the check is
//! meaningful; whole crates are gated by `pipeline gate` (fmt + clippy
//! `-D warnings` + tests) instead.
//!
//! The pipeline itself stays std-only: rustfmt/rustc are invoked as
//! external tools, never linked.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

struct Target {
    label: String,
    code: String,
    /// False for code_check=reject rows: those must FAIL the checks.
    expect_pass: bool,
}

/// Line-based extraction: only a line that is exactly ``` closes a
/// block, so doc-comment example fences (`/// ``` `) inside a block
/// do not truncate it.
pub fn extract_fences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur: Option<String> = None;
    for line in text.lines() {
        let t = line.trim();
        match cur.as_mut() {
            None => {
                if t.starts_with("```rust") || t.starts_with("```rs") {
                    cur = Some(String::new());
                }
            }
            Some(buf) => {
                if t == "```" {
                    let code = cur.take().expect("inside fence");
                    if !code.trim().is_empty() {
                        out.push(code);
                    }
                } else {
                    buf.push_str(line);
                    buf.push('\n');
                }
            }
        }
    }
    out
}

fn collect_from_file(path: &Path, targets: &mut Vec<Target>) -> Result<(), String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext == "rs" {
        let code = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        targets.push(Target {
            label: path.display().to_string(),
            code,
            expect_pass: true,
        });
    } else if ext == "jsonl" {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        for (i, line) in text.lines().enumerate() {
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.is_empty() {
                continue;
            }
            let v = crate::json::parse(line)
                .map_err(|e| format!("{}:{}: bad_json: {e}", path.display(), i + 1))?;
            if let Some(turns) = v.get("turns").and_then(crate::json::Value::as_arr) {
                for t in turns {
                    if let Some(text) = t.get("text").and_then(crate::json::Value::as_str) {
                        for (n, code) in extract_fences(text).into_iter().enumerate() {
                            let id = v
                                .get("id")
                                .and_then(crate::json::Value::as_str)
                                .unwrap_or("?");
                            targets.push(Target {
                                label: format!(
                                    "{}:{} {} block {}",
                                    path.display(),
                                    i + 1,
                                    id,
                                    n + 1
                                ),
                                code,
                                expect_pass: true,
                            });
                        }
                    }
                }
            }
            // Code-field rows (rust domain): code_check=reject must fail.
            if let Some(code) = v.get("code").and_then(crate::json::Value::as_str) {
                if !code.trim().is_empty() {
                    let id = v
                        .get("id")
                        .and_then(crate::json::Value::as_str)
                        .unwrap_or("?");
                    let expect_pass =
                        v.get("code_check").and_then(crate::json::Value::as_str) != Some("reject");
                    targets.push(Target {
                        label: format!("{}:{} {} code", path.display(), i + 1, id),
                        code: code.to_string(),
                        expect_pass,
                    });
                }
            }
        }
    }
    Ok(())
}

fn collect_paths(paths: &[PathBuf]) -> Result<Vec<Target>, String> {
    let mut targets = Vec::new();
    let mut stack: Vec<PathBuf> = paths.to_vec();
    while let Some(p) = stack.pop() {
        if p.is_dir() {
            let mut names: Vec<PathBuf> = Vec::new();
            if let Ok(entries) = std::fs::read_dir(&p) {
                for e in entries.flatten() {
                    names.push(e.path());
                }
            }
            names.sort();
            stack.extend(names.into_iter().rev());
        } else if p.is_file() {
            collect_from_file(&p, &mut targets)?;
        } else {
            return Err(format!("{} does not exist", p.display()));
        }
    }
    Ok(targets)
}

/// Hermetic child environment: clear everything except the vars the
/// toolchain itself needs to be found. Without this, `cargo run`
/// leaks CARGO_MANIFEST_DIR (and friends) into snippet compiles, so
/// a row using env!("CARGO_MANIFEST_DIR") passes the gate only when
/// launched via cargo and fails under the bare binary (Fable's find).
fn hermetic(mut cmd: Command) -> Command {
    cmd.env_clear();
    for key in [
        "PATH",
        "HOME",
        "USERPROFILE",
        "RUSTUP_HOME",
        "RUSTUP_TOOLCHAIN",
        "CARGO_HOME",
        "SYSTEMROOT",
    ] {
        if let Ok(v) = std::env::var(key) {
            cmd.env(key, v);
        }
    }
    cmd
}

fn tool_ok(tool: &str) -> bool {
    hermetic(Command::new(tool))
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn first_lines(s: &str, n: usize) -> String {
    s.lines().take(n).collect::<Vec<_>>().join("\n")
}

/// A real entry point, not the words "fn main" in a comment or doc
/// example: a non-comment line starting with `fn main(` (generic
/// `async fn main(` too). Block-comment interiors are skipped by
/// the leading-`*` guard.
fn has_main_fn(code: &str) -> bool {
    code.lines().any(|line| {
        let t = line.trim_start();
        if t.starts_with("//") || t.starts_with('*') || t.starts_with("/*") {
            return false;
        }
        t.starts_with("fn main(")
            || t.starts_with("pub fn main(")
            || t.starts_with("async fn main(")
    })
}

const COMPILE_TIMEOUT_SECS: u64 = 120;

/// Prefix on the clippy-cache contention error, so callers (scrape)
/// can tell a lock timeout from a real lint failure and retry.
pub const CLIPPY_LOCKED_PREFIX: &str = "clippy cache locked: ";

/// Kill a timed-out tool and its children (cargo clippy spawns
/// clippy-driver; killing cargo alone leaves the driver running).
/// Windows uses taskkill /T. Unix kills the child's process group
/// (run_timed_file spawns it as a group leader via process_group(0)).
fn kill_tree(pid: u32) {
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-KILL", &format!("-{pid}")])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = pid;
    }
}

/// Run a compile tool with stdout/stderr redirected to files (so a
/// chatty tool cannot deadlock on a full pipe while we poll), then
/// return its exit status. Kills the child past the timeout: a
/// runaway macro expansion must not hang the gate (often while
/// holding the corpus lock).
fn run_timed_file(
    cmd: &mut Command,
    timeout_secs: u64,
    what: &str,
    out_path: &Path,
    err_path: &Path,
) -> Result<std::process::ExitStatus, String> {
    let out_f = std::fs::File::create(out_path)
        .map_err(|e| format!("cannot create {}: {e}", out_path.display()))?;
    let err_f = std::fs::File::create(err_path)
        .map_err(|e| format!("cannot create {}: {e}", err_path.display()))?;
    cmd.stdout(std::process::Stdio::from(out_f))
        .stderr(std::process::Stdio::from(err_f));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("{what} failed to run: {e}"))?;
    let start = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) => {
                if start.elapsed().as_secs() >= timeout_secs.max(1) {
                    kill_tree(child.id());
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("{what} timed out after {timeout_secs}s"));
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            Err(e) => return Err(format!("waiting on {what} failed: {e}")),
        }
    }
}

fn run_tool_checks(src: &Path, code: &str, edition: &str, out: &Path) -> Result<(), String> {
    let dir = src.parent().unwrap_or_else(|| Path::new("."));
    let fmt_out = dir.join("rustfmt.stdout");
    let fmt_err = dir.join("rustfmt.stderr");
    let fmt_status = run_timed_file(
        hermetic(Command::new("rustfmt"))
            .args(["--edition", edition, "--check"])
            .arg(src),
        COMPILE_TIMEOUT_SECS,
        "rustfmt",
        &fmt_out,
        &fmt_err,
    )?;
    if !fmt_status.success() {
        let text = std::fs::read_to_string(&fmt_out).unwrap_or_default();
        return Err(format!(
            "rustfmt --check failed:\n{}",
            first_lines(&text, 12)
        ));
    }

    let crate_type = if has_main_fn(code) { "bin" } else { "lib" };
    let rustc_out = dir.join("rustc.stdout");
    let rustc_err = dir.join("rustc.stderr");
    let compiled = run_timed_file(
        hermetic(Command::new("rustc"))
            .args([
                "--edition",
                edition,
                "--crate-type",
                crate_type,
                "-D",
                "warnings",
            ])
            .arg(src)
            .args(["-o"])
            .arg(out),
        COMPILE_TIMEOUT_SECS,
        "rustc",
        &rustc_out,
        &rustc_err,
    )?;
    if !compiled.success() {
        let text = std::fs::read_to_string(&rustc_err).unwrap_or_default();
        return Err(format!(
            "rustc -D warnings failed:\n{}",
            first_lines(&text, 14)
        ));
    }
    Ok(())
}

fn check_one(target: &Target, dir: &Path, idx: usize, edition: &str) -> Result<(), String> {
    let src = dir.join(format!("snippet_{idx}.rs"));
    std::fs::write(&src, &target.code)
        .map_err(|e| format!("cannot write {}: {e}", src.display()))?;
    let out_name = if has_main_fn(&target.code) {
        format!("snippet_{idx}.exe")
    } else {
        format!("snippet_{idx}.rlib")
    };
    run_tool_checks(&src, &target.code, edition, &dir.join(out_name))
}

pub fn tools_available() -> bool {
    tool_ok("rustfmt") && tool_ok("rustc")
}

/// Execute-check one code-field snippet (fmt + rustc -D warnings).
/// Used by corpus validation and by the append door.
pub fn check_code_value(code: &str, edition: &str) -> Result<(), String> {
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let dir =
        std::env::temp_dir().join(format!("datasets-pipeline-code-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let src = dir.join("snippet.rs");
    let result = std::fs::write(&src, code)
        .map_err(|e| format!("cannot write {}: {e}", src.display()))
        .and_then(|()| {
            let out = if has_main_fn(code) {
                dir.join("snippet.exe")
            } else {
                dir.join("snippet.rlib")
            };
            run_tool_checks(&src, code, edition, &out)
        });
    let _ = std::fs::remove_dir_all(&dir);
    result
}

/// The append-time gate. `pipeline add` holds one of these for the
/// whole batch, so the clippy cache is locked once per run and every
/// fenced block is fmt + rustc + clippy clean before its row lands.
/// After this, no later step needs to compile the corpus.
pub struct CodeGate {
    cache_dir: PathBuf,
    _guard: ClippyGuard,
}

impl CodeGate {
    pub fn new(edition: &str) -> Result<CodeGate, String> {
        if !tools_available() {
            return Err("rustfmt/rustc not on PATH; cannot gate code at append".into());
        }
        if !tool_ok("cargo") {
            return Err("cargo not found on PATH (needed for the clippy gate)".into());
        }
        // Its own scratch crate: an add must not wait behind a long
        // `check-rust` sweep that holds the main cache for hours.
        let (cache_dir, guard) = clippy_cache_named("datasets-pipeline-clippy-add", edition)?;
        Ok(CodeGate {
            cache_dir,
            _guard: guard,
        })
    }

    /// fmt + rustc -D warnings + cargo clippy -D warnings for one block.
    pub fn gate(&self, code: &str, edition: &str) -> Result<(), String> {
        check_code_value(code, edition)?;
        clippy_check(code, &self.cache_dir)
    }

    /// Every rust fence in one text must pass the full gate; the error
    /// names the block so the author can fix it before appending again.
    pub fn gate_text(&self, text: &str, edition: &str) -> Result<(), String> {
        for (i, code) in extract_fences(text).into_iter().enumerate() {
            self.gate(&code, edition)
                .map_err(|e| format!("rust block {}: {e}", i + 1))?;
        }
        Ok(())
    }
}

/// Full gate for one snippet: fmt + rustc (check_code_value) plus
/// clippy when requested. Used by scrape-repos so repo rows meet
/// the same clippy bar as hand rows before they land.
pub fn check_code_full(code: &str, edition: &str, use_clippy: bool) -> Result<(), String> {
    check_code_value(code, edition)?;
    if use_clippy {
        let (cache_dir, _guard) = clippy_cache(edition)?;
        clippy_check(code, &cache_dir)?;
    }
    Ok(())
}

struct ClippyGuard {
    file: std::fs::File,
}

impl Drop for ClippyGuard {
    fn drop(&mut self) {
        // Unlock, but never delete the lock file (unlink race: a
        // successor may already hold the old inode open).
        let _ = self.file.unlock();
    }
}

/// Shared scratch cargo project for clippy checks, kept in the temp
/// dir so its target cache makes repeat runs cheap. A spin lock
/// serializes agents sharing the cache; stale locks break at 120 s.
fn clippy_cache(edition: &str) -> Result<(PathBuf, ClippyGuard), String> {
    clippy_cache_named("datasets-pipeline-clippy-cache", edition)
}

fn clippy_cache_named(name: &str, edition: &str) -> Result<(PathBuf, ClippyGuard), String> {
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(dir.join("src/bin"))
        .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let lock = dir.join(".clippy.lock");
    let f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&lock)
        .map_err(|e| format!("cannot open clippy lock {}: {e}", lock.display()))?;
    // Wait for the cache lock (a whole check-rust run holds it), but
    // never steal it: the OS releases the lock when the holder dies,
    // so polling try_lock serializes runners without the old
    // stale-break hazard.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        match f.try_lock() {
            Ok(()) => break,
            Err(std::fs::TryLockError::WouldBlock) => {
                if std::time::Instant::now() >= deadline {
                    return Err(format!(
                        "{CLIPPY_LOCKED_PREFIX}another check-rust run holds the cache"
                    ));
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            Err(std::fs::TryLockError::Error(e)) => {
                return Err(format!("cannot lock clippy cache {}: {e}", lock.display()));
            }
        }
    }
    let guard = ClippyGuard { file: f };
    let manifest = dir.join("Cargo.toml");
    if !manifest.is_file() {
        std::fs::write(
            &manifest,
            format!(
                "[package]\nname = \"pipeline-clippy-check\"\nversion = \"0.1.0\"\nedition = \"{edition}\"\n\n[workspace]\n"
            ),
        )
        .map_err(|e| format!("cannot write {}: {e}", manifest.display()))?;
    }
    let lib = dir.join("src/lib.rs");
    if !lib.is_file() {
        let _ = std::fs::write(&lib, "");
    }
    Ok((dir, guard))
}

fn clippy_error_lines(stderr: &str) -> String {
    let lines: Vec<&str> = stderr.lines().collect();
    let start = lines.iter().position(|l| l.contains("error")).unwrap_or(0);
    lines[start..]
        .iter()
        .take(14)
        .cloned()
        .collect::<Vec<_>>()
        .join("\n")
}

fn clippy_check(code: &str, cache_dir: &Path) -> Result<(), String> {
    // Snippets with fn main clippy as a bin; library-style snippets
    // (no main) clippy as the lib target. Stale files of the other
    // kind are removed so the scratch crate holds one target shape.
    let bin = cache_dir.join("src/bin/snippet.rs");
    let lib = cache_dir.join("src/lib.rs");
    let target_args: Vec<String> = if has_main_fn(code) {
        std::fs::write(&bin, code).map_err(|e| format!("cannot write {}: {e}", bin.display()))?;
        let _ = std::fs::remove_file(&lib);
        vec!["--bin".to_string(), "snippet".to_string()]
    } else {
        std::fs::write(&lib, code).map_err(|e| format!("cannot write {}: {e}", lib.display()))?;
        let _ = std::fs::remove_file(&bin);
        vec!["--lib".to_string()]
    };
    let clippy_out = cache_dir.join("clippy.stdout");
    let clippy_err = cache_dir.join("clippy.stderr");
    let status = run_timed_file(
        hermetic(Command::new("cargo"))
            .args(["clippy", "--manifest-path"])
            .arg(cache_dir.join("Cargo.toml"))
            .args(&target_args)
            .args(["--", "-D", "warnings"]),
        COMPILE_TIMEOUT_SECS,
        "cargo clippy",
        &clippy_out,
        &clippy_err,
    )?;
    if status.success() {
        Ok(())
    } else {
        let text = std::fs::read_to_string(&clippy_err).unwrap_or_default();
        Err(format!(
            "cargo clippy -D warnings failed:\n{}",
            clippy_error_lines(&text)
        ))
    }
}

/// Run a compiled bin snippet with a wall-clock timeout. Exit 0
/// (including recovered panics caught inside the program) passes;
/// nonzero exit or timeout fails. Output is discarded; the gate
/// judges behavior (terminates, exits 0), not printed text.
fn run_timed(exe: &Path, timeout_secs: u64) -> Result<(), String> {
    use std::time::{Duration, Instant};
    let mut child = hermetic(Command::new(exe))
        .current_dir(exe.parent().unwrap_or_else(|| Path::new(".")))
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("run failed to start {}: {e}", exe.display()))?;
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return if status.success() {
                    Ok(())
                } else {
                    Err(format!("snippet exited with {status}"))
                };
            }
            Ok(None) => {
                if start.elapsed() >= Duration::from_secs(timeout_secs.max(1)) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("snippet timed out after {timeout_secs}s"));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => return Err(format!("waiting on snippet failed: {e}")),
        }
    }
}

/// Returns (checked, failure messages).
pub fn check_paths(
    paths: &[PathBuf],
    edition: &str,
    use_clippy: bool,
    use_run: bool,
    run_timeout: u64,
) -> Result<(usize, Vec<String>), String> {
    if !tool_ok("rustfmt") {
        return Err("rustfmt not found on PATH (rustup component rustfmt)".into());
    }
    if !tool_ok("rustc") {
        return Err("rustc not found on PATH".into());
    }
    if use_clippy && !tool_ok("cargo") {
        return Err("cargo not found on PATH (needed for --clippy)".into());
    }
    let targets = collect_paths(paths)?;
    let clippy_ctx = if use_clippy && !targets.is_empty() {
        Some(clippy_cache(edition)?)
    } else {
        None
    };
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "datasets-pipeline-check-{}-{stamp}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let mut failures = Vec::new();
    for (i, t) in targets.iter().enumerate() {
        let result = check_one(t, &dir, i, edition)
            .and_then(|()| match &clippy_ctx {
                Some((cache_dir, _guard)) => clippy_check(&t.code, cache_dir),
                None => Ok(()),
            })
            .and_then(|()| {
                if use_run && has_main_fn(&t.code) {
                    run_timed(&dir.join(format!("snippet_{i}.exe")), run_timeout)
                        .map_err(|e| format!("run: {e}"))
                } else {
                    Ok(())
                }
            });
        match (t.expect_pass, result) {
            (true, Err(e)) => failures.push(format!("{}: {e}", t.label)),
            (false, Ok(())) => failures.push(format!(
                "{}: declared code_check=reject but snippet passes all enabled checks",
                t.label
            )),
            _ => {}
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok((targets.len(), failures))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_nested_doc_fences() {
        // A doc-comment example fence inside the block must not
        // truncate extraction (regression: doc_and_integration_tests).
        let text = "intro words here now.\n```rust\n/// # Examples\n///\n/// ```\n/// let x = 1;\n/// ```\npub fn one() -> u32 {\n    1\n}\n```\noutro words follow here.";
        let blocks = extract_fences(text);
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].contains("pub fn one"), "{blocks:?}");
        assert!(blocks[0].contains("/// ```"), "{blocks:?}");
    }

    #[test]
    fn child_env_is_hermetic() {
        // Launcher env (CARGO_MANIFEST_DIR from cargo run) must not
        // leak into snippet compiles; the toolchain whitelist stays.
        std::env::set_var("PIPELINE_TEST_LEAK", "1");
        let cmd = hermetic(Command::new("rustc"));
        let kept: Vec<String> = cmd
            .get_envs()
            .filter(|(_, v)| v.is_some())
            .map(|(k, _)| k.to_string_lossy().into_owned())
            .collect();
        std::env::remove_var("PIPELINE_TEST_LEAK");
        assert!(!kept.iter().any(|k| k == "PIPELINE_TEST_LEAK"), "{kept:?}");
        assert!(!kept.iter().any(|k| k == "CARGO_MANIFEST_DIR"), "{kept:?}");
        assert!(kept.iter().any(|k| k == "PATH"), "{kept:?}");
    }

    #[test]
    fn extracts_rust_fences_only() {
        let text = "here is code:\n```rust\nfn main() {}\n```\nand text:\n```python\nx=1\n```\n";
        let blocks = extract_fences(text);
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].contains("fn main"));
    }

    #[test]
    fn has_main_fn_ignores_comments_and_strings() {
        assert!(has_main_fn("fn main() {"));
        assert!(has_main_fn("pub fn main() {"));
        assert!(has_main_fn("async fn main() {"));
        assert!(!has_main_fn("// fn main() {"));
        assert!(!has_main_fn("/// calls fn main() {"));
        assert!(!has_main_fn("let s = \"fn main()\";"));
        assert!(!has_main_fn("fn helper() {"));
    }
}
