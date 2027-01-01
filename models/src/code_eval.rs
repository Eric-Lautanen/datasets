//! Frozen prompt suite and safe code checker (std only).
//!
//! Generated Rust is untrusted. Before it reaches rustc it is screened
//! against filesystem, network, process and FFI APIs. Compilation and
//! execution happen inside a fresh temporary directory, with a timeout,
//! stdin closed and output capped. The static screen is a fail-closed
//! denylist: a rejected reply never runs at all.

use crate::json;
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct Case {
    pub id: String,
    pub category: String,
    pub variant: String,
    pub prompt: String,
    pub expected: String,
}

#[derive(Debug, Clone)]
pub struct Suite {
    pub version: String,
    pub max_tokens: usize,
    pub cases: Vec<Case>,
}

pub fn load_suite(path: &Path) -> Result<Suite, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let value = json::parse(&text).map_err(|e| format!("{}: bad json: {e}", path.display()))?;
    let version = value
        .get("version")
        .and_then(json::Value::as_str)
        .ok_or_else(|| format!("{}: suite needs a string version", path.display()))?
        .to_string();
    let max_tokens = value
        .get("max_tokens")
        .and_then(|v| match v {
            json::Value::Num(n) => n.parse::<usize>().ok(),
            _ => None,
        })
        .filter(|n| *n > 0)
        .ok_or_else(|| format!("{}: suite needs a positive max_tokens", path.display()))?;
    let arr = value
        .get("cases")
        .and_then(json::Value::as_arr)
        .ok_or_else(|| format!("{}: suite needs a cases array", path.display()))?;
    if arr.is_empty() {
        return Err(format!("{}: suite has no cases", path.display()));
    }
    let mut cases = Vec::with_capacity(arr.len());
    let mut seen = BTreeSet::new();
    for (i, c) in arr.iter().enumerate() {
        let field = |key: &str| -> Result<String, String> {
            c.get(key)
                .and_then(json::Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("{}: case {i} needs string {key}", path.display()))
        };
        let id = field("id")?;
        if !seen.insert(id.clone()) {
            return Err(format!("{}: duplicate case id {id}", path.display()));
        }
        cases.push(Case {
            id,
            category: field("category")?,
            variant: field("variant")?,
            prompt: field("prompt")?,
            expected: field("expected")?,
        });
    }
    Ok(Suite {
        version,
        max_tokens,
        cases,
    })
}

/// Extract the first Rust fenced block from a reply. An untagged block
/// is accepted only when it looks like a complete program (has `fn main`).
pub fn extract_rust_code(reply: &str) -> Option<String> {
    let mut blocks: Vec<(String, String)> = Vec::new();
    let mut open: Option<(String, String)> = None;
    for line in reply.lines() {
        let trimmed = line.trim_start();
        if let Some((lang, body)) = open.as_mut() {
            if trimmed.trim_end().starts_with("```") {
                blocks.push((lang.clone(), std::mem::take(body)));
                open = None;
            } else {
                body.push_str(line);
                body.push('\n');
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("```") {
            let lang = rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '+' && c != '#')
                .to_ascii_lowercase();
            open = Some((lang, String::new()));
        }
    }
    if let Some((lang, body)) = open {
        blocks.push((lang, body));
    }
    let is_rust = |lang: &str| matches!(lang, "rust" | "rs");
    if let Some((_, body)) = blocks.iter().find(|(lang, _)| is_rust(lang)) {
        let trimmed = body.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    blocks
        .iter()
        .find(|(_, body)| body.contains("fn main") && !body.trim().is_empty())
        .map(|(_, body)| body.trim().to_string())
}

const DENY_SUBSTRINGS: &[&str] = &[
    "std::path",
    "std::ptr",
    "std::arch",
    "std::backtrace",
    "include_str!",
    "include_bytes!",
    "include!",
    "#[path",
    "externcrate",
    "extern\"",
    "unsafe",
    "asm!",
    "global_asm!",
];

const DENY_WORDS: &[&str] = &[
    "Command",
    "File",
    "OpenOptions",
    "TcpStream",
    "TcpListener",
    "UdpSocket",
    "SocketAddr",
    "DirBuilder",
    "read_dir",
    "read_link",
    "remove_file",
    "remove_dir",
    "create_dir",
    "create_dir_all",
    "hard_link",
    "canonicalize",
    "symlink",
    "TempDir",
    "fs",
    "net",
    "process",
    "env",
    "ffi",
    "os",
    "libc",
    "kernel32",
    "LoadLibrary",
    "GetProcAddress",
    "WinExec",
    "system",
    "exec",
    "spawn",
    "fork",
    "kill",
];

fn has_word(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > bytes.len() {
        return false;
    }
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0usize;
    while i + n.len() <= bytes.len() {
        if &bytes[i..i + n.len()] == n
            && (i == 0 || !is_ident(bytes[i - 1]))
            && (i + n.len() == bytes.len() || !is_ident(bytes[i + n.len()]))
        {
            return true;
        }
        i += 1;
    }
    false
}

/// Fail-closed static screen: reject any generated code that can reach
/// files, network, processes, FFI, or unsafe/nightly escape hatches.
pub fn screen_code(code: &str) -> Result<(), String> {
    let compact: String = code.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    for pat in DENY_SUBSTRINGS {
        if compact.contains(pat) {
            return Err(format!("blocked pattern {pat}"));
        }
    }
    for word in DENY_WORDS {
        if has_word(code, word) {
            return Err(format!("blocked word {word}"));
        }
    }
    Ok(())
}

pub fn normalized_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

pub fn answer_matches(stdout: &str, expected: &str) -> bool {
    let got = normalized_words(stdout);
    let want = normalized_words(expected);
    !want.is_empty() && got == want
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckOutcome {
    Correct { stdout: String },
    WrongAnswer { stdout: String },
    RuntimeError { status: String, stderr: String },
    CompileError { stderr: String },
    TimedOut { phase: &'static str },
    Blocked { reason: String },
    NoCode,
}

impl CheckOutcome {
    pub fn compiled(&self) -> bool {
        matches!(
            self,
            CheckOutcome::Correct { .. }
                | CheckOutcome::WrongAnswer { .. }
                | CheckOutcome::RuntimeError { .. }
                | CheckOutcome::TimedOut { phase: "run" }
        )
    }
    pub fn correct(&self) -> bool {
        matches!(self, CheckOutcome::Correct { .. })
    }
    pub fn label(&self) -> &'static str {
        match self {
            CheckOutcome::Correct { .. } => "correct",
            CheckOutcome::WrongAnswer { .. } => "wrong_answer",
            CheckOutcome::RuntimeError { .. } => "runtime_error",
            CheckOutcome::CompileError { .. } => "compile_error",
            CheckOutcome::TimedOut { phase } => {
                if *phase == "compile" {
                    "compile_timeout"
                } else {
                    "run_timeout"
                }
            }
            CheckOutcome::Blocked { .. } => "blocked",
            CheckOutcome::NoCode => "no_code",
        }
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Result<TempDir, String> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        for _ in 0..100 {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "tiny-model-code-eval-{}-{nanos}-{n}",
                std::process::id()
            ));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(TempDir(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("cannot create temp dir {}: {e}", path.display())),
            }
        }
        Err("cannot allocate a unique temp dir".into())
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn capped_read(path: &Path) -> String {
    const CAP: u64 = 8192;
    let mut out = Vec::new();
    let ok = File::open(path)
        .and_then(|f| f.take(CAP).read_to_end(&mut out))
        .is_ok();
    if ok {
        String::from_utf8_lossy(&out).to_string()
    } else {
        String::new()
    }
}

enum ProcResult {
    Done {
        success: bool,
        status: String,
        stdout: String,
        stderr: String,
    },
    TimedOut,
}

fn run_process(
    cmd: &mut Command,
    dir: &Path,
    timeout: Duration,
    tag: &str,
) -> Result<ProcResult, String> {
    let stdout_path = dir.join(format!("{tag}.stdout"));
    let stderr_path = dir.join(format!("{tag}.stderr"));
    let stdout = File::create(&stdout_path)
        .map_err(|e| format!("cannot create {}: {e}", stdout_path.display()))?;
    let stderr = File::create(&stderr_path)
        .map_err(|e| format!("cannot create {}: {e}", stderr_path.display()))?;
    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr));
    let mut child = cmd.spawn().map_err(|e| format!("cannot spawn: {e}"))?;
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return Ok(ProcResult::Done {
                    success: status.success(),
                    status: status.to_string(),
                    stdout: capped_read(&stdout_path),
                    stderr: capped_read(&stderr_path),
                });
            }
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Ok(ProcResult::TimedOut);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("wait failed: {e}"));
            }
        }
    }
}

/// Compile and run one Rust source snippet in an isolated temp dir.
/// The snippet is screened before it reaches rustc.
pub fn check_code(code: &str, expected: &str, run_timeout: Duration) -> CheckOutcome {
    if let Err(reason) = screen_code(code) {
        return CheckOutcome::Blocked { reason };
    }
    let tmp = match TempDir::new() {
        Ok(t) => t,
        Err(e) => {
            return CheckOutcome::RuntimeError {
                status: "temp_dir".into(),
                stderr: e,
            }
        }
    };
    let source = tmp.path().join("main.rs");
    if let Err(e) = std::fs::write(&source, code) {
        return CheckOutcome::RuntimeError {
            status: "write_source".into(),
            stderr: format!("cannot write {}: {e}", source.display()),
        };
    }
    let bin_name = if cfg!(windows) { "main.exe" } else { "main" };
    let bin_path = tmp.path().join(bin_name);
    let mut rustc = Command::new("rustc");
    rustc
        .arg("--edition")
        .arg("2021")
        .arg("-o")
        .arg(bin_name)
        .arg("main.rs")
        .current_dir(tmp.path());
    match run_process(&mut rustc, tmp.path(), Duration::from_secs(15), "compile") {
        Ok(ProcResult::TimedOut) => CheckOutcome::TimedOut { phase: "compile" },
        Ok(ProcResult::Done {
            success: false,
            stderr,
            ..
        }) => CheckOutcome::CompileError { stderr },
        Ok(ProcResult::Done { success: true, .. }) => {
            let mut run = Command::new(&bin_path);
            run.current_dir(tmp.path()).env("RUST_BACKTRACE", "0");
            match run_process(&mut run, tmp.path(), run_timeout, "run") {
                Ok(ProcResult::TimedOut) => CheckOutcome::TimedOut { phase: "run" },
                Ok(ProcResult::Done {
                    success: true,
                    stdout,
                    ..
                }) => {
                    if answer_matches(&stdout, expected) {
                        CheckOutcome::Correct { stdout }
                    } else {
                        CheckOutcome::WrongAnswer { stdout }
                    }
                }
                Ok(ProcResult::Done {
                    success: false,
                    status,
                    stderr,
                    ..
                }) => CheckOutcome::RuntimeError { status, stderr },
                Err(e) => CheckOutcome::RuntimeError {
                    status: "launch".into(),
                    stderr: e,
                },
            }
        }
        Err(e) => CheckOutcome::CompileError { stderr: e },
    }
}

pub fn check_reply(reply: &str, expected: &str, run_timeout: Duration) -> CheckOutcome {
    match extract_rust_code(reply) {
        Some(code) => check_code(&code, expected, run_timeout),
        None => CheckOutcome::NoCode,
    }
}

/// One reason the detector called a text repetitive.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct RepetitionHit {
    pub kind: &'static str,
    pub sample: String,
    pub count: usize,
}

/// Split assistant text into prose outside code and code inside fenced blocks
/// or inline backtick spans. Fence marker lines are not included in either part.
pub fn split_prose_and_code(text: &str) -> (String, String) {
    let mut prose = String::new();
    let mut code = String::new();
    let mut in_code = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            in_code = !in_code;
            continue;
        }
        if in_code {
            code.push_str(line);
            code.push('\n');
            continue;
        }
        for (index, part) in line.split('`').enumerate() {
            if index % 2 == 0 {
                if index > 0 {
                    prose.push(' ');
                }
                prose.push_str(part);
            } else if !part.is_empty() {
                code.push_str(part);
                code.push('\n');
            }
        }
        prose.push('\n');
    }
    (prose, code)
}

/// True when the reply repeats itself like a stuck decoder: repeated words,
/// repeated lines, repeated clauses, repeated 2..=4 word windows, or a
/// repeated chunk inside one long snake_case identifier (alpha_op_alpha_op).
/// Short normal identifiers and brace-only lines do not count.
pub fn has_repetition_loop(text: &str) -> bool {
    !repetition_hits(text).is_empty()
}

pub fn repetition_hits(text: &str) -> Vec<RepetitionHit> {
    let mut hits = BTreeSet::new();
    // Word loops are checked inside sentence chunks, so ordinary prose
    // that ends one sentence with the words that start the next is not slop.
    for chunk in text.split(['.', '!', '?', '\n']) {
        let words = normalized_words(chunk);
        // Three or more copies of one word in a row: "deposit, deposit, deposit".
        let mut start = 0usize;
        while start < words.len() {
            let mut end = start + 1;
            while end < words.len() && words[end] == words[start] {
                end += 1;
            }
            if end - start >= 3 {
                hits.insert(RepetitionHit {
                    kind: "word-run",
                    sample: words[start].clone(),
                    count: end - start,
                });
            }
            start = end;
        }
        // Tandem repeats of 3..=6 word blocks: "the answer is odd the answer is odd".
        // Counting a window anywhere in the text flags ordinary Rust keywords,
        // and two-word phrases like "the file: the file changed" are normal prose.
        let mut found = false;
        for i in 0..words.len() {
            for n in 3..=6 {
                if i + 2 * n <= words.len() && words[i..i + n] == words[i + n..i + 2 * n] {
                    hits.insert(RepetitionHit {
                        kind: "word-window",
                        sample: words[i..i + n].join(" "),
                        count: 2,
                    });
                    found = true;
                    break;
                }
            }
            if found {
                break;
            }
        }
    }
    // Consecutive repeated non-trivial lines. Two copies of a substantial
    // line is suspicious; short lines need three copies to count.
    let mut prev_line: Option<(&str, usize)> = None;
    for line in text.lines() {
        let t = line.trim();
        if !t.chars().any(|c| c.is_ascii_alphanumeric()) {
            continue;
        }
        if let Some((prev, count)) = prev_line.as_mut() {
            if *prev == t {
                *count += 1;
                continue;
            }
            let substantial = normalized_words(prev).len() >= 3 || prev.len() >= 24;
            if *count >= 3 || (substantial && *count >= 2) {
                hits.insert(RepetitionHit {
                    kind: "line",
                    sample: prev.to_string(),
                    count: *count,
                });
            }
        }
        prev_line = Some((t, 1));
    }
    if let Some((prev, count)) = prev_line {
        let substantial = normalized_words(prev).len() >= 3 || prev.len() >= 24;
        if count >= 3 || (substantial && count >= 2) {
            hits.insert(RepetitionHit {
                kind: "line",
                sample: prev.to_string(),
                count,
            });
        }
    }
    // Consecutive repeated clauses split on sentence punctuation and line breaks.
    let mut prev_clause: Option<(String, usize)> = None;
    for part in text.split([',', ';', ':', '.', '!', '?', '\n']) {
        let norm = normalized_words(part).join(" ");
        let qualified = norm.split_whitespace().count() >= 3 || norm.len() >= 18;
        if !qualified {
            if let Some((prev, count)) = prev_clause.take() {
                if count >= 2 {
                    hits.insert(RepetitionHit {
                        kind: "clause",
                        sample: prev,
                        count,
                    });
                }
            }
            continue;
        }
        if let Some((prev, count)) = prev_clause.as_mut() {
            if *prev == norm {
                *count += 1;
                continue;
            }
            if *count >= 2 {
                hits.insert(RepetitionHit {
                    kind: "clause",
                    sample: prev.clone(),
                    count: *count,
                });
            }
        }
        prev_clause = Some((norm, 1));
    }
    if let Some((prev, count)) = prev_clause {
        if count >= 2 {
            hits.insert(RepetitionHit {
                kind: "clause",
                sample: prev,
                count,
            });
        }
    }
    // Repeated chunks inside one long snake_case identifier: alpha_op_alpha_op.
    let mut ident = String::new();
    for ch in text.chars().chain(std::iter::once(' ')) {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            ident.push(ch);
            continue;
        }
        let starts_with_digit = ident.starts_with(|c: char| c.is_ascii_digit());
        if ident.len() >= 12 && ident.contains('_') && !starts_with_digit {
            let segs: Vec<&str> = ident.split('_').filter(|s| !s.is_empty()).collect();
            for period in 1..=segs.len() / 2 {
                let mut i = 0usize;
                while i + period * 2 <= segs.len() {
                    let block = &segs[i..i + period];
                    let mut reps = 1usize;
                    while i + period * (reps + 1) <= segs.len()
                        && &segs[i + period * reps..i + period * (reps + 1)] == block
                    {
                        reps += 1;
                    }
                    let block_len: usize =
                        block.iter().map(|s| s.len()).sum::<usize>() + block.len() - 1;
                    let has_alpha = block
                        .iter()
                        .any(|s| s.chars().any(|c| c.is_ascii_alphabetic()));
                    if reps >= 2 && block_len >= 6 && has_alpha {
                        hits.insert(RepetitionHit {
                            kind: "identifier",
                            sample: ident.clone(),
                            count: reps,
                        });
                        break;
                    }
                    i += period;
                }
            }
        }
        ident.clear();
    }
    hits.into_iter().collect()
}

#[derive(Debug, Clone, Default)]
pub struct Counts {
    pub prompts: usize,
    pub compiled: usize,
    pub correct: usize,
    pub empty: usize,
    pub stopped_at_cap: usize,
    pub repetition_loops: usize,
}

impl Counts {
    pub fn add(&mut self, other: &Counts) {
        self.prompts += other.prompts;
        self.compiled += other.compiled;
        self.correct += other.correct;
        self.empty += other.empty;
        self.stopped_at_cap += other.stopped_at_cap;
        self.repetition_loops += other.repetition_loops;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_rust_fence_and_ignores_prose() {
        let reply = "Here is the program.\n```rust\nfn main() { println!(\"hi\"); }\n```\nDone.";
        let code = extract_rust_code(reply).expect("rust fence");
        assert!(code.contains("println!"));
        assert!(!code.contains("Here is"));
        assert_eq!(extract_rust_code("just prose, no code"), None);
        assert_eq!(extract_rust_code(""), None);
    }

    #[test]
    fn compiles_and_accepts_correct_output() {
        let code = "fn main() { println!(\"Hello, World!\"); }";
        let outcome = check_code(code, "hello world", Duration::from_secs(2));
        assert_eq!(outcome.label(), "correct");
        assert!(outcome.compiled());
        assert!(outcome.correct());
    }

    #[test]
    fn compiles_but_wrong_answer_is_not_correct() {
        let code = "fn main() { println!(\"{}\", 4 + 4); }";
        let outcome = check_code(code, "15", Duration::from_secs(2));
        assert!(outcome.compiled(), "program compiled");
        assert!(!outcome.correct(), "wrong output must not pass");
        match outcome {
            CheckOutcome::WrongAnswer { stdout, .. } => assert!(stdout.contains('8')),
            other => panic!("expected wrong answer, got {other:?}"),
        }
    }

    #[test]
    fn blocks_file_network_and_process_code_before_running() {
        let fs = "fn main() { let _ = std::fs::read_to_string(\"x\"); }";
        let net = "fn main() { let _ = std::net::TcpStream::connect(\"127.0.0.1:1\"); }";
        let proc = "fn main() { let _ = std::process::Command::new(\"cmd\"); }";
        for code in [fs, net, proc] {
            let outcome = check_code(code, "x", Duration::from_secs(1));
            assert!(
                matches!(outcome, CheckOutcome::Blocked { .. }),
                "expected blocked, got {outcome:?}"
            );
            assert!(!outcome.compiled());
        }
    }

    #[test]
    fn compile_error_is_not_compiled() {
        let outcome = check_code("fn main() { let x = ; }", "x", Duration::from_secs(1));
        assert!(!outcome.compiled());
        assert_eq!(outcome.label(), "compile_error");
    }

    #[test]
    fn run_timeout_is_enforced() {
        let code = "fn main() { loop {} }";
        let outcome = check_code(code, "x", Duration::from_millis(300));
        assert!(outcome.compiled());
        assert!(!outcome.correct());
        assert_eq!(outcome.label(), "run_timeout");
    }

    #[test]
    fn split_prose_and_code_separates_fenced_blocks() {
        let text = "intro line\n```rust\nlet alpha_op_alpha_op = 1;\n```\nclosing line";
        let (prose, code) = split_prose_and_code(text);
        assert!(prose.contains("intro line"));
        assert!(prose.contains("closing line"));
        assert!(!prose.contains("alpha_op_alpha_op"));
        assert!(code.contains("alpha_op_alpha_op"));
        assert!(!code.contains("intro line"));
        let inline = "run `alpha_op_alpha_op` now";
        let (prose, code) = split_prose_and_code(inline);
        assert!(!prose.contains("alpha_op_alpha_op"));
        assert!(code.contains("alpha_op_alpha_op"));
    }

    #[test]
    fn repetition_loop_detection() {
        assert!(has_repetition_loop(
            "the answer is odd the answer is odd the answer is odd"
        ));
        assert!(has_repetition_loop("deposit, deposit, deposit, deposit"));
        assert!(has_repetition_loop("alpha_op_alpha_op"));
        assert!(has_repetition_loop("let alpha_op_alpha_op_alpha_op = 1;"));
        assert!(has_repetition_loop(
            "let mut right = 1;\nlet mut right = 1;\n"
        ));
        assert!(has_repetition_loop(
            "the compiler rejects the borrow. the compiler rejects the borrow."
        ));
        assert!(!has_repetition_loop(
            "fn main() { println!(\"hello world\"); }"
        ));
        let normal = "fn main() {\n    let a = 1;\n    let b = 2;\n    let c = 3;\n    let d = 4;\n    let e = 5;\n    let f = 6;\n}\n";
        assert!(!has_repetition_loop(normal));
        let repeated_keywords = "pub fn new() -> Self {\n    let mut a = 1;\n    let mut b = 2;\n    a += b;\n    Self\n}\n\npub fn add(&mut self, x: i32) {\n    let mut a = x;\n    self.total += a;\n}\n";
        assert!(!has_repetition_loop(repeated_keywords));
        assert!(!has_repetition_loop("let next_next = 1;"));
        assert!(!has_repetition_loop("let mask = 0x0001_0000_0000_0001;"));
        let kinds: Vec<&str> = repetition_hits("alpha_op_alpha_op")
            .iter()
            .map(|hit| hit.kind)
            .collect();
        assert!(kinds.contains(&"identifier"));
    }

    #[test]
    fn suite_loads_and_has_variants() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("eval_suite_v1.json");
        let suite = load_suite(&path).expect("suite");
        assert_eq!(suite.version, "v1");
        assert_eq!(suite.max_tokens, 256);
        assert!(suite.cases.len() >= 18);
        for cat in [
            "hello_world",
            "sum",
            "max",
            "reverse",
            "even_odd",
            "char_count",
        ] {
            assert!(suite.cases.iter().any(|c| c.category == cat), "{cat}");
        }
        for variant in ["plain", "casing", "typo", "phrasing"] {
            assert!(
                suite.cases.iter().any(|c| c.variant == variant),
                "{variant}"
            );
        }
    }
}
