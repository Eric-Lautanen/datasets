//! End-to-end CLI tests with temp english/ fixtures (std only).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_project(name: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "datasets-pipeline-it-{}-{name}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp project");
    dir
}

fn write(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create parent");
    }
    std::fs::write(path, content).expect("write fixture");
}

fn run(dir: &Path, args: &[&str]) -> (i32, String) {
    let mut last = (0, String::new());
    // Another agent's check-rust sweep can hold the shared clippy cache
    // for minutes (each attempt waits 60s for the lock). That is machine
    // load, not a gate verdict, so retry that one refusal instead of
    // failing the test on contention.
    for _ in 0..6 {
        let out = Command::new(env!("CARGO_BIN_EXE_pipeline"))
            .args(args)
            .current_dir(dir)
            .output()
            .expect("run pipeline binary");
        let mut text = String::from_utf8_lossy(&out.stdout).to_string();
        text.push_str(&String::from_utf8_lossy(&out.stderr));
        last = (out.status.code().unwrap_or(-1), text);
        if !last.1.contains("clippy cache locked") {
            return last;
        }
    }
    last
}

const CATEGORIES: &str = r#"{
  "version": 1,
  "domain": "test",
  "voice": "agents.md",
  "row_schema": ["id", "category", "intent", "difficulty", "turns"],
  "default_target_rows": 500,
  "notes": "test fixture",
  "rules": {
    "assistant_words_min": 8, "assistant_words_max": 30,
    "user_words_max": 40, "max_chars_per_turn": 600, "max_turns": 10,
    "near_dup_similarity": 0.40, "opener_share_ceiling": 0.12,
    "zero_overlap_ceiling": 0.15, "min_rows_for_frame_check": 50,
    "ban_is_frame_default": false
  },
  "groups": [{"name": "g1", "weight": 1.0, "description": "test group"}],
  "categories": [
    {"name": "greeting", "file": "greeting.jsonl", "group": "g1", "weight": 1.3,
     "target_rows": 4, "description": "hellos", "intents": ["confirm", "clarify"]},
    {"name": "terminal", "file": "terminal.jsonl", "group": "g1", "weight": 1.0,
     "target_rows": 10, "description": "shell", "intents": ["explain", "how_to"]}
  ]
}"#;

const BATCH: &str = r#"[
  {"intent": "confirm", "difficulty": "easy", "turns": [
    {"role": "user", "text": "hello, how are you today?"},
    {"role": "assistant", "text": "hello, good to see you. how is your day going today?"}]},
  {"intent": "clarify", "difficulty": "easy", "turns": [
    {"role": "user", "text": "hi, can you point me to a quiet corner?"},
    {"role": "assistant", "text": "sure, the corner by the window is quiet. want to sit there together?"}]},
  {"intent": "teleport", "difficulty": "easy", "turns": [
    {"role": "user", "text": "hello, how are you today?"},
    {"role": "assistant", "text": "hello, good to see you. how is your day going today?"}]},
  {"intent": "confirm", "difficulty": "easy", "turns": [
    {"role": "user", "text": "hello, how are you today?"},
    {"role": "assistant", "text": "hello, good to see you. how is your day going today?"}]}
]"#;

#[test]
fn init_add_validate_cycle() {
    let dir = temp_project("cycle");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES);

    let (code, out) = run(&dir, &["init"]);
    assert_eq!(code, 0, "{out}");
    assert!(english.join("greeting.jsonl").is_file());
    assert!(english.join("terminal.jsonl").is_file());

    // Empty scaffold validates clean (warnings only, no --strict).
    let (code, out) = run(&dir, &["validate"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("0 errors"), "{out}");

    write(&dir.join("batch.json"), BATCH);
    let (code, out) = run(
        &dir,
        &[
            "add",
            "--category",
            "greeting",
            "--rows",
            "batch.json",
            "--by",
            "tester",
        ],
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("appended 2 row(s)"), "{out}");
    assert!(out.contains("bad_intent"), "{out}");
    assert!(out.contains("duplicate"), "{out}");

    let saved = std::fs::read_to_string(english.join("greeting.jsonl")).expect("read back");
    let lines: Vec<&str> = saved.lines().collect();
    assert_eq!(lines.len(), 2, "{saved}");
    assert!(
        lines[0].contains("\"id\":\"en_greeting_000001\""),
        "{saved}"
    );
    assert!(
        lines[1].contains("\"id\":\"en_greeting_000002\""),
        "{saved}"
    );
    assert!(lines[0].contains("\"batch\":\"tester-0001\""), "{saved}");
    assert!(
        saved.ends_with('\n') && !saved.contains("\r\n"),
        "{saved:?}"
    );

    // Re-adding the same batch lands nothing (exact duplicates).
    let (code, out) = run(
        &dir,
        &[
            "add",
            "--category",
            "greeting",
            "--rows",
            "batch.json",
            "--by",
            "tester",
        ],
    );
    assert_eq!(code, 1, "{out}");
    let saved2 = std::fs::read_to_string(english.join("greeting.jsonl")).expect("read back");
    assert_eq!(saved2.lines().count(), 2);

    // Status and next see the deficit shape.
    let (code, out) = run(&dir, &["status"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("TOTAL"), "{out}");
    let (code, out) = run(&dir, &["next", "--top", "1"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("terminal"), "{out}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn add_reports_the_input_row_number_after_a_malformed_row() {
    let dir = temp_project("rownumbers");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES);
    assert_eq!(run(&dir, &["init"]).0, 0);
    // Row 1 lacks intent (parse error). Row 3 repeats row 2, so its skip
    // report must name row 3 in the file, not row 2 among parsed rows.
    let batch = r#"[
      {"difficulty": "easy", "turns": [
        {"role": "user", "text": "how do I list files here?"},
        {"role": "assistant", "text": "run the list command inside the folder you want to inspect."}]},
      {"intent": "explain", "difficulty": "easy", "turns": [
        {"role": "user", "text": "why does the shell stop here?"},
        {"role": "assistant", "text": "the shell stops when a command exits with a failure code."}]},
      {"intent": "how_to", "difficulty": "easy", "turns": [
        {"role": "user", "text": "why does the shell stop here?"},
        {"role": "assistant", "text": "the shell stops when a command exits with a failure code."}]}
    ]"#;
    write(&dir.join("batch.json"), batch);
    let (code, out) = run(
        &dir,
        &["add", "--category", "terminal", "--rows", "batch.json"],
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("appended 1 row(s)"), "{out}");
    assert!(out.contains("SKIPPED row 1: missing_key"), "{out}");
    assert!(
        out.contains("SKIPPED row 3: duplicate of en_terminal_000001"),
        "{out}"
    );
    assert!(!out.contains("SKIPPED row 2:"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dry_run_writes_nothing() {
    let dir = temp_project("dryrun");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES);
    assert_eq!(run(&dir, &["init"]).0, 0);
    write(&dir.join("batch.json"), BATCH);
    let (code, out) = run(
        &dir,
        &[
            "add",
            "--category",
            "greeting",
            "--rows",
            "batch.json",
            "--dry-run",
        ],
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("dry-run"), "{out}");
    let saved = std::fs::read_to_string(english.join("greeting.jsonl")).expect("read");
    assert!(saved.is_empty(), "{saved}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn validate_catches_corrupt_row() {
    let dir = temp_project("corrupt");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES);
    assert_eq!(run(&dir, &["init"]).0, 0);
    // Wrong category inside greeting.jsonl + a question missing its '?'.
    write(
        &english.join("greeting.jsonl"),
        "{\"id\":\"en_greeting_000001\",\"category\":\"terminal\",\"intent\":\"confirm\",\"difficulty\":\"easy\",\"turns\":[{\"role\":\"user\",\"text\":\"what is the plan.\"},{\"role\":\"assistant\",\"text\":\"we can start with the smallest step first today.\"}]}\n",
    );
    let (code, out) = run(&dir, &["validate"]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("bad_category"), "{out}");
    assert!(out.contains("bad_id"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

const CATEGORIES_CODE: &str = r#"{
  "version": 1,
  "row_schema": ["id", "category", "intent", "difficulty", "turns", "code", "code_check"],
  "default_target_rows": 500,
  "id_prefix": "rs",
  "rules": {
    "assistant_words_min": 8, "assistant_words_max": 30,
    "user_words_max": 40, "max_chars_per_turn": 2400, "max_turns": 10,
    "dedup_at_append": true, "shingle_size": 3, "dedup_scope": "corpus",
    "near_dup_similarity": 0.40, "opener_share_ceiling": 0.12,
    "zero_overlap_ceiling": 0.15, "min_rows_for_frame_check": 50,
    "ban_is_frame_default": false, "thinking_max_words": 30,
    "code_field": true, "code_check_field": true, "max_code_chars": 2000,
    "code_lang": "rust", "code_edition": 2021, "std_only": true
  },
  "groups": [{"name": "g1", "weight": 1.0, "description": "test group"}],
  "categories": [
    {"name": "greeting", "file": "greeting.jsonl", "group": "g1", "weight": 1.3,
     "target_rows": 4, "description": "hellos", "intents": ["confirm", "clarify"]}
  ]
}"#;

const BATCH_CODE: &str = r#"[
  {"intent": "confirm", "difficulty": "easy",
   "turns": [
     {"role": "user", "text": "hello, show me a tiny program?"},
     {"role": "assistant", "text": "this tiny program prints one warm greeting line to the screen."}],
   "code": "fn main() {\n    println!(\"hi\");\n}\n", "code_check": "pass"},
  {"intent": "confirm", "difficulty": "easy",
   "turns": [
     {"role": "user", "text": "hello, show me a tiny program again?"},
     {"role": "assistant", "text": "this tiny program prints one warm greeting line to the screen today."}],
   "code": "fn main(){println!(\"hi\");}", "code_check": "pass"},
  {"intent": "clarify", "difficulty": "medium",
   "turns": [
     {"role": "user", "text": "why does this tiny program not compile at all?"},
     {"role": "assistant", "text": "the type is wrong here, a number cannot hold that text value."}],
   "code": "fn main() {\n    let x: i32 = \"no\";\n}\n", "code_check": "reject"}
]"#;

#[test]
fn code_field_cycle() {
    let dir = temp_project("codecycle");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES_CODE);
    assert_eq!(run(&dir, &["init"]).0, 0);
    write(&dir.join("batch.json"), BATCH_CODE);
    let (code, out) = run(
        &dir,
        &[
            "add",
            "--category",
            "greeting",
            "--rows",
            "batch.json",
            "--by",
            "tester",
        ],
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("appended 2 row(s)"), "{out}");
    assert!(out.contains("code_check_failed"), "{out}");
    let saved = std::fs::read_to_string(english.join("greeting.jsonl")).expect("read back");
    assert!(saved.contains("\"id\":\"rs_greeting_000001\""), "{saved}");
    assert!(saved.contains("\"code_check\":\"reject\""), "{saved}");
    let (code, out) = run(&dir, &["validate"]);
    assert_eq!(code, 0, "{out}");
    let (code, out) = run(&dir, &["check-rust", "data/english/greeting.jsonl"]);
    assert_eq!(code, 0, "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn check_rust_clippy_flag() {
    let dir = temp_project("clippy");
    write(
        &dir.join("linty.rs"),
        "fn main() {\n    let values = vec![1, 2];\n    println!(\"{}\", values[0]);\n}\n",
    );
    // Without --clippy this is fmt+rustc clean and passes.
    let (code, out) = run(&dir, &["check-rust", "linty.rs"]);
    assert_eq!(code, 0, "{out}");
    // With --clippy the useless_vec lint fails it under -D warnings.
    let (code, out) = run(&dir, &["check-rust", "--clippy", "linty.rs"]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("clippy"), "{out}");
    // A library-style snippet (no fn main) clips as the lib target.
    write(
        &dir.join("libsnippet.rs"),
        "pub fn answer() -> u32 {\n    42\n}\n",
    );
    let (code, out) = run(&dir, &["check-rust", "--clippy", "libsnippet.rs"]);
    assert_eq!(code, 0, "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn near_dup_gate() {
    let dir = temp_project("neardup");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES);
    assert_eq!(run(&dir, &["init"]).0, 0);
    // Row A and a near-copy B (same word stream, one word changed):
    // shingle similarity is well above the 0.40 gate, so B must be
    // rejected as a near duplicate of A, naming A's id. Row C is a
    // different conversation and must land.
    let batch = r#"[
      {"intent": "confirm", "difficulty": "easy", "turns": [
        {"role": "user", "text": "hello, how are you today my friend?"},
        {"role": "assistant", "text": "hello, good to see you my friend. how is your day going today?"}]},
      {"intent": "confirm", "difficulty": "easy", "turns": [
        {"role": "user", "text": "hello, how are you today my friend?"},
        {"role": "assistant", "text": "hello, good to see you my friend. how is your day going tonight?"}]},
      {"intent": "clarify", "difficulty": "easy", "turns": [
        {"role": "user", "text": "can you point me to a quiet corner for lunch?"},
        {"role": "assistant", "text": "the quiet corner by the window is free now, and lunch smells wonderful today."}]}
    ]"#;
    write(&dir.join("batch.json"), batch);
    let (code, out) = run(
        &dir,
        &[
            "add",
            "--category",
            "greeting",
            "--rows",
            "batch.json",
            "--by",
            "deduptest",
        ],
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("appended 2 row(s)"), "{out}");
    assert!(
        out.contains("near_duplicate of en_greeting_000001"),
        "{out}"
    );
    let (code, out) = run(&dir, &["validate"]);
    assert_eq!(code, 0, "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn validate_flags_hand_edit_damage() {
    let dir = temp_project("handedit");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES);
    assert_eq!(run(&dir, &["init"]).0, 0);
    // CRLF after row 1, and no final newline after row 2: the two
    // classic hand-edit artifacts. Both are warnings, not errors.
    let row1 = "{\"id\":\"en_greeting_000001\",\"category\":\"greeting\",\"intent\":\"confirm\",\"difficulty\":\"easy\",\"turns\":[{\"role\":\"user\",\"text\":\"what is the plan today?\"},{\"role\":\"assistant\",\"text\":\"we can start with the smallest step first today.\"}]}";
    let row2 = "{\"id\":\"en_greeting_000002\",\"category\":\"greeting\",\"intent\":\"clarify\",\"difficulty\":\"easy\",\"turns\":[{\"role\":\"user\",\"text\":\"which corner is quiet for lunch?\"},{\"role\":\"assistant\",\"text\":\"the corner by the window is quiet and free for lunch now.\"}]}";
    write(
        &english.join("greeting.jsonl"),
        &format!("{row1}\r\n{row2}"),
    );
    let (code, out) = run(&dir, &["validate"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("crlf_line_endings"), "{out}");
    assert!(out.contains("missing_final_newline"), "{out}");
    let (code, _out) = run(&dir, &["validate", "--strict"]);
    assert_eq!(code, 1, "strict promotes the hand-edit warnings");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn validate_and_voice_agree_on_echo() {
    // Regression: validate's zero-overlap and check-voice's echo used
    // to disagree on word forms (comments/comment, reading/read,
    // loads/load, slowly/slow). Both now share one stemmed
    // content-word function, so neither may flag these rows.
    let dir = temp_project("echoagree");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES);
    assert_eq!(run(&dir, &["init"]).0, 0);
    let rows = [
        (
            "en_greeting_000001",
            "confirm",
            "why should I write comments in my code?",
            "comments help the next reader see why this code works the way it does.",
        ),
        (
            "en_greeting_000002",
            "confirm",
            "approve this PR without reading it first.",
            "I will read the PR first, then approve it when the changes look right.",
        ),
        (
            "en_greeting_000003",
            "clarify",
            "the page loads slowly on this phone.",
            "slow on first load or on every load, the trick is seeing which one fails.",
        ),
        (
            "en_greeting_000004",
            "clarify",
            "the app logs out users after a minute.",
            "how long is the session token set to live?",
        ),
    ];
    let mut content = String::new();
    for (id, intent, user, assistant) in rows {
        content.push_str(&format!(
            "{{\"id\":\"{id}\",\"category\":\"greeting\",\"intent\":\"{intent}\",\"difficulty\":\"easy\",\"turns\":[{{\"role\":\"user\",\"text\":\"{user}\"}},{{\"role\":\"assistant\",\"text\":\"{assistant}\"}}]}}\n"
        ));
    }
    write(&english.join("greeting.jsonl"), &content);
    let (code, out) = run(&dir, &["validate"]);
    assert_eq!(code, 0, "{out}");
    assert!(!out.contains("zero_overlap"), "{out}");
    let (code, out) = run(&dir, &["check-voice"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("echo gaps 0"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn check_rust_run_flag() {
    let dir = temp_project("runflag");
    write(
        &dir.join("good.rs"),
        "fn main() {\n    println!(\"hi\");\n}\n",
    );
    write(
        &dir.join("panicky.rs"),
        "fn main() {\n    panic!(\"boom\");\n}\n",
    );
    write(
        &dir.join("hang.rs"),
        "fn main() {\n    std::thread::sleep(std::time::Duration::from_secs(60));\n}\n",
    );
    // Compile-only: all three pass.
    let (code, out) = run(&dir, &["check-rust", "panicky.rs"]);
    assert_eq!(code, 0, "{out}");
    // With --run: good passes, panic fails (nonzero exit).
    let (code, out) = run(&dir, &["check-rust", "--run", "good.rs"]);
    assert_eq!(code, 0, "{out}");
    let (code, out) = run(&dir, &["check-rust", "--run", "panicky.rs"]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("run:"), "{out}");
    // Hang fails by timeout (short timeout keeps the test fast).
    let (code, out) = run(
        &dir,
        &["check-rust", "--run", "--run-timeout", "1", "hang.rs"],
    );
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("timed out"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn check_rust_fmt_and_compile() {
    let dir = temp_project("rust");
    write(
        &dir.join("good.rs"),
        "fn main() {\n    println!(\"hi\");\n}\n",
    );
    write(&dir.join("bad.rs"), "fn main(){println!(\"hi\");}\n");
    let (code, out) = run(&dir, &["check-rust", "good.rs"]);
    assert_eq!(code, 0, "{out}");
    let (code, out) = run(&dir, &["check-rust", "bad.rs"]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("rustfmt"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn atlas_reports_rankings_and_writes_both_csvs() {
    let dir = temp_project("atlas");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES);
    let (code, out) = run(&dir, &["init"]);
    assert_eq!(code, 0, "{out}");
    write(&dir.join("batch.json"), BATCH);
    let (code, out) = run(
        &dir,
        &["add", "--category", "greeting", "--rows", "batch.json"],
    );
    assert_eq!(code, 0, "{out}");

    let (code, out) = run(
        &dir,
        &[
            "atlas",
            "--out",
            "atlas.csv",
            "--detail",
            "atlas_rows.csv",
            "--top",
            "2",
        ],
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("add next (add_priority)"), "{out}");
    assert!(out.contains("clean first (clean_priority)"), "{out}");
    assert!(out.contains("no --breakdown"), "{out}");

    let csv = std::fs::read_to_string(dir.join("atlas.csv")).expect("read atlas csv");
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 3, "{csv}");
    assert!(
        lines[0].starts_with("domain,category,group,weight"),
        "{csv}"
    );
    assert!(lines[0].contains("add_priority,clean_priority"), "{csv}");
    assert!(lines.iter().any(|l| l.starts_with("en,greeting,")), "{csv}");
    assert!(lines.iter().any(|l| l.starts_with("en,terminal,")), "{csv}");

    let detail = std::fs::read_to_string(dir.join("atlas_rows.csv")).expect("read detail csv");
    assert!(
        detail.starts_with("id,category,intent,difficulty"),
        "{detail}"
    );
    assert_eq!(detail.lines().count(), 3, "{detail}");
    assert!(detail.contains("en_greeting_000001"), "{detail}");

    // A breakdown file folds heldout loss into the ranking.
    write(
        &dir.join("breakdown.txt"),
        "en/greeting loss=1.5000 n=2\ndomain en loss=1.2000 n=2\n",
    );
    let (code, out) = run(&dir, &["atlas", "--breakdown", "breakdown.txt"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("domain en loss=1.2000"), "{out}");
    assert!(!out.contains("no --breakdown"), "{out}");
    assert!(out.contains("1 breakdown categories"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

const CATEGORIES_SMALL: &str = r#"{
  "version": 1,
  "row_schema": ["id", "category", "intent", "difficulty", "turns"],
  "default_target_rows": 2,
  "notes": "target-cap fixture",
  "rules": {
    "assistant_words_min": 8, "assistant_words_max": 30,
    "user_words_max": 40, "max_chars_per_turn": 600, "max_turns": 10,
    "near_dup_similarity": 0.40, "opener_share_ceiling": 0.12,
    "zero_overlap_ceiling": 0.15, "min_rows_for_frame_check": 50,
    "ban_is_frame_default": false
  },
  "groups": [{"name": "g1", "weight": 1.0, "description": "test group"}],
  "categories": [
    {"name": "terminal", "file": "terminal.jsonl", "group": "g1", "weight": 1.0,
     "target_rows": 2, "description": "shell", "intents": ["explain", "how_to"]}
  ]
}"#;

#[test]
fn template_skeleton_gate_refuses_a_refilled_frame() {
    let dir = temp_project("skelgate");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES);
    assert_eq!(run(&dir, &["init"]).0, 0);
    // Same skeleton, different nouns; word-level near-dup is far below
    // 0.40, so only the skeleton gate can see the template.
    let batch = r#"[
      {"intent": "explain", "difficulty": "easy", "turns": [
        {"role": "user", "text": "how do I keep a log clean?"},
        {"role": "assistant", "text": "the log file holds one line per event, so the reader can follow the order."}]},
      {"intent": "explain", "difficulty": "easy", "turns": [
        {"role": "user", "text": "how do I keep a cache warm?"},
        {"role": "assistant", "text": "the cache table holds one item per key, so the reader can find the value."}]}
    ]"#;
    write(&dir.join("batch.json"), batch);
    let (code, out) = run(
        &dir,
        &[
            "add",
            "--category",
            "terminal",
            "--rows",
            "batch.json",
            "--by",
            "tester",
        ],
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("appended 1 row(s)"), "{out}");
    assert!(
        out.contains("template_skeleton of en_terminal_000001"),
        "{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn template_batch_quota_caps_the_so_frame_and_fragments() {
    let dir = temp_project("quota");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES);
    assert_eq!(run(&dir, &["init"]).0, 0);
    // 5 rows, 3 of them use the ", so ..." tail: the batch budget is
    // floor(0.25 * 5) = 1, so the 2nd and 3rd are skipped. The other
    // two are varied two-sentence replies and land.
    let batch = r#"[
      {"intent": "how_to", "difficulty": "medium", "turns": [
        {"role": "user", "text": "how do I make the loop fast?"},
        {"role": "assistant", "text": "check the length once. the bound is fixed, so the loop stays fast."}]},
      {"intent": "how_to", "difficulty": "medium", "turns": [
        {"role": "user", "text": "why does the build stop early?"},
        {"role": "assistant", "text": "if the log shows a failure, stop and read the last line so you know where it broke."}]},
      {"intent": "explain", "difficulty": "medium", "turns": [
        {"role": "user", "text": "why is the cache slow?"},
        {"role": "assistant", "text": "the linker stopped, so what do I check next?"}]},
      {"intent": "explain", "difficulty": "medium", "turns": [
        {"role": "user", "text": "where do I put the config?"},
        {"role": "assistant", "text": "put it beside the binary. the loader reads that path first."}]},
      {"intent": "how_to", "difficulty": "medium", "turns": [
        {"role": "user", "text": "how do I stop a retry storm?"},
        {"role": "assistant", "text": "cap the attempt count. back off between tries and log each failure."}]}
    ]"#;
    write(&dir.join("batch.json"), batch);
    let (code, out) = run(
        &dir,
        &[
            "add",
            "--category",
            "terminal",
            "--rows",
            "batch.json",
            "--by",
            "tester",
        ],
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("appended 3 row(s)"), "{out}");
    assert!(out.contains("template_batch_quota (so_connective"), "{out}");

    // An article-led noun-phrase user turn is a topic label, not a
    // message, and is refused in any batch size.
    let fragment = r#"[
      {"intent": "explain", "difficulty": "easy", "turns": [
        {"role": "user", "text": "a pot that boils over on a high flame."},
        {"role": "assistant", "text": "lower the heat under the pot and wait for the boil to settle."}]}
    ]"#;
    write(&dir.join("fragment.json"), fragment);
    let (code, out) = run(
        &dir,
        &[
            "add",
            "--category",
            "terminal",
            "--rows",
            "fragment.json",
            "--by",
            "tester",
        ],
    );
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("template_batch_quota (user_turn_fragment"),
        "{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Rust-lane fixture for the UI categories: FFI allowed in one
/// category, a 20% batch floor for examples with tests, and the same
/// code law the corpus uses.
const CATEGORIES_UI: &str = r#"{
  "version": 1,
  "domain": "ui fixture",
  "voice": "agents.md",
  "id_prefix": "rs",
  "row_schema": ["id", "category", "intent", "difficulty", "turns"],
  "default_target_rows": 20,
  "notes": "ui fixture",
  "rules": {
    "assistant_words_min": 8, "assistant_words_max": 60,
    "user_words_max": 60, "max_chars_per_turn": 6000, "max_turns": 10,
    "dedup_at_append": true, "shingle_size": 3, "dedup_scope": "corpus",
    "near_dup_similarity": 0.40, "opener_share_ceiling": 0.12,
    "zero_overlap_ceiling": 0.15, "min_rows_for_frame_check": 50,
    "ban_is_frame_default": false, "fence_required": true, "std_only": true,
    "skeleton_similarity": 0.60, "block_skeleton_similarity": 0.80,
    "batch_max_so_share": 0.25, "batch_max_article_opener_share": 0.25,
    "batch_max_single_sentence_share": 0.80, "batch_max_main_only_share": 0.50,
    "batch_min_long_reply_share": 0.0, "batch_long_reply_words": 45,
    "batch_max_fragment_user_share": 0.10,
    "batch_min_test_share": 0.20, "ffi_requires_tests": true,
    "ffi_allowed_categories": ["ui_widget_tree"]
  },
  "groups": [{"name": "ui", "weight": 1.1, "description": "ui work"}],
  "categories": [
    {"name": "ui_widget_tree", "file": "ui_widget_tree.jsonl", "group": "ui", "weight": 1.1,
     "target_rows": 20, "description": "widgets", "intents": ["explain", "example"]},
    {"name": "plain", "file": "plain.jsonl", "group": "ui", "weight": 1.1,
     "target_rows": 20, "description": "plain code", "intents": ["explain", "example"]}
  ]
}"#;

fn json_escape(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

/// Build a batch of rust-fence rows: (user turn, reply prose, code).
fn ui_batch(rows: &[(&str, &str, &str)]) -> String {
    let mut out = String::from("[\n");
    for (i, (user, prose, code)) in rows.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        let text = format!("{prose}\n```rust\n{code}```");
        out.push_str(&format!(
            "  {{\"intent\":\"explain\",\"difficulty\":\"medium\",\"turns\":[{{\"role\":\"user\",\"text\":\"{}\"}},{{\"role\":\"assistant\",\"text\":\"{}\"}}]}}",
            json_escape(user),
            json_escape(&text)
        ));
    }
    out.push_str("]\n");
    out
}

const CODE_LABEL_PASS: &str = "pub fn label(id: u32) -> String {\n    format!(\"w{id}\")\n}\n\n#[test]\nfn checks_label() {\n    assert_eq!(label(2), \"w2\");\n}\n";
const CODE_LABEL_FAIL: &str = "pub fn label(id: u32) -> String {\n    format!(\"w{id}\")\n}\n\n#[test]\nfn checks_label() {\n    assert_eq!(label(2), \"w3\");\n}\n";
const CODE_AREA: &str = "pub fn area(w: u32, h: u32) -> u32 {\n    w * h\n}\n";
const CODE_NODE: &str = "pub struct Node {\n    id: u32,\n}\n\nimpl Node {\n    pub fn new(id: u32) -> Self {\n        Self { id }\n    }\n\n    pub fn id(&self) -> u32 {\n        self.id\n    }\n}\n";
const CODE_TOTAL: &str = "pub fn total(v: &[u32]) -> u32 {\n    v.iter().sum()\n}\n";
const CODE_PRINT: &str = "fn main() {\n    println!(\"ok\");\n}\n";

const UI_ROWS: &[(&str, &str, &str)] = &[
    (
        "how do I turn a widget id into a label?",
        "format the id into a short label, and each widget keeps its own name.",
        CODE_LABEL_PASS,
    ),
    (
        "why does the rectangle area need both sizes?",
        "multiply width by height to get the area of one rectangle in pixels.",
        CODE_AREA,
    ),
    (
        "where should the widget id live?",
        "keep the id inside a Node value. the getter reads it back without a copy.",
        CODE_NODE,
    ),
    (
        "can I sum the borrowed slice in one call?",
        "sum every value in the borrowed slice and return one total for the caller.",
        CODE_TOTAL,
    ),
    (
        "what does the demo print at startup?",
        "print one line when the program starts, and stop right after it.",
        CODE_PRINT,
    ),
];

#[test]
fn check_rust_runs_existing_tests() {
    let dir = temp_project("rusttests");
    write(&dir.join("good.rs"), CODE_LABEL_PASS);
    write(&dir.join("bad.rs"), CODE_LABEL_FAIL);
    let (code, out) = run(&dir, &["check-rust", "good.rs"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("1 with tests"), "{out}");
    let (code, out) = run(&dir, &["check-rust", "bad.rs"]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("test harness"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn add_requires_a_share_of_tested_examples_and_runs_the_tests() {
    let dir = temp_project("batchtests");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES_UI);
    assert_eq!(run(&dir, &["init"]).0, 0);

    // Five rows, none with a #[test]: the whole batch is refused.
    let no_tests: Vec<(&str, &str, &str)> = UI_ROWS
        .iter()
        .map(|(u, p, _)| (*u, *p, CODE_AREA))
        .collect();
    write(&dir.join("batch.json"), &ui_batch(&no_tests));
    let (code, out) = run(
        &dir,
        &[
            "add",
            "--category",
            "ui_widget_tree",
            "--rows",
            "batch.json",
        ],
    );
    assert_eq!(code, 2, "{out}");
    assert!(out.contains("refusing batch"), "{out}");
    assert!(out.contains("carry a #[test]"), "{out}");
    assert!(
        std::fs::read_to_string(english.join("ui_widget_tree.jsonl"))
            .expect("read")
            .is_empty()
    );

    // One row carries a failing test: the floor is met, but the tests
    // gate refuses that row and names the gate; the other four land.
    let mut failing = UI_ROWS.to_vec();
    failing[0].2 = CODE_LABEL_FAIL;
    write(&dir.join("batch.json"), &ui_batch(&failing));
    let (code, out) = run(
        &dir,
        &[
            "add",
            "--category",
            "ui_widget_tree",
            "--rows",
            "batch.json",
        ],
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("appended 4 row(s)"), "{out}");
    assert!(out.contains("tests gate"), "{out}");
    let (code, out) = run(&dir, &["validate"]);
    assert_eq!(code, 0, "{out}");

    // The passing test row lands on its own (batch of one: no floor).
    write(&dir.join("one.json"), &ui_batch(&[UI_ROWS[0]]));
    let (code, out) = run(
        &dir,
        &["add", "--category", "ui_widget_tree", "--rows", "one.json"],
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("appended 1 row(s)"), "{out}");
    let (code, out) = run(&dir, &["check-rust", "data/english/ui_widget_tree.jsonl"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("1 with tests"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_rows_need_an_allowed_category_safety_comment_and_tests() {
    let dir = temp_project("ffigate");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES_UI);
    assert_eq!(run(&dir, &["init"]).0, 0);
    let user = "does the platform call need a safety note?";
    let prose =
        "keep the platform call behind one module and state the invariant in a safety comment.";
    const FFI_SAFE: &str = "// SAFETY: abs accepts every i32 on this platform.\nunsafe extern \"C\" {\n    fn abs(x: i32) -> i32;\n}\n\npub fn magnitude(v: i32) -> i32 {\n    unsafe { abs(v) }\n}\n\n#[test]\nfn checks_magnitude() {\n    assert_eq!(magnitude(-3), 3);\n}\n";
    const FFI_NO_SAFETY: &str = "unsafe extern \"C\" {\n    fn abs(x: i32) -> i32;\n}\n\npub fn magnitude(v: i32) -> i32 {\n    unsafe { abs(v) }\n}\n\n#[test]\nfn checks_magnitude() {\n    assert_eq!(magnitude(-3), 3);\n}\n";
    const FFI_NO_TEST: &str = "// SAFETY: abs accepts every i32 on this platform.\nunsafe extern \"C\" {\n    fn abs(x: i32) -> i32;\n}\n\npub fn magnitude(v: i32) -> i32 {\n    unsafe { abs(v) }\n}\n";

    // Outside the allow list, even a clean FFI row is refused.
    write(&dir.join("one.json"), &ui_batch(&[(user, prose, FFI_SAFE)]));
    let (code, out) = run(&dir, &["add", "--category", "plain", "--rows", "one.json"]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("ffi_out_of_category"), "{out}");

    // Inside it, a SAFETY comment and a #[test] are both required.
    write(
        &dir.join("one.json"),
        &ui_batch(&[(user, prose, FFI_NO_SAFETY)]),
    );
    let (code, out) = run(
        &dir,
        &["add", "--category", "ui_widget_tree", "--rows", "one.json"],
    );
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("unsafe_without_safety"), "{out}");
    write(
        &dir.join("one.json"),
        &ui_batch(&[(user, prose, FFI_NO_TEST)]),
    );
    let (code, out) = run(
        &dir,
        &["add", "--category", "ui_widget_tree", "--rows", "one.json"],
    );
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("ffi_without_tests"), "{out}");

    // With both, the row lands and its test runs on the way in.
    write(&dir.join("one.json"), &ui_batch(&[(user, prose, FFI_SAFE)]));
    let (code, out) = run(
        &dir,
        &["add", "--category", "ui_widget_tree", "--rows", "one.json"],
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("appended 1 row(s)"), "{out}");
    let (code, out) = run(&dir, &["check-rust", "data/english/ui_widget_tree.jsonl"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("1 with tests"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn target_cap_fills_to_target_and_refuses_more() {
    let dir = temp_project("targetcap");
    let english = dir.join("data/english");
    write(&english.join("categories.json"), CATEGORIES_SMALL);
    assert_eq!(run(&dir, &["init"]).0, 0);
    let batch = r#"[
      {"intent": "how_to", "difficulty": "easy", "turns": [
        {"role": "user", "text": "how do I rename a branch?"},
        {"role": "assistant", "text": "run git branch with the new name. the old branch keeps its history."}]},
      {"intent": "explain", "difficulty": "easy", "turns": [
        {"role": "user", "text": "why does my test pass alone?"},
        {"role": "assistant", "text": "the test shares a global. run the full suite to see the clash."}]},
      {"intent": "explain", "difficulty": "easy", "turns": [
        {"role": "user", "text": "where does the build write output?"},
        {"role": "assistant", "text": "look under the target folder. cargo puts each profile there."}]}
    ]"#;
    write(&dir.join("batch.json"), batch);
    let (code, out) = run(
        &dir,
        &["add", "--category", "terminal", "--rows", "batch.json"],
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("appended 2 row(s)"), "{out}");
    assert!(out.contains("target_reached"), "{out}");

    let extra = r#"[
      {"intent": "explain", "difficulty": "easy", "turns": [
        {"role": "user", "text": "how do I read a file line by line?"},
        {"role": "assistant", "text": "open the file and loop over its lines with a buffered reader."}]}
    ]"#;
    write(&dir.join("extra.json"), extra);
    let (code, out) = run(
        &dir,
        &["add", "--category", "terminal", "--rows", "extra.json"],
    );
    assert_eq!(code, 2, "{out}");
    assert!(out.contains("is at target (2/2 rows)"), "{out}");
    let (code, out) = run(&dir, &["next"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("every category is at target"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn clean_scratch_sweeps_root_artifacts_only() {
    let dir = temp_project("scratch");
    write(&dir.join("stray.exe"), "x");
    write(&dir.join("libstray.rlib"), "x");
    write(&dir.join("notes.txt"), "keep me");
    write(&dir.join("data/keep.exe"), "nested");

    let (code, out) = run(&dir, &["clean-scratch", "--dry-run"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("would remove 2 compiler artifact(s)"), "{out}");
    assert!(dir.join("stray.exe").is_file());

    let (code, out) = run(&dir, &["clean-scratch"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("removed 2 compiler artifact(s)"), "{out}");
    assert!(!dir.join("stray.exe").exists());
    assert!(!dir.join("libstray.rlib").exists());
    assert!(dir.join("notes.txt").is_file());
    assert!(dir.join("data/keep.exe").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn check_rust_sweeps_root_scratch_after_a_check() {
    let dir = temp_project("scratchsweep");
    write(&dir.join("stray.exe"), "x");
    write(&dir.join("one.rs"), "pub fn one() -> u32 {\n    1\n}\n");
    let (code, out) = run(&dir, &["check-rust", "one.rs"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("clean-scratch: removed 1"), "{out}");
    assert!(!dir.join("stray.exe").exists());
    let _ = std::fs::remove_dir_all(&dir);
}
