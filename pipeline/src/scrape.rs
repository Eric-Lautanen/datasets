//! Repo scraping: turn hand-written Rust files from the operator's
//! zero-dependency repos into gated training rows.
//!
//! Sources, checked out under `tmp/repos/` (scratch clones,
//! gitignored; recreated by every sync):
//! - `screencapture` and `editor`: cloned from GitHub, fast-forward
//!   pulled on every run.
//! - `taskmanager`: copied fresh from the sibling local checkout on
//!   every run, so uncommitted work there is scraped too.
//!
//! Generated staged rows are written to `data/rust/repos/`.
//!
//! Self-contained FILES become whole rows (4..=max_lines lines, no
//! sibling `mod x;` declarations, no `crate::`/`super::` paths, no
//! `#[allow]`/`#[expect]`, no embedded fences). Files that fail
//! that filter contribute their top-level ITEMS (fns, structs,
//! enums, impls up to 40 lines) as individual candidates instead.
//! Every candidate is
//! gated with the same rustfmt + rustc `-D warnings` check the
//! corpus uses, then appended through the one door (`add_rows`),
//! which re-validates, dedups, assigns ids, and locks. Re-running
//! is idempotent: unchanged files come back as duplicates and are
//! skipped. Scraped code is never executed.

use crate::corpus;
use crate::rust_check;
use crate::validate::InputRow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

const REMOTE_REPOS: [(&str, &str); 2] = [
    (
        "screencapture",
        "https://github.com/Eric-Lautanen/screencapture.git",
    ),
    ("editor", "https://github.com/Eric-Lautanen/editor.git"),
];
const LOCAL_REPO: &str = "taskmanager";
const REPO_NAMES: [&str; 3] = ["screencapture", "editor", "taskmanager"];
const FALLBACK_CATEGORY: &str = "cli_tool_skeleton";

pub struct Opts {
    pub repos_root: PathBuf,
    pub generated_dir: PathBuf,
    pub data_dir: PathBuf,
    pub sync: bool,
    pub dry_run: bool,
    pub clippy: bool,
    pub max_lines: usize,
    pub only_repo: Option<String>,
}

#[derive(Debug, Default)]
pub struct Report {
    pub synced: Vec<String>,
    pub scanned: usize,
    pub selected: usize,
    pub gated_out: Vec<String>,
    pub landed: usize,
    pub skipped: usize,
    pub failures: usize,
    pub lines: Vec<String>,
    pub skip_reasons: Vec<String>,
}

fn first_line(s: &str) -> &str {
    s.lines().next().unwrap_or("")
}

fn git_output(args: &[&str]) -> Result<std::process::Output, String> {
    Command::new("git")
        .args(args)
        .output()
        .map_err(|e| format!("cannot run git: {e}"))
}

fn sync_remote(name: &str, url: &str, dest: &Path) -> Result<String, String> {
    if dest.join(".git").exists() {
        let dest_s = dest.to_string_lossy().into_owned();
        let out = git_output(&["-C", &dest_s, "pull", "--ff-only"])?;
        if out.status.success() {
            return Ok(format!("{name}: pulled"));
        }
        let why = first_line(&String::from_utf8_lossy(&out.stderr)).to_string();
        return Ok(format!(
            "{name}: pull failed ({why}); kept the existing copy"
        ));
    }
    if dest.exists() {
        return Ok(format!("{name}: present without .git; skipping clone"));
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let dest_s = dest.to_string_lossy().into_owned();
    let out = git_output(&["clone", url, &dest_s])?;
    if out.status.success() {
        Ok(format!("{name}: cloned"))
    } else {
        Err(format!(
            "clone of {name} failed: {}",
            first_line(&String::from_utf8_lossy(&out.stderr))
        ))
    }
}

fn copy_tree(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst).map_err(|e| format!("cannot create {}: {e}", dst.display()))?;
    let rd = std::fs::read_dir(src).map_err(|e| format!("cannot read {}: {e}", src.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| format!("cannot read {}: {e}", src.display()))?;
        let name = entry.file_name();
        if name == "target" || name == ".git" {
            continue;
        }
        let from = entry.path();
        let to = dst.join(&name);
        if from.is_dir() {
            copy_tree(&from, &to)?;
        } else if from.is_file() {
            std::fs::copy(&from, &to)
                .map_err(|e| format!("cannot copy {} to {}: {e}", from.display(), to.display()))?;
        }
    }
    Ok(())
}

fn sync_all(root: &Path, only: &Option<String>, rep: &mut Report) -> Result<(), String> {
    std::fs::create_dir_all(root).map_err(|e| format!("cannot create {}: {e}", root.display()))?;
    for (name, url) in REMOTE_REPOS {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        let line = sync_remote(name, url, &root.join(name))?;
        println!("sync {line}");
        rep.synced.push(line);
    }
    if only.as_deref().is_none_or(|o| o == LOCAL_REPO) {
        let src = root.join("../../..").join(LOCAL_REPO);
        let dest = root.join(LOCAL_REPO);
        if src.is_dir() {
            if dest.exists() {
                let dest_canon = std::fs::canonicalize(&dest).ok();
                let src_canon = std::fs::canonicalize(&src).ok();
                if dest_canon.is_some() && dest_canon == src_canon {
                    return Err(format!(
                        "refusing to refresh {LOCAL_REPO}: destination equals source {}",
                        src.display()
                    ));
                }
                let dest_parent = dest.parent().and_then(|p| std::fs::canonicalize(p).ok());
                let root_canon = std::fs::canonicalize(root).ok();
                if dest_parent.is_none() || dest_parent != root_canon {
                    return Err(format!(
                        "refusing to remove {} outside repos root {}",
                        dest.display(),
                        root.display()
                    ));
                }
                std::fs::remove_dir_all(&dest)
                    .map_err(|e| format!("cannot refresh {}: {e}", dest.display()))?;
            }
            copy_tree(&src, &dest)?;
            let line = format!("{LOCAL_REPO}: copied fresh from {}", src.display());
            println!("sync {line}");
            rep.synced.push(line);
        } else {
            println!(
                "sync {LOCAL_REPO}: local source {} not found; skipping",
                src.display()
            );
        }
    }
    Ok(())
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let rd = std::fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    let mut entries: Vec<_> = rd
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if path.is_dir() {
            if matches!(name.as_str(), "target" | ".git" | "tests" | "examples") {
                continue;
            }
            collect_rs(&path, out)?;
        } else if path.extension().is_some_and(|x| x == "rs") {
            out.push(path);
        }
    }
    Ok(())
}

fn self_contained(text: &str, max_lines: usize) -> bool {
    let mut lines = 0usize;
    for line in text.lines() {
        lines += 1;
        let t = line.trim();
        if t.starts_with("mod ") && t.ends_with(';') && !t.contains('{') {
            return false;
        }
    }
    (4..=max_lines).contains(&lines)
        && text.chars().count() <= 2000
        && !text.contains("unsafe")
        && !text.contains("crate::")
        && !text.contains("super::")
        && !text.contains("#[allow")
        && !text.contains("#[expect")
        && !text.contains("```")
}

fn difficulty_for(lines: usize) -> &'static str {
    if lines <= 15 {
        "easy"
    } else if lines <= 40 {
        "medium"
    } else {
        "hard"
    }
}

fn normalize_code(text: &str) -> String {
    // Windows clones may carry CRLF; corpus rows are LF only and
    // rustfmt --check would flag every CRLF file. End with exactly
    // one newline: rustfmt --check also flags a missing final one.
    format!(
        "{}\n",
        text.replace("\r\n", "\n").replace('\r', "\n").trim_end()
    )
}

fn category_of(repo: &str, cats: &crate::categories::Categories) -> String {
    // One category per source repo (rs_<repo>_NNNNNN ids), so eval
    // breakdowns stay per-source and whole files can be held out
    // by id at freeze time. Falls back until the category exists.
    if cats.find(repo).is_some() {
        repo.to_string()
    } else {
        FALLBACK_CATEGORY.to_string()
    }
}

fn make_row(
    repo: &str,
    display_words: &str,
    unit: &str,
    category: &str,
    code: &str,
    cats: &crate::categories::Categories,
) -> Option<InputRow> {
    let cat = cats.find(category)?;
    let intent = if cat.intents.iter().any(|i| i == "example") {
        "example".to_string()
    } else {
        cat.intents.first()?.clone()
    };
    let variant = display_words
        .bytes()
        .fold(0usize, |acc, b| acc.wrapping_add(b as usize))
        % 4;
    let user = match variant {
        0 => format!("show me the {display_words} code from the {repo} project."),
        1 => format!("give me the {display_words} code from the {repo} project."),
        2 => format!("walk me through the {display_words} code from the {repo} project."),
        _ => format!("what does the {display_words} code from the {repo} project look like?"),
    };
    let assistant = format!(
        "the {display_words} {unit} from {repo} stands alone as one unit, and its full code sits below as written.\n```rust\n{code}\n```"
    );
    Some(InputRow {
        intent,
        difficulty: difficulty_for(code.lines().count()).to_string(),
        thinking: None,
        code: None,
        code_check: None,
        turns: vec![
            ("user".to_string(), user),
            ("assistant".to_string(), assistant),
        ],
    })
}

/// One candidate file -> (category, code, row). None when the file
/// is not self-contained or out of the line band.
fn candidate(
    repo: &str,
    rel: &Path,
    text: &str,
    max_lines: usize,
    cats: &crate::categories::Categories,
) -> Option<(String, String, InputRow)> {
    if !self_contained(text, max_lines) {
        return None;
    }
    let code = normalize_code(text);
    let stem = rel
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "module".to_string());
    let stem_words = stem.replace('_', " ");
    let category = category_of(repo, cats);
    let row = make_row(repo, &stem_words, "file", &category, &code, cats)?;
    Some((category, code, row))
}

/// One extracted top-level item -> (category, code, row, label).
/// Items referencing sibling modules almost never compile alone;
/// the gate filters those out, which is the point of gating.
fn item_candidate(
    repo: &str,
    rel: &Path,
    name: &str,
    item_text: &str,
    cats: &crate::categories::Categories,
) -> Option<(String, String, InputRow, String)> {
    let lines = item_text.lines().count();
    if !(4..=40).contains(&lines)
        || item_text.chars().count() > 2000
        || item_text.contains("unsafe")
        || item_text.contains("crate::")
        || item_text.contains("super::")
        || item_text.contains("#[allow")
        || item_text.contains("#[expect")
        || item_text.contains("```")
    {
        return None;
    }
    let code = normalize_code(item_text);
    let category = category_of(repo, cats);
    let words = if name.chars().any(|c| c.is_lowercase()) {
        name.replace('_', " ")
    } else {
        name.to_lowercase().replace('_', " ")
    };
    let row = make_row(repo, &words, "code", &category, &code, cats)?;
    Some((category, code, row, format!("{}#{name}", rel.display())))
}

#[derive(Default)]
struct ScanState {
    block_comment: i32,
    raw_hashes: Option<usize>,
    in_string: bool,
}

fn at_normal(state: &ScanState) -> bool {
    state.block_comment == 0 && state.raw_hashes.is_none() && !state.in_string
}

/// Scan one line, updating state; returns the net brace delta
/// outside strings, char literals, and comments. Lifetimes are
/// told apart from char literals by shape (`'a'` is a char, a
/// bare `'a` is not).
fn scan_line(cs: &[char], st: &mut ScanState) -> i32 {
    let mut delta = 0i32;
    let mut i = 0usize;
    while i < cs.len() {
        if st.block_comment > 0 {
            if cs[i] == '/' && cs.get(i + 1) == Some(&'*') {
                st.block_comment += 1;
                i += 2;
            } else if cs[i] == '*' && cs.get(i + 1) == Some(&'/') {
                st.block_comment -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if let Some(h) = st.raw_hashes {
            if cs[i] == '"' && (0..h).all(|k| cs.get(i + 1 + k) == Some(&'#')) {
                st.raw_hashes = None;
                i += 1 + h;
            } else {
                i += 1;
            }
            continue;
        }
        if st.in_string {
            if cs[i] == '\\' {
                i += 2;
            } else {
                if cs[i] == '"' {
                    st.in_string = false;
                }
                i += 1;
            }
            continue;
        }
        match cs[i] {
            '/' if cs.get(i + 1) == Some(&'/') => break,
            '/' if cs.get(i + 1) == Some(&'*') => {
                st.block_comment = 1;
                i += 2;
            }
            '"' => {
                st.in_string = true;
                i += 1;
            }
            'r' if raw_string_start(cs, i) => {
                let mut h = 0usize;
                while cs.get(i + 1 + h) == Some(&'#') {
                    h += 1;
                }
                st.raw_hashes = Some(h);
                i += 1 + h + 1;
            }
            '\'' => {
                i += char_literal_len(cs, i);
            }
            '{' => {
                delta += 1;
                i += 1;
            }
            '}' => {
                delta -= 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    delta
}

fn raw_string_start(cs: &[char], i: usize) -> bool {
    if i > 0 && (cs[i - 1].is_alphanumeric() || cs[i - 1] == '_') {
        return false;
    }
    let mut j = i + 1;
    while cs.get(j) == Some(&'#') {
        j += 1;
    }
    cs.get(j) == Some(&'"')
}

/// Length of the char literal at `i` (cs[i] == '\''), or 1 when
/// this apostrophe starts a lifetime instead.
fn char_literal_len(cs: &[char], i: usize) -> usize {
    if cs.get(i + 1) == Some(&'\\') {
        let mut j = i + 2;
        while j < cs.len() && j <= i + 6 {
            if cs[j] == '\\' {
                j += 2;
                continue;
            }
            if cs[j] == '\'' {
                return j + 1 - i;
            }
            j += 1;
        }
        return 1;
    }
    if cs.get(i + 1).is_some() && cs.get(i + 2) == Some(&'\'') {
        return 3;
    }
    1
}

fn is_item_start(t: &str) -> bool {
    if t.starts_with("macro_rules!") {
        return true;
    }
    for word in t.split_whitespace() {
        if matches!(
            word,
            "pub" | "pub(crate)" | "pub(super)" | "pub(self)" | "async" | "unsafe" | "default"
        ) {
            continue;
        }
        return matches!(
            word,
            "fn" | "struct" | "enum" | "impl" | "trait" | "const" | "static" | "type" | "union"
        );
    }
    false
}

fn item_name(item: &str) -> Option<(String, String)> {
    for line in item.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let mut i = 0usize;
        while i < words.len() {
            let w = words[i];
            if matches!(
                w,
                "pub" | "pub(crate)" | "pub(super)" | "pub(self)" | "async" | "unsafe" | "default"
            ) {
                i += 1;
                continue;
            }
            if w == "impl" {
                return impl_name(&words[i + 1..]).map(|n| ("impl".to_string(), n));
            }
            if matches!(
                w,
                "fn" | "struct" | "enum" | "trait" | "type" | "const" | "static" | "union"
            ) {
                let next = words.get(i + 1)?;
                let name = next.split(['<', '(', ':', ';', '=']).next().unwrap_or(next);
                if !name.is_empty() && name.chars().next().is_some_and(|c| c.is_alphabetic()) {
                    let kind = if w == "fn" { "function" } else { w };
                    return Some((kind.to_string(), name.to_string()));
                }
            }
            break;
        }
    }
    None
}

/// Name for an impl item: `impl<T> Foo<T>` -> "Foo"; `impl Display for X`
/// -> "Display for X", so trait impls do not all collide on one prompt.
/// The header (up to `{` or `where`) is split on a top-level ` for `,
/// so path-qualified traits (`fmt::Display`) and generic trait args
/// (`From<A>`) keep distinct names per target type.
fn impl_name(rest: &[&str]) -> Option<String> {
    let joined = rest.join(" ");
    let header = joined.split('{').next().unwrap_or(&joined);
    let header = header.split(" where ").next().unwrap_or(header);
    let chars: Vec<char> = header.chars().collect();
    let mut depth = 0i32;
    let mut for_at: Option<usize> = None;
    let mut i = 0usize;
    while i < chars.len() {
        match chars[i] {
            '<' | '(' | '[' => depth += 1,
            '>' | ')' | ']' => depth -= 1,
            _ => {}
        }
        if depth == 0 && chars[i..].starts_with(&[' ', 'f', 'o', 'r', ' ']) {
            for_at = Some(i);
            break;
        }
        i += 1;
    }
    let clean = |cs: &[char]| -> String {
        cs.iter()
            .filter(|c| !c.is_whitespace() && **c != '&' && **c != '*')
            .collect()
    };
    let skip_generics = |cs: &[char]| -> usize {
        let mut start = 0usize;
        while start < cs.len() && cs[start].is_whitespace() {
            start += 1;
        }
        if start < cs.len() && cs[start] == '<' {
            let mut depth = 0i32;
            while start < cs.len() {
                match cs[start] {
                    '<' => depth += 1,
                    '>' => depth -= 1,
                    _ => {}
                }
                start += 1;
                if depth == 0 {
                    break;
                }
            }
        }
        while start < cs.len() && cs[start].is_whitespace() {
            start += 1;
        }
        start
    };
    let last_segment = |cs: &[char]| -> String {
        let mut depth = 0i32;
        let mut cut = 0usize;
        let mut k = 0usize;
        while k + 1 < cs.len() {
            match cs[k] {
                '<' | '(' | '[' => depth += 1,
                '>' | ')' | ']' => depth -= 1,
                ':' if depth == 0 && cs[k + 1] == ':' => {
                    cut = k + 2;
                    k += 1;
                }
                _ => {}
            }
            k += 1;
        }
        clean(&cs[cut..])
    };
    match for_at {
        Some(pos) => {
            let ty = clean(&chars[pos + 5..]);
            if ty.is_empty() || !ty.chars().next().is_some_and(|c| c.is_alphabetic()) {
                return None;
            }
            let trait_slice = &chars[..pos];
            let start = skip_generics(trait_slice);
            let tr = last_segment(&trait_slice[start..]);
            if tr.is_empty() {
                return None;
            }
            Some(format!("{tr} for {ty}"))
        }
        None => {
            let start = skip_generics(&chars);
            let seg = last_segment(&chars[start..]);
            let name = seg.split('<').next().unwrap_or(&seg).to_string();
            if name.is_empty() || !name.chars().next().is_some_and(|c| c.is_alphabetic()) {
                return None;
            }
            Some(name)
        }
    }
}

/// Split a file into top-level items (name, text). Brace counting
/// skips strings, char literals, and comments; only rough accuracy
/// matters because every item still faces the compile gate.
/// Doc comments, attributes, and `use` lines attach to the next item.
fn split_items(text: &str) -> Vec<(String, String)> {
    let mut items = Vec::new();
    let mut state = ScanState::default();
    let mut depth = 0i32;
    let mut prefix: Vec<String> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut started = false;
    let mut saw_open = false;
    for line in text.lines() {
        let t = line.trim();
        if depth == 0 && !started && at_normal(&state) {
            if t.is_empty() || (t.starts_with("//") && !t.starts_with("///")) {
                // blank or plain comment line: prefix survives
            } else if t.starts_with("///")
                || t.starts_with("#[")
                || (t.starts_with("use ") && t.ends_with(';'))
            {
                prefix.push(line.to_string());
            } else if is_item_start(t) {
                current.append(&mut prefix);
                started = true;
                saw_open = false;
            } else {
                prefix.clear();
            }
        }
        if started {
            current.push(line.to_string());
        }
        let before = depth;
        let cs: Vec<char> = line.chars().collect();
        depth += scan_line(&cs, &mut state);
        if depth > before {
            saw_open = true;
        }
        if depth < 0 {
            depth = 0;
        }
        if started && depth == 0 && (saw_open || t.ends_with(';')) {
            let item = current.join("\n");
            if let Some((kind, name)) = item_name(&item) {
                // Kind rides along in the display name so a struct
                // and an impl of the same type get different prompts.
                items.push((format!("{kind} {name}"), item));
            }
            current.clear();
            started = false;
            saw_open = false;
        }
    }
    items
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn serialize_input(r: &InputRow) -> String {
    let turns = r
        .turns
        .iter()
        .map(|(role, text)| {
            format!(
                "{{\"role\":\"{}\",\"text\":\"{}\"}}",
                escape_json(role),
                escape_json(text)
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"intent\":\"{}\",\"difficulty\":\"{}\",\"turns\":[{turns}]}}",
        escape_json(&r.intent),
        escape_json(&r.difficulty)
    )
}

pub fn run(o: &Opts) -> Result<Report, String> {
    let cats = corpus::load_categories(&o.data_dir)?.ok_or_else(|| {
        format!(
            "no categories.json in {}; scrape-repos needs one",
            o.data_dir.display()
        )
    })?;
    let edition = cats.rules.code_edition.clone();
    let mut rep = Report::default();
    if o.sync && o.dry_run {
        println!("dry-run: skipping repo sync");
    } else if o.sync {
        sync_all(&o.repos_root, &o.only_repo, &mut rep)?;
    }
    let mut groups: BTreeMap<String, Vec<InputRow>> = BTreeMap::new();
    for repo in REPO_NAMES {
        if o.only_repo.as_deref().is_some_and(|only| only != repo) {
            continue;
        }
        let root = o.repos_root.join(repo);
        if !root.is_dir() {
            println!(
                "skip {repo}: {} not present (run without --no-sync to fetch it)",
                root.display()
            );
            continue;
        }
        let mut files = Vec::new();
        collect_rs(&root, &mut files)?;
        let mut selected = 0usize;
        for file in &files {
            rep.scanned += 1;
            let Ok(text) = std::fs::read_to_string(file) else {
                continue;
            };
            let rel = file.strip_prefix(&root).unwrap_or(file);
            let mut cands: Vec<(String, String, InputRow, String)> = Vec::new();
            if let Some((category, code, row)) = candidate(repo, rel, &text, o.max_lines, &cats) {
                cands.push((category, code, row, rel.display().to_string()));
            } else {
                for (iname, icode) in split_items(&text) {
                    if let Some(x) = item_candidate(repo, rel, &iname, &icode, &cats) {
                        cands.push(x);
                    }
                }
            }
            for (category, code, row, label) in cands {
                selected += 1;
                rep.selected += 1;
                // A clippy-cache lock timeout is contention, not a
                // lint failure: retry before counting it gated out.
                let mut attempt = 0;
                let checked = loop {
                    attempt += 1;
                    match rust_check::check_code_full(&code, &edition, o.clippy) {
                        Err(e)
                            if e.starts_with(rust_check::CLIPPY_LOCKED_PREFIX) && attempt <= 6 =>
                        {
                            std::thread::sleep(std::time::Duration::from_secs(10));
                        }
                        other => break other,
                    }
                };
                match checked {
                    Ok(()) => groups.entry(category).or_default().push(row),
                    Err(e) => rep
                        .gated_out
                        .push(format!("{repo}/{label}: {}", first_line(&e))),
                }
            }
        }
        println!("{repo}: selected {selected} candidate(s)");
    }
    if !o.dry_run && !groups.is_empty() {
        std::fs::create_dir_all(&o.generated_dir)
            .map_err(|e| format!("cannot create {}: {e}", o.generated_dir.display()))?;
        for (slug, rows) in &groups {
            let mut buf = String::new();
            for r in rows {
                buf.push_str(&serialize_input(r));
                buf.push('\n');
            }
            let path = o.generated_dir.join(format!("{slug}.jsonl"));
            std::fs::write(&path, buf)
                .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        }
    }
    for (slug, rows) in groups {
        // The corpus lock is contended by the lander and other
        // agents; retry lock failures instead of aborting the run,
        // and keep going with the next category on a hard failure.
        let mut attempt = 0usize;
        loop {
            attempt += 1;
            let overlap = crate::overlap::OverlapPaths::default();
            match corpus::add_rows(
                &o.data_dir,
                &cats,
                &slug,
                rows.clone(),
                None,
                corpus::AddOpts {
                    by: Some("scrape-repos"),
                    dry_run: o.dry_run,
                    overlap: &overlap,
                },
            ) {
                Ok(report) => {
                    rep.landed += report.accepted.len();
                    rep.skipped += report.skipped.len();
                    rep.skip_reasons
                        .extend(report.skipped.iter().take(3).cloned());
                    rep.lines.push(format!(
                        "{slug}: {} row(s) (batch {}, {} skipped){}",
                        report.accepted.len(),
                        report.batch,
                        report.skipped.len(),
                        if o.dry_run { " [dry-run]" } else { "" }
                    ));
                    break;
                }
                Err(e) if e.starts_with(corpus::ERR_LOCKED_PREFIX) && attempt <= 40 => {
                    std::thread::sleep(Duration::from_secs(10));
                }
                Err(e) => {
                    rep.failures += 1;
                    rep.lines.push(format!("{slug}: ADD FAILED {e}"));
                    break;
                }
            }
        }
    }
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::{impl_name, item_name};

    #[test]
    fn impl_name_handles_generics_and_traits() {
        assert_eq!(impl_name(&["<T>", "Foo<T>"]).as_deref(), Some("Foo"));
        assert_eq!(
            impl_name(&["<K,", "V>", "Cache<K,", "V>"]).as_deref(),
            Some("Cache")
        );
        assert_eq!(
            impl_name(&["Display", "for", "X"]).as_deref(),
            Some("Display for X")
        );
        assert_eq!(
            impl_name(&["<T>", "Display", "for", "X<T>"]).as_deref(),
            Some("Display for X<T>")
        );
        assert_eq!(impl_name(&["Foo"]).as_deref(), Some("Foo"));
        // Path-qualified traits: last segment differs per target type.
        assert_eq!(
            impl_name(&["fmt::Display", "for", "A"]).as_deref(),
            Some("Display for A")
        );
        assert_eq!(
            impl_name(&["fmt::Display", "for", "B"]).as_deref(),
            Some("Display for B")
        );
        // Generic trait args stay with the trait side.
        assert_eq!(
            impl_name(&["From<A>", "for", "B"]).as_deref(),
            Some("From<A> for B")
        );
        assert_eq!(
            impl_name(&["From<C>", "for", "B"]).as_deref(),
            Some("From<C> for B")
        );
        assert_eq!(
            impl_name(&["Trait", "for", "&Foo"]).as_deref(),
            Some("Trait for Foo")
        );
    }

    #[test]
    fn item_name_reports_kind() {
        assert_eq!(
            item_name("struct Foo {\n    x: u8,\n}"),
            Some(("struct".to_string(), "Foo".to_string()))
        );
        assert_eq!(
            item_name("impl Display for Foo {"),
            Some(("impl".to_string(), "Display for Foo".to_string()))
        );
        assert_eq!(
            item_name("fn helper() {"),
            Some(("function".to_string(), "helper".to_string()))
        );
    }
}
