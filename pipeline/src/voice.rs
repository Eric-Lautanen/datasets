//! Voice scan: the writing faults a schema check cannot see.
//!
//! Slop words, style marks, echo gaps and formula openers. Read-only, it
//! never writes a row, which keeps the hand-written-only law intact.
//! `pipeline check-voice` prints these findings.

use crate::corpus::load_corpus;
use std::collections::BTreeMap;
use std::path::Path;

/// Marketing slop and sayings that read as advice. Matched on the prose
/// only, with inline code and fenced code removed.
pub const SLOP: &[&str] = &[
    "delv-",
    "dive into",
    "deep dive",
    "journey-",
    "unlock-",
    "leverag-",
    "robust-",
    "seamless-",
    "tapestry-",
    "testament-",
    "ever-evolv-",
    "game-chang-",
    "landscape-",
    "realm-",
    "embark-",
    "elevate-",
    "foster-",
    "meticulous-",
    "plethora-",
    "myriad-",
    "pivotal-",
    "crucial-",
    "in today's",
    "at the end of the day",
    "the key is",
    "remember that",
    "keep in mind",
    "great question",
    "certainly-",
    "of course",
    "let me know",
    "feel free",
    "i hope",
    "as an ai",
    "here's",
    "in conclusion",
    "supercharg-",
    "empower-",
    "unleash-",
    "cutting-edge-",
    "state-of-the-art-",
    "best-in-class-",
    "holistic-",
    "synergy-",
    "paradigm-",
    "nuanced-",
    "arguably-",
    "it is important to note",
    "worth noting",
    "that said",
    "is the truth",
    "is the map",
];

/// Openers that turn into a habit when they repeat. A file where these
/// start more than `FORMULA_CEILING_PCT` of first replies is reported.
pub const FORMULA_OPENERS: &[&str] = &["then", "so", "and", "yes", "no", "okay", "right"];
pub const FORMULA_CEILING_PCT: usize = 15;
/// A file needs this many rows before the opener share means anything.
pub const FORMULA_MIN_ROWS: usize = 8;

#[derive(Debug, Default)]
pub struct Report {
    pub rows: usize,
    pub load_errors: usize,
    pub slop: usize,
    pub style: usize,
    pub echo_gaps: usize,
    pub formula_files: Vec<String>,
    pub findings: Vec<String>,
}

impl Report {
    pub fn is_clean(&self) -> bool {
        self.load_errors == 0
            && self.slop == 0
            && self.style == 0
            && self.echo_gaps == 0
            && self.formula_files.is_empty()
    }
}

fn strip_fences(text: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            inside = !inside;
            continue;
        }
        if !inside {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Prose with inline code removed: what the style rules judge.
fn prose_only(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_fence = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let mut in_code = false;
        for ch in line.chars() {
            if ch == '`' {
                in_code = !in_code;
                continue;
            }
            if !in_code {
                out.push(ch);
            }
        }
        out.push('\n');
    }
    out
}

/// Prose with the words inside inline code kept: what the echo rule reads.
fn with_terms(text: &str) -> String {
    strip_fences(text).replace('`', "")
}

fn style_problem_lower(prose: &str, low: &str) -> bool {
    if prose.contains('!') || prose.contains('—') {
        return true;
    }
    if prose.contains(" - ") || prose.contains(" – ") {
        return true;
    }
    low.contains("is not just") || low.contains("isn't just") || low.contains("not only")
}

#[cfg(test)]
fn style_problem(prose: &str) -> bool {
    let low = prose.to_lowercase();
    style_problem_lower(prose, &low)
}

/// True when the reply shares no content word with the user turn.
/// Delegates to validate's shared exchange_echo_gap (question
/// replies exempt), so the gates agree by construction.
fn echo_gap(user: &str, reply: &str) -> bool {
    crate::validate::exchange_echo_gap(user, reply)
}

/// Slop hits in prose: whole-word match with a word boundary on
/// both sides, so "unlock" cannot hit mid-word and "the key is"
/// cannot hit "the key isn't" or "the key issue". Single-word
/// entries are stems marked with a trailing '-' ("delv-",
/// "unlock-", "game-chang-"), so inflected forms (delves,
/// leveraging, unlocks) still hit; multi-word phrases keep exact
/// whole-phrase matching. Whole-word hits can still be legitimate
/// technical uses (locking a mutex, a test harness); those are
/// finder hits to hand-read, not verdicts.
fn slop_hits_lower(low: &str) -> Vec<&'static str> {
    SLOP.iter()
        .copied()
        .filter(|word| slop_match(low, word))
        .collect()
}

#[cfg(test)]
fn slop_hits(prose: &str) -> Vec<&'static str> {
    let low = prose.to_lowercase();
    slop_hits_lower(&low)
}

fn slop_match(hay: &str, needle: &str) -> bool {
    // Entries carrying a trailing '-' ("game-chang-") are stems:
    // match the part before the marker with no right boundary.
    let (needle, stem) = match needle.strip_suffix('-') {
        Some(base) => (base, true),
        None => (needle, false),
    };
    let bytes = hay.as_bytes();
    let is_boundary = |b: u8| !(b.is_ascii_alphanumeric() || b == b'_');
    let mut from = 0usize;
    while let Some(rel) = hay[from..].find(needle) {
        let start = from + rel;
        let left_ok = start == 0 || is_boundary(bytes[start - 1]);
        let end = start + needle.len();
        let right_ok = stem || end >= hay.len() || is_boundary(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

pub fn scan(dir: &Path) -> Result<Report, String> {
    let loaded = load_corpus(dir)?;
    let mut report = Report {
        load_errors: loaded.errors.len(),
        ..Report::default()
    };
    if !loaded.errors.is_empty() {
        report.findings.push(format!(
            "load errors: {} (first: {})",
            loaded.errors.len(),
            loaded.errors[0]
        ));
    }
    let mut rows_per_file: BTreeMap<String, usize> = BTreeMap::new();
    let mut formula_per_file: BTreeMap<String, usize> = BTreeMap::new();

    for entry in &loaded.rows {
        report.rows += 1;
        *rows_per_file.entry(entry.file.clone()).or_insert(0) += 1;
        let turns = &entry.row.turns;
        let mut seen_opener = false;

        for (i, (role, text)) in turns.iter().enumerate() {
            if role != "assistant" {
                continue;
            }
            let prose = prose_only(text);
            let low = if prose.bytes().any(|b| b.is_ascii_uppercase()) {
                std::borrow::Cow::Owned(prose.to_lowercase())
            } else {
                std::borrow::Cow::Borrowed(prose.as_str())
            };
            for word in slop_hits_lower(&low) {
                report.slop += 1;
                report.findings.push(format!(
                    "{}:{} {} slop: {word:?}",
                    entry.file, entry.line, entry.row.id
                ));
            }
            if style_problem_lower(&prose, &low) {
                report.style += 1;
                report.findings.push(format!(
                    "{}:{} {} style: {}",
                    entry.file,
                    entry.line,
                    entry.row.id,
                    first_sentence(&prose)
                ));
            }
            // Question replies are exempt from echo (same rule as
            // validate): a clarifying question cannot echo a noun it
            // has not been told yet.
            if i > 0 && turns[i - 1].0 == "user" {
                let terms = with_terms(text);
                if echo_gap(&turns[i - 1].1, &terms) {
                    report.echo_gaps += 1;
                    report.findings.push(format!(
                        "{}:{} {} echo: {}",
                        entry.file,
                        entry.line,
                        entry.row.id,
                        first_sentence(&terms)
                    ));
                }
            }
            if !seen_opener {
                seen_opener = true;
                let opener = opener_word(&prose);
                if FORMULA_OPENERS.contains(&opener.as_str()) {
                    *formula_per_file.entry(entry.file.clone()).or_insert(0) += 1;
                }
            }
        }
    }

    let mut formula_rows: Vec<(String, f64, usize)> = Vec::new();
    for (file, count) in &formula_per_file {
        let rows = rows_per_file.get(file).copied().unwrap_or(0);
        if rows == 0 || rows < FORMULA_MIN_ROWS {
            continue;
        }
        let pct = *count as f64 * 100.0 / rows as f64;
        if pct > FORMULA_CEILING_PCT as f64 {
            formula_rows.push((file.clone(), pct, rows));
        }
    }
    formula_rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (file, pct, rows) in &formula_rows {
        report
            .formula_files
            .push(format!("{file} formula_openers {pct:.0}% of {rows} rows"));
    }
    if let Some((file, pct, rows)) = formula_rows.first() {
        report.findings.push(format!(
            "summary formula_openers: {file} formula_openers {pct:.0}% of {rows} rows"
        ));
    }
    Ok(report)
}

fn first_sentence(text: &str) -> String {
    let trimmed = text.trim();
    trimmed.chars().take(64).collect()
}

fn opener_word(prose: &str) -> String {
    prose
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_ascii_alphabetic())
        .to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_code_is_stripped_from_prose() {
        let text = "run `git reset --soft` on the commit, and it stays staged.";
        assert_eq!(
            with_terms(text),
            "run git reset --soft on the commit, and it stays staged.\n"
        );
        assert!(!style_problem(&prose_only(text)));
    }

    #[test]
    fn a_spaced_dash_in_prose_is_a_finding() {
        assert!(style_problem("the build failed - again."));
        assert!(style_problem("it works!"));
        assert!(!style_problem("the build failed, again."));
    }

    #[test]
    fn echo_needs_one_shared_content_word() {
        assert!(echo_gap(
            "why is my pipe slow?",
            "time each side on its own."
        ));
        assert!(!echo_gap(
            "why is my pipe slow?",
            "a slow pipe has one command that waits."
        ));
        // function words alone do not count as an echo
        assert!(echo_gap("the file is big", "you can read it later"));
        assert!(!echo_gap("the retry ran twice", "two retry lines show it"));
    }

    #[test]
    fn words_drop_short_words_and_function_words() {
        assert_eq!(
            crate::validate::content_words("is the pipe slow?"),
            std::collections::BTreeSet::from(["pip".to_string(), "slow".to_string()])
        );
    }

    #[test]
    fn word_forms_echo_each_other() {
        assert!(!echo_gap(
            "sorry, I broke the build",
            "a broken build is easy to undo"
        ));
        assert!(!echo_gap(
            "how do I retry a request",
            "each retry waits two seconds"
        ));
        assert!(!echo_gap(
            "why do my queries stall",
            "the query waits on a lock"
        ));
        assert!(!echo_gap(
            "so we drop the feature?",
            "dropping it is one option"
        ));
    }

    #[test]
    fn slop_matches_at_word_boundaries() {
        // Production matcher, not a re-implementation: hits need a
        // word boundary on both sides, so longer words that merely
        // contain an entry as a mid-word substring stay clean.
        assert_eq!(slop_hits("the cache is robust now"), vec!["robust-"]);
        assert!(slop_hits("the cache holds the last answer").is_empty());
        assert!(slop_hits("a preunlock check runs first").is_empty());
        assert_eq!(
            slop_hits("a game-changer for the team"),
            vec!["game-chang-"]
        );
        assert!(slop_hits("she delves into the logs").contains(&"delv-"));
        assert!(slop_hits("leveraging the cache helps").contains(&"leverag-"));
        assert!(slop_hits("he unlocks the mutex").contains(&"unlock-"));
        // "harness" is domain vocabulary here (test harness, MCP harness),
        // not marketing slop, so it is not in the list.
        assert!(slop_hits("the test harness runs the suite").is_empty());
        assert!(slop_hits("route log output to the harness log").is_empty());
        // "elevate-" must not hit the lift noun "elevator".
        assert!(slop_hits("the elevator arrived").is_empty());
        assert!(slop_hits("elevated prices hurt sales").contains(&"elevate-"));
        assert!(!slop_hits("the key isn't missing").contains(&"the key is"));
        assert!(!slop_hits("the key issue is elsewhere").contains(&"the key is"));
    }

    #[test]
    fn opener_word_ignores_leading_marks() {
        assert_eq!(opener_word("  then read the diff"), "then");
        assert_eq!(opener_word("`grep` reads lines"), "grep");
    }
}
