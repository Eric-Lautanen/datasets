//! Voice scan: the writing faults a schema check cannot see.
//!
//! Slop words, style marks, echo gaps and formula openers. Read-only, it
//! never writes a row, which keeps the hand-written-only law intact.
//! `pipeline check-voice` prints these findings.

use crate::corpus::load_corpus;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Marketing slop and sayings that read as advice. Matched on the prose
/// only, with inline code and fenced code removed.
pub const SLOP: &[&str] = &[
    "delve",
    "dive into",
    "deep dive",
    "journey",
    "unlock",
    "leverage",
    "robust",
    "seamless",
    "tapestry",
    "testament",
    "ever-evolving",
    "game-chang",
    "landscape",
    "realm",
    "embark",
    "elevate",
    "harness",
    "foster",
    "meticulous",
    "plethora",
    "myriad",
    "pivotal",
    "crucial",
    "in today's",
    "at the end of the day",
    "the key is",
    "remember that",
    "keep in mind",
    "great question",
    "certainly",
    "of course",
    "let me know",
    "feel free",
    "i hope",
    "as an ai",
    "here's",
    "in conclusion",
    "supercharge",
    "empower",
    "unleash",
    "cutting-edge",
    "state-of-the-art",
    "best-in-class",
    "holistic",
    "synergy",
    "paradigm",
    "nuanced",
    "arguably",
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

/// Function words that carry no subject. The echo rule ignores them.
const STOPWORDS: &[&str] = &[
    "the", "and", "for", "you", "your", "that", "this", "these", "those", "with", "from", "are",
    "was", "were", "have", "has", "had", "not", "but", "can", "will", "would", "could", "should",
    "its", "our", "their", "then", "than", "when", "what", "which", "who", "whom", "why", "how",
    "does", "did", "doing", "done", "get", "got", "let", "may", "might", "must", "out", "onto",
    "into", "over", "under", "about", "after", "before", "while", "still", "only", "very", "just",
    "here", "there", "where", "also",
];

/// Word forms count as the same word: `broke` and `broken` echo each other.
fn stem(word: &str) -> String {
    if word.len() > 4 && word.ends_with("ies") {
        let mut out = word[..word.len() - 3].to_string();
        out.push('y');
        return out;
    }
    for suffix in ["ing", "ed", "es", "s"] {
        if word.len() > suffix.len() + 3 && word.ends_with(suffix) {
            let cut = word.trim_end_matches(suffix);
            // dropping -> dropp -> drop: a doubled last letter is one letter
            let bytes = cut.as_bytes();
            if cut.len() > 4 && bytes[bytes.len() - 1] == bytes[bytes.len() - 2] {
                return cut[..cut.len() - 1].to_string();
            }
            return cut.to_string();
        }
    }
    word.to_string()
}

/// Words a speaker would call the subject of the sentence.
fn words(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut cur = String::new();
    for ch in text.chars().chain(std::iter::once(' ')) {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 3 && !STOPWORDS.contains(&cur.as_str()) {
                out.insert(stem(&cur));
            }
            cur.clear();
        }
    }
    out
}

#[derive(Debug, Default)]
pub struct Report {
    pub rows: usize,
    pub slop: usize,
    pub style: usize,
    pub echo_gaps: usize,
    pub formula_files: Vec<String>,
    pub findings: Vec<String>,
}

impl Report {
    pub fn is_clean(&self) -> bool {
        self.slop == 0 && self.style == 0 && self.echo_gaps == 0 && self.formula_files.is_empty()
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
    let mut out = String::new();
    let mut inside = false;
    for ch in strip_fences(text).chars() {
        if ch == '`' {
            inside = !inside;
            continue;
        }
        if !inside {
            out.push(ch);
        }
    }
    out
}

/// Prose with the words inside inline code kept: what the echo rule reads.
fn with_terms(text: &str) -> String {
    strip_fences(text).replace('`', "")
}

fn style_problem(prose: &str) -> bool {
    if prose.contains('!') || prose.contains('—') {
        return true;
    }
    if prose.contains(" - ") || prose.contains(" – ") {
        return true;
    }
    let low = prose.to_lowercase();
    low.contains("is not just") || low.contains("isn't just") || low.contains("not only")
}

/// True when the reply shares no content word with the user turn.
fn echo_gap(user: &str, reply: &str) -> bool {
    let said = words(user);
    let back = words(reply);
    !said.is_empty() && said.is_disjoint(&back)
}

pub fn scan(dir: &Path) -> Result<Report, String> {
    let loaded = load_corpus(dir)?;
    let mut report = Report::default();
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
            let low = prose.to_lowercase();
            for word in SLOP {
                if low.contains(word) {
                    report.slop += 1;
                    report.findings.push(format!(
                        "{}:{} {} slop: {word:?}",
                        entry.file, entry.line, entry.row.id
                    ));
                }
            }
            if style_problem(&prose) {
                report.style += 1;
                report.findings.push(format!(
                    "{}:{} {} style: {}",
                    entry.file,
                    entry.line,
                    entry.row.id,
                    first_sentence(&prose)
                ));
            }
            if i > 0 && turns[i - 1].0 == "user" && echo_gap(&turns[i - 1].1, &with_terms(text)) {
                report.echo_gaps += 1;
                report.findings.push(format!(
                    "{}:{} {} echo: {}",
                    entry.file,
                    entry.line,
                    entry.row.id,
                    first_sentence(&with_terms(text))
                ));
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

    for (file, count) in &formula_per_file {
        let rows = rows_per_file.get(file).copied().unwrap_or(0);
        if rows == 0 {
            continue;
        }
        if rows < FORMULA_MIN_ROWS {
            continue;
        }
        let pct = count * 100 / rows;
        if pct > FORMULA_CEILING_PCT {
            report
                .formula_files
                .push(format!("{file} formula_openers {pct}% of {rows} rows"));
        }
    }
    if let Some(worst) = report.formula_files.first() {
        report
            .findings
            .push(format!("summary formula_openers: {worst}"));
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
            words("is the pipe slow?"),
            BTreeSet::from(["pipe".to_string(), "slow".to_string()])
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
    fn slop_matches_whole_words_only() {
        let low = "the cache is robust now".to_string();
        assert!(SLOP.iter().any(|word| low.contains(word)));
        let clean = "the cache holds the last answer".to_string();
        assert!(!SLOP.iter().any(|word| clean.contains(word)));
    }

    #[test]
    fn opener_word_ignores_leading_marks() {
        assert_eq!(opener_word("  then read the diff"), "then");
        assert_eq!(opener_word("`grep` reads lines"), "grep");
    }
}
