//! Template gate: deterministic checks for frame templates, slot-filled
//! replies and one-shape Rust blocks.
//!
//! The near-duplicate gate compares word shingles, so a row that swaps
//! one noun in a repeated frame ("the <noun> is <x>, so the <noun>
//! <y>") passes it. This module compares sentence *skeletons* instead:
//! function words and punctuation are kept, content words collapse to
//! `_`. Two rows built from one frame collapse to the same skeleton no
//! matter which nouns fill the slots.
//!
//! Every check here is a pure function of row text and the rules loaded
//! from `categories.json`; the append door turns its findings into
//! refusals with the row and the rule named.

use crate::categories::Rules;
use crate::validate::prose_text;
use std::collections::BTreeSet;

/// Function words kept in a reply skeleton. Everything else collapses
/// to `_`, so the skeleton is the frame, not the topic.
pub const FUNCTION_WORDS: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "so", "that", "this", "these", "those", "it", "its",
    "is", "are", "was", "were", "be", "been", "being", "am", "to", "of", "in", "on", "for", "with",
    "as", "at", "by", "from", "into", "over", "under", "than", "then", "there", "here", "what",
    "which", "who", "whom", "whose", "when", "where", "why", "how", "do", "does", "did", "done",
    "has", "have", "had", "having", "can", "could", "should", "would", "will", "shall", "may",
    "might", "must", "not", "no", "nor", "if", "while", "because", "although", "though", "until",
    "unless", "whether", "i", "me", "my", "mine", "we", "us", "our", "ours", "you", "your",
    "yours", "he", "she", "they", "them", "their", "his", "her", "also", "just", "only", "very",
    "each", "every", "some", "any", "all", "both", "few", "more", "most", "other", "such", "own",
    "same", "too", "it's", "that's", "don't", "doesn't", "isn't", "aren't", "won't", "can't",
    "didn't", "i'm", "you're", "we're", "they're", "there's", "let's", "i'll", "you'll", "we'll",
    "i've", "you've", "we've", "one",
];

/// Closed verb/pronoun list for the user-turn fragment check: an
/// article-led turn with no question mark and none of these words is a
/// topic label ("a pot that boils over on a high flame."), not a
/// message a person would type.
pub const FRAGMENT_VERBS: &[&str] = &[
    "is", "are", "was", "were", "be", "been", "am", "has", "have", "had", "do", "does", "did",
    "can", "could", "should", "would", "will", "may", "might", "must", "need", "needs", "want",
    "wants", "use", "uses", "run", "runs", "make", "makes", "give", "gives", "show", "shows",
    "fix", "fixes", "add", "adds", "remove", "removes", "check", "checks", "keep", "keeps", "try",
    "tries", "write", "writes", "build", "builds", "create", "creates", "call", "calls", "print",
    "prints", "get", "gets", "set", "sets", "take", "takes", "turn", "turns", "look", "looks",
    "see", "sees", "find", "finds", "start", "starts", "stop", "stops", "open", "opens", "close",
    "closes", "read", "reads", "save", "saves", "load", "loads", "parse", "parses", "test",
    "tests", "why", "how", "what", "when", "where", "which", "who", "i", "my", "we", "our", "you",
    "your",
];

/// Rust keywords and common std macro names kept in a block skeleton.
pub const RUST_TOKENS: &[&str] = &[
    "fn",
    "let",
    "mut",
    "pub",
    "use",
    "mod",
    "struct",
    "enum",
    "impl",
    "trait",
    "for",
    "in",
    "if",
    "else",
    "match",
    "while",
    "loop",
    "return",
    "break",
    "continue",
    "const",
    "static",
    "type",
    "where",
    "as",
    "ref",
    "self",
    "super",
    "crate",
    "true",
    "false",
    "unsafe",
    "async",
    "await",
    "move",
    "dyn",
    "extern",
    "main",
    "println",
    "print",
    "eprintln",
    "format",
    "vec",
    "assert",
    "assert_eq",
    "assert_ne",
    "debug_assert",
    "panic",
    "matches",
    "write",
    "writeln",
    "dbg",
    "todo",
    "unimplemented",
    "unreachable",
];

/// Prose word count of the reply (fenced blocks excluded).
pub fn reply_words(text: &str) -> usize {
    prose_text(text).split_whitespace().count()
}

/// Sentence count of the prose (fenced blocks excluded). A terminator
/// only ends a sentence when whitespace or the end of the text follows
/// it, so `main.rs` and `1.5` do not split.
pub fn sentence_count(text: &str) -> usize {
    let prose = prose_text(text);
    let chars: Vec<char> = prose.chars().collect();
    let mut count = 0usize;
    let mut has_content = false;
    for (i, ch) in chars.iter().enumerate() {
        if matches!(ch, '.' | '?' | '!') {
            let boundary = chars.get(i + 1).is_none_or(|next| next.is_whitespace());
            if boundary && has_content {
                count += 1;
                has_content = false;
            }
        } else if ch.is_ascii_alphanumeric() {
            has_content = true;
        }
    }
    if has_content {
        count += 1;
    }
    count
}

/// True when the reply prose uses the `, so ...` connective tail.
pub fn has_so_connective(text: &str) -> bool {
    let words: Vec<String> = prose_text(text)
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
                .to_lowercase()
        })
        .collect();
    words.iter().any(|w| w == "so")
}

/// True when the reply prose opens with an article ("the ...", "a ...").
pub fn starts_with_article(text: &str) -> bool {
    let prose = prose_text(text);
    let first = prose.split_whitespace().next().unwrap_or("");
    let word: String = first
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_lowercase();
    matches!(word.as_str(), "a" | "an" | "the")
}

/// True when a user turn is an article-led noun phrase with no question
/// mark and no verb from the closed list: a topic label, not a message.
pub fn is_user_fragment(text: &str) -> bool {
    let low = text.trim().to_lowercase();
    if low.contains('?') {
        return false;
    }
    let words: Vec<String> = low
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '\''))
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect();
    let Some(first) = words.first() else {
        return false;
    };
    if !matches!(first.as_str(), "a" | "an" | "the") {
        return false;
    }
    !words
        .iter()
        .take(8)
        .any(|w| FRAGMENT_VERBS.contains(&w.as_str()))
}

/// Reply skeleton: prose lowercased, function words and punctuation
/// kept, content words replaced by `_`.
pub fn reply_skeleton(text: &str) -> Vec<String> {
    let prose = prose_text(text).to_lowercase();
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        if cur.is_empty() {
            return;
        }
        let word = std::mem::take(cur);
        if FUNCTION_WORDS.contains(&word.as_str()) {
            out.push(word);
        } else {
            out.push("_".to_string());
        }
    };
    for ch in prose.chars() {
        if ch.is_ascii_alphanumeric() || ch == '\'' {
            cur.push(ch);
        } else {
            flush(&mut cur, &mut out);
            if matches!(ch, '.' | ',' | ';' | ':' | '?' | '!') {
                out.push(ch.to_string());
            }
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// Shingle set over a token stream; an empty stream yields an empty
/// set, a short stream one whole-stream shingle.
pub fn shingles(tokens: &[String], size: usize) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if tokens.is_empty() || size == 0 {
        return out;
    }
    if tokens.len() <= size {
        out.insert(tokens.join(" "));
        return out;
    }
    for window in tokens.windows(size) {
        out.insert(window.join(" "));
    }
    out
}

/// Join every assistant turn of a conversation for skeleton purposes.
pub fn assistant_text(turns: &[(String, String)]) -> String {
    turns
        .iter()
        .filter(|(role, _)| role == "assistant")
        .map(|(_, text)| text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The first fenced `rust` block in the text, if any.
pub fn rust_block(text: &str) -> Option<&str> {
    let mut offset = 0usize;
    let mut start: Option<usize> = None;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim();
        if let Some(s) = start {
            if trimmed == "```" {
                return Some(&text[s..offset]);
            }
        } else if trimmed.starts_with("```rust") || trimmed.starts_with("```rs") {
            start = Some(offset + line.len());
        }
        offset += line.len();
    }
    None
}

/// Every fenced `rust` block in a text, in order. The shape detectors
/// read all of them: a row may put its `#[test]` in a later turn.
pub fn rust_blocks(text: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    let mut offset = 0usize;
    let mut start: Option<usize> = None;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim();
        if let Some(s) = start {
            if trimmed == "```" {
                out.push(&text[s..offset]);
                start = None;
            }
        } else if trimmed.starts_with("```rust") || trimmed.starts_with("```rs") {
            start = Some(offset + line.len());
        }
        offset += line.len();
    }
    out
}

/// The code block of a row: the `code` field when present, else the
/// first fenced Rust block in the turns.
pub fn row_block<'a>(turns: &'a [(String, String)], code: Option<&'a str>) -> Option<&'a str> {
    if let Some(c) = code {
        if !c.trim().is_empty() {
            return Some(c);
        }
    }
    turns
        .iter()
        .filter(|(role, _)| role == "assistant")
        .find_map(|(_, text)| rust_block(text))
}

fn block_tokens(block: &str) -> Vec<String> {
    let chars: Vec<char> = block.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            if RUST_TOKENS.contains(&word.as_str()) {
                out.push(word);
            } else {
                out.push("_".to_string());
            }
        } else if c.is_ascii_digit() {
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '.')
            {
                i += 1;
            }
            out.push("#".to_string());
        } else if c.is_whitespace() {
            i += 1;
        } else {
            out.push(c.to_string());
            i += 1;
        }
    }
    out
}

/// Block skeleton: identifiers collapse to `_`, numbers to `#`, Rust
/// keywords and std macro names stay. Two slot-filled snippets built
/// from one shape collapse to the same skeleton.
pub fn block_skeleton(block: &str) -> Vec<String> {
    block_tokens(block)
}

/// True when the block is exactly one `fn main` and nothing else: no
/// helper function, no struct/enum/impl/trait/mod. That one-call shape
/// is the template the Rust lane has too much of.
pub fn block_is_main_only(block: &str) -> bool {
    let tokens = block_tokens(block);
    let mut fn_count = 0usize;
    let mut has_main = false;
    for (i, tok) in tokens.iter().enumerate() {
        if tok == "fn" {
            fn_count += 1;
            if tokens.get(i + 1).is_some_and(|next| next == "main") {
                has_main = true;
            }
        }
        if matches!(tok.as_str(), "struct" | "enum" | "impl" | "trait" | "mod") {
            return false;
        }
    }
    has_main && fn_count == 1
}

/// All Rust blocks a row carries: the code field (when present) and
/// every fenced block in every turn.
pub fn row_all_blocks<'a>(turns: &'a [(String, String)], code: Option<&'a str>) -> Vec<&'a str> {
    let mut blocks: Vec<&str> = Vec::new();
    if let Some(c) = code {
        if !c.trim().is_empty() {
            blocks.push(c);
        }
    }
    for (_, text) in turns {
        blocks.extend(rust_blocks(text));
    }
    blocks
}

/// Per-row shape the batch quotas and the report read.
#[derive(Debug, Clone, Default)]
pub struct RowShape {
    pub sentences: usize,
    pub so: bool,
    pub article_opener: bool,
    pub fragment_user: bool,
    pub main_only: bool,
    pub long: bool,
    pub has_tests: bool,
    pub has_ffi: bool,
}

/// Measure one row. Reply features come from the last assistant turn
/// (the answer the row teaches); the fragment check reads the first
/// user turn; the block check reads the code field or the fence.
pub fn row_shape(turns: &[(String, String)], code: Option<&str>, long_words: usize) -> RowShape {
    let first_user = turns
        .iter()
        .find(|(role, _)| role == "user")
        .map(|(_, text)| text.as_str())
        .unwrap_or("");
    let last_assistant = turns
        .iter()
        .rev()
        .find(|(role, _)| role == "assistant")
        .map(|(_, text)| text.as_str())
        .unwrap_or("");
    let prose_words = reply_words(last_assistant);
    let blocks = row_all_blocks(turns, code);
    let mut has_tests = false;
    let mut has_ffi = false;
    for b in &blocks {
        let (t, f) = crate::rust_check::block_flags(b);
        has_tests |= t;
        has_ffi |= f;
    }
    RowShape {
        sentences: sentence_count(last_assistant),
        so: has_so_connective(last_assistant),
        article_opener: starts_with_article(last_assistant),
        fragment_user: is_user_fragment(first_user),
        main_only: row_block(turns, code).is_some_and(block_is_main_only),
        long: prose_words >= long_words,
        has_tests,
        has_ffi,
    }
}

/// Batch-shape budget. A batch of 5 or more rows may spend at most
/// `floor(share * n)` on each template feature (at least one row may
/// spend a feature when the share is positive); a single-row batch is
/// not share-checked. Fragment user turns get no minimum allowance:
/// `floor(share * n)` is the whole budget, so a short batch cannot land
/// one at all.
pub struct BatchBudget {
    n: usize,
    share_checks: bool,
    so_left: usize,
    article_left: usize,
    single_left: usize,
    fragment_left: usize,
    main_only_left: usize,
}

impl BatchBudget {
    pub fn new(n: usize, rules: &Rules) -> Self {
        let cap = |share: f64| -> usize {
            if share <= 0.0 {
                0
            } else {
                ((share * n as f64).floor() as usize).max(1)
            }
        };
        BatchBudget {
            n,
            share_checks: n >= 5,
            so_left: cap(rules.batch_max_so_share),
            article_left: cap(rules.batch_max_article_opener_share),
            single_left: cap(rules.batch_max_single_sentence_share),
            fragment_left: ((rules.batch_max_fragment_user_share * n as f64).floor() as usize),
            main_only_left: cap(rules.batch_max_main_only_share),
        }
    }

    pub fn rows(&self) -> usize {
        self.n
    }

    /// Check whether a row fits under the quota without consuming any budget.
    pub fn can_admit(&self, shape: &RowShape) -> Result<(), &'static str> {
        if shape.fragment_user && self.fragment_left == 0 {
            return Err("user_turn_fragment");
        }
        if self.share_checks {
            if shape.so && self.so_left == 0 {
                return Err("so_connective");
            }
            if shape.article_opener && self.article_left == 0 {
                return Err("article_opener");
            }
            if shape.sentences <= 1 && self.single_left == 0 {
                return Err("single_sentence");
            }
            if shape.main_only && self.main_only_left == 0 {
                return Err("main_only_block");
            }
        }
        Ok(())
    }

    /// Admit a row under the quota, or name the feature that is spent.
    /// Nothing is consumed when the row is refused.
    pub fn admit(&mut self, shape: &RowShape) -> Result<(), &'static str> {
        self.can_admit(shape)?;
        if shape.fragment_user {
            self.fragment_left -= 1;
        }
        if self.share_checks {
            if shape.so {
                self.so_left -= 1;
            }
            if shape.article_opener {
                self.article_left -= 1;
            }
            if shape.sentences <= 1 {
                self.single_left -= 1;
            }
            if shape.main_only {
                self.main_only_left -= 1;
            }
        }
        Ok(())
    }
}

/// Batch-level minimum for examples with tests: returns the refusal
/// message when a batch of 5 or more rows carries too few rows whose
/// Rust block declares a `#[test]`. A zero share keeps the floor off.
pub fn min_test_shortfall(n: usize, test_count: usize, rules: &Rules) -> Option<String> {
    if n < 5 || rules.batch_min_test_share <= 0.0 {
        return None;
    }
    let need = (rules.batch_min_test_share * n as f64).ceil() as usize;
    if test_count >= need {
        return None;
    }
    Some(format!(
        "refusing batch: {test_count} of {n} rows carry a #[test] in the example (need at least {need}, {:.0}% of the batch)",
        rules.batch_min_test_share * 100.0
    ))
}

/// Batch-level minimum for long replies: returns the refusal message
/// when a batch of 5 or more rows carries too few replies of at least
/// `batch_long_reply_words` prose words.
pub fn min_long_shortfall(n: usize, long_count: usize, rules: &Rules) -> Option<String> {
    if n < 5 || rules.batch_min_long_reply_share <= 0.0 {
        return None;
    }
    let need = (rules.batch_min_long_reply_share * n as f64).ceil() as usize;
    if long_count >= need {
        return None;
    }
    Some(format!(
        "refusing batch: {long_count} of {n} replies reach {} prose words (need at least {need}, {:.0}% of the batch)",
        rules.batch_long_reply_words,
        rules.batch_min_long_reply_share * 100.0
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turns(user: &str, assistant: &str) -> Vec<(String, String)> {
        vec![
            ("user".to_string(), user.to_string()),
            ("assistant".to_string(), assistant.to_string()),
        ]
    }

    #[test]
    fn skeleton_collapses_content_words_and_keeps_the_frame() {
        let a = reply_skeleton("the cache is a copy of the file, so the read is fast.");
        let b = reply_skeleton("the mutex is a copy of the state, so the write is safe.");
        assert_eq!(a, b);
        assert_eq!(
            a,
            vec![
                "the", "_", "is", "a", "_", "of", "the", "_", ",", "so", "the", "_", "is", "_", "."
            ]
        );
        let other = reply_skeleton("read the file first, then check the cache.");
        assert_ne!(a, other);
    }

    #[test]
    fn skeleton_ignores_fenced_code() {
        let text =
            "spawn a thread and join it.\n```rust\nfn main() {\n    println!(\"x\");\n}\n```";
        assert_eq!(
            reply_skeleton(text),
            vec!["_", "a", "_", "and", "_", "it", "."]
        );
        assert_eq!(reply_words(text), 6);
    }

    #[test]
    fn sentences_and_connectives_are_counted_on_prose_only() {
        assert_eq!(sentence_count("one line. two lines."), 2);
        assert_eq!(sentence_count("no stop here"), 1);
        assert_eq!(
            sentence_count("prose.\n```rust\nfn main() {}\n```\nsecond one."),
            2
        );
        assert!(has_so_connective(
            "the value is moved, so the caller loses it."
        ));
        assert!(!has_so_connective(
            "the value is moved; the caller loses it."
        ));
        assert!(starts_with_article("The loop ends at the sentinel."));
        assert!(!starts_with_article("Check the loop end."));
    }

    #[test]
    fn fragment_user_turns_need_an_article_and_no_verb() {
        assert!(is_user_fragment("a pot that boils over on a high flame."));
        assert!(is_user_fragment("a list for a long drive."));
        assert!(!is_user_fragment("the deploy is broken."));
        assert!(!is_user_fragment("a way to run one test only?"));
        assert!(!is_user_fragment("show me a loop"));
    }

    #[test]
    fn block_skeleton_collapses_identifiers_and_keeps_shape() {
        let a = block_skeleton(
            "fn main() {\n    let total = 1 + 2;\n    println!(\"{}\", total);\n}\n",
        );
        let b = block_skeleton(
            "fn main() {\n    let count = 7 + 9;\n    println!(\"{}\", count);\n}\n",
        );
        assert_eq!(a, b);
        assert!(a.contains(&"fn".to_string()));
        assert!(a.contains(&"println".to_string()));
    }

    #[test]
    fn main_only_detects_the_one_call_shape() {
        assert!(block_is_main_only(
            "fn main() {\n    println!(\"hi\");\n}\n"
        ));
        assert!(!block_is_main_only(
            "fn helper() -> u8 {\n    1\n}\nfn main() {\n    println!(\"{}\", helper());\n}\n"
        ));
        assert!(!block_is_main_only(
            "struct S;\nfn main() {\n    println!(\"hi\");\n}\n"
        ));
        assert!(!block_is_main_only("pub fn answer() -> u32 {\n    42\n}\n"));
    }

    #[test]
    fn batch_budget_caps_template_features() {
        let rules = Rules::default();
        // 10 rows: so budget floor(2.5) = 2, single-sentence budget 6.
        let mut budget = BatchBudget::new(10, &rules);
        let so = RowShape {
            sentences: 2,
            so: true,
            ..RowShape::default()
        };
        assert!(budget.admit(&so).is_ok());
        assert!(budget.admit(&so).is_ok());
        assert_eq!(budget.admit(&so), Err("so_connective"));
        let fragment = RowShape {
            sentences: 2,
            fragment_user: true,
            ..RowShape::default()
        };
        assert!(budget.admit(&fragment).is_ok());
        assert_eq!(budget.admit(&fragment), Err("user_turn_fragment"));
    }

    #[test]
    fn batch_budget_leaves_small_batches_alone_except_fragments() {
        let rules = Rules::default();
        let mut budget = BatchBudget::new(3, &rules);
        let single = RowShape {
            sentences: 1,
            so: true,
            article_opener: true,
            ..RowShape::default()
        };
        assert!(budget.admit(&single).is_ok());
        let fragment = RowShape {
            sentences: 2,
            fragment_user: true,
            ..RowShape::default()
        };
        assert_eq!(budget.admit(&fragment), Err("user_turn_fragment"));
    }

    #[test]
    fn long_reply_floor_only_applies_to_real_batches() {
        let rules = Rules::default();
        assert!(min_long_shortfall(4, 0, &rules).is_none());
        let rules = Rules {
            batch_min_long_reply_share: 0.15,
            batch_long_reply_words: 45,
            ..Rules::default()
        };
        assert!(min_long_shortfall(4, 0, &rules).is_none());
        assert!(min_long_shortfall(5, 0, &rules).is_some());
        assert!(min_long_shortfall(5, 1, &rules).is_none());
        assert!(min_long_shortfall(10, 1, &rules).is_some());
        assert!(min_long_shortfall(10, 2, &rules).is_none());
    }

    #[test]
    fn row_shape_reads_the_last_assistant_turn() {
        let t = turns(
            "why does the build fail?",
            "the import is missing. add it at the top of main.rs, so the build can find it.",
        );
        let shape = row_shape(&t, None, 45);
        assert_eq!(shape.sentences, 2);
        assert!(shape.so);
        assert!(shape.article_opener);
        assert!(!shape.fragment_user);
        assert!(!shape.long);
    }

    #[test]
    fn row_shape_sees_tests_and_ffi_in_every_block() {
        let t = turns(
            "how do I check the widget id lookup?",
            "look up the id in the map and return the borrowed label for that widget id.\n```rust\npub fn label(id: u32) -> String {\n    format!(\"w{id}\")\n}\n```\n```rust\n#[test]\nfn checks_label() {\n    assert_eq!(label(2), \"w2\");\n}\n```",
        );
        let shape = row_shape(&t, None, 45);
        assert!(shape.has_tests, "{shape:?}");
        assert!(!shape.has_ffi);
        assert_eq!(row_all_blocks(&t, None).len(), 2);
        let ffi = turns(
            "does the platform call need unsafe?",
            "keep the platform call behind one module and state the invariant in a safety comment.\n```rust\n// SAFETY: abs accepts every i32.\nunsafe extern \"C\" { fn abs(x: i32) -> i32; }\n```",
        );
        let shape = row_shape(&ffi, None, 45);
        assert!(shape.has_ffi, "{shape:?}");
        assert!(!shape.has_tests);
    }

    #[test]
    fn test_floor_only_applies_to_real_batches() {
        let rules = Rules::default();
        assert!(min_test_shortfall(10, 0, &rules).is_none());
        let rules = Rules {
            batch_min_test_share: 0.20,
            ..Rules::default()
        };
        assert!(min_test_shortfall(4, 0, &rules).is_none());
        assert!(min_test_shortfall(5, 0, &rules).is_some());
        assert!(min_test_shortfall(5, 1, &rules).is_none());
        assert!(min_test_shortfall(10, 1, &rules).is_some());
        assert!(min_test_shortfall(10, 2, &rules).is_none());
    }
}
