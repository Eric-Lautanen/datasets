//! Row shape, style law, and the quality finders.
//!
//! Hard errors reject a row (structure, encoding, caps, category contract).
//! Warnings are finders, never verdicts: the synth2 CURATOR law says every
//! instrument over-fires and a human hand-reads the hits. The pipeline
//! therefore reports warnings; `--strict` is the operator's choice to
//! promote them.

use crate::categories::{is_token, Category, Rules};
use crate::json::Value;
use std::borrow::Cow;
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq)]
pub struct Issue {
    pub code: String,
    pub detail: String,
}

impl Issue {
    pub fn new(code: &str, detail: String) -> Self {
        Issue {
            code: code.to_string(),
            detail,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub id: String,
    pub category: String,
    pub intent: String,
    pub difficulty: String,
    pub batch: Option<String>,
    pub system: Option<String>,
    pub thinking: Option<String>,
    pub code: Option<String>,
    pub code_check: Option<String>,
    pub turns: Vec<(String, String)>,
}

/// Loose input row for `pipeline add` (id/category/batch are derived).
#[derive(Debug, Clone, PartialEq)]
pub struct InputRow {
    pub intent: String,
    pub difficulty: String,
    pub system: Option<String>,
    pub thinking: Option<String>,
    pub code: Option<String>,
    pub code_check: Option<String>,
    pub turns: Vec<(String, String)>,
}

const ROW_KEYS: &[&str] = &[
    "id",
    "category",
    "intent",
    "difficulty",
    "turns",
    "batch",
    "system",
    "thinking",
    "code",
    "code_check",
];
const TURN_KEYS: &[&str] = &["role", "text"];
const MARKERS: &[&str] = &["<|im_start|>", "<|im_end|>", "<|", "|>", "[TICK", "OBS: {"];
const QUESTION_STARTERS: &[&str] = &[
    "what", "why", "how", "when", "where", "who", "which", "whose", "do", "does", "did", "can",
    "could", "will", "would", "should", "is", "are", "was", "were", "have", "has",
];
/// Function words that carry no subject. This one list is shared by
/// validate's zero-overlap finder and check-voice's echo rule (via
/// `content_words`), so the two gates cannot disagree on what counts
/// as a word. A `match` lets the compiler pick on length and first
/// bytes instead of walking a 66-entry slice for every word.
fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "and"
            | "for"
            | "you"
            | "your"
            | "that"
            | "this"
            | "these"
            | "those"
            | "with"
            | "from"
            | "are"
            | "was"
            | "were"
            | "have"
            | "has"
            | "had"
            | "not"
            | "but"
            | "can"
            | "will"
            | "would"
            | "could"
            | "should"
            | "its"
            | "our"
            | "their"
            | "then"
            | "than"
            | "when"
            | "what"
            | "which"
            | "who"
            | "whom"
            | "why"
            | "how"
            | "does"
            | "did"
            | "doing"
            | "done"
            | "get"
            | "got"
            | "let"
            | "may"
            | "might"
            | "must"
            | "out"
            | "onto"
            | "into"
            | "over"
            | "under"
            | "about"
            | "after"
            | "before"
            | "while"
            | "still"
            | "only"
            | "very"
            | "just"
            | "here"
            | "there"
            | "where"
            | "also"
    )
}
const KNOWN_DIFFICULTIES: &[&str] = &["easy", "medium", "hard"];

/// Same result as `text.split_whitespace().count()`. Printable ASCII
/// chunks are handled eight bytes at a time: spaces and word starts are
/// computed as bit masks, and only a chunk with a tab, newline, control
/// byte or non-ASCII byte falls back to the scalar loop (which decodes
/// Unicode whitespace one character at a time).
pub fn word_count(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut count = 0usize;
    let mut in_word = false;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let chunk: &[u8; 8] = match bytes[i..i + 8].try_into() {
            Ok(c) => c,
            Err(_) => break,
        };
        let clean = chunk.iter().all(|&b| (0x20..0x7f).contains(&b));
        if clean {
            let word = u64::from_le_bytes(*chunk);
            // Byte == 0x20 (space) test. Every byte is below 0x80, so
            // the add cannot carry into the next byte and the mask is
            // exact per byte: high bit set means the byte is a space.
            let x = word ^ 0x2020_2020_2020_2020;
            let spaces = !(((x & 0x7f7f_7f7f_7f7f_7f7f).wrapping_add(0x7f7f_7f7f_7f7f_7f7f)) | x)
                & 0x8080_8080_8080_8080;
            let ns = !spaces & 0x8080_8080_8080_8080;
            let prev = if in_word { 0x80u64 } else { 0 };
            let starts = ns & !((ns << 8) | prev);
            count += starts.count_ones() as usize;
            in_word = (ns >> 63) != 0;
            i += 8;
            continue;
        }
        let b = bytes[i];
        if b < 0x80 {
            if b.is_ascii_whitespace() {
                in_word = false;
            } else if !in_word {
                in_word = true;
                count += 1;
            }
            i += 1;
        } else {
            let ch = text[i..].chars().next().expect("char boundary");
            if ch.is_whitespace() {
                in_word = false;
            } else if !in_word {
                in_word = true;
                count += 1;
            }
            i += ch.len_utf8();
        }
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            if b.is_ascii_whitespace() {
                in_word = false;
            } else if !in_word {
                in_word = true;
                count += 1;
            }
            i += 1;
        } else {
            let ch = text[i..].chars().next().expect("char boundary");
            if ch.is_whitespace() {
                in_word = false;
            } else if !in_word {
                in_word = true;
                count += 1;
            }
            i += ch.len_utf8();
        }
    }
    count
}

/// Text with fenced code blocks removed. Word bands in agents.md cover
/// prose only: a fenced block is not prose.
pub fn prose_text(text: &str) -> String {
    // Line-based like the extractor: only a line that is exactly ```
    // closes a block, so doc-comment example fences inside a block
    // stay code and never leak into the prose word count.
    let mut out = String::with_capacity(text.len());
    let mut inside = false;
    for line in text.lines() {
        let t = line.trim();
        if !inside && t.starts_with("```") {
            inside = true;
            continue;
        }
        if inside && t == "```" {
            inside = false;
            continue;
        }
        if !inside {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Lines of `text` outside fenced code blocks, in order: a fence opens
/// on a line starting with ``` and closes only on a line that is exactly
/// ```. The allocation-free counterpart of `prose_text` (same rules, one
/// iterator pass, no joined copy of the prose).
fn prose_lines(text: &str) -> impl Iterator<Item = &str> {
    let mut inside = false;
    text.lines().filter(move |line| {
        let t = line.trim();
        if inside {
            if t == "```" {
                inside = false;
            }
            return false;
        }
        if t.starts_with("```") {
            inside = true;
            return false;
        }
        true
    })
}

pub fn word_count_prose(text: &str) -> usize {
    prose_lines(text).map(word_count).sum()
}

/// True when a prose line has a spaced dash outside inline code.
fn has_spaced_dash_prose(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut in_code = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            in_code = !in_code;
            i += 1;
            continue;
        }
        if !in_code && i + 2 < bytes.len() && &bytes[i..i + 3] == b" - " {
            return true;
        }
        i += 1;
    }
    false
}

pub fn has_rust_fence(text: &str) -> bool {
    text.contains("```rust") || text.contains("```rs")
}

/// Byte ranges covered by fenced blocks (``` .. ```), opening fence to
/// closing fence inclusive; an unterminated fence runs to end of text.
fn fence_spans(text: &str) -> Vec<(usize, usize)> {
    // Line-based for the same reason as prose_text: nested doc-comment
    // fences (`/// ``` `) must not close a span early.
    let mut spans = Vec::new();
    let mut open: Option<usize> = None;
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        let t = line.trim();
        match open {
            None => {
                if t.starts_with("```") {
                    open = Some(offset);
                }
            }
            Some(s) => {
                if t == "```" {
                    spans.push((s, offset + line.len()));
                    open = None;
                }
            }
        }
        offset += line.len();
    }
    if let Some(s) = open {
        spans.push((s, text.len()));
    }
    spans
}

/// Contents of each fenced block (between opening and closing fences)
/// for spans already found by `fence_spans`.
fn fence_blocks<'a>(text: &'a str, spans: &[(usize, usize)]) -> Vec<&'a str> {
    let mut out = Vec::new();
    for (s, e) in spans {
        let span = &text[*s..*e];
        if let Some(nl) = span.find('\n') {
            let body = &span[nl + 1..];
            let body = body.strip_suffix("```").unwrap_or(body);
            out.push(body);
        }
    }
    out
}

/// Normalized text for duplicate detection: lowercase, digit runs to `#`,
/// whitespace collapsed. Mirrors the synth2 sketch.
pub fn sketch(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last_hash = false;
    let mut last_space = true; // trims leading space too
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            if b.is_ascii_digit() {
                if !last_hash {
                    out.push('#');
                    last_hash = true;
                }
                last_space = false;
            } else if matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
                if !last_space {
                    out.push(' ');
                    last_space = true;
                }
                last_hash = false;
            } else {
                out.push(b.to_ascii_lowercase() as char);
                last_hash = false;
                last_space = false;
            }
            i += 1;
        } else {
            let ch = text[i..].chars().next().expect("char boundary");
            if ch.is_whitespace() {
                if !last_space {
                    out.push(' ');
                    last_space = true;
                }
                last_hash = false;
            } else {
                out.push(ch);
                last_hash = false;
                last_space = false;
            }
            i += ch.len_utf8();
        }
    }
    let end = out.trim_end().len();
    out.truncate(end);
    out
}

/// Normalized sketch of a row's turns joined by single spaces, without
/// allocating the intermediate joined conversation string.
pub fn sketch_turns(turns: &[(String, String)]) -> String {
    let cap = turns.iter().map(|(_, t)| t.len() + 1).sum::<usize>();
    let mut out = String::with_capacity(cap);
    let mut last_hash = false;
    let mut last_space = true;
    for (i, (_, t)) in turns.iter().enumerate() {
        if i > 0 {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
            last_hash = false;
        }
        let bytes = t.as_bytes();
        let mut idx = 0usize;
        while idx < bytes.len() {
            let b = bytes[idx];
            if b < 0x80 {
                if b.is_ascii_digit() {
                    if !last_hash {
                        out.push('#');
                        last_hash = true;
                    }
                    last_space = false;
                } else if matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
                    if !last_space {
                        out.push(' ');
                        last_space = true;
                    }
                    last_hash = false;
                } else {
                    out.push(b.to_ascii_lowercase() as char);
                    last_hash = false;
                    last_space = false;
                }
                idx += 1;
            } else {
                let ch = t[idx..].chars().next().expect("char boundary");
                if ch.is_whitespace() {
                    if !last_space {
                        out.push(' ');
                        last_space = true;
                    }
                    last_hash = false;
                } else {
                    out.push(ch);
                    last_hash = false;
                    last_space = false;
                }
                idx += ch.len_utf8();
            }
        }
    }
    let end = out.trim_end().len();
    out.truncate(end);
    out
}

/// N-word shingles of the sketch (N from categories.json rules, 3 in
/// the current contract); short texts shingle by word.
pub fn shingles(text: &str, size: usize) -> BTreeSet<String> {
    shingles_of_sketch(&sketch(text), size)
}

/// Shingles of an already-normalized sketch. Callers that need both the
/// sketch and its shingles (the corpus checks) normalize each row once
/// and pass the same string to both.
pub fn shingles_of_sketch(sk: &str, size: usize) -> BTreeSet<String> {
    let size = size.max(1);
    let words: Vec<&str> = sk.split(' ').filter(|w| !w.is_empty()).collect();
    if words.len() <= size {
        return words.iter().map(|w| w.to_string()).collect();
    }
    words.windows(size).map(|w| w.join(" ")).collect()
}

pub fn jaccard_similarity(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    inter / union
}

fn normalize_word_cow(raw: &str) -> Cow<'_, str> {
    let trimmed = raw.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\'');
    if trimmed.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Owned(trimmed.to_ascii_lowercase())
    } else {
        Cow::Borrowed(trimmed)
    }
}

/// Number of chars without decoding: every byte that is not a UTF-8
/// continuation byte starts one char.
fn char_count(text: &str) -> usize {
    text.as_bytes()
        .iter()
        .filter(|&&b| (b & 0xc0) != 0x80)
        .count()
}

/// Word forms count as the same word: `retries` and `retry` echo
/// each other. Shared with check-voice so validate and check-voice
/// judge echo identically. Exactly one suffix is stripped
/// (`strip_suffix`, never repeated trimming), so `needed` keeps
/// `need` and `classes` keeps `class`, matching their base forms.
#[cfg(test)]
pub fn stem_word(word: &str) -> String {
    stem_cow(word).into_owned()
}

fn stem_cow(word: &str) -> Cow<'_, str> {
    let stemmed = stem_once(word);
    // One trailing e is silent in most verb and noun forms:
    // create/created, move/moved, cache/caches all meet once the
    // e is dropped from both sides.
    if stemmed.len() > 3 && stemmed.ends_with('e') {
        return match stemmed {
            Cow::Borrowed(s) => Cow::Borrowed(&s[..s.len() - 1]),
            Cow::Owned(s) => Cow::Owned(s[..s.len() - 1].to_string()),
        };
    }
    stemmed
}

/// Same rules as `stem_word`, but borrows the input when no rule
/// applies and borrows a slice of it when a suffix is cut. The echo
/// scan runs over every word of every exchange, so most words need no
/// allocation at all.
fn stem_once(word: &str) -> Cow<'_, str> {
    if word.len() > 4 {
        if let Some(base) = word.strip_suffix("ies") {
            return Cow::Owned(format!("{base}y"));
        }
    }
    // Common verb forms whose stem needs the final e restored.
    if matches!(word, "used" | "using" | "uses") {
        return Cow::Borrowed("use");
    }
    for suffix in ["ingly", "edly", "ing", "ed"] {
        if word.len() > suffix.len() + 2 {
            if let Some(mut cut) = word.strip_suffix(suffix) {
                // Words in -eed keep their stem (speed, proceed);
                // stripping -ed there cuts into the root. A stem
                // with no vowel is not an -ing form (string, spring).
                if suffix == "ed" && word.ends_with("eed") {
                    continue;
                }
                if !cut
                    .bytes()
                    .any(|b| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u'))
                {
                    continue;
                }
                let bytes = cut.as_bytes();
                if cut.len() > 3
                    && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
                    && !matches!(bytes[bytes.len() - 1], b'e' | b's' | b'l' | b'u')
                {
                    cut = &cut[..cut.len() - 1];
                }
                return Cow::Borrowed(cut);
            }
        }
    }
    if word.ends_with("sses")
        || word.ends_with("ches")
        || word.ends_with("shes")
        || word.ends_with("xes")
        || word.ends_with("zes")
    {
        if let Some(base) = word.strip_suffix("es") {
            return Cow::Borrowed(base);
        }
    }
    if word.len() > 5 && word.ends_with("ses") {
        if let Some(base) = word.strip_suffix("es") {
            return Cow::Borrowed(base);
        }
    }
    if word.len() > 3
        && word.ends_with('s')
        && !word.ends_with("ss")
        && !word.ends_with("us")
        && !word.ends_with("is")
    {
        return Cow::Borrowed(&word[..word.len() - 1]);
    }
    Cow::Borrowed(word)
}

/// One token's content word: 3-letter floor, lowercased, stopword
/// filter, stemmed. Shared by `content_words` and the lazy echo scan.
/// Borrows the token when it is already lowercase and unstemmed.
fn content_word_of(raw: &str) -> Option<Cow<'_, str>> {
    if raw.len() < 3 {
        return None;
    }
    if raw.bytes().any(|b| b.is_ascii_uppercase()) {
        let w = raw.to_ascii_lowercase();
        if is_stopword(&w) {
            return None;
        }
        // The lowered word is local, so its stem must own its bytes.
        return Some(Cow::Owned(stem_cow(&w).into_owned()));
    }
    if is_stopword(raw) {
        return None;
    }
    Some(stem_cow(raw))
}

/// Content words for the zero-overlap finder (lexical echo is the
/// learnable conditioning signal at small model sizes). Stemmed,
/// 3-letter floor, shared stopwords: the one implementation both
/// gates use.
#[cfg(test)]
pub fn content_words(text: &str) -> BTreeSet<String> {
    // Tokenize on every non-alphanumeric character so generic syntax
    // (Option<NonZeroU32>, Vec<u8>) yields its inner words, matching
    // how a reply echoes those names separately.
    prose_lines(text)
        .flat_map(|line| line.split(|c: char| !c.is_ascii_alphanumeric()))
        .filter_map(content_word_of)
        .map(Cow::into_owned)
        .collect()
}

/// One exchange echo check shared by validate, check-voice, and the
/// corpus zero-overlap rate: a reply that is itself a question is
/// exempt (it cannot echo a noun it has not been told yet); other
/// replies must share a stemmed content word with the user turn.
pub fn exchange_echo_gap(user: &str, reply: &str) -> bool {
    if reply.trim_end().ends_with('?') {
        return false;
    }
    let mut u: Vec<Cow<'_, str>> = prose_lines(user)
        .flat_map(|line| line.split(|c: char| !c.is_ascii_alphanumeric()))
        .filter_map(content_word_of)
        .collect();
    if u.is_empty() {
        return false;
    }
    // Sorted list + binary search: the user turn is a handful of words,
    // so this beats a tree with one node per word.
    u.sort_unstable();
    // Scan the reply lazily and stop at the first echoed word: the
    // reply's word set is never built.
    prose_lines(reply)
        .flat_map(|line| line.split(|c: char| !c.is_ascii_alphanumeric()))
        .filter_map(content_word_of)
        .all(|w| u.binary_search(&w).is_err())
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
}

fn contains_ignore_ascii_case(s: &str, needle: &str) -> bool {
    let hay = s.as_bytes();
    let needle = needle.as_bytes();
    if needle.is_empty() {
        return true;
    }
    hay.windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

/// True when a user turn asks for a definition: `what is ...`,
/// `what does ... mean ...`, or a bare `define ...` request.
fn is_define_question(user: &str) -> bool {
    let u = user.trim();
    starts_with_ignore_ascii_case(u, "what is")
        || starts_with_ignore_ascii_case(u, "define ")
        || (starts_with_ignore_ascii_case(u, "what does") && contains_ignore_ascii_case(u, " mean"))
}

/// Riddle-frame predicate (Fable's refinement): the copula must sit
/// at word index 2..=5, right after a short subject, and the word
/// before it must not be a question word. Copulas inside trailing
/// questions ("so what is the cap?") or deep in a sentence are not
/// the frame; "the cause is the empty field" (index 2) is.
fn is_frame_sentence(text: &str) -> bool {
    let first = text.split(['.', '?', '!']).next().unwrap_or(text);
    // Only word index 2..=6 and the length bounds 4..=14 matter, so the
    // first 15 words are enough (15 means "too long" and returns false).
    // Words are trimmed and compared without allocation or lowercasing.
    let mut words: [&str; 7] = [""; 7];
    let mut n = 0usize;
    for raw in first.split_whitespace() {
        if n > 14 {
            break;
        }
        if n < words.len() {
            words[n] = raw.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\'');
        }
        n += 1;
    }
    if !(4..=14).contains(&n) {
        return false;
    }
    for i in 2..=5usize {
        if i + 1 >= n {
            break;
        }
        if (words[i].eq_ignore_ascii_case("is") || words[i].eq_ignore_ascii_case("are"))
            && (words[i + 1].eq_ignore_ascii_case("a")
                || words[i + 1].eq_ignore_ascii_case("an")
                || words[i + 1].eq_ignore_ascii_case("the"))
            && !(words[i - 1].eq_ignore_ascii_case("what")
                || words[i - 1].eq_ignore_ascii_case("which")
                || words[i - 1].eq_ignore_ascii_case("who")
                || words[i - 1].eq_ignore_ascii_case("how"))
        {
            return true;
        }
    }
    false
}

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

/// Remove and return the first value under `key`, keeping the rest of
/// the pair list in order. `strict_row` consumes the parsed object, so
/// the row's strings move out of it instead of being cloned.
fn take_field(pairs: &mut Vec<(String, Value)>, key: &str) -> Option<Value> {
    let pos = pairs.iter().position(|(k, _)| k == key)?;
    Some(pairs.remove(pos).1)
}

fn take_string_field(
    pairs: &mut Vec<(String, Value)>,
    errors: &mut Vec<Issue>,
    key: &str,
) -> String {
    match take_field(pairs, key) {
        Some(Value::Str(s)) => s,
        _ => {
            errors.push(Issue::new("missing_key", format!("{key} must be a string")));
            String::new()
        }
    }
}

/// Parse a strict corpus row object into a Row (shape only; the law is
/// checked in `validate_row`). Consumes the parsed value and moves its
/// strings into the row; the caller does not need the value afterwards.
pub fn strict_row(v: Value) -> Result<Row, Vec<Issue>> {
    let mut errors = Vec::new();
    let mut pairs = match v {
        Value::Obj(o) => o,
        _ => {
            return Err(vec![Issue::new(
                "bad_shape",
                "row must be a JSON object".to_string(),
            )]);
        }
    };
    for (k, _) in &pairs {
        if !ROW_KEYS.contains(&k.as_str()) {
            errors.push(Issue::new("unknown_key", format!("unknown row key {k:?}")));
        }
    }
    let id = take_string_field(&mut pairs, &mut errors, "id");
    let category = take_string_field(&mut pairs, &mut errors, "category");
    let intent = take_string_field(&mut pairs, &mut errors, "intent");
    let difficulty = take_string_field(&mut pairs, &mut errors, "difficulty");
    let batch = match take_field(&mut pairs, "batch") {
        None => None,
        Some(Value::Str(s)) => Some(s),
        Some(_) => {
            errors.push(Issue::new(
                "bad_batch",
                "batch must be a string".to_string(),
            ));
            None
        }
    };
    let system = match take_field(&mut pairs, "system") {
        None => None,
        Some(Value::Str(s)) => Some(s),
        Some(_) => {
            errors.push(Issue::new(
                "bad_system",
                "system must be a string".to_string(),
            ));
            None
        }
    };
    let thinking = match take_field(&mut pairs, "thinking") {
        None => None,
        Some(Value::Str(s)) => Some(s),
        Some(_) => {
            errors.push(Issue::new(
                "bad_thinking",
                "thinking must be a string".to_string(),
            ));
            None
        }
    };
    let code = match take_field(&mut pairs, "code") {
        None => None,
        Some(Value::Str(s)) => Some(s),
        Some(_) => {
            errors.push(Issue::new("bad_code", "code must be a string".to_string()));
            None
        }
    };
    let code_check = match take_field(&mut pairs, "code_check") {
        None => None,
        Some(Value::Str(s)) => Some(s),
        Some(_) => {
            errors.push(Issue::new(
                "bad_code_check",
                "code_check must be a string".to_string(),
            ));
            None
        }
    };
    let turns = parse_turns_strict(take_field(&mut pairs, "turns"), &mut errors);
    if errors.is_empty() {
        Ok(Row {
            id,
            category,
            intent,
            difficulty,
            batch,
            system,
            thinking,
            code,
            code_check,
            turns,
        })
    } else {
        Err(errors)
    }
}

fn parse_turns_strict(val: Option<Value>, errors: &mut Vec<Issue>) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let items = match val {
        Some(Value::Arr(a)) => a,
        _ => {
            errors.push(Issue::new(
                "bad_turns",
                "turns must be an array".to_string(),
            ));
            return out;
        }
    };
    for (i, t) in items.into_iter().enumerate() {
        let mut tobj = match t {
            Value::Obj(o) => o,
            _ => {
                errors.push(Issue::new(
                    "bad_turns",
                    format!("turn {i} must be an object"),
                ));
                continue;
            }
        };
        for (k, _) in &tobj {
            if !TURN_KEYS.contains(&k.as_str()) {
                errors.push(Issue::new(
                    "unknown_key",
                    format!("turn {i}: unknown key {k:?}"),
                ));
            }
        }
        let role = take_field(&mut tobj, "role").and_then(|v| match v {
            Value::Str(s) => Some(s),
            _ => None,
        });
        let text = take_field(&mut tobj, "text").and_then(|v| match v {
            Value::Str(s) => Some(s),
            _ => None,
        });
        match (role, text) {
            (Some(r), Some(x)) => out.push((r, x)),
            _ => errors.push(Issue::new(
                "bad_turns",
                format!("turn {i}: role and text must be strings"),
            )),
        }
    }
    out
}

/// Parse a loose add-input row: `turns` as objects or [role, text] pairs,
/// plus required intent and difficulty. Extra keys other than a matching
/// category/id/batch echo are rejected so authors notice typos.
pub fn loose_row(v: &Value, want_category: &str) -> Result<InputRow, Vec<Issue>> {
    let mut errors = Vec::new();
    let bad =
        |code: &str, detail: String, errors: &mut Vec<Issue>| errors.push(Issue::new(code, detail));
    if v.as_obj().is_none() {
        return Err(vec![Issue::new(
            "bad_shape",
            "row must be a JSON object".into(),
        )]);
    }
    for (k, _) in v.as_obj().expect("object checked").iter() {
        if !ROW_KEYS.contains(&k.as_str()) {
            bad("unknown_key", format!("unknown row key {k:?}"), &mut errors);
        }
    }
    if let Some(c) = v.get("category").and_then(Value::as_str) {
        if c != want_category {
            bad(
                "bad_category",
                format!("row category {c:?} != target {want_category:?}"),
                &mut errors,
            );
        }
    }
    let intent = match v.get("intent").and_then(Value::as_str) {
        Some(s) => s.to_string(),
        None => {
            bad(
                "missing_key",
                "intent must be a string (author sets it)".into(),
                &mut errors,
            );
            String::new()
        }
    };
    let difficulty = match v.get("difficulty").and_then(Value::as_str) {
        Some(s) => s.to_string(),
        None => {
            bad(
                "missing_key",
                "difficulty must be a string (author sets it)".into(),
                &mut errors,
            );
            String::new()
        }
    };
    // Turns: strict objects, or [role, text] pairs.
    let mut turns: Vec<(String, String)> = Vec::new();
    match v.get("turns").and_then(Value::as_arr) {
        Some(arr) => {
            for (i, t) in arr.iter().enumerate() {
                if t.as_obj().is_some() {
                    match (str_field(t, "role"), str_field(t, "text")) {
                        (Some(r), Some(x)) => turns.push((r.to_string(), x.to_string())),
                        _ => bad(
                            "bad_turns",
                            format!("turn {i}: role/text must be strings"),
                            &mut errors,
                        ),
                    }
                } else if let Some(pair) = t.as_arr() {
                    if pair.len() == 2 {
                        if let (Some(r), Some(x)) = (pair[0].as_str(), pair[1].as_str()) {
                            turns.push((r.to_string(), x.to_string()));
                        } else {
                            bad(
                                "bad_turns",
                                format!("turn {i}: pair must be two strings"),
                                &mut errors,
                            );
                        }
                    } else {
                        bad(
                            "bad_turns",
                            format!("turn {i}: pair must have 2 items"),
                            &mut errors,
                        );
                    }
                } else {
                    bad(
                        "bad_turns",
                        format!("turn {i}: must be an object or [role, text]"),
                        &mut errors,
                    );
                }
            }
        }
        None => bad("bad_turns", "turns must be an array".into(), &mut errors),
    }
    let system = match v.get("system") {
        None => None,
        Some(Value::Str(s)) => Some(s.clone()),
        Some(_) => {
            bad("bad_system", "system must be a string".into(), &mut errors);
            None
        }
    };
    let thinking = match v.get("thinking") {
        None => None,
        Some(Value::Str(s)) => Some(s.clone()),
        Some(_) => {
            bad(
                "bad_thinking",
                "thinking must be a string".into(),
                &mut errors,
            );
            None
        }
    };
    let code = match v.get("code") {
        None => None,
        Some(Value::Str(s)) => Some(s.clone()),
        Some(_) => {
            bad("bad_code", "code must be a string".into(), &mut errors);
            None
        }
    };
    let code_check = match v.get("code_check") {
        None => None,
        Some(Value::Str(s)) => Some(s.clone()),
        Some(_) => {
            bad(
                "bad_code_check",
                "code_check must be a string".into(),
                &mut errors,
            );
            None
        }
    };
    if errors.is_empty() {
        Ok(InputRow {
            intent,
            difficulty,
            system,
            thinking,
            code,
            code_check,
            turns,
        })
    } else {
        Err(errors)
    }
}

fn valid_id(id: &str, category: &str, id_prefix: &str) -> bool {
    id.strip_prefix(id_prefix)
        .and_then(|s| s.strip_prefix('_'))
        .and_then(|s| s.strip_prefix(category))
        .and_then(|s| s.strip_prefix('_'))
        .is_some_and(|rest| rest.len() == 6 && rest.bytes().all(|b| b.is_ascii_digit()))
}

/// Per-row metrics computed during `validate_row_with_metrics` so
/// corpus-wide finders reuse them instead of re-scanning every row.
#[derive(Debug, Clone, Copy, Default)]
pub struct RowMetrics {
    pub assistant_words: usize,
    pub assistant_turns: usize,
    pub zero_overlap: bool,
}

/// The row law. Returns (errors, warnings).
pub fn validate_row(
    row: &Row,
    expected_category: Option<&str>,
    cat_def: Option<&Category>,
    rules: &Rules,
) -> (Vec<Issue>, Vec<Issue>) {
    let (errors, warnings, _metrics) =
        validate_row_with_metrics(row, expected_category, cat_def, rules);
    (errors, warnings)
}

/// The row law plus reusable metrics for corpus-wide finders.
pub fn validate_row_with_metrics(
    row: &Row,
    expected_category: Option<&str>,
    cat_def: Option<&Category>,
    rules: &Rules,
) -> (Vec<Issue>, Vec<Issue>, RowMetrics) {
    let mut errors: Vec<Issue> = Vec::new();
    let mut warnings: Vec<Issue> = Vec::new();
    let mut metrics = RowMetrics::default();
    let err =
        |code: &str, detail: String, errors: &mut Vec<Issue>| errors.push(Issue::new(code, detail));

    if let Some(want) = expected_category {
        if row.category != want {
            err(
                "bad_category",
                format!("category {:?} != file category {:?}", row.category, want),
                &mut errors,
            );
        }
    }
    if !is_token(&row.category) {
        err(
            "bad_category",
            format!("category {:?} is not a slug", row.category),
            &mut errors,
        );
    }
    if !valid_id(&row.id, &row.category, &rules.id_prefix) {
        err(
            "bad_id",
            format!(
                "id {:?} must be {}_{}_NNNNNN",
                row.id, rules.id_prefix, row.category
            ),
            &mut errors,
        );
    }
    if !is_token(&row.intent) {
        err(
            "bad_intent",
            format!("intent {:?} is not a token", row.intent),
            &mut errors,
        );
    }
    if let Some(def) = cat_def {
        if !def.intents.iter().any(|i| i == &row.intent) {
            err(
                "bad_intent",
                format!(
                    "intent {:?} not allowed for {} (allowed: {})",
                    row.intent,
                    def.name,
                    def.intents.join(", ")
                ),
                &mut errors,
            );
        }
    }
    if !KNOWN_DIFFICULTIES.contains(&row.difficulty.as_str()) {
        err(
            "bad_difficulty",
            format!(
                "difficulty {:?} must be easy, medium or hard",
                row.difficulty
            ),
            &mut errors,
        );
    }
    if let Some(b) = &row.batch {
        let ok = !b.is_empty()
            && b.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
        if !ok {
            err(
                "bad_batch",
                format!("batch {:?} has bad characters", b),
                &mut errors,
            );
        }
    }

    // Optional system field: shared context before the turns. Rejected
    // unless categories.json row_schema enables it, and limited to the
    // declared system prompt categories when a list is configured. The
    // packer adds the fixed SYSTEM: marker and masks the whole system
    // prompt (context).
    if let Some(s) = &row.system {
        if !rules.system_enabled {
            err(
                "system_not_enabled",
                "system present but categories.json row_schema does not include system".to_string(),
                &mut errors,
            );
        } else {
            if !rules.system_allowed_categories.is_empty()
                && !rules
                    .system_allowed_categories
                    .iter()
                    .any(|category| category == &row.category)
            {
                err(
                    "system_wrong_category",
                    format!(
                        "system key belongs in a system prompt category, not {:?}",
                        row.category
                    ),
                    &mut errors,
                );
            }
            if s.trim().is_empty() || s != s.trim() {
                err(
                    "bad_system",
                    "system must be non-empty and trimmed".to_string(),
                    &mut errors,
                );
            }
            if s.chars()
                .any(|c| c.is_ascii_control() && c != '\n' && c != '\t')
            {
                err(
                    "control_char",
                    "system has a control character".to_string(),
                    &mut errors,
                );
            } else if !s.is_ascii() {
                err(
                    "non_ascii",
                    "system has non-ASCII (plain ASCII only)".to_string(),
                    &mut errors,
                );
            }
            let chars = s.chars().count();
            if chars as i64 > rules.max_system_chars {
                err(
                    "system_too_long",
                    format!("system is {chars} chars (cap {})", rules.max_system_chars),
                    &mut errors,
                );
            }
            for m in MARKERS {
                if s.contains(m) {
                    err(
                        "marker_string",
                        format!("system contains wire marker {m:?}"),
                        &mut errors,
                    );
                    break;
                }
            }
            if s.contains('#') {
                for pat in ["#[allow", "#![allow", "#[expect", "#![expect"] {
                    if s.contains(pat) {
                        err(
                            "allow_block",
                            format!("system contains {pat:?}; fix the prompt, never suppress"),
                            &mut errors,
                        );
                        break;
                    }
                }
            }
        }
    }

    if rules.system_enabled
        && row.system.is_none()
        && rules
            .system_allowed_categories
            .iter()
            .any(|category| category == &row.category)
    {
        err(
            "system_required",
            format!("category {:?} requires a system prompt", row.category),
            &mut errors,
        );
    }

    // Optional thinking field: short plain decision line before the
    // answer. Rejected unless categories.json row_schema enables it.
    if let Some(t) = &row.thinking {
        if !rules.thinking_enabled {
            err(
                "thinking_not_enabled",
                "thinking present but categories.json row_schema does not include thinking"
                    .to_string(),
                &mut errors,
            );
        } else {
            if t.trim().is_empty() || t != t.trim() {
                err(
                    "bad_thinking",
                    "thinking must be non-empty and trimmed".to_string(),
                    &mut errors,
                );
            }
            if t.chars().any(|c| (c as u32) < 0x20) {
                err(
                    "control_char",
                    "thinking has a control character".to_string(),
                    &mut errors,
                );
            } else if t.chars().any(|c| (c as u32) > 0x7E) {
                err(
                    "non_ascii",
                    "thinking has non-ASCII (plain ASCII only)".to_string(),
                    &mut errors,
                );
            }
            if t.contains("```") {
                err(
                    "bad_thinking",
                    "thinking must not contain a fenced block".to_string(),
                    &mut errors,
                );
            }
            for m in MARKERS {
                if t.contains(m) {
                    err(
                        "marker_string",
                        format!("thinking contains wire marker {m:?}"),
                        &mut errors,
                    );
                    break;
                }
            }
            let words = word_count(t);
            if words as i64 > rules.thinking_max_words {
                err(
                    "thinking_too_long",
                    format!(
                        "thinking is {words} words (cap {})",
                        rules.thinking_max_words
                    ),
                    &mut errors,
                );
            } else if words < 8 {
                warnings.push(Issue::new(
                    "low_thinking_words",
                    format!("thinking is {words} words (band starts at 8)"),
                ));
            }
            if row.turns.iter().any(|(_, text)| text == t) {
                err(
                    "thinking_repeats_turn",
                    "thinking repeats a turn text verbatim".to_string(),
                    &mut errors,
                );
            }
        }
    }

    // Optional code field (rust domain): multiline code checked by
    // executing rustfmt+rustc in corpus.rs; here the text law applies.
    match (&row.code, rules.code_enabled) {
        (Some(_), false) => err(
            "code_not_enabled",
            "code present but categories.json does not enable the code field".to_string(),
            &mut errors,
        ),
        (None, true) => err(
            "code_required",
            "code field required in this dataset".to_string(),
            &mut errors,
        ),
        (Some(code), true) => {
            if code.trim().is_empty() {
                err(
                    "bad_code",
                    "code must be non-empty".to_string(),
                    &mut errors,
                );
            }
            let code_chars = char_count(code);
            if code_chars as i64 > rules.max_code_chars {
                err(
                    "code_too_long",
                    format!("code is {code_chars} chars (cap {})", rules.max_code_chars),
                    &mut errors,
                );
            }
            let bytes = code.as_bytes();
            let mut at = 0usize;
            while at < bytes.len() {
                let b = bytes[at];
                if (0x20..0x7f).contains(&b) || b == b'\n' || b == b'\t' {
                    at += 1;
                    continue;
                }
                if b < 0x20 {
                    err(
                        "control_char",
                        format!("code has control character U+{:04X}", b),
                        &mut errors,
                    );
                    break;
                }
                let ch = code[at..].chars().next().expect("char boundary");
                err(
                    "non_ascii",
                    format!("code has non-ASCII {ch:?} (plain ASCII only)"),
                    &mut errors,
                );
                break;
            }
            for pat in ["#[allow", "#![allow", "#[expect", "#![expect"] {
                if code.contains(pat) {
                    err(
                        "allow_block",
                        format!("code contains {pat:?}; fix the code, never suppress"),
                        &mut errors,
                    );
                    break;
                }
            }
            for line in code.lines() {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("use ") {
                    let end = rest
                        .bytes()
                        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                        .count();
                    let head = &rest[..end];
                    if rules
                        .code_forbidden_crates
                        .iter()
                        .any(|c| c.as_str() == head)
                    {
                        err(
                            "forbidden_crate",
                            format!("code imports forbidden crate {head:?}"),
                            &mut errors,
                        );
                    } else if rules.std_only && !matches!(head, "std" | "crate" | "self" | "super")
                    {
                        err(
                            "non_std_import",
                            format!("code imports {head:?}; std only in this dataset"),
                            &mut errors,
                        );
                    }
                }
                if t.starts_with("extern crate") {
                    err(
                        "non_std_import",
                        "code uses extern crate; std only in this dataset".to_string(),
                        &mut errors,
                    );
                }
            }
        }
        (None, false) => {}
    }
    match (&row.code_check, rules.code_check_enabled) {
        (Some(_), false) => err(
            "code_check_not_enabled",
            "code_check present but categories.json does not enable it".to_string(),
            &mut errors,
        ),
        (Some(cc), true) => {
            if !rules.code_check_values.iter().any(|v| v == cc) {
                err(
                    "bad_code_check",
                    format!(
                        "code_check {:?} must be one of {}",
                        cc,
                        rules.code_check_values.join(", ")
                    ),
                    &mut errors,
                );
            }
            if row.code.is_none() {
                err(
                    "bad_code_check",
                    "code_check present without a code field".to_string(),
                    &mut errors,
                );
            }
        }
        (None, true) => {
            if row.code.is_some() {
                err(
                    "bad_code_check",
                    "code present without code_check in this dataset".to_string(),
                    &mut errors,
                );
            }
        }
        (None, false) => {}
    }

    // Turn structure.
    let n = row.turns.len();
    if n < 2 {
        err(
            "bad_turns",
            format!("{n} turns (need at least 1 exchange)"),
            &mut errors,
        );
    }
    if n as i64 > rules.max_turns {
        err(
            "bad_turns",
            format!("{n} turns exceeds max_turns {}", rules.max_turns),
            &mut errors,
        );
    }
    if !n.is_multiple_of(2) {
        err(
            "bad_alternation",
            format!("odd turn count {n} cannot end on assistant"),
            &mut errors,
        );
    }
    // Datasets with fence_required (the rust domain) must carry a
    // fenced block in an assistant turn; prose-only rows fail.
    if rules.fence_required
        && !rules.code_enabled
        && !row
            .turns
            .iter()
            .filter(|(role, _)| role == "assistant")
            .any(|(_, t)| has_rust_fence(t))
    {
        err(
            "fence_required",
            "assistant turn has no fenced rust block (required in this dataset)".to_string(),
            &mut errors,
        );
    }

    for (i, (role, text)) in row.turns.iter().enumerate() {
        let want = if i % 2 == 0 { "user" } else { "assistant" };
        if role != want {
            err(
                "bad_alternation",
                format!("turn {i} is {role:?}, want {want:?}"),
                &mut errors,
            );
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            err("empty_turn", format!("turn {i} is empty"), &mut errors);
            continue;
        }
        if text != trimmed {
            err(
                "untrimmed_turn",
                format!("turn {i} has leading/trailing space"),
                &mut errors,
            );
        }
        // Newlines are allowed only inside a fenced block (rust_examples
        // code) or directly before one; other controls are errors. The
        // fence spans are computed once per turn, not per newline.
        let spans = if text.contains('\n') {
            fence_spans(text)
        } else {
            Vec::new()
        };
        // Printable ASCII passes without decoding; only a newline,
        // control byte or non-ASCII byte needs a closer look. Count
        // chars in the same pass so valid turns skip `char_count`.
        let bytes = text.as_bytes();
        let mut at = 0usize;
        let mut turn_chars = 0usize;
        let mut scan_broke = false;
        while at < bytes.len() {
            let b = bytes[at];
            if (0x20..0x7f).contains(&b) {
                at += 1;
                turn_chars += 1;
                continue;
            }
            if b == b'\n'
                && spans
                    .iter()
                    .any(|(s, e)| (at >= *s && at < *e) || at + 1 == *s)
            {
                at += 1;
                turn_chars += 1;
                continue;
            }
            if b < 0x20 {
                err(
                    "control_char",
                    format!("turn {i} has control character U+{:04X}", b),
                    &mut errors,
                );
                scan_broke = true;
                break;
            }
            let ch = text[at..].chars().next().expect("char boundary");
            err(
                "non_ascii",
                format!("turn {i} has non-ASCII {ch:?} (plain ASCII only)"),
                &mut errors,
            );
            scan_broke = true;
            break;
        }
        if scan_broke {
            turn_chars = char_count(text);
        }
        if turn_chars as i64 > rules.max_chars_per_turn {
            err(
                "turn_too_long",
                format!(
                    "turn {i} is {turn_chars} chars (cap {})",
                    rules.max_chars_per_turn
                ),
                &mut errors,
            );
        }
        // Every marker below holds one of these bytes, so a plain turn
        // without them skips all six substring searches.
        if text.bytes().any(|b| matches!(b, b'<' | b'|' | b'[' | b'O')) {
            for m in MARKERS {
                if text.contains(m) {
                    err(
                        "marker_string",
                        format!("turn {i} contains wire marker {m:?}"),
                        &mut errors,
                    );
                    break;
                }
            }
        }
        // No allow blocks anywhere (operator standing order): lint
        // suppression attributes in dataset code are hard errors. All
        // four patterns hold '#', so skip them when it is absent.
        if text.contains('#') {
            for pat in ["#[allow", "#![allow", "#[expect", "#![expect"] {
                if text.contains(pat) {
                    err(
                        "allow_block",
                        format!("turn {i} contains {pat:?}; fix the code, never suppress"),
                        &mut errors,
                    );
                    break;
                }
            }
        }
        // Std-only datasets: imports inside fences must be std or the
        // block's own modules; extern crate is banned outright. The
        // fence spans already found above are reused.
        if rules.std_only {
            for block in fence_blocks(text, &spans) {
                for line in block.lines() {
                    let t = line.trim();
                    if let Some(rest) = t.strip_prefix("use ") {
                        let end = rest
                            .bytes()
                            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                            .count();
                        let head = &rest[..end];
                        if !matches!(head, "std" | "crate" | "self" | "super") {
                            err(
                                "non_std_import",
                                format!("turn {i} imports {head:?}; std only in this dataset"),
                                &mut errors,
                            );
                        }
                    }
                    if t.starts_with("extern crate") {
                        err(
                            "non_std_import",
                            format!("turn {i} uses extern crate; std only in this dataset"),
                            &mut errors,
                        );
                    }
                }
            }
        }
        // Word bands cover prose only; fenced code is not prose. One
        // pass over the prose lines gives both the word count and the
        // spaced-dash finder, with no joined copy of the prose. Inline
        // code is code too, so `a - b` between backticks never trips it.
        let mut words = 0usize;
        let mut spaced_dash = false;
        for line in prose_lines(text) {
            words += line.split_whitespace().count();
            if !spaced_dash && has_spaced_dash_prose(line) {
                spaced_dash = true;
            }
        }
        let in_rust = expected_category == Some("rust_examples")
            || cat_def.is_some_and(|d| d.name == "rust_examples");
        if has_rust_fence(text) && !in_rust && !rules.fence_required {
            err(
                "rust_fence_wrong_category",
                format!("turn {i} has a rust fence outside rust_examples (language-agnostic base)"),
                &mut errors,
            );
        }
        if role == "user" && words as i64 > rules.user_words_max {
            err(
                "user_too_long",
                format!("turn {i} is {words} words (cap {})", rules.user_words_max),
                &mut errors,
            );
        }
        if role == "assistant" {
            if i % 2 == 1 {
                metrics.assistant_words += words;
                metrics.assistant_turns += 1;
            }
            if words as i64 > rules.assistant_words_max {
                err(
                    "reply_too_long",
                    format!(
                        "turn {i} is {words} words (cap {})",
                        rules.assistant_words_max
                    ),
                    &mut errors,
                );
            } else if (words as i64) < rules.assistant_words_min {
                warnings.push(Issue::new(
                    "low_reply_words",
                    format!(
                        "turn {i} reply is {words} words (band starts at {})",
                        rules.assistant_words_min
                    ),
                ));
            }
            // Definition exemption: when the user asked what something
            // is, a copula definition ("a lint is a static check...")
            // is the plain statement the voice law wants, not a riddle
            // frame. Only for warning-level datasets; an explicit
            // ban_is_frame_default still refuses every frame.
            let define_exempt = !rules.ban_is_frame_default
                && i > 0
                && row.turns[i - 1].0 == "user"
                && is_define_question(&row.turns[i - 1].1);
            if is_frame_sentence(text) && !define_exempt {
                let detail = format!(
                    "turn {i} has an X is Y frame near the start: {}",
                    truncate(text, 80)
                );
                if rules.ban_is_frame_default {
                    err("is_frame", detail, &mut errors);
                } else {
                    warnings.push(Issue::new("is_frame", detail));
                }
            }
        }
        // Spaced-dash is a prose fault: judge the prose only, so
        // binary minus inside code fences (index - 1) never trips it.
        if spaced_dash {
            warnings.push(Issue::new(
                "spaced_dash",
                format!("turn {i} uses a spaced dash; use a comma or a full stop"),
            ));
        }
        // A turn that already carries a question mark somewhere is not
        // a missed-mark question: "What counts as old first? That decides
        // the filter." starts with a question word and ends with a full
        // stop, and is plain prose. Flag only a turn with no '?' at all.
        if text.ends_with('.') && !text.contains('?') {
            if let Some(first) = text.split_whitespace().next() {
                let w = normalize_word_cow(first);
                if QUESTION_STARTERS.contains(&w.as_ref()) {
                    warnings.push(Issue::new(
                        "question_mark",
                        format!("turn {i} reads like a question but ends with '.'"),
                    ));
                }
            }
        }
    }

    // Long multi-turn rows belong in multi_turn (reasoning rows run 2-3
    // exchanges per agents.md, so only 3+ exchanges outside multi_turn
    // warn, and it stays a finder).
    if row.turns.len() >= 6 && row.category != "multi_turn" {
        warnings.push(Issue::new(
            "multi_turn_row",
            format!("{} exchanges outside multi_turn", row.turns.len() / 2),
        ));
    }

    // Zero lexical overlap per exchange (conditioning finder). A reply
    // that is itself a clarifying question is exempt: it cannot echo
    // a noun it has not been told yet (check-voice applies the same
    // exemption, so the gates agree).
    for i in (0..row.turns.len()).step_by(2) {
        if i + 1 < row.turns.len() && exchange_echo_gap(&row.turns[i].1, &row.turns[i + 1].1) {
            metrics.zero_overlap = true;
            warnings.push(Issue::new(
                "zero_overlap",
                format!(
                    "exchange {}: reply shares no content word with the user turn",
                    i / 2
                ),
            ));
        }
    }

    (errors, warnings, metrics)
}

pub fn truncate(s: &str, max: usize) -> String {
    if char_count(s) <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push_str("...");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::categories::Category;

    fn good_row() -> Row {
        Row {
            id: "en_greeting_000001".into(),
            category: "greeting".into(),
            intent: "confirm".into(),
            difficulty: "easy".into(),
            batch: None,
            system: None,
            thinking: None,
            code: None,
            code_check: None,
            turns: vec![
                ("user".into(), "hello, how are you today?".into()),
                (
                    "assistant".into(),
                    "hello, good to see you. how is your day going today?".into(),
                ),
            ],
        }
    }

    fn cat_def() -> Category {
        Category {
            name: "greeting".into(),
            file: "greeting.jsonl".into(),
            group: "request_english".into(),
            weight: 1.3,
            target_rows: 600,
            cap_rows: 600,
            intents: vec!["confirm".into(), "clarify".into()],
        }
    }

    #[test]
    fn good_row_passes() {
        let (e, _w) = validate_row(
            &good_row(),
            Some("greeting"),
            Some(&cat_def()),
            &Rules::default(),
        );
        assert!(e.is_empty(), "{e:?}");
    }

    #[test]
    fn rejects_bad_alternation_and_intent() {
        let mut r = good_row();
        r.intent = "teleport".into();
        r.turns[1].0 = "user".into();
        let (e, _w) = validate_row(&r, Some("greeting"), Some(&cat_def()), &Rules::default());
        assert!(e.iter().any(|i| i.code == "bad_intent"), "{e:?}");
        assert!(e.iter().any(|i| i.code == "bad_alternation"), "{e:?}");
    }

    #[test]
    fn rejects_non_ascii_and_marker() {
        let mut r = good_row();
        r.turns[0].1 = "hello\u{2014}there friend".into();
        r.turns[1].1 = "well <|im_start|> that is a long enough reply for this test row".into();
        let (e, _w) = validate_row(&r, Some("greeting"), None, &Rules::default());
        assert!(e.iter().any(|i| i.code == "non_ascii"), "{e:?}");
        assert!(e.iter().any(|i| i.code == "marker_string"), "{e:?}");
    }

    #[test]
    fn finders_warn() {
        let mut r = good_row();
        r.turns[1].1 = "the kettle is a small storm. it whistles at breakfast time now".into();
        let (_e, w) = validate_row(&r, Some("greeting"), None, &Rules::default());
        assert!(w.iter().any(|i| i.code == "is_frame"), "{w:?}");
        assert!(w.iter().any(|i| i.code == "zero_overlap"), "{w:?}");
    }

    #[test]
    fn code_field_gated_by_rules() {
        let mut r = good_row();
        r.code = Some("fn main() {\n    println!(\"hi\");\n}".into());
        let (e, _w) = validate_row(&r, Some("greeting"), Some(&cat_def()), &Rules::default());
        assert!(e.iter().any(|i| i.code == "code_not_enabled"), "{e:?}");
        let rules = Rules {
            code_enabled: true,
            code_check_enabled: true,
            ..Rules::default()
        };
        let (e2, _w2) = validate_row(&r, Some("greeting"), Some(&cat_def()), &rules);
        assert!(e2.iter().any(|i| i.code == "bad_code_check"), "{e2:?}"); // missing code_check
        r.code_check = Some("pass".into());
        let (e3, _w3) = validate_row(&r, Some("greeting"), Some(&cat_def()), &rules);
        assert!(e3.is_empty(), "{e3:?}");
        r.code_check = Some("maybe".into());
        let (e4, _w4) = validate_row(&r, Some("greeting"), Some(&cat_def()), &rules);
        assert!(e4.iter().any(|i| i.code == "bad_code_check"), "{e4:?}");
        r.code_check = Some("pass".into());
        r.code = Some("#[allow(dead_code)]\nfn main() {}".into());
        let (e5, _w5) = validate_row(&r, Some("greeting"), Some(&cat_def()), &rules);
        assert!(e5.iter().any(|i| i.code == "allow_block"), "{e5:?}");
    }

    #[test]
    fn dataset_rules_enforced() {
        // allow blocks are rejected in every dataset.
        let mut r = good_row();
        r.turns[1].1 = "#[allow(dead_code)] fn helper() {} and a long enough reply here".into();
        let (e, _w) = validate_row(&r, Some("greeting"), Some(&cat_def()), &Rules::default());
        assert!(e.iter().any(|i| i.code == "allow_block"), "{e:?}");

        // Std-only + fence-required dataset (rust domain shape).
        let rules = Rules {
            id_prefix: "rs".into(),
            fence_required: true,
            allow_blocks_banned: true,
            std_only: true,
            ..Rules::default()
        };
        let mut row = good_row();
        row.category = "threads_spawn_join".into();
        row.id = "rs_threads_spawn_join_000001".into();
        let (e2, _w2) = validate_row(&row, Some("threads_spawn_join"), None, &rules);
        assert!(e2.iter().any(|i| i.code == "fence_required"), "{e2:?}");
        row.turns[1].1 =
            "prose comes first in this reply.\n```rust\nuse serde::Serialize;\nfn main() {}\n```"
                .into();
        let (e3, _w3) = validate_row(&row, Some("threads_spawn_join"), None, &rules);
        assert!(e3.iter().any(|i| i.code == "non_std_import"), "{e3:?}");
        assert!(
            !e3.iter().any(|i| i.code == "rust_fence_wrong_category"),
            "{e3:?}"
        );
        assert!(!e3.iter().any(|i| i.code == "bad_id"), "{e3:?}");
    }

    #[test]
    fn system_prompt_gated_and_validated() {
        let mut r = good_row();
        r.system = Some("Answer in plain English and stay brief.".into());
        let (e, _w) = validate_row(&r, Some("greeting"), Some(&cat_def()), &Rules::default());
        assert!(e.iter().any(|i| i.code == "system_not_enabled"), "{e:?}");
        let rules = Rules {
            system_enabled: true,
            ..Rules::default()
        };
        let (e2, _w2) = validate_row(&r, Some("greeting"), Some(&cat_def()), &rules);
        assert!(e2.is_empty(), "{e2:?}");
        r.system = Some("Answer in plain English.\nUse short sentences.".into());
        let (e3, _w3) = validate_row(&r, Some("greeting"), Some(&cat_def()), &rules);
        assert!(e3.is_empty(), "{e3:?}");
        r.system = Some("bad \u{2014} dash".into());
        let (e4, _w4) = validate_row(&r, Some("greeting"), Some(&cat_def()), &rules);
        assert!(e4.iter().any(|i| i.code == "non_ascii"), "{e4:?}");
        r.system = Some("bad <|marker|>".into());
        let (e5, _w5) = validate_row(&r, Some("greeting"), Some(&cat_def()), &rules);
        assert!(e5.iter().any(|i| i.code == "marker_string"), "{e5:?}");
        r.system = Some("#[allow(dead_code)]\nBe brief.".into());
        let (e5b, _w5b) = validate_row(&r, Some("greeting"), Some(&cat_def()), &rules);
        assert!(e5b.iter().any(|i| i.code == "allow_block"), "{e5b:?}");
        let short = Rules {
            system_enabled: true,
            max_system_chars: 5,
            ..Rules::default()
        };
        r.system = Some("this is too long".into());
        let (e6, _w6) = validate_row(&r, Some("greeting"), Some(&cat_def()), &short);
        assert!(e6.iter().any(|i| i.code == "system_too_long"), "{e6:?}");
        let allowed = Rules {
            system_enabled: true,
            system_allowed_categories: vec!["system_prompt_tools".into()],
            ..Rules::default()
        };
        let mut r2 = good_row();
        r2.system = Some("Be brief.".into());
        let (e7, _w7) = validate_row(&r2, Some("greeting"), Some(&cat_def()), &allowed);
        assert!(
            e7.iter().any(|i| i.code == "system_wrong_category"),
            "{e7:?}"
        );
        r2.category = "system_prompt_tools".into();
        r2.id = "en_system_prompt_tools_000001".into();
        let (e8, _w8) = validate_row(&r2, None, None, &allowed);
        assert!(e8.is_empty(), "{e8:?}");
        r2.system = None;
        let (e9, _w9) = validate_row(&r2, None, None, &allowed);
        assert!(e9.iter().any(|i| i.code == "system_required"), "{e9:?}");
    }

    #[test]
    fn thinking_gated_by_rules() {
        let mut r = good_row();
        r.thinking = Some("user asked about the day, answer warmly and ask back".into());
        let (e, _w) = validate_row(&r, Some("greeting"), Some(&cat_def()), &Rules::default());
        assert!(e.iter().any(|i| i.code == "thinking_not_enabled"), "{e:?}");
        let rules = Rules {
            thinking_enabled: true,
            ..Rules::default()
        };
        let (e2, _w2) = validate_row(&r, Some("greeting"), Some(&cat_def()), &rules);
        assert!(e2.is_empty(), "{e2:?}");
        r.thinking = Some("word ".repeat(31));
        let (e3, _w3) = validate_row(&r, Some("greeting"), Some(&cat_def()), &rules);
        assert!(e3.iter().any(|i| i.code == "thinking_too_long"), "{e3:?}");
    }

    #[test]
    fn rust_fence_row_ok_only_in_rust_examples() {
        let mut r = good_row();
        r.category = "rust_examples".into();
        r.id = "en_rust_examples_000001".into();
        r.turns[1].1 =
            "this counter mutates in place.\n```rust\nfn main() {\n    let mut n = 0;\n}\n```"
                .into();
        let (e, w) = validate_row(&r, Some("rust_examples"), None, &Rules::default());
        assert!(e.is_empty(), "{e:?}");
        assert!(!w.iter().any(|i| i.code == "rust_no_fence"), "{w:?}");
        // Same fence in greeting is a hard error.
        let mut g = good_row();
        g.turns[1].1 = r.turns[1].1.clone();
        let (e2, _) = validate_row(&g, Some("greeting"), Some(&cat_def()), &Rules::default());
        assert!(
            e2.iter().any(|i| i.code == "rust_fence_wrong_category"),
            "{e2:?}"
        );
    }

    #[test]
    fn question_reply_is_echo_exempt() {
        let mut r = good_row();
        // Disjoint content words, but the reply is a clarifying
        // question: no zero_overlap warning may fire.
        r.turns[1].1 = "how long is the session token set to live?".into();
        let (_e, w) = validate_row(&r, Some("greeting"), None, &Rules::default());
        assert!(!w.iter().any(|i| i.code == "zero_overlap"), "{w:?}");
    }

    #[test]
    fn definition_exempts_is_frame() {
        let mut r = good_row();
        r.turns[0].1 = "what is a lint in rust?".into();
        r.turns[1].1 = "a lint is a static check for likely mistakes in code.".into();
        let (_e, w) = validate_row(&r, Some("greeting"), None, &Rules::default());
        assert!(!w.iter().any(|i| i.code == "is_frame"), "{w:?}");
        // Same sentence answering a non-define question still warns.
        r.turns[0].1 = "my lint flagged this line, what now?".into();
        let (_e2, w2) = validate_row(&r, Some("greeting"), None, &Rules::default());
        assert!(w2.iter().any(|i| i.code == "is_frame"), "{w2:?}");
        // Copula inside a trailing question is not the frame.
        let mut q = good_row();
        q.turns[1].1 = "that sounds fine, so what is the cap for this one today?".into();
        let (_e3, w3) = validate_row(&q, Some("greeting"), None, &Rules::default());
        assert!(!w3.iter().any(|i| i.code == "is_frame"), "{w3:?}");
        // Copula deep in the sentence (index > 5) is not the frame.
        let mut late = good_row();
        late.turns[1].1 = "you can wait a while, and the delay is the thing to fix later.".into();
        let (_e4, w4) = validate_row(&late, Some("greeting"), None, &Rules::default());
        assert!(!w4.iter().any(|i| i.code == "is_frame"), "{w4:?}");
    }

    #[test]
    fn stem_word_pairs_match() {
        for (a, b) in [
            ("class", "classes"),
            ("status", "statuses"),
            ("process", "processes"),
            ("access", "accesses"),
            ("need", "needed"),
            ("use", "uses"),
            ("use", "used"),
            ("use", "using"),
            ("address", "addresses"),
            ("retry", "retries"),
            ("drop", "dropping"),
            ("stop", "stopped"),
            ("create", "created"),
            ("update", "updated"),
            ("handle", "handled"),
            ("parse", "parsed"),
            ("write", "writing"),
            ("compile", "compiled"),
            ("cache", "caches"),
            ("response", "responses"),
            ("database", "databases"),
            ("fix", "fixed"),
            ("add", "added"),
            ("move", "moved"),
            ("save", "saved"),
            ("string", "strings"),
            ("spring", "springs"),
            ("speed", "speeds"),
            ("proceed", "proceeds"),
        ] {
            assert_eq!(stem_word(a), stem_word(b), "{a} vs {b}");
        }
    }

    #[test]
    fn content_words_split_generic_syntax() {
        let w = content_words("why does Option<NonZeroU32> fit a Vec<u8> here?");
        assert!(w.contains("option"), "{w:?}");
        assert!(w.contains("nonzerou32"), "{w:?}");
        assert!(w.contains("vec"), "{w:?}");
    }

    #[test]
    fn spaced_dash_ignores_code() {
        let mut r = good_row();
        r.turns[1].1 = "the byte before the end is easy to reach.\n```rust\nfn main() {\n    let bytes = vec![1, 2, 3];\n    println!(\"{}\", bytes[bytes.len() - 1]);\n}\n```".into();
        let (_e, w) = validate_row(&r, Some("greeting"), None, &Rules::default());
        assert!(!w.iter().any(|i| i.code == "spaced_dash"), "{w:?}");
    }

    #[test]
    fn spaced_dash_ignores_inline_code() {
        let mut r = good_row();
        r.turns[1].1 =
            "the range is `end - start` in the loop; that is plain prose before `x - y`.".into();
        let (_e, w) = validate_row(&r, Some("greeting"), None, &Rules::default());
        assert!(!w.iter().any(|i| i.code == "spaced_dash"), "{w:?}");
        let mut d = good_row();
        d.turns[1].1 = "the build failed - again, try again.".into();
        let (_e, w) = validate_row(&d, Some("greeting"), None, &Rules::default());
        assert!(w.iter().any(|i| i.code == "spaced_dash"), "{w:?}");
    }

    #[test]
    fn question_mark_skips_turns_with_a_question() {
        let mut r = good_row();
        r.turns[0].1 = "what counts as old, days or size.".into();
        let (_e, w) = validate_row(&r, Some("greeting"), None, &Rules::default());
        assert!(w.iter().any(|i| i.code == "question_mark"), "{w:?}");
        let mut q = good_row();
        q.turns[0].1 = "what counts as old first? That decides the filter.".into();
        let (_e, w) = validate_row(&q, Some("greeting"), None, &Rules::default());
        assert!(!w.iter().any(|i| i.code == "question_mark"), "{w:?}");
    }

    #[test]
    fn prose_words_exclude_fences() {
        let t = "one two three.\n```rust\nfn many_code_words_here() {}\n```";
        assert_eq!(word_count_prose(t), 3);
        assert!(has_rust_fence(t));
        // Nested doc-comment fences stay code, never prose.
        let nested = "one two three.\n```rust\n/// ```\n/// let many_words_here = 1;\n/// ```\npub fn f() {}\n```\nfour five.";
        assert_eq!(word_count_prose(nested), 5);
    }

    #[test]
    fn word_count_matches_split_whitespace() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let alphabet: &[&str] = &[
            "a", "b", "z", "W", " ", " ", "\t", "\n", "\r", "\u{a0}", "\u{2003}", "\u{85}",
            "\u{3000}", "-", ".", "é", "—", "0", "_", "\u{7f}", "\u{1}",
        ];
        for _ in 0..200 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let len = (state >> 40) as usize % 90;
            let mut s = String::new();
            for _ in 0..len {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                s.push_str(alphabet[(state >> 33) as usize % alphabet.len()]);
            }
            assert_eq!(word_count(&s), s.split_whitespace().count(), "text {s:?}");
        }
    }

    #[test]
    fn sketch_and_shingles() {
        // Mirrors synth2 sketch: digit runs to '#', whitespace collapsed.
        assert_eq!(sketch("Hello  WORLD 123 456"), "hello world # #");
        let a = shingles("one two three four", 3);
        let b = shingles("one two three five", 3);
        let sim = jaccard_similarity(&a, &b);
        assert!(sim > 0.3 && sim < 0.6, "{sim}");
        let a2 = shingles("one two three four", 3);
        assert_eq!(jaccard_similarity(&a, &a2), 1.0);
    }

    #[test]
    fn strict_row_roundtrip_shape() {
        let v = crate::json::parse(
            r#"{"id":"en_greeting_000001","category":"greeting","intent":"confirm","difficulty":"easy","turns":[{"role":"user","text":"hi there friend"},{"role":"assistant","text":"hello there friend how are you doing today"}]}"#,
        )
        .expect("parse");
        let row = strict_row(v).expect("row");
        assert_eq!(row.id, "en_greeting_000001");
        assert_eq!(row.system, None);
        let with_system = crate::json::parse(
            r#"{"id":"en_greeting_000001","category":"greeting","intent":"confirm","difficulty":"easy","system":"Be brief.","turns":[{"role":"user","text":"hi there friend"},{"role":"assistant","text":"hello there friend how are you doing today"}]}"#,
        )
        .expect("parse");
        let row = strict_row(with_system).expect("row");
        assert_eq!(row.system.as_deref(), Some("Be brief."));
        let bad = crate::json::parse(r#"{"id":"x","zzz":1}"#).expect("parse");
        assert!(strict_row(bad).is_err());
    }
}
