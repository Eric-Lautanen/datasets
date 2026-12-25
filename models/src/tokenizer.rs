//! Closed-vocabulary tokenizer: word atoms with single-character
//! fallback. Deterministic, trained by frequency on the corpus.
//!
//! Atoms: runs of alphanumeric/`_`/`'` characters, optionally preceded
//! by spaces (so `" world"` is one atom and most words cost one token),
//! runs of spaces, single newlines/tabs, and every other char alone
//! (`.` is its own atom, so `foo` and `foo.bar` share the `foo` row).
//! The vocabulary always contains every printable ASCII char, so any
//! ASCII text round-trips exactly; frequent multi-char atoms join up to
//! the requested vocab size. A BPE trainer can replace the frequency
//! selection later without changing the wire format (ids file).

use std::collections::{HashMap, HashSet};

pub const PAD: &str = "<pad>";
pub const BOS: &str = "<bos>";
pub const EOS: &str = "<eos>";
pub const SEP: &str = "<sep>";
pub const THINK: &str = "<think>";
pub const PAD_ID: u32 = 0;
pub const BOS_ID: u32 = 1;
pub const EOS_ID: u32 = 2;
pub const SEP_ID: u32 = 3;
pub const THINK_ID: u32 = 4;

/// Atom statistics of a corpus, computed once so the vocab plan and
/// the tokenizer build agree and the counts are not done twice.
#[derive(Debug, Clone)]
pub struct AtomCounts {
    /// Multi-char atoms seen at least once, frequency desc then asc.
    pub freq: Vec<(String, usize)>,
    /// Tokens the corpus costs when every multi-char atom is spelled
    /// out in single characters (the vocab-at-singletons count).
    pub total: usize,
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub vocab: Vec<String>,
    map: HashMap<String, u32>,
}

pub fn atom_counts(texts: &[&str]) -> AtomCounts {
    let mut freq: HashMap<String, usize> = HashMap::new();
    let mut total = 0usize;
    for t in texts {
        for a in atomize(t) {
            let len = a.chars().count();
            total += len;
            if len > 1 {
                match freq.get_mut(a) {
                    Some(c) => *c += 1,
                    None => {
                        freq.insert(a.to_string(), 1);
                    }
                }
            }
        }
    }
    let mut atoms: Vec<(String, usize)> = freq.into_iter().collect();
    // Deterministic: frequency desc, then atom asc.
    atoms.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    AtomCounts { freq: atoms, total }
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'\''
}

/// Split text into atoms borrowed from `text`. Leading spaces join a
/// following word run (`" world"`), `.` stands alone, and non-ASCII
/// chars fall back to single chars.
pub fn atomize(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut out: Vec<&str> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        if bytes[i] == b' ' {
            while i < bytes.len() && bytes[i] == b' ' {
                i += 1;
            }
            if i < bytes.len() && is_word_byte(bytes[i]) {
                while i < bytes.len() && is_word_byte(bytes[i]) {
                    i += 1;
                }
            }
        } else if is_word_byte(bytes[i]) {
            while i < bytes.len() && is_word_byte(bytes[i]) {
                i += 1;
            }
        } else {
            let ch = text[i..].chars().next().expect("char boundary in bounds");
            i += ch.len_utf8();
        }
        out.push(&text[start..i]);
    }
    out
}

impl Tokenizer {
    pub fn build_from_counts(counts: &AtomCounts, vocab_size: usize) -> Tokenizer {
        let mut vocab: Vec<String> = vec![
            PAD.to_string(),
            BOS.to_string(),
            EOS.to_string(),
            SEP.to_string(),
            THINK.to_string(),
        ];
        // Guaranteed singletons: printable ASCII plus newline and tab.
        for c in 32u8..127 {
            vocab.push((c as char).to_string());
        }
        vocab.push("\n".to_string());
        vocab.push("\t".to_string());

        let mut seen: HashSet<String> = vocab.iter().cloned().collect();
        for (atom, _) in &counts.freq {
            if vocab.len() >= vocab_size {
                break;
            }
            if seen.insert(atom.clone()) {
                vocab.push(atom.clone());
            }
        }
        Tokenizer::from_vocab(vocab)
    }

    /// Guaranteed singleton slots: 5 specials, 95 printable ASCII,
    /// newline and tab.
    pub const SINGLES: usize = 102;

    pub fn from_vocab(vocab: Vec<String>) -> Tokenizer {
        let mut map = HashMap::new();
        for (i, tok) in vocab.iter().enumerate() {
            map.insert(tok.clone(), i as u32);
        }
        Tokenizer { vocab, map }
    }

    pub fn len(&self) -> usize {
        self.vocab.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vocab.is_empty()
    }

    /// Marker id for the thinking segment, when this vocab has one
    /// (checkpoints packed before the marker existed return None).
    pub fn think_id(&self) -> Option<u32> {
        self.map.get(THINK).copied()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for atom in atomize(text) {
            if let Some(&id) = self.map.get(atom) {
                out.push(id);
            } else {
                // Fall back to single characters; unknown char -> pad.
                for ch in atom.chars() {
                    match self.map.get(&ch.to_string()) {
                        Some(&id) => out.push(id),
                        None => out.push(PAD_ID),
                    }
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            match self.vocab.get(id as usize) {
                Some(tok) if !matches!(tok.as_str(), PAD | BOS | EOS | SEP | THINK) => {
                    out.push_str(tok)
                }
                _ => {}
            }
        }
        out
    }

    /// One token per line, with backslash escapes so newline/tab atoms
    /// survive the line format.
    pub fn save_text(&self, path: &std::path::Path) -> Result<(), String> {
        let mut buf = String::new();
        for tok in &self.vocab {
            buf.push_str(&escape_token(tok));
            buf.push('\n');
        }
        std::fs::write(path, buf).map_err(|e| format!("cannot write {}: {e}", path.display()))
    }

    pub fn load_text(path: &std::path::Path) -> Result<Tokenizer, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let vocab: Vec<String> = text.lines().map(unescape_token).collect();
        if vocab.len() < 5 {
            return Err(format!("{}: tokenizer too small", path.display()));
        }
        Ok(Tokenizer::from_vocab(vocab))
    }
}

fn escape_token(tok: &str) -> String {
    tok.replace('\\', "\\\\")
        .replace('\n', "\\n")
        .replace('\t', "\\t")
        .replace('\r', "\\r")
}

fn unescape_token(line: &str) -> String {
    let mut out = String::new();
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some(other) => out.push(other),
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_fallback() {
        let texts = vec![
            "hello world, hello rust world".to_string(),
            "fn main() {\n    println!(\"hi\");\n}\n".to_string(),
            "threads and channels and threads".to_string(),
        ];
        let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        let tok = Tokenizer::build_from_counts(&atom_counts(&refs), 160);
        for t in &texts {
            assert_eq!(tok.decode(&tok.encode(t)), *t);
        }
        // Unseen word decomposes to known chars and still round-trips.
        let unseen = "zebra stripes!";
        assert_eq!(tok.decode(&tok.encode(unseen)), unseen);
        assert_eq!(tok.encode("hello")[0], tok.map["hello"]);
    }

    #[test]
    fn atoms_join_leading_space_and_split_dots() {
        assert_eq!(atomize("hello world"), vec!["hello", " world"]);
        assert_eq!(atomize("foo.bar"), vec!["foo", ".", "bar"]);
        assert_eq!(atomize("a  b "), vec!["a", "  b", " "]);
        let texts = ["let x = foo.bar();\nlet y = foo.baz();"];
        let tok = Tokenizer::build_from_counts(&atom_counts(&texts), 200);
        let enc = tok.encode(texts[0]);
        assert_eq!(tok.decode(&enc), texts[0]);
        // " foo" atoms are shared between both calls; "foo." is not an atom.
        assert!(tok.map.contains_key(" foo"));
        assert!(!tok.map.contains_key("foo."));
    }

    #[test]
    fn save_load_roundtrip() {
        let texts = ["a b c\n\td"];
        let tok = Tokenizer::build_from_counts(&atom_counts(&texts), 128);
        let dir = std::env::temp_dir().join(format!("tiny-model-tok-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("tokenizer.txt");
        tok.save_text(&path).expect("save");
        let back = Tokenizer::load_text(&path).expect("load");
        assert_eq!(back.vocab, tok.vocab);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
