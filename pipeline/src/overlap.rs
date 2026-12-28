//! Heldout and frozen-test overlap gate.
//!
//! New rows may not duplicate or nearly duplicate frozen heldout rows or
//! the frozen evaluation suite. Comparison uses normalized text plus
//! word 3-gram Jaccard similarity. Heldout checks cover the full
//! conversation and every turn; test checks cover every turn against
//! the frozen prompts.

use crate::corpus::CorpusRow;
use crate::json;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

pub const DEFAULT_HELD_IDS: &str = "models/frozen_held_ids_v1.txt";
pub const DEFAULT_SUITE: &str = "models/eval_suite_v1.json";
pub const OVERLAP_SIMILARITY: f64 = 0.30;
const MIN_WORDS: usize = 4;

#[derive(Debug, Clone)]
pub struct OverlapPaths {
    pub held_ids: PathBuf,
    pub suite: PathBuf,
}

fn default_path(rel: &str) -> PathBuf {
    let here = PathBuf::from(rel);
    if here.is_file() {
        return here;
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap_or_else(|| Path::new("."));
    let beside = root.join(rel);
    if beside.is_file() {
        beside
    } else {
        here
    }
}

impl Default for OverlapPaths {
    fn default() -> Self {
        OverlapPaths {
            held_ids: default_path(DEFAULT_HELD_IDS),
            suite: default_path(DEFAULT_SUITE),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Heldout,
    Test,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Kind::Heldout => "heldout",
            Kind::Test => "test",
        }
    }
}

#[derive(Debug, Clone)]
struct Norm {
    text: String,
    grams: BTreeSet<String>,
}

fn normalize(text: &str) -> Norm {
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    let text = words.join(" ");
    let size = 3usize;
    let grams = if words.len() <= size {
        words.iter().cloned().collect()
    } else {
        words.windows(size).map(|w| w.join(" ")).collect()
    };
    Norm { text, grams }
}

impl Norm {
    fn word_count(&self) -> usize {
        if self.text.is_empty() {
            0
        } else {
            self.text.split(' ').count()
        }
    }
}

fn normalize_turns(turns: &[(String, String)]) -> Norm {
    let mut joined = String::new();
    for (_, text) in turns {
        if !joined.is_empty() {
            joined.push(' ');
        }
        joined.push_str(text);
    }
    normalize(&joined)
}

#[derive(Debug, Clone)]
struct Ref {
    kind: Kind,
    source: String,
    norm: Norm,
}

#[derive(Debug, Clone)]
pub struct OverlapHit {
    pub kind: &'static str,
    pub source: String,
    pub similarity: f64,
    pub exact: bool,
}

#[derive(Debug, Clone)]
pub struct OverlapRefs {
    held_ids: HashSet<String>,
    exact: HashMap<(Kind, String), String>,
    refs: Vec<Ref>,
    index: HashMap<String, Vec<usize>>,
    pub held_ref_rows: usize,
    pub missing_held_ids: usize,
    pub test_prompts: usize,
    pub suite_version: String,
}

fn read_held_ids(path: &Path) -> Result<HashSet<String>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let set: HashSet<String> = text
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    if set.is_empty() {
        return Err(format!("held ids file {} is empty", path.display()));
    }
    Ok(set)
}

fn load_suite_prompts(path: &Path) -> Result<(String, Vec<(String, String)>), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let v = json::parse(&text).map_err(|e| format!("{}: bad json: {e}", path.display()))?;
    let version = v
        .get("version")
        .and_then(json::Value::as_str)
        .ok_or_else(|| format!("{}: suite needs a string version", path.display()))?
        .to_string();
    let arr = v
        .get("cases")
        .and_then(json::Value::as_arr)
        .ok_or_else(|| format!("{}: suite needs a cases array", path.display()))?;
    if arr.is_empty() {
        return Err(format!("{}: suite has no cases", path.display()));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (i, c) in arr.iter().enumerate() {
        let id = c
            .get("id")
            .and_then(json::Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("case_{i}"));
        let prompt = c
            .get("prompt")
            .and_then(json::Value::as_str)
            .ok_or_else(|| format!("{}: case {id} needs a prompt", path.display()))?;
        out.push((id, prompt.to_string()));
    }
    Ok((version, out))
}

fn jaccard(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    inter / union
}

pub fn load_refs(rows: &[CorpusRow], paths: &OverlapPaths) -> Result<OverlapRefs, String> {
    let held_ids = read_held_ids(&paths.held_ids)?;
    let (suite_version, prompts) = load_suite_prompts(&paths.suite)?;
    let mut held_ref_rows = 0usize;
    let mut found_held: HashSet<String> = HashSet::new();
    let mut refs: Vec<Ref> = Vec::new();
    let mut exact: HashMap<(Kind, String), String> = HashMap::new();

    for r in rows {
        if !held_ids.contains(&r.row.id) {
            continue;
        }
        found_held.insert(r.row.id.clone());
        held_ref_rows += 1;
        let source = format!("heldout:{}", r.row.id);
        let full = normalize_turns(&r.row.turns);
        if !full.text.is_empty() {
            exact
                .entry((Kind::Heldout, full.text))
                .or_insert_with(|| source.clone());
        }
        for (_, text) in &r.row.turns {
            let n = normalize(text);
            if n.word_count() < MIN_WORDS {
                continue;
            }
            exact
                .entry((Kind::Heldout, n.text.clone()))
                .or_insert_with(|| source.clone());
            refs.push(Ref {
                kind: Kind::Heldout,
                source: source.clone(),
                norm: n,
            });
        }
    }
    let missing_held_ids = held_ids
        .iter()
        .filter(|id| !found_held.contains(*id))
        .count();

    let mut test_prompts = 0usize;
    for (id, prompt) in prompts {
        let n = normalize(&prompt);
        if n.word_count() < MIN_WORDS {
            continue;
        }
        test_prompts += 1;
        let source = format!("test:{id}");
        exact
            .entry((Kind::Test, n.text.clone()))
            .or_insert_with(|| source.clone());
        refs.push(Ref {
            kind: Kind::Test,
            source,
            norm: n,
        });
    }
    if refs.is_empty() {
        return Err(format!(
            "overlap gate has no usable references from {} / {}",
            paths.held_ids.display(),
            paths.suite.display()
        ));
    }
    let mut index: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, r) in refs.iter().enumerate() {
        for g in &r.norm.grams {
            index.entry(g.clone()).or_default().push(i);
        }
    }
    Ok(OverlapRefs {
        held_ids,
        exact,
        refs,
        index,
        held_ref_rows,
        missing_held_ids,
        test_prompts,
        suite_version,
    })
}

impl OverlapRefs {
    pub fn is_held(&self, id: &str) -> bool {
        self.held_ids.contains(id)
    }

    fn exact_hit(&self, n: &Norm) -> Option<OverlapHit> {
        for kind in [Kind::Heldout, Kind::Test] {
            if let Some(source) = self.exact.get(&(kind, n.text.clone())) {
                return Some(OverlapHit {
                    kind: kind.label(),
                    source: source.clone(),
                    similarity: 1.0,
                    exact: true,
                });
            }
        }
        None
    }

    fn hit_against(&self, n: &Norm) -> Option<OverlapHit> {
        if n.word_count() < MIN_WORDS {
            return None;
        }
        if let Some(hit) = self.exact_hit(n) {
            return Some(hit);
        }
        let mut counts: HashMap<usize, usize> = HashMap::new();
        for g in &n.grams {
            if let Some(post) = self.index.get(g) {
                for &idx in post {
                    *counts.entry(idx).or_insert(0) += 1;
                }
            }
        }
        // Jaccard > t requires inter > t*(a+b)/(1+t); b >= 1 gives a safe
        // lower bound that avoids checking unrelated low-overlap refs.
        let min_shared = ((OVERLAP_SIMILARITY * (n.grams.len() + 1) as f64)
            / (1.0 + OVERLAP_SIMILARITY))
            .floor() as usize
            + 1;
        let mut best: Option<OverlapHit> = None;
        for (idx, shared) in counts {
            if shared < min_shared {
                continue;
            }
            let r = &self.refs[idx];
            let sim = jaccard(&n.grams, &r.norm.grams);
            if sim > OVERLAP_SIMILARITY && best.as_ref().is_none_or(|b| sim > b.similarity) {
                best = Some(OverlapHit {
                    kind: r.kind.label(),
                    source: r.source.clone(),
                    similarity: sim,
                    exact: false,
                });
            }
        }
        best
    }

    /// Check a candidate row's turns against heldout rows and test prompts.
    pub fn check_turns(&self, turns: &[(String, String)]) -> Option<OverlapHit> {
        let full = normalize_turns(turns);
        if !full.text.is_empty() {
            if let Some(hit) = self.exact_hit(&full) {
                return Some(hit);
            }
        }
        let mut best: Option<OverlapHit> = None;
        for (_, text) in turns {
            let n = normalize(text);
            if let Some(hit) = self.hit_against(&n) {
                let better = match &best {
                    None => true,
                    Some(b) => {
                        (hit.exact && !b.exact)
                            || (hit.exact == b.exact && hit.similarity > b.similarity)
                    }
                };
                if better {
                    best = Some(hit);
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::Row;

    fn row(id: &str, user: &str, answer: &str) -> CorpusRow {
        CorpusRow {
            row: Row {
                id: id.into(),
                category: "test".into(),
                intent: "explain".into(),
                difficulty: "easy".into(),
                batch: None,
                system: None,
                thinking: None,
                code: None,
                code_check: None,
                turns: vec![
                    ("user".into(), user.into()),
                    ("assistant".into(), answer.into()),
                ],
            },
            file: "test.jsonl".into(),
            line: 1,
            valid: true,
        }
    }

    fn temp_refs(rows: &[CorpusRow], tag: &str) -> OverlapRefs {
        let dir = std::env::temp_dir().join(format!(
            "pipeline-overlap-test-{}-{tag}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("dir");
        let held = dir.join("held.txt");
        let suite = dir.join("suite.json");
        std::fs::write(&held, "held_1\n").expect("held");
        std::fs::write(
            &suite,
            r#"{"version":"test","cases":[{"id":"t1","prompt":"write a rust program that prints hello world"}]}"#,
        )
        .expect("suite");
        let refs = load_refs(
            rows,
            &OverlapPaths {
                held_ids: held,
                suite,
            },
        )
        .expect("refs");
        let _ = std::fs::remove_dir_all(&dir);
        refs
    }

    #[test]
    fn rejects_exact_and_near_test_and_heldout_rows() {
        let rows = vec![row(
            "held_1",
            "explain how a ring buffer wraps around in rust",
            "Keep read and write indexes modulo the capacity.",
        )];
        let refs = temp_refs(&rows, "reject");
        let test = vec![
            (
                "user".to_string(),
                "Write a Rust program that prints hello world".to_string(),
            ),
            ("assistant".to_string(), "here it is".to_string()),
        ];
        let hit = refs.check_turns(&test).expect("test prompt overlap");
        assert_eq!(hit.kind, "test");
        assert!(hit.exact);

        let held = vec![
            (
                "user".to_string(),
                "explain how a ring buffer wraps around in rust".to_string(),
            ),
            ("assistant".to_string(), "a different answer".to_string()),
        ];
        let hit = refs.check_turns(&held).expect("heldout prompt overlap");
        assert_eq!(hit.kind, "heldout");
        assert!(hit.exact);

        let near = vec![
            (
                "user".to_string(),
                "write a rust program which prints hello world".to_string(),
            ),
            ("assistant".to_string(), "here it is".to_string()),
        ];
        let hit = refs.check_turns(&near).expect("near test prompt overlap");
        assert_eq!(hit.kind, "test");
        assert!(!hit.exact);
    }

    #[test]
    fn allows_unrelated_content() {
        let rows = vec![row(
            "held_1",
            "explain how a ring buffer wraps around in rust",
            "Keep read and write indexes modulo the capacity.",
        )];
        let refs = temp_refs(&rows, "unrelated");
        let turns = vec![
            (
                "user".to_string(),
                "how do I read a line from standard input".to_string(),
            ),
            (
                "assistant".to_string(),
                "Wrap stdin in BufReader and call read_line.".to_string(),
            ),
        ];
        assert!(refs.check_turns(&turns).is_none());
    }

    #[test]
    fn numbers_are_not_erased_from_full_rows() {
        let rows = vec![row("held_1", "count 4", "value 4")];
        let refs = temp_refs(&rows, "numbers");
        let turns = vec![
            ("user".to_string(), "count 5".to_string()),
            ("assistant".to_string(), "value 5".to_string()),
        ];
        assert!(refs.check_turns(&turns).is_none());
    }

    #[test]
    fn heldout_assistant_turns_are_checked() {
        let rows = vec![row(
            "held_1",
            "explain how a ring buffer wraps around in rust",
            "Walk prev current next pointers and flip each link in place.",
        )];
        let refs = temp_refs(&rows, "assistant");
        let turns = vec![
            (
                "user".to_string(),
                "what does this rust function do".to_string(),
            ),
            (
                "assistant".to_string(),
                "Walk prev current next pointers and flip each link in place.".to_string(),
            ),
        ];
        let hit = refs.check_turns(&turns).expect("assistant overlap");
        assert_eq!(hit.kind, "heldout");
        assert!(hit.exact);
    }
}
