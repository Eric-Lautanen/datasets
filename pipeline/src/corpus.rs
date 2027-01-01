//! Corpus loading, corpus-wide checks, the append lock, and the one
//! door into `english/<category>.jsonl`.
//!
//! The append path mirrors synth2 `add_rows.py`: one category per batch,
//! everything derivable is derived (id, category, batch), rows that fail
//! a gate are skipped and reported while the rest land, and a lock file
//! serializes writers. Two deliberate fixes over the Python door: files
//! are written with plain `\n` endings (synth2's `\r\r\r\r\n` append
//! defect is not copied), and input rows must state intent/difficulty
//! because a serializer must not invent meaning.

use crate::categories::{Categories, Rules};
use crate::json::{self, Value};
use crate::template::{
    assistant_text, block_skeleton, min_long_shortfall, min_test_shortfall, reply_skeleton,
    row_all_blocks, row_block, row_shape, BatchBudget, RowShape,
};
use crate::validate::{
    jaccard_similarity, loose_row, shingles_of_sketch, sketch_turns, strict_row, truncate,
    validate_row, validate_row_with_metrics, InputRow, Issue, Row, RowMetrics,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

/// Fast deterministic hasher for the shingle-index maps: FxHash-style
/// rotate/multiply over the key bytes. The default SipHash dominated the
/// near-dup scan at 2M+ unique shingles, and these keys are local corpus
/// strings, not attacker input. Not cryptographic.
#[derive(Default)]
struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0 ^ 0x517c_c1b7_2722_0a95;
        let (chunks, rest) = bytes.as_chunks::<8>();
        for chunk in chunks {
            let word = u64::from_le_bytes(*chunk);
            h = (h.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        for &b in rest {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }
}

#[derive(Default, Clone, Copy)]
struct FastBuild;

impl std::hash::BuildHasher for FastBuild {
    type Hasher = FastHasher;
    fn build_hasher(&self) -> FastHasher {
        FastHasher(0)
    }
}

type FastMap<K, V> = HashMap<K, V, FastBuild>;

fn hash_bytes(bytes: &[u8]) -> u64 {
    use std::hash::Hasher;
    let mut h = FastHasher(0);
    h.write(bytes);
    let v = h.finish();
    v ^ (v >> 32)
}

/// No posting entry: a shingle id whose prefix list is empty.
const NO_POSTING: u32 = u32::MAX;

/// Shingle interning table built by the near-dup scan and, when the load
/// collects dedup data, handed to `add` so the door does not rebuild it.
/// The keys live in one owned byte arena and the table is a small
/// open-addressed slot array, so the index can be moved freely (it
/// borrows nothing from the per-row sets) and `add` can look up a
/// candidate shingle without copying or borrowing strings. The prefix
/// posting lists the scan already built live here too: shingle id ->
/// base row indexes that carry that shingle in their prefix.
#[derive(Debug)]
pub struct ShingleIndex {
    arena: Vec<u8>,
    spans: Vec<(u32, u32)>,
    slots: Vec<u32>,
    df: Vec<u32>,
    /// Prefix postings as a flat linked list per shingle id: `head` is
    /// the first entry (or `NO_POSTING`), and an entry is a row index in
    /// `row` plus the next entry in `next`. One `Vec` per shingle id
    /// meant one heap allocation per distinct prefix shingle.
    head: Vec<u32>,
    next: Vec<u32>,
    row: Vec<u32>,
}

impl ShingleIndex {
    fn empty() -> Self {
        ShingleIndex {
            arena: Vec::new(),
            spans: Vec::new(),
            slots: vec![0; 16],
            df: Vec::new(),
            head: Vec::new(),
            next: Vec::new(),
            row: Vec::new(),
        }
    }

    fn with_tokens(total_tokens: usize) -> Self {
        // Unique shingles run near half the token total. A slot array
        // about 1.5x that estimate keeps the load factor near 0.5
        // without the power-of-two jump to twice the size.
        let estimate = total_tokens / 2 + 16;
        let slots_len = ((estimate * 3) / 2).next_power_of_two().max(16);
        ShingleIndex {
            arena: Vec::new(),
            spans: Vec::with_capacity(estimate),
            slots: vec![0; slots_len],
            df: Vec::with_capacity(estimate),
            head: Vec::with_capacity(estimate),
            next: Vec::new(),
            row: Vec::new(),
        }
    }

    fn grow(&mut self) {
        let new_len = (self.slots.len() * 2).max(16);
        let mut slots = vec![0u32; new_len];
        let mask = new_len - 1;
        for (id, &(off, len)) in self.spans.iter().enumerate() {
            let bytes = &self.arena[off as usize..off as usize + len as usize];
            let mut pos = hash_bytes(bytes) as usize & mask;
            while slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            slots[pos] = id as u32 + 1;
        }
        self.slots = slots;
    }

    fn intern(&mut self, s: &str) -> u32 {
        if (self.spans.len() + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let bytes = s.as_bytes();
        let mask = self.slots.len() - 1;
        let mut pos = hash_bytes(bytes) as usize & mask;
        loop {
            let entry = self.slots[pos];
            if entry == 0 {
                let id = self.spans.len() as u32;
                let start = self.arena.len();
                self.arena.extend_from_slice(bytes);
                self.spans.push((start as u32, bytes.len() as u32));
                self.df.push(0);
                self.head.push(NO_POSTING);
                self.slots[pos] = id + 1;
                return id;
            }
            let id = entry - 1;
            let (off, len) = self.spans[id as usize];
            if len as usize == bytes.len()
                && &self.arena[off as usize..off as usize + len as usize] == bytes
            {
                return id;
            }
            pos = (pos + 1) & mask;
        }
    }

    /// Interned id of a shingle, or `None` when the corpus has never
    /// seen it (then it cannot share a posting list with any base row).
    pub fn get(&self, s: &str) -> Option<u32> {
        let bytes = s.as_bytes();
        let mask = self.slots.len() - 1;
        let mut pos = hash_bytes(bytes) as usize & mask;
        loop {
            let entry = self.slots[pos];
            if entry == 0 {
                return None;
            }
            let id = entry - 1;
            let (off, len) = self.spans[id as usize];
            if len as usize == bytes.len()
                && &self.arena[off as usize..off as usize + len as usize] == bytes
            {
                return Some(id);
            }
            pos = (pos + 1) & mask;
        }
    }
}

#[derive(Debug, Clone)]
pub struct CorpusRow {
    pub row: Row,
    pub file: String,
    pub line: usize,
    pub valid: bool,
}

/// One valid row's dedup data for the append door: the row id, the
/// conversation sketch and its shingle count. The load builds it only
/// when the caller asks, so read-only commands do not pay for it. The
/// shingle set itself is cut from the sketch on demand for the few
/// rows that become near-dup partners of a candidate.
#[derive(Debug)]
pub struct DedupRow {
    pub id: String,
    pub sketch: String,
    pub shingle_count: usize,
}

#[derive(Debug)]
pub struct LoadResult {
    pub rows: Vec<CorpusRow>,
    pub counts: BTreeMap<String, usize>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub categories: Option<Categories>,
    /// Per-valid-row dedup data (same order as `rows` filtered to valid
    /// rows). `Some` only for `load_corpus_with_prebuilt`, `None` for
    /// `load_corpus`.
    pub dedup_rows: Option<Vec<DedupRow>>,
    /// Interned shingle index and prefix postings built by the near-dup
    /// scan, kept for the append door only when `dedup_at_append` is on.
    pub dedup_index: Option<ShingleIndex>,
}

pub fn categories_path(dir: &Path) -> PathBuf {
    dir.join("categories.json")
}

pub fn load_categories(dir: &Path) -> Result<Option<Categories>, String> {
    let path = categories_path(dir);
    if !path.is_file() {
        return Ok(None);
    }
    let (cats, _raw) = crate::categories::load_file(&path)?;
    Ok(Some(cats))
}

fn fmt_issue(file: &str, line: usize, id: &str, issue: &Issue) -> String {
    format!("{file}:{line} {id} {}: {}", issue.code, issue.detail)
}

/// Load every category file, run per-row law and corpus-wide checks.
pub fn load_corpus(dir: &Path) -> Result<LoadResult, String> {
    load_corpus_inner(dir, false)
}

/// Load the corpus and also keep the per-row dedup data (conversation
/// shingle sets and sketches) that `add` needs to build its index, so
/// the door does not shingle every row a second time. Read-only commands
/// call `load_corpus` and pay nothing for it.
pub fn load_corpus_with_prebuilt(dir: &Path) -> Result<LoadResult, String> {
    load_corpus_inner(dir, true)
}

fn load_corpus_inner(dir: &Path, collect_dedup: bool) -> Result<LoadResult, String> {
    if !dir.is_dir() {
        return Err(format!("{} is not a directory", dir.display()));
    }
    let categories = load_categories(dir)?;
    let rules: Rules = categories
        .as_ref()
        .map(|c| c.rules.clone())
        .unwrap_or_default();

    let mut errors: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut rows: Vec<CorpusRow> = Vec::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();

    // (file name, expected slug, cat def) triples to read.
    let mut plan: Vec<(String, Option<String>)> = Vec::new();
    if let Some(cats) = &categories {
        for c in &cats.categories {
            counts.insert(c.name.clone(), 0);
            plan.push((c.file.clone(), Some(c.name.clone())));
        }
        // Flat-structure law: no stray jsonl files in english/.
        let known: BTreeSet<String> = cats.categories.iter().map(|c| c.file.clone()).collect();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.ends_with(".jsonl") && !known.contains(&name) {
                    errors.push(format!("{name}: unknown_file (not in categories.json)"));
                }
            }
        }
    } else {
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut names: Vec<String> = entries
                .flatten()
                .map(|e| e.file_name().to_string_lossy().to_string())
                .filter(|n| n.ends_with(".jsonl"))
                .collect();
            names.sort();
            for name in names {
                let slug = name.trim_end_matches(".jsonl").to_string();
                plan.push((name, Some(slug)));
            }
        }
    }

    let mut file_results: Vec<FileLoadResult> = Vec::with_capacity(plan.len());
    let worker_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(plan.len())
        .min(8);
    if worker_count >= 2 && plan.len() >= 4 {
        let chunks: Vec<&[(String, Option<String>)]> = {
            let step = plan.len().div_ceil(worker_count);
            plan.chunks(step).collect()
        };
        let chunk_results: Vec<Vec<FileLoadResult>> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunks
                .into_iter()
                .map(|chunk| {
                    let cat_ref = categories.as_ref();
                    let rules_ref = &rules;
                    scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|(file, slug)| {
                                load_one_file(dir, file, slug.as_deref(), cat_ref, rules_ref)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("file load worker panicked"))
                .collect()
        });
        for chunk in chunk_results {
            file_results.extend(chunk);
        }
    } else {
        for (file, slug) in &plan {
            file_results.push(load_one_file(
                dir,
                file,
                slug.as_deref(),
                categories.as_ref(),
                &rules,
            ));
        }
    }

    let mut metrics: Vec<RowMetrics> = Vec::new();
    for res in file_results {
        errors.extend(res.errors);
        warnings.extend(res.warnings);
        if let Some(slug) = res.slug {
            if let Some(count) = counts.get_mut(slug.as_str()) {
                *count += res.count;
            }
        }
        rows.extend(res.rows);
        metrics.extend(res.metrics);
    }

    // Code-field execution checks (rust domain): pass rows must be
    // fmt+rustc clean, reject rows must not be. Results are cached per
    // distinct snippet within this load.
    if rules.code_enabled {
        let coded: Vec<&CorpusRow> = rows
            .iter()
            .filter(|r| r.valid && r.row.code.is_some())
            .collect();
        if !coded.is_empty() {
            if !crate::rust_check::tools_available() {
                errors.push(
                    "code_tool_missing: rustfmt/rustc not on PATH; code fields cannot be checked"
                        .to_string(),
                );
            } else {
                let mut cache: HashMap<String, Result<(), String>> = HashMap::new();
                for r in coded {
                    let code = r.row.code.clone().expect("code checked above");
                    let result = match cache.get(&code) {
                        Some(cached) => cached.clone(),
                        None => {
                            let fresh =
                                crate::rust_check::check_code_value(&code, &rules.code_edition);
                            cache.insert(code.clone(), fresh.clone());
                            fresh
                        }
                    };
                    let expect_pass = r.row.code_check.as_deref() != Some("reject");
                    let at = format!("{}:{} {}", r.file, r.line, r.row.id);
                    match (expect_pass, &result) {
                        (true, Err(e)) => {
                            let first = e.lines().next().unwrap_or("code check failed");
                            errors.push(format!("{at} code_check_failed: {first}"));
                        }
                        (false, Ok(())) => errors.push(format!(
                            "{at} code_check_mismatch: declared reject but snippet is fmt+rustc clean"
                        )),
                        _ => {}
                    }
                }
            }
        }
    }

    let (dedup_rows, dedup_index) = corpus_checks(
        &rows,
        &metrics,
        &rules,
        categories.as_ref(),
        collect_dedup,
        &mut errors,
        &mut warnings,
    );
    Ok(LoadResult {
        rows,
        counts,
        errors,
        warnings,
        categories,
        dedup_rows,
        dedup_index,
    })
}

struct FileLoadResult {
    slug: Option<String>,
    count: usize,
    rows: Vec<CorpusRow>,
    metrics: Vec<RowMetrics>,
    errors: Vec<String>,
    warnings: Vec<String>,
}

fn load_one_file(
    dir: &Path,
    file: &str,
    slug: Option<&str>,
    categories: Option<&Categories>,
    rules: &Rules,
) -> FileLoadResult {
    let mut res = FileLoadResult {
        slug: slug.map(ToString::to_string),
        count: 0,
        rows: Vec::new(),
        metrics: Vec::new(),
        errors: Vec::new(),
        warnings: Vec::new(),
    };
    let path = dir.join(file);
    if !path.is_file() {
        if categories.is_some() {
            res.errors
                .push(format!("{file}: missing_file (run pipeline init)"));
        }
        return res;
    }
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            res.errors.push(format!("{file}: cannot read: {e}"));
            return res;
        }
    };
    if text.starts_with('\u{FEFF}') {
        res.errors.push(format!(
            "{file}:1 bom (file must not start with a byte-order mark)"
        ));
    }
    // Hand-edit edge cases (finders, not errors): CRLF endings from
    // Windows editors, and a missing final newline from a torn or
    // truncated write. Both read fine today and bite later.
    if text.contains("\r\n") {
        res.warnings.push(format!(
            "{file} crlf_line_endings: file has CRLF endings (repo standard is LF)"
        ));
    }
    if !text.is_empty() && !text.ends_with('\n') {
        res.warnings.push(format!(
            "{file} missing_final_newline: file does not end with a newline"
        ));
    }
    let cat_def = categories.and_then(|cats| slug.and_then(|s| cats.find(s)));
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            res.errors.push(format!("{file}:{line_no} - blank_line"));
            continue;
        }
        let value = match json::parse(line) {
            Ok(v) => v,
            Err(e) => {
                res.errors.push(format!("{file}:{line_no} - bad_json: {e}"));
                continue;
            }
        };
        let row = match strict_row(value) {
            Ok(r) => r,
            Err(issues) => {
                for issue in &issues {
                    res.errors.push(fmt_issue(file, line_no, "-", issue));
                }
                continue;
            }
        };
        let (row_errors, row_warnings, row_metrics) =
            validate_row_with_metrics(&row, slug, cat_def, rules);
        for w in &row_warnings {
            res.warnings.push(fmt_issue(file, line_no, &row.id, w));
        }
        let valid = row_errors.is_empty();
        for e in &row_errors {
            res.errors.push(fmt_issue(file, line_no, &row.id, e));
        }
        res.count += 1;
        res.rows.push(CorpusRow {
            row,
            file: file.to_string(),
            line: line_no,
            valid,
        });
        res.metrics.push(row_metrics);
    }
    res
}

/// Near-duplicate pairs over shingle sets, via a prefix-filtered inverted
/// index (an exact All-Pairs filter): Jaccard above `threshold` implies
/// `shared > t * max(len_a, len_b)` (the union is at least the larger set),
/// so the two sets share more than `t * len_a` and more than `t * len_b`
/// shingles. Each set is therefore indexed only on its rarest
/// `len - floor(t * len)` shingles. Any pair above the gate shares at
/// least one of those; the exact Jaccard is then computed over the full
/// sets. No pair is missed and none is reported that the old pairwise
/// scan would not report. Shingles are interned to integer ids once, so
/// posting lists and the Jaccard merge are integer work, not string work.
/// The length-ratio precheck stays as it was: similarity can never exceed
/// min/max. Output sorted by (i, j) so reports are deterministic.
#[cfg(test)]
fn near_dup_pairs(sets: &[BTreeSet<String>], threshold: f64) -> Vec<(usize, usize, f64)> {
    near_dup_scan(sets, threshold, false).0
}

/// The scan behind `near_dup_pairs`, kept as a test over explicit
/// shingle sets. Production callers intern straight from the sketches.
#[cfg(test)]
fn near_dup_scan(
    sets: &[BTreeSet<String>],
    threshold: f64,
    keep_index: bool,
) -> (Vec<(usize, usize, f64)>, Option<ShingleIndex>) {
    if threshold.is_nan() || threshold >= 1.0 {
        // similarity is at most 1.0, so nothing can exceed it
        return (Vec::new(), keep_index.then(ShingleIndex::empty));
    }
    let threshold = threshold.max(0.0);
    // Intern each shingle and count in how many sets it appears (df).
    let total_tokens: usize = sets.iter().map(BTreeSet::len).sum();
    let mut index = ShingleIndex::with_tokens(total_tokens);
    let mut rows: Vec<Vec<u32>> = Vec::with_capacity(sets.len());
    for set in sets {
        let mut v: Vec<u32> = Vec::with_capacity(set.len());
        for sh in set {
            let id = index.intern(sh);
            index.df[id as usize] += 1;
            v.push(id);
        }
        v.sort_unstable(); // unique already: the input is a set
        rows.push(v);
    }
    near_dup_finish(index, rows, threshold, keep_index)
}

/// Number of shingles a normalized sketch produces at this size.
fn shingle_count(sk: &str, size: usize) -> usize {
    if sk.is_empty() {
        return 0;
    }
    let size = size.max(1);
    let words = sk.bytes().filter(|&b| b == b' ').count() + 1;
    if words <= size {
        words
    } else {
        words - size + 1
    }
}

/// Near-duplicate scan over row sketches. Shingles are cut out of the
/// sketch as slices and interned directly, so no per-shingle String or
/// tree node is built. When `keep_index` is true it also returns the
/// interned shingle table and the prefix posting lists it built, so
/// the append door can reuse them instead of rebuilding its own index.
fn near_dup_scan_sketches(
    sketches: &[String],
    shingle_size: usize,
    threshold: f64,
    keep_index: bool,
) -> (Vec<(usize, usize, f64)>, Option<ShingleIndex>) {
    if threshold.is_nan() || threshold >= 1.0 {
        // similarity is at most 1.0, so nothing can exceed it
        return (Vec::new(), keep_index.then(ShingleIndex::empty));
    }
    let threshold = threshold.max(0.0);
    let size = shingle_size.max(1);
    let total_tokens: usize = sketches.iter().map(|sk| shingle_count(sk, size)).sum();
    let mut index = ShingleIndex::with_tokens(total_tokens);
    let mut rows: Vec<Vec<u32>> = Vec::with_capacity(sketches.len());
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for sk in sketches {
        spans.clear();
        let mut at = 0usize;
        while at < sk.len() {
            let start = at;
            match sk[at..].find(' ') {
                Some(off) => {
                    at += off;
                    spans.push((start, at));
                    at += 1;
                }
                None => {
                    spans.push((start, sk.len()));
                    at = sk.len();
                }
            }
        }
        let mut v: Vec<u32> = Vec::with_capacity(if spans.len() <= size {
            spans.len()
        } else {
            spans.len() - size + 1
        });
        if spans.len() <= size {
            for &(s, e) in &spans {
                v.push(index.intern(&sk[s..e]));
            }
        } else {
            for w in spans.windows(size) {
                let s = w[0].0;
                let e = w[w.len() - 1].1;
                v.push(index.intern(&sk[s..e]));
            }
        }
        v.sort_unstable();
        v.dedup();
        for &id in &v {
            index.df[id as usize] += 1;
        }
        rows.push(v);
    }
    near_dup_finish(index, rows, threshold, keep_index)
}

fn near_dup_finish(
    mut index: ShingleIndex,
    rows: Vec<Vec<u32>>,
    threshold: f64,
    keep_index: bool,
) -> (Vec<(usize, usize, f64)>, Option<ShingleIndex>) {
    // Prefixes: the rarest shingles first, ties by id for determinism.
    let mut prefixes: Vec<Vec<u32>> = Vec::with_capacity(rows.len());
    for row in &rows {
        let len = row.len();
        if len == 0 {
            prefixes.push(Vec::new());
            continue;
        }
        let mut tokens = row.clone();
        let keep = len - (threshold * len as f64).floor() as usize;
        if keep < len {
            tokens.select_nth_unstable_by(keep, |a, b| {
                index.df[*a as usize]
                    .cmp(&index.df[*b as usize])
                    .then_with(|| a.cmp(b))
            });
            tokens.truncate(keep);
        }
        prefixes.push(tokens);
    }
    // Dense posting lists by shingle id (a sparsely filled hash map
    // here was slower than the flat table at this size). The lists stay
    // inside `index`, so the append door gets them for free.
    let mut seen = vec![0usize; rows.len()];
    let mut stamp = 0usize;
    let mut touched: Vec<usize> = Vec::new();
    let mut out: Vec<(usize, usize, f64)> = Vec::new();
    for (j, prefix) in prefixes.iter().enumerate() {
        stamp += 1;
        for &sh in prefix {
            let mut entry = index.head[sh as usize];
            while entry != NO_POSTING {
                let i = index.row[entry as usize] as usize;
                if seen[i] != stamp {
                    seen[i] = stamp;
                    touched.push(i);
                }
                entry = index.next[entry as usize];
            }
        }
        for &i in &touched {
            let (a, b) = (&rows[i], &rows[j]);
            let (la, lb) = (a.len(), b.len());
            let (mn, mx) = (la.min(lb), la.max(lb));
            if mx == 0 || (mn as f64) <= threshold * (mx as f64) {
                continue; // similarity cannot exceed min/max
            }
            // Sorted id lists: count the shared ids with one merge walk.
            // Jaccard above the gate needs more than `need` shared ids,
            // so stop as soon as even a perfect match of the elements
            // left cannot reach it. A pair that can pass never stops
            // early, so the result is the same.
            let need = (threshold * (la + lb) as f64 / (1.0 + threshold)).floor() as usize + 1;
            let mut common = 0usize;
            let (mut x, mut y) = (0usize, 0usize);
            while x < la && y < lb {
                if common + (la - x).min(lb - y) < need {
                    break;
                }
                if a[x] < b[y] {
                    x += 1;
                } else if a[x] > b[y] {
                    y += 1;
                } else {
                    common += 1;
                    x += 1;
                    y += 1;
                }
            }
            let sim = common as f64 / (la + lb - common) as f64;
            if sim > threshold {
                out.push((i, j, sim));
            }
        }
        touched.clear();
        for &sh in prefix {
            let entry = index.row.len() as u32;
            index.row.push(j as u32);
            index.next.push(index.head[sh as usize]);
            index.head[sh as usize] = entry;
        }
    }
    out.sort_by_key(|(i, j, _)| (*i, *j));
    (out, keep_index.then_some(index))
}

/// Candidate-side prefix filter over a loaded index: the rarest
/// `len - floor(t * len)` shingles of the candidate in the same (df, id)
/// order the corpus scan used, then the base rows whose prefixes carry
/// one of them. A shingle the corpus has never seen cannot be shared,
/// so it sorts first (df 0) and probes nothing. Any base row above the
/// gate is found (the prefix theorem), and the caller still computes
/// the exact Jaccard over the full sets before it reports a duplicate.
fn prefix_partners(
    index: &ShingleIndex,
    set: &BTreeSet<String>,
    threshold: f64,
    partners: &mut BTreeSet<usize>,
) {
    if threshold.is_nan() || threshold >= 1.0 || set.is_empty() {
        return;
    }
    let threshold = threshold.max(0.0);
    let mut tokens: Vec<(u32, u32)> = set
        .iter()
        .map(|sh| match index.get(sh) {
            Some(id) => (index.df[id as usize], id),
            None => (0, u32::MAX),
        })
        .collect();
    tokens.sort_unstable();
    let keep = set.len() - (threshold * set.len() as f64).floor() as usize;
    for &(_, id) in tokens.iter().take(keep) {
        if id != u32::MAX {
            let mut entry = index.head[id as usize];
            while entry != NO_POSTING {
                partners.insert(index.row[entry as usize] as usize);
                entry = index.next[entry as usize];
            }
        }
    }
}

/// Corpus-wide checks. Returns the per-row dedup data (id, conversation
/// shingle set, sketch) when `collect_dedup` is true; the sets are the
/// ones the near-duplicate law already built, moved rather than cloned.
fn corpus_checks(
    rows: &[CorpusRow],
    metrics: &[RowMetrics],
    rules: &Rules,
    categories: Option<&Categories>,
    collect_dedup: bool,
    errors: &mut Vec<String>,
    warnings: &mut Vec<String>,
) -> (Option<Vec<DedupRow>>, Option<ShingleIndex>) {
    enum Seen<T> {
        One(T),
        Many(Vec<T>),
    }

    let mut valid: Vec<&CorpusRow> = Vec::with_capacity(rows.len());
    let mut valid_metrics: Vec<RowMetrics> = Vec::with_capacity(rows.len());
    for (r, m) in rows.iter().zip(metrics) {
        if r.valid {
            valid.push(r);
            valid_metrics.push(*m);
        }
    }

    // Duplicate ids. Most ids are unique, so hold borrowed (file, line)
    // until a second row shares the id.
    let mut by_id: FastMap<&str, Seen<(&str, usize)>> =
        FastMap::with_capacity_and_hasher(valid.len(), FastBuild);
    for r in &valid {
        let loc = (r.file.as_str(), r.line);
        match by_id.entry(r.row.id.as_str()) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(Seen::One(loc));
            }
            std::collections::hash_map::Entry::Occupied(mut o) => match o.get_mut() {
                Seen::One(first) => {
                    let first = *first;
                    *o.get_mut() = Seen::Many(vec![first, loc]);
                }
                Seen::Many(locs) => locs.push(loc),
            },
        }
    }
    let mut dup_ids: Vec<(&str, Vec<String>)> = by_id
        .into_iter()
        .filter_map(|(id, seen)| match seen {
            Seen::One(_) => None,
            Seen::Many(locs) => Some((
                id,
                locs.into_iter()
                    .map(|(f, l)| format!("{f}:{l}"))
                    .collect::<Vec<_>>(),
            )),
        })
        .collect();
    dup_ids.sort();
    for (id, locs) in dup_ids {
        errors.push(format!(
            "duplicate_id: {id} at {}",
            locs.iter().take(4).cloned().collect::<Vec<_>>().join(", ")
        ));
    }

    // One normalized pass per row: the sketch feeds exact-duplicate
    // detection, the near-dup scan and the append door's dedup data.
    let mut sketches: Vec<String> = Vec::with_capacity(valid.len());
    for r in &valid {
        sketches.push(sketch_turns(&r.row.turns));
    }

    // Exact duplicate conversations (normalized sketch). Most sketches
    // are unique, so the map holds one borrowed id until a second row
    // shares the sketch; no id or list is cloned for unique rows.
    let mut by_sketch: FastMap<&str, Seen<&str>> =
        FastMap::with_capacity_and_hasher(valid.len(), FastBuild);
    for (r, sk) in valid.iter().zip(&sketches) {
        let id = r.row.id.as_str();
        match by_sketch.entry(sk.as_str()) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(Seen::One(id));
            }
            std::collections::hash_map::Entry::Occupied(mut o) => match o.get_mut() {
                Seen::One(first) => {
                    let first = *first;
                    *o.get_mut() = Seen::Many(vec![first, id]);
                }
                Seen::Many(ids) => ids.push(id),
            },
        }
    }
    let mut dup_sketch: Vec<&Vec<&str>> = by_sketch
        .values()
        .filter_map(|seen| match seen {
            Seen::One(_) => None,
            Seen::Many(ids) => Some(ids),
        })
        .collect();
    dup_sketch.sort();
    for ids in dup_sketch {
        errors.push(format!(
            "duplicate_conversation: {} share one normalized conversation",
            ids.iter().take(4).copied().collect::<Vec<_>>().join(", ")
        ));
    }

    // Near duplicates: N-shingle Jaccard over the whole corpus. Pairs are
    // errors when dedup_at_append is on (the current contract), visible
    // warnings when it is off.
    let near_sink: &mut Vec<String> = if rules.dedup_at_append {
        errors
    } else {
        warnings
    };
    let keep_index = collect_dedup && rules.dedup_at_append;
    let (pairs, dedup_index) = near_dup_scan_sketches(
        &sketches,
        rules.shingle_size,
        rules.near_dup_similarity,
        keep_index,
    );
    for (i, j, sim) in pairs {
        near_sink.push(format!(
            "near_duplicate: {} ({}) ~ {} ({}) similarity {sim:.2} > {}",
            valid[i].row.id,
            valid[i].file,
            valid[j].row.id,
            valid[j].file,
            rules.near_dup_similarity
        ));
    }
    // Dedup data for the append door: hand over the sketches just built.
    // Ordered like `valid`, so it lines up with `rows` filtered to valid
    // rows.
    let dedup_rows = if collect_dedup {
        Some(
            valid
                .iter()
                .zip(sketches)
                .map(|(r, sk)| DedupRow {
                    id: r.row.id.clone(),
                    shingle_count: shingle_count(&sk, rules.shingle_size),
                    sketch: sk,
                })
                .collect(),
        )
    } else {
        None
    };

    // Repeated assistant replies (templating finder). Borrowed keys
    // and ids avoid cloning every unique reply in the corpus.
    let mut reply_counts: FastMap<&str, Seen<&str>> =
        FastMap::with_capacity_and_hasher(valid.len(), FastBuild);
    for r in &valid {
        let id = r.row.id.as_str();
        for (role, text) in &r.row.turns {
            if role == "assistant" {
                match reply_counts.entry(text.as_str()) {
                    std::collections::hash_map::Entry::Vacant(v) => {
                        v.insert(Seen::One(id));
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => match o.get_mut() {
                        Seen::One(first) => {
                            let first = *first;
                            *o.get_mut() = Seen::Many(vec![first, id]);
                        }
                        Seen::Many(ids) => ids.push(id),
                    },
                }
            }
        }
    }
    let mut repeats: Vec<(&str, Vec<&str>)> = reply_counts
        .into_iter()
        .filter_map(|(text, seen)| match seen {
            Seen::One(_) => None,
            Seen::Many(ids) => Some((text, ids)),
        })
        .collect();
    repeats.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(b.0)));
    for (text, ids) in repeats.iter().take(20) {
        warnings.push(format!(
            "repeated_reply: x{} {:?} (first in {})",
            ids.len(),
            truncate(text, 60),
            ids[0]
        ));
    }

    // Per-category finders.
    let mut by_cat: BTreeMap<&str, Vec<(&CorpusRow, RowMetrics)>> = BTreeMap::new();
    for (r, &m) in valid.iter().zip(&valid_metrics) {
        by_cat
            .entry(r.row.category.as_str())
            .or_default()
            .push((r, m));
    }
    for (slug, group) in &by_cat {
        if (group.len() as i64) < rules.min_rows_for_frame_check {
            continue;
        }
        // Opener concentration: first two words of the first user turn.
        // The key is built in one scratch string, so a row whose opener
        // already exists costs no allocation.
        let mut openers: HashMap<String, usize> = HashMap::new();
        let mut key = String::new();
        for (r, _) in group {
            if let Some((_, first)) = r.row.turns.first() {
                key.clear();
                for (i, w) in first.split_whitespace().take(2).enumerate() {
                    if i > 0 {
                        key.push(' ');
                    }
                    for ch in w.trim_matches(|c: char| !c.is_ascii_alphanumeric()).chars() {
                        key.push(ch.to_ascii_lowercase());
                    }
                }
                match openers.get_mut(key.as_str()) {
                    Some(count) => *count += 1,
                    None => {
                        openers.insert(key.clone(), 1);
                    }
                }
            }
        }
        // Largest count wins; ties break on the opener text so the
        // report never depends on HashMap iteration order.
        if let Some((opener, count)) = openers
            .iter()
            .min_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)))
        {
            let share = *count as f64 / group.len() as f64;
            if share > rules.opener_share_ceiling {
                warnings.push(format!(
                    "{slug} opener_concentration: {opener:?} opens {:.0}% of {slug} (ceiling {:.0}%)",
                    share * 100.0,
                    rules.opener_share_ceiling * 100.0
                ));
            }
        }
        // Mean assistant words outside the band, and zero-overlap rate,
        // reused from `validate_row_with_metrics` (no second prose/echo pass).
        let mut total = 0usize;
        let mut n_turns = 0usize;
        let mut zero = 0usize;
        for (_, m) in group {
            total += m.assistant_words;
            n_turns += m.assistant_turns;
            if m.zero_overlap {
                zero += 1;
            }
        }
        if n_turns > 0 {
            let mean = total as f64 / n_turns as f64;
            if mean < rules.assistant_words_min as f64 || mean > rules.assistant_words_max as f64 {
                warnings.push(format!(
                    "{slug} reply_word_drift: mean assistant reply {mean:.1} words (band {}..{})",
                    rules.assistant_words_min, rules.assistant_words_max
                ));
            }
        }
        let zr = zero as f64 / group.len() as f64;
        if zr > rules.zero_overlap_ceiling {
            warnings.push(format!(
                "{slug} zero_overlap_rate: {:.0}% of rows share no content word with the reply (ceiling {:.0}%)",
                zr * 100.0,
                rules.zero_overlap_ceiling * 100.0
            ));
        }
        // Difficulty mix (validator centre 3 easy / 3 medium / 2 hard; the
        // rust lane asks new rows for 2/3/3 or harder, inside the window).
        let mut diff_counts = [0usize; 3];
        for (r, _) in group {
            match r.row.difficulty.as_str() {
                "easy" => diff_counts[0] += 1,
                "medium" => diff_counts[1] += 1,
                "hard" => diff_counts[2] += 1,
                _ => {}
            }
        }
        for (idx, (label, want)) in [("easy", 0.375), ("medium", 0.375), ("hard", 0.25)]
            .into_iter()
            .enumerate()
        {
            let share = diff_counts[idx] as f64 / group.len() as f64;
            if (share - want).abs() > 0.25 {
                warnings.push(format!(
                    "{slug} difficulty_mix: {label} is {:.0}% (target {:.0}%, tolerance 25 pts)",
                    share * 100.0,
                    want * 100.0
                ));
            }
        }
        // Intent mix: close to even across the category's intents.
        if let Some(def) = categories.and_then(|cats| cats.find(slug)) {
            if group.len() >= 2 * def.intents.len().max(5) {
                let mut intent_counts: HashMap<&str, usize> = HashMap::new();
                for (r, _) in group {
                    *intent_counts.entry(r.row.intent.as_str()).or_insert(0) += 1;
                }
                let even = 1.0 / def.intents.len() as f64;
                for intent in &def.intents {
                    let share = *intent_counts.get(intent.as_str()).unwrap_or(&0) as f64
                        / group.len() as f64;
                    if share > 2.5 * even {
                        warnings.push(format!(
                            "{slug} intent_skew: {intent} is {:.0}% of rows (even would be {:.0}%)",
                            share * 100.0,
                            even * 100.0
                        ));
                    }
                }
            }
        }
    }

    // Empty categories (scaffold state): one summary warning, not 100 lines.
    if let Some(cats) = categories {
        let empty: Vec<&str> = cats
            .categories
            .iter()
            .filter(|c| !by_cat.contains_key(c.name.as_str()))
            .map(|c| c.name.as_str())
            .collect();
        if !empty.is_empty() {
            warnings.push(format!(
                "empty_categories: {} of {} categories have no rows yet: {}",
                empty.len(),
                cats.categories.len(),
                empty
                    .iter()
                    .take(12)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    (dedup_rows, dedup_index)
}

pub fn serialize_row(row: &Row) -> String {
    let turns: Vec<Value> = row
        .turns
        .iter()
        .map(|(role, text)| {
            Value::Obj(vec![
                ("role".to_string(), Value::Str(role.clone())),
                ("text".to_string(), Value::Str(text.clone())),
            ])
        })
        .collect();
    let mut pairs = vec![
        ("id".to_string(), Value::Str(row.id.clone())),
        ("category".to_string(), Value::Str(row.category.clone())),
        ("intent".to_string(), Value::Str(row.intent.clone())),
        ("difficulty".to_string(), Value::Str(row.difficulty.clone())),
        ("turns".to_string(), Value::Arr(turns)),
    ];
    if let Some(s) = &row.system {
        pairs.push(("system".to_string(), Value::Str(s.clone())));
    }
    if let Some(t) = &row.thinking {
        pairs.push(("thinking".to_string(), Value::Str(t.clone())));
    }
    if let Some(c) = &row.code {
        pairs.push(("code".to_string(), Value::Str(c.clone())));
    }
    if let Some(cc) = &row.code_check {
        pairs.push(("code_check".to_string(), Value::Str(cc.clone())));
    }
    if let Some(b) = &row.batch {
        pairs.push(("batch".to_string(), Value::Str(b.clone())));
    }
    json::stringify(&Value::Obj(pairs))
}

/// Prefix of the error a writer gets when it cannot get the lock in time.
pub const ERR_LOCKED_PREFIX: &str = "corpus locked: ";

/// How long a writer waits for the corpus lock before giving up. Long
/// enough that a batch queued behind a slow append still lands, short
/// enough that a wedged holder does not hang a session forever.
pub const LOCK_WAIT: Duration = Duration::from_secs(600);

/// How often a waiting writer re-checks the lock.
const LOCK_POLL: Duration = Duration::from_millis(250);

pub struct LockGuard {
    file: std::fs::File,
}

/// One OS advisory lock per corpus directory, hashed into a temp name,
/// so concurrent adds serialize while independent corpora never block
/// each other. The lock lives in the temp dir, never in `english/`:
/// agents.md allows no extra files there. The OS releases the lock when
/// the holder dies, so no stale-break logic is needed and a live holder
/// cannot be stolen from.
fn lock_path(dir: &Path) -> PathBuf {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let canonical = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let mut hasher = DefaultHasher::new();
    canonical.hash(&mut hasher);
    std::env::temp_dir().join(format!(
        "datasets-pipeline-add-{:016x}.lock",
        hasher.finish()
    ))
}

impl LockGuard {
    /// Acquire the lock, waiting for any current holder to finish.
    ///
    /// The wait is the point. A fail-fast lock forces every caller to
    /// invent its own retry loop, and those loops then race each other
    /// for the same lock: the lander slept 15s, `scrape` slept 10s, and
    /// ad hoc shell loops slept on their own schedule. Blocking here
    /// serializes every writer through one implementation instead, so
    /// queueing a batch needs no cooperation between agents.
    pub fn acquire(dir: &Path) -> Result<LockGuard, String> {
        LockGuard::acquire_within(dir, LOCK_WAIT)
    }

    /// Acquire with an explicit wait, for callers that must give up.
    pub fn acquire_within(dir: &Path, wait: Duration) -> Result<LockGuard, String> {
        let path = lock_path(dir);
        // No truncate on open: a waiting writer must never wipe the
        // holder's pid line, or the lock cannot name its holder at
        // exactly the moment someone needs to know who that is. The
        // stale line is cleared once we actually hold the lock.
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| format!("cannot open lock {}: {e}", path.display()))?;
        let deadline = Instant::now() + wait;
        loop {
            match f.try_lock() {
                Ok(()) => break,
                Err(std::fs::TryLockError::WouldBlock) => {
                    if Instant::now() >= deadline {
                        // The holder line is best effort: on Windows an
                        // exclusive lock also blocks reads through other
                        // handles, so it is often unreadable while the
                        // lock is live. It is still worth printing when
                        // it can be read, and worth writing for the
                        // post-crash case.
                        let holder = std::fs::read_to_string(&path)
                            .ok()
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                        let holder = match holder {
                            Some(pid) => format!(" (last holder: {pid})"),
                            None => String::new(),
                        };
                        return Err(format!(
                            "{ERR_LOCKED_PREFIX}{} stayed locked for {}s{holder} (another pipeline add is running)",
                            path.display(),
                            wait.as_secs()
                        ));
                    }
                    std::thread::sleep(LOCK_POLL);
                }
                Err(std::fs::TryLockError::Error(e)) => {
                    return Err(format!("cannot lock {}: {e}", path.display()));
                }
            }
        }
        let secs = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        // We own the lock now, so the previous holder's line is stale.
        let _ = f.set_len(0);
        let _ = f.seek(SeekFrom::Start(0));
        let _ = writeln!(f, "{} {secs}", std::process::id());
        Ok(LockGuard { file: f })
    }
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        // Unlock, but never delete the lock file: unlinking races
        // with a successor that already opened the old inode, and
        // two processes can then each believe they hold the lock.
        // A stale empty file in temp is harmless.
        let _ = self.file.unlock();
    }
}

pub struct ParsedInput {
    pub rows: Vec<InputRow>,
    /// 1-based row number of each parsed row in the input file. Reports
    /// use it instead of the position in `rows`, so a malformed row in
    /// the middle of a batch does not shift every later row number.
    pub row_numbers: Vec<usize>,
    pub errors: Vec<String>,
}

/// Read an add batch file: JSON array, {"rows": [...]}, one object, or JSONL.
pub fn parse_input_file(path: &Path, slug: &str) -> Result<ParsedInput, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let trimmed = text.trim();
    let mut values: Vec<Value> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    match json::parse(trimmed) {
        Ok(Value::Arr(items)) => values = items,
        Ok(v @ Value::Obj(_)) => {
            if let Some(rows) = v.get("rows").and_then(Value::as_arr) {
                values = rows.clone();
            } else {
                values = vec![v];
            }
        }
        Ok(_) => errors.push("input must be a JSON array, {\"rows\": [...]}, or JSONL".into()),
        Err(whole_err) => {
            // Fall back to JSONL, line by line.
            let mut any = false;
            for (i, line) in text.lines().enumerate() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                any = true;
                match json::parse(line) {
                    Ok(v) => values.push(v),
                    Err(e) => errors.push(format!("line {}: bad_json: {e}", i + 1)),
                }
            }
            if !any {
                errors.push(format!(
                    "input file is empty (whole-file parse: {whole_err})"
                ));
            }
        }
    }
    let mut rows = Vec::new();
    let mut row_numbers = Vec::new();
    for (i, v) in values.iter().enumerate() {
        match loose_row(v, slug) {
            Ok(r) => {
                rows.push(r);
                row_numbers.push(i + 1);
            }
            Err(issues) => {
                for issue in &issues {
                    errors.push(format!("row {}: {}: {}", i + 1, issue.code, issue.detail));
                }
            }
        }
    }
    Ok(ParsedInput {
        rows,
        row_numbers,
        errors,
    })
}

pub struct AddReport {
    pub accepted: Vec<Row>,
    pub skipped: Vec<String>,
    pub batch: String,
    pub dry_run: bool,
}

pub struct AddOpts<'a> {
    pub by: Option<&'a str>,
    pub dry_run: bool,
    pub overlap: &'a crate::overlap::OverlapPaths,
}

fn max_id_seq(rows: &[CorpusRow], slug: &str, id_prefix: &str) -> i64 {
    let prefix = format!("{id_prefix}_{slug}_");
    rows.iter()
        .filter(|r| r.row.category == slug)
        .filter_map(|r| r.row.id.strip_prefix(&prefix))
        .filter_map(|rest| rest.parse::<i64>().ok())
        .max()
        .unwrap_or(0)
}

fn max_batch_seq(rows: &[CorpusRow]) -> i64 {
    let mut best = 0i64;
    for r in rows {
        if let Some(b) = &r.row.batch {
            let digits: String = b.chars().rev().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() {
                if let Ok(n) = digits.chars().rev().collect::<String>().parse::<i64>() {
                    best = best.max(n);
                }
            }
        }
    }
    best
}

/// One line of a gate error for the skip report: the tool's head line
/// plus the first detail line, so the author sees what to fix.
fn brief_error(error: &str) -> String {
    let head: Vec<&str> = error
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(2)
        .collect();
    if head.is_empty() {
        "code check failed".to_string()
    } else {
        head.join(" | ")
    }
}

/// True when an input row carries Rust to compile: a code field or a
/// fenced block in any turn. The gate is only built when needed, so a
/// batch with no Rust pays nothing for it.
fn input_has_rust(input: &InputRow) -> bool {
    input.code.as_deref().is_some_and(|c| !c.trim().is_empty())
        || input
            .turns
            .iter()
            .any(|(_, text)| crate::validate::has_rust_fence(text))
}

/// The one door. Validates every input row, skips failures with reasons,
/// appends the rest under lock. `--dry-run` writes nothing and takes no lock.
pub fn add_rows(
    dir: &Path,
    cats: &Categories,
    slug: &str,
    inputs: Vec<InputRow>,
    row_numbers: Option<&[usize]>,
    opts: AddOpts<'_>,
) -> Result<AddReport, String> {
    let by = opts.by;
    let dry_run = opts.dry_run;
    let cat_def = cats
        .find(slug)
        .ok_or_else(|| format!("unknown category {slug:?}"))?;
    if let Some(who) = by {
        if who.is_empty()
            || !who
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(format!("--by {who:?} must be [A-Za-z0-9_-]+"));
        }
    }
    let _guard = if dry_run {
        None
    } else {
        Some(LockGuard::acquire(dir)?)
    };
    let mut loaded = load_corpus_with_prebuilt(dir)?;
    if !loaded.errors.is_empty() {
        return Err(format!(
            "refusing to add: corpus has {} error(s); first: {}",
            loaded.errors.len(),
            loaded.errors[0]
        ));
    }
    let rules = &cats.rules;
    let overlap_refs = crate::overlap::load_refs(&loaded.rows, opts.overlap)
        .map_err(|e| format!("refusing to add: overlap gate unavailable: {e}"))?;

    // Cap: a category stops accepting rows at cap_rows (which defaults
    // to target_rows). The seeders were filling categories that were
    // already 3x-4x over target because nothing in the door read the
    // number. A cap below target can freeze one category while leaving
    // its growth target alone.
    let current_rows = loaded.counts.get(slug).copied().unwrap_or(0);
    let cap = cat_def.cap_rows;
    let target = cat_def.target_rows;
    let label = if cap == target { "target" } else { "cap" };
    if cap > 0 && current_rows as i64 >= cap {
        return Err(format!(
            "refusing to add: {slug} is at {label} ({current_rows}/{cap} rows); run `pipeline next` and fill a category that is still short"
        ));
    }
    let remaining = if cap > 0 {
        (cap - current_rows as i64).max(0) as usize
    } else {
        usize::MAX
    };

    // Batch shape: long-reply floor is a whole-batch property, checked
    // before any row is gated; the ceilings are spent row by row in
    // the loop below so the writer sees exactly which rows were skipped.
    let shapes: Vec<RowShape> = inputs
        .iter()
        .map(|r| {
            row_shape(
                &r.turns,
                r.code.as_deref(),
                rules.batch_long_reply_words as usize,
            )
        })
        .collect();
    let long_count = shapes.iter().filter(|s| s.long).count();
    if let Some(msg) = min_long_shortfall(inputs.len(), long_count, rules) {
        return Err(msg);
    }
    // Tests floor: a batch must carry its share of examples with a
    // #[test] block, so the model sees tested code as often as the law
    // says. The tests gate below runs every test it declares.
    let test_count = shapes.iter().filter(|s| s.has_tests).count();
    if let Some(msg) = min_test_shortfall(inputs.len(), test_count, rules) {
        return Err(msg);
    }
    let mut budget = BatchBudget::new(inputs.len(), rules);

    let batch_seq = max_batch_seq(&loaded.rows) + 1;
    let batch = match by {
        Some(who) => format!("{who}-{batch_seq:04}"),
        None => format!("b{batch_seq:04}"),
    };
    let mut next_seq = max_id_seq(&loaded.rows, slug, &rules.id_prefix) + 1;

    // Near-dup state. The sketches were built during load (the same
    // sketches the near-duplicate law used) and stay in `base_sets`. The
    // interned shingle table and prefix postings that the near-dup scan
    // already built come from the load as well (`dedup_index`), so the
    // door does not intern ~2M shingles again. A base row's shingle set
    // is cut from its sketch only when that row becomes a partner of a
    // candidate. Rows accepted in this batch live in `new_sets` with a
    // small owned index beside it.
    let base_rows: Vec<(String, String, usize)> = loaded
        .dedup_rows
        .take()
        .unwrap_or_default()
        .into_iter()
        .map(|d| (d.id, d.sketch, d.shingle_count))
        .collect();
    let base_len = base_rows.len();
    let dedup_index = loaded.dedup_index.take();

    // Sketch -> id for exact duplicates. Small next to the shingle
    // table, so it is built here from the loaded sketches.
    let mut sketch_map: FastMap<&str, &str> =
        FastMap::with_capacity_and_hasher(base_len, FastBuild);
    for (id, sk, _) in &base_rows {
        sketch_map.entry(sk.as_str()).or_insert(id.as_str());
    }
    // Rows accepted in this batch: owned mirrors, small by design.
    let mut new_sets: Vec<(String, BTreeSet<String>, String)> = Vec::new();
    let mut batch_index: FastMap<String, Vec<usize>> = FastMap::default();
    let mut batch_sketch: FastMap<String, String> = FastMap::default();

    // Template state: reply-skeleton and Rust-block-skeleton shingle
    // indexes over this category's rows, extended as rows are accepted.
    // The near-dup gate compares words, so a frame with swapped nouns
    // passes it; the skeleton gate compares the frame itself.
    let mut skel_sets: Vec<(String, BTreeSet<String>)> = Vec::new();
    let mut skel_index: HashMap<String, Vec<usize>> = HashMap::new();
    let mut block_sets: Vec<(String, BTreeSet<String>)> = Vec::new();
    let mut block_index: HashMap<String, Vec<usize>> = HashMap::new();
    for r in &loaded.rows {
        if !r.valid || r.row.category != slug {
            continue;
        }
        let skel = reply_skeleton(&assistant_text(&r.row.turns));
        let set = crate::template::shingles(&skel, 3);
        if !set.is_empty() {
            let idx = skel_sets.len();
            for sh in &set {
                skel_index.entry(sh.clone()).or_default().push(idx);
            }
            skel_sets.push((r.row.id.clone(), set));
        }
        if let Some(block) = row_block(&r.row.turns, r.row.code.as_deref()) {
            let set = crate::template::shingles(&block_skeleton(block), 4);
            if !set.is_empty() {
                let idx = block_sets.len();
                for sh in &set {
                    block_index.entry(sh.clone()).or_default().push(idx);
                }
                block_sets.push((r.row.id.clone(), set));
            }
        }
    }

    // Rust gate for the whole batch: one cache lock, every fenced block
    // fmt + rustc + clippy clean before its row lands. This is the only
    // compile gate the corpus gets, so nothing later needs to re-check
    // code (a failing block is refused here with its row number).
    let gate = if inputs.iter().any(input_has_rust) {
        match crate::rust_check::CodeGate::new(&rules.code_edition) {
            Ok(g) => Some(g),
            Err(e) => return Err(format!("refusing to add: {e}")),
        }
    } else {
        None
    };

    let mut accepted: Vec<Row> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    for (i, input) in inputs.iter().enumerate() {
        // The row number in the author's input file, not the position
        // among the rows that parsed. They differ when an earlier row
        // was malformed.
        let n = row_numbers
            .and_then(|ns| ns.get(i))
            .copied()
            .unwrap_or(i + 1);
        let candidate = Row {
            id: format!("{}_{slug}_{next_seq:06}", rules.id_prefix),
            category: slug.to_string(),
            intent: input.intent.clone(),
            difficulty: input.difficulty.clone(),
            batch: Some(batch.clone()),
            system: input.system.clone(),
            thinking: input.thinking.clone(),
            code: input.code.clone(),
            code_check: input.code_check.clone(),
            turns: input.turns.clone(),
        };
        let (row_errors, _row_warnings) =
            validate_row(&candidate, Some(slug), Some(cat_def), rules);
        if !row_errors.is_empty() {
            let why = row_errors
                .iter()
                .map(|e| format!("{}: {}", e.code, e.detail))
                .collect::<Vec<_>>()
                .join("; ");
            skipped.push(format!("row {n}: rejected ({why})"));
            continue;
        }
        if accepted.len() >= remaining {
            skipped.push(format!(
                "row {n}: target_reached ({slug} at {}/{} rows)",
                current_rows + accepted.len(),
                cap
            ));
            continue;
        }
        if let Some(hit) = overlap_refs.check_turns(&candidate.turns) {
            let how = if hit.exact {
                "exact".to_string()
            } else {
                format!("similarity {:.2}", hit.similarity)
            };
            skipped.push(format!(
                "row {n}: overlap_{} of {} ({how})",
                hit.kind, hit.source
            ));
            continue;
        }
        // FFI/unsafe law for new rows: only the categories named in
        // rules may cross the platform boundary, and only with a
        // SAFETY comment and tests. Landed rows keep their old law;
        // this gate judges new rows at the door, like the templates.
        if !rules.ffi_allowed_categories.is_empty() && shapes[i].has_ffi {
            if !rules.ffi_allowed_categories.iter().any(|c| c == slug) {
                skipped.push(format!(
                    "row {n}: ffi_out_of_category ({slug} may not use unsafe or extern; allowed: {})",
                    rules.ffi_allowed_categories.join(", ")
                ));
                continue;
            }
            let ffi_blocks = row_all_blocks(&candidate.turns, candidate.code.as_deref());
            if ffi_blocks
                .iter()
                .filter(|b| crate::rust_check::block_has_ffi(b))
                .any(|b| !crate::rust_check::block_has_safety_comment(b))
            {
                skipped.push(format!(
                    "row {n}: unsafe_without_safety (every FFI or unsafe block needs a // SAFETY: comment)"
                ));
                continue;
            }
            if rules.ffi_requires_tests && !shapes[i].has_tests {
                skipped.push(format!(
                    "row {n}: ffi_without_tests (FFI and unsafe examples must include a #[test])"
                ));
                continue;
            }
        }
        // Code gate at append time: code fields (pass must be clean,
        // reject must not be) and every fenced block in the turns
        // (fmt + rustc + cargo clippy, all warnings denied). Blocks
        // with #[test] also run the tests gate. Never land unchecked
        // code.
        if let Some(gate) = &gate {
            let mut failure: Option<String> = None;
            let reject_row = candidate.code_check.as_deref() == Some("reject");
            if let Some(code) = &candidate.code {
                failure = match gate.gate(code, &rules.code_edition) {
                    Ok(()) if reject_row => Some(
                        "code_check_mismatch (declared reject but snippet is fmt+rustc+clippy clean)"
                            .to_string(),
                    ),
                    Ok(()) => None,
                    Err(_) if reject_row => None,
                    Err(e) => Some(format!("code_check_failed ({})", brief_error(&e))),
                };
            }
            if failure.is_none() && !reject_row {
                for (t, (_, text)) in candidate.turns.iter().enumerate() {
                    if let Err(e) = gate.gate_text(text, &rules.code_edition) {
                        failure = Some(format!(
                            "code_check_failed (turn {}, {})",
                            t + 1,
                            brief_error(&e)
                        ));
                        break;
                    }
                }
            }
            if let Some(why) = failure {
                skipped.push(format!("row {n}: {why}"));
                continue;
            }
        }
        let cand_sketch = sketch_turns(&candidate.turns);
        let cand_set = shingles_of_sketch(&cand_sketch, rules.shingle_size);
        if rules.dedup_at_append {
            if let Some(other_id) = sketch_map
                .get(cand_sketch.as_str())
                .copied()
                .or_else(|| batch_sketch.get(&cand_sketch).map(String::as_str))
            {
                skipped.push(format!("row {n}: duplicate of {other_id}"));
                continue;
            }
        }
        let mut dup: Option<(String, f64)> = None;
        if rules.dedup_at_append {
            let mut partners: BTreeSet<usize> = BTreeSet::new();
            // Batch rows accepted so far: the small owned index.
            for sh in &cand_set {
                if let Some(idxs) = batch_index.get(sh.as_str()) {
                    partners.extend(idxs.iter().copied());
                }
            }
            // Corpus rows: prefix filter over the index the load built.
            if let Some(index) = &dedup_index {
                prefix_partners(index, &cand_set, rules.near_dup_similarity, &mut partners);
            }
            for idx in partners {
                // Corpus rows occupy 0..base_len; rows accepted in this
                // batch follow them as base_len + k in `new_sets`.
                let (other_id, sim) = if idx < base_len {
                    let (other_id, other_sk, other_len) = &base_rows[idx];
                    let (mn, mx) = (
                        cand_set.len().min(*other_len),
                        cand_set.len().max(*other_len),
                    );
                    if mx == 0 || (mn as f64) <= rules.near_dup_similarity * (mx as f64) {
                        continue;
                    }
                    let other_set = shingles_of_sketch(other_sk, rules.shingle_size);
                    (other_id, jaccard_similarity(&cand_set, &other_set))
                } else {
                    let r = &new_sets[idx - base_len];
                    let other_set = &r.1;
                    let (mn, mx) = (
                        cand_set.len().min(other_set.len()),
                        cand_set.len().max(other_set.len()),
                    );
                    if mx == 0 || (mn as f64) <= rules.near_dup_similarity * (mx as f64) {
                        continue;
                    }
                    (&r.0, jaccard_similarity(&cand_set, other_set))
                };
                if sim > rules.near_dup_similarity && dup.as_ref().is_none_or(|(_, s)| sim > *s) {
                    dup = Some((other_id.clone(), sim));
                }
            }
        }
        if let Some((other_id, sim)) = dup {
            skipped.push(format!(
                "row {n}: near_duplicate of {other_id} (similarity {sim:.2} > {})",
                rules.near_dup_similarity
            ));
            continue;
        }
        // Skeleton gate: a reply built from a frame this category
        // already uses (function words and punctuation kept, content
        // words collapsed to `_`) is refused no matter which nouns fill
        // the slots. It runs after exact and lexical dedup so a true
        // near-copy is still reported as a near duplicate.
        let cand_skel_set =
            crate::template::shingles(&reply_skeleton(&assistant_text(&candidate.turns)), 3);
        if rules.skeleton_similarity > 0.0 && !cand_skel_set.is_empty() {
            let mut best: Option<(String, f64)> = None;
            let mut partners: BTreeSet<usize> = BTreeSet::new();
            for sh in &cand_skel_set {
                if let Some(idxs) = skel_index.get(sh) {
                    partners.extend(idxs.iter().copied());
                }
            }
            for idx in partners {
                let (other_id, other_set) = &skel_sets[idx];
                let sim = jaccard_similarity(&cand_skel_set, other_set);
                if sim > rules.skeleton_similarity && best.as_ref().is_none_or(|(_, s)| sim > *s) {
                    best = Some((other_id.clone(), sim));
                }
            }
            if let Some((other_id, sim)) = best {
                skipped.push(format!(
                    "row {n}: template_skeleton of {other_id} (similarity {sim:.2} > {})",
                    rules.skeleton_similarity
                ));
                continue;
            }
        }
        // Block skeleton gate: a Rust snippet with the same token shape
        // as one already in this category (identifiers collapsed to `_`,
        // numbers to `#`) is the same example with new names.
        let cand_block_set = match row_block(&candidate.turns, candidate.code.as_deref()) {
            Some(block) if rules.block_skeleton_similarity > 0.0 => {
                crate::template::shingles(&block_skeleton(block), 4)
            }
            _ => BTreeSet::new(),
        };
        if rules.block_skeleton_similarity > 0.0 && !cand_block_set.is_empty() {
            let mut best: Option<(String, f64)> = None;
            let mut partners: BTreeSet<usize> = BTreeSet::new();
            for sh in &cand_block_set {
                if let Some(idxs) = block_index.get(sh) {
                    partners.extend(idxs.iter().copied());
                }
            }
            for idx in partners {
                let (other_id, other_set) = &block_sets[idx];
                let sim = jaccard_similarity(&cand_block_set, other_set);
                if sim > rules.block_skeleton_similarity
                    && best.as_ref().is_none_or(|(_, s)| sim > *s)
                {
                    best = Some((other_id.clone(), sim));
                }
            }
            if let Some((other_id, sim)) = best {
                skipped.push(format!(
                    "row {n}: template_block of {other_id} (similarity {sim:.2} > {})",
                    rules.block_skeleton_similarity
                ));
                continue;
            }
        }
        // Batch-shape quota: the batch as a whole may spend only its
        // share on the frame features. This runs last so a row refused
        // here was otherwise landable.
        if let Err(feature) = budget.admit(&shapes[i]) {
            skipped.push(format!(
                "row {n}: template_batch_quota ({feature}; batch of {})",
                budget.rows()
            ));
            continue;
        }
        let new_idx = base_len + new_sets.len();
        batch_sketch
            .entry(cand_sketch.clone())
            .or_insert_with(|| candidate.id.clone());
        for sh in &cand_set {
            batch_index.entry(sh.clone()).or_default().push(new_idx);
        }
        new_sets.push((candidate.id.clone(), cand_set, cand_sketch));
        if !cand_skel_set.is_empty() {
            let idx = skel_sets.len();
            for sh in &cand_skel_set {
                skel_index.entry(sh.clone()).or_default().push(idx);
            }
            skel_sets.push((candidate.id.clone(), cand_skel_set));
        }
        if !cand_block_set.is_empty() {
            let idx = block_sets.len();
            for sh in &cand_block_set {
                block_index.entry(sh.clone()).or_default().push(idx);
            }
            block_sets.push((candidate.id.clone(), cand_block_set));
        }
        accepted.push(candidate);
        next_seq += 1;
    }

    if !dry_run && !accepted.is_empty() {
        let path = dir.join(&cat_def.file);
        // A hand-edited file may lack a trailing newline (only a
        // warning at load); appending straight onto its last row
        // would fuse two rows into one line. Terminate it first,
        // then write the whole batch in one call so a crash
        // cannot leave half a batch behind.
        let mut buf = String::new();
        if let Ok(mut existing) = std::fs::OpenOptions::new().read(true).open(&path) {
            // Seek to the last byte instead of reading the whole file.
            let mut last = [0u8; 1];
            if existing.seek(SeekFrom::End(-1)).is_ok()
                && existing.read_exact(&mut last).is_ok()
                && last[0] != b'\n'
            {
                buf.push('\n');
            }
        }
        for row in &accepted {
            buf.push_str(&serialize_row(row));
            buf.push('\n');
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("cannot open {} for append: {e}", path.display()))?;
        f.write_all(buf.as_bytes())
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        f.flush()
            .map_err(|e| format!("cannot flush {}: {e}", path.display()))?;
        f.sync_data()
            .map_err(|e| format!("cannot sync {}: {e}", path.display()))?;
    }
    Ok(AddReport {
        accepted,
        skipped,
        batch,
        dry_run,
    })
}

pub fn init_english(dir: &Path, cats: &Categories) -> Result<(usize, usize), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let (mut created, mut existing) = (0usize, 0usize);
    for c in &cats.categories {
        let path = dir.join(&c.file);
        if path.is_file() {
            existing += 1;
        } else {
            std::fs::write(&path, "")
                .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
            created += 1;
        }
    }
    Ok((created, existing))
}

#[cfg(test)]
mod tests {
    use super::serialize_row;
    use super::{
        input_has_rust, near_dup_pairs, near_dup_scan, prefix_partners, LockGuard,
        ERR_LOCKED_PREFIX,
    };
    use crate::validate::{jaccard_similarity, strict_row, InputRow};
    use std::collections::BTreeSet;
    use std::time::Duration;

    fn set(words: &[&str]) -> BTreeSet<String> {
        words.iter().map(|w| w.to_string()).collect()
    }

    #[test]
    fn serialize_row_keeps_system_prompt() {
        let row = strict_row(
            crate::json::parse(
                r#"{"id":"en_greeting_000001","category":"greeting","intent":"confirm","difficulty":"easy","system":"Be brief.\nUse plain words.","turns":[{"role":"user","text":"hi there friend"},{"role":"assistant","text":"hello there friend how are you doing today"}]}"#,
            )
            .expect("parse"),
        )
        .expect("row");
        let text = serialize_row(&row);
        assert!(
            text.contains(r#""system":"Be brief.\nUse plain words.""#),
            "{text}"
        );
    }

    #[test]
    fn rust_gate_is_only_built_for_rust_rows() {
        let mk = |user: &str, reply: &str| InputRow {
            intent: "explain".into(),
            difficulty: "easy".into(),
            system: None,
            thinking: None,
            code: None,
            code_check: None,
            turns: vec![
                ("user".into(), user.into()),
                ("assistant".into(), reply.into()),
            ],
        };
        assert!(!input_has_rust(&mk("plain words", "plain reply")));
        assert!(input_has_rust(&mk(
            "show me a loop",
            "here it is:\n```rust\nfn main() {}\n```"
        )));
        let mut with_code = mk("plain", "plain");
        with_code.code = Some("fn main() {}".into());
        assert!(input_has_rust(&with_code));
        // An empty code field is not Rust to compile.
        let mut empty_code = mk("plain", "plain");
        empty_code.code = Some("   ".into());
        assert!(!input_has_rust(&empty_code));
    }

    #[test]
    fn near_dup_pairs_match_brute_force() {
        let sets = vec![
            set(&["a", "b", "c", "d"]),
            set(&["a", "b", "c", "e"]),
            set(&["a", "b", "x", "y"]),
            set(&[]),
            set(&[]),
            set(&["a", "b", "c", "d", "e", "f", "g", "h"]),
            set(&["z"]),
        ];
        for threshold in [0.0, 0.3, 0.4, 0.6] {
            let got: Vec<(usize, usize)> = near_dup_pairs(&sets, threshold)
                .iter()
                .map(|(i, j, _)| (*i, *j))
                .collect();
            let mut want = Vec::new();
            for i in 0..sets.len() {
                for j in (i + 1)..sets.len() {
                    let (a, b) = (&sets[i], &sets[j]);
                    let (min, max) = (a.len().min(b.len()), a.len().max(b.len()));
                    if max == 0 || (min as f64) <= threshold * (max as f64) {
                        continue;
                    }
                    if jaccard_similarity(a, b) > threshold {
                        want.push((i, j));
                    }
                }
            }
            assert_eq!(got, want, "threshold {threshold}");
        }
    }

    #[test]
    fn near_dup_prefix_filter_matches_brute_force_on_random_sets() {
        // Deterministic pseudo-random sets over a small vocabulary, so
        // common shingles produce long posting lists and the prefix
        // filter has to drop only candidates that cannot reach the gate.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        for round in 0..20 {
            let rows = 30 + round * 5;
            let sets: Vec<BTreeSet<String>> = (0..rows)
                .map(|_| {
                    let len = 1 + next() % 12;
                    (0..len).map(|_| format!("t{}", next() % 14)).collect()
                })
                .collect();
            for threshold in [0.0, 0.2, 0.4, 0.6, 0.8] {
                let got: Vec<(usize, usize)> = near_dup_pairs(&sets, threshold)
                    .iter()
                    .map(|(i, j, _)| (*i, *j))
                    .collect();
                let mut want = Vec::new();
                for i in 0..sets.len() {
                    for j in (i + 1)..sets.len() {
                        let (a, b) = (&sets[i], &sets[j]);
                        let (mn, mx) = (a.len().min(b.len()), a.len().max(b.len()));
                        if mx == 0 || (mn as f64) <= threshold * (mx as f64) {
                            continue;
                        }
                        if jaccard_similarity(a, b) > threshold {
                            want.push((i, j));
                        }
                    }
                }
                assert_eq!(got, want, "round {round} threshold {threshold}");
            }
        }
    }

    #[test]
    fn prefix_filter_candidates_cover_every_pair_above_the_gate() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let mut make_sets = |count: usize, with_new: bool| -> Vec<BTreeSet<String>> {
            (0..count)
                .map(|_| {
                    let len = 1 + next() % 12;
                    let mut s: BTreeSet<String> =
                        (0..len).map(|_| format!("t{}", next() % 14)).collect();
                    if with_new && next() % 3 == 0 {
                        s.insert("unseen".to_string());
                    }
                    s
                })
                .collect()
        };
        let base = make_sets(30, false);
        let queries = make_sets(12, true);
        for threshold in [0.0, 0.2, 0.4, 0.6, 0.8] {
            let (_pairs, index) = near_dup_scan(&base, threshold, true);
            let index = index.expect("index kept when asked");
            for q in &queries {
                let mut got = BTreeSet::new();
                prefix_partners(&index, q, threshold, &mut got);
                for (i, b) in base.iter().enumerate() {
                    if jaccard_similarity(q, b) > threshold {
                        assert!(
                            got.contains(&i),
                            "threshold {threshold}: row {i} above gate not found"
                        );
                    }
                }
            }
            // A shingle the corpus never saw probes nothing.
            let fresh: BTreeSet<String> = ["unseen", "also_unseen"]
                .iter()
                .map(|w| w.to_string())
                .collect();
            let mut none = BTreeSet::new();
            prefix_partners(&index, &fresh, threshold, &mut none);
            assert!(none.is_empty());
        }
    }

    #[test]
    fn lock_serializes_writers_and_names_its_holder() {
        let dir = std::env::temp_dir().join(format!("pipeline-lock-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir for lock test");
        let held = LockGuard::acquire_within(&dir, Duration::from_millis(500)).expect("first lock");
        // A second writer must not get in while the first guard is alive.
        let blocked = LockGuard::acquire_within(&dir, Duration::from_millis(150));
        let err = match blocked {
            Ok(_) => panic!("second acquire should have waited, not succeeded"),
            Err(e) => e,
        };
        assert!(
            err.starts_with(ERR_LOCKED_PREFIX),
            "unexpected error: {err}"
        );
        // The holder pid is deliberately not asserted: on Windows the
        // live lock blocks reads through other handles, so the line is
        // only printable when the platform allows it.
        drop(held);
        // Once released, the same wait succeeds.
        let second = LockGuard::acquire_within(&dir, Duration::from_millis(500));
        assert!(second.is_ok(), "acquire after release should succeed");
        drop(second);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
