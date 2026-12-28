//! Corpus preparation: pack rows into token sequences and split
//! train/heldout by content component (DBllm prepare.rs pattern).
//!
//! Layout per example: [bos] (SYSTEM: system [sep]) user [sep] (<think> thinking [sep])
//! assistant [sep] ... [eos] — separators only between turns, never a
//! trailing [sep] before [eos] (that trained SEP->EOS as often as
//! SEP->answer and made generation coin-flip into silence). The optional
//! system field is prefixed with the fixed `SYSTEM: ` text marker and fully
//! masked as context. Mask is 1 on assistant tokens, code-field tokens, and
//! the final eos; with
//! thinking-as-target the thinking slot (marker, tokens, closing
//! SEP) joins them. Other sep tokens are context.
//! Heldout assignment is a pure function of content: rows sharing a
//! conversation fingerprint or an assistant sketch form one component,
//! and the component goes heldout iff fnv1a(min fingerprint) lands in
//! the bottom 7%. Additions can merge components and flip a side, so
//! --freeze-held exists to pin membership by row id after the fact.

use crate::json;
use crate::tokenizer::{atom_counts, Tokenizer, BOS_ID, EOS_ID, SEP_ID, THINK_ID};
use crate::vocab;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub type PackedData = (Tokenizer, Vec<PackedExample>, Vec<PackedExample>);

#[derive(Debug, Clone)]
pub struct PackedExample {
    pub ids: Vec<u32>,
    pub mask: Vec<u32>,
    pub exid: String,
}

/// Fixed text marker before an optional row system prompt in packed ids.
/// Chat clients must use the same marker and SEP boundaries.
pub const SYSTEM_MARKER: &str = "SYSTEM: ";

#[derive(Debug, Clone)]
struct RawRow {
    id: String,
    system: Option<String>,
    thinking: Option<String>,
    code: Option<String>,
    turns: Vec<(String, String)>,
}

fn sketch(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last_hash = false;
    let mut last_space = true;
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            if !last_hash {
                out.push('#');
                last_hash = true;
            }
            last_space = false;
        } else if ch.is_whitespace() {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
            last_hash = false;
        } else {
            out.push(ch.to_ascii_lowercase());
            last_hash = false;
            last_space = false;
        }
    }
    out.trim_end().to_string()
}

fn fnv1a64_suffix(a: &str, b: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for s in [a, b] {
        for byte in s.as_bytes() {
            h ^= *byte as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn load_rows(data_dirs: &[PathBuf]) -> Result<Vec<RawRow>, String> {
    let mut rows = Vec::new();
    for dir in data_dirs {
        if !dir.is_dir() {
            return Err(format!("{} is not a directory", dir.display()));
        }
        let mut files: Vec<PathBuf> = Vec::new();
        for entry in
            std::fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?
        {
            let entry = entry.map_err(|e| format!("read dir {}: {e}", dir.display()))?;
            let p = entry.path();
            if p.extension().is_some_and(|e| e == "jsonl") {
                files.push(p);
            }
        }
        files.sort();
        for file in files {
            let text = std::fs::read_to_string(&file)
                .map_err(|e| format!("cannot read {}: {e}", file.display()))?;
            for (i, line) in text.lines().enumerate() {
                let line = line.strip_suffix('\r').unwrap_or(line);
                if line.is_empty() {
                    continue;
                }
                let at = format!("{}:{}", file.display(), i + 1);
                let v = json::parse(line).map_err(|e| format!("{at}: bad_json: {e}"))?;
                let id = v
                    .get("id")
                    .and_then(json::Value::as_str)
                    .ok_or_else(|| format!("{at}: row needs a string id"))?
                    .to_string();
                let mut turns = Vec::new();
                let arr = v
                    .get("turns")
                    .and_then(json::Value::as_arr)
                    .ok_or_else(|| format!("{at}: turns must be an array"))?;
                for t in arr {
                    let role = t
                        .get("role")
                        .and_then(json::Value::as_str)
                        .ok_or_else(|| format!("{at}: turn role must be a string"))?;
                    let text = t
                        .get("text")
                        .and_then(json::Value::as_str)
                        .ok_or_else(|| format!("{at}: turn text must be a string"))?;
                    turns.push((role.to_string(), text.to_string()));
                }
                if turns.len() < 2 {
                    return Err(format!("{at}: row {id} has fewer than 2 turns"));
                }
                let system = match v.get("system") {
                    Some(json::Value::Str(s)) => Some(s.to_string()),
                    Some(_) => return Err(format!("{at}: system must be a string")),
                    None => None,
                };
                rows.push(RawRow {
                    id,
                    system,
                    thinking: v
                        .get("thinking")
                        .and_then(json::Value::as_str)
                        .map(str::to_string),
                    code: v
                        .get("code")
                        .and_then(json::Value::as_str)
                        .map(str::to_string),
                    turns,
                });
            }
        }
    }
    Ok(rows)
}

fn pack(row: &RawRow, tok: &Tokenizer, thinking_as_target: bool) -> PackedExample {
    let mut ids: Vec<u32> = vec![BOS_ID];
    let mut mask: Vec<u32> = vec![0];
    if let Some(system) = &row.system {
        // Fixed marker plus the prompt text: both are context, never targets.
        for id in tok.encode(SYSTEM_MARKER) {
            ids.push(id);
            mask.push(0);
        }
        for id in tok.encode(system) {
            ids.push(id);
            mask.push(0);
        }
        ids.push(SEP_ID);
        mask.push(0);
    }
    for (idx, (role, text)) in row.turns.iter().enumerate() {
        let target = role == "assistant";
        for id in tok.encode(text) {
            ids.push(id);
            mask.push(if target { 1 } else { 0 });
        }
        // Separators only between turns. No trailing SEP before EOS:
        // SEP -> EOS must never be trained, or generation after a user
        // SEP coin-flips into silence (Fable's packing-bug finding).
        if idx + 1 < row.turns.len() {
            ids.push(SEP_ID);
            mask.push(0);
            if idx == 0 {
                if let Some(th) = &row.thinking {
                    // Marked thinking slot: <think> thinking [sep].
                    ids.push(THINK_ID);
                    mask.push(if thinking_as_target { 1 } else { 0 });
                    for id in tok.encode(th) {
                        ids.push(id);
                        mask.push(if thinking_as_target { 1 } else { 0 });
                    }
                    // The SEP closing the thinking slot is a trained
                    // target when thinking is: think-mode generation
                    // stops on the model emitting this SEP.
                    ids.push(SEP_ID);
                    mask.push(if thinking_as_target { 1 } else { 0 });
                }
            }
        }
    }
    if let Some(code) = &row.code {
        // Separate the last turn from the code block with a context
        // newline so prose and code never run together.
        for id in tok.encode("\n") {
            ids.push(id);
            mask.push(0);
        }
        for id in tok.encode(code) {
            ids.push(id);
            mask.push(1);
        }
    }
    ids.push(EOS_ID);
    mask.push(1);
    PackedExample {
        ids,
        mask,
        exid: row.id.clone(),
    }
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        let nxt = parent[x];
        parent[x] = parent[nxt];
        x = nxt;
    }
    x
}

/// Decide heldout membership from row content alone and return the
/// row indices of the train and heldout splits, each in row order.
/// Decided before tokenization so the vocab is built from train rows
/// only and heldout-only atoms never leak into the table.
fn split_indices(rows: &[RawRow], held_ids: Option<&HashSet<String>>) -> (Vec<usize>, Vec<usize>) {
    // Frozen membership (see prepare --freeze-held): prose edits can
    // never move a row across the boundary, by construction.
    if let Some(set) = held_ids {
        let mut train = Vec::new();
        let mut held = Vec::new();
        for (i, r) in rows.iter().enumerate() {
            if set.contains(&r.id) {
                held.push(i);
            } else {
                train.push(i);
            }
        }
        return (train, held);
    }
    let n = rows.len();
    let mut parent: Vec<usize> = (0..n).collect();
    // Sketches are computed once per row and reused as map keys and
    // component keys (borrowed, no per-row String clones in the maps).
    let mut fps: Vec<String> = Vec::with_capacity(n);
    let mut assistant: Vec<String> = Vec::with_capacity(n);
    for r in rows {
        let joined = r
            .turns
            .iter()
            .map(|(_, t)| t.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        fps.push(sketch(&joined));
        assistant.push(sketch(
            r.turns
                .iter()
                .find(|(role, _)| role == "assistant")
                .map(|(_, t)| t.as_str())
                .unwrap_or(""),
        ));
    }
    let mut seen_fp: HashMap<&str, usize> = HashMap::new();
    let mut seen_as: HashMap<&str, usize> = HashMap::new();
    for i in 0..n {
        // Tag each key with its map instead of re-deriving it by
        // value comparison: an assistant sketch that happens to
        // equal the fingerprint would otherwise land in the wrong
        // map. Empty sketches are skipped so unrelated rows with
        // blank text never merge into one component.
        for (is_fingerprint, key) in [(true, fps[i].as_str()), (false, assistant[i].as_str())] {
            if key.is_empty() {
                continue;
            }
            let map = if is_fingerprint {
                &mut seen_fp
            } else {
                &mut seen_as
            };
            match map.get(key) {
                Some(&j) => {
                    let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                    if a != b {
                        parent[a] = b;
                    }
                }
                None => {
                    map.insert(key, i);
                }
            }
        }
    }
    // Component key = lexicographically smallest fingerprint.
    let mut comp_min: HashMap<usize, &str> = HashMap::new();
    for (i, fp) in fps.iter().enumerate() {
        let root = find(&mut parent, i);
        match comp_min.get(&root) {
            Some(cur) if *cur <= fp.as_str() => {}
            _ => {
                comp_min.insert(root, fp.as_str());
            }
        }
    }
    let mut train = Vec::new();
    let mut held = Vec::new();
    for i in 0..n {
        let root = find(&mut parent, i);
        let key = comp_min.get(&root).copied().unwrap_or("");
        let heldout = fnv1a64_suffix(key, "|heldout") % 10000 < 700;
        if heldout {
            held.push(i);
        } else {
            train.push(i);
        }
    }
    (train, held)
}

#[cfg(test)]
fn split_rows(
    rows: &[RawRow],
    packed: Vec<PackedExample>,
    held_ids: Option<&HashSet<String>>,
) -> (Vec<PackedExample>, Vec<PackedExample>) {
    let (train_idx, held_idx) = split_indices(rows, held_ids);
    let mut slots: Vec<Option<PackedExample>> = packed.into_iter().map(Some).collect();
    let mut train = Vec::with_capacity(train_idx.len());
    let mut held = Vec::with_capacity(held_idx.len());
    for i in train_idx {
        if let Some(ex) = slots[i].take() {
            train.push(ex);
        }
    }
    for i in held_idx {
        if let Some(ex) = slots[i].take() {
            held.push(ex);
        }
    }
    (train, held)
}

pub struct Prepared {
    pub train: Vec<PackedExample>,
    pub held: Vec<PackedExample>,
    pub meta: Vec<(String, String)>,
}

/// Git refuses blobs over 50 MB. Keep each packed file under 49 MiB by
/// splitting it into `.partNNN` files; a single-part file keeps the
/// historical `<name>.<ext>` path so existing runs load unchanged.
const MAX_PACK_PART_BYTES: usize = 49 * 1024 * 1024;

fn pack_part_path(path: &Path, index: usize) -> PathBuf {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    path.with_extension(format!("{ext}.part{index:03}"))
}

fn pack_parts(path: &Path) -> Vec<PathBuf> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Vec::new();
    };
    let prefix = format!("{name}.part");
    let mut parts: Vec<PathBuf> = std::fs::read_dir(path.parent().unwrap_or(Path::new(".")))
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&prefix) && !n.ends_with(".tmp"))
        })
        .collect();
    parts.sort();
    parts
}

fn atomic_write(path: &Path, data: &[u8]) -> Result<(), String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let tmp = path.with_extension(format!("{ext}.tmp"));
    std::fs::write(&tmp, data).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .map_err(|e| format!("cannot rename {} to {}: {e}", tmp.display(), path.display()))
}

fn write_pack_file(path: &Path, lines: &[String], max_bytes: usize) -> Result<(), String> {
    let mut parts: Vec<String> = Vec::new();
    let mut current = String::new();
    for line in lines {
        if !current.is_empty() && current.len() + line.len() + 1 > max_bytes {
            parts.push(std::mem::take(&mut current));
        }
        current.push_str(line);
        current.push('\n');
    }
    parts.push(current);
    let stale = pack_parts(path);
    if parts.len() == 1 {
        atomic_write(path, parts[0].as_bytes())?;
    } else {
        for (i, part) in parts.iter().enumerate() {
            atomic_write(&pack_part_path(path, i), part.as_bytes())?;
        }
        if path.exists() {
            std::fs::remove_file(path)
                .map_err(|e| format!("cannot remove {}: {e}", path.display()))?;
        }
    }
    for p in stale {
        std::fs::remove_file(&p).map_err(|e| format!("cannot remove {}: {e}", p.display()))?;
    }
    Ok(())
}

fn read_pack_lines(path: &Path) -> Result<Vec<String>, String> {
    let paths = if path.is_file() {
        vec![path.to_path_buf()]
    } else {
        pack_parts(path)
    };
    if paths.is_empty() {
        return Err(format!("cannot read {}: no file or parts", path.display()));
    }
    let mut lines = Vec::new();
    for p in paths {
        let text =
            std::fs::read_to_string(&p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
        lines.extend(text.lines().map(|l| l.trim_end_matches('\r').to_string()));
    }
    Ok(lines)
}

const PACK_BIN_MAGIC: &[u8] = b"TMB1";

/// Write packed rows as binary parts: magic header, then each row as a
/// u32 LE length plus its values (u16 ids or u8 masks). A row never
/// splits across parts; each part starts with its own magic header.
fn write_pack_bin<T, F>(
    path: &Path,
    items: &[T],
    max_bytes: usize,
    mut write_row: F,
) -> Result<(), String>
where
    F: FnMut(&T, &mut Vec<u8>) -> Result<(), String>,
{
    let mut parts: Vec<Vec<u8>> = Vec::new();
    let mut cur: Vec<u8> = Vec::with_capacity(max_bytes.min(1 << 20));
    cur.extend_from_slice(PACK_BIN_MAGIC);
    for item in items {
        let start = cur.len();
        write_row(item, &mut cur)?;
        if cur.len() > max_bytes && start > PACK_BIN_MAGIC.len() {
            let row_bytes = cur.split_off(start);
            parts.push(cur);
            cur = Vec::new();
            cur.extend_from_slice(PACK_BIN_MAGIC);
            cur.extend_from_slice(&row_bytes);
        }
    }
    parts.push(cur);
    let stale = pack_parts(path);
    if parts.len() == 1 {
        atomic_write(path, &parts[0])?;
    } else {
        for (i, part) in parts.iter().enumerate() {
            atomic_write(&pack_part_path(path, i), part)?;
        }
        if path.exists() {
            std::fs::remove_file(path)
                .map_err(|e| format!("cannot remove {}: {e}", path.display()))?;
        }
    }
    for p in stale {
        std::fs::remove_file(&p).map_err(|e| format!("cannot remove {}: {e}", p.display()))?;
    }
    Ok(())
}

/// Read a binary packed file (single file or `.partNNN` parts). Width
/// is 2 for u16 token ids and 1 for u8 masks. Returns Ok(None) when the
/// file is not binary so older text-format runs still load.
fn read_pack_bin(path: &Path, width: usize) -> Result<Option<Vec<Vec<u32>>>, String> {
    let paths = if path.is_file() {
        vec![path.to_path_buf()]
    } else {
        pack_parts(path)
    };
    if paths.is_empty() {
        return Ok(None);
    }
    let first =
        std::fs::read(&paths[0]).map_err(|e| format!("cannot read {}: {e}", paths[0].display()))?;
    if !first.starts_with(PACK_BIN_MAGIC) {
        return Ok(None);
    }
    let mut first_slot = Some(first);
    let mut out = Vec::new();
    for p in paths {
        let data = match first_slot.take() {
            Some(d) => d,
            None => std::fs::read(&p).map_err(|e| format!("cannot read {}: {e}", p.display()))?,
        };
        if !data.starts_with(PACK_BIN_MAGIC) {
            return Err(format!("{}: bad packed binary header", p.display()));
        }
        let mut pos = PACK_BIN_MAGIC.len();
        while pos < data.len() {
            if pos + 4 > data.len() {
                return Err(format!("{}: truncated row length", p.display()));
            }
            let len = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                as usize;
            pos += 4;
            let bytes = len
                .checked_mul(width)
                .ok_or_else(|| format!("{}: row length overflow", p.display()))?;
            if pos + bytes > data.len() {
                return Err(format!("{}: truncated row data", p.display()));
            }
            let mut row = Vec::with_capacity(len);
            if width == 2 {
                for pair in data[pos..pos + bytes].as_chunks::<2>().0 {
                    row.push(u16::from_le_bytes(*pair) as u32);
                }
            } else {
                for &b in &data[pos..pos + bytes] {
                    row.push(b as u32);
                }
            }
            pos += bytes;
            out.push(row);
        }
    }
    Ok(Some(out))
}

pub fn prepare(
    data_dirs: &[PathBuf],
    out: &Path,
    vocab_size: Option<usize>,
    epochs: usize,
    thinking_as_target: bool,
    held_ids_file: Option<&Path>,
    freeze_held: bool,
) -> Result<Prepared, String> {
    if freeze_held && held_ids_file.is_some() {
        return Err("pass only one of --freeze-held / --held-ids".into());
    }
    let frozen: Option<HashSet<String>> = match held_ids_file {
        Some(path) => {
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
            Some(set)
        }
        None => None,
    };
    let rows = load_rows(data_dirs)?;
    if rows.is_empty() {
        return Err("no rows found in data dirs".into());
    }
    let mut seen_ids: HashSet<&str> = HashSet::new();
    for r in &rows {
        if !seen_ids.insert(r.id.as_str()) {
            return Err(format!("duplicate row id {}", r.id));
        }
    }
    // Decide split membership first so the vocab is learned from the
    // train rows only: heldout-only atoms never enter the table.
    let (train_idx, held_idx) = split_indices(&rows, frozen.as_ref());
    let count_pad = |s: &str| {
        s.chars()
            .filter(|&c| !(c.is_ascii_graphic() || c == ' ' || c == '\n' || c == '\t'))
            .count()
    };
    // The tokenizer maps anything outside printable ASCII (plus
    // \n and \t) to PAD, and those positions train as targets.
    // Count them so a corpus full of box-drawing comments warns
    // loudly instead of silently teaching PAD emissions.
    let mut pad_chars = 0usize;
    for r in &rows {
        for (_, t) in &r.turns {
            pad_chars += count_pad(t);
        }
        if let Some(s) = &r.system {
            pad_chars += count_pad(s);
        }
        if let Some(th) = &r.thinking {
            pad_chars += count_pad(th);
        }
        if let Some(c) = &r.code {
            pad_chars += count_pad(c);
        }
    }
    if pad_chars > 0 {
        eprintln!(
            "warning: {pad_chars} non-printable/non-ASCII char(s) in corpus texts map to PAD tokens"
        );
    }
    // Borrow train texts instead of cloning every string in the corpus.
    let mut texts: Vec<&str> = Vec::new();
    for &i in &train_idx {
        let r = &rows[i];
        for (_, t) in &r.turns {
            texts.push(t.as_str());
        }
        if let Some(s) = &r.system {
            texts.push(s.as_str());
        }
        if let Some(th) = &r.thinking {
            texts.push(th.as_str());
        }
        if let Some(c) = &r.code {
            texts.push(c.as_str());
        }
    }
    // Vocab size follows the corpus unless the operator pins it: the
    // plan weighs token count against embedding share and the
    // exposure floor, and a corpus change moves it (vocab.rs).
    let vocab_auto = vocab_size.is_none();
    let counts = atom_counts(&texts);
    drop(texts);
    let planned = vocab::plan(&counts, epochs);
    let vocab_size = vocab_size.unwrap_or(planned.vocab);
    let vocab_plan = if vocab_size == planned.vocab {
        format!("auto: {}", planned.summary())
    } else {
        format!(
            "pinned {vocab_size} (auto would pick {}: {})",
            planned.vocab, planned.reason
        )
    };
    let tokenizer = Tokenizer::build_from_counts(&counts, vocab_size);
    let packed: Vec<PackedExample> = rows
        .iter()
        .map(|r| pack(r, &tokenizer, thinking_as_target))
        .collect();
    let mut train_mask = vec![false; rows.len()];
    for &i in &train_idx {
        train_mask[i] = true;
    }
    let mut train = Vec::with_capacity(train_idx.len());
    let mut held = Vec::with_capacity(held_idx.len());
    for (i, ex) in packed.into_iter().enumerate() {
        if train_mask[i] {
            train.push(ex);
        } else {
            held.push(ex);
        }
    }
    let train_tokens: usize = train.iter().map(|e| e.ids.len()).sum();
    let held_tokens: usize = held.iter().map(|e| e.ids.len()).sum();
    let held_source = if freeze_held {
        "frozen-generated"
    } else if frozen.is_some() {
        "frozen-file"
    } else {
        "component-hash"
    };
    let meta: Vec<(String, String)> = vec![
        ("vocab".into(), tokenizer.len().to_string()),
        ("vocab_auto".into(), vocab_auto.to_string()),
        ("vocab_plan".into(), vocab_plan),
        ("vocab_epochs".into(), epochs.to_string()),
        ("train_rows".into(), train.len().to_string()),
        ("held_rows".into(), held.len().to_string()),
        ("train_tokens".into(), train_tokens.to_string()),
        ("held_tokens".into(), held_tokens.to_string()),
        ("thinking_as_target".into(), thinking_as_target.to_string()),
        ("held_source".into(), held_source.to_string()),
    ];

    std::fs::create_dir_all(out).map_err(|e| format!("cannot create {}: {e}", out.display()))?;
    if freeze_held {
        let mut ids: Vec<&str> = held.iter().map(|e| e.exid.as_str()).collect();
        ids.sort();
        let mut buf = String::new();
        for id in ids {
            buf.push_str(id);
            buf.push('\n');
        }
        std::fs::write(out.join("held_ids.txt"), buf)
            .map_err(|e| format!("cannot write held_ids.txt: {e}"))?;
    }
    tokenizer.save_text(&out.join("tokenizer.txt"))?;
    let write_split = |name: &str, exs: &[PackedExample]| -> Result<(), String> {
        write_pack_bin(
            &out.join(format!("{name}.ids")),
            exs,
            MAX_PACK_PART_BYTES,
            |ex, buf| {
                buf.extend_from_slice(&(ex.ids.len() as u32).to_le_bytes());
                for &v in &ex.ids {
                    let v16 = u16::try_from(v)
                        .map_err(|_| format!("{name}: token id {v} exceeds u16"))?;
                    buf.extend_from_slice(&v16.to_le_bytes());
                }
                Ok(())
            },
        )?;
        write_pack_bin(
            &out.join(format!("{name}.mask")),
            exs,
            MAX_PACK_PART_BYTES,
            |ex, buf| {
                buf.extend_from_slice(&(ex.mask.len() as u32).to_le_bytes());
                for &v in &ex.mask {
                    let v8 = u8::try_from(v)
                        .map_err(|_| format!("{name}: mask value {v} exceeds u8"))?;
                    buf.push(v8);
                }
                Ok(())
            },
        )?;
        let ex_lines: Vec<String> = exs.iter().map(|e| e.exid.clone()).collect();
        write_pack_file(
            &out.join(format!("{name}.exids")),
            &ex_lines,
            MAX_PACK_PART_BYTES,
        )?;
        Ok(())
    };
    write_split("train", &train)?;
    write_split("held", &held)?;
    let mut meta_buf = String::new();
    for (k, v) in &meta {
        meta_buf.push_str(&format!("{k}={v}\n"));
    }
    std::fs::write(out.join("meta.txt"), meta_buf)
        .map_err(|e| format!("cannot write meta.txt: {e}"))?;
    Ok(Prepared { train, held, meta })
}

/// Freeze the current component-hash heldout membership to a sorted id
/// file. Later prepares can pass it with --held-ids so the boundary
/// stays fixed as the corpus grows.
pub fn freeze_held_ids(data_dirs: &[PathBuf], out: &Path) -> Result<usize, String> {
    let rows = load_rows(data_dirs)?;
    if rows.is_empty() {
        return Err("no rows found in data dirs".into());
    }
    let mut seen: HashSet<&str> = HashSet::new();
    for r in &rows {
        if !seen.insert(r.id.as_str()) {
            return Err(format!("duplicate row id {}", r.id));
        }
    }
    let (_, held_idx) = split_indices(&rows, None);
    let mut ids: Vec<&str> = held_idx.iter().map(|&i| rows[i].id.as_str()).collect();
    ids.sort();
    let mut buf = format!(
        "# frozen held ids: component-hash split, {} rows\n",
        ids.len()
    );
    for id in &ids {
        buf.push_str(id);
        buf.push('\n');
    }
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
    }
    std::fs::write(out, buf).map_err(|e| format!("cannot write {}: {e}", out.display()))?;
    Ok(ids.len())
}

pub fn load_packed(dir: &Path) -> Result<PackedData, String> {
    let tokenizer = Tokenizer::load_text(&dir.join("tokenizer.txt"))?;
    let load_split = |name: &str| -> Result<Vec<PackedExample>, String> {
        let read_text_rows = |suffix: &str| -> Result<Vec<Vec<u32>>, String> {
            let lines = read_pack_lines(&dir.join(format!("{name}.{suffix}")))?;
            let mut out = Vec::with_capacity(lines.len());
            for line in &lines {
                let row = line
                    .split_whitespace()
                    .map(|w| {
                        w.parse::<u32>()
                            .map_err(|_| format!("bad token id {w:?} in {name}"))
                    })
                    .collect::<Result<Vec<u32>, String>>()?;
                out.push(row);
            }
            Ok(out)
        };
        let ids = match read_pack_bin(&dir.join(format!("{name}.ids")), 2)? {
            Some(rows) => rows,
            None => read_text_rows("ids")?,
        };
        let masks = match read_pack_bin(&dir.join(format!("{name}.mask")), 1)? {
            Some(rows) => rows,
            None => read_text_rows("mask")?,
        };
        let ex_lines = read_pack_lines(&dir.join(format!("{name}.exids")))?;
        if ids.len() != masks.len() || ids.len() != ex_lines.len() {
            return Err(format!("{name}: ids/mask/exids row counts differ"));
        }
        let mut out = Vec::with_capacity(ids.len());
        for ((ids, mask), exid) in ids.into_iter().zip(masks).zip(ex_lines) {
            if ids.len() != mask.len() {
                return Err(format!("{name}: ids/mask row length differ"));
            }
            out.push(PackedExample { ids, mask, exid });
        }
        Ok(out)
    };
    let train = load_split("train")?;
    let held = load_split("held")?;
    let vocab = tokenizer.len();
    for ex in train.iter().chain(held.iter()) {
        if let Some(&bad) = ex.ids.iter().find(|&&id| id as usize >= vocab) {
            return Err(format!(
                "packed ids contain token {bad} >= vocab size {vocab}"
            ));
        }
    }
    Ok((tokenizer, train, held))
}

/// Read `meta.txt` from a packed dir as key=value pairs.
pub fn read_meta(dir: &Path) -> Result<HashMap<String, String>, String> {
    let path = dir.join("meta.txt");
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut map = HashMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        }
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_seals_components() {
        let mk = |id: &str, u: &str, a: &str| RawRow {
            id: id.into(),
            system: None,
            thinking: None,
            code: None,
            turns: vec![("user".into(), u.into()), ("assistant".into(), a.into())],
        };
        let rows = vec![
            mk("r1", "hello there friend", "hello to you too friend"),
            mk("r2", "hello there friend", "hello to you too friend"), // dup of r1
            mk(
                "r3",
                "completely different topic here",
                "nothing alike at all now",
            ),
        ];
        let tok = Tokenizer::build_from_counts(
            &atom_counts(&["hello there friend hello to you too friend completely different topic here nothing alike at all now"]),
            200,
        );
        let packed: Vec<PackedExample> = rows.iter().map(|r| pack(r, &tok, false)).collect();
        let (train, held) = split_rows(&rows, packed, None);
        let in_train: Vec<&str> = train.iter().map(|e| e.exid.as_str()).collect();
        let in_held: Vec<&str> = held.iter().map(|e| e.exid.as_str()).collect();
        // r1 and r2 are the same content: same side, always.
        assert_eq!(in_train.contains(&"r1"), in_train.contains(&"r2"));
        assert_eq!(in_held.contains(&"r1"), in_held.contains(&"r2"));
        assert_eq!(train.len() + held.len(), 3);
        // Packing: starts bos, ends eos with mask 1, user masked out.
        let ex = train.first().or(held.first()).expect("some example");
        assert_eq!(ex.ids[0], BOS_ID);
        assert_eq!(*ex.ids.last().unwrap(), EOS_ID);
        assert_eq!(*ex.mask.last().unwrap(), 1);
        // No trailing SEP before EOS (packing-bug regression).
        assert_ne!(ex.ids[ex.ids.len() - 2], SEP_ID);
    }

    #[test]
    fn packs_system_prompt_as_masked_context() {
        let tok = Tokenizer::build_from_counts(
            &atom_counts(&["be brief and answer plainly hello there friend"]),
            200,
        );
        let system = "Be brief and answer plainly.";
        let row = RawRow {
            id: "r1".into(),
            system: Some(system.into()),
            thinking: None,
            code: None,
            turns: vec![
                ("user".into(), "hello there friend".into()),
                ("assistant".into(), "hello back to you".into()),
            ],
        };
        let ex = pack(&row, &tok, false);
        let mut want = vec![BOS_ID];
        want.extend(tok.encode(SYSTEM_MARKER));
        want.extend(tok.encode(system));
        want.push(SEP_ID);
        assert_eq!(&ex.ids[..want.len()], want.as_slice());
        assert!(
            ex.mask[..want.len()].iter().all(|&m| m == 0),
            "system prefix must be masked context"
        );
        assert_eq!(
            ex.ids[want.len()..].first(),
            tok.encode("hello there friend").first()
        );
        assert_eq!(*ex.ids.last().unwrap(), EOS_ID);
        assert_eq!(*ex.mask.last().unwrap(), 1);
        assert_ne!(ex.ids[ex.ids.len() - 2], SEP_ID);
    }

    #[test]
    fn system_prompt_does_not_join_components() {
        let tok = Tokenizer::build_from_counts(
            &atom_counts(&["be brief be short hello there friend hello to you too friend"]),
            200,
        );
        let rows = vec![
            RawRow {
                id: "r1".into(),
                system: Some("be brief".into()),
                thinking: None,
                code: None,
                turns: vec![
                    ("user".into(), "hello there friend".into()),
                    ("assistant".into(), "hello to you too friend".into()),
                ],
            },
            RawRow {
                id: "r2".into(),
                system: Some("be short".into()),
                thinking: None,
                code: None,
                turns: vec![
                    ("user".into(), "hello there friend".into()),
                    ("assistant".into(), "hello to you too friend".into()),
                ],
            },
        ];
        let packed: Vec<PackedExample> = rows.iter().map(|r| pack(r, &tok, false)).collect();
        let (train, _held) = split_rows(&rows, packed, None);
        let in_train = |id: &str| train.iter().any(|e| e.exid == id);
        assert_eq!(in_train("r1"), in_train("r2"));
    }

    #[test]
    fn frozen_held_ids_survive_text_edits() {
        // A frozen held list binds by id: rewriting r1's text (what a
        // curation echo pass does) cannot move it to train.
        let mk = |id: &str, u: &str, a: &str| RawRow {
            id: id.into(),
            system: None,
            thinking: None,
            code: None,
            turns: vec![("user".into(), u.into()), ("assistant".into(), a.into())],
        };
        let tok = Tokenizer::build_from_counts(
            &atom_counts(&["hello there friend hello to you too friend"]),
            200,
        );
        let mut rows = vec![
            mk("r1", "hello there friend", "hello to you too friend"),
            mk(
                "r2",
                "a different question here",
                "a different answer here now",
            ),
        ];
        let frozen: HashSet<String> = ["r1".to_string()].into_iter().collect();
        let packed: Vec<PackedExample> = rows.iter().map(|r| pack(r, &tok, false)).collect();
        let (_t, held) = split_rows(&rows, packed, Some(&frozen));
        assert_eq!(
            held.iter().map(|e| e.exid.as_str()).collect::<Vec<_>>(),
            vec!["r1"]
        );
        // Edit r1's prose completely; membership must not move.
        rows[0].turns[1].1 = "completely rewritten reply with new words".into();
        let packed2: Vec<PackedExample> = rows.iter().map(|r| pack(r, &tok, false)).collect();
        let (train2, held2) = split_rows(&rows, packed2, Some(&frozen));
        assert_eq!(
            held2.iter().map(|e| e.exid.as_str()).collect::<Vec<_>>(),
            vec!["r1"]
        );
        assert_eq!(train2.len(), 1);
    }

    #[test]
    fn loads_optional_system_prompt() {
        let dir = std::env::temp_dir().join(format!("tiny-model-system-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let line = r#"{"id":"r1","system":"Be brief.","turns":[{"role":"user","text":"hello there"},{"role":"assistant","text":"hello back now"}]}"#;
        std::fs::write(dir.join("rows.jsonl"), format!("{line}\n")).expect("write");
        let rows = load_rows(std::slice::from_ref(&dir)).expect("load");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].system.as_deref(), Some("Be brief."));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_parts_roundtrip_and_fallback() {
        let dir = std::env::temp_dir().join(format!("tiny-model-parts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("train.ids");
        let lines: Vec<String> = (0..20).map(|i| format!("{i} {}", "x".repeat(10))).collect();
        write_pack_file(&path, &lines, 80).expect("chunked write");
        assert!(pack_parts(&path).len() > 1);
        assert_eq!(read_pack_lines(&path).expect("chunked read"), lines);
        write_pack_file(&path, &lines[..2], 80).expect("single write");
        assert!(path.is_file());
        assert!(pack_parts(&path).is_empty());
        assert_eq!(read_pack_lines(&path).expect("single read"), lines[..2]);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn pack_bin_roundtrip_and_parts() {
        let dir = std::env::temp_dir().join(format!("tiny-model-bin-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let rows: Vec<Vec<u32>> = (0..20).map(|i| vec![i as u32, i as u32 + 1, 7]).collect();
        let path = dir.join("train.ids");
        let write = |small: &[Vec<u32>], max_bytes: usize| {
            write_pack_bin(&path, small, max_bytes, |row, buf| {
                buf.extend_from_slice(&(row.len() as u32).to_le_bytes());
                for &v in row {
                    buf.extend_from_slice(&(v as u16).to_le_bytes());
                }
                Ok(())
            })
        };
        write(&rows, 40).expect("chunked bin write");
        assert!(pack_parts(&path).len() > 1);
        let back = read_pack_bin(&path, 2).expect("bin read").expect("binary");
        assert_eq!(back, rows);
        write(&rows[..2], 4096).expect("single bin write");
        assert!(path.is_file());
        assert!(pack_parts(&path).is_empty());
        let back = read_pack_bin(&path, 2).expect("bin read").expect("binary");
        assert_eq!(back, rows[..2]);
        // A text file is reported as non-binary so the legacy reader runs.
        std::fs::write(&path, "1 2 3\n4 5\n").expect("text write");
        assert_eq!(read_pack_bin(&path, 2).expect("text probe"), None);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
