//! atlas: read-only measurement of the corpus, one row of numbers per
//! category plus an optional row-level detail file.
//!
//! The atlas never writes a corpus row, never edits a category file, and
//! never runs a compiler. It answers two questions for a seeder:
//!
//!   * `add_priority`   where the next hand-written rows buy the most
//!   * `clean_priority` where landed rows should be read and edited
//!
//! Both scores are finders, not verdicts. Every component is emitted as
//! its own CSV column so a score can be argued with, not trusted. The
//! optional `--breakdown` input is the plain text output of
//! `model eval --breakdown`, which supplies heldout loss without the
//! atlas having to train anything.

use crate::categories::Categories;
use crate::corpus::load_corpus;
use crate::validate::{
    exchange_echo_gap, has_rust_fence, prose_text, shingles, word_count, word_count_prose,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

pub const HEADER: &str = "domain,category,group,weight,rows,target,deficit,pct_target,chars,words,mean_prose_words,thinking_pct,fence_pct,opener_top_pct,opener_top_frame,zero_overlap_pct,repeated_reply_pct,easy_pct,medium_pct,hard_pct,intent_max_pct,novelty_pct,ngram_repeat_pct,heldout_loss,heldout_n,loss_excess,add_priority,clean_priority";

pub const DETAIL_HEADER: &str = "id,category,intent,difficulty,prose_words,chars,thinking,fence,opener_frame,zero_overlap,repeated_reply,row_novelty_pct";

#[derive(Debug, Clone)]
pub struct Opts {
    pub dir: PathBuf,
    pub out: Option<PathBuf>,
    pub detail: Option<PathBuf>,
    pub breakdown: Option<PathBuf>,
    pub top: usize,
    pub ngram: usize,
}

#[derive(Debug, Clone)]
pub struct RowStat {
    pub id: String,
    pub category: String,
    pub intent: String,
    pub difficulty: String,
    pub prose_words: usize,
    pub chars: usize,
    pub thinking: bool,
    pub fence: bool,
    pub opener_frame: String,
    pub zero_overlap: bool,
    pub repeated_reply: bool,
    pub novelty_pct: f64,
}

#[derive(Debug, Clone)]
pub struct CatStat {
    pub domain: String,
    pub category: String,
    pub group: String,
    pub weight: f64,
    pub rows: usize,
    pub target: i64,
    pub deficit: i64,
    pub pct_target: f64,
    pub chars: usize,
    pub words: usize,
    pub mean_prose_words: f64,
    pub thinking_pct: f64,
    pub fence_pct: f64,
    pub opener_top_pct: f64,
    pub opener_top_frame: String,
    pub zero_overlap_pct: f64,
    pub repeated_reply_pct: f64,
    pub easy_pct: f64,
    pub medium_pct: f64,
    pub hard_pct: f64,
    pub intent_max_pct: f64,
    pub novelty_pct: f64,
    pub ngram_repeat_pct: f64,
    pub heldout_loss: Option<f64>,
    pub heldout_n: f64,
    pub loss_excess: f64,
    pub add_priority: f64,
    pub clean_priority: f64,
}

#[derive(Debug, Default)]
struct Breakdown {
    cats: BTreeMap<(String, String), (f64, f64)>,
    domains: BTreeMap<String, f64>,
}

#[derive(Debug)]
pub struct Report {
    pub cats: Vec<CatStat>,
    pub rows: Vec<RowStat>,
    pub domain_loss: BTreeMap<String, f64>,
    pub breakdown_hits: usize,
    pub total_rows: usize,
    pub load_errors: usize,
    pub load_warnings: usize,
}

/// Prepared, borrowed-free view of one corpus row.
struct Item {
    index: usize,
    turns: Vec<(String, String)>,
    shingle_set: BTreeSet<String>,
    ngrams: Vec<String>,
    prose: String,
    opener: String,
    echo_gap: bool,
    chars: usize,
    fence: bool,
}

fn pct(part: usize, whole: usize) -> f64 {
    if whole == 0 {
        0.0
    } else {
        100.0 * part as f64 / whole as f64
    }
}

fn clamp01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}

fn words_of(text: &str) -> Vec<String> {
    prose_text(text)
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .collect()
}

/// First two words of the first user turn, lowercased with punctuation
/// trimmed. Exactly the frame `corpus.rs` counts for
/// `opener_concentration`, so the atlas column and the validate warning
/// can be compared directly.
fn opener_frame(text: &str) -> String {
    text.split_whitespace()
        .take(2)
        .map(|w| {
            w.trim_matches(|c: char| !c.is_ascii_alphanumeric())
                .to_ascii_lowercase()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn conversation_text(turns: &[(String, String)]) -> String {
    turns
        .iter()
        .map(|(_, t)| t.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse_breakdown(path: &Path) -> Result<Breakdown, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read breakdown {}: {e}", path.display()))?;
    let mut out = Breakdown::default();
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let loss = parts
            .iter()
            .find_map(|p| p.strip_prefix("loss="))
            .and_then(|v| v.parse::<f64>().ok());
        let n = parts
            .iter()
            .find_map(|p| p.strip_prefix("n="))
            .and_then(|v| v.parse::<f64>().ok());
        let (Some(loss), Some(n)) = (loss, n) else {
            continue;
        };
        match (parts.first(), parts.get(1)) {
            (Some(&"domain"), Some(d)) => {
                out.domains.insert((*d).to_string(), loss);
            }
            (Some(key), _) => {
                if let Some((d, c)) = key.split_once('/') {
                    out.cats.insert((d.to_string(), c.to_string()), (loss, n));
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

fn csv_escape(s: &str) -> String {
    if s.contains(['"', ',', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn opt(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x:.4}"),
        None => String::new(),
    }
}

impl CatStat {
    pub fn csv_row(&self) -> String {
        format!(
            "{},{},{},{:.2},{},{},{},{:.1},{},{},{:.1},{:.1},{:.1},{:.1},{},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{},{:.0},{:.4},{:.1},{:.1}",
            self.domain,
            self.category,
            self.group,
            self.weight,
            self.rows,
            self.target,
            self.deficit,
            self.pct_target,
            self.chars,
            self.words,
            self.mean_prose_words,
            self.thinking_pct,
            self.fence_pct,
            self.opener_top_pct,
            csv_escape(&self.opener_top_frame),
            self.zero_overlap_pct,
            self.repeated_reply_pct,
            self.easy_pct,
            self.medium_pct,
            self.hard_pct,
            self.intent_max_pct,
            self.novelty_pct,
            self.ngram_repeat_pct,
            opt(self.heldout_loss),
            self.heldout_n,
            self.loss_excess,
            self.add_priority,
            self.clean_priority,
        )
    }
}

impl RowStat {
    pub fn csv_row(&self) -> String {
        format!(
            "{},{},{},{},{},{},{},{},{},{},{},{:.1}",
            self.id,
            self.category,
            self.intent,
            self.difficulty,
            self.prose_words,
            self.chars,
            u8::from(self.thinking),
            u8::from(self.fence),
            csv_escape(&self.opener_frame),
            u8::from(self.zero_overlap),
            u8::from(self.repeated_reply),
            self.novelty_pct,
        )
    }
}

fn make_item(
    index: usize,
    turns: Vec<(String, String)>,
    ngram: usize,
    shingle_size: usize,
) -> Item {
    let text = conversation_text(&turns);
    let toks = words_of(&text);
    let ngrams = toks
        .windows(ngram.max(2))
        .map(|w| w.join(" "))
        .collect::<Vec<_>>();
    let mut chars = 0usize;
    let mut fence = false;
    let mut echo_gap = false;
    for (role, t) in &turns {
        chars += t.len();
        if role == "assistant" && has_rust_fence(t) {
            fence = true;
        }
    }
    for pair in turns.chunks(2) {
        if pair.len() == 2 && pair[0].0 == "user" && pair[1].0 == "assistant" {
            echo_gap |= exchange_echo_gap(&pair[0].1, &pair[1].1);
        }
    }
    let opener = turns
        .first()
        .filter(|(r, _)| r == "user")
        .map(|(_, t)| opener_frame(t))
        .unwrap_or_default();
    let prose = turns
        .iter()
        .filter(|(r, _)| r == "assistant")
        .map(|(_, t)| prose_text(t).trim().to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    Item {
        index,
        shingle_set: shingles(&text, shingle_size),
        turns,
        ngrams,
        prose,
        opener,
        echo_gap,
        chars,
        fence,
    }
}

pub fn run(opts: &Opts) -> Result<Report, String> {
    let loaded = load_corpus(&opts.dir)?;
    let cats: Categories = loaded
        .categories
        .clone()
        .ok_or_else(|| format!("no categories.json in {}", opts.dir.display()))?;
    let domain = cats.rules.id_prefix.clone();
    let breakdown = match &opts.breakdown {
        Some(p) => parse_breakdown(p)?,
        None => Breakdown::default(),
    };

    let mut by_cat: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, e) in loaded.rows.iter().enumerate() {
        by_cat.entry(e.row.category.clone()).or_default().push(i);
    }

    let mut cat_stats = Vec::new();
    let mut row_stats = Vec::new();
    for cat in &cats.categories {
        let indices = by_cat.get(&cat.name).cloned().unwrap_or_default();
        let items: Vec<Item> = indices
            .iter()
            .map(|&i| {
                make_item(
                    i,
                    loaded.rows[i].row.turns.clone(),
                    opts.ngram,
                    cats.rules.shingle_size,
                )
            })
            .collect();
        let n = items.len();

        let mut shingle_counts: HashMap<&str, usize> = HashMap::new();
        let mut gram_counts: HashMap<&str, usize> = HashMap::new();
        let mut reply_counts: HashMap<&str, usize> = HashMap::new();
        let mut opener_counts: HashMap<&str, usize> = HashMap::new();
        let mut intent_counts: HashMap<&str, usize> = HashMap::new();
        let mut diff_counts: HashMap<&str, usize> = HashMap::new();
        let mut gram_total = 0usize;
        let mut thinking = 0usize;
        let mut chars = 0usize;
        let mut words = 0usize;
        let mut prose_word_sum = 0usize;
        let mut prose_turns = 0usize;
        let mut exchanges = 0usize;
        let mut echo_gaps = 0usize;
        let mut fence_rows = 0usize;
        let mut novelty_sum = 0.0;

        for r in &items {
            for s in &r.shingle_set {
                *shingle_counts.entry(s.as_str()).or_insert(0) += 1;
            }
            for g in &r.ngrams {
                *gram_counts.entry(g.as_str()).or_insert(0) += 1;
                gram_total += 1;
            }
            *reply_counts.entry(r.prose.as_str()).or_insert(0) += 1;
            *opener_counts.entry(r.opener.as_str()).or_insert(0) += 1;
            let row = &loaded.rows[r.index].row;
            *intent_counts.entry(row.intent.as_str()).or_insert(0) += 1;
            *diff_counts.entry(row.difficulty.as_str()).or_insert(0) += 1;
            if row.thinking.is_some() {
                thinking += 1;
            }
            chars += r.chars;
            for (role, t) in &r.turns {
                words += word_count(t);
                if role == "assistant" {
                    prose_word_sum += word_count_prose(t);
                    prose_turns += 1;
                }
            }
            for pair in r.turns.chunks(2) {
                if pair.len() == 2 && pair[0].0 == "user" && pair[1].0 == "assistant" {
                    exchanges += 1;
                    if exchange_echo_gap(&pair[0].1, &pair[1].1) {
                        echo_gaps += 1;
                    }
                }
            }
            if r.fence {
                fence_rows += 1;
            }
        }

        let mut novelties = Vec::with_capacity(n);
        for r in &items {
            let unique = r
                .shingle_set
                .iter()
                .filter(|s| shingle_counts.get(s.as_str()) == Some(&1))
                .count();
            let v = pct(unique, r.shingle_set.len());
            novelty_sum += v;
            novelties.push(v);
        }
        let gram_repeat = items
            .iter()
            .flat_map(|r| r.ngrams.iter())
            .filter(|g| gram_counts.get(g.as_str()).is_some_and(|c| *c > 1))
            .count();
        let repeated = items
            .iter()
            .filter(|r| reply_counts.get(r.prose.as_str()).is_some_and(|c| *c > 1))
            .count();
        let top_opener = opener_counts
            .iter()
            .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
            .map(|(k, v)| ((*k).to_string(), *v))
            .unwrap_or_default();

        let novelty_pct = if n == 0 { 0.0 } else { novelty_sum / n as f64 };
        let ngram_repeat_pct = pct(gram_repeat, gram_total);
        let zero_overlap_pct = pct(echo_gaps, exchanges);
        let opener_top_pct = pct(top_opener.1, n);
        let easy_pct = pct(diff_counts.get("easy").copied().unwrap_or(0), n);
        let medium_pct = pct(diff_counts.get("medium").copied().unwrap_or(0), n);
        let hard_pct = pct(diff_counts.get("hard").copied().unwrap_or(0), n);
        let intent_max_pct = intent_counts
            .values()
            .copied()
            .max()
            .map(|v| pct(v, n))
            .unwrap_or(0.0);

        let (heldout_loss, heldout_n) = breakdown
            .cats
            .get(&(domain.clone(), cat.name.clone()))
            .copied()
            .unzip();
        let domain_mean = breakdown.domains.get(&domain).copied().unwrap_or(0.0);
        let loss_excess = match heldout_loss {
            Some(l) if domain_mean > 0.0 => l - domain_mean,
            _ => 0.0,
        };

        let (add_priority, clean_priority) = scores(&ScoreInput {
            rows: n,
            target: cat.target_rows,
            weight: cat.weight,
            intents: cat.intents.len(),
            novelty_pct,
            ngram_repeat_pct,
            zero_overlap_pct,
            opener_top_pct,
            easy_pct,
            medium_pct,
            hard_pct,
            intent_max_pct,
            domain_mean,
            loss_excess,
            zero_overlap_ceiling: cats.rules.zero_overlap_ceiling,
            opener_share_ceiling: cats.rules.opener_share_ceiling,
        });

        cat_stats.push(CatStat {
            domain: domain.clone(),
            category: cat.name.clone(),
            group: cat.group.clone(),
            weight: cat.weight,
            rows: n,
            target: cat.target_rows,
            deficit: (cat.target_rows - n as i64).max(0),
            pct_target: if cat.target_rows > 0 {
                pct(n, cat.target_rows as usize)
            } else {
                0.0
            },
            chars,
            words,
            mean_prose_words: if prose_turns == 0 {
                0.0
            } else {
                prose_word_sum as f64 / prose_turns as f64
            },
            thinking_pct: pct(thinking, n),
            fence_pct: pct(fence_rows, n),
            opener_top_pct,
            opener_top_frame: top_opener.0,
            zero_overlap_pct,
            repeated_reply_pct: pct(repeated, n),
            easy_pct,
            medium_pct,
            hard_pct,
            intent_max_pct,
            novelty_pct,
            ngram_repeat_pct,
            heldout_loss,
            heldout_n: heldout_n.unwrap_or(0.0),
            loss_excess,
            add_priority,
            clean_priority,
        });

        for (k, r) in items.iter().enumerate() {
            let row = &loaded.rows[r.index].row;
            row_stats.push(RowStat {
                id: row.id.clone(),
                category: cat.name.clone(),
                intent: row.intent.clone(),
                difficulty: row.difficulty.clone(),
                prose_words: r
                    .turns
                    .iter()
                    .filter(|(role, _)| role == "assistant")
                    .map(|(_, t)| word_count_prose(t))
                    .sum(),
                chars: r.chars,
                thinking: row.thinking.is_some(),
                fence: r.fence,
                opener_frame: r.opener.clone(),
                zero_overlap: r.echo_gap,
                repeated_reply: reply_counts.get(r.prose.as_str()).is_some_and(|c| *c > 1),
                novelty_pct: novelties[k],
            });
        }
    }

    Ok(Report {
        cats: cat_stats,
        rows: row_stats,
        domain_loss: breakdown.domains,
        breakdown_hits: breakdown.cats.len(),
        total_rows: loaded.counts.values().sum(),
        load_errors: loaded.errors.len(),
        load_warnings: loaded.warnings.len(),
    })
}

/// All the inputs to the two scores, gathered in one place so the
/// formula stays readable and no function needs a long argument list.
struct ScoreInput {
    rows: usize,
    target: i64,
    weight: f64,
    intents: usize,
    novelty_pct: f64,
    ngram_repeat_pct: f64,
    zero_overlap_pct: f64,
    opener_top_pct: f64,
    easy_pct: f64,
    medium_pct: f64,
    hard_pct: f64,
    intent_max_pct: f64,
    domain_mean: f64,
    loss_excess: f64,
    zero_overlap_ceiling: f64,
    opener_share_ceiling: f64,
}

/// The two documented scores. Every term is clamped to [0, 1] so the
/// result is a 0..100 number whose weights can be read off the formula.
fn scores(i: &ScoreInput) -> (f64, f64) {
    let deficit = (i.target - i.rows as i64).max(0);
    let deficit_norm = if i.target > 0 {
        clamp01(deficit as f64 / i.target as f64)
    } else {
        0.0
    };
    let loss_norm = if i.domain_mean > 0.0 {
        clamp01(i.loss_excess / (0.30 * i.domain_mean))
    } else {
        0.0
    };
    let add = 100.0
        * (0.50 * clamp01(deficit_norm * i.weight / 1.3)
            + 0.30 * loss_norm
            + 0.20 * clamp01(i.novelty_pct / 100.0));

    let voice_debt = clamp01((i.zero_overlap_pct / 100.0 - i.zero_overlap_ceiling) / 0.30);
    let opener_debt = clamp01((i.opener_top_pct / 100.0 - i.opener_share_ceiling) / 0.30);
    let saturation = clamp01(i.ngram_repeat_pct / 100.0);
    let difficulty_dev = ((i.easy_pct / 100.0 - 0.375).abs()
        + (i.medium_pct / 100.0 - 0.375).abs()
        + (i.hard_pct / 100.0 - 0.25).abs())
        / 2.0;
    let even = if i.intents == 0 {
        1.0
    } else {
        1.0 / i.intents as f64
    };
    let skew = if even < 1.0 {
        clamp01((i.intent_max_pct / 100.0 - even) / (1.0 - even))
    } else {
        0.0
    };
    let mix_debt = clamp01((difficulty_dev + skew) / 2.0);
    let clean =
        100.0 * (0.35 * voice_debt + 0.25 * opener_debt + 0.25 * saturation + 0.15 * mix_debt);
    (add, clean)
}

#[cfg(test)]
mod tests {
    use super::{clamp01, opener_frame, parse_breakdown, pct, words_of};

    #[test]
    fn opener_is_first_two_words() {
        assert_eq!(opener_frame("How do I add that?"), "how do");
        assert_eq!(opener_frame("..."), "");
    }

    #[test]
    fn pct_handles_zero() {
        assert_eq!(pct(3, 0), 0.0);
        assert_eq!(pct(1, 4), 25.0);
    }

    #[test]
    fn clamp_is_unit_interval() {
        assert_eq!(clamp01(-2.0), 0.0);
        assert_eq!(clamp01(9.0), 1.0);
        assert_eq!(clamp01(0.4), 0.4);
    }

    #[test]
    fn words_of_drops_fences() {
        let w = words_of("plain words here\n```rust\nfn main() {}\n```");
        assert!(w.contains(&"words".to_string()));
        assert!(!w.contains(&"rust".to_string()));
    }

    #[test]
    fn breakdown_parser_reads_both_line_shapes() {
        let dir = std::env::temp_dir().join("pipeline_atlas_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("bd.txt");
        std::fs::write(
            &path,
            "en/edge_cases loss=1.6527 n=123\ndomain en loss=1.3887 n=3494\n",
        )
        .expect("write");
        let b = parse_breakdown(&path).expect("parse");
        assert_eq!(b.domains.get("en"), Some(&1.3887));
        assert_eq!(
            b.cats.get(&("en".to_string(), "edge_cases".to_string())),
            Some(&(1.6527, 123.0))
        );
        let _ = std::fs::remove_file(&path);
    }
}
