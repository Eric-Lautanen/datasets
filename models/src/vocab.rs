//! Dynamic vocabulary sizing from the corpus (the `--vocab auto` path).
//!
//! Growing the vocabulary buys shorter sequences: in this tokenizer an
//! unselected atom costs one token per character, a selected one costs
//! one token. It costs a bigger embedding table (`vocab * d`, tied, so
//! paid once) and it needs every entry to be seen often enough to
//! train. Past the point where common words are one token, extra
//! entries are undertrained rows in the softmax, not compression.
//!
//! Three gates, each measured from the corpus and the shape the
//! trainer will pick (see reported numbers from the web research in
//! models/README.md):
//!
//! 1. Exposure floor: an atom joins only if it appears at least
//!    `EXPOSURE_FLOOR / epochs` times, so every entry sees at least
//!    ~480 gradient updates over the whole schedule.
//! 2. Elasticity floor: keep growing while +1 percent vocab buys at
//!    least 0.10 percent fewer tokens (diminishing compression).
//! 3. Embedding share cap: the tied embedding may not exceed 25
//!    percent of the dynamic-shape parameter budget. Small models that
//!    spend more on the lookup table starve the layers (GPT-2 small
//!    sits at 31 percent, and that model is 124M params, ours is 0.5M).
//!
//! The chosen size is the largest ladder rung that passes all three.
//! It moves up by itself as the corpus grows: more rows raise the
//! exposure ceiling, the token budget and the reachable width.

use crate::model;
use crate::tokenizer::{AtomCounts, Tokenizer};

/// Candidate vocabulary sizes. Rungs, not every integer: the choice is
/// a coarse balance, and a rung keeps runs comparable.
pub const LADDER: [usize; 13] = [
    512, 768, 1024, 1536, 2048, 3072, 4096, 5120, 6144, 8192, 10240, 12288, 16384,
];

/// Occurrences times epochs an atom needs before it is worth a row.
const EXPOSURE_FLOOR: usize = 480;

/// Minimum relative token saving per relative vocab growth.
const ELASTICITY_FLOOR: f32 = 0.10;

/// Maximum share of the parameter budget the tied embedding may take.
const EMB_SHARE_CAP: f32 = 0.25;

#[derive(Debug, Clone)]
pub struct Plan {
    pub vocab: usize,
    pub tokens: usize,
    pub d: usize,
    pub layers: usize,
    pub params: usize,
    pub min_count: usize,
    pub data_ceiling: usize,
    pub reason: String,
}

impl Plan {
    pub fn summary(&self) -> String {
        format!(
            "vocab {} (text-only tokens {}, predicted d{} L{} {} params, embedding {:.1}%, exposure floor {} occurrences, atom ceiling {}, {})",
            self.vocab,
            self.tokens,
            self.d,
            self.layers,
            self.params,
            100.0 * (self.vocab * self.d) as f32 / self.params.max(1) as f32,
            self.min_count,
            self.data_ceiling,
            self.reason
        )
    }
}

/// Token count of the whole corpus at a given vocabulary size: every
/// atom costs one token when its entry is in the vocab, otherwise one
/// token per character (the tokenizer's fallback).
pub fn tokens_for(atoms: &AtomCounts, vocab: usize) -> usize {
    let keep = vocab
        .saturating_sub(Tokenizer::SINGLES)
        .min(atoms.freq.len());
    let mut saved = 0usize;
    for (atom, count) in &atoms.freq[..keep] {
        saved += (atom.chars().count() - 1) * count;
    }
    atoms.total.saturating_sub(saved)
}

pub fn plan(atoms: &AtomCounts, epochs: usize) -> Plan {
    let epochs = epochs.max(1);
    let min_count = (EXPOSURE_FLOOR / epochs).max(2);
    let data_ceiling = Tokenizer::SINGLES
        + atoms
            .freq
            .iter()
            .filter(|(_, count)| *count >= min_count)
            .count();

    let shape_for = |vocab: usize| {
        let tokens = tokens_for(atoms, vocab);
        let (d, layers, params) = model::dynamic_shape(vocab, tokens, epochs, None, None);
        (tokens, d, layers, params)
    };

    // A corpus too small for the ladder keeps everything it can learn.
    let mut best = LADDER[0].min(data_ceiling).max(Tokenizer::SINGLES + 1);
    let mut reason = "corpus atoms below the first rung".to_string();

    for i in 0..LADDER.len() {
        let vocab = LADDER[i];
        if vocab > data_ceiling {
            if i > 0 {
                break;
            }
            continue;
        }
        if i > 0 {
            let prev = LADDER[i - 1];
            let t_prev = tokens_for(atoms, prev);
            let t_cur = tokens_for(atoms, vocab);
            let grow = vocab as f32 / prev as f32 - 1.0;
            let save = (t_prev - t_cur) as f32 / t_prev.max(1) as f32;
            let elasticity = save / grow;
            if elasticity < ELASTICITY_FLOOR {
                reason = format!(
                    "stopped above {prev}: +{:.0}% vocab buys only {:.1}% fewer tokens",
                    100.0 * grow,
                    100.0 * save
                );
                break;
            }
            let (_, d, _, params) = shape_for(vocab);
            let share = (vocab * d) as f32 / params.max(1) as f32;
            if share > EMB_SHARE_CAP {
                reason = format!(
                    "stopped above {prev}: embedding would take {:.0}% of {} params at d{d}",
                    100.0 * share,
                    params
                );
                break;
            }
        }
        best = vocab;
        if i + 1 == LADDER.len() {
            reason = "top of the ladder".to_string();
        }
    }

    let (tokens, d, layers, params) = shape_for(best);
    Plan {
        vocab: best,
        tokens,
        d,
        layers,
        params,
        min_count,
        data_ceiling,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Heaps-like corpus: atom i appears big/i times; `scale` sets size.
    fn heaps_atoms(scale: usize) -> AtomCounts {
        let mut freq: Vec<(String, usize)> = Vec::new();
        let mut total = 0usize;
        for i in 1..=20_000usize {
            let count = scale / i;
            if count == 0 {
                break;
            }
            let atom = format!("word{i}");
            total += atom.chars().count() * count;
            freq.push((atom, count));
        }
        AtomCounts { freq, total }
    }

    #[test]
    fn bigger_corpus_buys_a_bigger_vocab() {
        let small = plan(&heaps_atoms(2000), 48);
        let big = plan(&heaps_atoms(400_000), 48);
        assert!(big.vocab >= small.vocab, "{} vs {}", big.vocab, small.vocab);
        assert!(big.params > small.params);
    }

    #[test]
    fn exposure_floor_sets_the_ceiling() {
        // Every atom appears once: with 48 epochs the floor is 10, so
        // nothing joins and the plan falls back to singletons.
        let mut freq: Vec<(String, usize)> = Vec::new();
        for i in 0..5_000usize {
            freq.push((format!("seenonce{i}"), 1));
        }
        let atoms = AtomCounts { freq, total: 5_000 };
        let p = plan(&atoms, 48);
        assert_eq!(p.vocab, Tokenizer::SINGLES + 1);
        assert_eq!(p.min_count, 10);
    }

    #[test]
    fn top_ladder_rung_fits_embedding_cap_on_large_corpus() {
        let mut freq: Vec<(String, usize)> = Vec::new();
        let mut total = 0usize;
        for i in 1..=20_000usize {
            let count = 60_000_000usize / i;
            let atom = format!("word{i}");
            total += atom.chars().count() * count;
            freq.push((atom, count));
        }
        let atoms = AtomCounts { freq, total };
        let top = LADDER[LADDER.len() - 1];
        let tokens = tokens_for(&atoms, top);
        let (d, _, params) = model::dynamic_shape(top, tokens, 48, None, None);
        let share = (top * d) as f32 / params.max(1) as f32;
        assert!(
            share <= EMB_SHARE_CAP,
            "vocab {top} at d{d} takes {:.1}% of {params} params",
            100.0 * share
        );
    }

    #[test]
    fn tokens_fall_and_are_monotone() {
        let atoms = heaps_atoms(400_000);
        let mut prev = usize::MAX;
        for v in LADDER {
            let t = tokens_for(&atoms, v);
            assert!(t <= prev, "{v}: {t} > {prev}");
            prev = t;
        }
        // All atoms at one token each: the total is the atom count.
        assert_eq!(tokens_for(&atoms, LADDER[LADDER.len() - 1]), {
            let keep = (LADDER[LADDER.len() - 1] - Tokenizer::SINGLES).min(atoms.freq.len());
            atoms.total
                - atoms.freq[..keep]
                    .iter()
                    .map(|(a, c)| (a.chars().count() - 1) * c)
                    .sum::<usize>()
        });
    }
}
