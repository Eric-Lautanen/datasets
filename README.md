# Datasets

![Rust](https://img.shields.io/badge/Rust-1.100.1-orange?logo=rust)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Status](https://img.shields.io/badge/status-building-yellow)

Small language models, built and trained with the Rust standard library
only — no crates, no dependencies, no Python, no exceptions. An English
base corpus and a standard-library-only Rust corpus, deduped at generation
time and gated at append time, training a
coding-guru model toward sub-1.0 validation loss.

## Status

<!-- status:start -->
- Corpus on disk: English 94,297 rows, Rust 50,414 rows (144,711 total at last count).
- v20 prepared from the corpus: 134,685 train / 10,020 heldout rows by content-component hash, 20.34M train tokens, vocab 2048 (auto), predicted d96/L8, thinking masked as context.
- Model v19 (continuation): vocab 2048, d64 L12, 724,056 params. Best heldout **1.1932** (epoch 29); final epoch 32 was 1.1938 with train loss 0.8788. The run completed 395,872 steps at 3,179.6 tokens/s.
- v19 trail: the first full run crashed at epoch 17 (best 1.3534); continuing from it reached 1.3793, then 1.2817, then 1.1932. Each continuation started from the prior best checkpoint with a fresh, lower LR schedule.
- Probe (v19 best, 12-prompt file, 48-token cap): 0/12 empty, 0 specials, 4/12 ended EOS. Still not coherent: English replies are short and repetitive, and code prompts run to the cap mid-fence.
- Next: v21 training was stopped and its run folder removed to land the second quality/performance patch (token-weighted batch loss, heldout_tok logging, train-only vocab, leading-space atoms and '.' split, binary packed ids/masks, depth-favoring shape pick, Rust rep-penalty exemptions). Fresh prepare of the grown corpus (153,069 rows: 142,475 train / 10,594 heldout by content-component hash, 16.90M train tokens, vocab 3072 auto, predicted d64 L12 = 789,592 params, binary packed files 50 MB total, thinking masked as context) is ready; no training run started yet.
<!-- status:end -->

This block is replaced after every training run, not appended; see `agents.md`.

## Layout

- `pipeline/` — validation and curation engine (the only door rows enter through)
- `data/english/` - English categories of plain-English programming requests
- `data/rust/` - Rust categories, every snippet compiled clean
- `models/` — tokenizer, gated-DeltaNet trainer, checkpoints, probe bench

Rules, goals, and commands live in [agents.md](agents.md). Short version:
natural everyday English, echo the user's noun, no `#[allow]` anywhere,
fmt + clippy clean with warnings denied, fix the row — never the check.

## Quickstart

```bash
cargo run --manifest-path pipeline/Cargo.toml -- gate
cargo run --release --manifest-path models/Cargo.toml -- prepare --data data/english,data/rust --out models/runs/v1
cargo run --release --manifest-path models/Cargo.toml -- train --data models/runs/v1 --out models/runs/v1/model --epochs 48
cargo run --release --manifest-path models/Cargo.toml -- probe --ckpt models/runs/v1/model_best.bin
```
