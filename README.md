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
- Corpus on disk: English 43,782 rows, Rust 23,096 rows (66,878 total). v17 prepared 62,106 rows (57,753 train / 4,353 heldout by content-component hash), 9.51M train tokens, vocab 1024, thinking masked as context.
- Model v15: d48 L12, 383,304 params; best heldout 1.1985 (epoch 47), train loss 0.9779; heldout domains en 1.3509 (n=2496), rs 0.8573 (n=1115).
- Model v16: vocab 1024, d96 L3, 431,334 params, thinking masked as context, 48 epochs with cosine LR annealed to zero, on 56,764 prepared rows (52,812 train / 3,952 heldout, 8.47M train tokens). Best heldout 1.1626 (epoch 44), then flat: 1.1632 at epoch 47, final 1.1634, train loss 0.9267. No overfit turn. Breakdown: en 1.3688 (n=2515), rs 0.8016 (n=1437).
- Probe (v16 best, 12 prompts, 48-token cap): 0/12 empty, 0 specials, 6/12 ended EOS (v15: 6/12); mostly grammatical but still topic-drift word salad, and code prompts run to the token cap mid-fence. Not coherent yet.
- v17: training started on the grown corpus (d64 L8 = 460,880 params, vocab 1024, 48 epochs, cosine to zero); results pending.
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
