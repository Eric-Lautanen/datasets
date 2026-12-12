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
- Corpus on disk: English 37,028 rows (110 categories), Rust 20,808 rows (106 categories). v16 prepared 56,764 rows (52,812 train / 3,952 heldout by content-component hash), 8.47M train tokens, vocab 1024, thinking masked as context.
- Model v15: d48 L12, 383,304 params; 48 epochs complete, best heldout 1.1985 (epoch 47), train loss 0.9779; heldout domains en 1.3509 (n=2496), rs 0.8573 (n=1115).
- Model v16: training launched 2026-12-11 on the grown corpus, same protocol as v15 with cosine LR annealed to zero (previously floored at 10% of peak); results pending.
- Probe (v15 best): 0/12 empty, 0 specials, 6/12 ended EOS; replies are mostly grammatical but still topic-drift word salad, and code prompts hit the token cap mid-fence. Not coherent yet.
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
