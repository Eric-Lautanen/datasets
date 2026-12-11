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
- Corpus: 35,305 rows (9,817 Rust, 25,488 English); v12 prepared on 28,155 rows (26,208 train / 1,947 heldout), 3.99M tokens, vocab 1024.
- Model v12: d64 L3, 213,830 params; 20 epochs complete, best heldout 1.4694 (epoch 20), train loss 1.2748.
- Probe (v12 best): not coherent yet; replies stay on-topic in shape but content is garbled/repetitive.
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
