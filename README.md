# Datasets

![Rust](https://img.shields.io/badge/Rust-1.100.1-orange?logo=rust)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Status](https://img.shields.io/badge/status-building-yellow)

Small language models, built and trained in pure std Rust — no crates,
no Python, no exceptions. An English base corpus and a std-only Rust
corpus, deduped at generation time and gated at append time, training a
coding-guru model toward sub-1.0 validation loss.

## Status

<!-- status:start -->
- Corpus: 17,368 rows (4,523 Rust, 12,845 English); 2.14M tokens at the last prepare.
- Model v9: d24 L10, 94,700 params, vocab 1024, 18 epochs.
- Best heldout 1.8778 (epoch 14); probe: Rust-shaped replies, not coherent yet.
<!-- status:end -->

This block is replaced after every training run, not appended; see `agents.md`.

## Layout

- `pipeline/` — validation and curation engine (the only door rows enter through)
- `data/english/` — 100 categories of plain-English programming requests
- `data/rust/` — 100 categories of std-only Rust, every snippet compiled clean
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
