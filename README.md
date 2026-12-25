# Datasets

![Rust](https://img.shields.io/badge/Rust-1.100.1-orange?logo=rust)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Status](https://img.shields.io/badge/status-building-yellow)

Small language models built and trained in zero-dependency Rust. The
pipeline, the model crate and most corpus examples use the Rust standard
library; where an example needs a real window or system service it uses
direct platform FFI into the operating system's own libraries, gated by
cfg, SAFETY comments, tests and clippy. No crates, no `[dependencies]`,
no Python. An English base corpus and a Rust corpus (std first, plus the
UI, concept and LLM-systems categories), deduped at append time and
validated through one door, training a coding-guru model toward sub-1.0
validation loss.

## Status

<!-- status:start -->
- Corpus: English 122,380 rows (92.7% of 132,000) and Rust 66,664 (35.3% of 189,000), 189,044 total; `validate` reports 0 errors in both lanes.
- Previous, v21 (complete): vocab 3072, d64 L12, 789,592 params. `heldout_tok` 1.2129, `heldout_macro` 1.8022; domain en 2.3135 / rs 0.8510. The 256-token probe ended EOS on 11 of 12 prompts but is still not coherent.
- Current, v22 (complete): 48 of 48 epochs, d96 L8, 1,084,528 params, vocab 2048, 153,604 train / 11,484 heldout rows, 23,349,798 train tokens. Best `heldout_tok` 1.0876, `heldout_macro` 1.5776 (epoch 47, `model_best.bin`); final epoch 48 `heldout_tok` 1.0881, `heldout_macro` 1.5782, train loss 0.9974. Lane breakdown last recorded at epoch 39: en 2.0546 / rs 0.8241.
- Probe (last recorded, epoch-25 checkpoint): still not coherent. None of the 12 prompts fully passes the rubric, but it is clearly better than epoch 21: the borrow, hash-map, shadowing and `mut` replies are sensible and two code blocks compile, while 1 of 12 still runs to the 256-token cap. 11 of 12 end on EOS. Loss alone is not the verdict.
<!-- status:end -->

This block is replaced after every training run, not appended; see `agents.md`.

## Layout

- `pipeline/` — validation and curation engine (the only door rows enter through)
- `data/english/` - English categories of plain-English programming requests
- `data/rust/` - Rust categories (std plus gated platform FFI), every snippet compiled clean
- `models/` — tokenizer, gated-DeltaNet trainer, checkpoints, probe bench

Rules, goals, and commands live in [agents.md](agents.md). Short version:
natural everyday English, echo the user's noun, zero crate dependencies,
no `#[allow]` anywhere, fmt + clippy clean with warnings denied, tests in
examples run through the tests gate, fix the row — never the check.

## Quickstart

```bash
cargo run --manifest-path pipeline/Cargo.toml -- gate
cargo run --release --manifest-path models/Cargo.toml -- prepare --data data/english,data/rust --out models/runs/v1
cargo run --release --manifest-path models/Cargo.toml -- train --data models/runs/v1 --out models/runs/v1/model --epochs 48
cargo run --release --manifest-path models/Cargo.toml -- probe --ckpt models/runs/v1/model_best.bin
```
