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
- Corpus on disk: English 50,046 rows, Rust 26,141 rows (76,187 total). v17 prepared 62,106 rows (57,753 train / 4,353 heldout by content-component hash), 9.51M train tokens, vocab 1024, thinking masked as context.
- Model v17: vocab 1024, d64 L8, 460,880 params, thinking masked as context, 48 epochs with cosine LR annealed to zero, on 62,106 prepared rows (57,753 train / 4,353 heldout, 9.51M train tokens). Best heldout 1.0822 (epoch 44); final epoch 48 1.0833, train loss 0.8520. Small late drift, 0.0011 up from the best, so epoch 44 is the checkpoint. Breakdown: en 1.2629 (n=2848), rs 0.7402 (n=1505) — v16 was en 1.3688, rs 0.8016.
- Weakest v17 heldout categories: en/regex 1.6426, en/greeting 1.5539, en/edge_cases 1.5473, en/apology 1.5158, en/troubleshooting 1.5093; strongest rs/bit_manipulation 1.1008 is the worst Rust category.
- Probe (v17 best, 20-prompt file, 48-token cap): 0/20 empty, 0 specials, 9/20 ended EOS; borrow, mut and closure prompts now answer in one sentence and stop, but code prompts still run to the cap mid-fence. Not coherent yet.
- Next: v18 runs `prepare --vocab auto` on the grown corpus, which should pick vocab 2048 (d64 L8, about 526k params). Loss is not comparable across that switch.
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
