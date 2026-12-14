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
- Corpus on disk: English 56,402 rows, Rust 30,496 rows (86,898 total). v18 prepared 76,371 rows (71,041 train / 5,330 heldout by content-component hash), 10.75M train tokens, vocab 1536 picked by auto, thinking masked as context.
- Model v18: vocab 1536, d64 L8, 493,648 params, thinking masked as context, 48 epochs with cosine LR annealed to zero. Best heldout 1.1719 (epoch 47); final epoch 48 1.1720, train loss 0.9101. Loss is not comparable to v17 (vocab 1024, 460,880 params): the heldout mix moved to n=3494 english / n=1836 rust.
- Breakdown v18: en 1.3887 (n=3494), rs 0.7593 (n=1836) — v17 was en 1.2629 (n=2848), rs 0.7402 (n=1505).
- Weakest v18 heldout categories: en/edge_cases 1.6527, en/clarification 1.6460, en/assumptions 1.6289, en/regex 1.6246, en/greeting 1.6141; worst Rust is rs/bit_manipulation 1.1408, as in v17. 110 english and 106 rust categories scored.
- Probe (v18 best, 20-prompt file, 48-token cap): 0/20 empty, 0 specials, 8/20 ended EOS (v17 was 9/20). Answers use the prompt nouns and stop on short turns, but they are still loose and say little; code prompts run to the cap inside the fence. Not coherent yet.
- Next: loss was still falling at epoch 48 (1.1725 at epoch 44, 1.1719 at 47), so v18 was short of data, not of steps. Keep the corpus growing, then rerun `prepare --vocab auto` and train longer.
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
