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
- Corpus: English 108,406 rows (83.4% of 130,000) and Rust 61,415 (32.5% of 189,000), 169,821 total; `validate` reports 0 errors in both lanes.
- Previous, v21 (complete): vocab 3072, d64 L12, 789,592 params. `heldout_tok` 1.2129, `heldout_macro` 1.8022; domain en 2.3135 / rs 0.8510. The 256-token probe ended EOS on 11 of 12 prompts but is still not coherent.
- Current, v22: 21 of 48 epochs done, d96 L8, 1,084,528 params, vocab 2048, 153,604 train / 11,484 heldout rows. Best so far `heldout_tok` 1.3070 (epoch 21), `heldout_macro` 1.7972 (epoch 21), train loss 1.2942; still falling slowly. Lane breakdown at epoch 19: en 2.2720 / rs 0.9967, worst in the thin request_english categories (tool_results_and_errors 3.15, tool_calling 3.10), so English prose still carries the loss.
- Probe (epoch-21 checkpoint): still not coherent. None of the 12 prompts fully passes the rubric; 4 of 12 run to the 256-token cap with runaway repetition (worse than epoch 19's 1 of 12) even though loss improved, and code replies remain malformed. Prose is occasionally sensible (the exit-code check), but loss alone is not the verdict.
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
