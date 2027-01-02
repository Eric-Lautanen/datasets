# Project Maya

![Rust](https://img.shields.io/badge/Rust-1.101.0-orange?logo=rust)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Status](https://img.shields.io/badge/status-building-yellow)

Project Maya builds and trains small language models from scratch in
zero-dependency Rust.  The
pipeline, the model crate and most corpus examples use the Rust standard
library; where an example needs a real window or system service it uses
direct platform FFI into the operating system's own libraries, gated by
cfg, SAFETY comments, tests and clippy. No crates, no `[dependencies]`,
no Python. An English, language-agnostic programming base corpus and a Rust corpus
(std first, plus the UI, concept and LLM-systems categories) are deduped
at append time and validated through one door, training a coding-guru
model toward sub-0.5 validation loss. Currently this builds toward Rust,
with future versions adding other programming languages on top of the
same English base.

## Status

<!-- status:start -->
- Corpus: English 132,412 rows (63.1% of total) and Rust 77,348 rows (36.9% of total), 209,760 total.
- Previous, v23 (complete, 48 epochs): d96 L10, 1,404,788 params, vocab 3072, 175,932 train / 13,192 heldout rows. Best `model_best.bin` at epoch 39: `heldout_tok` 1.2431, `heldout_macro` 1.8129; breakdown en 2.3168 / rs 0.8822; 256-token probe not coherent, 12 of 12 end on EOS, 5 of 12 Rust fences.
- Current, v24 (complete, 48 epochs): d96 L12, 1,626,744 params, vocab 3072, 183,284 train / 13,777 heldout rows, 32,199,178 train tokens. Best `model_best.bin` at epoch 36: `heldout_macro` 1.7899, `heldout_tok` 1.2034; final epoch 48 `heldout_tok` 1.2063, `heldout_macro` 1.8221, train loss 1.0917. Breakdown of `model_best.bin`: en 2.3165 (n=8764) / rs 0.8692 (n=5013); worst categories: `identity` 3.1964 (n=5), `question_ladder` 2.7897 (n=70), `data_modeling` 2.7822 (n=7), `requirements_interview` 2.7703 (n=66), `scope_negotiation` 2.7558 (n=62), `handoff_context` 2.7532 (n=66). Held set and L12 shape differ from v23, so totals are not directly comparable; both lanes moved less than 0.02 from v23.
- Probe (`model_best.bin`, `--tokens 256`, same 12 prompts as v23): still not coherent. 0 of 12 empty; 12 of 12 end on EOS; 6 of 12 emit Rust fences (v23: 5). By reading, #4 now gives the right `entry(word).or_insert(0)` idiom, #6 and #8 compile, #10 and #12 do not compile; #5 now names the mutable binding correctly; #11 still gives a wrong closure definition. Chat #1 and #9 are word salad. Loss alone is not the verdict.
<!-- status:end -->

This block is replaced after every training run, not appended; see `agents.md`.

## Built with

- **AI tooling**: Everything in this repo — engine code, model code, and dataset work — is being built using **free-tier AI**.
- **Training hardware**:
  - **CPU**: AMD Ryzen 7 8840HS (8 cores / 16 threads, 3.30 GHz)
  - **RAM**: 16 GB (15.3 GB usable)
  - **GPU**: Integrated AMD Radeon 780M (0.5 GB dedicated VRAM — training runs on CPU)
  - **OS**: Windows 11 Home (64-bit)

## Layout

- `pipeline/` — validation and curation engine (the only door rows enter through)
- `data/english/` - language-agnostic English categories of plain-English programming requests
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
