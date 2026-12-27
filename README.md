# Project Maya

![Rust](https://img.shields.io/badge/Rust-1.101.0-orange?logo=rust)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Status](https://img.shields.io/badge/status-building-yellow)

Project Maya builds and trains small language models from scratch in
zero-dependency Rust. The model calls itself Maya. The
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
- Corpus: English 124,700 rows (63.8% of total) and Rust 70,658 rows (36.2% of total), 195,358 total.
- Previous, v22 (complete): vocab 2048, d96 L8, 1,084,528 params. `heldout_tok` 1.0876, `heldout_macro` 1.5776; domain en 2.0181 / rs 0.7794. The 256-token probe ended EOS on 11 of 12 prompts and was still not coherent.
- Current, v23 (in progress, epoch 30 of 48): d96 L10, 1,404,788 params, vocab 3072, 175,932 train / 13,192 heldout rows, 27,972,378 train tokens. Best `model_best.bin` at epoch 29: `heldout_tok` 1.2715, `heldout_macro` 1.8273; epoch 30 `heldout_tok` 1.2668, `heldout_macro` 1.8276, train loss 1.2075. Breakdown of `model_best.bin`: en 2.3230 (n=8558) / rs 0.9118 (n=4634); worst categories are English (`scope_negotiation` 2.8653 n=47, `tool_results_and_errors` 2.8568 n=31, `conversation_repair` 2.8095 n=46).
- Probe (`model_best.bin`, `--tokens 256`): still not coherent. 0 of 12 empty; 12 of 12 end on EOS (no runaway loops). 5 of 12 emit Rust fences (#6, #7, #8, #10, #12), though #6 misses the concept, #8 mismatches prose and code, and #7, #10, #12 do not compile. #4 gives the right hash-map idiom; the rest are vague or wrong. Loss alone is not the verdict.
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
