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
- Corpus: English 125,404 rows (63.6% of total) and Rust 71,773 rows (36.4% of total), 197,177 total.
- Previous, v22 (complete): vocab 2048, d96 L8, 1,084,528 params. `heldout_tok` 1.0876, `heldout_macro` 1.5776; domain en 2.0181 / rs 0.7794. The 256-token probe ended EOS on 11 of 12 prompts and was still not coherent. Its heldout set differs from v23, so loss is not comparable across the two.
- Current, v23 (complete, 48 epochs): d96 L10, 1,404,788 params, vocab 3072, 175,932 train / 13,192 heldout rows, 27,972,378 train tokens. Epochs 1-23 came from the PyTorch state, 23-48 ran in Rust at bsz 64 and 14 workers. Best `model_best.bin` at epoch 39: `heldout_tok` 1.2431, `heldout_macro` 1.8129; final epoch 48 `heldout_tok` 1.2443, `heldout_macro` 1.8278, train loss 1.1283. Breakdown of `model_best.bin`: en 2.3168 (n=8558) / rs 0.8822 (n=4634); worst categories are English (`scope_negotiation` 2.8588 n=47, `tool_results_and_errors` 2.8453 n=31, `conversation_repair` 2.8166 n=46).
- Probe (`model_best.bin`, `--tokens 256`, same 12 prompts as v22): still not coherent, better than v22 on chat and structure. 0 of 12 empty; 12 of 12 end on EOS (v22 had 1 runaway loop). 5 of 12 emit Rust fences (v22: 2 of 12); by reading, 3 of the 5 compile (#6, #8, #12) but only #8 shows the asked feature (`mut`), with clumsy prose. #4 regressed: v22 gave the right `entry` idiom, v23 gives a wrong `HashMap::get` call. Loss alone is not the verdict.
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
