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
validated through one door, training a coding-guru model toward sub-0.5
validation loss.

## Status

<!-- status:start -->
- Corpus: English 123,640 rows (93.7% of 132,000) and Rust 67,176 (35.5% of 189,000), 190,816 total; `validate` reports 0 errors in both lanes.
- Previous, v21 (complete): vocab 3072, d64 L12, 789,592 params. `heldout_tok` 1.2129, `heldout_macro` 1.8022; domain en 2.3135 / rs 0.8510. The 256-token probe ended EOS on 11 of 12 prompts but is still not coherent.
- Current, v22 (complete): 48 of 48 epochs, d96 L8, 1,084,528 params, vocab 2048, 153,604 train / 11,484 heldout rows, 23,349,798 train tokens. Best `heldout_tok` 1.0876, `heldout_macro` 1.5776 (epoch 47, `model_best.bin`); final epoch 48 `heldout_tok` 1.0881, `heldout_macro` 1.5782, train loss 0.9974. Full heldout breakdown of `model_best.bin`: en 2.0181 (n=7400) / rs 0.7794 (n=4084); worst categories are small-n English ones (`tool_results_and_errors` 3.0029 n=8, `tool_calling` 2.9497 n=9, `agent_coordination` 2.5382 n=11).
- Probe (`model_best.bin`, `--tokens 256`): still not coherent. 0 of 12 empty; 11 of 12 end on EOS; #7 (u32 overflow) runs away printing zeros to the 256-token cap. The hash-map (#4) and borrow (#3) replies are sensible, #6 and #10 emit Rust fences, but #10 does not compile and #5, #9, #11, #12 are vague or wrong. Loss alone is not the verdict.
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
