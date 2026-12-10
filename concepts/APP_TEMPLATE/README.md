# Concept app template

Copy this folder to `concepts/<app-name>/` and fill it in with the operator.

Required files:

- `concept.json` — the manifest described in `concepts/agents.md` §4.
  `files` is in build order; `step` and `role` become the row's user turn
  and the assistant's first sentence.
- `Cargo.toml` — `[package] edition = "2021"`, empty `[dependencies]`.
- `src/main.rs` — entry point and a runnable demonstration.
- `src/<module>.rs` — one responsibility per module.
- `README.md` — what the concept teaches and the commands to run it.
- `VERIFIED` — written by the operator after review: date, reviewer, and
  the command that was run.

No `target/`, binaries, lock files, downloads, or scratch output. No crate
dependencies, no lint suppression, no `unsafe`, no stubs. Comments are
added only after the app is finished and approved; iteration code stays
uncommented.

When the app is approved, the concepts prep step turns the whole folder
into one multi-turn row in `data/rust/concepts.jsonl`.
