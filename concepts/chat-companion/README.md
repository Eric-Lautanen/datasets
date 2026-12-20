# Chat Companion

A zero-crate desktop chat app (std plus direct platform FFI) with a local model selector and an
animated full-body companion on the right. The left two-thirds holds the
transcript and input; Enter sends, Clear empties the chat, and the selector
lists every checkpoint under `models/runs`, including runs added later. The
right third is only the companion: there is no second chat or speech panel.
The figure lives in `src/avatar.rs`, drawn into a transparent sprite and
scaled onto the stage; its face, brows and mouth follow the mood, and its mouth
animates while a reply streams.

Run it from the repository root so the run directory is discoverable:

```bash
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --list-models
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --ask "what is a borrow in rust?"
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --demo
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --demo --mood=happy
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --demo --picker
cargo run --release --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --bench
```

`--demo` renders a sample conversation to a PNG in the temp folder and exits,
so the screen can be checked without waiting on input. `DATASET_RUNS` overrides
the checkpoint root if the app is run from elsewhere.

The model file format and the gated-DeltaNet forward pass are the same as in
`models/`; `brain.rs` reads them directly with no crate dependency. If no
checkpoint loads, the app falls back to short built-in replies so the chat,
clear, send and avatar states still work.

This is an operator-review concept app: no `VERIFIED` note has been written,
so it is not prepared into `data/rust/concepts.jsonl` yet.
