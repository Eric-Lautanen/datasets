# Chat Companion

A zero-crate desktop chat app (std plus direct platform FFI) with a local model selector and an
animated full-body companion on the right. The left two-thirds holds the
transcript and input; Enter sends, Clear empties the chat, and the selector
lists every checkpoint under `models/runs`, including runs added later. The
right third is only the companion: there is no second chat or speech panel.
The figure lives in `src/avatar.rs`, drawn into a transparent sprite and
scaled onto the stage; its face, brows and mouth follow the mood, and its mouth
animates while a reply streams.

The header has a Tools button that opens the harness panel. The panel lists
the five tool definitions in `src/harness.rs` (`list_files`, `read_file`,
`search`, `write_file`, `run_command`) with their descriptions and input
schemas, marks read tools as approved and write tools as needing explicit
confirmation, and shows the system prompt. The tools are definitions for
testing only; the app does not execute them yet. A System checkbox next to
Tools controls whether each send includes the system prompt and tool
definitions; uncheck it to send only the transcript turns. `--ask` includes
the system prompt unless you pass `--no-system`; `--model LABEL` selects a
checkpoint label such as `v24/model_best`. Each send uses the trained
packing format: `[bos] SYSTEM: <system prompt and tools> [sep] <user> [sep]
<assistant> [sep] ... <user> [sep]` and then generates the reply. The system
prompt is the first segment; every earlier transcript turn follows as plain
text, each separated by a `[sep]` token. When the vocab has the thinking
marker, the prompt ends with that marker after the last `[sep]`, matching
trained rows; the model then writes a reasoning segment up to `[sep]` before
the reply. Clear resets the transcript, so the
next send starts a new conversation. `--ask` sends one user turn in the same
format.

Run it from the repository root so the run directory is discoverable:

```bash
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --list-models
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --ask "what is a borrow in rust?"
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --ask "what is a borrow in rust?" --no-system --model v24/model_best
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --demo
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --demo --mood=happy
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --demo --picker
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --demo --tools
cargo run --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --demo --no-system
cargo run --release --quiet --manifest-path concepts/chat-companion/Cargo.toml -- --bench
```

`--demo` renders a sample conversation to a PNG in the temp folder and exits,
so the screen can be checked without waiting on input. `DATASET_RUNS` overrides
the checkpoint root if the app is run from elsewhere.

## Model and generation

The checkpoint loader, tokenizer and gated-DeltaNet forward pass come from
`models/src` through `#[path]` modules in `src/lib.rs`, with no crate
dependency. The app loads TMDL1 through TMDL4 checkpoints, including loops,
short conv and the n-gram table.

Replies use chat format: `[bos] prompt [sep]`, then the thinking marker when
the vocab has one, then a reasoning segment, a `[sep]` and the answer. Every
earlier transcript turn is included in the prompt until Clear empties the
transcript. Generation runs in
two stages: reasoning stops on `[sep]`, EOS or a 64-token cap, then the answer
starts after a `[sep]` and stops on EOS or a 512-token cap. Decoding is greedy
with the trainer's repetition penalty (1.15). Reasoning streams into a muted
`REASONING` inset panel at the top of the bot bubble, above the reply; it is
not included in later prompt turns or copied text. An empty reasoning segment
hides the panel. Each bot bubble shows why it stopped: `stopped: EOS` or
`stopped: cap 512`. `--ask` prints only the answer and the same stop reason.
The UI uses the reasoning stage only when the checkpoint run's `meta.txt`
records `thinking_as_target=true` and the vocab has the thinking marker.
Otherwise it generates the answer directly, matching the model tool's
default chat mode; checkpoints with `thinking_as_target=false` have an
untrained reasoning slot and would otherwise derail the answer. The current
corpus rows do not include system fields, so uncheck System for checkpoints
trained on rows without a system prompt. Prompt prefill and token generation run on a
worker thread and stream back to the UI, so the window stays responsive while
the long harness prompt is processed; Clear or a new send cancels the active
reply. The app's dev profile uses optimization so `cargo run --quiet` can
prefill the harness prompt within a few seconds while training is running.

If no checkpoint loads, the header shows the load error and a reply says
"No model is loaded."

## Input, transcript and clipboard

Typed text drops control characters and macOS private-use key codes; Windows
surrogate pairs are combined into one character, and Linux uses X11 UTF-8
lookup so accented letters survive.

Copy and paste use `Ctrl+C`/`Ctrl+V` on Windows and Linux, and `Cmd+C`/`Cmd+V`
on macOS. Copy takes the input text when it is not empty, otherwise the last
bot reply. Paste enters the input, turns line breaks and tabs into spaces, and
drops control characters.

Fenced Markdown code blocks keep their indentation, blank lines and line
breaks, hide the fence lines, wrap long lines by character, and draw in a dark
code band. Prose wraps as before.

The transcript starts at the newest message. New messages and streaming text
stay at the bottom while not scrolled; Up and Down move through older
messages.

This is an operator-review concept app: no `VERIFIED` note has been written,
so it is not prepared into `data/rust/concepts.jsonl` yet.
