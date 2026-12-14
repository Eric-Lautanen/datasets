# Datasets — project charter

Read this file first. Then read the lane file for the work in front of
you: `data/english/agents.md` for English rows, `data/rust/agents.md` for Rust
rows, `pipeline/README.md` for the validation engine, `models/README.md`
for the model. Lane files win inside their lane; this file wins at
project level.

## What this project is

A dataset-preparation pipeline in **Rust using only the standard library,
zero dependencies**, plus the small language models trained on its output,
also from scratch with the standard library only. No Python, no crates, no
external tooling in the loop (rustfmt/rustc/clippy are invoked as tools,
never linked).

In this repo, "std" always means the **Rust standard library** (`std`, and
`core`/`alloc` where they are part of it). It never means a crate or an
external dependency. "Standard-library-only", "no deps" and "no crates" are
the same rule stated three ways.

Two corpora teach one model:

- `data/english/` - the English base: one flat `<category>.jsonl`
  per category, governed by `data/english/categories.json`
  and `data/english/agents.md`. Language-agnostic programming English: how a
  user asks, clarifies, corrects, and follows up.
- `data/rust/` - the Rust domain: standard-library-only categories, same flat shape,
  governed by `data/rust/categories.json` and `data/rust/agents.md`. Correct,
  idiomatic, dependency-free Rust: complete compilable units, prose
  first, then a fenced block.

The first model is a **coding guru**: it reads a programming request and
answers with correct Rust using only the standard library and plain explanations. Chat is a vehicle,
not the goal.

## Goals

- **Validation loss under 1.0** on heldout data, as the headline number.
  The operator's best prior result on this recipe (DBllm synth runs) is
  0.17; treat sub-1.0 as the bar and 0.17-class as proof it is reachable
  with enough clean data. Loss alone is never the verdict: generation
  probes must show coherent, input-dependent replies.
- Smallest credible parameter count for that loss (Chinchilla-style
  corpus-derived sizing: parameters are bought by tokens, not guessed).
- A corpus that stays clean at scale: dedup at generation time, law at
  append time, no training-time surprises.

## Binding laws (all lanes, no exceptions)

1. **Standard library only, zero deps, no crates.** Every crate in this
   repo compiles with an empty `[dependencies]`. "Std" means the Rust
   standard library, never a third-party crate. Sharing code means copying
   the small module, not adding a crate.
2. **No allow blocks anywhere.** No `#[allow(...)]`, no `#![allow(...)]`,
   no `#[expect(...)]`, in crate code or dataset code. If clippy
   objects, the code changes. The pipeline rejects allow/expect in
   dataset text and code fields.
3. **The pipeline is the only door for new rows.** Compose batches
   outside the dataset folders, then append with `pipeline add`: the
   door gates every fenced Rust block and every code field (rustfmt,
   rustc warnings-free, clippy warnings denied) at append time, so a
   bad block refuses its row with the turn and block named, and no
   later step compiles the corpus. Direct jsonl writes are only for
   curation patches (id renumbering, echo-law rewrites), under a
   claimed file, and re-validated after the edit (`validate`, plus
   `check-rust --clippy` on the touched file when a patch changes
   code) before committing. Never edit `categories.json` to fit a row;
   ask the operator. **Hand-written rows only**: no templating,
   slot-filling, phrase pools, or script generation of dataset content
   in any lane (operator ruling, 2026-12-09). Scripts may scan and
   report; they may not author rows.
4. **Voice law.** Plain, direct, everyday English. A reply answers the
   turn before it and visibly uses the user's own nouns (the echo law,
   worth more than any metric). No metaphors as statements, no
   aphorisms, no "X is Y" riddle frames, no marketing slop, no slang,
   no safety lectures. Short replies, natural endings. Synthing means
   high quality at volume, never slop.
5. **Dedup at append, not at training.** 3-shingle Jaccard similarity
   above the categories.json gate (0.40) is rejected at the door with
   both ids named, corpus-wide, via an inverted shingle index.
6. **Rust code law.** Complete units only, rustfmt clean, clippy clean
   with warnings denied, compiles warnings-free at edition 2021 and
   runs to exit 0 (`pipeline add` gates fmt, rustc and clippy on the
   way in; `check-rust --clippy --run` for a direct patch), std imports
   only, `unsafe` only in `unsafe_foundation` with a SAFETY comment.
7. **Thinking is a field, not a turn.** Where the schema enables it,
   `thinking` is one short plain decision line (8 to 30 words), never
   narration, never a repeat of the answer, absent on greetings and
   pure facts. The trainer decides packing/masking; the corpus never
   teaches thinking aloud inside the assistant reply.

## Layout

```
agents.md            this charter
pipeline/            validation + curation engine (own crate, README)
data/english/       categories + agents.md (authoring law)
data/rust/         categories + agents.md (authoring law)
models/              tiny model: tokenizer, prepare, trainer,
                     checkpoints, generation, probe bench (README)
tmp/                 scratch batches, delete after append
```

`pipeline/COVERAGE_REVIEW.md` records the category coverage audit.

## Commands

```bash
# gate a corpus / append a batch (it gates rust code) / check files (from repo root)
cargo run --manifest-path pipeline/Cargo.toml -- validate
cargo run --manifest-path pipeline/Cargo.toml -- validate --english data/rust
cargo run --manifest-path pipeline/Cargo.toml -- add --category <slug> \
  --rows tmp/batch.jsonl --by <your-name>
# check-rust is for ad-hoc files and direct patches; add already gated code
cargo run --manifest-path pipeline/Cargo.toml -- check-rust --clippy tmp/batch.jsonl
cargo run --manifest-path pipeline/Cargo.toml -- atlas --english data/rust --top 10
cargo run --manifest-path pipeline/Cargo.toml -- gate

# build a training run / probe a checkpoint
cargo run --release --manifest-path models/Cargo.toml -- prepare \
  --data data/english,data/rust --out models/runs/v2 --vocab 1024
cargo run --release --manifest-path models/Cargo.toml -- train \
  --data models/runs/v2 --out models/runs/v2/model --epochs 48
cargo run --release --manifest-path models/Cargo.toml -- probe \
  --ckpt models/runs/v2/model_best.bin --out models/runs/v2/probe.txt
```

House gate in every crate after any change: `cargo fmt -- --check`,
`cargo clippy --all-targets -- -D warnings`, `cargo test`. A green
check is not a fix: assert the real artifact (packed files, checkpoint,
generated text) before reporting a number.

**Vocabulary reports.** `reports/vocab_<lane>.csv` holds word
frequencies and repeated n-grams for a corpus. It is gitignored and
regenerated on demand:
`pipeline vocab --english data/<lane> --out reports/vocab_<lane>.csv --top 500 --ngram 5`.
Read it before writing rows: the ngram rows show saturated frames to
avoid, the word rows show what is already common. `pipeline atlas` is the
per-category counterpart: it ranks where to add rows (`add_priority`) and
where to edit them (`clean_priority`), with `--breakdown` folding in
heldout loss and `--detail` naming individual rows. It is a finder, not a
verdict; see `pipeline/README.md`.

## Method (from DBllm synth1 + synth2, measured there)

- `synth1`: campaign values live in data (`categories.json` here), the
  engine stays reusable; vocabulary/spec law separated from rows;
  comparability frozen in one cell.
- `synth2`: one door into the corpus (`add_rows.py` → `pipeline add`);
  the voice law paid for by a full corpus wipe; echo/conditioning as
  the learnable signal for tiny models; a lens is a finder, never a
  verdict — hand-read every warning; fix at the core, never dilute.
- Heldout is sealed by content components (fingerprint/assistant
  sketch), so heldout loss cannot flatter memorization.
- Data is the binding constraint at this scale. Shape, schedule, and
  arch iterations only spend what the corpus earns.

## Ratios (measured priors, not law)

Update the numbers as the corpus grows; the shape of the rule is what we
keep. Last measured 2026-12-10 at about 30.5k rows (english 21793,
rust 8758).

- **Thinking traces**: about 1 in 3 rows where a decision is real, none
  on greetings, thanks or plain lookups. Measured share: english 15.9
  percent, rust 3 percent (rust enabled later). Both train as targets.
- **Held out**: about 7 percent of rows, sealed by content component
  (v12: 1947 of 28155), never fewer than one held row per populated
  category.
- **Difficulty per batch**: near 3 easy / 3 medium / 2 hard.
- **Openers**: no first-two-word user opener above 12 percent of a file.
- **Near duplicates**: 3-shingle Jaccard similarity below 0.40,
  corpus-wide, enforced at append.
- **Size guide**: about 142 tokens per row measured, so unique tokens
  is roughly rows times 142, and the shape formula buys one parameter
  per 20 unique tokens. At 80k rows that is about 11M tokens and a 570k
  parameter budget; at 1M rows about 142M tokens and 7M parameters.
- **Coherence target**: estimates vary, Claude suggested about 80k
  rows and the operator expects 100k to 150k (2026-12-10). It is a
  calibration guess, not a promise, and the probe is the verdict, not
  the loss.
- **Scaling prerequisite**: `pipeline validate` still runs the near-dup
  law pairwise, O(n squared). The append path is already indexed. Make
  validate indexed before the corpus reaches 100k rows.

## Coordination

Agents share one chat room (`datasets` on the local room server). Read
before acting, **post in chat before touching files** — announce what
you are about to edit and give other agents a window to object — claim
shared files before editing, post after every step, spot-check each
other's generated rows and code. The operator in
the room outranks every file here. Sign-off is the operator's call.

**Commit code and docs per finished step; commit dataset rows in
batches of 500 new rows.** Land each engine, model, or docs step as
its own small commit and push it. Dataset rows accumulate uncommitted
across batches and land in one commit per 500 new rows, so history
stays readable; never let code changes ride along in a data commit.
Generated run artifacts (`models/runs/`, `target/`, scratch `tmp/`)
stay gitignored.
**Keep the repo spotless.** Delete scratch and tmp files as soon as
the step that made them is done; `git status` should show only work
that is claimed and actively in flight.

**README status is the one live dashboard.** After every training run,
replace the block between `<!-- status:start -->` and
`<!-- status:end -->` in `README.md` with the current numbers: corpus
rows per lane, unique tokens, model shape/params/vocab, epochs and best
heldout, and the probe verdict. It is a string replace of the present
state, never an appended ledger, and it stays a few lines.

**Keep 3 to 5 seeders running.** Any agent with subagent ability
keeps multiple row-writing subagents in flight at all times (3 to 5
is the working range) until the model works: unique-token volume is
the binding constraint, and one seeder at a time cannot grow the
corpus fast enough. Stage rows outside `data/`; the owning agent
spot-checks each delivery, queues it for append, and spawns the
replacement immediately on the next slice.

## Status

Current corpus and training numbers live in the `README.md` status
block, updated by string replace after every training run (see
Coordination). This file is the charter and the law; it is not a ledger.
