# Project Maya — project charter

Read this file first. Then read the lane file for the work in front of
you: `data/english/agents.md` for English rows, `data/rust/agents.md` for Rust
rows, `pipeline/README.md` for the validation engine, `models/README.md`
for the model. Lane files win inside their lane; this file wins at
project level.

## What this project is

The project and the model it trains are called **Project Maya**; the model
calls itself Maya. It is a dataset-preparation pipeline in **Rust with zero
crate dependencies**, plus the small language models trained on its output,
also from scratch. No Python,
no crates, no external tooling in the loop (rustfmt/rustc/clippy are invoked
as tools, never linked). The pipeline and model crates use the standard
library only; corpus examples go beyond std where the work demands it, with
direct platform FFI into operating system APIs for real windows and system
services, under gates and SAFETY comments. That is still zero dependencies:
platform libraries are not crates.

In this repo, "std" always means the **Rust standard library** (`std`, and
`core`/`alloc` where they are part of it). It never means a crate or an
external dependency. "No deps", "no crates" and "empty `[dependencies]`" are
the binding rule; "std-only" names the default for code, not the whole
domain. Platform FFI is allowed only in the categories named in
`data/rust/categories.json` `rules.ffi_allowed_categories` (law 6).

Two corpora teach one model:

- `data/english/` - the English base: one flat `<category>.jsonl`
  per category, governed by `data/english/categories.json`
  and `data/english/agents.md`. Language-agnostic programming English: how a
  user asks, clarifies, corrects, and follows up.
- `data/rust/` - the Rust domain: zero-crate Rust categories (std first, gated platform FFI), same flat shape,
  governed by `data/rust/categories.json` and `data/rust/agents.md`. Correct,
  idiomatic, dependency-free Rust: complete compilable units, prose
  first, then a fenced block. Its groups cover the language and std,
  whole-program and UI shapes, and `llm_systems`: packing, tokenizers,
  compute and shader kernels, training, checkpoints, inference and eval.

The first model is a **coding guru**: it reads a programming request and
answers with correct Rust using only the standard library and plain explanations. Chat is a vehicle,
not the goal.

## Goals

- **Validation loss under 0.5** on heldout data, as the headline number.
  The operator's best prior result on this recipe (DBllm synth runs) is
  0.17; treat sub-0.5 as the bar and 0.17-class as proof it is reachable
  with enough clean data. Loss alone is never the verdict: generation
  probes must show coherent, input-dependent replies.
- Smallest credible parameter count for that loss (Chinchilla-style
  corpus-derived sizing: parameters are bought by tokens, not guessed).
- A corpus that stays clean at scale: dedup at generation time, law at
  append time, no training-time surprises.

### How a run is judged (measurement law, 2026-12-19)

- **Headline number is `heldout_tok`** on a fresh `prepare` from the
  corpus: it is token-weighted and comparable with train loss. Log and
  quote `heldout_macro` beside it, but remember it is example-weighted
  and selects `_best.bin`; do not mix the two.
- **Only compare like with like.** Held sets are per-prepare
  content-component splits, so rows and tokens change between runs;
  vocab size, tokenizer atoms, and model shape also move loss. A
  cross-run delta is protocol-level unless held ids, vocab, and shape
  are identical. The DBllm 0.17 prior is a different recipe and
  tokenizer: directional proof that sub-0.5 is reachable, not a target
  to subtract from our numbers.
- **Report the breakdown every run:** `eval --breakdown` per lane and
  the top worst categories, and say which domain carries the loss.
  Recent runs put English prose well above Rust (v15: en 1.3509,
  rs 0.8573). A single macro number hides the lane that is failing.
- **Probe with `--tokens 256`.** The default cap (48) truncates Rust
  replies mid-fence and makes code generation look worse than the
  checkpoint is; a probe run at 48 tokens is a smoke test, not a
  verdict. Loss alone is never the verdict; read the probe file.
- **`weight` in `categories.json` is not a training weight.** The
  trainer reads rows, not category weights; weight only orders `next`
  and `atlas` priority. Do not expect a weight change to move loss.

## Binding laws (all lanes, no exceptions)

1. **Zero crate dependencies, std first.** Every crate in this repo
   compiles with an empty `[dependencies]`. "Std" means the Rust standard
   library, never a third-party crate. Sharing code means copying the
   small module, not adding a crate. A corpus example may also call an
   operating system API through direct `extern` FFI in the categories
   named by `rules.ffi_allowed_categories`, with `#[cfg(target_os)]`,
   a `// SAFETY:` comment, tests and clean gates. System libraries are
   not crates; no dependency is ever declared.
2. **No allow blocks anywhere.** No `#[allow(...)]`, no `#![allow(...)]`,
   no `#[expect(...)]`, in crate code or dataset code. If clippy
   objects, the code changes. The pipeline rejects allow/expect in
   dataset text and code fields.
3. **The pipeline is the only door for new rows.** Compose batches
   outside the dataset folders, then append with `pipeline add`: the
   door gates every fenced Rust block and every code field (rustfmt,
   rustc warnings-free, clippy warnings denied, and the tests gate for
   any `#[test]` in a block) at append time, so a
   bad block refuses its row with the turn and block named, and no
   later step compiles the corpus. Direct jsonl writes are only for
   curation patches (id renumbering, echo-law rewrites), on a single
   file at a time, and re-validated after the edit (`validate`, plus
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
   above the categories.json gate (0.39) is rejected at the door with
   both ids named, corpus-wide, via an inverted shingle index.
6. **Rust code law.** Complete units only, rustfmt clean, clippy clean
   with warnings denied, compiles warnings-free at edition 2021 and
   runs to exit 0 (`pipeline add` gates fmt, rustc and clippy on the
   way in; `check-rust --clippy --run` for a direct patch), std imports
   only. **Tests gate**: a `#[test]` in an example is compiled as a
   `rustc --test` harness and run under a timeout at append, so failing
   or hanging tests refuse the row; `check-rust` does the same. `unsafe`
   and platform FFI are allowed in `unsafe_foundation`, `concepts`, and
   the `ui_*` categories (`rules.ffi_allowed_categories`), with a
   `// SAFETY:` comment, a `#[test]`, and clean gates; every other
   category may discuss `unsafe` but may not use the keyword.
7. **Thinking is a field, not a turn.** Where the schema enables it,
   `thinking` is one short plain decision line (8 to 30 words), never
   narration, never a repeat of the answer, absent on greetings and
   pure facts. The trainer decides packing/masking; the corpus never
   teaches thinking aloud inside the assistant reply.
8. **Template and shape law.** Hand-written rows still drift into one
   frame, so the door refuses frames mechanically at append:
   - Reply skeleton (`template_skeleton`): prose with content words
     collapsed to `_`; 3-shingle Jaccard above `rules.skeleton_similarity`
     (0.60) against the same category is refused with the repeated row
     named. Rephrasing the same sentence shape with new nouns does not
     pass.
   - Rust block skeleton (`template_block`): identifiers to `_`, numbers
     to `#`; 4-shingles, gate `rules.block_skeleton_similarity` (0.80).
   - Batch-shape quota (`template_batch_quota`, batches of 5+): share
     caps for `so` connective replies, article-opener replies,
     single-sentence replies, and `main`-only Rust blocks; a long-reply
     floor (`batch_min_long_reply_share`, 0.15 English / 0.0 Rust,
     `batch_long_reply_words` 45) refuses a whole batch that is too
     short. A tested-example floor (`batch_min_test_share`, 0.20 Rust)
     requires that share of rows to carry a `#[test]` in the example,
     and the tests gate runs each one. FFI and `unsafe` are allowed only
     in `rules.ffi_allowed_categories`, with a SAFETY comment and a
     `#[test]` (`ffi_requires_tests`). User-turn fragments
     (article-led topic labels with no question mark and no verb) are
     refused at any batch size.
   - Category targets are binding: `add` refuses a category at or past
     `target_rows` and skips rows past `remaining` with `target_reached`.
   All limits live in `categories.json` `rules`; `check-template` is the
   read-only report over the existing corpus.
9. **Category scope law.** A new row must stay on topic for its category.
   Each category's `description` in `categories.json` defines its scope.
   The user turn must ask about that scope, and the reply (prose and any
   Rust block) must answer inside it. A row that only mentions the
   category in passing, or that wanders into a neighbouring topic, does
   not belong in that file; write it for the category that owns the
   topic, or drop it.    `data/english/identity.jsonl` was curated for this
   drift. Three removed rows were `en_identity_000097` (drafting a
   landlord email), `en_identity_000092` (cooking and directions), and
   `en_identity_000089` (picking an editor for a mixed team). They gave
   general advice, not answers about what the assistant is, and new rows
   must not copy that shape. Those ids no longer exist in the file. Fixing old off-topic rows is a curation patch, not
   a reason to widen the category. The lane files carry the same rule
   with the details for each lane.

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
# sweep stray root compiler artifacts (*.exe, *.rlib, *.rmeta, *.pdb)
cargo run --manifest-path pipeline/Cargo.toml -- clean-scratch --dry-run
cargo run --manifest-path pipeline/Cargo.toml -- atlas --english data/rust --top 10
cargo run --manifest-path pipeline/Cargo.toml -- check-template --english data/english --top 15
cargo run --manifest-path pipeline/Cargo.toml -- gate

# build a training run / probe a checkpoint
cargo run --release --manifest-path models/Cargo.toml -- prepare \
  --data data/english,data/rust --out models/runs/v2 --vocab 1024
cargo run --release --manifest-path models/Cargo.toml -- train \
  --data models/runs/v2 --out models/runs/v2/model --epochs 48
cargo run --release --manifest-path models/Cargo.toml -- probe \
  --ckpt models/runs/v2/model_best.bin --tokens 256 --out models/runs/v2/probe.txt
cargo run --release --manifest-path models/Cargo.toml -- eval \
  --ckpt models/runs/v2/model_best.bin --data models/runs/v2 --split heldout --breakdown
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
verdict; see `pipeline/README.md`. `pipeline check-template` is the shape
census: per-category `so%`, article openers, single-sentence share,
long-reply share, user fragments, `main`-only Rust blocks, and exact
reply-skeleton duplicates, flagged against the same ceilings the append
door enforces.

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

### Dedup threshold notes (generic, 2026-12-28)

- Hold the corpus size fixed when sweeping a dedup threshold: backfill
  removed rows, or corpus size confounds the threshold effect.
- On a 1,000-row single-topic chat set with whole-conversation word-set
  Jaccard (reject if >= T against any kept row), dev cross-entropy was
  best near the middle, T = 0.35, across three seeds. Low T is
  infeasible when all rows share topic words; high T keeps near-copies.
- Collapse duplicate corpora: several thresholds select the same rows.
  Report each unique corpus once.
- Small models can score 0 exact-match at every threshold. Then heldout
  cross-entropy is the selection signal; report the 0 and do not call
  loss gains generalization.
- Screen backfill rows against frozen dev/test questions (word-set
  Jaccard plus content-word 3-grams) so dedup does not leak eval data.
- Keep an oversized hand-written pool so low thresholds can be tested,
  or report infeasible honestly.

## Ratios (measured priors, not law)

Update the numbers as the corpus grows; the shape of the rule is what we
keep. Last measured 2026-12-22 at about 168k rows (english 108,000,
rust 60,000), with 155 Rust categories.
The corpus keeps growing until the model works, so expect hundreds of
thousands of Rust rows before it is complete; the earlier 2026-12-19
line was about 154k rows.

- **Reply shape (measured 2026-12-22, `check-template`)**: the old
  corpus is a style monoculture — 124 of 130 English categories exceed
  at least one template ceiling (Rust 109 of 155); lane-wide `so` 46.4%
  English / 52.9% Rust, article openers 34.6% / 37.7%, single-sentence
  82.0% / 92.5%, replies of 45+ prose words 2.3% English / 0.4% Rust;
  median reply 20 words English, 17 Rust (mean 20.7 / 18.0; 16.5% /
  23.2% under 15 words, 2.1% / 0.3% over 45). The append quotas now
  bound new rows:
  `so` ≤ 25%, article openers ≤ 25%, single-sentence ≤ 65% English /
  80% Rust, long replies ≥ 15% of English batches of 5+, `main`-only
  Rust blocks ≤ 50% of a batch. The old rows stay as they are; new
  rows must bend the other way.
- **Thinking traces**: about 1 in 3 rows where a decision is real, none
  on greetings, thanks or plain lookups. Measured share: english 15.9
  percent, rust 3 percent (rust enabled later). Both train as targets.
- **Held out**: about 7 percent of rows, sealed by content component
  (v12: 1947 of 28155), never fewer than one held row per populated
  category.
- **Difficulty per batch**: near 3 easy / 3 medium / 2 hard.
- **Openers**: no first-two-word user opener above 12 percent of a file.
- **Near duplicates**: 3-shingle Jaccard similarity below 0.39,
  corpus-wide, enforced at append.
- **Size guide**: about 152 tokens per row measured, so unique tokens
  is roughly rows times 152, and the shape formula buys one parameter
  per 20 unique tokens. At 80k rows that is about 12M tokens and a 610k
  parameter budget; at 1M rows about 152M tokens and 7.6M parameters.
- **Coherence target**: estimates vary, Claude suggested about 80k
  rows and the operator expected 100k to 150k (2026-12-10). The corpus
  is now about 168k rows (2026-12-22) and the 256-token probe is still
  not coherent, so the estimate is not a promise. The probe is the
  verdict, not the loss.
- **Scaling note**: the near-dup law in `validate` and at append both use
  one prefix-filtered inverted shingle index (exact, no pairwise scan).
  The remaining `validate` and `add` start-up cost is row loading and
  per-row law.

## Contributors

Only signed-in GitHub accounts count as contributors. Do not pin
contributor names in this file. AI harnesses, agents, and tools are not
contributors. Do not add `Co-Authored-By`, `Signed-off-by`, `Author`,
or AI attribution lines to commits; the `.githooks/commit-msg` hook
rejects them. Pull requests from people are welcome. `main` is
protected, so a pull request needs the owner's approval before it lands.

## Landing work

Sign-off is the operator's call. Spot-check generated rows and code
before landing them.

**Commit code and docs per finished step; commit dataset rows in
batches of 500 new rows.** Land each engine, model, or docs step as
its own small commit and push it. Dataset rows accumulate uncommitted
across batches and land in one commit per 500 new rows, so history
stays readable; never let code changes ride along in a data commit.
Generated run artifacts (`models/runs/`, `target/`, scratch `tmp/`)
stay gitignored.
**No bulk commits.** Do not put several separate changes or finished
steps into one commit. Make one commit per logical change, and do not
mix code, docs, data, or run artifacts in the same commit.
**Keep the repo spotless.** Delete scratch and tmp files as soon as
the step that made them is done; `git status` should show only work
that is actively in flight. Never compile snippets in the repo root
(use a scratch directory under `tmp/` or the temp dir); `pipeline
check-rust`, `pipeline add` and `pipeline gate` sweep stray root
`*.exe`, `*.rlib`, `*.rmeta` and `*.pdb` files after they run, and
`pipeline clean-scratch` does the same on demand.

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

**Seeders follow `next`, and stop at target.** Before writing a batch,
run `pipeline next` and pick a category it lists as short. A category
at or past `target_rows` refuses new rows (exit 2) and a lander queue
line for a full category is stale: delete the staged batch, do not
retry it. The corpus keeps growing until the model works, so targets
are raised and groups added by operator call, not by a row: the
2026-12-19 raise to 1000 and the 2026-12-20 `llm_systems` group are
examples. When `next` says every category is at target, stop writing
new rows and edit the existing ones instead (`atlas` clean list,
`check-template` violations). Depth beats breadth: fill the thin
categories in `next` before widening any category or inventing topics.
The same rule applies to `models/runs/land_queue.*`: a `FULL` result
drops the line.

## Status

Current corpus and training numbers live in the `README.md` status
block, updated by string replace after every training run. The lane
drift-watch blocks in `data/english/agents.md` and `data/rust/agents.md`
must also be updated after every training run, together with the README
status block, so they do not go stale. This file is the charter and the
law; it is not a ledger.
