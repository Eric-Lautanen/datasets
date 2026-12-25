# pipeline — dataset validation and curation (Rust standard library only, zero deps)

One door into the corpus. Authors never edit `data/english/*.jsonl` by hand:
rows are composed in a batch file, appended through `pipeline add`, and
every landed row has passed the same law `pipeline validate` enforces.
The law and limits are **data** in `data/english/categories.json` (the synth1
`campaign.json` pattern); this crate is the reusable engine. Methods are
learned from DBllm `runs/synth1` (campaign engine, vocab/spec separation)
and `runs/synth2` (row contract, voice law, `add_rows.py` door, CURATOR
finder discipline).

## Commands

```text
pipeline validate [--english DIR] [--strict]
pipeline add --category SLUG --rows FILE [--english DIR] [--by NAME] [--dry-run]
pipeline init [--english DIR]
pipeline status [--english DIR]
pipeline next [--english DIR] [--top N]
pipeline atlas [--english DIR] [--out FILE.csv] [--detail FILE.csv]
               [--breakdown FILE] [--top N] [--ngram N]
pipeline check-rust PATH... [--edition 2021]
pipeline check-overlap [--english DIR | --data DIR[,DIR]] [--held-ids FILE] [--suite FILE]
pipeline check-voice [--english DIR]
pipeline check-template [--english DIR] [--top N]
pipeline clean-scratch [--dry-run]
pipeline gate
```

Exit codes: `0` ok, `1` validation/add/check failures, `2` usage/config.

Run from the repo root, e.g.:

```bash
cargo run --manifest-path pipeline/Cargo.toml -- validate
cargo run --manifest-path pipeline/Cargo.toml -- status
cargo run --manifest-path pipeline/Cargo.toml -- atlas --english data/rust --top 10
cargo run --manifest-path pipeline/Cargo.toml -- add --category terminal --rows batch.json --by ember-4821
cargo run --manifest-path pipeline/Cargo.toml -- check-rust data/english/rust_examples.jsonl
```

## The row contract (from categories.json `row_schema` + `rules`)

```json
{"id":"en_terminal_000001","category":"terminal","intent":"explain","difficulty":"easy","turns":[{"role":"user","text":"..."},{"role":"assistant","text":"..."}],"batch":"ember-4821-0001"}
```

- Keys exactly `id, category, intent, difficulty, turns` (+ optional
  `batch` string). Unknown keys are errors.
- `category` is the file slug; `id` is `en_<category>_NNNNNN`; `intent`
  must be listed for that category in `categories.json` (this is what
  makes a category tweakable in one place); `difficulty` is exactly
  `easy`, `medium`, or `hard`.
- Turns strictly alternate user/assistant, start user, end assistant,
  1–5 exchanges (capped by `rules.max_turns`).
- Plain ASCII printable text only (no tabs/newlines inside a turn,
  except the `\n` inside a fenced code block in `rust_examples`),
  trimmed, at most `rules.max_chars_per_turn` characters; user turns at
  most `rules.user_words_max` words; assistant replies at most
  `rules.assistant_words_max` words. Word bands count prose only —
  fenced code blocks are excluded. A ```rust fence outside
  `rust_examples.jsonl` is an error (language-agnostic base).
- No em/en dashes or any non-ASCII, no emoji, no wire markers
  (`<|im_start|>`, `[TICK`, `OBS: {`), straight quotes (curly quotes are
  non-ASCII and fail the ASCII rule).
- Files are UTF-8, LF line endings, one row per line, no blank lines,
  no BOM. `validate` tolerates CRLF on read; `add` always writes LF.
  (Synth2's `\r\r\r\r\n` append defect is deliberately not copied.)

`validate` compiles a row only when it has a separate `code` field
(rustfmt + rustc `-D warnings`). Fenced blocks are compiled by the
append gate, so a corpus-wide `validate` stays fast even at 25k Rust
rows. `validate` and `add` both run the near-duplicate law through one
prefix-filtered inverted shingle index (exact: it reports only pairs
above the gate, and never misses one).

## add: the one door

Input batch formats: a JSON array, `{"rows": [...]}`, a single object,
or JSONL. Each input row carries `intent`, `difficulty`, and `turns`
(objects or `[role, text]` pairs). The pipeline derives `id`,
`category`, and `batch` — a serializer must not invent intent.

Before any row is read, `add` enforces the category's `target_rows`:
a category already at or past target is refused with exit 2 (run `next`
to find one that is still short), and inside a batch the rows past
`remaining` are skipped with `target_reached`. The door does not read
`weight`; weight only orders `next` and `atlas`.

Per row, in order: shape/style law → target remaining → heldout/test
overlap gate (normalized text plus word 3-gram Jaccard above 0.30
against frozen heldout rows and frozen suite prompts; paths
default to `models/frozen_held_ids_v1.txt` and `models/eval_suite_v1.json`,
overridable with `--held-ids` / `--suite`) → FFI law →
Rust gate → exact-duplicate check → near-duplicate check against the
whole corpus and the batch (the prefix-filtered inverted index below) (`similarity > rules.near_dup_similarity`,
0.45 ↔ Jaccard distance ≥ 0.60) → template gates → batch-shape quota.
Dedup happens here, at append time — never deferred to training. The
per-row sketches and shingle counts come from the same load that checks
the corpus (`load_corpus_with_prebuilt`); the near-dup scan cuts shingles
from each sketch directly, and the door builds a base row's shingle set
only when that row becomes a partner of a candidate, so no per-row set is
built up front. Read-only commands use plain `load_corpus` and pay
nothing for the dedup data. An inverted index (shingle → row ids) is built
once per run and kept across appends in the run, so a candidate is
compared only against rows sharing a shingle. The load hands the door
the shingle table and prefix posting lists that the near-dup scan
already built (`LoadResult.dedup_index`); the table's keys live in one
owned byte arena, so the index borrows no row strings and can move out
of the load. The prefix posting lists are flat linked lists (one head
per shingle plus entry arrays), so the scan makes no heap allocation
per shingle. A candidate is checked with the same prefix filter as the
scan (its rarest shingles first, in the scan's df/id order) against
those posting lists, then the exact Jaccard over the full sets decides.
Only rows accepted in the current batch get a small owned index.
Read-only commands pass `false` and keep no index. The corpus checks
normalize each conversation once and build the sketch and the shingle
set from that one string.
The index grows with each accepted row, and a rejected pair names both
ids. Failing rows are skipped and reported with reason codes;
the rest land. The intended category file is pinned at command start;
batches are never split or rerouted. Every fenced Rust block in a row
(and every code field) must be rustfmt clean, compile warnings-free at
the row's edition, and pass `cargo clippy -- -D warnings` before the row
lands; one gate holds the shared clippy cache lock for the whole batch,
and a failing block skips its row with the turn and block number named.
**The tests gate**: when a block declares `#[test]`, the same gate
compiles it with `rustc --test -D warnings` and runs the harness under a
30 s cap, so a failing, hanging, or non-compiling test skips its row as
`tests gate: ...`. So append is the only place code is checked: no later
step compiles the corpus. `check-rust` stays for ad-hoc runs over files
and for direct curation patches, which bypass the door. A lock file in
the temp dir (stale after 120 s; never inside `data/english/`, which
holds no extra files) serializes writers. `add` refuses to run over a corpus that
`validate` would fail — fix the corpus first, never dilute.
`--dry-run` runs every gate and writes nothing.

`pipeline check-overlap` is the read-only report for the same gate: it
names overlapping train rows and prints the count of existing train rows
that already duplicate or nearly duplicate frozen heldout or test content
(`--data data/english,data/rust` checks both lanes in one pass).

**Template gates (append time, per category).** A hand-written corpus
still drifts into one frame; these are the mechanical detectors, all
driven by `rules` in `categories.json`:

- `template_skeleton`: the reply prose is reduced to a skeleton (function
  words and punctuation kept, content words collapsed to `_`) and its
  3-shingles are compared with the accepted rows of the same category.
  Jaccard above `rules.skeleton_similarity` (0.60) refuses the row and
  names the row it repeats.
- `template_block`: for Rust blocks, identifiers become `_` and numbers
  become `#` (keywords and std macros stay), 4-shingles per category,
  gate `rules.block_skeleton_similarity` (0.80). Same shape in code, not
  just same words.
- `template_batch_quota`: for batches of 5 or more rows, a batch budget
  caps `so` connective replies (`batch_max_so_share`), replies that open
  with an article (`batch_max_article_opener_share`), single-sentence
  replies (`batch_max_single_sentence_share`), `main`-only Rust blocks
  (`batch_max_main_only_share`), and article-led user fragments
  (`batch_max_fragment_user_share`, applies at any batch size). A batch
  with fewer than `batch_min_long_reply_share` replies of at least
  `batch_long_reply_words` prose words is refused whole before the row
  loop. Nothing is consumed when a row is refused.
- `tests floor`: a batch of 5 or more rows must carry at least
  `ceil(batch_min_test_share * n)` rows whose Rust block declares a
  `#[test]` (0.20 in `data/rust`). The shortfall refuses the whole batch
  before the row loop, like `min_long_shortfall`; every declared test
  then has to pass the tests gate.
- `ffi law`: when `rules.ffi_allowed_categories` is non-empty, a new row
  whose block uses `unsafe` or `extern` is allowed only in those
  categories (`ffi_out_of_category`), every such block needs a
  `// SAFETY:` comment (`unsafe_without_safety`), and when
  `rules.ffi_requires_tests` is on the row needs a `#[test]`
  (`ffi_without_tests`). Landed rows keep their old law: these are
  append-time gates, not corpus-wide `validate` errors.
- A user turn with no `?`, led by `a/an/the`, and with no verb from the
  closed fragment list in its first eight words is a topic label, not a
  message: refused as `user_turn_fragment`.

Keyword detection (`block_has_tests`, `block_has_ffi`,
`block_has_safety_comment` in `rust_check.rs`) strips comments, strings
and char literals first, so a printed `"deny unsafe"` or a doc-comment
`/// #[test]` is words, not a keyword or an attribute. The FFI and tests
laws live in `categories.json` `rules`, like every other limit.

`check-template` is the read-only counterpart: it prints each
category's `so%`, article-opener%, single-sentence%, long-reply%,
fragment%, `main_only`%, `test`% and exact reply-skeleton duplicate%,
flags every ceiling (and the tested-example floor) the current corpus
exceeds, and exits 1 if any do. It reports the old corpus as it is; the
gates above only judge new rows.

**The exe must be as new as its source.** Before it reads a row, `add`
compares the running binary's time with the newest file that can change
the gate (`Cargo.toml` and every `src/*.rs`). When a source file is
newer, it refuses with exit 2 and names that file, because a binary
built before a gate change would append unchecked rows — this happened
once with a release build from before the append gate. Rebuild
(`cargo build --release --manifest-path pipeline/Cargo.toml`) or start it
with `cargo run`, then add again. A copied binary with no crate root
beside it skips the check. `--dry-run` is refused too, since a stale
dry run reports a false pass.

## Warnings are finders, never verdicts

`validate` collects warnings and exits 0 unless `--strict`:

- `low_reply_words` / `reply_word_drift`: assistant reply (or per-file
  mean) below the 8-word floor. The floor is a finder (synth2 integrity
  band), so a short natural reply warns instead of failing; replies
  **over** the max are hard errors.
- `is_frame`: "the X is a Y" riddle frame in an assistant opener.
  Warning unless `rules.ban_is_frame_default` is true.
- `zero_overlap`: an exchange whose reply shares no content word with
  the user turn — the conditioning signal a small model learns from.
  Per-file rate over `rules.zero_overlap_ceiling` also warns.
- `opener_concentration`: one user opener frame over
  `rules.opener_share_ceiling` of a file (≥10 rows).
- `repeated_reply`: the exact same assistant text in several rows
  (templating detector).
- `question_mark`: turn reads like a question but ends `.`.
- `spaced_dash`: ` - ` used as punctuation (use a comma). Hyphens inside
  words/flags (`command-line`, `--force`) are content, not dashes.
- `difficulty_mix` / `intent_skew`: per-file mix drift (targets in
  agents.md §8: near 3/3/2 easy/medium/hard, intents near even).
- `rust_no_fence`: a `rust_examples` row with no fenced block for the
  append gate to compile.
- `empty_categories`: scaffold summary (one line, however many files).

Hand-read every warning before acting on it. A finder firing on
thousands of rows is a finder to tighten, not a corpus to rewrite.

## atlas: the measurement door (read-only)

`atlas` never writes a corpus row, never edits a category file, and never
runs a compiler. It is the map a seeder reads **before** choosing a
category: one row of numbers per category, plus an optional row-level
detail file. `next` answers "which file is thinnest"; `atlas` answers
"which file is thin *and* weak *and* has fresh angles left", and separately
"which file should be cleaned rather than grown".

```bash
# human-readable rankings, both lanes
cargo run --manifest-path pipeline/Cargo.toml -- atlas --english data/rust --top 10
cargo run --manifest-path pipeline/Cargo.toml -- atlas --english data/english --top 10

# full CSV, row-level detail, and heldout loss folded in
cargo run --manifest-path pipeline/Cargo.toml -- atlas --english data/rust \
  --out reports/atlas_rust.csv --detail reports/atlas_rust_rows.csv \
  --breakdown models/runs/v18/breakdown.txt --ngram 5 --top 10
```

`--breakdown FILE` takes the plain text output of
`model eval --ckpt ... --data ... --breakdown`, whose lines are
`<domain>/<category> loss=<float> n=<int>` and
`domain <domain> loss=<float> n=<int>`. Without it, `heldout_loss`,
`loss_excess` and the loss term of `add_priority` are inactive, and atlas
says so on stdout. `--out` writes the category CSV, `--detail` writes one
line per corpus row. `--ngram N` (default 5, >= 2) sets the repeated-frame
window.

### What the category CSV measures

| columns | meaning |
|---|---|
| `domain,category,group,weight,rows,target,deficit,pct_target` | coverage against `categories.json` |
| `chars,words,mean_prose_words` | volume; prose words exclude fenced code |
| `thinking_pct,fence_pct` | share of rows with `thinking`, with a rust fence |
| `opener_top_pct,opener_top_frame` | most common first-two-word user opener and its share |
| `zero_overlap_pct,repeated_reply_pct` | echo-gap rate over exchanges; duplicate assistant replies |
| `easy_pct,medium_pct,hard_pct,intent_max_pct` | difficulty and intent mix drift |
| `novelty_pct` | mean share of a row's 3-shingles that appear in no other row of that category (same shingles as the dedup gate) |
| `ngram_repeat_pct` | share of N-gram windows repeated inside the category |
| `heldout_loss,heldout_n,loss_excess` | from `--breakdown`; excess is over the domain mean |
| `add_priority,clean_priority` | the two rankings below |

`novelty_pct` is the "are there fresh angles left" number: a category
where most shingles are already shared is one where new rows will be
refused or will teach nothing. `ngram_repeat_pct` is the saturated-frame
number the 5-gram report only hints at.

### The two scores (finders, not verdicts)

Every term is clamped to `[0,1]`, so each score is a 0..100 number whose
weights can be read off the formula. All inputs are emitted as their own
columns, so a score can be argued with instead of trusted.

```
add_priority = 100 * (0.50 * deficit_norm * weight / 1.3
                    + 0.30 * loss_norm
                    + 0.20 * novelty_pct/100)
clean_priority = 100 * (0.35 * voice_debt + 0.25 * opener_debt
                      + 0.25 * saturation + 0.15 * mix_debt)

deficit_norm  = clamp(deficit / target)
loss_norm     = clamp(loss_excess / (0.30 * domain_mean))   # 0 without --breakdown
voice_debt    = clamp((zero_overlap_rate - zero_overlap_ceiling) / 0.30)
opener_debt   = clamp((opener_top_rate - opener_share_ceiling) / 0.30)
saturation    = clamp(ngram_repeat_pct / 100)
mix_debt      = clamp((difficulty_dev + intent_skew) / 2)
```

`difficulty_dev` is the summed absolute deviation from 3/8, 3/8, 2/8,
halved; `intent_skew` is the largest intent share measured against an even
split. `--top N` only caps the printed rankings, never the CSV.

A high `add_priority` means "write new rows here". A high
`clean_priority` means "read and edit rows here" — use `--detail` and
filter on `zero_overlap=1`, `repeated_reply=1`, `row_novelty_pct` near
zero, or a dominant `opener_frame`. Do not fix a metric by padding with
near-copies: the append gate will refuse them, and the atlas will show the
saturation rise. Hand-read every warning before acting, exactly as with
`validate`.

The atlas is a single pass over the loaded corpus. Shingle, N-gram,
reply and opener counts are grouped per category in hash maps; there is
no corpus-wide pairwise comparison, so it stays usable as `validate`'s
near-dup law approaches its O(n squared) limit.

## check-rust and gate

`add` already gates the code it lands (see above), so `check-rust` is
not part of the landing path. It stays for two jobs: an ad-hoc sweep of
files, and a direct curation patch that bypasses the door. Its `--run`
flag is the only tool here that executes a bin snippet; snippets with
`#[test]` are executed by the tests gate even without `--run`.

`check-rust` takes `.rs` files, `.jsonl` files (it extracts fenced
` ```rust ` blocks and `code` fields from turn text), or directories
(recursive). Every unit must be rustfmt-clean
(`rustfmt --edition 2021 --check`) and compile under
`rustc -D warnings`. With `--clippy` each snippet also passes
`cargo clippy` with warnings denied in a shared scratch crate
(library snippets clippy as the lib target). Snippets that declare a
`#[test]` are always compiled as a `rustc --test` harness and run
under `--run-timeout N` (default 10s); the summary reports how many
units carried tests. With `--run` bin snippets are also executed
under that same wall-clock timeout: exit 0 passes, nonzero or timeout
fails — a recovered panic that still exits 0 passes. Snippets must
be complete units — a `fn main` program or library-style block — so
examples authors land in the rust corpus are held to the same
strictness as crate code. `add` uses the same tests gate on the way in.

`gate` is the house gate for this crate and any future crate code:
`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`,
`cargo test`, then corpus `validate` on `data/english` when present.

## clean-scratch

A stray `rustc foo.rs` run from the repo root drops `foo.exe` (and
`*.rlib`, `*.rmeta`, `*.pdb`) beside the sources, and those artifacts
pile up because `/*.exe` and friends are gitignored. `clean-scratch`
removes them: direct child files of the current directory whose
extension is one of those four (case-insensitive). Source, data,
directories and symlinks are never touched, and `--dry-run` lists what
would go without deleting anything.

The compiler commands sweep the current directory themselves after
they finish, so a run cannot leave the root dirty: `check-rust`, `add`
and `gate` each call the same sweep and print `clean-scratch: removed N
compiler artifact(s) from <dir>` when anything was found. `clean-scratch`
is the explicit door for cleaning up by hand or in a script.

## Layout

```text
pipeline/
  Cargo.toml        standalone package ([workspace] detaches it)
  README.md         this file
  src/main.rs       CLI dispatch + exit codes
  src/json.rs       strict JSON parser/serializer (Rust standard library only)
  src/categories.rs categories.json contract + rules
  src/validate.rs   row law + quality finders + sketch/shingles
  src/atlas.rs      read-only per-category measurement + row-level detail
  src/corpus.rs     corpus load, corpus-wide checks, lock, add door
  src/rust_check.rs rustfmt/rustc checks for .rs + jsonl fences
  tests/cli.rs      end-to-end CLI tests (temp fixtures)
```

Aliases accepted for the agents.md loop spelling: `append` for `add`
(with `--file` for `--rows`), `stats` for `status`, `--n` for `--top`.

## scrape-repos: operator repos -> rust rows

Operator-directed exception to the hand-written rule:
code from the operator's own zero-dependency repos is real
hand-written code; the script only selects, gates, and lands it.

  pipeline scrape-repos --english data/rust [--repos-root DIR]
                        [--generated-dir DIR] [--repo NAME]
                        [--max-lines N] [--clippy] [--no-sync] [--dry-run]

- Sync (skip with --no-sync): `screencapture` and `editor` are
  cloned from GitHub into `tmp/repos/` (gitignored scratch) and
  fast-forward pulled; `taskmanager` is copied fresh from the
  sibling local checkout at `C:/github/taskmanager` on every run.
- Scan: self-contained whole files (4..=--max-lines lines, default
  80, at most 2000 chars, no sibling `mod x;`, no `crate::` or
  `super::` paths, no `#[allow]`/`#[expect]`, no `unsafe`, no
  embedded fences) become whole-file rows; other files contribute
  top-level items (fn/struct/enum/impl up to 40 lines) instead.
- Gate: every candidate runs rustfmt + rustc `-D warnings` (plus
  clippy under --clippy); scraped code is never executed.
  Non-ASCII rows are rejected by the append door, so PAD-target
  rows cannot land.
- Land: staged rows are written to `data/rust/repos/<repo>.jsonl`
  (generated files only; clones stay in tmp/), then appended
  through the one door into per-repo categories
  (`rs_screencapture_*`, `rs_editor_*`, `rs_taskmanager_*`), so
  eval --breakdown separates sources. Re-runs are idempotent:
  unchanged candidates come back as duplicates and are skipped.
  Lock failures retry inside the run instead of aborting it.
- Heldout hygiene: chunks of one file must stay on one side of
  the split. Before a prepare, build the held-ids file from the
  frozen ids plus whole files/repos from these categories and
  pass --held-ids; never regenerate via --freeze-held.

First real land (2026-12-09): 204 rows (editor 86, screencapture
91, taskmanager 27) from 210 scanned files at --max-lines 400.
Extraction is occasional by design: rerun when a repo moves,
not per model run.

## Status

v1 done: validate/add/init/status/next/atlas/check-rust/check-voice/
check-template/gate, unit + CLI tests green under `cargo test`. The
append door also caps categories at `target_rows` and refuses template
frames (reply skeleton, Rust block skeleton, batch-shape quotas, user
fragments, tested-example floor, FFI/unsafe law) and runs the tests gate
for examples with `#[test]`, as described above. Multi-dataset:
`id_prefix`, `fence_required`, `std_only`, and the code-field rules
all come from each dataset's `categories.json` (the data/english
defaults). The optional `thinking` key validates only when
`row_schema` gains it — live in data/english since buffy's amendment,
capped by `rules.thinking_max_words`. Datasets may also enable a
`code` field with `code_check` pass/reject: snippets are
execution-checked (rustfmt + rustc `-D warnings`, plus clippy under
`check-rust --clippy`) at load and at append, pass rows must be
clean, reject rows must not be. Corpora now live in `data/english/`
(default) and `data/rust/` (`--english data/rust`); both validate
with 0 errors.
Open decisions flagged for the operator (not silently settled):

1. The 8-word assistant floor warns per turn (see above) instead of
   rejecting; the floor matches the lane agents.md and the word caps come
   from `rules` in categories.json. Flip the floor to a hard error only if
   the operator wants it strict.
2. Corpus-wide near-duplicate reporting in `validate` and the append
   path both use an inverted shingle index with prefix filtering
   (`near_dup_pairs` in `corpus.rs`): exact, no pairwise scan. The
   remaining `validate` cost is row loading and per-row law, not dedup
   candidates; revisit only if a lane grows well past the 100k line.
