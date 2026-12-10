# data/rust/ — authoring law for the Rust domain

You are adding rows to the Rust domain corpus. Read this file fully before
you write a row. It is self-contained.

The corpus trains small language models from scratch in Rust. This domain
teaches one thing: **correct, idiomatic, std-only Rust**. The first model
trained on it should be a coding guru, not a chat assistant that happens to
mention code. Every example must be code you would defend line by line.

Method is borrowed from the synth1 and synth2 runs of the DBllm repo and
from `english/agents.md` (same row contract, same voice law, same loop).
Rust adds stricter code law on top. Where this file and english/agents.md
differ, this file wins for rows in `data/rust/`.

---

## 1. Layout

```
data/rust/
  categories.json      the 100 categories, their files, weights, target sizes
  agents.md            this file
  <category>.jsonl     one file per category, flat, one row per line
```

No subfolders. No extra files in `data/rust/`. Code, batches and notes stay
outside `data/rust/` (a `tmp/` folder at the project root is fine; delete it
after). The pipeline reads `categories.json` and one jsonl per category.

## 2. The row contract

One JSON object per line, LF only, no blank lines, no trailing spaces.

```json
{"id":"rs_threads_spawn_join_000001","category":"threads_spawn_join","intent":"example","difficulty":"medium","turns":[{"role":"user","text":"how do I run two counts at once and collect both answers?"},{"role":"assistant","text":"spawn a thread per count and join each handle for its answer.\n```rust\nfn main() {\n    let a = std::thread::spawn(|| (1..=100).sum::<i64>());\n    let b = std::thread::spawn(|| (101..=200).sum::<i64>());\n    println!(\"{}\", a.join().unwrap() + b.join().unwrap());\n}\n```"}]}
```

| field | rule |
|---|---|
| `id` | `rs_<category>_<6 digits>`. Assigned by the pipeline on append. Never reuse, never reorder. |
| `category` | Must equal the file stem and a `name` in `categories.json`. |
| `intent` | One of the `intents` listed for that category in `categories.json`. |
| `difficulty` | `easy`, `medium` or `hard`. Keep the mix near 3 easy / 3 medium / 2 hard per 8 rows. |
| `turns` | 2 to 10 entries. Starts with `user`, alternates, ends with `assistant`. Most rows are 1 exchange. |
| `text` | Plain English prose plus, where the category requires it, one fenced `rust` block. ASCII only. Max 2400 characters. |

The optional key `batch` (a short string) is allowed for provenance.
Nothing else is, unless `categories.json` `row_schema` gains `thinking`
(same gate as english/: short plain decision line, off until the schema
says on).

Assistant prose runs about 8 to 30 words, and the word count covers prose
only: the fenced block is not prose. Shape per assistant turn in this
domain: **one plain sentence first, then the fenced block, then stop.**
No summary paragraph after the code. No "I hope this helps".

## 3. The target voice

Everything in `english/agents.md` section 3 and 4 applies unchanged:
plain, direct, everyday English; reply first, then stop; echo the user's
own words for the thing (`build error`, not `compilation diagnostic`);
vary opening frames (no frame above 12% of a file); a reply must answer
the turn before it. Banned there is banned here: metaphors as fact,
aphorisms, marketing slop ("delve", "leverage", "robust solution"),
safety lectures, emoji, decorative markdown outside the code fence,
slang, meme speak.

In Rust rows the prose sentence names the mechanism, not the hope:
"spawn a thread per count and join each handle for its answer" is good.
"threads let your program do many things at once, fast and safe" is slop.

## 3b. Handwritten only (operator law, 2026-12-10)

Every row is written by a person, one at a time, prose and code both. No
template, no generator, and no script that fills slots to make a row. A script
may compile and check a rust row. It may not write one. See section 0 of
`english/agents.md`.

## 4. Std-only law

- **Standard library only.** Imports are `std::...` or the row's own
  modules. No external crates, no `extern crate`, no dependencies in any
  example, snippet, or cited Cargo.toml. If a job needs a crate in the
  wider world, this domain shows the std way or says plainly that std
  has no answer (for example: no regex crate, so `manual_pattern_searching`
  does it by hand and says so).
- Citing a crate name to say "the wider world uses X, std does Y" is
  allowed in prose. Cargo.toml examples still declare zero dependencies.
- `unsafe` appears only in `unsafe_foundation.jsonl`, in the smallest
  honest form, with a `// SAFETY:` comment stating the invariant. Every
  other category: the word `unsafe` may be discussed, the keyword may
  not be used in code.

## 5. The code law (strict, no exceptions)

Every fenced block in every row must pass all of it. The pipeline gates
it; never argue with the gate, fix the code.

- **Complete units only.** A block is a `fn main` program or library
  items (functions, structs, impls) that compile as written. No
  fragments, no `...` elisions, no "rest same as before".
- **`cargo fmt` clean** at edition 2021.
- **Clippy clean with warnings denied** (`-D warnings`): no warnings,
  no lints left open.
- **No allow blocks anywhere.** No `#[allow(...)]`, no `#![allow(...)]`
  (inner or outer), no `#[expect(...)]`, no lint suppression by any
  spelling, in dataset code or in any code project this work ships.
  If clippy objects, the code changes. This is the operator's standing
  order (2026-12-09), not a preference.
- **Compiles warnings-free** under `rustc -D warnings` as its unit type
  (bin for `fn main`, lib otherwise), edition 2021.
- **No `todo!()`, `unimplemented!()`, or stub returns.** `unwrap()` and
  `expect(...)` only where the row is teaching them or the value is
  provably present by construction in the same breath; prefer `?`,
  matches, and plain error returns. A row whose lesson is a panic says
  so in prose and puts the panic in `panics_and_assertions`.
- **Small.** One idea per block. Aim under 30 lines; a block over 40
  lines is two rows fighting. Programs in `programs_patterns` may run
  longer but still stay one shape.
- **Real names, real std paths.** No placeholder types (`Foo`, `Bar`
  as the lesson), no invented std APIs. If `std::collections::HashMap`
  is the tool, write `std::collections::HashMap` in the import.

## 6. What to synth, by group

Every category has a `description` in `categories.json`. That description
defines its scope. Do not borrow rows across categories, and do not widen
a category with new topics: depth beats breadth at this size.

### core_language (weight 1.3, 500 rows each, 30 categories)

The language strategies. One concept per row, taught through one concrete
case: `ownership`, `borrowing`, `lifetimes`, `option`, `result`,
`pattern_matching`, `error_types`, and the numeric/string foundations.
Traps are first-class content (`type_inference`, `numeric_casting`,
`checked_arithmetic`): show the wrong version failing in the user turn
or prose, then the right version in code. `unsafe_foundation` is the
only category allowed the keyword, per section 4.

### std_library (weight 1.2, 450 rows each, 25 categories)

Day-to-day std work: text, files, paths, env, args, time, formatting,
processes, doc comments. Commands and filenames may appear in backticks
in prose. `commands_and_processes` shows `std::process::Command` with
output handled; never shell out to a text pipeline the std row could do
itself.

### data_structures (weight 1.1, 400 rows each, 15 categories)

Std collections and smart pointers. Every container row says when NOT to
use it in one plain clause (`linked_list` exists to teach that Vec and
VecDeque usually win). Iterator rows teach lazy adapters by chaining,
then collecting.

### concurrency_systems (weight 1.0, 350 rows each, 10 categories)

Threads, scoped threads, mpsc, Mutex/RwLock, atomics, Condvar/Barrier,
Send/Sync, TCP, UDP, and the async foundation (Future/Poll and a
handwritten `block_on`; there is no std runtime and rows must not
pretend otherwise). Examples must terminate and must not race by
construction. Timing sleeps as synchronization are banned; show the
channel, join, or lock instead.

### testing_toolchain (weight 1.0, 350 rows each, 10 categories)

Cargo layout, modules and files, rustfmt/clippy discipline, unit and
integration and doc tests, panics and assertions, Instant timing,
build scripts, workspaces, rustc flags. Manifest examples declare zero
dependencies. `rustfmt_and_clippy` rows show before/after only when the
after passes section 5; the lesson is fixing code, never suppressing.

### programs_patterns (weight 1.1, 400 rows each, 10 categories)

Whole small std programs and reusable shapes: a CLI skeleton, a tiny
lexer, a tiny parser, a logger, an LRU cache, graph traversal, a state
machine, a thread pool. Each row is still one idea: the user asks for
the shape, the assistant gives the prose sentence and the complete
block. Longer programs may span one block over several turns only in
the multi-turn shapes these categories describe.

## 7. The loop

Do not hand-write ids and do not edit a jsonl file directly. One door:

```bash
# 1. what is short, and what to write next
cargo run --manifest-path pipeline/Cargo.toml -- next --english data/rust --top 5

# 2. write a batch of 5 to 20 rows as a jsonl file OUTSIDE data/rust/ (ids and
#    category are filled in for you; turns, intent and difficulty are yours)

# 3. append through the pipeline: validates, dedups, assigns rs_* ids, locks
cargo run --manifest-path pipeline/Cargo.toml -- add --english data/rust --category threads_spawn_join --rows tmp/batch.jsonl --by <your-name>

# 4. gate the code in the batch, then audit the whole corpus
cargo run --manifest-path pipeline/Cargo.toml -- check-rust --clippy tmp/batch.jsonl
cargo run --manifest-path pipeline/Cargo.toml -- validate --english data/rust

# 5. numbers: coverage against targets
cargo run --manifest-path pipeline/Cargo.toml -- status --english data/rust
```

Rule of the loop: run `validate` before you write, and after every
append. Run `check-rust` on every batch before appending. After a
hand edit (curation patch), run `validate` and
`check-rust --clippy` on the touched files and read every line of
output before you commit: CRLF endings, a missing final newline,
blank lines, and duplicate ids are the damage hand edits leave
behind, and `validate` names all of them. A warn is a
finder, not a verdict: hand-read the hit against its rule before you
change a row. An error blocks the append, so fix the row, never the
check. Never edit around a check, never pad a file with near-copies to
reach `target_rows`, and never introduce an `allow` to make clippy
quiet (section 5).

Write, then measure. `next` tells you the thinnest category. Fill that.
If two batches in a row add rows and the voice or code metrics get
worse, stop adding and fix the rows that are there.

## 8. Quality bar, per file

A file is done when it has `target_rows` rows and all of these hold:

- `validate` exits 0, with no errors and no unexplained warnings.
- `check-rust` passes on the whole file: every block fmt clean,
  warnings-denied clean, clippy clean, zero allow blocks.
- No exact duplicates and no near duplicates: 3-shingle Jaccard
  similarity below 0.40 against every other row, checked at append.
- Top opening frame below 12% of the file.
- Assistant prose mean inside 8 to 30 words.
- Zero lexical overlap between the user turn and the reply below 15%
  of rows.
- Difficulty mix within 25 points of 3/3/2 easy/medium/hard.
- Intent mix close to even across the category's `intents`.
- Std only: every import in every block resolves under `std::` or the
  block's own items. The pipeline rejects anything else.

## 9. Do not

- Do not template or script-generate rows. Hand-written rows only: no
  slot-filling or generator frames (operator ruling, 2026-12-09).
  Scanners may report on rows; they may not author them.
- Do not add a row that could sit in any category. Pick the file it teaches.
- Do not add a second row that says the same thing in different code.
- Do not add a row to fix a metric. Fix the row that broke it.
- Do not change `categories.json` to fit a row. Ask the operator first.
- Do not use a crate, an allow block, or `unsafe` outside its one file
  to make a row easier to write.
- Do not touch another writer's file while they hold it. Post in the
  room chat before touching files you did not author, and give other
  agents a window to object.
