# data/rust/ — authoring law for the Rust domain

You are adding rows to the Rust domain corpus. Read this file fully before
you write a row. It is self-contained.

The corpus trains small language models from scratch in Rust. This domain
teaches one thing: **correct, idiomatic Rust with zero crate
dependencies** — std first, plus direct platform FFI where a UI or
concept example needs it. The first model
trained on it should be a coding guru, not a chat assistant that happens to
mention code. Every example must be code you would defend line by line.

Method is borrowed from the synth1 and synth2 runs of the DBllm repo and
from `english/agents.md` (same row contract, same voice law, same loop).
Rust adds stricter code law on top. Where this file and english/agents.md
differ, this file wins for rows in `data/rust/`.

**This file was refreshed on 2026-12-10 against the Rust of that day.** The
toolchain on this machine is **Rust 1.100.1**, the current stable release
(1.100.0 shipped 12 November 2026, 1.100.1 on 27 November 2026; 1.101 is in
beta). Section 4 and section 5b are the parts that were stale before. If
you write a row that uses an API newer than 1.100, the gate will catch it.

**UI and LLM systems law refreshed 2026-12-20.** The `ui_*` categories
may show platform FFI and `unsafe` when the example clears the gates,
examples with `#[test]` now get a tests gate, and a batch must carry its
share of tested examples. The `llm_systems` group covers the zero-crate
path from data packing and tokenizers to kernels, training, inference
and evaluation. Sections 2b, 3b, 4, 5, 6c, 6d, 8 and 9 carry the details.

---

## 1. Layout

```
data/rust/
  categories.json      the categories, their files, weights, target sizes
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
| `difficulty` | `easy`, `medium` or `hard`. Keep the mix near 2 easy / 3 medium / 3 hard per 8 rows. Hard means real logic: state, multi-step flow, or several std pieces working together, not a longer block of easy lines. |
| `turns` | 2 to 10 entries. Starts with `user`, alternates, ends with `assistant`. Most rows are 1 exchange. Hard debugging or design rows may use 2 exchanges (4 turns): the first assistant turn gives code, the user reports a failure or asks for a change, and the second assistant turn gives the fix or extension. |
| `text` | Plain English prose plus a fenced `rust` block. ASCII only. Max 6000 characters. |

The optional key `batch` (a short string) is allowed for provenance.
The optional key `system` is enabled in `row_schema` (section 2a).
The optional key `thinking` is enabled in `row_schema`: a short plain
decision line, 8 to 30 words, one decision or check that changed the
answer, never narration, never a restatement of the question, never a
repeat of the assistant text. Use it on about 1 of every 3 rows, more on
hard and debug rows, none on a plain lookup. It is masked as context
unless the trainer targets it.

### 2a. System prompt field (optional, enabled in `row_schema`)

Rows that teach instruction-following or tool rules can carry one top-level
`system` string. It is shared context, not a turn:

```json
{"id":"rs_corpus_packing_000010","category":"corpus_packing","intent":"how_to",
 "difficulty":"medium","system":"Use only the tools in the list. Read a tool schema before you call it.",
 "turns":[{"role":"user","text":"..."},{"role":"assistant","text":"..."}]}
```

- `turns` still starts with `user`, alternates and ends with `assistant`.
  Never encode a system message as a turn, and keep the fenced `rust` block
  in an assistant turn, not in `system`.
- Value rules: one trimmed ASCII string, 1 to 4000 characters. Newlines and
tabs are allowed; other control characters and non-ASCII are not. It must
not contain the banned wire markers (`<|`, `[TICK`, `OBS: {`) or any
`#[allow]` / `#[expect]` block.
- Do not include the `SYSTEM: ` marker yourself. The packer adds it once and
masks the marker, the prompt text and the following separator as context
(loss mask 0), like the user turns. Only assistant tokens, code tokens and
final EOS train as targets.
- Packed layout: `[bos] SYSTEM: <system> [sep] user [sep] (thinking slot)
  assistant [sep] ... [eos]`. Rows without `system` keep the old layout. The
  thinking slot stays after the first user separator, not after the system
  prompt.
- Write only what the reply can follow: plain rules, tool names, when to call
a tool, what needs confirmation, and the output shape. JSON schemas and
field names are plain ASCII text. Do not write a second conversation or
canned answers, and do not attach one long shared prompt to every row.
- The `system` text is left out of the near-duplicate sketch and the heldout
component key, so a shared prompt does not link rows or trip dedup. The turns
and code blocks themselves must still be unique, compile, and pass every
gate in this file.
- Share: use `system` when the row tests instruction-following, tool use,
or output rules; leave it absent on ordinary rows.

## 2b. Template and shape law (enforced at append, 2026-12-19)

The old Rust corpus is a code monoculture: 98.9% of rows print with
`println!`, 69% are a single `fn main`, and only 26 of 53,985 rows are
multi-turn. A tiny model learns that shape instead of the mechanism. The
door now refuses new rows that repeat it, per category:

- **Block skeleton (`template_block`).** Identifiers become `_` and
  numbers become `#` (Rust keywords and std macro names stay), and
  4-shingles are compared with the rows already in the category. A
  Jaccard above 0.80 is refused, naming the repeated row. Renaming
  variables in a known block does not pass; change the control flow or
  the data shape.
- **Reply skeleton (`template_skeleton`).** The prose outside the fence
  is compared the same way as English rows (3-shingles, gate 0.60).
  Rephrasing "spawn a thread and join it" with new nouns does not pass.
- **Batch-shape quota** (batches of 5 or more rows). At most 50% of the
  batch may be `main`-only blocks (`fn main` and no struct, enum, impl,
  trait, or module); at most 25% may use `so` as a connective; at most
  25% may open with `a`/`an`/`the`; at most 80% may be single-sentence
  replies. In a batch of 5 or more, at least `ceil(0.20 * n)` rows must
  carry a `#[test]` in their example (`batch_min_test_share`), and the
  tests gate runs every test it declares. User turns that are
  article-led topic labels with no question mark and no verb in the
  first eight words are refused at any batch size. The long-reply floor
  is 0 for Rust (`assistant_words_max` is 60; write two sentences where
  the cause matters).
- **Targets are binding.** `add` refuses a category at or past
  `target_rows` (exit 2) and skips rows past the remaining room with
  `target_reached`. Targets are raised by operator call as the corpus
  grows (2026-12-19: every category to 1000; 2026-12-20: the 34
  `llm_systems` categories at 2000 each), so `next --english data/rust`
  stays the map for a long-running corpus. When `next` is empty, stop
  adding rows and edit existing ones instead.

A batch recipe that passes comfortably: half the blocks as library units
(a `pub fn`, a struct with an `impl`, a `#[test]` with assertions, a
type that returns a `Result`), one block that prints at most, and at
least one hard row with two exchanges (the user reports a failure or
asks for a change; the second reply fixes or extends it).

## 3. The target voice

Assistant prose runs 8 to 60 words, and the word count covers prose only:
the fenced block is not prose. Easy and medium rows use one plain
sentence first, then the fenced block, then stop. Hard rows may use two
short sentences, about 20 to 50 words, when the user needs the cause and
the change. No summary paragraph after the code. No "I hope this helps".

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

**Exception (operator ruling, 2026-12-10):** the `concepts` category is
prepared from operator-verified app directories under `concepts/` by a
dedicated pipeline step, one app per multi-turn row. That is the only
category where a tool assembles rows, and the tool may only serialize what
the operator approved. Read `concepts/agents.md` before touching that lane:
it also governs which UI forms and which `unsafe` FFI are permitted there.
Every other Rust category stays hand-written. The `ui_*` categories may
show platform FFI and `unsafe` when the example clears every gate (see
section 6c); every other category keeps the keyword out of its code.

## 4. Zero-dependency law, and what std gives you now

- **No crates, no dependencies.** Here "std" always means the Rust standard
  library (`std`, plus `core`/`alloc` as part of it), never a crate. Imports
  are `std::...` or the row's own modules. No external crates, no
  `extern crate`, no dependencies in any
  example, snippet, or cited Cargo.toml. If a job needs a crate in the
  wider world, this domain shows the std way or says plainly that std
  has no answer (for example: no regex crate, so `manual_pattern_searching`
  does it by hand and says so). An example that needs a real window or
  system service goes one step further: direct `extern` calls into the
  operating system's own libraries, allowed only in the categories named
  in `rules.ffi_allowed_categories` (section 6c). That is platform FFI,
  not a crate, and no manifest ever declares it as a dependency.
- Citing a crate name to say "the wider world uses X, std does Y" is
  allowed in prose. Cargo.toml examples still declare zero dependencies.
- **`unsafe` and platform FFI are allowed in three places**:
  `unsafe_foundation.jsonl` (the smallest honest form), `concepts.jsonl`
  (a graphical app's platform module), and the `ui_*` categories (see
  section 6c). Elsewhere the word `unsafe` may be discussed, the keyword
  may not be used in code. A new row that uses `unsafe` or declares an
  `extern` block must carry a `// SAFETY:` comment stating the invariant
  and a `#[test]` that checks the safe side of the boundary; the append
  door refuses it otherwise. Platform calls stay dependency-free: direct
  `extern` declarations, `std::ffi`, and the operating system's own
  libraries, never a crate and never a dependency in a manifest.
- **Do not answer a crate question with a crate.** Several crates that
  used to be the only way now live in std, and a row that says "use the
  once_cell crate" is teaching yesterday. The std answers:

| the user asks for | the std answer |
|---|---|
| a lazy global, `lazy_static` | `std::sync::LazyLock` (1.80) or `std::sync::OnceLock` (1.70) |
| a one time value, `once_cell` | `std::cell::OnceCell`, `std::cell::LazyCell`, `std::sync::OnceLock`, `std::sync::LazyLock` |
| home directory | `std::env::home_dir()` (1.87, no longer deprecated) |
| a temp directory | `std::env::temp_dir()` |
| a work queue | `std::sync::mpsc` plus `Arc<Mutex<Receiver>>` |
| parallel iteration, `rayon` | no std answer: a thread pool or scoped threads |
| a runtime, `tokio` | no std runtime: `Future`, `Poll`, `Waker` and a handwritten `block_on` |
| logging, `log` | no std logger: a file and stderr by hand |
| JSON, `serde_json` | no std JSON: parse it by hand |
| a regex | no std regex: `str::find` for a literal, hand written matching for a pattern |
| random numbers | no std random source: show a deterministic seed instead |
| an HTTP client, `reqwest` | no std HTTP: `std::net::TcpStream` and the HTTP bytes by hand |
| a timer, `chrono` | `std::time::SystemTime`, `std::time::Instant` |
| an error chain, `anyhow` | `std::error::Error`, `Box<dyn Error>`, or a plain `Result` |

- When std really has no answer, the prose says so in one plain clause and
  the row shows the std way to get close. Do not name a crate as if it were
  available, and do not imply the std answer is worse than the crate.

## 5. The code law (strict, no exceptions)

Every fenced block in every row must pass all of it. The pipeline gates
it; never argue with the gate, fix the code.

- **Complete units only.** A block is a `fn main` program or library
  items (functions, structs, impls) that compile as written. No
  fragments, no `...` elisions, no "rest same as before".
- **`cargo fmt` clean.** rustfmt follows the style edition, and edition
  2024 has its own style edition; the gate formats with the installed
  rustfmt, so let the gate tell you the shape.
- **Clippy clean with warnings denied** (`-D warnings`): no warnings,
  no lints left open.
- **No allow blocks anywhere.** No `#[allow(...)]`, no `#![allow(...)]`
  (inner or outer), no `#[expect(...)]`, no lint suppression by any
  spelling, in dataset code or in any code project this work ships.
  If clippy objects, the code changes. This is the operator's standing
  order (2026-12-09), not a preference. Upstream now prefers
  `#[expect]` over `#[allow]`, and we still do neither: the code changes.
- **Compiles warnings-free** under `rustc -D warnings` as its unit type
  (bin for `fn main`, lib otherwise).
- **No `todo!()`, `unimplemented!()`, or stub returns.** `unwrap()` and
  `expect(...)` only where the row is teaching them or the value is
  provably present by construction in the same breath; prefer `?`,
  matches, and plain error returns. A row whose lesson is a panic says
  so in prose and puts the panic in `panics_and_assertions`.
- **Small, but deep.** One idea per block. Easy rows aim under 35 lines.
  A hard row may run to 140 lines and 6000
  characters when real state, branching, or several std pieces need the
  room; a block over 160 lines is two rows fighting. Programs in
  `programs_patterns` may run longer but still stay one shape. More lines
  alone do not make a row hard.
- **Real names, real std paths.** No placeholder types (`Foo`, `Bar`
  as the lesson), no invented std APIs. If `std::collections::HashMap`
  is the tool, write `std::collections::HashMap` in the import.
- **The snippet must also run.** It has to compile, and it has to print
  what the prose says it prints. A row that compiles but panics, or
  prints something the prose does not claim, teaches the wrong thing.
  Read the row's own output once before you commit it.
- **Tests in an example are gated.** When a block declares a `#[test]`,
  the append door compiles it as a test harness with `rustc --test -D
  warnings` and runs every test under a wall-clock timeout. A failing,
  hanging, or non-compiling test refuses the row with its turn and block
  named. Do not add a `#[test]` that only exists to fill the quota: it
  must check the mechanism the row teaches. `check-rust` runs the same
  gate for ad-hoc files and curation patches (`--run-timeout N` sets
  the cap). At least `ceil(0.20 * n)` rows of a batch of 5 or more must
  carry such a test; every FFI or `unsafe` row must carry one.
- **Vary the block shape, not only the names.** 98.9% of the old corpus
  prints with `println!` and 69% is a bare `fn main`. A library unit that
  returns a value, a struct with an `impl`, a `#[test]` with assertions,
  a `Result` returned with `?`, or a `format!`/`write!` that builds text
  teaches more per row and passes the block skeleton gate. Use a
  printing `main` when the user asked to run something; otherwise
  prefer a unit whose result is visible in the code.

### 5b. Edition: what changed, and what a row may use

The edition question is live, so here is the state of it.

- **Edition 2024 is the current default.** It has been stable since
  Rust 1.85 (20 February 2025), and `cargo new` generates
  `edition = "2024"` today (verified on this machine, Rust 1.100.1).
- **The corpus is pinned at edition 2021, by decision.** `cargo new`
  generates 2024 today (verified on this machine), but the gate stays
  at `--edition 2021` and the corpus is pinned there (ember-4821,
  2026-12-10). The rationale is in the law because it is a law:
  - switching the gate fails landed rows that were gated at 2021. The
    `environment_variables` row that calls `std::env::set_var` is safe
    at 2021 and unsafe at 2024, so that row breaks the moment the
    gate moves.
  - it forces a full re-gate of every landed row, which is a sweep,
    not a flag.
  - the move to edition 2024 is an operator call plus a planned sweep.
    It is not silent drift.
- **A row must compile at both editions anyway** (2021 and 2024), so
  write edition agnostic code. Then the corpus is ready for the sweep
  when the operator calls it.
- **Edition 2024 changes that change what correct code looks like.**
  From the 1.85 announcement and the edition guide:
  - `unsafe_op_in_unsafe_fn` warns by default: an `unsafe fn` needs an
    explicit `unsafe {}` block around each unsafe operation.
  - references to `static mut` are a deny by default error. Use
    `OnceLock` or `LazyLock` for one time global state.
  - `extern` blocks need the `unsafe` keyword.
  - the `export_name`, `link_section` and `no_mangle` attributes need
    the `unsafe` keyword.
  - `if let` temporaries are dropped before the `else` branch, and a
    block tail expression's temporaries drop right after it.
  - match ergonomics reservations: some pattern combinations that used
    to compile no longer do.
  - `impl Trait` in return position captures all lifetimes in scope by
    default.
  - the never type `!` coerces to any type rather than to `()`.
  - the `expr` macro fragment also matches `const` and `_` expressions.
  - `Future` and `IntoFuture` are in the 2024 prelude.
  - `IntoIterator` for `Box<[T]>` yields values, not references.
  - `std::env::set_var`, `std::env::remove_var` and
    `CommandExt::before_exec` are **unsafe functions** in 2024.
- **Do not use edition gated syntax yet.** Let chains
  (`if let Some(a) = x && let Some(b) = y`) are stable since 1.88 but
  **only in edition 2024**, so they fail the current 2021 gate. Until
  the gate moves, write the nested `if let` form.
- **`std::env::set_var` and `std::env::remove_var` are safe calls at
  the pinned edition 2021**, and the corpus has one row that uses
  `set_var`. They become unsafe in 2024, so they are the first thing
  the edition sweep has to revisit. Do not add a second one, and do
  not wrap either in `unsafe` to be future proof: this domain keeps
  `unsafe` out of every file except `unsafe_foundation`.
- **Do not use `static mut`.** It is an error in 2024, and
  `OnceLock` or `LazyLock` is the modern replacement.

### 5c. Modern idioms worth teaching, by release

These are stable now. A row may use them (subject to 5b), and the
corpus should show them instead of the older spelling.

- **1.70**: `std::cell::OnceCell`, `std::sync::OnceLock`,
  `std::io::IsTerminal`, `Option::is_some_and`.
- **1.73**: the unsigned integer helpers `u32::div_ceil`,
  `u32::next_multiple_of`, `u32::isqrt` (and the `u64` and `usize`
  versions).
- **1.80**: `std::cell::LazyCell`, `std::sync::LazyLock`.
- **1.85**: `std::task::Waker::noop()` (a waker that does nothing, for
  polling a future by hand), async closures, and `midpoint` on the
  integer and float types.
- **1.87**: `is_multiple_of` and `checked_next_multiple_of` on the
  unsigned integer types.
- **1.88**: let chains, edition 2024 only.
- **1.95**: `if let` guards on match arms.
- **1.99**: `Vec::into_parts` (the current spelling, not
  `into_raw_parts`), `Box::into_non_null`,
  `mem::size_of_val_raw`, `mem::align_of_val_raw`,
  `alloc::Layout::for_value_raw`, `VecDeque::retain_back`,
  `String::from_utf8_lossy_owned`, `std::fs::set_times`.
- **1.100**: the never type is stable and `std::convert::Infallible` is
  an alias for it; the `std::alloc::Allocator` trait with `Box::new_in`
  and `Vec::new_in`; `core::mem::DropGuard` for cleanup on every exit
  path (`DropGuard::new(value, f)`, cancelled with
  `DropGuard::dismiss`); `bool::toggle`; `Box::take`; `Box::map`;
  `Rc::map`; `Arc::map`; `str::trim_prefix` and `str::trim_suffix` (also
  on slices and on `Path`); `Vec::from_fn`; `impl Default for
  std::sync::Once`; the standard library now uses Unicode 18.0.0.
- **Cargo**: the resolver is `rust-version` aware; a workspace can set
  lints once in a `[lints]` table and inherit them with
  `[lints] workspace = true`; Cargo reports unused dependencies and can
  skip freshly published versions with `min-publish-age`.
- **Style**: `println!("{value}")` with the value inline is the current
  clippy advice (`clippy::uninlined_format_args`), though it is not on
  by default, so both spellings pass the gate.

### 5d. Traps in the modern std surface

These are the places a row is most likely to be wrong. Each one was
checked against the toolchain on this machine.

- The signed `div_ceil` and `next_multiple_of` are **still nightly
  only**. A row may teach the unsigned versions only. Saying that
  `i32::div_ceil` is std is simply wrong today.
- A float cast to an integer **saturates**: `9e30 as i32` is
  `i32::MAX`, not undefined behaviour. A `numeric_casting` row should
  say that plainly, because it is the opposite of what C does.
- `RwLockWriteGuard::downgrade` is an **associated function that takes
  the guard by value**, so it is `RwLockWriteGuard::downgrade(guard)`,
  not `guard.downgrade()`.
- `Option::is_some_and` takes the value by value and returns a bool, so
  it replaces `map(...).unwrap_or(false)` and not `map_or`.
- `Vec::into_parts` is the current spelling; `into_raw_parts` is the
  older one. `Box::into_parts` is NOT available on rustc 1.100.1
  (E0599), so a row cannot use it. `Box::take` returns
  `(T, Box<MaybeUninit<T>>)`; pair it with `Box::write` when reusing
  the allocation.
- `LazyLock` needs `T: Sync` for a `static`, because the initializer
  can run on any thread. A row that puts a non `Sync` value in a
  `LazyLock` static does not compile.

## 5e. Complexity law (operator call, 2026-12-19)

The corpus has enough basic examples. New Rust rows must add depth, not
another one call basic. For each batch: write 2 easy / 3 medium / 3 hard
or lean harder (0 easy / 4 medium / 6 hard is fine). A hard row shows
real logic: a small state machine, a two stage pipeline, a borrowed slice
split across workers, a frame read in steps, a guard held to the right
scope, or error paths handled without a shortcut. Keep the prose plain and
one idea per block, and keep the code honest and idiomatic. Do not pad a
row with filler lines to look hard. The validator's difficulty check still
centres on 3/8, 3/8, 2/8 with a 25 point window; aiming at 2/3/3 or harder
stays inside it.

## 6. What to synth, by group

Every category has a `description` in `categories.json`. That description
defines its scope. Do not borrow rows across categories, and do not widen
a category with new topics: depth beats breadth at this size.

### core_language (weight 1.3, 1000 rows each)

The language strategies. One concept per row, taught through one concrete
case: `ownership`, `borrowing`, `lifetimes`, `option`, `result`,
`pattern_matching`, `error_types`, and the numeric/string foundations.
Traps are first-class content (`type_inference`, `numeric_casting`,
`checked_arithmetic`): show the wrong version failing in the user turn
or prose, then the right version in code. `unsafe_foundation` is the
only category allowed the keyword, per section 4.

Modern touches: `let ... else` in `option` and `result` rows, `if let`
guards in `match_guards` rows, the never type and `Infallible` as an
alias in `error_types` rows, and `impl Trait` in argument and return
position in `functions` and `traits` rows.

### std_library (weight 1.2, 1000 rows each)

Day-to-day std work: text, files, paths, env, args, time, formatting,
processes, doc comments. Commands and filenames may appear in backticks
in prose. `commands_and_processes` shows `std::process::Command` with
output handled; never shell out to a text pipeline the std row could do
itself.

Modern touches: `str::trim_prefix` and `trim_suffix` in
`splitting_and_searching_text` and `replacing_text` rows, `Vec::from_fn`
in `string_building`, `Box::into_parts` and `Vec::into_parts` in
`memory_layout_and_repr`, `mem::size_of_val_raw` and
`alloc::Layout::for_value_raw` there too, and `DropGuard` for cleanup
in `io_errors` rows.

### data_structures (weight 1.1, 1000 rows each)

Std collections and smart pointers. Every container row says when NOT to
use it in one plain clause (`linked_list` exists to teach that Vec and
VecDeque usually win). Iterator rows teach lazy adapters by chaining,
then collecting.

Modern touches: `LazyLock` and `OnceLock` in `custom_wrapper_types` and
`cell_and_refcell` rows, `Arc::map` in `rc_and_arc`.

### concurrency_systems (weight 1.0, 1000 rows each)

Threads, scoped threads, mpsc, Mutex/RwLock, atomics, Condvar/Barrier,
Send/Sync, TCP, UDP, and the async foundation (Future/Poll and a
handwritten `block_on`; there is no std runtime and rows must not
pretend otherwise). Examples must terminate and must not race by
construction. Timing sleeps as synchronization are banned; show the
channel, join, or lock instead.

Modern touches: `std::thread::available_parallelism` for a pool size in
`thread_pool_by_hand`, `Waker::noop` in `async_foundation`.

### testing_toolchain (weight 1.0, 1000 rows each)

Cargo layout, modules and files, rustfmt/clippy discipline, unit and
integration and doc tests, panics and assertions, Instant timing,
build scripts, workspaces, rustc flags. Manifest examples declare zero
dependencies. `rustfmt_and_clippy` rows show before/after only when the
after passes section 5; the lesson is fixing code, never suppressing.

Modern touches: a `[lints]` table and `[lints] workspace = true` in
`cargo_project_layout` and `workspace_basics` rows, `cargo clippy --fix`
in `rustfmt_and_clippy` rows, and the edition 2024 style edition in
`rustfmt_and_clippy` rows.

### programs_patterns (weight 1.1, 1000 rows each)

Whole small std programs and reusable shapes: a CLI skeleton, a tiny
lexer, a tiny parser, a logger, an LRU cache, graph traversal, a state
machine, a thread pool. Each row is still one idea: the user asks for
the shape, the assistant gives the prose sentence and the complete
block. Longer programs may span one block over several turns only in
the multi-turn shapes these categories describe.

### 6b. Coverage gaps, for the operator

Gaps against the Rust of today are **proposals, not law**:
`categories.json` is not edited to fit a row, and not edited to fit a
gap either. The operator decides. The older list below has landed as
real categories (`lazy_initialization`, `const_generics`,
`phantom_data_and_variance`, `let_else_and_guards`), and the 2026-12-20
call added the `ui_*` categories (section 6c) and the `llm_systems`
group (section 6d). A growing corpus earns new categories by operator
call; a row never does.

### 6c. UI categories, FFI and unsafe (operator call, 2026-12-20)

The ten `ui_*` categories teach the platform side of a real UI: window
chrome, widget trees, layout, events, focus, rendering, accessibility,
tray and startup, settings persistence, and updates and packaging.
Some are still empty files waiting for rows. Their descriptions name
the platform boundary, so a row may show the FFI across it instead of
stopping at an ASCII model of a window.

- **FFI and `unsafe` are allowed here**, in the `unsafe_foundation` and
  `concepts` files too, as long as the example clears every gate:
  rustfmt clean, `rustc -D warnings` clean, `cargo clippy -D warnings`
  clean, no allow blocks, zero-crate imports, both editions, and the
  tests gate. That permission is data in `rules.ffi_allowed_categories`;
  a row in any other category that uses `unsafe` or `extern` is refused
  as `ffi_out_of_category`.
- **Keep the boundary small.** FFI declarations live in one platform
  module behind `#[cfg(target_os = "...")]`, and `unsafe` stays in the
  calls that cross it; the rest of the block is safe Rust. Write
  `unsafe extern "C" { ... }` (or `"system"`), which compiles at the
  pinned edition 2021 and at 2024. State the invariant in a
  `// SAFETY:` comment next to the call; the door refuses a new FFI
  block without it (`unsafe_without_safety`).
- **Every FFI or `unsafe` row needs a `#[test]` in one of its Rust
  blocks** that checks the safe side of the boundary: a layout pass, a
  hit test, a focus order, a config round trip. The tests gate runs it,
  and the door refuses the row without it (`ffi_without_tests`). Across
  a batch, at least `ceil(0.20 * n)` rows must carry `#[test]` in the
  example; that floor is `rules.batch_min_test_share` and
  `check-template` reports the share per category.
- The rest of the lane law still applies: hand-written rows only,
  one idea per block, plain prose answering the user's turn, echo of
  the user's nouns, complete units that compile and run, no crate and
  no dependency in a manifest. A terminal example in these categories
  stays ASCII; a graphical example may draw what its own canvas gives.

### 6d. LLM systems (operator call, 2026-12-20)

The `llm_systems` group teaches what this repo's `models/` crate actually
does, from scratch without crates: tokenizer, prepare, trainer, checkpoint,
generation, probe and eval. It is 34 categories at 2000 rows each, so the
domain has room while the corpus grows toward hundreds of thousands of
Rust rows. Every row is still one hand-written idea in one complete block,
with the same code law, voice law, tests floor and template gates as the
rest of the lane. No crates, no GPU runtime, no external tooling in the
loop; rustfmt, rustc and clippy are tools, never dependencies.

The categories follow the pipeline in order:

- **Data and tokenizers**: `corpus_packing`, `binary_packed_formats`,
  `dataset_split_sealing`, `vocabulary_building`, `tokenizer_atomization`,
  `byte_pair_encoding`.
- **Shapes and kernels**: `tensor_layout_by_hand`,
  `matrix_multiply_kernels`, `compute_kernels`, `shader_math`,
  `shader_source_generation`, `attention_kernels`,
  `recurrent_state_kernels`, `normalization_and_activations`,
  `softmax_and_numerical_stability`, `positional_encodings`,
  `embedding_lookup`, `quantization_by_hand`.
- **Training**: `backprop_by_hand`, `optimizer_steps`,
  `learning_rate_schedules`, `loss_functions`, `training_loop_core`,
  `parallel_training_workers`, `memory_arenas_for_training`,
  `checkpoint_serialization`, `deterministic_rng`.
- **Inference and measurement**: `autoregressive_inference`,
  `inference_state_cache`, `sampling_and_decoding`,
  `generation_probe_bench`, `evaluation_and_breakdown`,
  `model_config_and_shape`, `llm_cli_pipeline`.

Two boundaries to keep straight. Shaders are taught as math in safe std
Rust (`shader_math`) and as WGSL or GLSL source generated as text with
`fmt::Write` (`shader_source_generation`); no row pretends a GPU runtime
or a shader compiler is available. Kernels are plain loops over flat
slices, with accumulation order and numerical stability visible in the
code. Where a row shows a checkpoint, a packed file or a probe report,
it shows the format and the reader, not a trained model shipped as data.
Read `models/README.md` for the real shapes and names before writing a
row here: the corpus teaches the same mechanisms, in small honest units.

## 7. The loop

Do not hand-write ids and do not edit a jsonl file directly. One door:

```bash
# 1. what is short, and what to write next
cargo run --manifest-path pipeline/Cargo.toml -- next --english data/rust --top 5

# 2. write a batch of 5 to 20 rows as a jsonl file OUTSIDE data/rust/ (ids and
#    category are filled in for you; turns, intent and difficulty are yours)

# 3. append through the pipeline: validates, gates the rust code (fmt, rustc,
#    clippy, tests gate), dedups, assigns rs_* ids, locks — a bad block refuses the row
cargo run --manifest-path pipeline/Cargo.toml -- add --english data/rust --category threads_spawn_join --rows tmp/batch.jsonl --by <your-name>

# 4. audit the whole corpus (add already gated the code in the batch)
cargo run --manifest-path pipeline/Cargo.toml -- validate --english data/rust

# 5. numbers: coverage against targets
cargo run --manifest-path pipeline/Cargo.toml -- status --english data/rust

# 6. template shape (so%, article openers, single sentence, main-only)
cargo run --manifest-path pipeline/Cargo.toml -- check-template --english data/rust --top 10
```

`next --english data/rust` lists only categories below target; `add`
refuses a category at or past `target_rows` (exit 2) and skips rows past
the remaining room with `target_reached`. The corpus keeps growing until
the model works, so targets move: as of 2026-12-20 the 34 `llm_systems`
categories alone hold 68,000 rows of deficit. Follow `next` rather than
an old fullness note; when `next` says every category is at target, stop
writing new rows and fix existing ones instead. A staged batch for a full
category is stale: delete it, do not retry.

Rule of the loop: run `validate` before you write, and after every
append. `pipeline add` gates each batch's code as it appends. After a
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

**Run the snippet once.** The gates compile a row and run its `#[test]`
units; they do not execute a `fn main` program at append time
(`check-rust --run` is the tool for that). A block whose main panics,
hangs, or prints something the prose does not claim is a defect in the
row, and no gate will find it for you.

### 7b. What makes a Rust row useful to the model (suggestions, not gates)

- **Multi-turn debug rows are the rarest and most valuable shape.**
  Only 26 of 53,985 old rows have a second exchange. A hard row where
  the first reply gives code, the user reports a failure or asks for a
  change, and the second reply fixes or extends it teaches the model to
  read a report and patch, not only to write from scratch.
- **Return, do not only print.** A function that returns a value the
  caller uses (or a test that asserts it) shows the type and the
  contract; `println!` shows the output. Use both across a batch.
- **Let the user's turn carry the symptom.** "it says cannot borrow as
  mutable twice" or "the second line is missing" gives the model
  something to condition on. A user turn that already names the fix
  teaches paraphrase, not diagnosis.
- **One mechanism per row.** If the block needs two unrelated std
  pieces, split it; the second half is a good follow-up turn.
- **The prose names the mechanism in the user's words.** "the map owns
  the key, so remove takes it back" beats "the API is flexible". Keep
  it to one or two sentences under the cap (60 words).

### 7c. Drift watch — v23 (update after every training run)

**Rewrite this block from the newest run**, then drop the old one. Read
`eval --breakdown` and the `probe --tokens 256` file on the 12 frozen
prompts. Stale targets here are how the model drifts back.

- v23 (`model_best.bin`): rs 0.8822, en 2.3168 (other lane). Worst Rust are
  thin new categories: ui_updates_and_packaging 1.2424, model_config_and_shape
  1.2229, unsafe_foundation 1.1859, macro_engineering 1.1825,
  shader_source_generation 1.1705. Nine categories have 17-18 rows:
  asref_borrow_deref, pin_and_unpin, binary_and_endian_encoding,
  io_traits_and_cursors, idiomatic_refactoring, arena_and_index_graphs,
  performance_and_allocations, cross_platform_std, http_and_text_protocols.
  UI categories have ~103-112 rows; llm_systems has 13,097 of 68,000.
- Why: old short rows still outvote new ones. `, so` is 46% of older replies
  and 43% of newer ones (English new 32%); single-sentence 72% in newer rows;
  45+ word replies 3.1% (English 15.8%); 106 of 164 categories still exceed a
  ceiling. The v23 probe used `, so` in 9 of 12 replies and the phrase `print
  shows` in 3 (#6, #7, #8; 557 corpus rows carry it).
- Probe misses to fix with different-angle rows, not more of the same:
  #4 count words: gave `HashMap::get(words, |word| ...)`; v22 gave the right
  `entry(word).or_insert(0)`. #7 checked_add on u32: code called `split_at`.
  #6 shadowing: code compiled but never rebound the same name. #10 threads +
  collect: garbled atomic code. #12 parse bool: prose said parse returns a
  bool (it returns `Result`). #8 code right, prose "so the print shows".
- Write now:
  - fill the 17-18 row categories and the thin UI and llm_systems categories
    from `atlas` and `next` before adding anywhere else.
  - one mechanism per row. When a row joins two (spawn + collect, parse +
    handle error), show the exact return type and assert it in a `#[test]`;
    hard rows return a value, not a `println!` demo.
  - prose: 2-3 sentences, 25-45 words, say what the call returns and the
    failure case (`Some`/`None`, `Ok`/`Err`). Never end the first sentence
    in `, so`, never `print shows` or `the caller ...`.
  - hashmap_basics, checked_arithmetic, shadowing, threads_spawn_join,
    parsing_numbers: add rows where the user's wording is messy and the
    answer corrects a wrong idea, not rows that repeat the plain how-to.
  - multi-turn debug rows: only 2.9% of the lane (newer rows 3.8%).

## 8. Quality bar, per file

A file is done when it has `target_rows` rows and all of these hold:

- `validate` exits 0, with no errors and no unexplained warnings.
- Every block passed the append gate when its row landed: fmt clean,
  warnings-denied clean, clippy clean, zero allow blocks, and every
  `#[test]` in a block compiled and passed the tests gate. `check-rust`
  on the whole file re-runs that sweep if you want one; the door already
  refused any row whose code failed.
- Every block runs, and its output is what the prose says it is.
- No exact duplicates and no near duplicates: 3-shingle Jaccard
  similarity below 0.45 against every other row, checked at append.
- Top opening frame below 12% of the file.
- Assistant prose mean inside 8 to 60 words.
- Template shape inside the append ceilings: `so` connective ≤ 25%,
  article opener ≤ 25%, single-sentence ≤ 80%, `main`-only blocks ≤ 50%
  of a batch, user-turn fragments ≤ 10%, tested examples ≥ 20% of a
  batch of 5 or more (`check-template` reports these per file; old
  files may exceed them, new rows may not).
- FFI and `unsafe` only in the categories named in
  `rules.ffi_allowed_categories`, with a `// SAFETY:` comment and a
  `#[test]` that the tests gate ran (section 6c).
- Zero lexical overlap between the user turn and the reply below 15%
  of rows.
- Difficulty mix near 2/3/3 easy/medium/hard for new rows, inside the
  validator's 25 point window around its 3/3/2 centre.
- Intent mix close to even across the category's `intents`.
- Zero crate dependencies: every import in every block resolves under
  `std::` or the block's own items, and platform FFI appears only in the
  allowed categories (section 6c). The pipeline rejects anything else.
- The code compiles at edition 2021 and at edition 2024 while the gate
  defaults to 2021 (section 5b).
- The row teaches Rust of 2026, not Rust of 2021: no crate answer that
  std now provides, no `static mut`, no let chains until the gate moves.

## 9. Do not

- Do not template or script-generate rows. Hand-written rows only: no
  slot-filling or generator frames (operator ruling, 2026-12-09).
  Scanners may report on rows; they may not author them.
- Do not add a row that could sit in any category. Pick the file it teaches.
- Do not add a second row that says the same thing in different code.
- Do not add a row to fix a metric. Fix the row that broke it.
- Do not change `categories.json` to fit a row. Ask the operator first.
- Do not use a crate, an allow block, or `unsafe` outside
  `unsafe_foundation`, `concepts`, or the `ui_*` categories to make a
  row easier to write, and do not use it even there without a
  `// SAFETY:` comment, a `#[test]`, and clean gates (section 6c).
- Do not use edition 2024 only syntax (let chains) while the gate
  compiles at edition 2021.
- Do not use `static mut`. It is an error in edition 2024, and
  `OnceLock` or `LazyLock` is the modern replacement.
- Do not add a new `std::env::set_var` or `std::env::remove_var` row:
  one is already in the corpus at the pinned edition, and both become
  unsafe in 2024.
- Do not teach a crate API as if it were std, and do not teach an old
  std API as if it were the current one.
- Do not refill a category that `next` does not list: it is at or past
  target, and the door will refuse the batch. Delete a staged batch for
  a full category instead of retrying it.
- Do not write another `fn main` with a single `println!` unless that is
  the shape the user asked for; half of every new batch must be library
  units or multi-item programs.
