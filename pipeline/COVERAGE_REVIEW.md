# Coverage review — english/ + rust/ for a Rust coding guru

Question (Human, 2026-12-09): do the 100 english categories and the 100
rust categories cover everything needed to build a Rust coding guru?
Method: read every category name/description/intents in both
`categories.json` files, checked against what a coding-first small model
must handle (understand requests about code, debug, edit, explain, and
write idiomatic Rust using only the standard library). Findings, with timestamps below; row
content was not re-audited here, only category coverage.

## Verdict

Both sets are close. English covers request understanding well; its one
missing shape is bounded edits to code the user supplies. Rust covers the
language and std well; four guru-essential topics had no home category
and now do (swaps below). Neither set needs more than 100 categories;
the fixes are swaps and description folds, not growth.

## rust/ — gaps found and fixed (2026-12-09, this review)

Swapped out (low daily value for a coding guru) → swapped in:

| out | in | why |
|---|---|---|
| `doc_comments` | `debugging_and_backtraces` | No category taught crash diagnosis: RUST_BACKTRACE, debug assertions, panic locations. Doc comments folded into `modules_and_files`. |
| `operator_traits` | `derived_traits` | Derive mechanics (Debug/Clone/Eq/Hash/Ord…) are daily work; operator overloads are niche. Folded into `traits`. |
| `float_methods` | `memory_layout_and_repr` | `size_of`/`align_of`/`repr` underpin FFI and perf reasoning. Float methods folded into `scalar_types`. |
| `fold_and_collect` | `associated_types` | `Iterator::Item`/`FromIterator` had no home. Fold/collect folded into `iterator_adapters`. |

Folded into existing descriptions (no new category): Weak pointers →
`rc_and_arc`; Deref coercion → `box_pointer`; const generics →
`generics`; Cargo profiles/features → `cargo_project_layout`; custom
Hash/Eq keys → `hashmap_basics`.

Coverage that already held: ownership/borrowing/lifetimes, Option/Result
and custom error types, checked arithmetic, UTF-8 handling, files/paths/
env/args, hash/btree/vecdeque/heap collections, threads/channels/mutex/
atomics/condvar, TCP/UDP, async foundation without a runtime, cargo/
modules/rustfmt/clippy/tests/build scripts/workspaces, and whole-program
patterns (lexer, parser, thread pool, LRU). Unsafe is confined to
`unsafe_foundation` with a SAFETY-comment law.

Residual accepted gaps (fold when rows demand, not before): PhantomData
and `?Sized` finesse, SIMD, cross-compilation targets, generative
property testing. None blocks a first coding-guru model.

## english/ — recommendations for buffy (her lane; not edited here)

Strengths: request_english (20) covers greetings through disagreement;
reasoning (15) covers ambiguity, constraints, root cause, verification;
tooling (20) covers terminal/git/build/test/review at the right grain;
language_core concepts are language-agnostic as required.

One missing shape: **bounded edits to supplied code.** `code_review`
covers reading a change for problems and `explaining` covers walkthroughs,
but the daily coding-guru request is "here is my function, fix this line /
add a guard / rename this" — an edit-the-given-code shape with no
category home. Recommendation: swap `exceptions` (throwing/catching —
redundant next to `error_handling` for a Rust-first guru; fold the
contrast into `error_handling`'s description) for a new `code_editing`
category in language_core or tooling, intents `["how_to", "debug",
"example"]`, description: "Small bounded edits to code the user pastes:
fix the line, add the guard, rename the thing, keep the rest."

Minor, optional: quantities (sizes, timeouts, percentages) currently
ride on `estimation`; fine unless rows show strain. `rust_examples` in
english overlaps the rust/ domain by design (bridge file); keep.

## Evidence

- `rust/categories.json`: 100 unique names/files, groups 30/25/15/10/10/10,
  43,250 target rows. `pipeline validate --english rust` after swaps:
  100 categories, 3 rows (seed), 0 errors.

- `english/categories.json`: 100 categories, 48,500 target rows, groups
  20/15/30/20/15; row_schema now includes `thinking`.
- Swapped-out rust files were verified 0 bytes before removal; the four
  new files were created empty. Count stayed 100.

## Addendum (2026-12-20): growth replaces the 100-category verdict

The verdict above was correct for the 2026-12-09 corpus, not for a
long-running one. The operator's 2026-12-20 calls raised every existing
category to 1000 rows, added ten `ui_*` categories, and added the
`llm_systems` group: 34 categories at 2000 rows each covering data
packing, tokenizers, tensor shapes, compute and shader kernels,
training loops, checkpoints, inference and evaluation. That is the
domain this repo's std-only `models/` crate actually implements, and
the old 100-category set had no category for any of it. Rust now has
155 categories and 189,000 target rows, with the corpus expected to
reach hundreds of thousands of rows before the model works.

The swap-and-fold logic still holds inside a group: a row never earns
a category, and `categories.json` is only changed by operator call.
What changed is the horizon: growth is by new groups and higher
targets, not by refilling old files past their target. `pipeline
validate --english data/rust` after the additions: 155 categories,
0 errors.

## Addendum (2026-12-26): std Rust & English gap pass

Added 3 English categories (132 → 135, 135,000 target rows) and 9 Rust
categories (155 → 164, 198,000 target rows) to close remaining daily
coding-guru gaps without duplicating existing homes:

- **English (`data/english/`)**:
  - `data_modeling` (`data_systems`, 1000): domain state, flat vs nested, invalid states unrepresentable.
  - `performance_reasoning` (`reasoning`, 1000): measuring before optimizing, latency vs throughput, bottleneck triage.
  - `reading_specs_and_docs` (`reasoning`, 1000): contracts, edge cases, contradictions, missing specs.
- **Rust (`data/rust/`)**:
  - `asref_borrow_deref` (`core_language`, 1000): flexible borrowed APIs (`AsRef`, `AsMut`, `Borrow`, `ToOwned`, `Deref`).
  - `pin_and_unpin` (`core_language`, 1000): `Pin`/`Unpin` semantics and safe projection.
  - `io_traits_and_cursors` (`std_library`, 1000): generic streaming I/O (`Read`, `Write`, `Seek`, `BufRead`, `Cursor`, `io::copy`).
  - `binary_and_endian_encoding` (`std_library`, 1000): endian byte conversions, framing, hex/base64 by hand.
  - `arena_and_index_graphs` (`data_structures`, 1000): `Vec` arenas and typed indices instead of `Rc<RefCell<_>>`.
  - `http_and_text_protocols` (`concurrency_systems`, 1000): HTTP/1.1 and line protocols over `TcpStream`.
  - `cross_platform_std` (`testing_toolchain`, 1000): `cfg`/`cfg!`, `OsStr`/`OsString`, path separators, line endings.
  - `performance_and_allocations` (`testing_toolchain`, 1000): avoiding clones, buffer reuse, capacity, `black_box`.
  - `idiomatic_refactoring` (`programs_patterns`, 1000): rewriting working std Rust to be clearer and more idiomatic.

Empty `.jsonl` files were created for each new category and validated
with `pipeline validate` on both lanes.
