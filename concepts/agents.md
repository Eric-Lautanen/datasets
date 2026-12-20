# concepts/ — full concept apps, built with the operator

This folder is the workshop for the Rust `concepts` category. It is **not**
a dataset folder and not a scratch folder for one-line rows. A concept is a
complete, runnable app with zero crate dependencies: the Rust standard
library plus direct platform FFI for a graphical UI. The operator builds it
together with an agent, verifies it by hand, and only then releases it into
the corpus.

Operator ruling, 2026-12-10: this is the one exception to the hand-written
row law in `data/rust/agents.md` §3b. Rows in `data/rust/concepts.jsonl`
are prepared from the verified app directories below by a dedicated pipeline
step. Every other Rust category remains hand-written, one row at a time.

Read `data/rust/agents.md` in full before working here. Where this file and
that file disagree, this file wins only inside `concepts/`.

## 1. Why this lane exists

Single-snippet rows teach mechanisms. They do not teach the thing a coding
guru actually has to do: choose a folder layout, split a program into files,
wire the files together, and ship an interface a human wants to look at.
The `concepts` category teaches that whole shape in one row. Volume comes
from the other categories; depth comes from here.

A concept app is either:

- **with UI** — built without crates. A terminal UI uses aligned columns,
  clear headings, predictable keyboard input and ASCII-safe drawing
  (`+----+`, `|`, `-`). A graphical UI is a real native window: direct
  platform FFI through `extern "C"` declarations, a software-rendered
  canvas shared by every platform, and no external GUI or TUI crate. The
  FFI lives in one platform module; `unsafe` is confined to that module and
  to the calls that cross it, each with a `// SAFETY:` comment and a unit
  test that checks the safe side of the boundary. Write `unsafe extern "C"`
  (or `"system"`) so the block compiles at edition 2021 and 2024. Graphical
  apps support Windows, macOS and Linux behind `cfg(target_os = ...)`,
  verified on the platform available to the operator and checked on the
  others; or
- **without UI** — a complete tool, daemon shape, parser, or library with a
  runnable demonstration in `src/main.rs`.

The operator decides which kind a concept is and reviews the UI (if any)
before it can be prepared into a row. The graphical route is an operator
ruling of 2026-12-10; it does not make crates legal anywhere in this lane.

## 2. Layout

```
concepts/
  agents.md                 this file
  APP_TEMPLATE/
    README.md               what every app folder must contain
  <app-name>/
    concept.json            the manifest the prep step reads
    Cargo.toml              edition 2021, zero dependencies
    src/
      main.rs               entry point / demo
      <module>.rs           one responsibility per file
    README.md               short concept notes and how to run it
    VERIFIED                written by the operator after review
```

Rules for an app folder:

- Lowercase, hyphenated app names (`todo-tui`, `log-viewer`, `grid-solver`).
- At most **five source files** per row (see §5: the row contract caps a row
  at ten turns). A larger app is split into several rows or simplified.
- No binaries, no downloads, no vendored code. `cargo run` creates `target/`
  and `Cargo.lock` in the app folder; keep generated output out of the
  delivered app (build with `CARGO_TARGET_DIR` pointed at scratch, remove
  `Cargo.lock` before `VERIFIED`). Never commit a built artifact.
- A UI app needs a **non-interactive demo path** (a `--demo` flag or piped
  input) that exits 0. The interactive screen is for the operator; the demo
  is what the gate and the row can run to completion. An app that only waits
  for keystrokes forever cannot be gated or prepared.
- `Cargo.toml` declares `[dependencies]` empty. If a job needs a crate,
  the concept is out of scope for this corpus.
- No `#[allow]`, `#[expect]`, `#[cfg_attr(... allow ...)]`, or any other lint
  suppression, in source or manifest. `unsafe` is allowed only where a
  graphical app crosses into its platform API, inside the platform module;
  keep every other module safe. No `todo!()`, `unimplemented!()`, or stub
  returns.
- Both editions: the code must compile clean at edition 2021 (the corpus
  gate) and at edition 2024. No edition-2024-only syntax such as let chains.
- **The house gate applies to concept apps exactly as it does to crate code
  and dataset code:** `cargo fmt --check`,
  `cargo clippy --all-targets -- -D warnings`, and `cargo test` (where tests
  exist) must all pass after every change, with warnings denied. No allow
  blocks of any spelling, no `expect` used as a lint suppression, no
  `#![allow(...)]`, no `#[cfg_attr(... allow ...)]`. If a lint objects,
  change the code; never quiet the check. An app that crosses into a
  platform API needs `#[test]` units on the safe side of that boundary;
  when the app becomes a `concepts` row, the pipeline tests gate compiles
  every `#[test]` in each fenced block as a harness and runs it at append,
  so a failing or hanging test refuses the row.
- `cargo run --quiet` must exit 0.

## 3. The build loop with the operator

1. **Agree on the concept.** One sentence: what the app does and why it is
   worth teaching. Name the UI kind (terminal UI or no UI) and the std
   features it will exercise.
2. **Build in `concepts/<app-name>/`.** The operator works with one or more
   agents here. Multiple agents may draft different modules, but the
   operator owns the folder and the final shape.
3. **Iterate freely, but do not comment during iteration.** While the app is
   being built, code carries no explanatory comments. Comments are added
   once, in the final pass, after the design is settled. This keeps the
   corpus free of comments that describe abandoned versions.
   **After every change, the agent launches the app** (`cargo run --quiet`)
   when it has a UI, so the operator can see the current screen and verify
   it. For an app without a UI, run the demo and show its output instead.
   Do not hand back a change with "it compiles" as the evidence: show the
   running app (or demo output), the gate output, and what the operator
   should check.

   If the building agent has vision and its harness can show the running
   UI — or the demo image produced by the non-interactive path — the agent
   owns the visual loop: render, look, fix collisions and proportions,
   re-render, and repeat until the screen reads cleanly. That agent needs
   little human interaction during iteration; the operator still reviews
   the finished screen in step 4 and signs it off in step 6. Without that
   vision, the operator drives each visual check instead.

   **Audit often.** Every few iterations, step back and audit the whole
   codebase, not just the last edit: rerun every gate, check the manifest
   against the app that actually runs, look for dead code, stale comments,
   generated files and law drift, and fix what the audit finds before the
   next feature. Small repeated audits keep a concept app clean; a single
   cleanup at the end does not.
4. **Run it.** The operator runs the app, checks the UI layout (if any),
   checks the help text and error paths, and polishes anything that looks
   wrong. A UI is not done because it compiles; it is done when a person can
   read it without being told where to look.
5. **Final comment pass.** Add short comments only to non-obvious decisions:
   why a borrow is structured this way, why a buffer is pre-sized, why a
   state machine has a particular arm. No restating the code, no narration,
   no "this function adds two numbers".
6. **Write `concept.json` and `VERIFIED`.** The manifest is the contract for
   the prep step; before writing it the operator checks that its `files`
   order, `role` sentences, `intent`, `difficulty` and `verified_output`
   match the app they just ran. `VERIFIED` (a one-line note with date,
   reviewer and the demo command) is the sign-off. Nothing is prepared
   without it.

## 4. `concept.json` — the manifest

```json
{
  "title": "Todo list with a terminal UI",
  "summary": "A standard-library-only todo app with add, done, list and quit commands.",
  "ui": true,
  "difficulty": "hard",
  "intent": "how_to",
  "files": [
    { "path": "src/main.rs", "role": "keep the command loop in main and hand each command to the store.", "step": "start the app with its command loop" },
    { "path": "src/store.rs", "role": "hold the todo list in one struct so every command edits the same data.", "step": "add the store that holds todos" },
    { "path": "src/ui.rs", "role": "draw the todo list and help line so the screen stays readable in a terminal.", "step": "add the screen that draws todos" }
  ],
  "run": "cargo run --quiet",
  "verified_output": "commands: add, done, list, quit"
}
```

- `files` is in **build order**: the first file is the one a reader should
  see first, not alphabetical order. At most five entries.
- `difficulty` is exactly `easy`, `medium` or `hard`; `intent` is exactly one
  of the category's intents (`explain`, `example`, `how_to`) — a row has one
  intent, not a list.
- `step` becomes the user turn for that file: plain English, at most 40
  words, naming the file's job so the answer can echo that noun.
- `role` becomes the assistant's first sentence: **8 to 30 words**, one
  plain sentence, echoing the noun from `step`. Short labels like "store"
  or "entry point" are too short and fail the corpus word floor.
- `verified_output` is what the operator actually saw; the prep step puts it
  in the run turn, and it must match a real run of the demo path.
- `ui` is `true` only when the operator has reviewed the screen.

## 5. How this becomes a row

`data/rust/concepts.jsonl` holds **one row per app**. A row is multi-turn:

- turn 1, user: the concept request and a **short plain-word summary** of
  the folder layout (a full tree will not fit the 40-word user cap);
- one pair per file in manifest order: user names the next file and its
  `step`, assistant gives the `role` sentence and the fenced `rust` block;
- the last user turn asks how to run it; its assistant sentence names the
  command and expected result **before** the code block, never after it.

Constraints inherited from `data/rust/agents.md`:

- exactly the keys `id, category, intent, difficulty, turns` plus optional
  `thinking` and `batch`; the pipeline assigns `id` and `category`.
- **at most 10 turns (5 file pairs)** and **2400 characters per turn**
  including the fenced block. A source file too large for one turn is split
  into smaller modules in the app, not truncated in the row.
- user turns at most 40 words; assistant prose 8–30 words per turn;
  `category` is always `concepts`; `intent` is the manifest's single value.
- echo law and voice law still apply: the assistant sentence uses the
  noun the user just named, with no "X is Y" riddle frames, no marketing
  prose, and no summary paragraph after the code.
- ASCII only, LF, one JSON object per line, no blank lines.
- every fenced block is a complete unit that compiles, passes clippy with
  warnings denied, and exits 0; every `#[test]` in it passes the tests
  gate. A module file is shown as an inline
  `mod <name> { ... }` plus a tiny `main` that exercises it, so no block
  depends on code from another turn. The block is a **self-contained
  teaching version** of that file, not necessarily byte-identical to the
  app source; the app folder remains the operator-verified artifact.
- `thinking` is not used in concept rows: the build decisions belong in the
  final code comments and the manifest, not in a hidden line.

## 6. The prep step (planned, not yet implemented)

A future pipeline subcommand reads every `concepts/<app>/concept.json` that
has a `VERIFIED` file, runs the code gates, converts each app into one
multi-turn row, deduplicates against the corpus, and appends through the
same door as every other Rust row:

```
pipeline concepts --from concepts --out data/rust/concepts.jsonl --by <name>
```

The prep step is a **curation tool**: it may read, compile, check and
serialize rows; it may never invent prose, code, or a design. Everything it
emits must come from the operator-approved app directory. The only allowed
transform is mechanical: wrapping a verified `src/<module>.rs` body in
`mod <module> { ... }` and a three-line `main` that calls it, using the
manifest's `role` verb. That wrapper is packaging, not new design, and the
agent who built the app must confirm it runs. Until that step exists,
`data/rust/concepts.jsonl` stays empty and no concept row is landed.

## 7. Do not

- Do not write rows by hand into `concepts.jsonl`.
- Do not prepare an app without `VERIFIED` and a complete manifest.
- Do not add comments during iteration; add them only in the final pass.
- Do not use a crate, an allow block, or a stub. Do not use `unsafe` outside
  a graphical app's platform module, and not even there without a
  `// SAFETY:` comment and a `#[test]` that clears the tests gate. A terminal
  UI stays ASCII; a graphical UI may draw any glyph its own font defines.
- Do not ship a UI app that only waits for keystrokes: the demo path must
  exit 0 without a human.
- Do not put more than five files in one app manifest; split the concept.
- Do not comment during iteration or leave comments from abandoned designs
  in the final code.
- Do not edit `data/rust/categories.json` to fit an app; ask the operator.
- Do not leave `target/`, `Cargo.lock`, binaries, logs, or scratch files in
  the delivered app folder.
