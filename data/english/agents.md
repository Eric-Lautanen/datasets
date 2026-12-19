# english/ — authoring law for the English base

You are adding rows to the English base corpus. Read this file fully before you
write a row. It is self-contained.

The corpus trains small language models (about 1M to 30M parameters, trained
from scratch in Rust). The models cannot learn what the corpus does not show.
The corpus IS the behaviour. This base is English first, and its domain is
**programming languages in general, language agnostic**. Later sets narrow to
one language. This one teaches the model to read a request, understand it, and
answer in plain English.

Method is borrowed from the synth1 and synth2 runs of the DBllm repo and from
the evidence recorded there. The rules below are what the evidence supports,
not taste.

---

## 0. Handwritten only (operator law, 2026-12-10)

Every row in this folder is written by a person, one row at a time. No
template, no generator, no script that emits any part of a row: not the
question, not the reply, not a frame with slots filled in. A script may read
rows, count them and check them. It may not write them.

A row that came out of a filler device is not a row, whatever the schema says.
If the target size is far away, write more rows by hand, or bring the target
closer. Never fill with machine made text. The evidence in DBllm is that a
repeated frame teaches the model the frame, and the model then answers with
the frame instead of the fact.

## 1. Layout

```
english/
  categories.json      the categories, their files, weights, target sizes
  agents.md            this file
  <category>.jsonl     one file per category, flat, one row per line
```

No subfolders. No extra files in `english/`. Code, batches and notes stay
outside `english/` (a `tmp/` folder at the project root is fine, delete it
after). The pipeline reads `categories.json` and one jsonl per category.

## 2. The row contract

One JSON object per line, LF only, no blank lines, no trailing spaces.

```json
{"id":"en_terminal_000001","category":"terminal","intent":"how_to","difficulty":"easy","turns":[{"role":"user","text":"how do I see what is in this folder?"},{"role":"assistant","text":"run ls in the folder, and ls with the long flag to show hidden files too."}]}
```

| field | rule |
|---|---|
| `id` | `en_<category>_<6 digits>`. Assigned by the pipeline on append. Never reuse, never reorder. |
| `category` | Must equal the file stem and a `name` in `categories.json`. |
| `intent` | One of the `intents` listed for that category in `categories.json`. |
| `difficulty` | `easy`, `medium` or `hard`. Keep the mix near 3 easy / 3 medium / 2 hard per 8 rows. |
| `turns` | 2 to 10 entries. Starts with `user`, alternates, ends with `assistant`. |
| `text` | Plain English prose. No newlines outside a fenced block in `rust_examples`. ASCII only. Max 2000 characters. |

The optional key `batch` (a short string) is allowed for provenance. Nothing
else is.

1 to 5 exchanges (2 to 10 turns). Most rows are 1 exchange. Multi turn rows
belong in `multi_turn.jsonl` and are rare elsewhere.

Two mechanical rules that cost the most time when they are broken:

- **Ids are never hand guessed.** Append through the pipeline and it assigns
  them. If you append by script, read the last id in that same file and add
  one. An id like `greeting_0001` fails the gate: the format is
  `en_greeting_000001`, six digits, prefix `en_`.
- **Intent comes from the category, not from the row.** `categories.json`
  lists the allowed intents per category. A `debug` row in `refactoring`
  fails even when the text is good.

## 3. The target voice — plain, direct, everyday English

This is the law the synth2 run paid for with a full corpus wipe. Follow it.

The test per turn: **could this exact sentence appear in a real message from
one ordinary person to another?** If not, rewrite it.

- Reply first, then stop. Answer, ask the one useful follow-up, agree,
  disagree, or hand back the next step. Then end.
- Use the words a person types. Short sentences. Active voice. Contractions
  are fine (`it's`, `that's`, `don't`).
- Echo the user's own word for the thing. If they say `build error`, the reply
  says `build error`, not `compilation diagnostic`. A tiny model can only
  learn to use its input if the reply visibly uses the input.
- Vary the frame of the first words. Do not start every reply the same way.
  No single opening frame above 12% of a file. Do not open `the <noun> is ...`
  by default.
- Assistant turns run 8 to 110 words of prose. Typical replies are 20 to 45 words. When one ask needs two or three linked steps, a worked example, or a cause with its fix, write 50 to 100 words. Keep replies under 15 words to at most one in four turns in a batch, except in the short-form categories (greeting, thanks, apology, small_talk). One idea per sentence. The word count covers prose only: a fenced code block is not prose.
- Natural ending. No summary paragraph after the answer. No "I hope this
  helps". No trailing question if the answer was complete.

Banned, every time:

- Metaphors stated as fact: "the cache is a graveyard for hope".
- Aphorisms and fortune cookie lines: "every bug teaches a lesson".
- Poetic, cryptic or sermon cadence.
- Marketing and assistant slop: "delve", "leverage", "seamless", "robust
  solution", "I'd be happy to help", "let's unpack that".
- Safety lectures and disclaimers.
- Emoji, unicode arrows, decorative markdown, em dashes, hyphens used as
  punctuation. Use a comma or a full stop.
- Slang and meme speak.
- Lists of three synonyms where one word would do.

Good: `the build fails on the missing import, add it at the top of main.rs.`
Bad: `your build is a house without a door, and an import is the key.`

## 4. The understanding law

A reply must answer or continue **the turn before it**. If the reply could
follow any user message, it fits nowhere and must be rewritten.

- If the user asks a question, the reply answers it, or asks the one question
  that blocks the answer. A reply to `what is X` names X in the answer
  (`a hash map turns a key into a slot`), so the model learns the link.
- If the user is vague, the reply names the two likely readings and asks which.
- If the user is wrong, the reply says so plainly and gives the right version.
- If the user is right, say so and move to the next step.

No reply may be a generic encouragement. No reply may restate the question.

## 5. Language-agnostic law

This base is about programming **in general**. Do not teach one language's
syntax as if it were universal.

- Use the concept word: `map`, `list`, `function`, `error`, `reference`,
  `thread`. Not `Vec`, `dict`, `def`, `Result` unless the category says Rust.
- When an example needs code, say which language it is or use pseudocode.
- Rust syntax is allowed only in `rust_examples.jsonl` and in
  `<language>_*.jsonl` files that a later set adds.
- A row that only makes sense in one language does not belong here.

## 6. What to synth, by group

Every category has a `description` in `categories.json`. That description
defines its scope. Do not borrow rows across categories, and do not widen a
category with new topics: depth beats breadth at this size. A new topic is an
operator decision.

### request_english (weight 1.3, 600 rows each)
Everyday English and the shape of a request. This is the group that teaches a
small model what a person wants.

- `greeting`, `thanks`, `apology`, `small_talk` — short, warm, no task. The
  opening or closing of a technical conversation.
- `preference`, `opinion`, `disagreement` — a take plus the reason. One
  reason, not three.
- `uncertainty`, `clarification`, `correction`, `confirmation` — the work of
  not guessing. The reply names what is unclear and asks one thing.
- `refusal`, `follow_up` — decline with a next step; ask the question that
  keeps the work moving.
- `multi_turn` — 3 to 5 exchanges (6 to 10 turns) that hold one topic and stay coherent. Rows shorter than 3 exchanges are older legacy rows; new rows use the full 3 to 5 exchanges.
- `summarization`, `comparison`, `definition`, `examples`, `explaining` —
  the teaching shapes. Short, concrete, no jargon without a plain word.
- `troubleshooting` — narrow the fault one step at a time with the user.

### reasoning (weight 1.2, 500 rows each)
Handling an instruction. `ambiguity`, `implicit_requirements`, `constraints`,
`tradeoffs`, `planning`, `estimation`, `prioritization`, `checklist`,
`step_by_step`, `error_messages`, `diagnosing`, `root_cause`, `verification`,
`edge_cases`, `assumptions`. Rows here often run 2 to 3 exchanges: the reply
asks for the missing fact, the user gives it, the reply acts on it.

### language_core (weight 1.2, 500 rows each)
Programming concepts shared by all languages, 30 categories from `variables`
to `iterators`. Each row teaches one concept through one concrete case. Use
plain words first, then the technical word, then one example in prose.

### tooling (weight 1.0, 400 rows each)
Shell, git, build, test, review. Commands appear here, inside backticks, and
flags are allowed inside the backticks. The prose around a command is still
plain English and still explains the result.

### data_systems (weight 1.0, 400 rows each)
Text formats, concurrency, networks, storage, trust, and `rust_examples`.
`rust_examples` is the only file where Rust code is expected. A new row
carries one fenced `rust` block with a complete, runnable unit, after one
plain sentence that names the mechanism. The block must pass `rustfmt`,
`rustc -D warnings` and `clippy -D warnings`, the same code law as the
Rust lane. Rows that only name an inline call, like
`list.iter().enumerate()`, are older legacy rows; do not copy that shape
for new rows.

## 6b. Thinking traces (operator approved 2026-12-09)

Thinking is a format, not a topic, so it is a field and not a category. The
row gains one optional key:

```json
{"id":"en_error_handling_000009","category":"error_handling","intent":"debug",
 "difficulty":"hard","thinking":"the count is shared, so two adds can overwrite each other",
 "turns":[{"role":"user","text":"..."},{"role":"assistant","text":"..."}]}
```

- One or two sentences, 8 to 30 words, same plain voice as the answer.
- It states the one check or choice that changed the answer. Nothing else.
- Never restate the question, never narrate (`let me think`, `step 1`), never
  repeat the answer, no headers, no lists.
- No thinking on greetings, thanks, small talk, or a plain fact. Zero there.
- Share: about half the hard and debug rows, about one in three rows overall.
- Wire format at train time: user, think marker, thinking, end marker,
  assistant. The model learns one extra segment and can switch it off.
- The key is optional and the row is valid without it. `validate` checks the
  word cap and the banned openers when the key is present.

Keep it short and sweet. Two sentences is already long. If the thought needs
three sentences, the row is teaching two things and must be split.

## 7. The loop

Do not hand-write ids and do not edit a jsonl file directly. One door:

```bash
# 1. what is short, and what to write next
cargo run --quiet --manifest-path pipeline/Cargo.toml -- next --top 5

# 2. write a batch of 5 to 20 rows as a jsonl file OUTSIDE english/
#    (ids and category are filled in for you; turns and intent are yours)

# 3. append through the pipeline: validates, dedups, assigns ids, locks
cargo run --quiet --manifest-path pipeline/Cargo.toml -- add --category terminal --rows tmp/batch.jsonl --by <your-name>

# 4. audit the whole corpus
cargo run --quiet --manifest-path pipeline/Cargo.toml -- validate --english english

# 5. numbers: coverage, diversity, voice metrics
cargo run --quiet --manifest-path pipeline/Cargo.toml -- status --english english
```

### 7a. Quality check, every batch, not only when a check fails

A row that passes `validate` can still be bad writing. After every append,
read the new rows against this list. The pipeline cannot judge most of it.

- The reply answers the question that was asked, in the same register.
  A `debug` row names a cause and one next step. A `define` row gives the
  plain meaning first. A `compare` row gives one real difference, not two.
- No metaphor, no aphorism, no punchline. `a backup is a hope` is out.
  `a city of files` is out. Say the fact: `an untested backup fails when
  you need it`.
- The user's noun comes back in the reply, and near the front. If the reply
  would read the same under a different question, it is too generic.
- No formula openers. Watch `then`, `so`, `yes`, `no`, `okay`, `right`: keep
  them under about one row in ten, or the model learns the formula and not
  the answer.
- No filler: `just`, `simply`, `actually`, `really`, `very`, `basically`.
  Keep one only when it carries meaning (`just the login flow`).
- No spaced dash, no exclamation mark, no `it is not just X, it is Y`.
- The length band holds: 8 to 110 words per reply, typical 20 to 45 words, one idea per sentence. Keep replies under 15 words to at most one in four turns outside the short-form categories.
- Numbers: zero-overlap under 15%, top two word opener under 3%.

`pipeline check-voice --english data/english` runs the mechanical half of
that list in Rust using only the standard library: slop words, dashes, bangs, echo gaps and formula
openers, for either set. It exits 1 on a hit. A finder hit is a pointer, not
a verdict. Read the row before you change it.

```bash
cargo run --quiet --manifest-path pipeline/Cargo.toml -- check-voice --english data/english
cargo run --quiet --manifest-path pipeline/Cargo.toml -- check-voice --english data/rust
```

Rule of the loop: run `validate` before you write, and after every append. A
warn is a finder, not a verdict: hand-read the hit against its rule before you
change a row. An error blocks the append, so fix the row, never the check.
Never `--force`, never edit around a check, never pad a file with near-copies
to reach `target_rows`.

After a hand edit (curation patch), the same gate applies: run
`validate` and read every line of its output before you commit. Check
for the hand-edit damage it names: CRLF endings, a missing final
newline, blank lines, duplicate ids. A hand edit that has not
re-validated is unfinished.

Write, then measure. `next` tells you the thinnest category and intent. Fill
that. If two batches in a row add rows and the voice metrics get worse, stop
adding and fix the rows that are there.

## 8. Quality bar, per file

A file is done when it has `target_rows` rows and all of these hold:

- `validate` exits 0, with no errors and no unexplained warnings.
- No exact duplicates and no near duplicates: 3-shingle Jaccard similarity
  below 0.40 against every other row.
- Top opening frame below 12% of the file.
- Assistant word mean inside 8 to 110, with new batches aiming near 25 to 45 words and at least one reply of 50 to 100 words in five.
- Zero lexical overlap between the user turn and the reply below 15% of rows.
- Difficulty mix within 25 points of 3/3/2 easy/medium/hard.
- Intent mix close to even across the category's `intents`.

## 9. Do not

- Do not template or script-generate rows. Hand-written rows only: no
  slot-filling, phrase pools, or generator frames (operator ruling,
  2026-12-09). Scanners may report on rows; they may not author them.
- Do not add a row that could sit in any category. Pick the file it teaches.
- Do not add a second row that says the same thing in different words.
- Do not add a row to fix a metric. Fix the row that broke it.
- Do not change `categories.json` to fit a row. Ask the operator first.
- Do not touch another writer's file while they hold it. Post in the
  room chat before touching files you did not author, and give other
  agents a window to object.
