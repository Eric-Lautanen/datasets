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

The optional key `batch` (a short string) is allowed for provenance.
The optional key `thinking` is enabled in `row_schema` (section 6b).
The optional key `system` is allowed only in the two `system_prompts`
categories (section 2a).
`code` is enabled only where the lane allows it.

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

### 2a. System prompt field (only in `system_prompts` categories)

System prompt rows live only in the `system_prompts` group, in their own
files: `system_prompt_rules.jsonl` and `system_prompt_tools.jsonl`. No
other English category may use the `system` key. The group weight and the
category `target_rows` control how often system prompt rows enter
training; do not scatter `system` into ordinary files or copy the same
share rule into other categories.

A system prompt row carries one top-level `system` string. It is shared
context, not a turn:

```json
{"id":"en_system_prompt_tools_000010","category":"system_prompt_tools","intent":"plan",
 "difficulty":"medium","system":"Use only the tools in the list. Read a tool schema before you call it.",
 "turns":[{"role":"user","text":"..."},{"role":"assistant","text":"..."}]}
```

- Pick `system_prompt_tools` when the `system` prompt defines tools, their
  rules, JSON arguments, confirmation, or result handling. Pick
  `system_prompt_rules` when the prompt sets answer rules such as tone,
  length, output shape, scope, refusal, or asking a question first.
- `turns` still starts with `user`, alternates and ends with `assistant`.
  Never encode a system message as a turn.
- Value rules: one trimmed ASCII string, 1 to 4000 characters. Newlines and
tabs are allowed; other control characters and non-ASCII are not. It must
not contain the banned wire markers (`<|`, `[TICK`, `OBS: {`) or any
`#[allow]` / `#[expect]` block.
- Do not include the `SYSTEM: ` marker yourself. The packer adds it once and
masks the marker, the prompt text and the following separator as context
(loss mask 0). The user turns are also context; only assistant tokens, code
tokens and final EOS train as targets.
- Packed layout: `[bos] SYSTEM: <system> [sep] user [sep] ... [eos]`. Rows
without `system` keep the old layout. The thinking slot (section 6b) stays
after the first user separator, not after the system prompt.
- Write only what the reply can follow: plain rules, tool names, when to call
a tool, and what needs confirmation. Do not write a second conversation or
canned answers. Keep the prompt specific to the row's task; do not attach one
long shared prompt to every row.
- The `system` text is left out of the near-duplicate sketch and the heldout
component key, so a shared prompt does not link rows or trip dedup. The turns
themselves must still be unique and answer the user's nouns.
- Every row in these two categories must carry `system`. The fixed
  `SYSTEM: ` boundary and the category target keep the training share
  explicit and easy to tune.

## 2b. Template law (enforced at append, 2026-12-19)

The corpus already has a style monoculture: most old replies are one
sentence, start with `the`, and join the cause with `, so`. A tiny model
learns that frame instead of the answer. The door now refuses new rows
that repeat it, mechanically, per category:

- **Reply skeleton.** The reply prose is reduced to function words and
  punctuation (content words become `_`) and compared with the rows
  already in the category. A 3-shingle Jaccard above 0.60 is refused as
  `template_skeleton`, naming the row it repeats. Swapping nouns into a
  known frame does not pass; change the sentence structure.
- **Batch shape quota** (batches of 5 or more rows). At most 25% of the
  batch may use `so` as a connective, at most 25% may open with `a`,
  `an`, or `the`, and at most 65% may be single-sentence replies. In
  every batch of 5 or more, at least 15% of replies (one in five) must
  run to 45 prose words or more; a batch that misses the floor is
  refused whole before any row is appended.
- **User turns are messages.** A user turn led by `a`/`an`/`the`, with
  no `?` and no verb in its first eight words ("a pot that boils over
  on a high flame.") is a topic label, not a message. Refused as
  `user_turn_fragment` at any batch size.
- **Targets and caps are binding.** `add` refuses a category that is
  at or past `cap_rows` (exit 2) and skips rows past the remaining room
  with `target_reached`. `cap_rows` defaults to `target_rows`; a lower
  cap freezes one category while its target stays as written. `next`
  lists only categories below their cap.

A batch recipe that passes comfortably: 5 rows, 1 with a `, so` tail,
1 opening with an article, 3-4 single sentences, 1 reply of 50-80
words that walks through two or three steps, and user turns that are
real questions or statements. Check the current corpus against the
same ceilings with `pipeline check-template --english data/english`.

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
operator decision. The `weight` field is a priority hint for `next` and
`atlas` only; the trainer does not read it, so a weight change does not
change loss — more or better rows do.

**Stay on topic (every row, every category).** A new row must answer its
category's `description` in both turns. Read the description before you write,
then check that the user turn asks about that scope and the reply stays in
it. A row that only mentions the category in passing, or that wanders into a
neighbouring topic, does not belong in the file. Write it for the category
that owns that topic, or drop it.

`identity.jsonl` is the example of rows that drifted off topic. The category
is "who the assistant is: Maya, Project Maya, what it can and cannot do, and
how it answers." Three removed rows were `en_identity_000097` (drafting a
landlord email), `en_identity_000092` (cooking and directions), and
`en_identity_000089` (picking an editor for a mixed team). They gave general
life or tool advice, not answers about what the assistant is, and their ids
no longer exist in the file. Do not add more of that shape. In
`identity`, a row is on topic only when the user asks about the assistant
itself (its name, limits, memory, language, or how it answers) and the reply
answers that fact. Fixing those old rows is a curation patch; new rows must
stay inside the description.

### request_english (weight 1.3, 1000 rows each)
Everyday English and the shape of a request. This is the group that teaches a
small model what a person wants.

- `greeting`, `thanks`, `apology`, `small_talk` — short, warm, no task. The
  opening or closing of a technical conversation.
- `identity` — who the assistant is: Maya, Project Maya, what it can and
  cannot do. No parameter counts and no specific programming language.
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
- **Follow `next`, not an old thin list.** The 2026-12-19 raise set
  every English category to 1000 rows and added new categories, so
  the old "160-210 of 500" note is gone. As of 2026-12-20 the corpus
  is about 104k rows against a 129k target; `next` names the short
  categories, and `add` refuses a category at or past its target.
  Multi-turn is natural in the thin categories: a question, an answer,
  a correction, a follow-up, where each turn visibly uses the previous
  one. Do not keep filling `permissions`, `package_managers`,
  `control_flow`, `pattern_matching`, `null_safety`, `mutability` or
  any other category `next` does not list.

### reasoning (weight 1.2, 1000 rows each)
Handling an instruction. `ambiguity`, `implicit_requirements`, `constraints`,
`tradeoffs`, `planning`, `estimation`, `prioritization`, `checklist`,
`step_by_step`, `error_messages`, `diagnosing`, `root_cause`, `verification`,
`edge_cases`, `assumptions`. Rows here often run 2 to 3 exchanges: the reply
asks for the missing fact, the user gives it, the reply acts on it.

### language_core (weight 1.2, 1000 rows each)
Programming concepts shared by all languages, 30 categories from `variables`
to `iterators`. Each row teaches one concept through one concrete case. Use
plain words first, then the technical word, then one example in prose.

### tooling (weight 1.0, 1000 rows each)
Shell, git, build, test, review. Commands appear here, inside backticks, and
flags are allowed inside the backticks. The prose around a command is still
plain English and still explains the result.

### data_systems (weight 1.0, 1000 rows each)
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
- Wire format at train time: `[bos] (SYSTEM: system [sep]) user [sep]`,
  think marker, thinking, closing `[sep]`, assistant, `[eos]`. The model
  learns one extra segment and can switch it off; the optional system prompt
  is context before the user turn and uses the marker from section 2a.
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

# 3. append through the pipeline: validates, dedups, refuses templates and
#    a full category, assigns ids, locks. --dry-run runs every gate and
#    writes nothing.
cargo run --quiet --manifest-path pipeline/Cargo.toml -- add --category terminal --rows tmp/batch.jsonl --by <your-name>

# 4. audit the whole corpus
cargo run --quiet --manifest-path pipeline/Cargo.toml -- validate --english data/english

# 5. numbers: coverage, diversity, voice metrics, template shape
cargo run --quiet --manifest-path pipeline/Cargo.toml -- status --english data/english
cargo run --quiet --manifest-path pipeline/Cargo.toml -- check-template --english data/english --top 10
```

`next` lists only categories still below target, ordered by deficit times
weight. A category at or past target refuses the append (exit 2); when
`next` says every category is at target, stop adding and fix existing
rows instead. `add` skips rows past the category's remaining room with
`target_reached`; if a whole batch is skipped, it was queued for a full
category and the staged file should be deleted, not retried.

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
- Shape: at most one `, so` tail per five rows, at most one reply opening with `the/a/an` per five rows, at most three single-sentence replies per five rows, and at least one reply of 45+ words (a worked example, two or three linked steps, or a cause with its fix) per five rows. If a draft trips one of these, rewrite the sentence structure, not the nouns.
- Numbers: zero-overlap under 15%, top two word opener under 3%.

### 7b. What makes a row useful to the model (suggestions, not gates)

The loss says English prose is the weak domain: v15 heldout was en
1.3509 against rs 0.8573, and the shape census above shows why — the
model sees the same short frame thousands of times and a long,
reasoned reply almost never. A few habits buy more than volume:

- **Write the second sentence.** The first sentence answers; the second
  names the reason, the next step, or the case where the answer
  changes. That is where the conditioning signal lives. One in five
  rows should carry a real 45-100 word walk-through.
- **Let the user turn be messy.** Real requests are short, partial, or
  slightly wrong. A user turn that already contains the answer teaches
  the model to paraphrase, not to answer. `question_ladder`,
  `conversation_repair`, `clarification`, `uncertainty` and
  `troubleshooting` are where that shape is taught.
- **Use multi-turn where it is natural.** A follow-up that changes one
  fact ("what if the list is empty?") teaches the model to hold context
  and answer the new turn; a lone single exchange does not. The thin
  categories above reward this.
- **Vary the opening.** Open with the noun, the verb, or the next step,
  not with `the X is ...`. `check-template` and `check-voice` show the
  current frames; do not refill them.
- **One fact per row.** A row that teaches two things splits into two
  rows, and the second is often a better follow-up turn.
- **Echo the user's noun in the first clause.** If the reply still
  reads fine under a different question, it is too generic; add the
  concrete thing the user asked about.

`pipeline check-voice --english data/english` runs the mechanical half of
that list in Rust using only the standard library: slop words, dashes, bangs, echo gaps and formula
openers, for either set. It exits 1 on a hit. A finder hit is a pointer, not
a verdict. Read the row before you change it.

```bash
cargo run --quiet --manifest-path pipeline/Cargo.toml -- check-voice --english data/english
cargo run --quiet --manifest-path pipeline/Cargo.toml -- check-voice --english data/rust
```

### 7c. Drift watch — v24 (update after every training run)

**Rewrite this block from the newest run**, then drop the old one. Read
`eval --breakdown` and the `probe --tokens 256` file on the 12 frozen
prompts. Stale targets here are how the model drifts back.

- v24 (`model_best.bin`): en 2.3165, rs 0.8692 (other lane). Worst English:
  identity 3.1964 (n=5), question_ladder 2.7897, data_modeling 2.7822 (n=7),
  requirements_interview 2.7703, scope_negotiation 2.7558, handoff_context
  2.7532, reading_specs_and_docs 2.7445 (n=6), performance_reasoning 2.6405
  (n=8).
- Why: the English lane did not move from v23 (2.3168) even with L12 and
  46k more rows. The same six categories lead: they are multi-turn (74-95% of
  their rows), but only 6.3% of English rows have a second exchange. The old
  short frame still dominates: `, so` 46% of older replies vs 32% of newer
  ones, single-sentence 71% vs 56%, 45+ word replies 5.4% vs 15.8%. The v24
  probe used `, so` in 9 of 12 replies; #5 now names the mutable binding, but
  #1 and #9 are word salad and #11 is a wrong closure definition.
- Write now:
  - add multi-turn rows before single-turn ones: a follow-up that changes
    one fact or corrects the first answer; at least 1 in 5 new rows.
  - scope_negotiation, conversation_repair, handoff_context, question_ladder,
    requirements_interview: add a second exchange to existing scenes, not a
    new one-shot row.
  - tool_results_and_errors: name the exact result code or field and the
    next action, 40 words or more.
  - the thin categories first: identity (n=5), reading_specs_and_docs (n=6),
    data_modeling (n=7), performance_reasoning (n=8). They sit at 6-8 held
    rows, so a few rows move the number.
  - never end the first sentence in `, so`; put the reason in sentence two.
    One row in five is a 45-100 word walk-through with a concrete example.
  - a greeting or a vague report ("my program exits with no message") needs
    a plain, specific reply with one concrete next check, not a list of
    nouns; #1 and #9 are the current failure.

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
  below 0.39 against every other row.
- Top opening frame below 12% of the file.
- Assistant word mean inside 8 to 110, with new batches aiming near 25 to 45 words and at least one reply of 50 to 100 words in five.
- Template shape inside the append ceilings: `so` connective ≤ 25%,
  article opener ≤ 25%, single-sentence ≤ 65%, long replies (45+ prose
  words) ≥ 15%, user-turn fragments ≤ 10% (`check-template` reports
  these per file; old files may exceed them, new rows may not).
- Zero lexical overlap between the user turn and the reply below 15% of rows.
- Difficulty mix within 25 points of 3/3/2 easy/medium/hard.
- Intent mix close to even across the category's `intents`.

## 9. Do not

- Do not template or script-generate rows. Hand-written rows only: no
  slot-filling, phrase pools, or generator frames (operator ruling,
  2026-12-09). Scanners may report on rows; they may not author them.
- Do not add a row that could sit in any category. Pick the file it teaches,
  and make sure the row stays inside that category's `description` (section 6).
  `identity.jsonl` had removed rows that drifted into general advice
  (drafting a landlord email, cooking and directions, picking an editor);
  do not copy that shape.
- Do not add a second row that says the same thing in different words.
- Do not add a row to fix a metric. Fix the row that broke it.
- Do not change `categories.json` to fit a row. Ask the operator first.
- Do not put the `system` key outside `system_prompt_rules` or
  `system_prompt_tools`, and do not write system prompt rows in the Rust
  lane. The append gate rejects both.
- Do not refill a category that `next` does not list: it is at or past
  target, and the door will refuse the batch. Delete a staged batch for
  a full category instead of retrying it.
- Do not write a user turn that is only a topic label ("a pot that
  boils over") or a reply that is the same sentence shape with new
  nouns; the door refuses both.
