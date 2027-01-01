# models — tiny language model using only the Rust standard library

A functioning tiny language model trained from scratch with the Rust
standard library only:
tokenizer → prepare → gated-DeltaNet trainer → checkpoint → generation.
No dependencies anywhere (the gated-DeltaNet conventions follow DBllm's
shipped engine in `train/src/deltanet.rs`, reimplemented here against
this project's datasets).

## Quickstart

```bash
# 1. pack the datasets (pipeline-validated corpora)
cargo run --release --manifest-path models/Cargo.toml -- prepare \
  --data data/english,data/rust --out models/runs/v1   # --vocab auto by default

# 2. train (shape defaults come from prepare's Chinchilla-ish suggestion)
cargo run --release --manifest-path models/Cargo.toml -- train \
  --data models/runs/v1 --out models/runs/v1/model --epochs 16

# 3. generate + evaluate
cargo run --release --manifest-path models/Cargo.toml -- gen \
  --ckpt models/runs/v1/model_best.bin --prompt "hello, how are you today?"
cargo run --release --manifest-path models/Cargo.toml -- eval \
  --ckpt models/runs/v1/model_best.bin --data models/runs/v1
cargo run --release --manifest-path models/Cargo.toml -- info \
  --ckpt models/runs/v1/model_best.bin

# freeze the current heldout ids, then run the frozen code suite
cargo run --release --manifest-path models/Cargo.toml -- freeze-held \
  --data data/english,data/rust --out models/frozen_held_ids_v1.txt
cargo run --release --manifest-path models/Cargo.toml -- code-eval \
  --suite models/eval_suite_v1.json --ckpt-dir models/runs \
  --out models/eval_baseline_v1.tsv
```

The frozen code suite (`models/eval_suite_v1.json`, version `v1`) has 24
short prompts across hello world, sum, max, reverse, even/odd and char
count, with plain, casing, typo and phrasing variants. `code-eval` uses
greedy decoding at the suite's fixed 256-token cap, extracts each reply's
Rust fence, screens it (no files, network, processes, FFI or unsafe),
compiles it with `rustc`, and runs it with a timeout in a fresh temporary
directory before checking stdout against the expected answer. It reports
per category: prompts, compiled, correct, empty, stopped at cap, and
repetition loops. `suite_version` and `checkpoint` are in every table row.
The frozen suite and held ids are never used for training or checkpoint
selection; `pipeline overlap` gate rejects new rows that duplicate or
nearly duplicate them. A worker panic in `heldout_losses` is now a hard
error instead of silently zeroing a chunk.

House gate before any change to `src/`:

```bash
cargo fmt --manifest-path models/Cargo.toml -- --check
cargo clippy --manifest-path models/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path models/Cargo.toml
```

### A/B instrumentation

`model train` accepts `--held-fracs F[,F...]` (fractions of each epoch, in
`(0,1]`; a full heldout macro is printed as `held_point ...` at each one) and
`--max-steps N` (caps optimizer steps for fractional runs). Every `train` run
prints a `run_stats wall_s ... tokens_per_sec ...` line. Together these let a
single epoch yield a five-point heldout trajectory and a throughput number
for the architecture A/B (`ARCHITECTURE_AB.md` §6.1) without changing default
training behaviour — omitting `--held-fracs` keeps the old one-point-per-epoch
output. Every `train` run also tees its stdout to `<out>.log` by default
(`--log FILE` overrides the path), so epoch, throughput and checkpoint lines
remain readable after the process exits even when stdout was not redirected.
Trainer logs also record lifecycle events: a `trainer start` line with PID,
executable, working directory, arguments and `USERNAME`/`SESSIONNAME`/
`WT_SESSION`/`TERM_PROGRAM`; a `heartbeat trainer` line every 60 seconds
with full run stats (`epoch/epochs`, `step/total_steps`, cursor, current
`epoch_loss`, live `last_batch_loss` (latest step) and `interval_loss`
(token-weighted average since the previous heartbeat), last completed
`last_train_loss`/`last_heldout_macro`/`last_heldout_tok`/`last_lr`,
`best_held`, current `lr`, `epoch_tokens`,
`epoch_seq_tokens`, `run_seq_tokens`, `run_target_tokens`,
`tokens_per_sec`, `workers`, `bsz`, `seed`, `d`, `layers`, `vocab`, `params`
and `state_age_s`); and timestamped `state saved` lines for each mid-epoch
and epoch-boundary save. Epoch numbers in logs and heartbeats are 1-based
and name the epoch in progress or next to run (`epoch 8/48`), not the
zero-based `next_epoch` field stored in the state. Panics append a `PANIC`
line to the log before the default hook prints them.

`--loops N` (default 1, range 1..=8) applies the layer block N times with
shared weights and an independent fast-weight state per pass. Parameters do
not change; compute and backwards accumulation scale with N. Looped checkpoints
use the TMDL2 header (one extra word for the loop count); TMDL1 checkpoints
still load as loops=1. This is the B9 architecture arm in `ARCHITECTURE_AB.md`.

`--conv-k N` (default 0 = off; 4 is the B1 arm) applies a fixed k-tap causal
average to the residual before each layer, with a per-layer token history.
The weights are fixed, so it adds no parameters; the backward reverses the
average after every layer. Checkpoints use TMDL3 (one extra word for the
conv width); older TMDL1/TMDL2 checkpoints still load with conv off. `--conv-k`
cannot be combined with `--loops > 1`.

### Resuming a run (automatic)

`train` always writes its full trainer state (`TRST2` binary: weights,
Adam moments and step counter, RNG position, step/epoch/schedule position,
best heldout, worker count, packed-dataset fingerprint and a mid-epoch
cursor) to `--state-file FILE`, default `<out>_state.bin`, atomically:
write a sibling `.tmp`, fsync it, then rename over the destination (brief
retry on Windows sharing violations). Every completed epoch is saved, and
with `--state-every N` (default 1000 optimizer steps, 0 disables) or
`--state-sec F` (default 300 seconds, 0 disables), whichever comes first,
the state is also saved mid-epoch, so a crash loses at most one interval
instead of a whole epoch (the time interval matters for large batches
where one step takes seconds).

A plain `model train --data DIR --out PREFIX ...` invocation is already
auto-resuming: if the state file exists it loads it and continues on the
same schedule (the run log is appended, the epoch loop resumes at the
saved epoch and batch cursor, and the restored optimizer, RNG and LR
schedule make a stop-and-resume run match an uninterrupted one byte for
byte on the final and best checkpoints at the same worker count).
`--fresh` starts a new run instead and moves any existing state aside to
`<state>.bak` (never deletes it). `--resume FILE` remains explicit and
writes back to `FILE` unless `--state-file` is also given. `--stop-epoch
N` stops cleanly after epoch N with the state saved, so a resume can be
tested on a short run. `--resume` cannot be combined with `--init` or
`--fresh`. On resume the state file is the authority for the protocol:
shape, vocabulary, packed-data fingerprint, batching, worker count,
epochs, step budget, schedule and seed come from the state; an explicit
flag that disagrees refuses to start. A completed state (all epochs or
steps done) finalizes `_final.bin` and exits 0 instead of failing, which
closes the crash window between the last state save and the final
checkpoint write. The state load rejects corrupt schedules, trailing
bytes, non-finite parameter/optimizer/accumulator/RNG floats, a state
saved for different packed data, and a mid-epoch cursor on a completed
epoch or exhausted step budget; `--fresh` is the explicit way out. A
resume also warns when the run log reports epochs far ahead of the state,
which catches a run started before state saving existed. `TRST1` states
still load (worker count and data tag unknown, epoch-boundary only) and
are written back as `TRST2`. `--best-held` on resume must match the
state.

`--auto-resume` turns on a supervisor: it launches the trainer as a child
process, holds an exclusive lock on `<out>.supervise.lock` (the trainer
also holds `<out>.lock`; the OS releases both on process death), and if
the child exits non-zero restarts it with exponential backoff
(`--retry-delay-sec`, default 2, capped at 60s) up to `--retry-limit`
consecutive failures without state progress (default 5). State progress
resets the failure counter. Exit code 2 (bad flags or config) is never
retried, exit code 3 means another supervisor holds `<out>.supervise.lock`,
and an unreadable state stops the supervisor instead of silently starting
over from scratch. Supervisor decisions are appended to
`<out>.supervise.log` and synced to disk per line: a `supervisor start`
line records PID, executable, working directory, arguments and the same
user/session variables; `trainer started` records the child PID; `trainer
exited` records PID, decimal exit code, `0x` hex exit code (for example
`0xC000013A` for a console interrupt or `0xC0000005` for an access
violation) and elapsed seconds; and a `heartbeat supervisor` line every 30
seconds records both PIDs, supervisor uptime, the age of the last state save,
and the same full run stats read from the latest state and run log. If only the child dies, the supervisor logs the exit code and
restarts it; if the supervisor itself is killed, the last heartbeat bounds
the disappearance time to one heartbeat interval (30 seconds), and the
next `supervisor start` line shows the new launch context. A trainer
launched by the supervisor checks `<out>.supervise.lock` about once per
second; when the lock disappears it saves the current mid-epoch state
(when `--held-fracs` is not in use), logs that the supervisor lock is free,
and exits 1 so the watcher can relaunch the supervisor from that saved
state without a trainer-lock conflict. Panics in either process append a
`PANIC` line to their log. A run killed with the whole
process tree (for example when its launching terminal or job object closes)
cannot log its own death; the heartbeat stop time bounds it. To keep a run
alive across a reboot or terminal close, register the supervisor as a logon
task, for example with absolute paths:
`schtasks /Create /TN "Maya v25 train" /SC ONLOGON /TR "\"C:\github\Datasets\models\target\release\model.exe\" train --data C:\github\Datasets\models\runs\v25 --out C:\github\Datasets\models\runs\v25\model --workers 14 --epochs 48 --bsz 64 --auto-resume"`.

`model watch` is a second process outside the supervisor tree. It watches
an existing run's saved state and launches the supervisor with
`--auto-resume` and the same training flags when the supervisor is gone
and the run is not complete. A run is complete only when the state is
terminal (`next_epoch >= epochs` or `step_no >= total_steps`) and
`<out>_final.bin` exists; a terminal state whose final checkpoint is
missing still launches the supervisor once so the trainer can finalize
`_final.bin` (the same crash window handled on resume). It holds
`<out>.watch.lock` while running, refuses `--fresh` and a missing state
file, and logs to `<out>.watch.log`: `watcher start`, each `launching
supervisor` and `supervisor started/exited` line with PIDs, decimal and hex
exit code and elapsed time, a 30-second heartbeat with state-save age and
the same full run stats, and restart decisions. `--watch-sec F` sets the poll and restart delay (default
10s, minimum 0.1s), and `--watch-retry-limit N` stops the watcher after N
failed supervisor runs without state progress (default 5; progress resets
the counter). It exits when the run is complete, when the supervisor exits
0 early with a non-terminal state (for example `--stop-epoch`), or when the
supervisor rejects its configuration (exit 2). Exit 3 (another supervisor
holds the lock) is monitored like an already-running supervisor. To survive
terminal close and reboot, register the watcher as a logon task instead of
running it in a terminal, for example with absolute paths:
`schtasks /Create /TN "Maya v25 watcher" /SC ONLOGON /TR "\"C:\github\Datasets\models\target\release\model.exe\" watch --data C:\github\Datasets\models\runs\v25 --out C:\github\Datasets\models\runs\v25\model --workers 14 --watch-sec 10"`.
Plain `schtasks /Create` does not set restart-on-failure; to cover loss of
the watcher process itself, register both tasks with PowerShell settings
such as `RestartCount 999`, `RestartInterval` 1 minute and unlimited
`ExecutionTimeLimit`. The v25 tasks were made this way:

```powershell
$exe = 'C:\github\Datasets\models\target\release\model.exe'
$action = New-ScheduledTaskAction -Execute $exe -Argument 'train --data C:\github\Datasets\models\runs\v25 --out C:\github\Datasets\models\runs\v25\model --workers 14 --epochs 48 --bsz 64 --auto-resume' -WorkingDirectory 'C:\github\Datasets'
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName 'Maya v25 train' -TaskPath '\' -Action $action -Trigger $trigger -Settings $settings -Force
Start-ScheduledTask -TaskName 'Maya v25 train' -TaskPath '\'
```

Register `Maya v25 watcher` the same way with action `watch --data ...\v25
--out ...\v25\model --workers 14 --watch-sec 10`. To clone a finished run's
tasks, export the old task XML with `Export-ScheduledTask`, replace the run
name, and call `Register-ScheduledTask -TaskName ... -Xml ... -Force`.

Start order: start the train task first. It starts the supervisor and the
trainer, and the trainer writes `<out>_state.bin` at the first mid-epoch
save (default within 300 seconds, `--state-sec F`). The watcher refuses a
missing state file (it exits 2), so start it only after the state file
exists: `schtasks /Run /TN "Maya v25 watcher"`. On logon both tasks start;
the watcher logs `another supervisor holds the run lock; monitoring` when
the train task's supervisor is already up. Check the running set with:

```bash
powershell.exe -NoProfile -Command "Get-ScheduledTask -TaskName 'Maya v25 train','Maya v25 watcher' | Format-Table TaskName,State"
tasklist /FI "IMAGENAME eq model.exe"   # 3 processes: trainer, supervisor, watcher
tail -n 3 models/runs/v25/model.supervise.log models/runs/v25/model.watch.log
```

The watcher and supervisor cover both layers: trainer crashes are retried by
the supervisor; loss of the supervisor process tree is relaunched by the
watcher; loss of the watcher itself is covered only when the task has
restart-on-failure settings.

`--init` loads the shape from the checkpoint and refuses a `--d`,
`--layers`, `--loops`, `--conv-k` or `--ngram-rows` flag that disagrees
with it. A fresh run logs a warning when `train --epochs` differs from
the `prepare --epochs` that chose the vocab (the exposure floor assumes
it), and when the dynamic shape target is beyond the shape grid
(`model::dynamic_shape_with_ngram`).

`--ngram-rows N` (default 0 = off; 192 is the B7 arm) adds a hashed bigram
lookup table to the input embedding, indexed by FNV-1a over the previous two
token ids. Gradients scatter back into the table only, so the recurrent
backward is unchanged. 192 rows at d64 add 12,288 params (+1.97%), keeping
the arm within the ±2% param-match. Checkpoints use TMDL4; older headers load
with the table disabled.

## Architecture (v1)

- Decoder-only, tied input embedding/output head, RMSNorm residuals,
  final RMSNorm before the head.
- Per layer (single head, dense projections): q/k/v/o dense d×d,
  L2-normalized q/k, scalar sigmoid gates `beta` (write strength) and
  `alpha` (decay), fast-weight state S (d×d) updated by the delta rule
  against the decayed state. No short convolution, no attention.
- Dense silu FFN (d → 4d → d) per layer.
- Config is corpus-suggested (d48/L6 at ~33k train tokens → 216k
  params at vocab 1024); `--d`/`--layers` override. This is over the
  Chinchilla 20:1 line for the seed corpus on purpose for v1 smoke —
  as the corpus grows toward its 90k-row targets, retune shape from
  heldout, not from the suggestion table.
- Backward is hand-derived reverse-mode through the recurrence
  (gradient-checked numerically in `model::tests::gradient_check`).
  AdamW, global grad clip 1.0, warmup + cosine LR, checkpoint selected
  on heldout macro loss (`_best.bin`), always also `_final.bin`.

## Data packing (`prepare`)

- Sources: every `*.jsonl` in `--data` dirs (english + rust), parsed
  rows: `[bos] (SYSTEM: system [sep]) user [sep] (thinking [sep]) assistant [sep] … [eos]`.
  The optional `system` field is prefixed with the fixed `SYSTEM: ` text
  marker and its marker, prompt and separator are masked as context (0).
  A `code` field gets a context newline before its tokens. Loss mask is
  1 only on assistant tokens, code-field tokens, and the final eos;
  user/thinking/sep are context only.
- Tokenizer: closed vocabulary by atom frequency (word atoms plus all
  printable-ASCII singletons, so ASCII round-trips exactly). Leading
  spaces join the following word (`" world"` is one atom), `.` is its
  own atom, and `atomize` borrows `&str` slices. Vocabulary is built
  from train rows only, after split membership is decided, so
  heldout-only atoms never leak in. Saved in the packed dir and
  embedded in checkpoints. BPE is the upgrade path.
- Vocabulary size follows the corpus (`--vocab auto`, the default;
  `--vocab N` pins it). `vocab.rs` walks a ladder of sizes
  (512 … 16384) and keeps the largest rung that passes three measured
  gates: (1) exposure — an atom joins only when it appears at least
  `480 / epochs` times, so each row of the softmax sees ~480 updates;
  (2) elasticity — +1% vocab must buy at least 0.10% fewer tokens;
  (3) embedding share — the tied embedding may not exceed 25% of the
  dynamic-shape budget. On the current corpus (72.9k rows, 19.0M
  chars) it picks 2048 (predicted d64/L8, 526k params, 24.9%
  embedding) over the old fixed 1024 (d64/L10, 560k params, 11.7%):
  11.64M tokens at 1024 versus 10.41M at 2048, 10.7% shorter
  sequences. Above 2048 the embedding reaches 40% of the budget, so
  the gate stops there. `prepare --epochs N` (default 48) feeds the
  exposure floor; the plan prints as `vocab_plan=` in the meta, and the
  assumed count is stored as `vocab_epochs=` so `train` can warn on a
  mismatch.
- Split: content components (shared conversation fingerprint or shared
  assistant sketch, digits normalized). A component is heldout iff
  FNV-1a of its smallest fingerprint lands in the bottom 7% — a pure
  function of content, so additions never move an existing row (the
  DBllm seal). Packed form: `train.ids/.mask/.exids`, `held.*`,
  `meta.txt`. `ids` is binary `TMB1` (per row: u32 LE length + u16 LE
  token ids), `mask` is the same with u8 values; `exids` stays text.
  Each packed file splits into `.partNNN` siblings at 49 MiB so no
  artifact exceeds git's 50 MB file cap; a single-part file keeps the
  old name, and `load_packed` still reads older text-format dirs
  (space-separated decimals) unchanged.

## Generation

`gen` defaults to chat format matching packing: `[bos]` prompt `[sep]`
then sample until `[eos]` (greedy at `--temp 0`, or temperature with
`--top-k` sampling and a CTRL-style `--rep-penalty`, default 1.15).
`--raw` restores plain continuation. `--think` generates a thinking
segment up to the `[sep]` boundary, feeds `[sep]`, then the answer;
the current checkpoints were trained with thinking as masked context,
so think-mode output is mechanical until a thinking-as-target run
(`prepare --thinking-target`) trains it. `probe` runs a fixed
12-prompt suite (chat format, per-prompt seeds) and prints or writes
(`--out`) the full report with each prompt's `prompt_tokens` — the
granular generation bench for iteration. `scan-loops --data DIR[,DIR]`
reads jsonl lanes and reports rows with repeated word runs, 3-6 word
blocks, consecutive clauses, repeated lines, or repeated snake_case
identifier chunks such as `alpha_op_alpha_op`. It scans prose outside
code separately from fenced blocks, inline backtick code, and data-like
repeated tokens such as numbers, booleans, and single letters. The
default output lists prose summaries, samples, and row ids for review,
then gives code/test-data counts only; pass `--show-code` to add
code/test-data samples and rows. `code-eval` uses the same detector for
stuck replies. `eval --breakdown` shows per-category and per-domain macro
loss (`--split train` for the train side).

## Status / measured

- 2026-12-09 smoke (435 rows: 412 train / 23 held, 32,640 train
  tokens, vocab 1024, d48/L6/ffn192 = 216,252 params): 3 epochs →
  heldout macro loss 3.05 (random ≈ 6.93), greedy output still
  degenerate ("the the the…") as expected at 156 optimizer steps.
- V1 full (16 epochs, same snapshot): best heldout 2.7586 @ epoch
  11, final 2.81; probes still degenerate.
- V2 (610 rows: 580 train / 30 held, 55,158 train tokens, d32/L3 =
  ~61k params, 48-epoch cosine): best heldout **2.5711 @ epoch 13**,
  then overfits steadily to 3.32 by epoch 48 while train loss falls
  to 1.31. Best checkpoint is retained automatically. Probe bench
  (12 fixed prompts, chat-format generation, rep penalty 1.15):
  mechanically sound, still degenerate — outputs collapse into an
  "X is a value" frame across prompts, some answers empty. Heldout
  breakdown (`eval --breakdown`): english 2.60 (n=28), rust 2.22
  (n=2, too small to judge).
- Reading: the trainer and data path work; at ~600 rows the model is
  data-bound, exactly the DBllm run-13 diagnosis. Next levers in
  order: hand-written data volume, schedule length matched to the
  early-stop point (~16 epochs, not 48), thinking-as-target packing
  once thinking rows reach share, then packing/scratch speed.
- V3 (715-row hand-only snapshot: 680 train / 35 held, 72,830 train
  tokens, d48/L3 = 132,726 params, 20-epoch cosine): best heldout
  **2.5172 @ epoch 10**, final 2.69 (overfit after ~epoch 10 again).
  Heldout domains: english 2.57 (n=32), rust 1.90 (n=3). Probes are
  less loop-bound than v2 but still fragment salad with frame
  collapse. Pattern across v1-v3: heldout 2.76 → 2.57 → 2.52 as data
  grew 435 → 610 → 715 rows and shape shrank; the next gains are
  data volume and longer multi-turn/thinking rows (buffy's plan),
  then a ~35k-param shape at vocab 768 (v4 candidate).
- V4 (936 rows, d32/L2): best heldout 2.3315 on its own held set (not
  comparable across snapshots; heldout sets differed until v6 froze ids).
- V5 (1553 rows, vocab 4096, d16/L2): packing fix (no trailing SEP
  before EOS) took probe empties from 5/20 to 0/20.
- V6 (3015 rows, frozen held 209, thinking-as-target, dynamic d48/L1 =
  224,498 params): best heldout 2.5173 (en 2.61 n=176, rs 2.01 n=33);
  depth-1 shape was the flaw — dynamic grid now floors layers >= 3.
- V7 (4509 rows: 4300 train / 209 frozen held, 407,349 train tokens,
  vocab 4096, thinking-as-target, dynamic d64/L3 = 410,438 params,
  20-epoch cosine, 8 parallel workers): best heldout **2.2910 @ epoch
  7** (en 2.43 n=176, rs 1.55 n=33), then overfits to 2.6738 by epoch
  20. Probe20: empties 0/20, specials 0, real-word sentences with EOS
  endings, still topic-attractor prone. Lesson: ~7 epochs at this
  scale; next runs use fewer epochs (8-12) and --vocab 2048.
- V8 (6006 rows prepared: 5711 train / 295 held = frozen 209 + all 86
  editor scrape rows held out whole-repo, 668,364 train tokens, vocab
  4096, thinking-as-target, pinned d64/L3 = 410,438 params — same
  shape as v7 as a data-only control, 10-epoch cosine): best heldout
  **2.2492 @ epoch 8** (epoch 10: 2.2729, mild late overfit). On the
  exact v7 held set the recomputed macro is ≈2.103 (en 2.2381 n=176,
  rs-frozen ≈1.3814 n=33) vs v7's 2.2910 — data growth at fixed shape
  bought ~0.19. Editor repo held out whole: 2.6049 (n=86), vs rs
  train-adjacent rows ~1.38 — unseen-repo generalization is the weak
  spot, not catastrophic. Probe20: empties 0/20, specials 0; English
  prompts end EOS, code prompts run to the token cap mid-fence.
  Think-mode generation segments correctly (thinking line, then
  answer). Sizing read: 410K params on 668K unique tokens is ~1.6
  tokens/param (house rule 10:1 wants ~67K params at this corpus;
  the 262K embedding table at vocab 4096/d64 dominates), and the
  epoch-8 plateau says capacity is not the binding constraint —
  unique data is. V9 candidates: smaller vocab (2048) + d32/L3 with
  per-char loss reported for comparability, epochs ~8, held file =
  frozen 209 + editor (superset discipline kept).
- 2026-12-10 trainer speed fix: batches were split one sequence per
  worker over a very skewed length distribution (median 105, p99 577
  tokens), so a step waited for its longest member and roughly half the
  workers idled. `train` now sorts the shuffled order by sequence length
  inside modest blocks, then shuffles the resulting batches globally:
  batches are length-homogeneous, step order stays random, and step
  count, batch size, gradient scaling, merge order and LR schedule are
  unchanged. On a 1/8 corpus sample at d64/L4 with 8 workers this
  measured 133.8s -> 69-78s per epoch (1.7-1.9x); the serial optimizer
  path was ruled out as a lever first.
- 2026-12-10 compute patch (from `models/patch.zip`, gated and measured
  before landing): 16 independent accumulators in `dot` and `matvec_t`,
  zip-based `matvec`/`outer_accum`, fused forward state update with the
  delta error cached for backward, a fused two-pass backward recurrence,
  a thread-local pool that reuses the per-sequence caches, and one `exp`
  per vocab entry in the head backward. Fused loops change float
  summation order only: `gradient_check` and all 9 tests pass, and a
  4108-example epoch printed the identical train/heldout loss to four
  decimals. On the same sample at d64/L4 with 8 workers the epoch went
  77.6s -> 52.7s (1.47x); `-C target-cpu=native` added ~15% (45.8s),
  so the release binary for this machine is built natively (not
  portable, and it is a gitignored artifact). The house gate is green:
  fmt, clippy `--all-targets -- -D warnings`, tests, no allow blocks.
- 2026-12-19 trainer speed + correctness patch (from the training-code
  audit): `models/.cargo/config.toml` builds with `-C target-cpu=native`.
  The layer pass is layer-major: norms, q/k/v/o projections and the FFN
  run batched over the whole sequence through tiled `matmul_into`,
  `matmul_t_into` and `outer_accum_batch` (column blocks of W stay in
  L1); the delta-rule recurrence is the only sequential part.
  Fast-weight state is checkpointed every 16 tokens, and each backward
  chunk rebuilds its `S_prev` by replaying the forward update from the
  checkpoint (16x less cache memory than per-token states). One pooled
  `SeqWork` per worker thread holds every per-sequence buffer (residual
  stream, backward grads, layer caches, states, chunk replay, head
  row/dlog), so a sequence does no per-token or per-sequence allocation.
  The parallel path uses a persistent worker pool with reused gradient
  buffers, `heldout_macro` and `print_breakdown` run across threads, the
  tied head processes target tokens in blocks of 16 (the embedding table
  is read and its gradient updated once per block, not once per token),
  `rms_hat_into`/`sum_sq` use the vector `dot`, and the Adam update is a
  zip loop. One process-wide `SeqWork` pool lets eval/probe threads reuse
  the training workers' grown workspaces, so an epoch eval does not
  allocate a second full working set. Fixed: `ngram` gradients now reach
  `Adam::step`, `grad_norm`, `add_grads` and `scale_grads`; the `n == 0`
  early exit returns its pooled work. House gate green (fmt, clippy
  `--all-targets -- -D warnings`, 21 tests, including a >16-token
  checkpoint-backward gradient check and an ngram optimizer test).
  Measured on the v20 data (20 steps from `model_best.bin`, small held
  subset; the 10-step train loss stayed 1.0798 and serial vs 8-worker
  losses matched): bsz 8 with 8 workers runs 6,286 seq tokens/s (20
  steps in 4.10s, vs 3,998 tokens/s before this patch); bsz 16 gives
  6,498 (workers 8), 6,408 (12) and 6,452 (14), so 8 workers stays the
  default. On the v21 shape (d96 L8) 15 steps run at 5,520 vs 5,334
  seq tokens/s with the blocked head, with identical train and heldout
  loss. The batched matmul helpers also process tokens in 16-token tiles
  so each 32-column weight block is reused before eviction (bit-identical
  loss; throughput stayed within run-to-run noise on the v21 shape).
- 2026-12-19 training-protocol + data patch (from the Gemini review of
  prepare/tokenizer/vocab/main): batch gradients are token-weighted
  (`inv_n = 1 / batch_target_tokens`, serial and workers) so a 3-token
  reply no longer gets ~30x the gradient per token of a 90-token code
  reply. Heldout logs both `heldout_macro` (example-weighted, still
  selects `_best.bin`) and `heldout_tok` (token-weighted, comparable
  with train loss) in the epoch line, `held_point` probes and `eval`.
  Vocab is built from train rows only after the split is decided;
  atomizer joins leading spaces to words and splits `.` out; the code
  field gets a context newline before it; `dynamic_shape` prefers the
  deepest shape within 10% of the target (d96 L8 over d128 L4, with
  the old min-diff fallback when nothing is near); `rep_penalty` also
  exempts Rust keywords and common prelude names (`let`, `mut`, `fn`,
  `self`, `ok`, `err`, `some`, `none`, `std`, ...); packed ids/masks
  are binary `TMB1` (u16 ids, u8 masks, ~3x smaller than ASCII); and
  heap churn is trimmed (`atomize` returns `Vec<&str>`, train texts
  borrowed, one fingerprint sketch per row, `HashSet` in vocab build).
  House gate green (fmt, clippy `--all-targets -- -D warnings`, 24
  tests). Old v20 text-format packed dir still loads and evals
  (heldout_macro 1.4406, heldout_tok 1.2198). Fresh full-corpus
  prepare: 153,069 rows (142,475 train / 10,594 held), 16.90M train
  tokens, vocab 3072 auto, predicted d64 L12 = 789,592 params; packed
  ids+mask now 50 MB total in single files (was ~102 MB in parts).
- 2026-12-19 hot-loop patch (Gemini read of model.rs): `TILE_T` 16 → 8
  so the 8x32 y tile fits in registers beside wrow and the xi
  broadcast (16 rows needed 32 zmm registers and spilled y to L1 on
  every i step), `head_emb_grad_block` `IB` 64 → 32 (16 KB at d=128),
  Adam bias-correction divisions hoisted to two reciprocals, and the
  final RMSNorm backward runs only on target positions (non-target
  `dxn_final` is zero). House gate green (fmt, clippy --all-targets
  -- -D warnings, 24 tests). On the v20 data (20 steps from
  model_best.bin, 8 workers, bsz 8, two runs each): `train_wall_s`
  3.432/3.330 → 3.335/3.284 (about 2-3% faster), seq tokens/s
  7,512/7,742 → 7,730/7,852, printed losses identical.
- V13 (35,335 rows prepared: 32,867 train / 2,468 held by
  content-component hash, 4,825,518 train tokens, vocab 1024,
  thinking masked as context, dynamic d64/L4 = 263,240 params,
  48-epoch cosine, 8 workers): best heldout **1.3138 @ epoch 45**.
- V14 (42,662 prepared: 39,670 / 2,992, 5,916,472 train tokens,
  d48/L8 = 271,936 params): best heldout **1.2607 @ epoch 48**.
  Probe12: empties 0/12, specials 0; mostly grammatical word salad,
  7/12 generations run to the 48-token cap (code prompts mid-fence).
- V15 (51,848 prepared: 48,237 / 3,611, 7,707,030 train tokens,
  d48/L12 = 383,304 params): best heldout **1.1985 @ epoch 47**,
  final train loss 0.9779. Heldout improved into the final epochs
  with no overfit turn (LR floored at 10% of peak). Held breakdown:
  en 1.3509 (n=2496), rs 0.8573 (n=1115) — English is now the weak
  domain by loss, while rs rows are shorter and more templated.
  Probe12: empties 0/12, specials 0, 6/12 EOS-ended (v14: 5/12);
  the rest hit the token cap on code prompts. Held sets here are
  per-prepare component-hash splits (~7%), overlapping but not
  identical across runs — cross-run deltas are protocol-level,
  unlike the frozen-209 v6-v8 line.
- V16 (started 2026-12-11): same protocol, vocab 1024 and 48 epochs
  as v15 on the grown corpus, with the cosine LR annealed to zero
  instead of flooring at 10% of peak (training-audit item 3;
  per-example-vs-token gradient weighting and train-only vocab
  remain deferred). Prepared 56,764 rows (52,812 train / 3,952 held
  by component hash), 8,473,487 train tokens, dynamic d96/L3 =
  431,334 params: best heldout **1.1626 @ epoch 44**, then flat to
  the end (1.1632 @ 47, final 1.1634), train loss 0.9267. Annealing
  to zero bought 0.036 over v15 (1.1985) with no overfit turn.
  Probe12: empties 0/12, specials 0, 6/12 EOS-ended (same as v15);
  still topic-drift word salad, code prompts hit the 48-token cap
  mid-fence.
- Known v1 limits: per-example (unpaked) sequences, allocation-heavy
  per-token step (~20 s/epoch on this corpus in release), no short
  conv, single head, no sampling controls beyond temperature.
  Packing, scratch-buffer steps, and multi-head are the next levers
  once heldout says the shape earns them.
- Checkpoints: `TMDL1` binary (dims, tokenizer vocab, all params LE).
  Loading is strict: bad magic, truncation, or trailing bytes error.
