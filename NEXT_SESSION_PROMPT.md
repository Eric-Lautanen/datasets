# Handoff prompt: stop the current run, delete v19, start the A/B study

Paste everything below this line into the new session as the first message.

---

You are taking over a Rust dataset/tiny-model project at `C:\github\Datasets`.
Read `C:\github\Datasets\AGENTS.md` first — it is the charter and wins at
project level. "std" always means the Rust standard library; zero
dependencies, no allow/expect blocks anywhere in code. The user wants you to
**stop the currently running training run and my row-adding agent loop,
delete its run folder, then start the architecture A/B study**. Be extremely
thorough: **verify everything twice before any destructive action**, and
never guess a PID or a folder name — re-derive them from command lines and
the filesystem at the moment you act.

## Hard constraints

- **Do not launch any subagents.** No `subagent` tool calls, no spawn, no
  replacement seeders. Row adding belongs to **three other agents** who are
  already running (see "Do not touch" below). If you find yourself about to
  spawn one, stop.
- **Do not touch `data/english/*.jsonl` or `data/rust/*.jsonl`** except to
  read and validate. Other agents are appending through `pipeline add`
  concurrently. Never edit a corpus file directly. Never commit their rows.
- **Do not delete or kill anything outside the exact targets named below.**
  Other agents' processes and staged files are in flight.
- If a chat-room tool is available in this session, announce what you are
  about to do in the `datasets` room and give a window to object before
  touching files. If no chat tool is exposed, state the announcement in your
  reply text before acting (this session had no such tool).

## Phase 1 — Re-verify state (do this twice, read-only)

1. `git status --short` — expect many uncommitted row files from other
   agents plus our two committed code/docs commits (`7350671`, `55936ef`).
   Do not stage or commit any `data/` file.
2. Re-derive the live training process from its command line, not from a
   remembered PID:
   `Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'model.exe' } | Select ProcessId,CreationDate,CommandLine`
   At handoff it was PID 540016, started 2026-12-14 11:43:01, command line:
   `C:\github\Datasets\models\target\release\model.exe train --data models/runs/v19 --out models/runs/v19/model --epochs 72`
   Confirm the same command line before killing. If the command line has
   changed or the process is gone, stop and ask the operator rather than
   killing an unrelated `model.exe`.
3. Re-derive the in-flight row agent from its command line:
   `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'seeder-ag6' }`
   At handoff: PowerShell PID 272580 → `pipeline.exe` PID 366112, command
   `...\AppData\Local\Temp\opencode\ag6-target\debug\pipeline.exe add --english data/rust --category derived_traits --rows models/runs/rsAG6-derived_traits.jsonl --by seeder-ag6`.
   Its OpenCode session is `ses_d8a35c880ffeEvzhbAiFZEr72V`. **At handoff
   this session was already reported `cancelled`** — but still verify no
   process with `seeder-ag6` in its command line remains rather than
   assuming the interrupt reached the background `add`. Do not launch a
   replacement.
4. Confirm the run folder: `Get-ChildItem models/runs/v19`. At handoff it
   contained `meta.txt`, `tokenizer.txt`, `train.ids/.mask/.exids`,
   `held.ids/.mask/.exids`, `train.log`, and `model_best.bin` (2,519,819 B,
   written 13:00:38). `train.log` showed epoch 2 of 72:
   `train_loss 1.6215 heldout_macro 1.7330`.
5. Read `README.md` status block. It still describes v18 (1.1719 heldout),
   not v19. Do not edit it until a new run actually finishes.

## Phase 2 — Stop the run and the agent loop

1. Interrupt the row-agent session cleanly, which also stops its background
   commands and subagents. Inside `execute`:
   `tools.opencode.session.interrupt({ sessionID: "ses_d8a35c880ffeEvzhbAiFZEr72V" })`
   Verify afterwards that no process with `seeder-ag6` in its command line
   remains. If one does and the session interrupt did not stop it, kill only
   that exact PID (re-verified by command line), never a PID from memory.
2. Kill the training run: `Stop-Process -Id <reverified model.exe PID>` —
   only if its command line still matches the v19 train command above.
   Re-check that it is gone.
3. Because the batch-6 `add` may have been interrupted mid-write, run
   `pipeline validate --english data/rust` and require **0 errors**. If it
   names a damaged row or file, fix it only as a curation patch under a
   claimed file, then re-validate before proceeding. If `derived_traits`
   landed its rows, leave them; do not roll them back.
4. Double-check the row-adding agents are still alive and untouched: their
   command lines should still show `--by buffy-e102b`, `rs-seed-c14`,
   `buffy-r102a`, `buffy-r102b`, `rs-seed-a49`, `en-seed-a53`, `fable`.
   Do not kill or modify any of these.

## Phase 3 — Delete the run folder

1. Verify a second time that the training process is gone and that nothing
   else has `models/runs/v19` in its command line.
2. Delete only `C:\github\Datasets\models\runs\v19` (recursively). It is
   gitignored generated output; no tracked file should be lost. Verify with
   `git status --short` that no tracked file disappeared.
3. Do not delete `v18` or any other run folder. Do not edit the README
   status block to "v19 cancelled"; it is a string-replace of the last
   completed run (v18) and stays until the next completed run.

## Phase 4 — Start the A/B study

1. Read `ARCHITECTURE_AB.md` fully (v2, §0 accuracy review, §6 protocol).
   It is the plan; follow its decision rule, not improvised comparisons.
2. **Wait for the other agents' current `add` commands to finish** before
   taking the corpus snapshot, so the A/B base is stable. `pipeline atlas
   --english data/rust --top 10` is read-only and safe to poll while they
   work; do not loop blindly with sleeps — just proceed when the live
   `add` processes have cleared.
3. Freeze one packed snapshot:
   `cargo run --manifest-path models/Cargo.toml -- prepare --data data/english,data/rust --out models/runs/ab_base --vocab auto`
   Copy/keep `train.ids/.mask/.exids`, `held.*`, `meta.txt`, `tokenizer.txt`
   immutable for the whole sweep. **Do not append rows during the sweep.**
   Record the row counts and tokens in `models/runs/ab_base/meta.txt`.
4. Implement the two prerequisite instrumentation items from §6.1:
   - an intra-epoch heldout hook (or `--fraction N` / `--max-steps N`) so
     each arm yields at least five heldout points at 10/25/50/75/100% of
     one epoch, and
   - a `tokens_per_sec` / `wall_s` line per run (peak RSS can be measured
     externally).
   House gate after each change: `cargo fmt -- --check`,
   `cargo clippy --all-targets -- -D warnings`, `cargo test` for the `models`
   crate. If the default target dir is locked by another agent, use a
   private `CARGO_TARGET_DIR` under `C:\Users\ericl\AppData\Local\Temp\opencode`.
5. Run **Round 0 only first** (§6.3): S0 control, S1 `--layers`, S2 `--d`,
   S3 `--bsz`, S4 `--lr`, S5 `--workers`, S6 `--seed 1,2,3` (mandatory noise
   floor), S7 WSD-style if implemented, S8 `--vocab` as a separate
   sub-sweep with its own snapshot and loss-per-byte comparison. **Every
   arm ≤1 epoch.** Record one line per arm in `models/runs/ab_results.csv`
   with the columns listed in §6.2.
6. Decide with §6.5: ≥5-point trajectory fit, `2*sigma` margin, probe check
   (pin the same prompt file across arms), tie-break on simplicity and
   throughput. Never report `predicted_loss_8ep` as a measured result.
   Only after a determination, and only if no schedule/shape arm converges
   in single-digit epochs, implement Round 1 arms B1/B3/B7/B9 (§6.4) and
   re-run the one-epoch protocol.

## Phase 5 — Discipline and reporting

- Commit code/docs per finished step as its own small commit and push;
  never mix code with dataset rows. Leave the other agents' rows uncommitted.
- Keep `git status` clean of scratch: delete scratch batches and private
  target dirs you create when their step is done. Generated run artifacts
  stay gitignored.
- Report back: exact PIDs killed, exact folder deleted, validation result
  after the interrupted append, the frozen snapshot path and its counts,
  instrumentation changes and gate results, each arm's numbers, the
  determination, and anything you deliberately did **not** do.
- If anything in this prompt conflicts with what you observe on disk, stop
  and ask the operator rather than guessing. Verify twice, act once.

---

End of prompt.
