# Architecture A/B: measurement, training-time budget, and param-count policy

Status: **proposal**, 2026-12-14. This document is research and a plan,
not law. `AGENTS.md` and the lane `agents.md` files still win. Nothing here
edits `categories.json`, and nothing here authors a dataset row.

The question in front of us: a ~0.5M parameter model is taking many hours
per training run, and a corpus of <100K rows ought to be enough to reach
sub-1.0 heldout with a coherent probe. Two things need deciding:

1. **Where does the wall-clock go?** Is the cost inherent to the model, or
   is it the schedule, the shape, the vocab and the packing?
2. **Is the current gated DeltaNet the right architecture?** And can we
   answer that with experiments that each cost **no more than one epoch**?

This document gives the arithmetic, the research basis, the ranked list of
possibilities, and a one-epoch A/B protocol with an explicit decision rule.

---

## 1. Measured starting point

From `README.md` (v18) and `models/runs/v19/meta.txt` (v19, prepared):

| item | value |
|---|---|
| corpus on disk | English 56,402 + Rust 30,496 rows |
| v18 prepared | 76,371 rows (71,041 train / 5,330 held), 10.75M train tokens, vocab 1536 |
| v18 model | d64 L8, **493,648 params**, 48 epochs, cosine to zero |
| v18 best heldout | **1.1719** @ epoch 47 (train 0.9101) |
| v18 breakdown | en 1.3887 (n=3494), rs 0.7593 (n=1836) |
| v19 prepared | 81,171 train / 6,061 held, **11,653,325 train tokens**, vocab 2048 |
| v19 suggested shape | d64 L10, **625,236 params**, embedding 21.0% |
| loss trend | still falling at epoch 48 |

Two facts matter for everything below:

- **Rust is already under 1.0** (0.7593). English at 1.3887 supplies about
  78% of the heldout loss mass. Getting the blended number under 1.0 needs
  English to reach ~1.126, a 0.26 nats/token drop. That is a data/voice
  problem in one lane, not a capacity problem in the model.
- **The model is data-bound, not capacity-bound.** v8's own sizing note
  said the epoch-8 plateau showed capacity was not the constraint, and
  v18's loss still falling at epoch 48 says the same today.

Exact parameter count (`model::param_count_for`):

```
params = vocab*d + layers*(12*d*d + 4*d + 2) + d
```

At d64 each layer is 49,410 params; `vocab*d` is the tied embedding/head,
so at vocab 2048 the head alone is 131,072 multiply-adds **per token** in
the forward pass and again in the backward. That makes vocabulary a
throughput lever as much as an accuracy lever.

### Throughput arithmetic

`models/README.md` records, for a **4108-example epoch** at d64/L4 with 8
workers, a final 45.8 s after the compute patch and `-C target-cpu=native`.
Scaling that measured number to the current snapshot:

```
4108 examples / 45.8 s            = 89.7 examples/s
81,171 examples / 89.7            = 905 s ~= 15 min/epoch at d64/L4
~142 tokens/example (charter)     = ~12,700 tokens/s
d64/L10 (2.5x the layers)         = ~38 min/epoch
48 epochs at L10                  = ~30 hours
```

These are estimates from a 1/8-sample measurement, not a fresh timing of
v19. They are good enough to locate the problem: **the 48-epoch schedule
and the depth, not the per-token step**, are what make a run take a day.
At ~12,700 tokens/s, a 2-hour budget buys ~92M tokens, i.e. about 8 epochs
at the v19 scale. So "2 hours on CPU" is a reasonable target if the
schedule can be shortened to single digits of epochs without giving up
the loss.

---

## 2. Clear possibilities, ranked

Each multiplier is an estimate against the ~30-hour worst case above. They
compound. The top four need **no model-code change** and can be A/B'd today
with existing CLI flags.

| # | lever | how | est. speedup | risk |
|---|---|---|---|---|
| 1 | **Shorter schedule** | `--epochs 8..12` instead of 48; or WSD with a short decay instead of a 48-epoch cosine | 4-6x | loss may not converge; mitigate with WSD + muP-transferred LR |
| 2 | **Depth** | `--layers 4` vs 8/10 at fixed d | ~2-2.5x | v6 showed depth-1 collapsed conditioning; L3+ is the floor |
| 3 | **Vocabulary** | `prepare --vocab 1024` vs 1536 vs 2048 at fixed bytes | up to ~1.5-2x on head-bound steps | changes tokenization, so loss is not comparable across vocab (measure loss per byte) |
| 4 | **Batch / workers** | `--bsz`, `--workers` sweeps; fewer, larger steps | 1.2-2x | larger batch may hurt sample efficiency at small scale |
| 5 | **Packing** | concatenation of short rows into fixed-length blocks | 1.5-3x | code change; "per-example (unpaked) sequences" is a known v1 limit in `models/README.md` |
| 6 | **Muon optimizer** | orthogonalized momentum on the d×d matrices, AdamW for embeddings/head | ~1.35x sample efficiency (nanoGPT speedrun), plus faster wall-clock per unit loss | Newton-Schulz iterations via plain matmul, std-only feasible; needs a new optimizer path and gradient checks |
| 7 | **WSD schedule** | warmup, stable LR, short cooldown; enables continuing from a checkpoint as rows land | enables lever 1 + kills retraining from scratch | moderate code change |
| 8 | **SIMD head** | `std::arch` AVX2/FMA for the vocab head and matvecs | 1.5-3x on CPU | platform specific; `-C target-cpu=native` already bought ~15% |
| 9 | **Short conv / hybrid attention** | k=4 causal conv before the recurrent layer, or a 128-token attention window | architecture arm, not a speed fix | real code change; must be param-matched |

The honest answer to "should be ~2 hours on CPU": **yes, if levers 1-4
and one of 5/6/7 land together.** 4x from the schedule, 2x from depth,
1.5x from vocab, 1.5x from batching is ~18x, which turns ~30 hours into
under 2 hours. None of these require abandoning the std-only rule.

An important caveat on lever 1: v18's own note says loss was still falling
at epoch 48, so a naive `--epochs 8` will be worse. The point of the A/B
below is to find *which* short-horizon configuration reaches the same
loss — WSD cooldown, Muon, larger batch, or a different architecture —
rather than just truncating the cosine.

---

## 3. Would a different architecture be better?

Yes, plausibly, and for a specific reason. The current model is a
**gated DeltaNet**: decoder-only, tied embedding, RMSNorm residuals,
single head, dense d×d q/k/v/o, L2-normalized q/k, scalar sigmoid `beta`
(write) and `alpha` (decay) gates, a d×d fast-weight state updated by the
delta rule, dense SiLU FFN (d→4d→d), **no short convolution, no
attention**. Its strength is O(1) state per token and cheap long context;
its weakness for this corpus is that the learnable conditioning signal
for a tiny model is the **echo law** — the reply must use the user's own
nouns — and a linear recurrent state with one scalar decay gate may be a
poor place to store a 105-token prompt's content words.

Candidates worth an arm, in rough order of expected value per unit of
implementation effort:

1. **Short causal convolution (k=4) before the DeltaNet layer.** The
   cheapest known fix for local-token mixing in linear-attention models;
   nanoGPT speedruns and the DeltaNet literature both use it. Add it,
   param-match by lowering d slightly.
2. **Windowed softmax attention (window 64-128).** Median sequence is
   ~105 tokens and p99 ~577, so a short window is nearly free. It gives
   exact content-based recall of prompt nouns — directly aligned with the
   echo law. A hybrid (attention every 2nd/4th layer, DeltaNet elsewhere)
   is cheaper than full attention.
3. **Gated DeltaNet-2 style decoupled erase/write.** 2026 work shows two
   gates beat the scalar-tied version and stay nearly flat from 2K to 16K
   sequences ([arXiv:2605.22791](https://arxiv.org/abs/2605.22791)). Small
   code delta: one extra scalar gate per layer.
4. **Two heads instead of one.** Their layer is single-head with d×d
   projections; splitting into 2×(d/2) heads changes what the state can
   represent at nearly the same param count.
5. **Muir-style sensitivity-allocated gating / matched-filter readout**
   ([arXiv:2611.08376](https://huggingface.co/papers/2611.08376)) — a
   2026 linear-attention readout that reports gains over Gated DeltaNet-2
   and Transformer baselines. Higher implementation cost.
6. **Pure small Transformer** as a control arm, so we know whether the
   recurrent family is helping at all at this scale.
7. **No-recurrence MLP baseline** as a floor: if the fancy arms cannot
   beat it by a clear margin in one epoch, the harness or the loss mask
   is wrong.

My recommendation: **do not replace the architecture yet.** Run the
zero-code A/B round first (section 6). If none of the schedule/shape/optimizer
arms predict a sub-1.1 heldout at 8 epochs, then add arm B1 (short conv)
first and B3 (erase/write gate) second. Both are small, param-matchable,
and keep the std-only engine intact. A full Transformer rewrite is a
last resort, not a first experiment.

There is also a **non-architecture** answer that the atlas makes visible:
the highest-value work may be fixing the ~580 `zero_overlap` warnings and
the saturated openers in the English lane rather than changing the model
at all. `pipeline atlas` ranks both `add_priority` and `clean_priority`;
see `pipeline/README.md`.

---

## 4. Dynamic vs fixed param counts

This is a measurement trap, not a philosophical choice.

- **Dynamic (current):** `prepare --vocab auto` walks a vocab ladder with
  exposure/elasticity/embedding gates, and `model::dynamic_shape` searches
  a grid (`d` in 16..256, `layers` in 3,4,6,8,10,12) for params ≈
  `train_tokens / 20` (the house Chinchilla-ish line; epochs are repeats
  and deliberately not counted). `fix_d`/`fix_layers` pin one dimension.
  As the corpus grows, vocab, shape and params all move.
- **Consequence:** v17 (vocab 1024, 460,880 params) and v18 (vocab 1536,
  493,648 params) are explicitly **not comparable** in the README status
  block, and the heldout mix moved between them. Every corpus addition
  silently changes the experiment.
- **For A/B: freeze everything.** One packed snapshot, one tokenizer, one
  `--d`, one `--layers`, one `--bsz`, one `--lr`, one `--seed`, one
  `--epochs 1`. Only one variable changes per arm. If an architecture
  adds parameters (short conv, extra gate), lower `d` or `layers` so
  `param_count_for` matches the control within **±2%**; otherwise the arm
  is a shape experiment wearing an architecture costume.
- **Dynamic stays for production.** Once the A/B picks a family, let
  `vocab auto` and `dynamic_shape` resume for the real run, and use
  [μP / μTransfer](https://blog.eleuther.ai/mutransfer/)
  ([arXiv:2407.17465](https://arxiv.org/pdf/2407.17465)) so the learning
  rate tuned on a small proxy transfers to the chosen shape instead of
  needing a fresh sweep per size.

The same discipline applies to the corpus: snapshot the packed dir and
**do not append rows during the sweep**. The atlas is read-only, so it is
safe to consult while the sweep runs; `pipeline add` is not.

---

## 5. Research basis

Findings that shape the protocol (all accessed 2026-12-14):

| finding | use here |
|---|---|
| [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) — `D' = U_D + U_D R*_D (1 - e^{-R_D/R*_D})`, `R*_D ≈ 15`; up to 4 epochs nearly free, returns die past ~16 | 48 epochs is far past the useful half-life; unique rows beat more epochs |
| [Compute Optimal Tokenization](https://arxiv.org/abs/2605.01188) (TMLR 2026) — params scale with **bytes**, not tokens; optimal compression differs from BPE and decreases with compute | compare vocab arms in loss per byte, not per token |
| [Scaling Laws with Vocabulary](https://arxiv.org/html/2407.13623v2), [Over-Tokenized Transformer](https://icml.cc/virtual/2025/poster/44467) | the 25% embedding-share cap in `vocab auto` is a choice, not a law |
| [A Hitchhiker's Guide to Scaling Law Estimation](https://arxiv.org/html/2410.11840v2), [Universal scaling law](https://arxiv.org/pdf/2611.35517) | fit an early loss curve and extrapolate rather than reading one endpoint |
| [Hinted Scaling Laws](https://arxiv.org/abs/2611.02270), [Training Dynamics Underlying LM Scaling Laws](https://aclanthology.org/2025.acl-long.1366.pdf) | **warning**: extrapolating from weaker/shorter runs can fail; cap claims |
| [Muon / modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt), [Adam Improves Muon](https://www.alphaxiv.org/abs/2602.17080), [Spectral Allocation](https://arxiv.org/abs/2608.25990), [Newton-Muon](https://arxiv.org/html/2604.01472) | ~1.35x sample efficiency in nanoGPT speedruns; orthogonalized momentum needs only matmul |
| [Universal Dynamics of WSD](https://arxiv.org/html/2601.09000), [Optimal LR Schedules under Functional Scaling Laws](https://arxiv.org/pdf/2602.06797v1) | short cooldown replaces a long cosine; horizon-free training |
| [What Matters in Linearizing Language Models?](https://arxiv.org/html/2504.14366v3), [Linear Attention Architectures](https://arxiv.org/html/2607.07953), [Gated DeltaNet-2](https://arxiv.org/pdf/2605.22791) | where the current architecture sits and what the cheap upgrades are |
| [ICLR 2026 architecture ablation methodology](https://proceedings.iclr.cc/paper_files/paper/2026/file/32b640528f5b67975562210f00c131ed-Paper-Conference.pdf) | vary **one architectural dimension at a time** across a matched compute budget |
| [DoReMi](https://arxiv.org/abs/2305.10429), Data Mixing Laws | if category weights become an arm, use a proxy model (already half-present via `eval --breakdown`) |
| [Compute/data-efficient LeVJEPA scaling laws](https://arxiv.org/abs/2612.06223) | adjacent-world evidence that scaling laws need not be universal across architectures |

---

## 6. The one-epoch A/B protocol

### 6.1 Frozen inputs

```
AB_BASE=models/runs/ab_base          # copied from an existing packed dir, never regenerated
```

- Copy `train.ids/.mask/.exids`, `held.*`, `meta.txt`, and the tokenizer
  vocab from one prepared snapshot (v19 is the newest). Freeze the corpus;
  no `pipeline add` during the sweep.
- All arms: `--epochs 1`, `--seed 1`, same `--bsz`, `--lr`, warmup,
  `--workers`, same loss mask, same held set, same `param_count_for` (±2%).
- `--d` / `--layers` / `--lr` / `--bsz` / `--seed` / `--workers` /
  `--epochs` already exist on `model train`; round 0 needs no code.

### 6.2 What each arm records

Every arm appends one line to `models/runs/ab_results.csv`:

```
arm,variable,value,vocab,d,layers,params,seed,held_25,held_50,held_100,
train_100,tokens_per_sec,wall_s,peak_rss,probe_eos,probe_empty,
predicted_loss_8ep,notes
```

- `held_25/50/100`: heldout macro loss at 25%, 50%, 100% of the single
  epoch. This gives a **curve**, not an endpoint — essential to
  extrapolate and to detect early-training rank inversions.
- `tokens_per_sec`, `wall_s`, `peak_rss`: throughput and cost.
- `probe_eos`, `probe_empty`: the fixed 20-prompt probe after the epoch,
  since the charter says the probe is the verdict, not the loss.
- `predicted_loss_8ep`: fit `L(t) = L* + a*t^(-b)` to the three (or more)
  heldout points and evaluate at 8 epochs. "Early-align" style fitting is
  used in recent scaling work; treat it as a **ranking heuristic**, not a
  prediction to report as a result.

### 6.3 Round 0 — zero-code arms (start here)

One variable each, all ≤1 epoch, all on `AB_BASE`:

| arm | variable | values |
|---|---|---|
| S0 | control | v19 shape d64/L10, vocab 2048 |
| S1 | `--layers` | 4, 6, 8, 10 (param-matched where possible via `--d`) |
| S2 | `--vocab` (prepare) | 1024, 1536, 2048 at fixed bytes |
| S3 | `--bsz` | default, 2x, 4x |
| S4 | `--lr` | 0.5x, 1x, 2x of peak |
| S5 | `--workers` | 1, 4, 8 (throughput only) |
| S6 | `--seed` | 1, 2, 3 on the control → **σ, the seed noise floor** |

S6 is mandatory: without a noise floor there is no decision rule. ~20
arms at ≤15 min each (many much cheaper at L4/small bsz) is a few hours
in total and fits the "2 hours" spirit better than one 30-hour run.

### 6.4 Round 1 — architecture arms (only if Round 0 says the shape is right)

Each is one architectural dimension, param-matched to the Round 0 winner:

| arm | change |
|---|---|
| B0 | control: gated DeltaNet, Round 0 winning shape |
| B1 | + k=4 short causal conv |
| B2 | + 128-token windowed attention on every 4th layer |
| B3 | Gated DeltaNet-2 style decoupled erase/write gates |
| B4 | 2 heads instead of 1 |
| B5 | pure small Transformer (control for the family) |
| B6 | no-recurrence MLP floor (sanity check on the harness) |

All still std-only, zero deps, house gate (`fmt`, `clippy -D warnings`,
`test`) green before timing, no `#[allow]`/`#[expect]` anywhere.

### 6.5 Decision rule (make a determination)

1. **Compute efficiency first.** Rank arms by `predicted_loss_8ep` at
   matched params, then divide by wall time. Report both.
2. **Margin.** An arm wins only if it beats the control by more than
   `2*sigma`, where `sigma` is the seed-level standard deviation from S6.
   With ~20 arms, expect at least one to look good by chance; a
   `2*sigma` margin plus a repeat seed on the top-2 arms guards against it.
3. **Tie-break.** Within 0.02 nats/token, prefer the arm with fewer code
   changes and better tokens/sec. Simplicity is worth real nats at this
   scale, because the corpus is still the binding constraint.
4. **Probe check.** An arm that wins on loss but degrades
   `probe_eos`/empties or returns to the "X is a Y" frame collapse is not
   a winner. The probe is the verdict.
5. **One confirmation.** Before committing the architecture to the
   production run, give the winning arm **one** full 8-epoch run (not 48).
   If it does not beat v18's 1.1719 trajectory at equal tokens, discard
   the arm and keep the data work.
6. **Feed the result back.** Run `model eval --breakdown` on the winner,
   pass the text to `pipeline atlas --breakdown`, and let `add_priority`
   / `clean_priority` decide where the seeders go next. The A/B and the
   corpus loop then inform each other.

### 6.6 What one epoch can and cannot tell you

One epoch is enough to rank **optimization dynamics, throughput and gross
architecture fitness** at fixed shape — that is exactly what this project
needs to decide. It is *not* enough to claim a final heldout number,
because early-training rankings can invert and scaling-law extrapolation
from weaker models is known to fail on some evaluations. Hence the power-law
fit, the seed noise floor, the probe check, and the single 8-epoch
confirmation. Never report `predicted_loss_8ep` as a measured result.

---

## 7. Order of work

1. `pipeline atlas` (done, see `pipeline/README.md`) — give seeders the
   map now; keep the row loop running.
2. Freeze `ab_base`, run S6 (seeds) and S1/S3/S4, fill `ab_results.csv`.
3. Decide the short-horizon schedule/shape; check whether ~2 hours on CPU
   is real at that configuration.
4. If data-bound (likely), point seeders at English `add_priority` and
   `clean_priority` categories — English is 0.26 nats away from the
   headline goal.
5. Only then implement B1/B3 and re-run the one-epoch protocol.

No `categories.json` edits. No allow blocks. No new dependencies. Every
code step gated, every number measured, every finder hand-read.
