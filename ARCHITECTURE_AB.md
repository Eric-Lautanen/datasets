# Architecture A/B: measurement, training-time budget, and param-count policy

Status: **proposal**, revised 2026-12-14 (v2). This document is research and
a plan, not law. `AGENTS.md` and the lane `agents.md` files still win.
Nothing here edits `categories.json`, and nothing here authors a dataset
row. All external sources were accessed 2026-12-14; arXiv IDs and dates are
given so any claim can be re-checked.

Three questions:

1. **Where does the wall-clock go?** Is the cost inherent to the model, or
   is it the schedule, the shape, the vocab and the packing?
2. **Is the current gated DeltaNet the right architecture?** Dec 2026
   delivered several genuinely new architectures — Qwen4's hybrid, Fujitsu's
   PHOTON, looped/shared-depth models, and embedding-scaled models — and
   they change what the candidate set should be.
3. **Can we decide with experiments that each cost no more than one epoch?**

This document gives the arithmetic, the accuracy review of the v1 draft,
the deeper Dec-2026 research basis, the ranked possibilities, and a
one-epoch A/B protocol with an explicit decision rule.

---

## 0. Accuracy review of the v1 draft

The first draft (commit `7350671`) was checked against the repo and the
primary sources. Corrections applied in this revision:

| # | v1 said | correction |
|---|---|---|
| 1 | "the ~580 `zero_overlap` warnings and saturated openers in the **English** lane" | Those 580 warnings came from `validate --english data/rust` (0 errors, 580 `zero_overlap` finders). They are in the **Rust** lane. English is the weak domain by *loss*; Rust is the weak domain by *voice finders*. Fixed in §3. |
| 2 | `d64/L10 (2.5x the layers) = ~38 min/epoch`, `48 epochs = ~30 hours` | Over-scales depth: the tied `vocab*d` head is constant per token, so only the layer-dependent share scales. Now given as a range ~28-38 min/epoch and ~22-30 h (§1). |
| 3 | "Muon ... ~1.35x **sample efficiency**" | The nanoGPT speedrun result is a **training-speed** gain on a fixed target loss, not a sample-efficiency claim. Reworded in §2 and §5. |
| 4 | [Hinted Scaling Laws](https://arxiv.org/abs/2611.02270) listed as a "warning: extrapolation can fail" | Its contribution is a **fix**: privileged-information hinting turns a benchmark into a continuum of easier versions, cuts median forecast error from 21 to 4.3 points, and reduces the number of test examples needed to distinguish two models. Its standard-law under-forecast is the caveat; the hinting primitive is a usable A/B tool (§5, §6.2). |
| 5 | [Universal scaling law](https://arxiv.org/abs/2611.35517) described as "fit an early loss curve" | It is a framework for **any-time-any-scale trajectories** of losses, evaluation metrics and parameter norms, validated across architectures, optimizers and hyperparameters — much stronger support for one-epoch A/B than a generic power fit (§5). |
| 6 | `predicted_loss_8ep` fits `L* + a·t^-b` to **three** points | Three unknowns from three points is exact interpolation with zero degrees of freedom. Now requires ≥5 intra-epoch points or a two-parameter fit (§6.2). |
| 7 | "all arms ... same `param_count_for` (±2%)" while S1 varies `--layers` | Shape arms deliberately are **not** param-matched; architecture arms are. Stated explicitly (§4, §6.1). |
| 8 | S2 lists `--vocab` among arms on a single frozen snapshot | `--vocab` belongs to `prepare`, not `train`; each vocab needs its own reprepare and its own frozen snapshot, with loss-per-byte normalization. Now an explicit exception (§6.3). |
| 9 | "the fixed 20-prompt probe" / `peak_rss` recorded by the arm | `probe` defaults to a 12-prompt suite; v18 used a separate 20-prompt file. `peak_rss` and intra-epoch heldout points have **no CLI hook** — the trainer prints one `heldout_macro` per epoch. Both are called out as required small trainer changes (§6.2). |
| 10 | "corpus on disk: English 56,402 + Rust 30,496 rows" | Those are the **v18 status-block** numbers, already stale: as of this revision the files hold roughly 57.6k + 30.4k ≈ 88k rows. Labelled as a dated snapshot in §1. |
| 11 | Completeness | v1 had no PHOTON, no Qwen4, no architecture-aware scaling laws, no embedding-scaling / n-gram embeddings, no looped depth, no functional-scaling-law LR theory, no data-attribution math, and no entropy-floor bound for the corpus map. All added below. |

The core conclusions of v1 survive: the model is data-bound, the schedule
and depth are the wall-clock problem, English is 0.26 nats from the
headline, and the architecture should not be replaced before a
zero-code A/B round.

---

## 1. Measured starting point

From `README.md` (v18 status block) and `models/runs/v19/meta.txt`:

| item | value |
|---|---|
| corpus on disk (v18 status block) | English 56,402 + Rust 30,496 rows |
| corpus on disk (2026-12-14, line count) | ≈ 57,601 + 30,437 ≈ 88,038 rows — grew since v18 |
| v18 prepared | 76,371 rows (71,041 train / 5,330 held), 10.75M train tokens, vocab 1536 |
| v18 model | d64 L8, **493,648 params**, 48 epochs, cosine to zero |
| v18 best heldout | **1.1719** @ epoch 47 (train 0.9101) |
| v18 breakdown | en 1.3887 (n=3494), rs 0.7593 (n=1836) |
| v19 prepared | 81,171 train / 6,061 held, **11,653,325 train tokens**, vocab 2048 |
| v19 suggested shape | d64 L10, **625,236 params**, embedding 21.0% |
| loss trend | still falling at epoch 48 |

Two facts frame everything:

- **Rust is already under 1.0** (0.7593). English at 1.3887 supplies about
  78% of the heldout loss mass. Blended <1.0 needs English at ~1.126, a
  **0.26 nats/token** drop. That is a data/voice problem in one lane, not a
  capacity problem in the model.
- **The model is data-bound, not capacity-bound.** v8's sizing note says
  the epoch-8 plateau showed capacity was not the constraint; v18's loss
  still falling at epoch 48 says the same today.

Exact parameter count (`model::param_count_for`):

```
params = vocab*d + layers*(12*d*d + 4*d + 2) + d
```

At d64 each layer is 49,410 params; `vocab*d` is the tied embedding/head,
so at vocab 2048 the head is 131,072 multiply-adds **per token** in the
forward pass and again in the backward. Vocabulary is a throughput lever
as much as an accuracy lever — and, as §5 shows, 2026 work makes
embedding scaling an explicit capacity axis.

### Throughput arithmetic (corrected)

`models/README.md`: for a **4108-example epoch** at d64/L4 with 8 workers,
45.8 s after the compute patch and `-C target-cpu=native`. Scaling that
measurement to v19:

```
4108 examples / 45.8 s         = 89.7 examples/s
81,171 examples / 89.7         = 905 s ~= 15 min/epoch at d64/L4
~144 tokens/example (v19 meta) = ~12,900 tokens/s
```

Depth scaling is **sublinear in layer count** because the vocab head is
constant per token. If the head is ~40% of per-token compute, going L4→L10
is `0.4 + 0.6×2.5 ≈ 1.9×` (~28 min/epoch); the crude linear assumption
gives 2.5× (~38 min/epoch). So:

```
d64/L10                        ~28-38 min/epoch
48 epochs at L10               ~22-30 hours
2 hours at ~12,900 tokens/s    ~92M tokens ~= 8 epochs at v19 scale
```

These are estimates from a 1/8-sample d64/L4 measurement, not a fresh
timing of v19. But they localise the problem: **the 48-epoch schedule and
the depth, not the per-token step**, make a run take a day. Throughput is
already ~13k tokens/s on 8 workers; a 2-hour budget is ~8 epochs, which is
a plausible training horizon if the schedule can be made to converge in
single digits of epochs.

---

## 2. Clear possibilities, ranked

Multipliers are estimates against the ~22-30 h worst case; they compound.
The top four need **no model-code change** and can be A/B'd with existing
CLI flags.

| # | lever | how | est. speedup | risk |
|---|---|---|---|---|
| 1 | **Shorter schedule** | `--epochs 8..12` instead of 48; WSD with short decay instead of long cosine | 4-6x | naive truncation loses the annealing gain; FSL theory says hard tasks want WSD-like decay (§5) |
| 2 | **Depth** | `--layers 4` vs 8/10 at fixed d | ~1.9-2.5x | v6 showed depth-1 collapsed conditioning; L3+ is the grid floor |
| 3 | **Vocabulary** | `prepare --vocab 1024` vs 1536 vs 2048 at fixed bytes | up to ~1.5-2x on head-bound steps | changes tokenization → compare loss per byte (§5) |
| 4 | **Batch / workers** | `--bsz`, `--workers`; fewer, larger steps | 1.2-2x | larger batch may hurt sample efficiency at small scale |
| 5 | **Packing** | concat short rows into fixed-length blocks | 1.5-3x | code change; "per-example (unpaked) sequences" is a known v1 limit |
| 6 | **Muon optimizer** | orthogonalized momentum on d×d matrices, AdamW for embeddings/head | ~1.35x **training speed** to a fixed loss in nanoGPT speedruns | Newton-Schulz via plain matmul, std-only feasible; new optimizer path + gradient checks |
| 7 | **WSD schedule** | warmup, stable LR, short cooldown; enables continuing from a checkpoint as rows land | enables lever 1 + kills retraining | moderate code change |
| 8 | **SIMD head** | `std::arch` AVX2/FMA for the vocab head and matvecs | 1.5-3x on CPU | platform-specific; `-C target-cpu=native` already bought ~15% |
| 9 | **Short conv / hybrid attention** | k=4 causal conv before the recurrent layer, or a 128-token attention window | architecture arm, not a speed fix | real code change; must be param-matched |
| 10 | **Looped depth (shared weights)** | run the layer block twice with shared weights | ~0 params added; ~2x compute/step, but self-regularising under repetition (§5) | doubles step cost; needs an arm to justify |
| 11 | **Hashed n-gram embeddings** | FNV-1a hash of the last 2-3 tokens → small lookup table added to the hidden state | near-zero FLOPs; adds capacity, *not* speed | memory resident; §5 and §3 |
| 12 | **Architecture-aware shape search** | fit a correction surface over `d`, layer/FFN ratio, depth | picks a better shape at the same params | needs a short multi-shape sweep — this is Round 0 (§6.3) |

**Honest answer to "should be ~2 hours on CPU": yes, if levers 1-4 and
one of 5/6/7 land together.** 4x from the schedule, 2x from depth, 1.5x
from vocab, 1.5x from batching is ~18x, turning ~22-30 h into ~1.5-2 h.
None require abandoning the std-only rule. Lever 1 needs care: v18's loss
was still falling at epoch 48, so plain `--epochs 8` is worse; the A/B must
find *which* short-horizon configuration (WSD cooldown, Muon, larger batch,
better shape) preserves the loss.

---

## 3. Would a different architecture be better? (Dec 2026 landscape)

The current model is a **gated DeltaNet**: decoder-only, tied embedding,
RMSNorm residuals, single head, dense d×d q/k/v/o, L2-normalised q/k,
scalar sigmoid `beta` (write) and `alpha` (decay) gates, a d×d fast-weight
state updated by the delta rule, dense SiLU FFN (d→4d→d), **no short
convolution, no attention**. Strength: O(1) state per token. Weakness for
this corpus: the learnable conditioning signal at tiny scale is the **echo
law** (reply reuses the user's nouns), and a single-head linear recurrent
state with scalar gates is a poor place to hold a 105-token prompt's
content words.

### 3.1 Qwen4 (Dec 3, 2026) — validates the family, names the upgrades

[Qwen4](https://openlm.ai/qwen4/) is built on a **hybrid of linear
attention and sparse attention** plus **n-gram embeddings**. `Qwen4-35B-A3B`
repeats a four-layer pattern ten times: **three Gated DeltaNet layers for
every one Qwen Sparse Attention (QSA) layer**; QSA groups tokens in fours,
picks up to 512 groups (≤2048 selected tokens), and has a small MQA
indexer. The second decoder layer carries a **per-layer embedding (PLE)
table** of 20.5B params over a 10M n-gram vocabulary: each token reads 16
rows — eight lookups encoding the last two tokens, eight encoding the last
three — joined into one vector, gated into each of **four residual
streams**, and mixed with a **short convolution**. Qwen states n-gram
embeddings improve quality "without extra compute or accelerator memory
overhead" (the table is memory-resident, not FLOP-heavy). The 3:1
GDN:attention pattern continues Qwen3-Next (Sept 2025), and community
inspection found the same 69:23 ratio at 2.4T scale.

**Relevance:** this is a production confirmation that the right answer for
a Gated DeltaNet is *not* to replace it, but to add (a) short conv,
(b) periodic sparse/attention layers, (c) hashed n-gram embeddings. All
three are small std-only code changes at our scale. It directly supports
arms B1, B2 and the new B7.

### 3.2 PHOTON (Fujitsu, Japan) — the "PHOTO" lead

[PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and
Memory-Efficient Language Generation](https://arxiv.org/abs/2512.20687)
(Ichikawa et al., Fujitsu + RIKEN AIP; arXiv 22 Dec 2025, v2 8 Jan 2026;
**ACL 2026 Oral**). "Parallel Hierarchical Operation for TOp-down
Networks" replaces horizontal token-by-token scanning with **vertical,
multi-resolution context scanning**:

- A **hierarchical encoder** progressively compresses tokens into
  low-rate chunk-level latent streams (`C_l` chunk length per level,
  `M_l = T/∏C_k` units), with an autoregressive context encoder at each
  level.
- **Top-down decoders** reconstruct finer streams in parallel using
  **bounded local causal attention** (span `R_l + C_l`, independent of
  global `T`), so chunks decode independently.
- Training objective: `L = L_token + α·L_rec`, where `L_rec` is a cosine
  consistency loss between encoder states and top-down reconstructions.
  `α ≈ 0.3` maximises downstream zero-shot accuracy.
- **Recursive generation (RecGen)** keeps only the coarsest KV cache,
  updates it from decoder-side bottleneck summaries, and avoids bottom-up
  re-encoding; exact equivalence to hierarchical generation requires
  bottleneck *recursive consistency* (`X̂^(L-1) = X^(L-1)`).

Measured (two-level hierarchy `C1=C2=4`, trained on the Pile, context
2048, one epoch, H200): at 600M/900M/1.2B params PHOTON cut KV-cache
memory 8.1-13.1x and raised throughput 32-45x versus a FLOP-matched
vanilla Transformer; **TPM (throughput per memory)** reached 475x for the
1.2B decode-heavy case (2.56 → 1216.67 K tok/s/GiB). RecGen added ~2.2x
throughput with unchanged memory in the prefill-heavy regime. Fujitsu's
[Dec 4, 2026 announcement](https://global.fujitsu/en-global/pr/news/2026/12/04-02)
and [June 2026 research article](https://global.fujitsu/en-global/technology/research/article/topics/202606-photon-architecture)
extend this to **converting existing open-weight Transformers** and report
~10x inference throughput on ~1M-token documents (11.4x on Poolside
Laguna S 2.1 118B, 9.3x on Inkling 2 Small 594B), plus a from-scratch
`Kozuchi PHOTON 35B A3B`.

**The quality cost is real and must not be skipped:** at 600M, WikiText PPL
went **22.38 → 29.91** while TPM went 3.24 → 1262.58 K tok/s/GiB; HellaSwag
41.24 → 35.49. PHOTON buys a better *throughput-quality Pareto frontier*,
not a better loss at equal compute. The paper's own limitations: one
pretraining corpus, ≤1.2B params, no comprehensive sensitivity analysis.
The "up to 10^3× / 475× / 10x" figures are different metrics (TPM per unit
memory, multi-query best case, conversion throughput) — not one number.

**Verdict for this project: interesting, low priority.** Our sequences are
short (median ~105, p99 ~577 tokens), and gated DeltaNet already has an
O(1) state with **no growing KV cache**. PHOTON's gains are decode-side KV
traffic on long-context, multi-query serving — a bottleneck we do not have.
Our problem is *training* wall-clock on repeated data and *coherence* of a
short reply. The **multi-resolution inductive bias** is the transferable
idea: our rows have an explicit hierarchy (user turn → assistant prose
sentence → fenced code block), and bounded local decoding could enforce
"one sentence, then code, then stop" more naturally than a flat recurrent
stream. Treat that as a research arm (B8) only after the cheap rounds, and
expect to trade some loss for it.

### 3.3 Other Dec-2026 architecture results worth knowing

| result | what it says | relevance here |
|---|---|---|
| [Scaling Looped Language Models](https://arxiv.org/abs/2612.13385) (8 Dec 2026) | Shared-weight second pass over a 22-layer block: **+0.74% params**, lowest validation and heldout losses; **self-regularising under repetition** — on trajectories seen up to 8× it ends with *higher* train loss but **11% lower validation loss**, gain growing with repetition; matches depth upcycling (+38% params) | **High.** We repeat the same corpus 48 epochs. Looping attacks exactly that failure mode and costs almost no parameters. New arm B9. |
| [Scaling Embeddings Outperforms Scaling Experts](https://arxiv.org/abs/2601.21204) (LongCat/Meituan, Jan 2026) | Embedding scaling as an **orthogonal sparsity axis**; identifies regimes where it beats expert scaling; `LongCat-Flash-Lite` 68.5B / ~3B active with **>30B params in embeddings**, strong in agentic and *coding* domains | **High.** Hashed n-gram embeddings are a lookup, near-zero FLOPs, std-only implementable (FNV-1a already used in this repo). New arm B7. Also Qwen4's PLE. |
| [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791) | Decouples erase and write gates; two gates beat the scalar-tied version; nearly flat from 2K to 16K sequences | Small code delta (one extra scalar gate); arm B3 |
| [Muir](https://huggingface.co/papers/2611.08376) (Nov 2026) | Sensitivity-allocated gating + matched-filter readout; reports gains over Gated DeltaNet-2 and Transformer baselines | Higher cost; arm B10 |
| [HALO / HypeNet](https://arxiv.org/abs/2601.22156) (Jan 2026) | Distils Transformers into RNN-attention hybrids in only **2.3B tokens (<0.01% of pretraining)**; HyPE position encoding for length generalisation | Low: we train from scratch, not convert. Relevant only if a "prime from a checkpoint" route appears |
| [Scaling Laws Meet Model Architecture](https://arxiv.org/abs/2510.18245) (ICLR 2026) | Chinchilla plus a **correction surface** over hidden size, MLP/attention ratio and GQA; calibrated on 80M-297M models it predicts the best architecture at 1B/3B; up to 42% inference throughput and 2.1% accuracy; optimal MLP/attention ratio ≈1.0 vs 4.8 in LLaMA-3.2-1B | **High for method**: small-scale shape sweeps legitimately predict bigger shapes, and architecture is a first-class variable in the scaling law (§4) |
| [Alfa 1](https://arxiv.org/abs/2612.14880) (9 Dec 2026) | ~520M model from scratch with own tokenizer/corpus/recipe; **WSD stable phase + annealing** with a mixture enriched in code and reasoning; 80B tokens, single consumer GPU | Methodology reference for small models: WSD + annealing + mixture change is a concrete alternative to our 48-epoch cosine |
| [Amazon "priming"](https://www.amazon.science/blog/can-we-change-an-ai-models-architecture-without-retraining-it-from-scratch) (Oct 2026) | Reuses pretrained Transformer weights to build more efficient architectures at **<1% of original training cost**, up to 2x throughput | Low today; relevant if we ever change architecture without retraining |
| [What Matters in Linearizing Language Models?](https://arxiv.org/html/2504.14366v3), [Linear Attention Architectures](https://arxiv.org/html/2607.07953) | Comparative setups for xLSTM/GLA/Gated DeltaNet and cross-layer routing | Background for the family |

### 3.4 Candidate arms, ordered by value per unit of effort

1. **k=4 short causal conv** before the DeltaNet layer (Qwen4 uses one;
   cheapest local-token-mixing fix).
2. **Periodic sparse/windowed attention** (Qwen4 uses 3 GDN : 1 sparse;
   at our scale a 64-128 token window every 2nd/4th layer is nearly free
   and gives exact noun recall for the echo law).
3. **Hashed n-gram embeddings** (Qwen4 PLE + LongCat result; the atlas's
   own 5-gram saturation report says the corpus is full of reuseable
   frames).
4. **Looped/shared-weight depth** (self-regularising under our repeated
   epochs).
5. **Gated DeltaNet-2 style decoupled erase/write gate**.
6. **2 heads instead of 1** (their layer is single-head d×d).
7. **Muir-style sensitivity gating / matched-filter readout**.
8. **PHOTON-style hierarchical chunk latents** (research arm, expect a
   loss trade).
9. **Pure small Transformer** as a family control, and **no-recurrence MLP**
   as a harness floor.

**Recommendation: do not replace the architecture yet.** Run the zero-code
Round 0 first. If no schedule/shape/optimiser arm predicts a sub-1.1
heldout at 8 epochs, implement B1 (short conv), B3 (erase/write), B7
(n-gram embeddings) and B9 (looped depth) in that order — all small,
param-matchable, std-only. A full Transformer or PHOTON rewrite is a last
resort.

**Non-architecture answer, corrected:** the atlas shows two different weak
spots. English is the *loss* bottleneck (1.3887, 0.26 nats from the
headline). The Rust lane holds the ~580 `zero_overlap` voice warnings and
the saturated openers (`arrays` 53.7% "how do", `concepts` 52.3% "show a"
— far above the 12% ceiling). Fixing those is `clean_priority` work,
not an architecture decision. `pipeline atlas` ranks both.

---

## 4. Dynamic vs fixed param counts

This is a measurement trap, not a philosophical choice.

- **Dynamic (current):** `prepare --vocab auto` walks a vocab ladder with
  exposure/elasticity/embedding gates, and `model::dynamic_shape` searches
  a grid (`d` in 16,24,32,48,64,96,128,192,256; `layers` in 3,4,6,8,10,12)
  for params ≈ `train_tokens / 20` (the house Chinchilla-ish line; epochs
  are repeats and deliberately not counted). `fix_d`/`fix_layers` pin one
  dimension. As the corpus grows, vocab, shape and params all move.
- **Consequence:** v17 (vocab 1024, 460,880 params) and v18 (vocab 1536,
  493,648 params) are explicitly **not comparable** in the README status
  block, and the heldout mix moved. Every corpus addition silently changes
  the experiment.
- **2026's correction:** [Scaling Laws Meet Model Architecture](https://arxiv.org/abs/2510.18245)
  shows Chinchilla's `L(N,D) = A/N^α + B/D^β + E` is missing architecture.
  Their conditional law fits the baseline first, then calibrates a
  *correction surface* over hidden size, MLP/attention ratio and GQA;
  hidden size and ratio have **separable U-shaped** effects, so each can be
  optimised independently, and a sweep calibrated on 80M-297M models
  predicts the best 1B/3B architecture. So "one param count" is not one
  model: two models with the same param count can differ ~40% in
  throughput. Our `d` and `--layers` grid is a small version of the same
  search, and our FFN is fixed at 4d — the MLP/recurrent ratio is an
  untested axis.
- **For A/B: freeze everything.** One packed snapshot, one tokenizer, one
  `--d`, `--layers`, `--bsz`, `--lr`, `--seed`, `--epochs 1`. Only one
  variable changes per arm. **Architecture arms** must be param-matched to
  the control within ±2% (`param_count_for` gives the exact number): if a
  short conv or extra gate adds params, lower `d` or `layers` to
  compensate. **Shape arms (S1) deliberately are not param-matched** —
  they test shape, so param count is the *independent variable*, and must
  be recorded as such.
- **Dynamic stays for production.** Once the A/B picks a family, let
  `vocab auto` and `dynamic_shape` resume, and use
  [μP / μTransfer](https://blog.eleuther.ai/mutransfer/)
  ([arXiv:2407.17465](https://arxiv.org/pdf/2407.17465)) so the LR tuned on
  a small proxy transfers to the chosen shape instead of needing a fresh
  sweep per size.

The same discipline applies to the corpus: snapshot the packed dir and
**do not append rows during the sweep**. The atlas is read-only, so it is
safe to consult while the sweep runs; `pipeline add` is not.

---

## 5. Research basis (deeper, Dec 2026)

Grouped by what each result buys the project.

### 5.1 Why a one-epoch A/B is defensible at all

| result | use |
|---|---|
| [Universal scaling law](https://arxiv.org/abs/2611.35517) (26 Nov 2026) | "any-time-any-scale" trajectories of losses, metrics and parameter norms; integrates endpoint scaling laws, convex optimisation theory and an enhanced collapse transformation; validated across architectures, optimizers, hyperparameters, compute regimes and modalities. **This is the theoretical licence for reading a trajectory inside one epoch.** |
| [A Hitchhiker's Guide to Scaling Law Estimation](https://arxiv.org/html/2410.11840v2) | fitting practice, extrapolation discipline |
| [Hinted Scaling Laws](https://arxiv.org/abs/2611.02270) (1 Nov 2026) | standard laws under-forecast when weak models score near zero (13 points low on GSM8K at 10^23 FLOPs); **hinting** (privileged info → continuum of easier tasks) cuts median forecast error 21 → 4.3 points, and **reduces the number of test examples needed to tell which model is better** while preserving order. Applicable to a hinted probe suite for A/B (§6.2). |
| [Training Dynamics Underlying LM Scaling Laws](https://aclanthology.org/2025.acl-long.1366.pdf) | loss curves decelerate early; model size shifts where the transition happens |
| [Scaling Laws of Ensemble Uncertainty](https://arxiv.org/abs/2611.32801) (24 Nov 2026) | mean cross-entropy splits into a model-independent **irreducible** part and a reducible part vanishing only at `q=p`; second power law for ensemble disagreement, third for shared-training diversity loss |
| [Toward a Theory of Tokenization in LLMs](https://arxiv.org/html/2404.08335) | `min_Q L_m(Q) = H(P)`; unigram models lower-bounded by `m·H(π)`. Gives the atlas a defensible **entropy floor** to estimate from its own n-gram counts — the "what loss is even reachable" number. |

Caveat still standing: early-training rankings can invert. The universal
law describes trajectories; it does not guarantee that an architecture
ranked best at 10% of an epoch stays best at 8 epochs. Hence the seed
floor, the probe check and the single 8-epoch confirmation (§6.5).

### 5.2 Schedule and optimisation

| result | use |
|---|---|
| [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) | `D' = U_D + U_D R*_D (1 - e^{-R_D/R*_D})`, `R*_D ≈ 15`; ≤4 epochs nearly free, returns die past ~16; mixing code gives ~2x effective tokens. **48 epochs is far past the useful half-life.** |
| [Optimal LR Schedules under Functional Scaling Laws](https://arxiv.org/abs/2602.06797) (COLT 2026) | decomposes training into signal learning and noise forgetting; **phase transition**: easy tasks (`s > 1-1/q`) want power decay from the start, hard tasks (`s < 1-1/q`) want **WSD-like** — largest admissible LR for most of training then decay; decay exponent `2q-1`; "task difficulty determines *when* to decay, capacity *how*"; overly slow terminal decay → schedule-induced capacity saturation; broad class of fractional profiles attains the optimal rate |
| [Universal Dynamics of WSD](https://arxiv.org/html/2601.09000), [WSqD](https://arxiv.org/pdf/2607.10959v1) | horizon-free training: no need to know the endpoint in advance; short cooldown replaces a long cosine |
| [Muon / modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt), [Adam Improves Muon](https://www.alphaxiv.org/abs/2602.17080), [Spectral Allocation](https://arxiv.org/abs/2608.25990), [Newton-Muon](https://arxiv.org/html/2604.01472) | orthogonalized momentum needs only matmul; ~1.35x **training speed** in nanoGPT speedruns, Newton-Muon 6% fewer steps to target validation loss |
| [Polar Switch](https://arxiv.org/abs/2610.26742) (19 Oct 2026) | faster Muon orthogonalization via polynomial circuits: 15.5-18.7% lower runtime than Polar Express on square matrices, 8.6-16.2% lower than Gram Newton-Schulz on rectangular; similar final validation losses on Modded-NanoGPT #91, Qwen3-0.6B, Gemma 3-1B. **Use if the Muon arm lands.** |
| [Scaling Looped Language Models](https://arxiv.org/abs/2612.13385) | shared-weight depth as regularisation under repeated data (§3.3) |

### 5.3 Capacity, tokenisation and architecture as scaling variables

| result | use |
|---|---|
| [Compute Optimal Tokenization](https://arxiv.org/abs/2605.01188) (TMLR 2026, 988 BLT models) | compute-optimal params scale with **bytes**, not tokens; optimal compression rate differs from BPE and decreases with compute. Compare vocab arms in **loss per byte**. |
| [Scaling Laws with Vocabulary](https://arxiv.org/html/2407.13623v2), [Over-Tokenized Transformer](https://icml.cc/virtual/2025/poster/44467) | the 25% embedding-share cap in `vocab auto` is a choice, not a law |
| [Scaling Embeddings Outperforms Scaling Experts](https://arxiv.org/abs/2601.21204), [Qwen4](https://openlm.ai/qwen4/) | embeddings as an orthogonal capacity axis; hashed n-gram/PLE tables (§3.1, §3.3) |
| [Scaling Laws Meet Model Architecture](https://arxiv.org/abs/2510.18245) (ICLR 2026) | architecture as a first-class variable; small-scale sweeps predict larger shapes (§4) |
| [LeVJEPA scaling laws](https://arxiv.org/abs/2612.06223) (3 Dec 2026) | adjacent-world evidence that scaling laws need not be universal across architectures |

### 5.4 Corpus mapping (the atlas's next evolution)

| result | use |
|---|---|
| [DoReMi](https://arxiv.org/abs/2305.10429), [Data Mixing Laws](https://openreview.net/forum?id=jjCB27TMK3) | learn domain weights with a small proxy; `eval --breakdown` is half of this already |
| [LoRIF](https://arxiv.org/abs/2601.21929) (v4 Nov 2026) | low-rank influence functions: rank-`c` factors for per-example gradients (`O(c√D)` vs `O(D)` I/O) and truncated SVD + Woodbury for the inverse Hessian (`O(Dr)` vs `O(D²)`); up to 20x storage reduction and query speedup vs LoGRA on 0.1B-70B models. At 0.5M params, plain influence / TracIn over saved checkpoints is already cheap; LoRIF is the upgrade path. |
| [DRIFT](https://arxiv.org/html/2606.18307v2), [Concept Influence](https://arxiv.org/html/2602.14869) | on-policy attribution and interpretable-concept attribution for choosing which rows to add |
| [Scaling Laws of Ensemble Uncertainty](https://arxiv.org/abs/2611.32801), [Toward a Theory of Tokenization](https://arxiv.org/html/2404.08335) | irreducible-loss / entropy-floor estimate for the corpus, so `add_priority` can be compared against a reachable floor |

The atlas currently measures coverage, voice, saturation, shingle novelty
and (optionally) heldout loss. The natural v2 is an `--influence` mode using
TracIn over the per-epoch checkpoints the trainer already saves, validated
by one ablation: remove the 20 most negative rows, retrain a short proxy,
check the map was not lying.

---

## 6. The one-epoch A/B protocol

### 6.1 Frozen inputs

```
AB_BASE=models/runs/ab_base          # copied from an existing packed dir, never regenerated
```

- Copy `train.ids/.mask/.exids`, `held.*`, `meta.txt` and the tokenizer
  vocab from one prepared snapshot (v19 is newest). Freeze the corpus; no
  `pipeline add` during the sweep.
- All arms: `--epochs 1`, `--seed 1`, same `--bsz`, `--lr`, warmup,
  `--workers`, same loss mask, same held set.
- `--d`, `--layers`, `--lr`, `--bsz`, `--seed`, `--workers`, `--epochs`
  already exist on `model train`; Round 0 needs **no model-code change**
  but does need the two small instrumentation items in §6.2.
- **Two small trainer changes are prerequisites** (v1 glossed over this):
  1. an intra-epoch heldout probe (or `--fraction N` / `--max-steps N`
     so a fractional "epoch" gives several checkpoints) — `train` currently
     prints only one `heldout_macro` per epoch;
  2. a `tokens_per_sec` / `wall_s` line per arm (peak RSS can be measured
     externally on Windows instead of adding code).
  Without these, one epoch yields one loss number, no curve, and no
  extrapolation.

### 6.2 What each arm records

Every arm appends one line to `models/runs/ab_results.csv`:

```
arm,variable,value,vocab,d,layers,params,seed,held_10,held_25,held_50,
held_75,held_100,train_100,tokens_per_sec,wall_s,peak_rss,probe_eos,
probe_empty,predicted_loss_8ep,notes
```

- `held_10/25/50/75/100`: **≥5** heldout macro losses inside the single
  epoch. Fitting `L(t) = L* + a·t^-b` needs more points than unknowns; with
  three points it is interpolation, not a fit. Alternative: fix `L*` from
  a short probe run and fit only `(a,b)`.
- `tokens_per_sec`, `wall_s`, `peak_rss`: throughput and cost.
- `probe_eos`, `probe_empty`: use the **same** prompt file in every arm;
  `probe` defaults to 12 prompts while v18 used the 20-prompt file
  (`models/runs/prompts20.txt`). Pin it explicitly.
- `predicted_loss_8ep`: a **ranking heuristic**, never a reported result.
- Optional **hinted probe** extension (§5.1): build a continuum of easier
  probe variants (e.g. give the model part of the expected answer as
  privileged context) so near-tied arms become distinguishable with fewer
  samples. Hinting widens gaps while approximately preserving order; one
  hinted rollout per problem ranked nearly indistinguishable models as
  accurately as five unhinted rollouts. Cheap way to raise the power of a
  one-epoch A/B without more training.

### 6.3 Round 0 — zero-code arms (start here)

One variable each, all ≤1 epoch, all on `AB_BASE`:

| arm | variable | values |
|---|---|---|
| S0 | control | v19 shape d64/L10, vocab 2048 |
| S1 | `--layers` (shape, **not** param-matched) | 4, 6, 8, 10 at fixed d |
| S2 | `--d` (shape, **not** param-matched) | 32, 48, 64, 96 at matched layers |
| S3 | `--bsz` | default, 2x, 4x |
| S4 | `--lr` | 0.5x, 1x, 2x of peak |
| S5 | `--workers` | 1, 4, 8 (throughput only) |
| S6 | `--seed` | 1, 2, 3 on the control → **σ, the seed noise floor** |
| S7 | WSD-style schedule (if `--lr-schedule` lands) | cosine vs short cooldown at equal steps |
| S8 | `--vocab` (**exception**: separate prepare per vocab) | 1024, 1536, 2048 at fixed *bytes*, each its own frozen snapshot; compare loss per byte |

S8 breaks the single-snapshot rule by construction: `prepare --vocab`
rebuilds the tokenizer and the packed files, so it must be run as a
separate sub-sweep with its own control and its own `σ`. Do not mix its
nats/token numbers with the other arms' — use loss per byte
([Compute Optimal Tokenization](https://arxiv.org/abs/2605.01188)).

S6 is mandatory: without a noise floor there is no decision rule. ~25
arms at ≤15 min each (many cheaper at L4/small bsz) is a few hours total,
which fits the "2 hours" spirit better than one 30-hour run. S1/S2 together
are a miniature version of the ICLR 2026 architecture-correction search.

### 6.4 Round 1 — architecture arms (only if Round 0 says the shape is right)

Each is one architectural dimension, **param-matched** to the Round 0
winner:

| arm | change | source idea |
|---|---|---|
| B0 | control: gated DeltaNet, Round 0 winning shape | — |
| B1 | + k=4 short causal conv | Qwen4 |
| B2 | + 64-128-token windowed attention every 4th layer (3:1) | Qwen4 QSA / GDN hybrid |
| B3 | Gated DeltaNet-2 decoupled erase/write gates | arXiv:2605.22791 |
| B4 | 2 heads instead of 1 | linear-attention comparisons |
| B7 | hashed n-gram / per-layer embedding table (bigrams+trigrams, 16 lookups) | Qwen4 PLE + LongCat |
| B9 | one shared-weight loop over the layer block | arXiv:2612.13385 |
| B8 | PHOTON-style chunk latents + bounded local decoding (research arm, expect a loss trade) | arXiv:2512.20687 |
| B10 | Muir-style sensitivity gating / matched-filter readout | arXiv:2611.08376 |
| B5 | pure small Transformer (family control) | — |
| B6 | no-recurrence MLP floor (harness sanity) | — |

All still std-only, zero deps, house gate (`fmt`, `clippy -D warnings`,
`test`) green before timing, no `#[allow]`/`#[expect]` anywhere.

### 6.5 Decision rule (make a determination)

1. **Compute efficiency first.** Rank by `predicted_loss_8ep` at matched
   params, then divide by wall time. Report both.
2. **Margin.** An arm wins only by more than `2*sigma`, `sigma` from S6.
   With ~25 arms expect one to look good by chance; `2*sigma` plus a repeat
   seed on the top-2 guards against it. A **hinted probe** (§6.2) is the
   cheap way to shrink `sigma` without more training.
3. **Tie-break.** Within 0.02 nats/token, prefer fewer code changes and
   better tokens/sec. Simplicity is worth real nats while the corpus is
   the binding constraint.
4. **Probe check.** An arm that wins on loss but degrades
   `probe_eos`/empties or returns to the "X is a Y" frame collapse is not a
   winner. The probe is the verdict.
5. **One confirmation.** Give the winner **one** full 8-epoch run (not 48).
   If it does not beat v18's 1.1719 trajectory at equal tokens, discard
   the arm and keep the data work.
6. **Feed the result back.** Run `model eval --breakdown` on the winner,
   pass the text to `pipeline atlas --breakdown`, let `add_priority` /
   `clean_priority` decide where the seeders go next. The A/B and the
   corpus loop then inform each other.

### 6.6 What one epoch can and cannot tell you

One epoch ranks **optimisation dynamics, throughput and gross architecture
fitness** at fixed shape — exactly what this decision needs. It cannot
claim a final heldout number: early-training rankings can invert, and
standard scaling-law extrapolation from weaker models is known to
under-forecast. Hence the ≥5-point trajectory, the seed floor, the probe
check, and the single 8-epoch confirmation. Never report
`predicted_loss_8ep` as a measured result, and never cite PHOTON's
475x/10x or Muon's 1.35x as gains we obtained — those are published
results on other models and other bottlenecks.

---

## 7. Order of work

1. `pipeline atlas` (done; see `pipeline/README.md`) — seeders have the
   map; keep the row loop running.
2. Add the two small trainer instrumentation items (§6.1), then freeze
   `ab_base`, run S6 (seeds), S1/S2 (shape) and S3/S4, filling
   `ab_results.csv`.
3. Decide the short-horizon schedule/shape; check whether ~2 hours on CPU
   is real at that configuration. If FSL's hard-task regime applies, prefer
   WSD + annealing (Alfa 1 recipe) over a truncated cosine.
4. If data-bound (likely), point seeders at English `add_priority` (0.26
   nats from the headline) and Rust `clean_priority` (580 `zero_overlap`
   warnings, openers >12% ceiling).
5. Only then implement B1, B3, B7 and B9 in that order, re-running the
   one-epoch protocol. Keep B8 (PHOTON-style hierarchy) as a research arm
   with an explicit loss-trade expectation.
6. Optional atlas v2: `--influence` via TracIn/LoRIF-style attribution plus
   an n-gram entropy-floor estimate, validated by one remove-and-retrain
   ablation.

No `categories.json` edits. No allow blocks. No new dependencies. Every
code step gated, every number measured, every finder hand-read.

---

## Appendix: source index

**Architectures:** [Qwen4](https://openlm.ai/qwen4/) (Dec 3 2026) ·
[PHOTON](https://arxiv.org/abs/2512.20687) (Dec 2025 / ACL 2026 Oral) ·
[Fujitsu PHOTON research](https://global.fujitsu/en-global/technology/research/article/topics/202606-photon-architecture) (Jun 24 2026) ·
[Fujitsu announcement](https://global.fujitsu/en-global/pr/news/2026/12/04-02) (Dec 4 2026) ·
[Scaling Looped LMs](https://arxiv.org/abs/2612.13385) (Dec 8 2026) ·
[Scaling Embeddings Outperforms Scaling Experts](https://arxiv.org/abs/2601.21204) (Jan 2026) ·
[Gated DeltaNet-2](https://arxiv.org/abs/2605.22791) ·
[Muir](https://huggingface.co/papers/2611.08376) ·
[HALO/HypeNet](https://arxiv.org/abs/2601.22156) ·
[Alfa 1](https://arxiv.org/abs/2612.14880) (Dec 9 2026) ·
[Qwen3-Next](https://qwen.ai/blog?id=qwen3-next)

**Scaling-law and optimisation math:** [Universal scaling law](https://arxiv.org/abs/2611.35517) ·
[Hinted Scaling Laws](https://arxiv.org/abs/2611.02270) ·
[Hitchhiker's Guide](https://arxiv.org/html/2410.11840v2) ·
[Training Dynamics Underlying LM Scaling Laws](https://aclanthology.org/2025.acl-long.1366.pdf) ·
[Scaling Data-Constrained LMs](https://arxiv.org/abs/2305.16264) ·
[Optimal LR Schedules under FSL](https://arxiv.org/abs/2602.06797) ·
[Universal Dynamics of WSD](https://arxiv.org/html/2601.09000) ·
[WSqD](https://arxiv.org/pdf/2607.10959v1) ·
[Spectral Allocation](https://arxiv.org/abs/2608.25990) ·
[Newton-Muon](https://arxiv.org/html/2604.01472) ·
[Polar Switch](https://arxiv.org/abs/2610.26742) ·
[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)

**Tokenisation, capacity, measurement:** [Compute Optimal Tokenization](https://arxiv.org/abs/2605.01188) ·
[Scaling Laws with Vocabulary](https://arxiv.org/html/2407.13623v2) ·
[Over-Tokenized Transformer](https://icml.cc/virtual/2025/poster/44467) ·
[Scaling Laws Meet Model Architecture](https://arxiv.org/abs/2510.18245) ·
[μP / μTransfer](https://blog.eleuther.ai/mutransfer/) ·
[DoReMi](https://arxiv.org/abs/2305.10429) ·
[LoRIF](https://arxiv.org/abs/2601.21929) ·
[DRIFT](https://arxiv.org/html/2606.18307v2) ·
[Concept Influence](https://arxiv.org/html/2602.14869) ·
[Scaling Laws of Ensemble Uncertainty](https://arxiv.org/abs/2611.32801) ·
[Toward a Theory of Tokenization in LLMs](https://arxiv.org/html/2404.08335)
