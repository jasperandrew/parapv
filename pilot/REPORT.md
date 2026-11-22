# Pilot report — PV interpretation

Model: `gpt` (`gpt-5.4-mini-2026-03-17`)

> **Status (updated):** the original figurative/literal binary pilot returned **no-go on that
> framing** (saturated + ill-posed). The study pivoted to **decomposed compositionality + a
> particle-function typology** (see `CALIBRATION.md`, `TYPOLOGY.md`). The feasibility verdict
> for the *new* framing is in the **"Feasibility of the full study"** section at the bottom.
> Part 1 below is the original binary pilot (the result that motivated the pivot).

---

## Part 1 — original figurative/literal pilot (motivated the pivot) · items: 40

## Accuracy by shot

| shots | overall | financial | general | figurative | literal |
|------:|--------:|----------:|--------:|-----------:|--------:|
| 0 | 98% | 100% | 95% | 100% | 95% |
| 2 | 98% | 100% | 95% | 100% | 95% |

## 0-shot detail

- Confusion (gold,pred -> count): `{'gold=figurative,pred=figurative': 20, 'gold=literal,pred=figurative': 1, 'gold=literal,pred=literal': 19}`
- Domain-framing effect: 1 of 20 matched (PV, reading) cells changed prediction between financial and general framing.
- Accuracy by PV:
  - break down: 100%
  - carry out: 100%
  - cash in: 100%
  - pay off: 100%
  - pick up: 100%
  - pull out: 100%
  - shut down: 75%
  - take off: 100%
  - turn around: 100%
  - wipe out: 100%

## 2-shot detail

- Confusion (gold,pred -> count): `{'gold=figurative,pred=figurative': 20, 'gold=literal,pred=figurative': 1, 'gold=literal,pred=literal': 19}`
- Domain-framing effect: 1 of 20 matched (PV, reading) cells changed prediction between financial and general framing.
- Accuracy by PV:
  - break down: 100%
  - carry out: 100%
  - cash in: 100%
  - pay off: 75%
  - pick up: 100%
  - pull out: 100%
  - shut down: 100%
  - take off: 100%
  - turn around: 100%
  - wipe out: 100%

## Go / no-go

The config-driven pipeline (generate → validate → probe) works and is reusable. The
labeling rule is: **idiomatic/conventionalized senses = figurative; literal = a concrete,
physical action on a physical object.** Domain (financial vs general) is a secondary
control, not the object of study.

**Do not scale this exact probing design as-is:**

1. **Saturated.** A frontier model is at 98% (even a *mini*), so plain figurative/literal
   probing yields little signal.
2. **Forced-literal PVs.** `pay off`, `shut down`, and `cash in` have no concrete *physical*
   literal sense — their "literal" pole (repay a debt, power off a device, exchange chips)
   is conventionalized, so under the labeling rule it is arguably figurative. Both residual
   model "errors" (`gen_payoff_lit`, `gen_shutdown_lit`) are exactly these cases, i.e.
   annotation artifacts, not model mistakes.

**Recommended next pass:**

- Swap `pay off` / `shut down` / `cash in` for PVs with a clean physical-literal sense
  (e.g. *throw out, put down, take out, knock down, hold up, tear up*), **or** adopt a
  sharper boundary distinguishing "literal-concrete" from "conventionalized-but-not-
  metaphorical."
- Pursue signal where the task isn't saturated: the open-weight model + intervention /
  steering track (the project's stated "beyond probing" goal). Keep domain as a control.
- Consider harder, genuinely *ambiguous* items where context (not the verb's own clause)
  must resolve the reading — the only design under which a context/domain effect is testable.

---

## Part 2 — Feasibility of the full study (current framing)

The full study = annotate naturalistic PV **occurrences** with the decomposed compositionality
representation (`verb_contribution` + `particle_function`), using a frontier LLM as the
annotation engine, calibrated against independent human gold. Feasibility breaks into claims:

| # | feasibility claim | status | evidence |
|---|---|---|---|
| 1 | Representation is well-posed & covers all PV types | **✅ done** | `TYPOLOGY.md`; ran on ~150 PVs incl. aspectual/idiomatic; particle typology is an independent dimension (not a relabel of comp) |
| 2 | LLM annotates at/above human reliability (type-level) | **✅ done** | human ceiling ≈0.47 Spearman / κ≈0.39 (`anno_ceiling.py`); model verb-axis 0.459, derived overall 0.535 — at/above ceiling |
| 3 | Works token-level (the dataset format), sense pinned | **🟡 partial** | 8 hand-written minimal pairs separated cleanly (`typology_token_demo.json`) — but constructed, not naturalistic; no quantitative token check |
| 4 | Token-level agreement vs gold | **✅ done** | two blind human-validated slices: slice 1 (n=74) verb Spearman 0.56 / overall 61% / qwκ 0.52; fresh slice (n=50) verb 76% 3-way / overall **78%** / **qwκ 0.70** — confirmed out of sample |
| 5 | Particle-function axis validated | **✅ done (88% fresh)** | axis-bleed fixed via the decoupled prompt (developed in the `refine_particle.py` A/B, now promoted to `typology.py`): 57%→70% in-sample, **88% on a fresh non-overlapping slice** (`fresh_slice.py`); residual = spatial↔aspectual gradient only, no bleed |
| 6 | Provenance/operational sourcing at scale | **🟡 in progress** | open corpora mapped (`llms/DATASETS.md`); GUM (CC BY) pulled, 211 `compound:prt` occurrences — dry-run below |
| 7 | Cost | **✅ fine** | ~450 calls so far; full study is a linear scale-up |

**Verdict (updated after fresh-slice re-validation): GO.** The two hardest *conceptual* risks
(1, 2) are retired; the verb/compositionality axis holds token-level on naturalistic text; and
the one remaining blocker — the particle-function axis — is now **validated out of sample at
88%** on a fresh non-overlapping GUM slice (the in-sample fix was 57%→70%; see "Fresh-slice
re-validation" below). What were blockers are now build-robustness follow-ups: measuring
idiomatic-particle reliability on a slice that contains some, a second annotator on the
aspectual↔idiomatic boundary, and the closed-particle extraction filter.

**Closing step — naturalistic token-level dry-run (EXECUTED).** Extracted 209 real PV
occurrences from GUM (`extract_pvs.py`), sampled 80 for particle diversity, ran the token-level
typology (`run_corpus.py`, `results/corpus/corpus_typology.jsonl`). Findings:

- **Pipeline runs end-to-end on uncontrolled corpus text** (item 3 ✅ qualitatively). Output is
  healthy on naturalistic data: all three particle functions well-used (idiomatic 26 / spatial
  33 / aspectual 21), overall split 18/32/30 (non/partial/comp), `verb_contribution` genuinely
  graded (16 low / 16 mid / 48 high) — no central collapse. Sense is pinned by context.
- **Extraction noise ≈ 6%** (5/80): GUM `compound:prt` tags a few non-PVs (`be like`, `drive
  thru`, `go to`). → the full study needs a **closed-particle filter** (up/out/off/down/in/on/
  over/back/away/through/apart/around…). Cheap fix; flagged for the build.

## Blind token-level validation (EXECUTED) — first real agreement number

The validator independently annotated the GUM sample **blind** (model output hidden — an
anchoring-free protocol, not the verification-biased `score_corpus.py` ok/fix sheet), on both
decomposed axes at parallel 3-point granularity (`blind_validate.py`, `annotate.py`). n=74
scored (1 ambiguous excluded). Results (`results/corpus/corpus_blind_metrics.json`):

| axis | metric | value | read |
|---|---|---:|---|
| **verb sense** | Spearman (human ordinal ↔ model continuous `verb_contribution`) | **0.56** | **above** human ceiling (0.47); gradedness confirmed |
| verb sense | 3-way exact agreement | 69% | solid |
| **particle function** | 3-way exact agreement | **57%** | weak — the soft spot |
| derived **overall** | exact agreement | 61% | moderate |
| derived overall | quadratic-weighted κ | 0.52 | moderate |

- An **early-n optimism effect** is worth noting for the lead: at n=29 the overall read 79% /
  qwκ 0.79; the full n=74 settled to 61% / 0.52 as harder cases entered. The full number is the
  honest one — finishing the sheet mattered.
- The **verb / compositionality axis is validated.** Its rank-correlation against the model's
  continuous score (0.56) is *above* the human inter-annotator ceiling and *rose* with more
  data — the graded representation works on naturalistic token-level text.

### Why the particle axis underperforms — diagnosed, and it's fixable

The 57% is **not** mostly irreducible fuzziness; it concentrates in one failure mode. Of 32
particle disagreements, **17 have the model labeling the particle `idiomatic`** (9 where the
validator said *aspectual*, 8 where she said *spatial*). Reading the model's own reasons, it
argues *from* verb-bleaching *to* particle-idiomaticity — e.g. *stand up (for)*: "the literal
sense of **stand** is mostly lost **and** up is part of the idiom." That is **axis-bleed**: the
model collapses the particle label onto the verb's idiomaticity, violating the very
independence the decomposed representation exists to enforce (and which the type-level axis
check confirmed *is* a separate dimension). The aspectual category absorbs the damage — when
the validator says *aspectual*, the model agrees only 14/31 (45%), scattering into **both**
neighbors.

Two corollaries:
- It is **rubric/prompt-fixable**: instruct the model to judge the particle's function holding
  the verb's idiomaticity constant ("even if the verb's meaning has shifted, does the particle
  mark direction, or completion/result, or neither?"), ideally eliciting the particle label in
  a separate turn from the verb judgment so the two can't contaminate.
- A residual, smaller share (8 aspectual↔spatial swaps like *cut off / bring in / lay out*) is
  **genuine boundary fuzziness** — the spatial→aspectual continuum is gradient. For those, the
  honest stance mirrors compositionality itself: report the particle function **graded / with
  uncertainty**, not as a hard bucket.

**Bottom line:** the full study is **qualified-go**. Validated: the representation, the
gradedness, the verb axis at token level on real text. Required before scale-up: **one
particle-axis rubric iteration** (decouple it from the verb judgment; allow graded/uncertain
on the spatial–aspectual boundary), then a re-validation pass on a fresh GUM slice. The
closed-particle extraction filter (item 6) remains a cheap, flagged build task.

### Particle-axis fix (EXECUTED — decoupled prompt, now in `typology.py`)

> The A/B below was run in a since-removed `refine_particle.py`; the winning v2 prompt + schema
> are now the production `typology.py` `SYSTEM_TOKEN`/`SCHEMA`/`elicit` (the v2/v3 caches it
> produced remain under `results/corpus/`).

Acted on the diagnosis: re-ran the **same 74 items** with a **decoupled** prompt that (a)
analyses the particle *first*, in its own field, before the verb is mentioned, and (b)
explicitly forbids the bleed ("a bleached verb does **not** make the particle idiomatic; that
is the normal case"). Human gold fixed → clean A/B.

| prompt | particle 3-way agreement | bleed recovered | newly broken |
|---|---:|---:|---:|
| v1 (coupled, original) | 57% | — | — |
| **v2 (decoupled)** | **70% (+14)** | **9/17** | 7 |
| v3 (decoupled, softer aspectual/idiomatic tie-break) | 66% (+9) | 9/17 | 7 |

- **The decoupling fix is real and generalizable** — it was designed from the failure analysis
  and measured once (not fit to the labels). +14 points, and it recovers 9 of the 17 bleed
  cases directly.
- **The residual ~30% is irreducible boundary fuzz, not a prompt bug.** v3 *softened* the
  aspectual-vs-idiomatic rule and recovered **zero** of the 8 cases where the human said the
  particle was idiomatic — the model stably reads them as resultative/aspectual (*wind up* =
  "ended up filed", *take over* = "transfer of control"), a defensible linguistic call. The
  human and model are drawing a fuzzy line in slightly different places; more prompt-tuning
  against these same 74 single-annotator labels would be **overfitting**, not improvement.
- **The A/B above scored the particle axis only** — but the decoupled prompt re-elicits
  `verb_contribution` too, and it moved on **58/74 items** (mean |Δ| 0.18). Re-scoring **all
  axes** of v2 against the same blind gold (`corpus_typology_v2.jsonl` vs `corpus_blind.csv`)
  shows the decoupling improved every axis, not just the particle:

  | axis | metric | v1 (coupled) | v2 (decoupled) |
  |---|---|---:|---:|
  | particle function | 3-way agreement | 57% | **70%** |
  | verb sense | 3-way agreement | 69% | **77%** |
  | verb sense | Spearman vs continuous vc | 0.56 | **0.64** |
  | derived overall | agreement | 61% | **69%** |
  | derived overall | quadratic-weighted κ | 0.52 | **0.53** |

  So the earlier "v2 changed only the particle stats" was an artifact of what was *scored*, not
  what changed; decoupling the particle judgment also tightened the verb axis.
- **Net:** v2 is adopted as the token-level production prompt. The honest particle number is
  **~70%** pending confirmation on a *fresh* GUM slice (and, ideally, a second annotator on the
  aspectual↔idiomatic boundary — the one place a single annotator is least reliable).

### Fresh-slice re-validation (EXECUTED — `fresh_slice.py`) — the blocker is cleared

Ran the out-of-sample test the qualified-go verdict was waiting on: 50 GUM occurrences
**non-overlapping** with the original 80 (leftover of the same dev+test extraction; held out at
the item level — v2 was never tuned against them), v2 run blind, annotated blind on both axes
(`corpus_blind_fresh.csv`, n=50, **0 ambiguous**). Results (`corpus_blind_fresh_metrics.json`):

Both columns are **v2** (the in-sample column re-scores v2 on corpus 1 across all axes, so this
is a clean v2-vs-v2 generalization check, not the v1/v2 mix the older draft showed):

| axis | metric | v2 in-sample (corpus 1) | **v2 fresh (corpus 2)** | read |
|---|---|---:|---:|---|
| **particle function** | 3-way agreement | 70% | **88%** | **held — rose out of sample** |
| verb sense | 3-way agreement | 77% | 76% | held |
| verb sense | Spearman vs continuous vc | 0.64 | **0.41** | dipped below ceiling — range restriction (see below) |
| derived overall | agreement | 69% | 78% | improved |
| derived overall | quadratic-weighted κ | 0.53 | **0.70** | improved |

- **The decoupling fix generalizes.** 88% out of sample is the strong form of confirmation
  (the prompt never saw these items). **None of the 6 particle disagreements are the old
  axis-bleed pattern** — all are the spatial↔aspectual gradient (`build in`, `take over`,
  `mix in`, `shoot out`, `fuck off`) plus one `piss off` (human aspectual vs model idiomatic),
  i.e. the irreducible boundary we already flagged to report as graded. The bleed is gone.
- **Caveat 1 — the `idiomatic` particle category is effectively untested on this slice.** The
  annotator labeled **0/50** particles idiomatic (34 aspectual, 16 spatial); v2 produced 1. So
  the aspectual↔idiomatic edge barely surfaced. Two reads: it validates v2's "idiomatic = last
  resort" rule against the annotator's *own* behavior, but it also leaves idiomatic-particle
  reliability genuinely unmeasured. Idiomatic particles may simply be rare in running text; a
  slice enriched for them (or a second annotator) would close this.
- **Caveat 2 — the verb Spearman dip (0.41 < 0.47) is range restriction, not regression.** v2 on
  the wider-range corpus 1 is **0.64**; the drop is the fresh slice, not the prompt. The
  annotator labeled 36/50 verbs `literal`, leaving little spread for a rank statistic. All 12
  verb disagreements are **adjacent off-by-one** calls on the literal↔partly-bleached edge
  (`carry on`, `go in`, `take over`…); only `stick out` is a 2-step miss. The categorical reads
  (76% 3-way, **qwκ 0.70**) are the stable signal and both improved out of sample.
- **Verdict: GO.** The particle-axis blocker — reliability on a fresh slice — is cleared at 88%.
  Remaining items are build-robustness, not feasibility gates: (i) measure idiomatic-particle
  reliability on a slice that actually contains some; (ii) a second annotator on the
  aspectual↔idiomatic boundary; (iii) the closed-particle extraction filter.
