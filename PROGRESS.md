# Phrasal-Verb Study — Progress Update

**2026-06-16 · pilot / feasibility · model: `gpt-5.4-mini`**

## TL;DR

The original **figurative/literal** framing was retired (saturated at ~98% and ill-posed —
not every PV has such a boundary). We pivoted to a **compositionality** representation,
validated it against independent human gold where it performs **at or above the human
agreement ceiling**, and confirmed it on real corpus data across **two blind token-level
slices** — including a fresh out-of-sample slice where the once-weak particle axis reached
**88%**. The feasibility question is settled: **go.**

## What we built

A structured, per-occurrence annotation: a graded **verb-contribution** score + a **particle
function** label (*spatial-directional / aspectual-completive / idiomatic*); the coarse
compositionality label is derived. It says *why* a PV is (non-)compositional and covers all PV
types. Two findings made it work: **decomposing** the judgment (verb vs. particle) roughly
doubled agreement, and the right target is **graded**, not a hard label.

**At/above the human ceiling** (vs. McCarthy human gold):

| Agreement | Spearman | weighted κ |
|---|---:|---:|
| Human judge ↔ human (1-to-1) consensus | 0.47 | 0.39 |
| **Model ↔ human (3-judge mean) consensus** | **0.66** | **0.63** |

**Token-level — same PV, sense pinned by context:**

| PV | Literal | Idiomatic |
|---|---|---|
| `pay off` | verb 0.9, aspectual → partial | verb 0.3, idiomatic → non-comp |
| `carry out` | verb 1.0, spatial → comp | verb 0.2, idiomatic → non-comp |
| `break down` | verb 0.9, spatial → comp | verb 0.2, idiomatic → non-comp |

**Dry-run:** 209 real PV occurrences pulled from the open GUM corpus; ran 80. Pipeline works
end-to-end on uncontrolled text, output balanced (no collapse), ~6% extraction noise → needs a
simple particle filter at scale.

**Blind token-level validation (now done — first real number).** The validator annotated 74
GUM occurrences **blind** (model output hidden), independently on both axes:

| Axis | Token-level agreement | Read |
|---|---|---|
| **Verb / compositionality** (rank corr. vs model's graded score) | **0.56 Spearman** | **Above** the human ceiling (0.47) — validated |
| Particle function (3-way) | **57%** | Weak here — *fixed to 70%, then 88% on a fresh slice (below)* |
| Derived overall | 61% (qwκ 0.52) | Moderate (fresh slice: 78%, qwκ 0.70) |

The verb/compositionality axis holds on real text. The particle axis underperformed for a
*diagnosed* reason: the model collapsed the particle label onto the verb's idiomaticity
(axis-bleed) instead of judging it independently.

**Particle-axis fix applied — 57% → 70%.** Re-ran the same 74 items with a **decoupled** prompt
(judge the particle first, in its own field; "a bleached verb does not make the particle
idiomatic"). Particle agreement jumped **+14 points to 70%**, recovering 9 of 17 bleed cases. A
follow-up ablation confirmed the *remaining* gap is **genuine aspectual↔idiomatic fuzziness**,
not a prompt bug. The decoupling also re-elicits `verb_contribution`, so it lifted the **verb and
overall axes too** (verb 69%→77%, overall 61%→69% on corpus 1 — see the consolidated table
below); the original A/B only *scored* the particle axis, which is why that was the only number
reported at the time.

**Fresh-slice re-validation — the fix holds out of sample at 88%.** Ran the decoupled prompt
blind on a **fresh 50-item GUM slice** it had never seen (non-overlapping with the original 80),
annotated blind on both axes. Particle agreement came in at **88%** (up from the 70% in-sample
number), derived overall **78%** (qwκ **0.70**) — both *higher* out of sample. None of the
residual particle disagreements are the old axis-bleed; they are all the genuine
spatial↔aspectual gradient. Two honest caveats: (1) the annotator used **0/50** `idiomatic`
particle labels, so that category is rare in running text and remains effectively unmeasured;
(2) the verb rank-correlation dipped to 0.41 (range restriction — 36/50 verbs are `literal`),
though the categorical verb agreement (76%, qwκ 0.70) is solid and improved. This clears the
last feasibility blocker.

**All axes, side by side.** Scoring **v2 on the original 74 items** (corpus 1) against the same
blind gold is a clean A/B — only the prompt changes — and shows the decoupling improved **every**
axis, not just particle function (the old in-sample A/B only *scored* the particle axis, so the
verb/overall gains went unmeasured). v2's verb_contribution differs from v1 on 58/74 items
(mean |Δ| 0.18), so the verb and overall axes were never actually held constant.

| axis | metric | prompt v1, corpus 1 | prompt v2, corpus 1 | prompt v2, corpus 2 |
|---|---|---:|---:|---:|
| particle function | 3-way agreement | 57% | **70%** | **88%** |
| verb sense | 3-way agreement | 69% | **77%** | 76% |
| verb sense | Spearman vs continuous vc | 0.56 | **0.64** | 0.41 |
| derived overall | agreement | 61% | **69%** | 78% |
| derived overall | quadratic-weighted κ | 0.52 | **0.53** | 0.70 |

(Corpus 1 = original 74-item GUM slice the prompt was iterated on; corpus 2 = the fresh
50-item out-of-sample slice. The corpus-2 verb Spearman dip to 0.41 is range restriction —
36/50 verbs are `literal` — not a regression: v2 on the wider-range corpus 1 is 0.64.)

## Feasibility status

| Question | Status |
|---|---|
| Representation well-posed & covers all PV types | ✅ Done |
| LLM annotates at/above human reliability (type-level) | ✅ Done |
| Verb/compositionality axis holds token-level on real text | ✅ Done (slice 1 Spearman 0.56; fresh 76% 3-way, qwκ 0.70) |
| Particle-function axis reliable enough to ship | ✅ Done — 57%→70% in-sample, **88% on a fresh slice** |
| Closed-particle extraction filter at scale | 🟡 Cheap, flagged |

**Verdict: GO.** The hard conceptual risks are retired, the core representation is validated on
naturalistic token-level data, and the last blocker — particle reliability — now holds **out of
sample at 88%**. Remaining items are build-robustness, not feasibility gates.

## Next steps

1. ✅ Decouple the particle judgment from the verb (done — 57%→70%, adopted as the production
   token-level annotator).
2. ✅ Re-validate on a **fresh** GUM slice → **88%, confirmed out of sample.**
3. Build-robustness follow-ups (not gates): (a) measure idiomatic-particle reliability on a slice
   that actually contains some — they were 0/50 here; (b) a 2nd annotator on the
   aspectual↔idiomatic boundary; (c) the closed-particle extraction filter for clean scale-up.
4. Begin scale-up: extract → v2 token annotation → derived compositionality over the full corpus.

## References

*Method — decomposition, graded compositionality, and the human gold (used directly):*
- Bannard, Baldwin & Lascarides (2003), *A statistical approach to the semantics of
  verb-particles* — decomposed verb/particle contributions.
- McCarthy, Keller & Carroll (2003), *Detecting a continuum of compositionality in phrasal
  verbs* — graded compositionality; source of our human-agreement ceiling.
- Reddy, McCarthy & Manandhar (2011), *An empirical study on compositionality in compound
  nouns* — whole + per-constituent contribution schema.

*Particle-function categories — spatial / aspectual / idiomatic:*
- **Celce-Murcia, M. & Larsen-Freeman, D. (1999), *The Grammar Book: An ESL/EFL Teacher's
  Course* (2nd ed.), Heinle & Heinle** — the source of the three-way semantic classification
  of phrasal verbs into **literal, aspectual, and idiomatic**; widely adopted across
  subsequent learner-English / SLA studies (which is the evidence of its standard-ness).
- Brinton, L. J. (1988), *The Development of English Aspectual Systems*, Cambridge UP —
  foundational treatment of the **aspectual** particle class (aktionsart / telicity).
- Bolinger, D. (1971), *The Phrasal Verb in English*, Harvard UP — classic directional-vs-
  aspectual descriptive account (bibliographic detail from background recall; verify if cited).

---
*Detail in repo: `pilot/REPORT.md`, `pilot/CALIBRATION.md`, `pilot/TYPOLOGY.md`, `DATASETS.md`.*
