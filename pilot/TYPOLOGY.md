# PV Compositionality Representation: decomposed + particle-function typology

The chosen output scheme (lead's call, after the 3-way calibration), replacing the
figurative/literal binary **and** the flat 3-way label. Per phrasal-verb **occurrence** the
model emits a structured representation; any discrete bucket is a *derived* view.

```
verb_contribution : 0.0–1.0   graded — how fully the VERB keeps its own literal meaning
particle_function : spatial-directional | aspectual-completive | idiomatic
overall           : DERIVED 3-way (coarse view only; the structure is the product)
```

- **spatial-directional** — particle = literal direction/path/position (`out` = outward/away).
- **aspectual-completive** — particle marks aspect/Aktionsart: completion, result, intensification,
  continuation (the `up` of *eat up*). Not a literal direction. *This is the bucket the
  figurative/literal binary had no home for.*
- **idiomatic** — conventionalized, not recoverable as direction or regular aspect.

Implementation: `pilot/typology.py` (`validate`, `token-demo`; `validate --score`). Model = `gpt` (config
`probe.model`).

## Why this scheme (evidence chain — see `CALIBRATION.md`)

1. **Decomposition** (verb axis + particle axis) put model↔human agreement *above* the human
   ceiling, where a single holistic rating collapsed to the middle.
2. **Graded, not discrete** — humans agree only ~0.40 Spearman / ~48% on a 3-way bucketing,
   so a hard label fights the phenomenon; `verb_contribution` keeps the gradient.
3. **Particle typology says *why*** a PV is (non)compositional and covers all PVs — the
   "works for every PV" requirement — and is the steerable handle for the down-the-line work.

## Validation — per axis, vs independent human gold

Bannard ships per-constituent entailment fractions, so each axis is checked separately
(n=40); McCarthy gives the graded overall (n=116). Human ceiling: judge↔consensus
Spearman ≈ 0.47, qwκ ≈ 0.39.

| axis | gold | Spearman | read |
|---|---|---:|---|
| `verb_contribution` | Bannard `verb_entails_frac` | **0.459** | at the human ceiling |
| `particle_function` (idiom<aspect<spatial) | Bannard `part_entails_frac` | **0.356** | real but weaker — the harder axis |
| derived overall | McCarthy graded mean | **0.535** | above ceiling (qwκ 0.482, exact-3way 56%) |

`particle_function` distribution on Bannard: spatial 23 / aspectual 13 / idiomatic 4 — uses
all three, no collapse. The particle axis is the weakest link (aspectual↔idiomatic is a fine
distinction) and the prime candidate for refinement.

> Note: the typology's *derived* 3-way (McCarthy Spearman 0.535) is slightly below the plain
> decomposed-binary mode (0.636) **by construction** — `derive_overall` treats aspectual
> particles as non-literal, a deliberately lossy projection. The derived bucket is a sanity
> view, not the product; the structured rep + the per-axis validation above are.

## Token-level demo — the real payoff (`results/typology/typology_token_demo.json`)

Same PV, literal vs idiomatic sentence → the structure diverges, and context **pins the sense**
(removing the dominant-sense confound that caps type-level rating):

| PV | literal sentence | idiomatic sentence |
|---|---|---|
| `pay off` | vc 0.9, aspectual → partial | vc 0.3, idiomatic → non-comp |
| `carry out` | vc 1.0, spatial → comp | vc 0.2, idiomatic → non-comp |
| `break down` | vc 0.9, spatial → comp | vc 0.2, idiomatic → non-comp |
| `wipe out` | vc 0.9, spatial → comp | vc 0.6, aspectual → partial |

It also makes linguistically correct fine calls unprompted: idiomatic *pay off the mortgage*
and *wipe out the reserve* are tagged **aspectual-completive** (settled/eliminated-completely),
not idiom. The graded `verb_contribution` (1.0→0.2) is the signal a discrete label discards.

## Is the particle typology independent of compositionality, or a relabel? (`typology.py axis-check`)

Tested on the cached ratings (no API). **Verdict: correlated but partially orthogonal — a
real carve of the particle's usage space, not a renaming of comp/partial/non.**

- **Same particle → multiple functions.** 7/10 particle lexemes take ≥2 functions; `up`/`off`/
  `out`/`down`/`over`/`on` each take all three (e.g. `up`: spatial in *look up*, aspectual in
  *rack up*, idiomatic in *cock up*). Compositionality is a property of the *whole* PV, so a
  relabel of comp could never split a single particle across categories. The function is a
  property of the particle's **use**, varying by verb/sense.
- **Each function is not a comp band.** McCarthy overall comp (0–10) by function:
  spatial mean 6.54 (sd 1.98, [1.5,10]), aspectual 5.02 (1.80, [1.0,8.3]), idiomatic 4.04
  (1.79, [0.7,7.7]). Monotonic means (Spearman with comp = **0.48**) but ranges overlap
  almost fully and within-function spread (~1.8) exceeds the between-function gaps (~1.3).
  A pure relabel would give Spearman ≈ 0.9; 0.48 ≈ what one human judge predicts the consensus.

So compositionality = *how much* is predictable (ordinal); particle_function = *what kind* of
contribution and *where* the opacity sits (categorical). Marginal value concentrates in the
**aspectual class** (which the figurative/literal binary cannot represent) and in **syntactic
predictions** the scalar can't make (spatial → PP-paraphrase & directional modification;
aspectual → telicity/completion; idiomatic → fixed) — the actionable handle for steering.

## Where this leaves the design

- **Scheme is validated and works token-level.** It is graded, decomposed, explanatory, and
  covers all PV types — meeting the "works for every PV" scale-up requirement.
- **Token-level is the format for the large dataset** and is cleaner than type-level (sense
  pinned by context). The classic type-level gold (Bannard/McCarthy) remains the calibration
  anchor; PARSEME / Tu&Roth sentences give naturalistic token contexts.
- **Next refinement target:** the `particle_function` axis (aspectual↔idiomatic boundary). A
  small human-labeled particle-function set, or a tighter rubric/few-shot, would lift the 0.356.

## Artifacts
- `pilot/typology.py` · `pilot/calibration.py ceiling`
- `pilot/results/typology/typology_ratings_type.jsonl` — per-PV structured ratings (+ per-part analyses)
- `pilot/results/typology/typology_metrics.json` — per-axis validation
- `pilot/results/typology/typology_token_demo.json` — token-level minimal-pair demo
