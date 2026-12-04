# Compositionality Calibration

**Question:** before trusting *model-generated* compositionality ratings at scale, do the
model's judgments agree with **independent human gold** (no LLM in the loop)? This is the
circularity gate for the reframed task (3-way compositionality, replacing figurative/literal).

**Setup** (`pilot/calibration.py calibrate`): the model rates ~150 PV *forms* (McCarthy 116 ∪ Bannard 40,
deduped) on the 3-way scale **compositional / partially-compositional / non-compositional**.
No lexical examples appear in any prompt (so no gold labels leak). Gold:

- **Bannard et al. (2003)** — `majority` is already 3-way (fully-comp → compositional;
  particle-only/verb-only → partially; non-comp → non-comp). 40 VPCs.
- **McCarthy et al. (2003)** — graded mean 0–10; binned into terciles for a 3-way accuracy
  (`<3.33` non, `≤6.67` partial, else comp) and used continuously for rank correlation. 116 PVs.

Model: `gpt` (config `probe.model` = `gpt-5.4-mini-2026-03-17`).

## Two elicitation modes

- **holistic** — one overall 3-way judgment per PV.
- **decomposed** — two independent forced yes/no judgments (does the **verb** keep a literal
  meaning? does the **particle** keep a literal spatial/directional meaning?); the 3-way is
  **derived** from the count of literal parts (2 → comp, 1 → partial, 0 → non-comp). This
  mirrors how Bannard's gold was actually built and removes the central-tendency escape hatch.

## Result — decomposed nearly doubles agreement

| metric | holistic | **decomposed** |
|---|---:|---:|
| Bannard — exact 3-way acc | 35% | **60%** |
| Bannard — quadratic-weighted κ | 0.19 | **0.53** |
| Bannard — Spearman (ordinal) | 0.25 | **0.51** |
| McCarthy — exact 3-way acc | 55% | **60%** |
| McCarthy — quadratic-weighted κ | 0.34 | **0.63** |
| McCarthy — Spearman (ordinal) | 0.41 | **0.64** |
| McCarthy — Spearman vs 0–10 gold | 0.48 | **0.66** |

**Predicted-label marginals tell the story** (gold in brackets):

| set | holistic (non / part / comp) | decomposed | gold |
|---|---|---|---|
| Bannard | 1 / **32** / 7 | 9 / 12 / 19 | 10 / 9 / 21 |
| McCarthy | 7 / **95** / 14 | 33 / 36 / 47 | 27 / 52 / 37 |

- **Holistic collapses to the middle**: it labels 80% (Bannard) / 82% (McCarthy) of all items
  *partially-compositional*, recovering **0/10** non-comp (Bannard) and **4/27** (McCarthy).
  Its reasons reveal the mechanism — it always finds *some* conventional shade in the particle
  **and** *some* literal retention in the verb, so it hedges. "Within-one accuracy" is a
  meaningless ~98% because everything is adjacent to the middle.
- **The ordering signal was always there** (holistic Spearman vs the continuous 0–10 = 0.48);
  the failure was *commitment / thresholding*, not knowledge. Decomposition supplies the
  commitment and the marginals snap back toward gold.

## Caveats (real, and they bound the ceiling)

1. **Dominant-sense divergence.** Type-level rating asks for "the typical sense," but the
   model's dominant sense sometimes differs from the 2003 judges' (frequencies shifted; the
   judges anchored idiomaticity). E.g. the model reads `hang out`, `creep out`, `carry away`,
   `climb down` in their figurative sense (→ less compositional) where gold anchored a literal
   one. This is a property of *type-level* gold and argues for **token-level (in-context)**
   rating at scale, where the sense is pinned by the sentence.
2. **McCarthy middle is under-predicted by decomposed** (36 vs 52): the binary per-part test
   slightly over-commits to the poles relative to McCarthy's tercile midband. Bannard (whose
   gold was built the same decomposed way) matches almost exactly (12 vs 9).
3. **Tercile cutoffs for McCarthy are a modeling choice**; the rank correlations (κ-free) are
   the more robust read and they agree with the accuracy story.

## The human ceiling reframes the result (`pilot/calibration.py ceiling`)

McCarthy ships its three raw judge columns, so we can measure how well humans agree with
*each other* — the noise ceiling for any compositionality label.

| comparison | Spearman | tercile-exact (3-way) | quadratic-weighted κ |
|---|---:|---:|---:|
| human judge ↔ judge (mean of 3 pairwise) | 0.40 | 46% | 0.32 |
| human judge ↔ consensus-of-other-two (mean of 3) | 0.47 | 48% | 0.39 |
| **model (decomposed) ↔ consensus mean** | **0.66** | **60%** | **0.63** |

Two consequences:

1. **The model is at/above the human ceiling**, not below it. Decomposed model↔consensus
   agreement (0.66 / 60% / 0.63) *exceeds* human↔consensus (0.47 / 48% / 0.39). The holistic
   numbers (0.48 / 55% / 0.34) sit around the human ceiling; decomposition pushes past it.
2. **Compositionality has no crisp ground truth.** Humans agree only ~0.40 (Spearman) /
   ~48% (3-way) with each other. A single discrete label is fighting the phenomenon — the
   honest target is **graded, with uncertainty**, not a hard bucket.

## Takeaways / recommendation

- **Model compositionality is usable at scale *only if elicited by decomposition*** — per-part
  literal/idiomatic judgments, not a single overall rating. κ ≈ 0.53 (Bannard) / 0.63
  (McCarthy) and Spearman ≈ 0.66 vs graded human gold is a defensible calibration floor.
- The per-part booleans are also the right **primitive for all-PV coverage** (the scale-up
  requirement): the *partially-compositional* bucket falls out naturally for aspectual /
  degenerate-literal PVs that the old figurative/literal binary forced or mislabeled.
- **Next:** move calibration to **token-level** (rate a PV *in a sentence*, decomposed) to
  remove the dominant-sense confound — and that is exactly the format the large dataset needs.

## Artifacts
- `pilot/calibration.py calibrate` — `--mode holistic|decomposed`, `--score` (re-score cache, no API calls)
- `pilot/results/calibration/calibration_ratings_{holistic,decomposed}.jsonl` — per-PV ratings (+ reasons;
  decomposed also stores `verb_literal` / `particle_literal`)
- `pilot/results/calibration/calibration_metrics_{holistic,decomposed}.json` — full metrics + confusion +
  disagreement lists
