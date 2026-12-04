# Paraphrase-substitution probe — does the model understand PV meaning?

A direct quiz: show the model a phrasal verb used in a specific sense in a sentence, plus
several single-verb **rewrites**, and have it rate (0–100) how well each **preserves the
in-context meaning**. This is the substitution-similarity idea (Bannard / McCarthy / Lin) turned
into a graded comprehension test. Script: `pilot/paraphrase.py` (`generate` / `validate` /
`evaluate`). Basic test = **10 items** (lead's call).

## Item design (multi-sense-led, per the design discussion)

Each of the 10 curated items (`data/paraphrase_seeds.yaml`) is a **polysemous** PV in a context
that selects one sense, spanning literal → idiomatic. Per item, candidates are tagged by role:

| role | what it is | what it tests |
|---|---|---|
| **correct** | a verb that preserves the PV's sense *here* | the target |
| **wrong-sense** | a correct paraphrase of a *different* sense of the **same** PV (`kiss` for *make out*, right elsewhere, wrong here) | contextual **sense resolution** — the real PV test |
| **topical** | same-topic verb with a clearly different meaning (`refinanced` for *paid off the loan*) | robustness to shallow **lexical-overlap** heuristics |

The `wrong-sense` distractor is the one that makes this a *PV* test rather than a vocabulary
test: rejecting it requires having resolved the sense from context. The mix is config-driven
(`config.yaml paraphrase.distractor_types`) — `[wrong-sense, topical]` (hybrid, default),
`[topical, topical]` (pure synonym-vs-distractor, the lead's original example), or
`[wrong-sense, wrong-sense]` (pure multi-sense).

## Flow

1. **generate** (LLM) — proposes the correct rewrite + the configured distractors for each seed;
   writes `results/paraphrase/paraphrase_candidates.jsonl` + a human sheet
   `paraphrase_validation.csv`.
2. **validate** (HUMAN, no API) — the validator marks `human_preserves (y/n)` per candidate; the
   script derives gold and flags any item without exactly one preserved. **Gold is human-set**
   (the project's no-LLM-gold rule); generation only proposes.
3. **evaluate** (LLM) — quiz the model-under-study: rewrites shown shuffled & unlabeled-by-role,
   rate each 0–100. Metrics: **top-1 accuracy** (correct rated strictly highest), **mean margin**
   (best correct − best distractor), **mean score by role**, and **fooling rate by distractor
   type** (which distractor kind beats the correct — the key analysis).

## Notes / caveats

- **Generation needs a tight topical distractor.** Asked for "topically related but wrong," the
  model tends to emit a near-synonym that actually preserves meaning (`settled` for *pay off*,
  `train` for *work out*, `collect` for *pick up*). The prompt forbids synonyms and demands a
  same-domain *meaning-changing* verb; a few lexical items still resist it and are caught at
  validation (mark them `y` → the item flags as >1 preserved → regenerate that distractor or
  swap the seed). `work out`/`train` and `pick up`/`collect` are the known stubborn ones.
- **carry off** (succeed-with-style) is hard to capture in one verb — the correct rewrite drifts
  to a plain `deliver`/`present`; consider replacing this seed if validation finds it muddy.
- **Circularity:** generation and evaluation use the same model id (`gpt`), but gold is human and
  the seeds are hand-authored, so the measured quantity (evaluate vs human gold) is independent of
  the model's own generation. A stronger separate generator would further reduce the risk.
## Result (n=10, human-validated gold)

Model `gpt` rates the correct paraphrase strictly highest on **all 10** items (**top-1 100%**,
mean margin 64.8). The two distractor types are *not* equally hard — exactly the split the
design targets:

| candidate type | mean score (0–100) |
|---|---|
| correct | 97.1 |
| **topical** | **30.3** (high variance: `run up`→charge 80, `turn out`→perform 78) |
| wrong-sense | 2.7 |

- **wrong-sense is saturated** (~2.7): choosing a verb that fits a *different sense of the same
  PV* never tempts the model — contextual sense resolution is effectively solved here.
- **topical is the live axis** (~30, high variance): same-domain meaning-changing verbs draw real
  credit on several items even though none beat the correct one (fooling rate 0%). The residual
  difficulty is **topical-overlap robustness**, not sense disambiguation — so the topical
  distractor is the one worth scaling up.

Caveat: n=10, and generate/evaluate share the model id (gold is human, so the measurement is
still independent of the model's own generation).
