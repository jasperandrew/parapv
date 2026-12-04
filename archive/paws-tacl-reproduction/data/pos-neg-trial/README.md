# Positive/negative paraphrase trial

The copied notebook compares positive demonstrations alone, four negative
examples once in the final user message, and the same four negatives in every
user message. With five positive demonstrations, the last condition repeats
the block six times. Both inherited target-specified wordings are used on six
known failures and six controls: 72 outputs. These are historical diagnostic
groups, not guarantees about the regenerated baseline's quality.

## Prepared inputs

- `negative-examples.csv`: exact saved sentence pairs, proposed error categories
  and explanations, and original artifact provenance. Two meaning-error pairs
  have existing human rejection labels. The two context-edit judgments and all
  new explanations are assistant curation, not new human annotations.
- `negative-example-review.csv`: a readable copy with blank `reviewer`,
  `review_decision`, and `review_notes` fields. Review decisions may be entered
  as `accept`, `reject`, or `uncertain`; the notebook does not use this sheet as
  an automatic gate. Inspect the examples before generating. If a candidate is
  unsuitable, revise the preparation specification and make a separate plan.
- `trial-plan.json`: fixed evaluation items/groups, ordered negative IDs,
  positive demonstration IDs, input hashes, and the historical model revision.
- `prompt-preview.json`: all six prompt layouts for the first evaluation item,
  as exact message lists **before** applying the model's chat template. This
  offline artifact has no tokenizer-based token counts. The notebook's dry run
  applies the real chat template and prints token counts.

From `tacl-repro`, reproduce the frozen inputs with:

```bash
python 5-paraphrase/prepare-pos-neg-trial.py
```

The command reads local artifacts only; no generation or API calls occur.
It preserves filled negative-review annotations when the example contents
are unchanged. `--output-dir PATH` prepares a separate plan. The notebook
rejects input hashes or positive selections that differ from the frozen plan.
The targets in negative examples may be separable: `escorts out` occurs as
`escorts Marcus out`, and is a valid construction despite lacking a single
literal span. Its omission explanation concerns the loss of “out”.

## Notebook use

Open `5-paraphrase/paraphrase-pos-neg-prompt.ipynb`. Copy this directory into
the Drive project as `pos-neg-trial/`, alongside `paws-final-repaired.jsonl`
and the corrected `target-specified-final-demos.csv`. Adjust the Drive project
path if necessary. The notebook is self-contained; it does not import repo
modules in Colab.

`DRY_RUN=True` previews all conditions for two items using only the tokenizer
(tokenizer files may be downloaded). Set `DRY_RUN_MAX=None` for all twelve.
The same five positive examples and their assistant answers appear in every
condition. Rejected outputs only occur in user messages, with explanations.
`NEGATIVE_CONDITIONS` can select any subset of the three conditions.

Switch `DRY_RUN=False` to generate on a CUDA runtime. Each execution starts a
new directory, with a manifest and append-only generation records; no cross-run
resume is offered. The baseline is newly generated using the same corrected
positive CSV as the interventions. The inherited P1 typo is intentionally
preserved so the negative intervention is the prompt change being compared.

## Review and analysis

After downloading the run directory, from `tacl-repro` run:

```bash
python 6-paraphrase-analysis/pos-neg-report.py /path/to/run
```

The default output is `RUN/analysis/pos-neg/`. It contains automatic locality
profiles, a per-output CSV, paired comparisons within each prompt wording and
diagnostic group, a Markdown report, and an analysis manifest. Missing,
failed, empty, unchanged, and token-limit outputs remain visible. Reaching
the output budget flags a possible truncation; it does not prove one.

Give reviewers only `blind-review.csv`, keeping `private-condition-map.csv`
separate. Mark `meaning_preserved`, `target_replaced`, and `usable` with `1`,
`0`, or `uncertain`. `target_replaced` requires an actual replacement rather
than retention or deletion; `usable` means grammatical and coherent. Rerun
the report to summarize paired improvements/regressions. Filled annotations
are preserved when source, target, and output match. Changes to annotated
outputs require a different analysis directory.

Do not use the generic multi-prompt report: its keys omit negative condition.
Surface locality is independent of semantic success. This purposive sample
supports diagnosis, not a statistical quality conclusion. Repetition changes
both placement and exposure count, so its effect cannot be attributed solely
to placement.
