# Handoff

## Project

Build human-reviewed same-form phrasal-verb sentence pairs with different
senses and a clear compositional versus non-compositional contrast for
TransformerLens experiments. Dictionary- and model-derived material is only a
candidate source; human review remains the acceptance criterion.

Direct Qwen/Gemma generation had low strict-pair yield and lexical diversity.
The current direction is lemma-conditioned generation from a broader PV
inventory.

## TACL Section 5 PAWS paraphrase reproduction

The current reproduction workflow is in `tacl-repro/`:

1. `1-paws-pv-curate/1-paws-pv-curate.py` creates the raw curated PAWS PV pairs.
2. `2-paws-pv-prepare/2-paws-pv-prepare.py` reparses and orients them for the paraphrase task;
   `2-paws-pv-prepare/annotate-demo-review.py` is the resumable terminal reviewer for the two
   demonstration-candidate sheets.
3. `3-paws-validate/3-paws-validate.py` runs the Jev/GPT validation workflow, and
   `3-paws-validate/paws-validation-report.py` reports its pre-audit results.
4. `4-paraphrase/paraphrase.ipynb` is generation-only Colab code for
   `mistralai/Mistral-7B-Instruct-v0.1`.
5. `5-paraphrase-analysis/paraphrase-analysis.py` produces parser-assisted automatic metrics.
6. `6-transformerlens-mistral-smoke/transformerlens_mistral_smoke.ipynb` is a separate optional
   TransformerLens compatibility smoke test.

### Data and preparation status

- `tacl-repro/data/paws-all-pvs.jsonl` is the current raw curation: 3,665
  pairs. This is a current-corpus reproduction, not an exact replication of
  the paper's reported 3,452 pairs / 648 PVs.
- `tacl-repro/output/paws-all-pvs-prepared.jsonl` contains 3,665 oriented
  records; `preparation-exclusions.jsonl` is empty. Zero exclusions are
  expected with this staged curation because preparation rechecks the same
  target-PV orientation criterion.
- Prepared records retain the actual `source_sentence` and
  `reference_sentence`. `sentence1` and `sentence2` are compact orientation
  pointers (`source_sentence` or `reference_sentence`), not duplicate text.
  Original-order VPC and source-set/split/id columns were intentionally
  removed; `record_id` carries the latter provenance.
- Preparation computes `pv_only_paraphrase`: a conservative full-sentence
  test that all unchanged material matches and the only edit is the target PV
  replacement. It is required for target-specified demonstrations.

### Reviewed demonstration pools

The candidate sheets live in `tacl-repro/data/` and use the simple labels
`meaning_preserved` and `paraphrase_type`: 0 retained, 1 target-head-only,
2 other equivalent expression. Only `meaning_preserved=1` plus
`paraphrase_type=2` is accepted for reviewed demonstrations. In particular,
`gave up` -> `quit` is accepted; `broke down` -> `broke` is target-head-only.

- General candidate sheet: 100 sampled rows, 42 completed labels, 20 accepted.
- Target-specified (PV-only) sheet: 100 sampled rows, 44 completed labels,
  16 accepted.
- Finalized sets are `data/target-unspecified-final-demos.csv` (36 unique
  accepted rows from both sheets) and
  `data/target-specified-final-demos.csv` (16 accepted PV-only rows).

Regenerate these after more annotation:

```bash
python tacl-repro/2-paws-pv-prepare/2-paws-pv-prepare.py --out-dir tacl-repro/data \
  --finalize-demo-sets \
  --review-csv tacl-repro/data/demo-candidate-review.csv \
  --target-specified-review-csv tacl-repro/data/target-specified-demo-candidate-review.csv
```

The source notebook expects final-demo paths below its configured `OUTPUT_DIR`.
The workspace copies currently live under `tacl-repro/data/`, so copy them or
edit the two path settings in the Colab configuration before a new run.

### Generation and automatic analysis status

The notebook preserves the legacy task wording and uses Mistral's native chat
template. It does not encourage simplex verbs; the intervention is the
reviewed demonstration pool. Target-specified examples are full sentences
where only the target PV is changed. It supports raw versus reviewed pools,
PV-disjoint demonstrations, deterministic selection, resumable JSONL output,
and a `DRY_RUN` preview that prints rendered few-shot prompts without loading
the generator. The current default shot grid is 0/1/2/5; defer 10-shot runs
until the reviewed pool is larger.

`output/generations(1).jsonl` and its corresponding analysis outputs represent
a completed 4,800-generation run: 300 items x 2 prompt modes x 2 policies x
4 shot counts. `output/metrics-by-configuration.csv` is the automatic summary,
and `output/per_item_diagnostics.jsonl` contains per-generation parser
diagnostics. A smaller `output/generations.jsonl` (96 successful records) is
also present as a smoke/iteration run.

Analysis computes BERTScore F1 against the PAWS reference, UM (target PV
retained), SV (the target PV's own head verb alone), exact input copies, parser
failures, and ambiguous target heads occurring in a different output PV. Parse
failures and ambiguities are explicitly excluded from UM, SV, and BERTScore
denominators. BERTScore is explicitly `roberta-large`; the first analysis run
downloads its roughly 1.4-GB checkpoint. `environment.yml` now declares
`evaluate` and `bert-score` in addition to the existing Stanza dependency.

The analysis script currently also exports optional blind human-review sheets
by default; these are supplementary and are not needed for the paper-style
automatic analysis. Passing `--review-csv` instead writes reviewer-agreement
statistics.

## Existing Review Workflow

`pilot/annotate_open_generation.py` supports persistent terminal review of
generated pairs. Strict acceptance requires grammatical/sensical sentences,
the same VPC, different senses and compositionality, a transparent versus
non-compositional endpoint contrast, and surface-form agreement.

The worktree contains generated data and user changes. Do not reset or remove
unrelated files.
