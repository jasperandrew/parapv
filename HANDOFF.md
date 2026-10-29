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

### Jev validation status

`3-paws-validate/3-paws-validate.py` validated all 3,665 prepared PAWS-PV
pairs with Jev 1.13. The append-only results are
`output/paws-validation-all-jev.jsonl`; the current pre-audit report is
`output/paws-validation-pre-audit-report.md` (with a matching JSON summary).
There are 3,665 current successful judgments after deduplicating retried
requests.

- Jev judged 1,885 pairs meaning-preserved and 3,181 references usable.
- The derived strict task-eligible count is 1,090 (29.7%). This is not a
  fourth Jev judgment: it requires meaning preserved, reference usable, and
  `pv_handling=other_equivalent`.
- PV handling counts are 321 retained, 1,538 head-only, 1,337
  other-equivalent, and 469 changed/non-equivalently.
- Mean selected-label confidence is 76.3% for meaning, 84.4% for reference
  usability, and 84.2% for PV handling. The 68.6% overall value is a
  conservative mean of each record's *minimum* selected-label confidence,
  rather than an average of the three criterion means.
- The 50-item existing human-reviewed development comparison favored Jev over
  the GPT judge on this project-specific set: 68.0% semantic accuracy / 71.2%
  balanced accuracy / 81.2% PV-type accuracy for Jev, versus 62.0% / 67.1% /
  37.5% for GPT. These are agreement figures against project review labels,
  not gold labels for original PAWS-unlabeled instances.

The shared validator is `src/paws_judge.py`. Its Jev prompt and typed output
contract are documented in `3-paws-validate/jev-prompt-reference.md`. A
saved Jev `noul` answer is only P(Yes); the code derives Yes at `>= 0.5` and
uses the probability of the selected label for confidence. Do not treat those
values as calibrated without a human audit.

`data/paws-jev-calibration-audit.csv` is an unannotated 100-item public blind
sheet from the earlier all-decile audit design. The resumable blind terminal
annotator is `3-paws-validate/annotate-validation-audit.py`; it collects
meaning preservation, reference usability, and four-way PV handling without
showing model outputs.

The separate 30-item threshold-audit package has now been generated in
`data/paws-jev-threshold-audit-0.70-30.csv`, with a private map and manifest
alongside it. It has 15 deterministic samples in each of `[0.60, 0.70)` and
`[0.70, 0.80)`. Annotate only the public sheet:

```bash
python tacl-repro/3-paws-validate/annotate-validation-audit.py \
  tacl-repro/data/paws-jev-threshold-audit-0.70-30.csv --reviewer YOUR_ID
```

After all labels are complete, produce its private calibration report with:

```bash
python tacl-repro/3-paws-validate/paws-validation-report.py \
  tacl-repro/output/paws-validation-all-jev.jsonl \
  --threshold-audit-csv tacl-repro/data/paws-jev-threshold-audit-0.70-30.csv \
  --threshold-audit-private-map tacl-repro/data/paws-jev-threshold-audit-0.70-30-private-map.csv
```

The completed report is `output/paws-jev-threshold-audit-0.70-30-report.md`
(with matching JSON). This conditional 15/15 boundary analysis found strict
eligibility agreement of 78.6% (n=14 after one invalid-target-PV exclusion) in
`[0.60, 0.70)`, and 93.3% (n=15) in `[0.70, 0.80)`. It is not a corpus-wide
accuracy estimate and does not select the manual review threshold.

### Next task: boundary audit, GPT repair, and final report

Implement the following full plan before starting new API runs. PAWS itself
was built through word swapping and back-translation rather than a literal
generation prompt, so “same PAWS framing” means a neutral source-only
paraphrase instruction, not reproduction of a historical prompt.

#### 1. Boundary audit setup and annotation

- Extend the validation CLI/shared sampler with a threshold-audit mode.
- Select 30 successful, deduplicated Jev records deterministically: 15 with
  minimum selected-label confidence in `[0.60, 0.70)` and 15 in `[0.70, 0.80)`.
  Sort candidate records by `record_id` before seeded sampling, and fail
  clearly if either band has fewer than 15 candidates.
- Write separate artifacts, without touching the existing 100-item sheet:
  `paws-jev-threshold-audit-0.70-30.csv`,
  `paws-jev-threshold-audit-0.70-30-private-map.csv`, and a manifest recording
  the source-result hash, threshold, band width, seed, and counts.
- The public sheet must expose only opaque IDs, source/reference/PV text, and
  empty human labels. It must not include Jev labels, confidence, model, or
  record IDs. New labels are `meaning_preserved`, `reference_usable`, and
  explicit `pv_handling` strings: `retained`, `head_only`,
  `other_equivalent`, or `changed_non_equivalently`.
- Update `annotate-validation-audit.py` for these explicit labels while
  retaining compatibility with the existing numeric `paraphrase_type` sheet.
  Preserve terminal highlighting, resume state, back/skip/unclear/exit keys,
  immediate writes, and blindness to the private mapping.

#### 2. Calibration analysis

- Add a post-audit report command that joins the completed public sheet,
  private map, and original Jev results only after human annotation finishes.
- Validate one-to-one opaque-ID joins and reject incomplete or invalid labels.
- Derive human strict eligibility from the three human fields, using the same
  rule as the model: meaning yes, usable yes, and
  `pv_handling=other_equivalent`.
- Report separately for `[0.60, 0.70)` and `[0.70, 0.80)`: sample counts,
  confidence summaries, criterion-level Jev/human agreement, Jev versus
  human-derived strict eligibility, and unclear/ambiguous notes.
- Treat this as a conditional boundary analysis, not an unweighted estimate of
  corpus-wide accuracy; explain the fixed 15/15 stratified design. Do not
  automatically select a threshold. The user manually selects a review
  threshold after reading the report.

#### 3. GPT repair and Jev iteration

- Add a resumable repair runner using the OpenAI Responses API and
  `OPENAI_API_KEY`. Require `--model`; do not hard-code a model while quality,
  cost, and access are still undecided. Support optional reasoning settings and
  record the exact supplied configuration.
- Build the repair queue from the latest successful Jev rows with an explicit
  failure only: `meaning_preserved=No` or `reference_usable=No`. Do not queue
  otherwise usable pairs merely because their PV handling is retained or
  head-only, or because they are low confidence.
- For each queued source, use the fixed provisional prompt exactly:
  `Paraphrase the following sentence. Return only the paraphrase.` Then supply
  only the source sentence. Do not name the target PV, include the old
  reference, or provide Jev feedback. This prompt is a neutral PAWS-style
  approximation; the project lead confirmed that it must not add an explicit
  meaning-preservation instruction.
- Generate one candidate, validate it immediately with the same Jev 1.13
  rubric, then generate one fresh independent candidate with the identical
  prompt only if the first has another explicit meaning/usability failure.
  Do not use correction feedback on attempt two.
- Accept the first candidate with meaning preserved and a usable reference,
  regardless of PV-handling type. Once the manual threshold is chosen, flag
  otherwise accepted candidates below it for human review rather than
  regenerating them.
- Make output append-only and resumable by `(parent_record_id, attempt)`.
  Every candidate row must retain parent ID, source, original reference,
  candidate reference, target PV, attempt number, model/configuration, prompt
  hash, response ID, usage, generation status/error, full Jev result, and
  timestamps. Preserve API failures for inspection/retry.

#### 4. Final repaired corpus and report

- Materialize a final corpus that retains initially meaning-preserved/usable
  references, substitutes accepted repairs for explicit baseline failures, and
  excludes parent records still explicitly failing after two attempts. A
  low-confidence flag alone does not exclude a row.
- Preserve final-row provenance: parent record ID, original versus repaired
  status, repair attempt, original reference, selected final reference, GPT
  metadata, and Jev judgment.
- Produce Markdown and JSON final reports covering baseline queue size,
  first/second-attempt outcomes, accepted repairs, unresolved exclusions,
  review flags at the user-selected threshold, final corpus size and
  source-set coverage, and counts/percentages for all four PV-handling types.
- Do not claim a literal/idiomatic PV distribution. Mark it as explicitly
  deferred until a defensible labeling method is agreed.

#### Test and execution requirements

- Keep all TACL reproduction tests in `tacl-repro/test/`; do not place new
  test files beside implementation scripts.
- Unit-test deterministic balanced sampling, threshold bounds, deduplication,
  manifests, and the absence of model data in public sheets.
- Test new and legacy audit-label schemas; test audit joins, validation, and
  per-band reporting.
- Mock GPT and Jev for first-pass acceptance, second-pass retry, exhausted
  repairs, API-error preservation, resume behavior, and final-corpus selection.
- Add dry-run modes for audit export and repair queue selection that make no
  API calls.
- The GPT model is deliberately deferred to invocation time. The confidence
  threshold is deliberately manually selected after the 30-item audit.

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
