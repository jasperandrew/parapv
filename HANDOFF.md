# Handoff

## Project

Build human-reviewed same-form phrasal-verb sentence pairs with different
senses and a clear compositional versus non-compositional contrast for
TransformerLens experiments. Dictionary- and model-derived material is only a
candidate source; human review remains the acceptance criterion.

Direct Qwen/Gemma generation had low strict-pair yield and lexical diversity.
The current direction is lemma-conditioned generation from a broader PV
inventory.

## Latest session overview (2026-11-05–06)

Prepared and ran a multi-prompt Mistral pilot to investigate prompt-sensitive
instability. The user ran a 10-item smoke test and then a 50-item pilot;
the latter produced all 600 expected generations. Three user-authored prompt
formats are crossed with two target modes and 0/5 reviewed demonstrations.
Five-shot outputs converge strongly in wording, but task-outcome stability
improvements are modest and not statistically established in this sample.
P2 has a zero-shot annotation problem; P3 can omit information, so no best
prompt or full-corpus configuration has been selected.

Implemented explicit exclusions in the existing final-materialization command;
the current corpus has 3,494 rows after 13 exclusions. Analysis-time exclusions
were removed at the user's request. Added repeatable surface and task-outcome
comparison scripts and saved the pilot reports. The consolidated session
section below records current paths, commands, findings, user preferences,
and remaining decisions; it supersedes the earlier pilot preparation notes.

## TACL Section 5 PAWS paraphrase reproduction

The current reproduction workflow is in `tacl-repro/`:

1. `1-paws-pv-curate/1-paws-pv-curate.py` creates the raw curated PAWS PV pairs.
2. `2-paws-pv-prepare/2-paws-pv-prepare.py` reparses and orients them for the paraphrase task;
   `2-paws-pv-prepare/annotate-demo-review.py` is the resumable terminal reviewer for the two
   demonstration-candidate sheets.
3. `3-paws-validate/3-paws-validate.py` runs the Jev/GPT validation workflow, and
   `3-paws-validate/paws-validation-report.py` reports its pre-audit results.
4. `4-paws-repair/4-paws-repair.py` repairs rejected pairs and materializes the
   final corpus, with explicit instance exclusions.
5. `5-paraphrase/` contains the original and multi-prompt generation-only Colab
   notebooks for `mistralai/Mistral-7B-Instruct-v0.1`.
6. `6-paraphrase-analysis/` contains automatic metrics, prompt-variation reports,
   and task-outcome stability analysis.
7. `7-transformerlens-mistral-smoke/transformerlens_mistral_smoke.ipynb` is a
   separate optional TransformerLens compatibility smoke test.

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

The multi-prompt notebook expects demo CSVs directly under its Drive
`PROJECT_PATH`. Workspace copies live under `tacl-repro/data/`; copy them or
edit the configured paths before a new run.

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

### Completed: repair, final corpus, and remaining audit

The repair workflow is implemented in `4-paws-repair/4-paws-repair.py` and
`src/paws_repair.py`, with tests in `test/test_paws_repair.py`. It is
append-only and resumable by parent record and attempt. Repair candidates use
the fixed neutral source-only prompt `Paraphrase the following sentence. Return
only the paraphrase.`; Jev validates each candidate immediately. A candidate
is accepted only when Jev returns both `meaning_preserved=true` and
`reference_usable=true`. This usability label is the project's grammaticality
and reference-quality criterion.

The initial full repair used `gpt-6.1-terra` with `reasoning.effort="none"`.
It accepted 1,526 repairs (1,452 on the first attempt and 74 on the second).
A focused follow-up used `gpt-6.1-sol` with medium reasoning only for prior
Terra exhaustions and low-confidence accepted repairs. The final-selection
policy deliberately uses Sol only to recover a parent where Terra did not
produce an accepted repair; it does not silently replace accepted Terra
repairs with a different model's output. This avoids treating the models as
interchangeable while retaining useful recoveries.

The final materialization is
`output/paws-final-repaired.jsonl`; its companion report is
`output/paws-final-repaired-report.md` (and `.json`), and unresolved parents
are preserved in `output/paws-final-repaired-unresolved.jsonl`. Every one of
the 3,507 pairs before manual input exclusions had a successful Jev judgment
with meaning preservation and reference usability both true. The current
materialization has 3,494 pairs after 13 explicit input exclusions (see the
session overview below). For original rows this is the baseline
judgment; for repaired rows it is the immediate post-generation judgment.
The 158 parents that still lacked an accepted repair were excluded.

`uncalibrated_confidence` is the minimum of Jev's selected-label confidence
for meaning, usability, and PV handling. It is metadata only, not an
acceptance gate: there were 1,418 `<0.70` flags before manual exclusions,
and 1,408 remain in the current 3,494-row corpus. These
values must not be interpreted as calibrated probabilities or as a request to
manually inspect every flagged row.

A blinded, reproducible 100-item audit package was generated from the
pre-exclusion 3,507-row corpus for a manageable human quality check. It has
not been regenerated for the 3,494-row materialization. The public sheet
contains only text, target PV, opaque IDs, and blank human labels; it is compatible with the existing terminal
annotator. The private map is required only after annotation and must remain
separate during review.

- Public sheet: `data/paws-final-repaired-audit-100.csv`
- Private provenance map: `data/paws-final-repaired-audit-100-private-map.csv`
- Sampling manifest: `data/paws-final-repaired-audit-100-manifest.json`
- Design: 20/25 original high/low-confidence, 20/25 Terra-repair
  high/low-confidence, and 5/5 Sol-repair high/low-confidence rows; seed
  `20261030`.

Annotate the public sheet in place (the annotator is resumable):

```bash
python tacl-repro/3-paws-validate/annotate-validation-audit.py \
  tacl-repro/data/paws-final-repaired-audit-100.csv --reviewer YOUR_ID
```

Do not describe the resulting set as gold without this audit. The appropriate
description now is an automatically validated/repaired PAWS-derived corpus,
with explicit per-row provenance and a blinded human audit pending. A new
post-audit analysis command will still be needed to join the completed public
sheet to its private map and estimate error by source/confidence stratum.

## Paraphrase-dataset scouting tangent (2026-11-05)

ParaAMR, ParaNMT-50M, and ParaSCI were evaluated as possible higher-quality
candidate sources than PAWS. None provides a public, item-level
human-validated paraphrase subset. Their paper-level human evaluations are
aggregate studies, not labels distributed with the corpus. Therefore, none is
a source of ready-made gold references for this project: a source PV plus its
paired paraphrase is only a *candidate pair* until project review accepts it.

- **ParaAMR:** the maintained release is only `ParaAMR_small.zip` (177,410
  source records with lists of generated paraphrases), not the paper's full
  15.5M-source corpus. Each candidate carries GPT-2 perplexity, but no human
  labels. The paper reports a 300-pair, 3-MTurker evaluation, but those
  judgements are not released. Its several paraphrases per source make it
  plausible for a small PV-mining pilot; it is CC BY-NC.
- **ParaNMT-50M:** the official full and 5.3M processed downloads are
  available. The reported manual study is a 500-pair stratified evaluation of
  its automatic paraphrase score, not a released manually-labelled subset.
  The top score band is a reasonable automatic prefilter, but not gold.
- **ParaSCI:** the public GitHub source/target files are available, but its
  "Gold Size" denotes automatic BERTScore/length-ratio filtering, not human
  labels. Its human evaluation is aggregate only. Direct inspection found
  many fragments and radically divergent/noisy pairs; moreover, its
  scientific register is unlikely to yield the desired idiomatic PV cases.
  Do not prioritize it for main-corpus mining.
- **ParaFusion:** no verified public dataset artifact was found; omit it from
  current plans unless the authors provide a release.

If a new corpus is used, filter its **source** sentences for target PVs, take
the accompanying paraphrase(s) as candidate references, and apply the same
meaning/usability/PV-handling plus human-review workflow as for PAWS. Do not
state that the Jev-accepted PAWS corpus is human-reviewed or gold: its blinded
human audit is still pending.

## Multi-prompt robustness pilot (session 2026-11-05–06)

### Objective and implementation decisions

The purpose is to control for prompt-sensitive instability and determine
whether equivalent task formulations change the experimental findings. It is
**not** to collect more paraphrases. Earlier discussion of "useful
multiplicity" is superseded by this clarification. Compare individual prompt
pairs and task outcomes, not only the number of distinct output strings.

The current notebook is `5-paraphrase/paraphrase-multi-prompt.ipynb`; the
original single-template notebook remains at `5-paraphrase/paraphrase.ipynb`.
The user wants the new notebook essentially identical to the original except
for final-data paths/schema mapping and multiple prompts. In particular:

- Read the final repaired corpus; do not load `paws-all-pvs-prepared.jsonl`.
  Map `parent_record_id` to `record_id` and `selected_reference_sentence` to
  `reference_sentence` for the generation code.
- Read reviewed demonstration sentences/references directly from the two
  finalized demo CSVs; resolve PV lemma metadata from the final corpus.
  The finalized target-specified CSV establishes the PV-only demonstration
  pool. Do not substitute repaired references for reviewed demo answers.
- Assume finalized data are as expected. Do not revalidate dataset acceptance,
  duplicate IDs, or review labels in the notebook.
- Define three complete prompts per mode directly in `TASK_TEMPLATES`.
  The user has filled all six templates in. Do not generate variants by
  paraphrasing instructions or assembling/reordering bullets automatically.
- User-approved formats are instruction-first with labels (P1), input-first
  with labels (P2), and input-first without the same field labels/output cue
  (P3). P3's omission of those labels is intentional. Preserve their texts.
- Keep the same sampled items, decoding settings, and demonstration IDs/order
  across variants. Apply each variant to demonstration turns and the final
  query. Use the original seeded hash ordering and take MAX_ITEMS; no added
  source deduplication or global demonstration exclusions.
- Retain the original generation/resume behavior, with prompt variant added
  to the iteration/resume key. Do not add manifest guards or a new retry
  policy. The single policy must be a tuple: `('complex_only',)`.
- Use Mistral's native chat template. One initial `<s>` and `</s>` after each
  demonstration answer are expected. Tokenizing its rendered string now uses
  `add_special_tokens=False` to avoid a second BOS token. The user corrected
  a literal `\Paraphrase` typo in P2 to a newline.
- Each `generate()` call creates a new folder directly under `output/`:
  `<RUN_NAME>-s<SEED>-n<MAX_ITEMS>-<UTC timestamp>/`. The timestamp has no dot.
  Dry-run previews do not create generation folders. Results and the runtime
  manifest go inside the run folder.

The notebook file's live defaults are not the executed run's configuration:
the completed pilot used seed **42**. Use the saved runtime manifests as the
source of truth. The current local notebook still names its Drive input
`paws-final-repaired-filtered.jsonl`; the local 3,494-row materialization is
`output/paws-final-repaired.jsonl`. Copy the current materialization to Drive
under the configured name or update DATA_PATH before a new run.

`data/paws-multi-prompt-pilot-50-plan.json` is an obsolete initial offline
plan (seed 20261105, blank prompt slots). It is not the manifest for either
completed run.

### Input exclusions and current corpus

Input issues belong in `data/paws-exclusions.csv` as
`parent_record_id,reason`; do not manually delete records from repair logs or
raw generation files. The existing
`4-paws-repair/4-paws-repair.py --materialize-final` command was extended with
`--exclusions-csv`. No separate compilation/filtering command is needed, and
materialization makes no API calls. Reports record exclusion IDs/reasons and
the CSV hash; custom output names get correspondingly named companion reports.

The user expanded the log to **13 exclusions**: four `received up`
extractions and nine `wrote in`-a-publication extractions. The current
`output/paws-final-repaired.jsonl` has **3,494 rows** (1,843 original,
1,522 Terra repairs, 129 Sol recoveries), 1,408 confidence flags, and 158
unresolved parents. The earlier 3,507-row count was before these exclusions;
the intermediate 3,506-row filtered copy is no longer the current local set.

Recompile from the workspace root with:

```bash
python tacl-repro/4-paws-repair/4-paws-repair.py \
  tacl-repro/output/paws-validation-all-jev.jsonl \
  --materialize-final \
  --terra-results tacl-repro/output/paws-repairs-gpt-6.1-terra-none.jsonl \
  --sol-results tacl-repro/output/paws-repairs-followup-805-gpt-6.1-sol-medium.jsonl \
  --exclusions-csv tacl-repro/data/paws-exclusions.csv \
  --final-output tacl-repro/output/paws-final-repaired.jsonl
```

Apply exclusions **only at materialization**, before the notebook's seeded
selection. The next eligible item fills a removed slot. At the user's request,
`--exclusions-csv` was removed from both analysis commands: analyze every
instance in the saved run manifest. Do not reintroduce analysis-time filtering.
The repair README describes an optional separately named filtered copy; the
command above reproduces the current canonical local file.

### Completed runs and integrity checks

- Mini-run: `output/multi-prompt-pilot-s42-n10-20261106T015740388815Z/`:
  10 items × 3 prompts × 2 target modes × 0/5 reviewed shots = 120 outputs.
  This used the earlier pre-exclusion corpus and exposed invalid targets.
- Pilot: `output/multi-prompt-pilot-s42-n50-20261106T023026841306Z/`:
  **50 items × 3 prompts × 2 target modes × 0/5 reviewed shots = 600 outputs**.
  Model: `mistralai/Mistral-7B-Instruct-v0.1`; greedy decoding; 96-token limit;
  native chat template; 4-bit NF4 loading on a Colab NVIDIA L4.

Both completed with all expected configurations and no recorded generation
errors or duplicate keys. The 50-item run's corpus hash matches the current
3,494-row materialization; all 13 excluded IDs are absent. Source/reference
texts, seeded selection, demo CSV hashes, and matched/PV-disjoint demonstration
selection were checked. The run's `analysis/run-integrity.json` records these
checks. No full-corpus generation has been run or agreed this session.

### Repeatable analyses and findings

`6-paraphrase-analysis/multi-prompt-report.py` uses the standard library and
accepts a run directory, writing `analysis/` by default:

```bash
python tacl-repro/6-paraphrase-analysis/multi-prompt-report.py \
  tacl-repro/output/multi-prompt-pilot-s42-n50-20261106T023026841306Z
```

It writes `prompt-variation.md`, pairwise counts/distances, a case/punctuation
sensitivity check, per-prompt profiles, agreement patterns, per-item distances,
and an aligned human-review CSV. It records input/script hashes and preserves
review annotations when aligned outputs are unchanged. Explicit results,
manifest, and output-dir arguments remain supported. Methods are documented in
`6-paraphrase-analysis/README.md`.

Paired output-string differences in the 50-item pilot:

| Mode | Shots | P1 vs P2 differ | P1 vs P3 differ | P2 vs P3 differ | Mean distinct strings / 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unspecified | 0 | 45/50 | 49/50 | 45/50 | 2.78 |
| Unspecified | 5 | 23/50 | 34/50 | 28/50 | 1.98 |
| Specified | 0 | 35/50 | 42/50 | 44/50 | 2.52 |
| Specified | 5 | 24/50 | 23/50 | 18/50 | 1.74 |

Five-shot demonstrations markedly reduce the magnitude of surface variation:
mean pairwise token distances fall from 0.150–0.358 at zero shots to
0.037–0.115 at five shots. This is descriptive evidence about wording, not a
semantic equivalence result. All three outputs are identical for 22/50
specified five-shot items and 14/50 unspecified five-shot items.

To examine task outcomes, added
`6-paraphrase-analysis/prompt-outcome-stability.py`. It runs the existing
Stanza classifier on CPU with cached models, without API calls or BERTScore:

```bash
/home/jasper/.conda/envs/pv/bin/python \
  tacl-repro/6-paraphrase-analysis/prompt-outcome-stability.py \
  tacl-repro/output/multi-prompt-pilot-s42-n50-20261106T023026841306Z
```

`--diagnostics PATH` can reuse corresponding parser diagnostics. Outputs are
in `analysis/task-outcomes/`, including `outcome-stability.md`, per-prompt
UM/SV counts, paired comparisons, and aligned outputs. Outcomes are retained,
head-only, and other expression; parse failures/ambiguities are unresolved.

| Mode | Zero-shot items with category disagreement | Five-shot items with category disagreement |
| --- | ---: | ---: |
| Unspecified | 11/50 | 8/50 |
| Specified | 8/50 | 4/49 |

One specified five-shot output has an ambiguous target head in another PV.
Paired complete-case McNemar tests give p=.581 (unspecified, n=50) and p=.388
(specified, n=49); paired instance-bootstrap intervals include zero. The pilot
therefore does not statistically establish a reduction in categorical prompt
sensitivity. Real residual switches include `opened up` -> `established` vs
head-only `opened`; `meets up` -> `connects with` vs `meets with`; and
`filling in` retained vs replaced with `replacing`.

### Qualitative interpretation, caveats, and open decisions

The user's qualitative impression is P2 worse and P3 better. There is specific
evidence for P2's response-format weakness: it adds Phrasal Verb/Paraphrase
annotations in **5/50 specified zero-shot outputs**, versus none for P1/P3.
P3 often reads more cleanly, but sometimes omits source information (the
Maitland date, the opening of skin pores, or the ticket-taking action). No
consistently best prompt has been established. Eleven exact input copies
occurred in the pilot: eight specified five-shot and three unspecified
five-shot outputs. Generation status `ok` is not a quality judgment.

`other_expression` only means the parser did not find the target/head in the
specified way. It does not establish a valid equivalent replacement: deletion
of a target-bearing clause can receive this label. There has been no exhaustive
semantic/usability review of the 600 outputs and no pilot BERTScore run.

Additional input problems were saved in `analysis/input-review-candidates.csv`
without automatically changing the exclusions log. The clearest is
`unlabeled_final:train:299605`: `appoint up` incorrectly links `appoint` with
`runners-up`. Others concern incomplete/prepositional targets and scrambled
source sentences. `analysis/task-outcomes/classification-review-notes.csv`
records target/parser issues, including `grew up` instead of `grow up` in
lemma metadata, and `Bring Back` occurring in a musical title. These limit
interpretation of parser-based rates.

The latest cautious characterization discussed was: **with five
shots, the prompt formats generally produce similar paraphrases, with mostly
local wording differences and occasional substantive differences in PV
handling or meaning**. Do not extend that description to zero-shot or claim
prompt equivalence. Do not claim that five-shot prompting has a statistically
significantly larger effect than prompt format, or that it eliminates task
instability. Earlier advice to select P1 for the full run was premature and
was superseded; no primary prompt, final aggregation strategy, or full-corpus
scale-up decision has been chosen by the user.

Last verification: 11 prompt-report/notebook tests, three task-outcome tests,
and 11 repair/exclusion tests passed in their respective checks. The analysis
scripts reproduce the reported pilot figures. No code tests were rerun for
this handoff-only update.

## Earlier single-template generation and automatic analysis

The original single-template notebook preserves the legacy task wording and
uses Mistral's native chat template. It does not encourage simplex verbs; the intervention is the
reviewed demonstration pool. Target-specified examples are full sentences
where only the target PV is changed. It supports raw versus reviewed pools,
PV-disjoint demonstrations, deterministic selection, resumable JSONL output,
and a `DRY_RUN` preview that prints rendered few-shot prompts without loading
the generator. The earlier 4,800-output run used 0/1/2/5 shots; defer
10-shot runs until the reviewed pool is larger. The new multi-prompt pilot uses 0/5 shots.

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
