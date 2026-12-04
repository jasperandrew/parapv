# Source-only dataset integration

MAGPIE preparation selects one syntactic PV **inside the annotated expression**
per eligible annotation. Reference generation, offline materialization, and merging
use common commands that also accept prepared Tu & Roth sources. Tu & Roth's
`prepare-tu-roth.py` uses its supplied positive labels, targets, and lemmas,
with an exact lexcomp annotation cross-check and no Stanza eligibility filter.
ParaAMR uses only the saved source-only, lowest-perplexity selections; ParaSCI
uses all saved candidates, orienting the selected PV side as the source.
Both retain their corpus-provided paraphrases for Jev validation. MAGPIE and
Tu & Roth require generated references because they do not supply paraphrases.
Existing PAWS preparation, validation, repair, and final files remain unchanged.

Run commands below from the repository root using the project's Python environment
(`environment.yml`). MAGPIE and external-source preparation require Stanza and
its English models; Tu & Roth preparation, reference generation/materialization,
merging, and offline tests do not require Stanza.
Source-only generation needs the existing OpenAI and Jev credentials in the
environment or `.env`. Validation of existing references needs only Jev credentials.

## Prepare Tu & Roth 2012

The local source is `other-data/tu-and-roth-2012.jsonl`, downloaded from
[UBMI's PVC release](https://huggingface.co/datasets/Joanne/UBMI/resolve/main/data/Full/PVC.jsonl).
The expected release has 1,348 unique instances, 878 positive `m` instances,
470 negative `l` instances, and 23 expression types. Here the labels distinguish
true PVs from simplex verbs plus prepositions. They do not establish
idiomatic/literal contrast pairs or paraphrase quality.

First explicitly fetch the three surviving
[lexcomp annotation files](https://github.com/vered1986/lexcomp/tree/master/diagnostic_classifiers/data/vpc_classification):

```bash
python tacl-repro/7-dataset-integration/prepare-tu-roth.py --fetch-annotations
```

This only downloads `ids_train.jsonl`, `ids_val.jsonl`, and `ids_test.jsonl` into
`other-data/lexcomp-vpc/`. It records URLs, retrieval time, and SHA256 hashes in
`download-manifest.json`. Repeated fetches verify and reuse that cache without
network calls. Changed or incomplete caches are rejected; choose a fresh
`--annotations-dir` rather than overwriting them. To supply files manually,
put all three files in `--annotations-dir`; preparation hashes them even without
a download manifest. If a download manifest exists, its hashes must agree.

Then prepare and cross-check offline:

```bash
python tacl-repro/7-dataset-integration/prepare-tu-roth.py
# Optional explicit paths:
python tacl-repro/7-dataset-integration/prepare-tu-roth.py \
  --input other-data/tu-and-roth-2012.jsonl \
  --annotations-dir other-data/lexcomp-vpc \
  --out-dir tacl-repro/output/tu-roth-prepared
```

Run one preparation command, not both. These commands read the full small PVC
release, make no network/model calls, and use no parser. Full corpus scans and
paid generation are explicit user-run steps, separate from implementation tests.

Preparation validates every record, including negatives: required fields,
unique UBMI IDs, labels, exact character offsets/text, and decoded
`additional_information` with the supplied lemma and BNC ID. It compares the
entire import against lexcomp by exact BNC ID, expression lemma, and `m=true` /
`l=false`, including multiplicities. Mismatches and unexpected release counts
produce reports and stop before publishing sources. No typos are repaired or
targets inferred. All `m` instances are selected regardless of confidence or
Stanza syntax, including `do good`, `get it on`, and three-word expressions.

Outputs in `tacl-repro/output/tu-roth-prepared/`:

- `sources.jsonl`: stable `tu_roth_2012:all:<UBMI id>` IDs, `dataset_source`,
  exact `source_sentence`, supplied `target_pv` and `target_pv_lemma`, and
  `provenance`. Provenance retains the full original row, decoded metadata,
  source hash, and matched lexcomp annotation/file/line. Surrounding context,
  confidence fields, labels, and folds are preserved without becoming model
  instructions. Neither released folds nor lexcomp splits become project splits.
- `excluded-negatives.jsonl`: all 470 negative IDs, exclusion reasons, and provenance.
- `cross-check.json`: matched count and every missing/mismatched or unmatched annotation.
- `coverage.json`: expected/actual counts, labels, expression coverage, and cross-check status.
- `manifest.json`: input/annotation hashes and paths, URLs, configuration, coverage,
  and output hashes. `preparation-config.json` binds input hashes, implementation,
  and the selection/count policy. Changed inputs require a new output directory.

Tu & Roth coverage is a preparation check: `counts_match` and
`cross_check_success` must both be true, with 878 positives and 470 negatives.
The preparer enforces these conditions before writing `sources.jsonl`. Keep
`coverage.json` with the run for provenance; there is no manual approval field
to fill in and it is not an input to generation. Once preparation succeeds,
continue with generation below.

Generation reuses the shared runner. Preview is the default:

```bash
python tacl-repro/7-dataset-integration/generate-references.py \
  tacl-repro/output/tu-roth-prepared/sources.jsonl \
  --run-dir tacl-repro/output/tu-roth-references --limit 10
# Explicit paid limited run:
python tacl-repro/7-dataset-integration/generate-references.py \
  tacl-repro/output/tu-roth-prepared/sources.jsonl \
  --run-dir tacl-repro/output/tu-roth-references --limit 10 --run
# Extend to the full scope, or repeat to resume:
python tacl-repro/7-dataset-integration/generate-references.py \
  tacl-repro/output/tu-roth-prepared/sources.jsonl \
  --run-dir tacl-repro/output/tu-roth-references --run
```

The shared policy below applies unchanged: neutral Terra prompt, at most two
completed attempts, Jev meaning/usability acceptance, saved-candidate retries,
and configuration-bound resume. Only the source sentence goes to generation;
Jev additionally receives the target annotation, never provenance or labels.

After generation, inspect `tu-roth-references/summary.json`. `pending=0` means
every source has either an accepted candidate or two completed rejections
(`exhausted`). Exhausted sources are expected unresolved outputs, not service
errors; rerunning does not grant them extra attempts. If `unresolved_errors` is
nonzero, rerun the same generation command to retry those sources. `error_events`
counts historical errors too, so it can remain nonzero after successful retries.

When generation is finished, materialize offline:

```bash
python tacl-repro/7-dataset-integration/materialize-references.py \
  tacl-repro/output/tu-roth-prepared/sources.jsonl \
  --run-dir tacl-repro/output/tu-roth-references \
  --output tacl-repro/output/tu-roth-final.jsonl
python tacl-repro/7-dataset-integration/merge-contributions.py \
  --input paws=tacl-repro/output/paws-final-repaired.jsonl \
  --input tu_roth_2012=tacl-repro/output/tu-roth-final.jsonl \
  --output tacl-repro/output/unified-pv-paraphrases.jsonl
```

The accepted file uses `final_source=generated_reference`, null original-reference
and repair fields, and `reference_generation_attempt`. The materializer also
writes `tu-roth-final-unresolved.jsonl` and a report. Add MAGPIE as an explicit
merge input only when its finalized contribution exists. The merger retains
distinct IDs and reports sentence/BNC overlaps. Accepted generated references
are Jev-validated; human review remains pending.

## Add ParaAMR and ParaSCI from the saved scans

Use `prepare-external.py` to adapt the existing scan outputs. Its defaults are:

| Contribution | Input relative to `tacl-repro/output/external-pv-scan/` | Saved candidates |
| --- | --- | ---: |
| ParaAMR | `source-only/lowest-perplexity/paraamr-pvs.jsonl` | 7,524 |
| ParaSCI | `parasci-pvs.jsonl` | 4,903 |

ParaAMR keeps the existing lowest-perplexity pair per original source record,
with its original source direction. ParaSCI includes **all** saved candidates
from both subsets and all six released splits, including the 2,406 candidates
with a PV only in sentence 2. Those pairs are reversed for validation, with
the original pair and direction preserved in provenance. The 2,497-row
`source-only/parasci-pvs.jsonl` subset is not used.

Identical source texts in different release records remain separate. ParaAMR
has 7,517 unique source texts and ParaSCI has 2,608 after orientation; each
unique source sentence is parsed once, while all selected record IDs survive.

First inspect the selected inputs without parsing, writing outputs, or making
network calls:

```bash
python tacl-repro/7-dataset-integration/prepare-external.py --preview
```

Then prepare the saved candidates using the installed Stanza models:

```bash
python tacl-repro/7-dataset-integration/prepare-external.py --batch-size 32
```

If preparation is already complete, keep those files and skip this step.
They already contain the corpus references in `reference_sentence`.

The default requests GPU use. Add `--cpu` for CPU operation, or explicitly
`--download-models` if English models are missing. This step parses only the
saved candidate source sentences to recover the inflected PV surface and exact
word spans; it does not rescan the original releases or reparse their references.
Run preparation explicitly after implementation; no paid calls are made.
`--corpus paraamr` / `--corpus parasci` runs one contribution, `--scan-dir` changes
the saved scan root, and `--out-root` changes the parent output directory.
An explicit `--input` override requires a single corpus and must retain the
same selection policy (one source-only pair per ParaAMR source record).

Outputs are separate `paraamr-prepared/` and `parasci-prepared/` directories:

- `sources.jsonl`: prepared pair fields including the original candidate reference.
  Stable IDs use `<corpus>:<released source set>:<released split>:<source line>`.
  Provenance retains the full saved row, pair ID, line/index/perplexity metadata,
  original reference, orientation, selected PV spans, input hash, and saved
  scanner/filter manifests. Released splits remain provenance.
- `coverage.json` and `selection-diagnostics.jsonl`: input/prepared counts,
  direction changes, and any target-recovery failures. Every saved selection
  must be recovered before `sources.jsonl` is published; no candidates are
  silently dropped or replaced with a different PV.
- `parses.sqlite3`: persistent source parse cache. Repeat the same preparation
  command to resume; add `--retry-failures` for cached parser failures. Inspect
  `saved_target_not_detected` or `ambiguous_span_mapping` diagnostics before
  resolving parser/model differences. These statuses are not fixed by service
  retries or by changing the target to another detected PV.
- `preparation-config.json` and `manifest.json`: bind selected input/evidence,
  parser/model/device settings, batch size, and implementation hashes; record
  output hashes. Changed inputs/settings require a new output directory.

After preparation succeeds, **validate the existing corpus reference with Jev**.
Each pair already has a paraphrase; no new Terra reference is needed. Jev receives
the exact prepared source/reference and target annotation. Perplexity, labels,
surrounding provenance, and released splits are not judge instructions.
Acceptance uses the same meaning-preserved and reference-usable rule as the
other contributions. Retained/head-only handling and the `<0.70` review flag
remain metadata rather than extra acceptance gates.

Preview first (no API client, output directory, or paid calls):

```bash
python tacl-repro/7-dataset-integration/validate-references.py \
  tacl-repro/output/paraamr-prepared/sources.jsonl \
  --run-dir tacl-repro/output/paraamr-validation --limit 10
python tacl-repro/7-dataset-integration/validate-references.py \
  tacl-repro/output/parasci-prepared/sources.jsonl \
  --run-dir tacl-repro/output/parasci-validation --limit 10
```

Add `--run` for a limited **Jev-only** paid batch. Omit `--limit` with `--run`
to extend to all pairs; repeat the execution command to resume. Keep the two
validation run directories separate. `generate-references.py` now refuses
prepared inputs that already contain references, preventing accidental replacement
generation. If earlier generation artifacts exist, preserve them separately;
they are not inputs to this original-reference validation workflow.

`judgments.jsonl` and `scopes.jsonl` are append-only. Each pair gets one completed
judgment of its supplied reference: accepted and rejected pairs are skipped on
resume, while service errors retry the same pair with the same idempotency key.
There is no second candidate or automatic repair. `run-config.json` binds the full
prepared-file hash (including reference text), Jev settings/rubric, and implementation
hashes. Changed inputs/settings require another run directory. A process lock
prevents concurrent writers; interrupted final log fragments are archived on
execution/resume before truncating the fragment.

Inspect `summary.json`: `completed=accepted+rejected`; `pending` includes unseen
pairs and errors awaiting retry. `error_events` includes historical errors even
when later retries succeeded. When `pending=0` and `unresolved_errors=0`, export
the accepted original references offline:

```bash
python tacl-repro/7-dataset-integration/materialize-validated-references.py \
  tacl-repro/output/paraamr-prepared/sources.jsonl \
  --run-dir tacl-repro/output/paraamr-validation \
  --output tacl-repro/output/paraamr-final.jsonl
python tacl-repro/7-dataset-integration/materialize-validated-references.py \
  tacl-repro/output/parasci-prepared/sources.jsonl \
  --run-dir tacl-repro/output/parasci-validation \
  --output tacl-repro/output/parasci-final.jsonl
```

These contributions use `final_source=original`, with the exact supplied text in
both `original_reference_sentence` and `selected_reference_sentence`. Project
generation/repair fields are null; provenance and Jev judgments remain intact.
Rejected and pending pairs go to separate unresolved files with their original
references and validation evidence. Repairing rejected pairs would be a separate,
explicit task. Corpus-provided and Jev-validated does not mean human-validated.
After both finalized contributions
exist, rebuild the unified export with **all five explicit inputs**:

```bash
python tacl-repro/7-dataset-integration/merge-contributions.py \
  --input paws=tacl-repro/output/paws-final-repaired.jsonl \
  --input tu_roth_2012=tacl-repro/output/tu-roth-final.jsonl \
  --input magpie=tacl-repro/output/magpie-final.jsonl \
  --input paraamr=tacl-repro/output/paraamr-final.jsonl \
  --input parasci=tacl-repro/output/parasci-final.jsonl \
  --output tacl-repro/output/unified-pv-paraphrases.jsonl
```

Keep the existing three contributions unchanged. Inspect the new unified report
for counts and overlaps; distinct IDs remain separate. The existing 5,372-row
unified file contains only PAWS, Tu & Roth, and MAGPIE until these new
contributions have been validated, materialized, and explicitly merged.

## Prepare and resume MAGPIE

The default canonical input is
`other-data/magpie-corpus/MAGPIE_filtered_split_random.jsonl` (48,395 annotations:
36,328 idiomatic, 12,067 literal). The type-based filtered release must contain
identical annotations, except for released splits; both split assignments are
preserved as provenance, with neither used as a project evaluation split. Do not
concatenate the releases or use the unfiltered file.

```bash
python tacl-repro/7-dataset-integration/prepare-magpie.py --batch-size 32
```

The default requests GPU operation through the shared Stanza pipeline. Use
`--cpu` for explicit CPU operation. If models are missing, add `--download-models`
on the first execution. This is an explicit Stanza model download, separate from
paid generation. The script fingerprints the installed English model files and
resources metadata before creating the parser, then disables implicit downloads.

```bash
python tacl-repro/7-dataset-integration/prepare-magpie.py --cpu --batch-size 16 --download-models
# Resume the same CPU configuration, reusing completed sentences:
python tacl-repro/7-dataset-integration/prepare-magpie.py --cpu --batch-size 16
# Explicitly retry cached parser failures:
python tacl-repro/7-dataset-integration/prepare-magpie.py --cpu --batch-size 16 --retry-failures
```

Choose one parser configuration per output directory; default output is
`tacl-repro/output/magpie-prepared/`. Changing input bytes, Stanza version,
English models, device setting, batch size, or preparation implementation rejects
cache reuse. Use `--out-dir NEW_DIRECTORY` for a changed configuration. Successful
sentences are parsed once across annotations and across resumes. Batch failures
are isolated by retrying individual documents. Failures are cached and remain
visible until an explicit retry. A process lock prevents concurrent writers.
Progress counts unique sentences, including already cached sentences.

Preparation outputs:

- `sources.jsonl`: eligible source records with stable `magpie:all:<id>` IDs,
  inflected target surface, lemma, selected word indices/spans, and provenance.
- `selection-diagnostics.jsonl`: one row per annotation, including every detected
  candidate, every qualifying candidate, selected target, and failure details.
- `coverage.json`: total/eligible counts, original sense counts, outcome counts,
  and coverage by original expression and sense label.
- `manifest.json`: file hashes, parser/preparation settings, attribution, coverage,
  and output hashes. `preparation-config.json` binds resumable state.
- `parses.sqlite3`: persistent sentence-to-PV evidence and parser errors.

### How to use MAGPIE coverage

`coverage.json` explains how preparation selected the generation inputs. Keep it
with the run as an audit record. You do not edit it, pass it to another command,
or manually approve every expression. Generation reads `sources.jsonl` directly.

Inspect the summary before paying for generation:

```bash
python - <<'PY'
import json
from pathlib import Path
coverage = json.loads(Path('tacl-repro/output/magpie-prepared/coverage.json').read_text())
for field in ('annotation_count', 'unique_sentence_count', 'prepared_count', 'status_counts'):
    print(f'{field}: {coverage[field]}')
PY
```

Use the counts to decide whether technical problems need attention:

| Field or status | Meaning | Next action |
| --- | --- | --- |
| `annotation_count` | Number of original MAGPIE annotations examined; the default filtered release has 48,395. | An unexpected total warrants checking the input release. |
| `prepared_count` / `selected` | Annotations with a qualifying PV inside the annotated expression. This is the number of generation inputs. | If nonzero and no technical problems remain, continue to the preview/limited generation commands below. |
| `parser_failure` | Parsing failed, leaving annotations unassessed. | Inspect `parser_error` in `selection-diagnostics.jsonl`; fix the cause and rerun preparation with the same configuration plus `--retry-failures`. |
| `ambiguous_span_mapping` | A candidate could not be mapped to exact word spans confidently enough for selection. | Inspect corresponding diagnostics if you want to investigate excluded cases. These cases are withheld; retrying parser failures does not resolve this status. |
| `no_detected_pv` | No syntactic PV was detected in the source. | An expected exclusion under the current selection rule; no retry is required. |
| `detected_pv_outside_annotations` | PVs were detected, but none qualified inside the annotated expression. | An expected exclusion; incidental PVs elsewhere in the sentence are not targets. |

A missing status in `status_counts` means zero cases. There is no minimum
selection percentage: MAGPIE covers many kinds of expressions beyond PVs, so
the selected fraction can be small. This report measures selection coverage,
not paraphrase quality or parser accuracy. A small spot-check of selected
source/target pairs is useful before a paid batch; coverage alone cannot confirm
their linguistic correctness.

`by_expression_and_sense_label` breaks these same outcomes down by original
expression and label. Use it to investigate unexpected exclusions or describe
dataset composition; it does not impose balancing or per-expression quotas.
Both original `i` and `l` labels remain eligible under the same syntactic rule.
There is no additional filtering step between coverage inspection and generation.

Diagnostics distinguish `no_detected_pv`, `detected_pv_outside_annotations`,
`ambiguous_span_mapping`, `parser_failure`, and `selected`. Ranges are a union:
overlap and input order are allowed, but gaps cannot cover a head or particle.
Word spans come from Stanza token/word offsets, never a repeated-string search.
For multiword tokens without unambiguous word spans, the annotation is withheld
conservatively and the ambiguity is reported. An ambiguous candidate with a known
head or particle outside the annotation is excluded; otherwise ambiguity withholds
selection, since that candidate might precede the mapped candidates.
Multiple qualifying PVs are ordered by head position, then particle position;
only the first becomes the target. Separated particles remain eligible.

The source is exactly `context[2]`, even if it contains multiple sentences.
The full original annotation, context, original offsets, labels/distribution,
confidence, document/sentence IDs, genre, variant and judgment metadata survive
under `provenance.annotation`. The target is the extracted PV (`give up`), while
the original expression (`give up the ghost`) remains `annotation.idiom`.
MAGPIE's `i`/`l` labels describe that **whole original expression**; they are
never promoted to independent PV sense labels or used as generation instructions.

## Preview, limited execution, full execution, resume

Preview is the default and constructs no API client or output directory:

```bash
python tacl-repro/7-dataset-integration/generate-references.py \
  tacl-repro/output/magpie-prepared/sources.jsonl \
  --run-dir tacl-repro/output/magpie-references --limit 10
```

Execute that limited scope by adding `--run`, then omit `--limit` to extend the
same run to all sources. Repeat either command to resume:

```bash
python tacl-repro/7-dataset-integration/generate-references.py \
  tacl-repro/output/magpie-prepared/sources.jsonl \
  --run-dir tacl-repro/output/magpie-references --limit 10 --run
python tacl-repro/7-dataset-integration/generate-references.py \
  tacl-repro/output/magpie-prepared/sources.jsonl \
  --run-dir tacl-repro/output/magpie-references --run
```

Defaults are `gpt-6.1-terra`, reasoning effort `none`, and the existing neutral
prompt: `Paraphrase the following sentence. Return only the paraphrase.` Only
the source sentence follows this prompt. Jev uses the existing rubric with the
sentence pair and extracted target. It receives no MAGPIE context or sense label.

Acceptance requires exactly `meaning_preserved.value` and
`reference_usable.value` to be true. PV handling, uncalibrated confidence, and
the `<0.70` review flag remain metadata; retained/head-only references can pass.
There are at most two **completed** generation-plus-validation attempts, with a
second generation only after an explicit rejection. No Sol recovery is added.

`attempts.jsonl` is append-only. A `generated` event is flushed to disk before
Jev is called. Generation/Jev errors do not spend a completed attempt; a saved
candidate is retried with the same Jev idempotency key on resume. Errors end work
on that source for that invocation, preventing unbounded service retry loops.
Accepted and exhausted sources are skipped. An interrupted final log fragment
is archived to `attempts.interrupted-tail` before recovery truncates that fragment.
The unavoidable window between a provider response and saving it cannot be
recovered if the process dies before the candidate reaches disk.

`run-config.json` binds the full source-file hash, prompt, generation settings,
Jev model/endpoint/questions, and shared implementation hashes. Changed settings
require a separate run directory. `scopes.jsonl` records each selected scope;
limited runs can extend without changing policy. `summary.json` and progress
show completed/total, accepted, exhausted, and unresolved errors. The same
command without `--run` inspects current state without paid calls.

## Materialize and merge offline

```bash
python tacl-repro/7-dataset-integration/materialize-references.py \
  tacl-repro/output/magpie-prepared/sources.jsonl \
  --run-dir tacl-repro/output/magpie-references \
  --output tacl-repro/output/magpie-final.jsonl
```

This writes `magpie-final.jsonl`, `magpie-final-unresolved.jsonl`, and a report.
The final schema matches the PAWS fields used downstream, with
`final_source=generated_reference`, null `original_reference_sentence` and
`repair_attempt`, and the actual `reference_generation_attempt`. It retains
generation configuration/response/usage, Jev judgment, review metadata, and all
source annotation and PV selection provenance. It selects the first accepted
attempt, and unresolved rows retain source evidence and any saved candidate.

Merge only explicitly named finalized contributions, using a new output path:

```bash
python tacl-repro/7-dataset-integration/merge-contributions.py \
  --input paws=tacl-repro/output/paws-final-repaired.jsonl \
  --input tu_roth_2012=tacl-repro/output/tu-roth-final.jsonl \
  --input magpie=tacl-repro/output/magpie-final.jsonl \
  --output tacl-repro/output/unified-pv-paraphrases.jsonl
```

Include the Tu & Roth input when that contribution exists; there is no implicit
input discovery. Merging preserves row contents and adds `dataset_source`, sorts
by parent ID, rejects duplicate IDs and incomplete final rows, and reports input
hashes/counts plus exact-source-sentence and available BNC-identifier overlaps
across contributions. MAGPIE document/sentence pairs and Tu & Roth/UBMI's
`BNC` path identifiers are normalized for overlap reporting. Missing BNC metadata
is counted as unavailable, not inferred. Different IDs sharing a sentence remain
separate. Contribution inputs cannot be overwritten by the merged export.

The accepted additions are **generated and Jev-validated**, with original MAGPIE
sense annotations preserved. They are not human-reviewed gold. The PAWS human
audit remains pending.

## Offline verification

```bash
pytest -q tacl-repro/test/test_magpie_integration.py \
  tacl-repro/test/test_tu_roth_integration.py \
  tacl-repro/test/test_external_integration.py \
  tacl-repro/test/test_existing_references.py \
  tacl-repro/test/test_paws_repair.py tacl-repro/test/test_paws_judge.py \
  tacl-repro/test/test_pv_curation.py tacl-repro/test/test_filter_source_pvs.py \
  tacl-repro/test/test_corpus_exclusions.py \
  tacl-repro/test/test_paws_validation_report.py tacl-repro/test/test_threshold_audit.py
```

Tests use small fixtures and mock parsers/providers. The existing PAWS parquet
regression test additionally needs a pandas parquet engine (`pyarrow`). No full
MAGPIE parsing scan or paid generation/validation is part of implementation.
The eligible MAGPIE corpus count remains unknown until preparation is run.
Tu & Roth fixtures cover selection, exact spans/text, supplied lemmas, metadata,
excluded negatives, strict release counts, annotation mismatches/multiplicities,
cache retrieval/hashes, output protection, CLI validation, and compatibility with
shared preview/generation/materialization/merging. They do not verify the full
Tu & Roth release import or actual lexcomp cross-check.
