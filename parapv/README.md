# ParaPV

ParaPV builds a paired paraphrase dataset with one row per exact source sentence,
a basic GPT paraphrase, a PV-targeted GPT paraphrase, and a Jev annotation of
the source construction.

## Quick start

Run commands from the repository root with Python 3.10 or later. Place the input
files under `parapv/data/`:

| Directory | Required files |
| --- | --- |
| `prepared/` | `paws.jsonl`, `magpie.jsonl`, `tu_roth_2012.jsonl`, `paraamr.jsonl`, `parasci.jsonl` |
| `demos/` (prompt-grid experiment only) | `target-unspecified-final-demos.csv`, `target-specified-final-demos.csv` |

```bash
python -m parapv prepare
python -m parapv annotate --scope all
python -m parapv generate --scope all
```

The last two commands preview the work. Add `--run` to execute model calls.
GPT generation needs the `openai` package and `OPENAI_API_KEY`. Jev commands
need `JEV_API_KEY`. Rerun the same command to resume.
If the workspace enables annotation-based source selection, finish the required
annotation run before previewing generation.

Preparation, logs, and exports default to `output/` at the repository root.
Pass the same `--work-dir PATH` to each command to keep a separate run. Annotation and
generation default to `--scope pilot`; use `--scope all` for the full pool or
`--limit N` for a smaller run. Generation defaults to both prompt modes.

## Build source pools

Run one command per raw corpus from the repository root.

```bash
python -m parapv.sources prepare-paws sources/paws
python -m parapv.sources prepare-magpie sources/magpie-corpus
python -m parapv.sources prepare-tu-roth sources/tu-and-roth-2012.jsonl
python -m parapv.sources prepare-paraamr sources/ParaAMR_small.json
python -m parapv.sources prepare-parasci sources/ParaSCI
```

Each command writes `sources.jsonl` to its own build directory under
`output/source-builds/` at the repository root. Use `--out-dir` to choose a
directory and manually promote reviewed outputs to the pool filenames above. The parsing
builders use local Stanza models and support `--cpu` and explicit
`--download-models`. PAWS supports `--set` to select a Parquet configuration. ParaAMR and
ParaSCI support `--preview` to list input files and saved candidate counts.

## Export and score meaning

```bash
python -m parapv materialize
python -m parapv.dataset.jev_meaning
```

Materialization writes audit files to `<work-dir>/exports/`. Once both
paraphrase modes and the selected annotation mode are complete, it also
writes `parapv.csv`, `parapv-metadata.jsonl`, and `parapv-factsheet.md`.

The Jev meaning command previews scoring for both paraphrases in the paired
export. Add `--run` to score them, then attach the completed scores:

```bash
python -m parapv materialize --meaning-run meaning-full-v1
```

## Rebuild the committed final release

Use a separate workspace for the revised release. Both `--from-final` commands
apply the checked-in lemma corrections and exclusions. Metrics reuse the
original archive run attached to the default workspace's release. If that run
lives elsewhere, supply its directory with `--reuse-metrics-run`.

```bash
work=/path/to/revised-workspace
python -m parapv prepare --work-dir "$work"
python -m parapv.dataset.metrics --from-final --work-dir "$work"
python -m parapv.dataset.metrics --from-final --work-dir "$work" --run
python -m parapv materialize --from-final --work-dir "$work" \
  --metrics-run "$work/metrics/full-REVISED_RUN_ID"
```

The first metrics command previews the cohort without loading models. The run
uses local Stanza for corrected targets and reuses the remaining scores. Add
`--download-models` to allow Stanza model downloads for this step. Use
the metrics directory printed by the run for materialization. If the original
metrics are unavailable, build them with
`python -m parapv.dataset.metrics --from-original-archive --run` in a prepared
workspace and pass the resulting directory as the baseline.

Use `--lemma-corrections` and `--exclusions` on both commands to supply custom
decision files. The defaults are `parapv/data/release/lemma-corrections.csv` and
`parapv/data/release/exclusions.csv`.

The five dataset files are published under `exports/final/`. The five-column
dataset CSV is paired with `parapv-details.jsonl`, which
contains the approved `target_pv_lemma`. The ID map `parapv-id-map.csv`
also lives in `exports/final/` and leaves the revised ID blank for excluded
sources. The manifest records the decision inputs, metrics, and ID map hashes.
The frequency comparison uses the revised release lemmas by default.

## Measure paraphrase quality

```bash
python -m parapv.dataset.metrics
python -m parapv.dataset.metrics --run --limit 20 --batch-size 8
python -m parapv.dataset.metrics --run
```

The default preview reads and validates the completed paired release in the
root `output/` workspace and prints cohort, Jev annotation, and McCarthy
match coverage.
Use `--work-dir` for another release and `--mccarthy-csv` for an alternate
McCarthy table with `pv` and `freq` columns. The default is
`sources/mccarthy2003/mccarthy_gs.csv`. Runs use local BERTScore, CoLA,
and Stanza inference on CUDA when available and CPU otherwise. Add
`--download-models` to a run to allow model downloads. Progress goes to stderr.

Each completed release-based run publishes four files under
`<work-dir>/exports/metrics/<run-id>/`. Archive runs use
`<work-dir>/metrics/<run-id>/`. Identical input hashes, inference
settings, and model fingerprints select the same run. Repeat an interrupted
command to reuse completed batches. `--limit N` marks a smoke run and selects
the first N dataset IDs while keeping full-release frequency counts and bands.

| File | Contents |
| --- | --- |
| `per-paraphrase.jsonl` | One row per dataset `id` and `mode`, with `source_id`, `datasets`, `target_pv_lemma`, and the metric fields below. |
| `summary.json` | Run configuration and input hashes, cohort coverage, frequency cutoffs and match statistics, plus overall, per-corpus, and frequency-band metrics by mode. Includes paired joint outcome counts, rates, exclusions, and PV-span minus basic percentage points. |
| `report.md` | Human-readable tables for the same comparisons. |
| `pv-frequency.csv` | One row per full-release lemma with ParaPV source count, McCarthy count, and both frequency bands. Missing McCarthy counts are blank and use the `unmatched` band. |

Each JSONL row contains the following metrics.

- `bertscore` contains `precision`, `recall`, and `f1` against the
  source using RoBERTa-large layer 17, with IDF weighting and baseline
  rescaling disabled. [BERTScore implementation](https://github.com/Tiiiger/bert_score/blob/master/bert_score/scorer.py)
- `source_length_words`, `paraphrase_length_words`, and
  `length_difference_words` use case-folded Unicode words with normalized
  internal apostrophes. `percent_modified` is the token edit distance divided
  by the longer word count, multiplied by 100. Two empty token lists give zero.
- `exact_source_copy` compares the raw texts. `target_pv_retained` uses
  the Stanza verb-particle lemma. `target_only_edit` requires one source
  occurrence of that lemma, no retained target, and a strict context match.
- `source_sentence_form` and `sentence_form` are `full_sentence` when
  each parser segment has a finite root clause with a subject or an imperative
  root. Other usable parses are `fragment`. `sentence_form_transition`
  combines the two forms. `cola` contains the checkpoint's predicted
  acceptability `label` and `class_1_probability`. [CoLA checkpoint](https://huggingface.co/textattack/roberta-base-CoLA)
- `jev_meaning` contains the attached `full_meaning_preserved` and
  `core_message_preserved` probabilities.
  `meaning_preserved_and_target_replaced` requires full meaning of at least
  0.70 and a usable paraphrase parse without the target PV.
- Unavailable values are JSON null. `missing_reasons` maps affected metrics
  to causes such as missing Jev probabilities, ambiguous source targets,
  unusable parses, and model token limits.

Summaries use population standard deviation. Categorical rates use valid rows,
and transition rates use valid rows with the corresponding source form.
Frequency cutoffs use nearest-rank tertiles over unique lemmas with ties in the
lower band. McCarthy cutoffs use its entire table. Source-weighted estimates
count each source once per mode, while equal-lemma estimates average each
lemma's mean or rate over lemmas with data for that metric. Sources belonging
to multiple corpora contribute to each of those corpus reports.

## Generate standalone target lemmas

With the local Stanza English models available, install LemmInflect in the
ParaPV environment and run from the repository root.

```bash
python -m pip install lemminflect==0.2.3
python -m parapv.dataset.lemmatization
python -m parapv.dataset.lemmatization --run
```

The preview validates the full release and reports its source count. The run
uses CUDA when available and supports `--cpu`. It publishes under
`<work-dir>/lemmatization/<run-id>/`. The `lemmas.csv` file records saved lemmas,
raw predictions, conservative candidates, and any reviewed corrections.
`review.csv` collects changes, disagreements, and abstentions. The Markdown
report and JSON summary give overall and corpus-level counts. The release,
saved metrics, and reviewed repair CSV are read-only inputs.

## Compare ParaPV and McCarthy frequencies

```bash
python -m parapv.dataset.mccarthy_frequency
python -m parapv.dataset.mccarthy_frequency --run
```

The preview validates the release and its completed metrics and shows original
and repaired McCarthy match coverage. The analysis uses
`parapv/data/analysis/mccarthy-lemma-replacements.csv`. Each row records
`old_lemma,new_lemma,source_id,reason`. Leave the source ID blank for a global
rule or supply the exact source ID for an exception. Rules apply once, with
source rules taking precedence. The reviewed file records clear inflection,
spelling, and tokenization errors along with context-specific corrections.

The run writes a detailed report, summary JSON, and applied replacement audit
to `<work-dir>/frequency-analysis/<analysis-id>/`. The concise
`frequency-summary.md` defines the measures, explains the tertile rule, and compares targeted
paraphrases by full ParaPV source counts, then by ParaPV source counts for the
shared McCarthy lemmas, and finally by published McCarthy frequencies for those
shared lemmas. All reliability scores are measured on ParaPV paraphrases.
It gives source-weighted and equal-lemma
results for meaning-preserving PV replacement, target-only edits, meaning-preserving
target-only edits, and mean Jev full-meaning probability. It cross-tabulates band
assignments on the McCarthy inventory. The `mccarthy-lemma-counts.csv` file gives both
counts for every McCarthy lemma, including zero counts in ParaPV. The `pv-frequency.csv` file
contains one row per repaired-inventory lemma with a positive ParaPV source
count. The audit records both forms for each changed source. The analysis
recomputes the three target-dependent metrics for repaired sources with local
Stanza and reuses all other scores. The release and its saved metrics are
read-only inputs. Use `--lemma-replacements`, `--mccarthy-csv`, or `--metrics-run`
to override the default inputs.

## Experiments

Use `--help` with any of these commands to see the experiment's options:

```bash
python -m parapv.experiments.prompt_grid --help
python -m parapv.experiments.jev_batching --help
python -m parapv.experiments.idiomaticity --help
python -m parapv.experiments.meaning --help
python -m parapv.experiments.meaning_expansion --help
```
