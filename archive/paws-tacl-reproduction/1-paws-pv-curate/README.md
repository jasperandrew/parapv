# PV curation

PAWS curation keeps its existing entry point, arguments, output schema, label
filter, and resume behavior. The external scanner reads ParaAMR/ParaSCI and
uses the same shared Stanza parser and pair-selection rule.

Both scanners parse **both sentences**, using Stanza `compound:prt` dependencies
whose heads are verbs or auxiliaries. They reject pairs with no detected VPC
and pairs with **any** normalized VPC shared between the two sentences. Otherwise
they select the first VPC in sentence order. This includes candidates whose VPC
occurs only in the second sentence. It excludes retained-PV pairs even if other
PVs changed. It is a syntactic candidate filter, not semantic validation or a
complete inventory of literal/idiomatic usages.

## PAWS: unchanged command

From the workspace root, using the project's Python environment:

```bash
python tacl-repro/1-paws-pv-curate/1-paws-pv-curate.py \
  --paws-dir /path/to/paws --set all --out-dir tacl-repro/data
```

`--set labeled_final` selects that configuration alone. Inputs remain Parquet
files under configuration/split directories. Non-paraphrase (`label=0`) rows
are excluded before parsing. The default output is `paws-all-pvs.jsonl`.

## External sources

```bash
python tacl-repro/1-paws-pv-curate/curate-external-pvs.py \
  --corpus paraamr --data-dir other-data \
  --out-dir tacl-repro/output/external-pv-scan

python tacl-repro/1-paws-pv-curate/curate-external-pvs.py \
  --corpus parasci --data-dir other-data \
  --out-dir tacl-repro/output/external-pv-scan
```

`--corpus all` (default) runs both sequentially. `--batch-size` defaults to 128
pairs. Stanza uses CUDA when available; `--cpu` explicitly disables it. Use the
environment with Stanza and the English tokenize/POS/lemma/dependency models
already installed, as for PAWS. No LLM or Jev calls are made.

A counting pass before parsing establishes the total number of pairs. Progress
then shows `processed/total (percentage)`, new candidates, and pairs skipped on
resume. The percentage covers traversal of the whole corpus, including skipped
pairs on resumed runs.

Expected local inputs:

- `other-data/ParaAMR_small.json`: JSON objects, one per line. Each `text` is
  paired with **every** `paraphrases[].para_text`. GPT-2 perplexity is preserved
  as metadata and does not filter candidates.
- `other-data/ParaSCI/Data/{ParaSCI-ACL,ParaSCI-arXiv}/{train,val,test}/`:
  line-aligned `{split}.src` and `{split}.tgt`. Unequal line counts and empty
  sentences fail explicitly. All six subsets/splits are scanned.

Outputs per corpus:

- `{corpus}-pvs.jsonl`: candidate pairs, original sentence direction,
  `src_set/src_split/src_id`, selected `pv`, both detected VPC lists, and
  original one-based line numbers. ParaAMR also records the one-based
  paraphrase index; its `src_id` enumerates flattened pairs in release order.
  No human paraphrase label is invented.
- `{corpus}-manifest.json`: input paths/hashes and scanner/shared-parser hashes.
- `{corpus}-summary.json`: input/candidate pair counts by split, distinct
  selected PVs and their pair frequencies, and source records contributing
  candidates. ParaAMR can contribute several pairs per source; these counts
  are distinct from the number of source records.

Rerun the same command to resume after each split's highest saved candidate ID.
A rejected trailing portion may be reparsed, but candidates are not duplicated.
The summary is regenerated after successful completion. Changed inputs or
scanner code require a **new output directory**. Interrupted/incomplete final
JSON lines fail explicitly rather than being silently discarded.

Candidates retain the columns needed by the existing preparation command:

```bash
python tacl-repro/2-paws-pv-prepare/2-paws-pv-prepare.py \
  tacl-repro/output/external-pv-scan/paraamr-pvs.jsonl \
  --out-dir tacl-repro/output/paraamr-prepared
```

Use separate preparation directories for each corpus. Curation does not establish
meaning preservation or reference quality; Jev validation/review is a later stage.

## Keep only PVs in the original source

Filter the saved scan results without running Stanza again:

```bash
python tacl-repro/1-paws-pv-curate/filter-source-pvs.py
```

This keeps rows where `pv` occurs in `sentence1_vpcs`, writing candidate files,
updated summaries, and filtering manifests under
`tacl-repro/output/external-pv-scan/source-only/`. Original scan files remain
unchanged. The original scanner still uses the PAWS either-side rule; repeat
this filtering step after a fresh scan. `--input-dir`, `--out-dir`, and
`--corpus {paraamr,parasci,all}` allow other saved scans to be filtered.

To keep one ParaAMR pair per source record, selecting the lowest perplexity
among the source-only candidates:

```bash
python tacl-repro/1-paws-pv-curate/filter-source-pvs.py \
  --input-dir tacl-repro/output/external-pv-scan/source-only \
  --corpus paraamr --lowest-perplexity-per-source
```

Results go under `source-only/lowest-perplexity/`. Source identity is
`src_set/src_split/source_line`; identical text in different source records
remains separate. Equal perplexities keep the first input pair. Missing or
nonfinite perplexities fail explicitly. Original files are preserved.

For the unified paraphrase dataset, use this **lowest-perplexity ParaAMR file**
and **all 4,903 ParaSCI candidates from the original scan**, including targets
only in sentence 2. The source-only ParaSCI subset is not the integration input.
`7-dataset-integration/prepare-external.py` recovers target surfaces from saved
candidate sources and records any ParaSCI orientation changes. The prepared
files retain their original corpus paraphrases for `validate-references.py`
(Jev only), `materialize-validated-references.py`, and merging. They do not need
new Terra references or another preparation run once prepared. See the
[integration instructions](../7-dataset-integration/README.md#add-paraamr-and-parasci-from-the-saved-scans).

## Tests (small fixtures; no corpus scans)

```bash
python -m pytest -q tacl-repro/test/test_pv_curation.py
```

Tests cover the shared selection rule, PAWS Parquet curation and resume,
ParaAMR's multiple references, all six ParaSCI splits and alignment errors,
external output/resume/summary behavior, and changed-input protection.
