# Repeatable comparison of prompt variants

## Reduced generation CSV

Export a run's raw generation records with the standard library only:

```bash
python tacl-repro/6-paraphrase-analysis/export-generations-csv.py \
  tacl-repro/output/multi-prompt-pilot-s42-n50-20261106T023026841306Z
```

Accepts a run directory or JSONL file. By default, writes `generations.csv`
beside `generations.jsonl`; use `--output PATH` to choose another location.
Rerunning replaces the CSV. Columns, in order, are `record_id`, `prompt_mode`,
`shots`, `prompt_variant`, `raw_completion`, `source_sentence`, `target_pv`.
All records stay in input order, including retries and failures; no filtering,
deduplication, or text normalization is applied. Missing/null completions are
empty CSV cells, and embedded commas, quotes, and newlines are CSV-escaped.

## Prompt comparison reports

From the repository root, pass a run directory to the standard-library-only
report script:

```bash
python tacl-repro/6-paraphrase-analysis/multi-prompt-report.py \
  tacl-repro/output/multi-prompt-pilot-s42-n50-20261106T023026841306Z
```

The script reads `generations.jsonl` and `run-manifest.json` from that directory
and writes `analysis/`. It also accepts a JSONL path and explicit `--manifest`
and `--output-dir` arguments. Analysis uses all instances recorded in the run manifest. Apply
input exclusions when materializing the dataset, before generation.

Outputs:

- `prompt-variation.md`: paired comparisons, profiles, agreement counts,
  definitions, and automatically selected high-variation examples.
- `prompt-comparison.csv` and `prompt-pairwise.csv`: identical pairwise
  summaries within each mode, demo policy, and shot count. Includes difference
  counts, denominators, mean/median token distance, and a case/punctuation
  sensitivity check.
- `prompt-profiles.csv`: each prompt's coverage, average word count,
  unchanged-output count, target-only edit counts/ratio, and extra response-label count.
- `target-only-edits.csv`: per-record target-only edit classifications for
  each prompt, with source/output text and generation status.
- `prompt-agreement-patterns.csv`: whether all outputs agree, all differ, or
  one prompt is the outlier; also records the explicit agreement groups.
- `prompt-pairwise-items.csv`: per-instance distances, agreement, and coverage
  for every prompt pair, allowing examination beyond summary statistics.
- `prompt-diversity.csv`: distinct-output counts requiring all prompt variants
  to succeed for the item/configuration.
- `prompt-side-by-side-review.csv`: all aligned outputs with blank human-review
  columns. Rerunning preserves filled review fields when all prompt outputs
  for that item/configuration are unchanged.
- `analysis-manifest.json`: results, run-manifest, and script
  hashes, selected IDs, and reporting version. Raw generation files are not
  modified.

The run-manifest hash on every generation is checked. Retries retain the latest success per configuration, or the latest
failure if no success exists. Recorded variants must use the same source,
reference, target, and demonstration IDs/order within a comparison block.
All modes, policies, and shot counts remain separate.

Unchanged outputs match the source sentence after whitespace normalization,
including case and punctuation. The CSV field is `exact_input_copies_n`.

The target-only edit check requires exactly one literal target occurrence in
the whitespace-normalized source. A changed output passes if it preserves the
prefix and suffix outside that span exactly, including case and punctuation.
The report shows passing edits / checkable successful outputs, unchanged
checkable outputs, outside-target edits, and uncheckable targets. Missing,
failed, and empty outputs are excluded; no unique literal span means
uncheckable, including separable targets that cannot be matched literally.
An unchanged output does not pass. This checks surface locality, not semantic
equivalence: deletions or wrong replacements within the span can pass, and
punctuation/formatting edits outside it fail. Both target modes are reported.

Strings are whitespace-normalized. Token distance is
`1 - SequenceMatcher(..., autojunk=False).ratio()`, using whitespace-separated
tokens. The sensitivity check uses `re.findall(r'\w+', text.casefold())` to
ignore case and punctuation while retaining word order. Pairwise denominators
include only successful nonempty outputs for both prompts; missing, failed,
and empty outputs remain visible in coverage counts. Groups with no successful
pairs report undefined distances rather than zero.

The Markdown examples are the two complete items per configuration with the
largest average pairwise token distance, with record ID breaking ties. This
selection is descriptive, not a quality judgment. Distances do not distinguish
target replacement from edits elsewhere or establish meaning preservation;
those questions require inspecting the aligned outputs. The script makes no
automatic claim about which prompt is better.

Verification:

```bash
pytest -q tacl-repro/test/test_multi_prompt.py
```

The 50-item pilot's 12 pairwise difference counts and five extra-label outputs
have been reproduced by this script.

## Task-outcome sensitivity

To distinguish changes in PV handling from changes in wording, run:

```bash
/home/jasper/.conda/envs/pv/bin/python \
  tacl-repro/6-paraphrase-analysis/prompt-outcome-stability.py \
  tacl-repro/output/multi-prompt-pilot-s42-n50-20261106T023026841306Z
```

This uses the existing `analyse` classifier in `paraphrase-analysis.py` and
cached Stanza English models, on CPU. It does not call an API or compute
BERTScore. On another machine, use a Python environment with Stanza, Torch,
and pandas, and install the English tokenize/POS/lemma/depparse models first.
`--diagnostics PATH` can reuse matching `per_item_diagnostics.jsonl` instead.
It verifies their correspondence with the current run outputs. Missing
instances remain visible; no input exclusions are applied during analysis.

Results go to `analysis/task-outcomes/`: per-output diagnostics, per-prompt
UM/SV counts, categorical disagreement by configuration and prompt pair,
aligned outputs, paired changes across shot counts, and a Markdown summary.
An ambiguous target head in another PV or a parser failure is unresolved,
not a fourth outcome. The comparison of shot counts uses only instances
classifiable under all prompts at both shot counts.

Changes in categorical disagreement have instance-paired bootstrap intervals
(default 20,000 resamples, seed 42) and exact two-sided McNemar tests. These
are conditional on parser labels and are not equivalence tests. In particular,
`other_expression` does not establish meaning preservation. No claim of
quality or robustness should follow solely from that label.
