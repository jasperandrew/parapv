# ParaPV

Independent Python workflow with one row per **exact source sentence**, separate
basic and PV-targeted GPT references, and a shared annotation of the source's
**designated** target construction or head. Run commands from the repository root.
Preparation, previews, materialization, and offline tests use Python 3.10+ and
its standard library. Paid generation additionally needs the `openai` package.
Jev pair judging and repair are optional separate passes. GPT generation needs
only OpenAI credentials; source annotation is an independent process.

## Prepare offline

```bash
python -m parapv prepare
```

Preparation imports existing pools without reparsing, rescanning corpora,
changing sentence orientation, correcting fragments, or making API calls.
All previous exhaustions remain eligible through the full prepared pools.
Keep every record in the supplied pools, including the 15 PAWS records previously
listed in `tacl-repro/data/paws-exclusions.csv`. That file is not read or applied;
Jev's source annotations will inform any later exclusion decisions. The verified
local import reconciles these counts:

| Dataset | Retained records | Exact sources | Historical basic imports | Basic generation pool | Targeted generation pool |
| --- | ---: | ---: | ---: | ---: | ---: |
| PAWS | 3,665 | 3,610 | 1,632 | 3,610 | 3,610 |
| MAGPIE | 1,114 | 1,110 | 1,037 | 1,110 | 1,110 |
| Tu/Roth | 878 | 878 | 837 | 878 | 878 |
| ParaAMR | 7,524 | 7,517 | 0 | 7,517 | 7,517 |
| ParaSCI | 4,903 | 2,608 | 0 | 2,608 | 2,608 |
| **Total** | **18,084** | **15,723** | **3,506** | **15,723** | **15,723** |

These are the unfiltered prepared pools; the generation-selection policy below
retains 12,857 sources for production. The preparation audit's legacy
`need_generation` counts sources lacking an import, not current-run pending work.

The current inputs have no cross-dataset exact-source overlaps. Deduplicate globally without normalization;
IDs are `parapv:<full SHA256 of exact UTF-8 source>`. Preserve all contributing
IDs, datasets, targets, original rows, orientation, released splits, annotations,
and provenance in `contributions`. Target surface/lemma conflicts stop
preparation with `prepared/diagnostics.json`.

Read-only inputs:

- `tacl-repro/output/paws-all-pvs-prepared.jsonl`
- `tacl-repro/output/{magpie,tu-roth,paraamr,parasci}-prepared/sources.jsonl`
- `tacl-repro/output/paws-final-repaired.jsonl`
- `tacl-repro/output/{magpie,tu-roth}-final.jsonl`

Import only finalized GPT generations/repairs with successful Jev meaning and
usability judgments. Highest saved Jev `uncalibrated_confidence` wins; ascending
original record ID, dataset, and reference text break ties. Missing confidence
sorts last. Every accepted alternative and original finalized row/judgment stays
in `accepted_alternatives` as provenance, alongside `imported_reference`.
Production selects current-run generations instead. Corpus references and perplexities remain historical
provenance; they do not enter generation, judging, or ranking.

The default workspace is `parapv/data/` (git-ignored). It contains byte-identical
snapshots of all eight input files, hashes, the import audit, sources, and saved
pilot IDs. `prepared/manifest.json` protects them. Preparation is idempotent for
the same input bytes and implementation; changed preparation inputs/settings
require a fresh workspace. Every command accepts `--work-dir PATH`; use the same
workspace for all stages. Existing prepared snapshots remain usable by both
prompt paths. No runtime imports or writes under `tacl-repro/` are used.

## Optional source annotation

Inspect source composition before choosing which generation path to run:

```bash
# Preview all 15,723 sources; no calls or output writes.
python -m parapv annotate --scope all

# Optional: explicitly execute the full Jev-only source-annotation pass.
python -m parapv annotate --scope all --run

# Attach available annotations and inspect coverage and ratios offline.
python -m parapv materialize
```

An optional `annotate --scope pilot --run` uses the saved 500-source full-pool
sample; its work counts toward the full run. Annotation does not automatically
start generation. Optional generation selection settings can use completed
annotations to restrict which sources are generated; see below. Annotation itself
covers the entire prepared pool, including imports and sources without references.

### Switch annotation target framing

`--annotation-mode full-construction|particle` selects the input framing for
`annotate` and the annotations to attach with `materialize`. The default is
`full-construction`; this is independent of generation's `--prompt-mode`.

| Annotation mode | Available target placeholders, alongside `{source_sentence}` | Interpretation |
| --- | --- | --- |
| `full-construction` | `{target_pv}`, `{target_pv_lemma}` | Classify the original extracted expression, as before |
| `particle` | `{target_head}`, `{target_head_start}`, `{target_word}`, `{target_word_start}` | Classify the target word's relationship to the designated verb |

Particle mode supplies the two words separately, without a combined expression
or lemma. For
`We take in our analysis the values as free parameters.`, its template variables are:

```json
{
  "source_sentence": "We take in our analysis the values as free parameters.",
  "target_head": "take",
  "target_head_start": 3,
  "target_word": "in",
  "target_word_start": 8
}
```

Both start indices are zero-based Python character offsets. The source sentence
is unchanged. Saved selection offsets identify the head and target word where
available; older pools use deterministic word matching. Repeated candidates use
the first matching occurrence, with ambiguity recorded in preview/event/export
`target_mapping` metadata. All 15,723 current sources map successfully. Two
malformed records have their candidate word before the head and remain eligible.
For multiword targets, use the first candidate after the head, skipping an
intervening object pronoun (`got it on` selects `on`; `get on with` also selects
`on`). Mapping evidence stays local and does not determine the linguistic class.
The model sees the variables placed in the selected rubric template; mapping
methods, the original pair in particle mode, and corpus/parser evidence remain local.

To compare the same first 100 sources using either framing:

```bash
# Read-only previews; inspect configuration and sample_inputs.
python -m parapv annotate --scope all --limit 100 --annotation-mode particle
python -m parapv annotate --scope all --limit 100 --annotation-mode full-construction

# Add --run to either command to execute it after editing the prompt.
# Remove --limit to extend the same mode's saved work to the full pool.
```

`--limit N` takes the first N sources in the chosen scope, including already
saved results. It never resets work or requests N additional annotations.
Both modes use the same prepared pool and saved pilot IDs, with independent
logs, summaries, configurations, and request keys in `annotation/<mode>/`.
Earlier logs directly under `annotation/` remain untouched and are not imported
into either new mode. Earlier `annotation/head-only/` runs also remain untouched;
particle mode starts independently in `annotation/particle/`. No migration is performed.

**Edit each mode's prompt independently:**

- `parapv/prompts/annotation/particle.txt`
- `parapv/prompts/annotation/full-construction.txt`

The text files retain the existing guidance, with mode-specific placeholder
sections at the end. Each mode also has a matching `<mode>.questions.json`
file for the typed question's instructions and choice descriptions. Keep the
`source_construction` key and four class names; edit their wording freely.
Place variables directly into the rubric text using named Python format
placeholders. For example, a particle prompt can say:

```text
What grammatical relationship, if any, does "{target_word}" have with
the designated verb "{target_head}" in this sentence?
{source_sentence}
```

The renderer replaces those placeholders with each source's values and sends
the resulting text as Jev's `state`. No raw JSON is appended. Full-construction
templates use `{target_pv}` and optionally `{target_pv_lemma}`; particle templates
must include `{target_head}` and `{target_word}`, with optional start-index
placeholders `{target_head_start}` and `{target_word_start}`. Both modes must
include `{source_sentence}`. Literal braces in
the template use `{{` and `}}`; braces inside source text remain unchanged.
Unknown/missing placeholders and malformed braces fail before any paid calls.
The `.questions.json` content is still passed separately as Jev's `questions`.

`--annotation-mode` selects both the corresponding prompt files and target
framing. Editing one mode's files does not change the other mode's configuration.
Previews show the template, questions, and file paths in `configuration`, plus
the actual substituted text in `sample_inputs[].rendered_state`.
Each run saves and binds those definitions; active clients use that saved
snapshot throughout the run. Editing a mode's prompt after it has started
requires a fresh work directory for the revised experiment.
Annotation can resume after compatible edits to the shared workflow or target
helpers when all request settings and schema versions still match. Before
resuming, it verifies every saved source's payload and rendered text against the
current renderer. The original configuration and completed judgments stay
unchanged, while new scopes/events record the current implementation hashes.
Changed adapters, prompts, questions, models, endpoints, input schemas, or source
pools still fail compatibility checks. Previews include `selected_pending_count`
so `--limit 200` with the first 100 already saved reports 100 pending requests.

Attach the intended mode explicitly when exporting:

```bash
python -m parapv materialize --annotation-mode particle --prompt-mode both
```

Every attached annotation identifies its mode. In particle mode, the four
choices describe the target word's role relative to the designated verb:
particle, head of a prepositional dependent, neither relationship, or insufficient
context. The existing four class keys are retained. Generation targets and
paraphrase acceptance are unchanged.
Top-level annotation exports reflect the selected mode; copies are retained in
`exports/annotations/<mode>/`. Costs aggregate both mode logs into separately
labelled groups; annotation forecasts use the selected mode's observed usage.
Materialization reads saved annotation specifications for historical judgments
without rebinding them to current prompt text or implementation. Execution still
checks current configuration compatibility before resuming a run.

Only exact source text, the selected target fields, the construction rubric, and
one typed-choice question go to Jev. References, previous judgments, corpus
labels, parser evidence, and surrounding context stay outside the request.

| Class | Meaning | `is_true_pv` |
| --- | --- | --- |
| `verb_particle` | Verb-particle construction; may have an additional preposition | true |
| `verb_preposition` | Verb with a prepositional dependent, with or without an expressed complement | false |
| `other` | Nonmatching expression, extraction artifact, or neither construction | false |
| `unclear` | Insufficient source context to determine the construction | null |

Category definitions live in the typed question's choice criteria. The rubric
provides construction guidance and separate examples: `looked the number up`,
`looked up the chimney`, and `put up with`.
It treats ordinary directional dependents as prepositional uses: `looked up`
meaning `looked upward` is `verb_preposition`, not a positive PV annotation.
This is an explicit construction-level convention; a preposition need not have
an expressed complement. Object placement is supporting evidence where that
alternation is available. `unclear` is a valid completed classification,
including when Jev is confident the context is insufficient.
Low confidence in a substantive label does not change that label to `unclear`.

Store `class`, full `probabilities`, `selected_option_probability`, Jev's native
`confidence` (null if absent), raw response, usage, model, rubric hash, and request
metadata. Native confidence and selected-option probability are separate values.
Annotation labels do not change paraphrase acceptance, reference ranking, or
paraphrase review flags. Optional generation selection can restrict the source
cohort before generation and recovery; it does not relabel annotations.

`annotation/<mode>/summary.json` includes `source_pv_distribution`; standalone
`annotation/<mode>/distribution.json` and `.md` provide overall/per-dataset class counts,
completed/pending/failed coverage, and:

- PV fraction among determinate labels:
  `verb_particle / (verb_particle + verb_preposition + other)`.
- Each class's proportion among all completed judgments, including `unclear`.
- Coverage fraction among all exact unique sources.

Empty denominators produce null. Counts use sources, not contributing records.
Errors remain separate from valid `unclear` judgments. A preview recomputes
partial coverage from saved logs after an interruption. Materialization writes
shared `exports/annotation-distribution.json` and `.md` and the full source table.

## Choose generation sources

Edit `parapv/data/generation-selection.json` (or the same filename under a custom
`--work-dir`) to configure source selection. The current workspace uses:

```json
{
  "version": 1,
  "enabled": true,
  "annotation_mode": "full-construction",
  "pv_only": true,
  "min_confidence": 0.7
}
```

This keeps `verb_particle` labels with Jev's native confidence **greater than or
equal to 0.70**, including exactly 0.70. It retains **12,857 exact source sentences**
and **14,824 original records**. Both modes generate for all **12,857 sources**,
including the 2,850 sources with historical imports. The excluded sources
are 1,448 non-PV labels and 1,418 PV labels below the cutoff.

Change `min_confidence` to any value from 0 to 1, or `null` for no confidence
cutoff. Set `pv_only` to `false` to allow other labels. Set `enabled` to `false`
to disable selection entirely. A workspace without this file uses the full
prepared pool. The annotation mode is independently configurable.

Generation, optional repair, new prompt experiments, exports, and generation
cost forecasts all use this rule. Filtering requires
completed annotations for the entire prepared pool; missing confidence is
excluded when a numeric cutoff is enabled. Prepared snapshots and the full
annotation table remain intact. Excluded sources appear in
`exports/generation-excluded.jsonl`, with labels, confidence, and reasons;
they are not counted as pending generation failures.

Generation previews show `generation_selection`, including retained/excluded
counts by dataset and the settings. The policy and annotation hashes are frozen
into generation configuration. Change settings before starting a run; changing
them after saved generation work requires a fresh run/workspace. Recovery uses
the same selected cohort. Active filtered runs protect their annotation snapshot
with a shared lock. Historical experiment reports still use their saved source
sets and templates.

## Generate first; optionally judge and repair later

Paid commands preview by default. New production runs default to **both prompt
modes, naturalistic wording, zero-shot**. Generation makes one GPT call per
eligible source, saves the result, and moves on without loading a Jev prompt,
constructing a Jev client, judging, or retrying for semantic quality.

```bash
# Preview both naturalistic prompts and the selected source counts.
python -m parapv generate --scope all

# Generate all references with GPT only, then export them offline.
python -m parapv generate --scope all --run
python -m parapv materialize

# Optional later passes, each separately previewable by omitting --run.
python -m parapv judge --scope all --run
python -m parapv repair --scope all --run
python -m parapv materialize

# Or limit optional validation and repair to PAWS.
python -m parapv judge --scope all --datasets paws --run
python -m parapv repair --scope all --datasets paws --run
```

Use `OPENAI_API_KEY` for generation. Only optional `judge`, `repair`, `annotate`,
and the separate `pilot` experiment require `JEV_API_KEY` (or `JEVMODEL_API_KEY`).
Environment values override repository-root `.env`. `JEV_API_URL`,
`--jev-endpoint`, and `--jev-model` configure Jev; defaults remain
`https://jevmodel.org/v1/systemone` and `jev-1.13.0`. Credentials are never logged.

`--prompt-mode basic|pv-span|both` selects the paths. `--prompt-style normal|naturalistic`
selects one wording style; new runs default to naturalistic, and subsequent
commands infer each path's saved style. The explicit equivalent is
`generate --prompt-mode both --prompt-style naturalistic`. Changing saved style
is rejected. Both paths generate their own references for every retained source,
including sources with historical imports. Imports remain source provenance.

`judge` evaluates saved GPT outputs once and never generates or repairs.
`repair` considers only completed Jev rejections, regenerates with Sol/medium,
and judges each replacement, stopping at the first acceptance or four completed
rejections. It never treats an unjudged reference or a service error as a rejection.
No optional process starts automatically. `recover` is an alias for `repair`.
You may judge a limited completed generation subset and extend it later; no full
primary-pool completion or frozen recovery queue is required.

`--scope pilot|all` defaults to pilot. Both production paths use the same saved
500-source pilot IDs, intersected with their eligible cohort. `--limit N` takes
the first N selected sources per path; saved work counts toward that limit.
`judge` and `repair` also accept `--datasets paws ...`; datasets restrict the
invocation, not the saved run, so a later pass can extend coverage.

The new logs use `generation/`, `judgment/`, and `repair/` under the workspace
(and `variants/pv-span/` for targeted output). Existing `primary/` and `recovery/`
logs are preserved as historical runs and are not mixed into the new production
pipeline. The prepared snapshot, source annotations, and selection policy remain
reusable. Historical imported references are preserved as provenance. There is
no need to delete old logs or repeat preparation/source annotation.

Generation prompts use named placeholders, like annotation prompts. Edit these
files directly; editing Python code is unnecessary:

- `parapv/prompts/generation/basic.txt`
- `parapv/prompts/generation/pv-span.txt`
- `parapv/prompts/generation/basic-naturalistic.txt`
- `parapv/prompts/generation/pv-span-naturalistic.txt`

The **basic** template preserves the previous complete input:

```text
Paraphrase the following sentence. Return only the paraphrase.

{source_sentence}
```

The **pv-span** template is:

```text
Replace only the designated target expression in the following sentence with an expression that is semantically equivalent within the sentence context. Keep all other text unchanged. Return only the complete sentence.

Source sentence:
{source_sentence}

Target expression: {target_pv}
Target lemma: {target_pv_lemma}
```

Only the template is sent, with its placeholders replaced once; no JSON or
additional instance text is appended. Basic supports `{source_sentence}`.
PV-span supports `{source_sentence}`, `{target_pv}`, and `{target_pv_lemma}`;
the sentence and target expression are required, while the lemma is optional.
You can move or repeat fields, and add fixed examples directly in the template.
Use `{{` and `}}` for literal braces in template text. Braces in inserted source
sentences remain literal. Invalid templates fail before paid calls.

Each mode's template is frozen when first loaded in a process. Edits take effect
on the next command, and changing a template requires a new generation run
directory once that mode has saved work. Generation template edits do not affect
annotation configuration. Previews include `configuration.prompt` and the first
three fully rendered `sample_inputs[].rendered_input` values for each mode.

Sources are not rewritten or marked up. Separated targets such
as `keep out` in `keep the prophets out` retain their saved annotation.

Both paths use `gpt-6.1-terra` with reasoning effort `none`. Each generates for
every retained source; historical imports are never selected as either mode's
current reference.

`both` executes independent paths sequentially. A saved generation in one does
not skip generation in the other. Each path makes one initial successful GPT
request per source; semantic retries happen only in the optional repair process.
Technical generation errors leave the source pending and retry on the next invocation.

Jev's pair-judgment prompt uses the same editable-file structure as generation
and annotation:

- `parapv/prompts/judgment/paraphrase.txt`: rubric, examples, and named placeholders.
- `parapv/prompts/judgment/paraphrase.questions.json`: meaning/usability questions
  and the four PV-handling criteria.

The template supports `{source_sentence}`, `{reference_sentence}`, `{target_pv}`,
and `{target_pv_lemma}`. The first three are required; the lemma is optional.
Only the fully substituted template is sent as Jev's state; no pair text or JSON
is appended. Move, repeat, or remove examples directly in the text file. Use
`{{` and `}}` for literal braces; inserted sentence text is substituted only once.
Question wording and criteria are editable, while question names, types, and
the four handling class names must retain their schema.

Optional judgment/repair processes and experiments save the exact template and
questions in their configurations. Clients use these bound snapshots throughout
a run. Invalid files fail before Jev calls; editing a judgment specification
requires a new judgment run after judgments have been saved. Generation itself
has no judgment specification or Jev settings in its configuration. Editing Jev
prompt files does not invalidate saved GPT generations or source annotations.

Jev receives the pair and target annotation. Acceptance requires **meaning preservation AND
reference usability**. PV handling and confidence are metadata; the existing
paraphrase review flag remains `uncalibrated_confidence < 0.70`.

Edit diagnostics are informational. For one literal occurrence of the target,
`pv_only_edit_verified` requires an unchanged prefix and suffix, plus a nonempty
replacement different from the target. Preserve case, whitespace, and punctuation
exactly. Separated/nonmatching/repeated target spans are `unverifiable` with a
null result; no parser or fuzzy span reconstruction is added. An unchanged output
or a broader rewording may still pass Jev and remain in the dataset.

## Prompt configuration experiment

The independent `pilot` command compares the notebook's full prompt grid on the
same held-out sources. Defaults are 50 sources, balanced to 10 per dataset;
`basic` and `pv-span`; normal and naturalistic wording; and 0, 1, or 5 examples.
That is **12 configurations × 50 sources = 600 GPT generations and 600 Jev
paraphrase judgments**. The model is Terra with reasoning effort `none`.

```bash
# Read-only preview: full configuration, example messages, and rough cost.
python -m parapv pilot

# Execute the comparison; rerun the same command to resume.
python -m parapv pilot --run

# Rebuild CSV and Markdown reports using the frozen saved specification.
python -m parapv pilot --report-only
```

Edit the four task templates before starting:

| Targeting | Normal | Naturalistic |
|---|---|---|
| Basic | `prompts/generation/basic.txt` | `prompts/generation/basic-naturalistic.txt` |
| Targeted | `prompts/generation/pv-span.txt` | `prompts/generation/pv-span-naturalistic.txt` |

Every source/example is inserted by named placeholder replacement. Examples use
alternating user/assistant messages, as in the notebook, followed by the current
source's user message. Normal templates are shared with production generation;
naturalistic templates are independent. The reviewed CSV pools are
`tacl-repro/data/target-unspecified-final-demos.csv` (36) and
`tacl-repro/data/target-specified-final-demos.csv` (16). The saved configuration
includes all demonstration text and source-file hashes.

Demonstration sentences are held out of evaluation. Each source's own target
lemma is excluded from its demonstrations. Selection is deterministic; normal
and naturalistic styles share demonstration identity and order, and the 1-shot
example is the first of the 5-shot examples. The sampler balances datasets and
uses the existing released-stratum sampler within each; missing strata fall
back to deterministic source ordering. No new dataset split is created.

Each cell generates **one fresh candidate**, including for sources with imported
production references. Meaning preservation and reference usability determine
acceptance; PV replacement is reported separately. Rejected candidates receive
no quality retries, so acceptance rates are comparable across configurations.
Technical failures remain resumable; a saved candidate awaiting Jev is reused
with the same idempotency key. There is no automatic winner or production
promotion. Unfiltered experiments can run concurrently with annotation; filtered
experiments use the completed annotation snapshot selected in the settings.

Runtime percentage covers all 600 source/configuration visits. Results are
independent of production logs under
`parapv/data/generation-pilots/prompt-grid/`:

- `config.json`: frozen templates, examples, model, sampling, and code hashes.
- `attempts.jsonl`: exact messages, example IDs, responses, usage, and judgments.
- `comparison.md` and `summary.json`: per-configuration acceptance, equivalent
  replacement, edit diagnostics, and observed cost.
- `side-by-side.csv`: aligned paraphrases for manual comparison.
- `review.csv`: every cell's source, output, judgments, and edit diagnostics.
- `by-dataset.csv`: quality counts within each dataset.
- `paired-comparisons.csv`: acceptance and equivalent-replacement disagreements
  on sources completed in both configurations.

Reports refresh after each configuration. A 100% progress display means every
selected cell was visited; service errors can still need resuming. Use completed
counts and paired comparisons when a run is partial. Local edit diagnostics do
not automatically reject separated targets or broader rewrites.

For a different experiment use a new label, for example
`python -m parapv pilot --pilot-name trial-2 --limit 100 --shots 0 1 5 --run`.
`--styles normal naturalistic`, `--prompt-mode basic|pv-span|both`, and `--seed`
are configurable. Changing templates, example pools, or settings after saved
work requires a new label. The cost preview is a rough characters/4 estimate;
reports use provider token usage and the existing editable pricing file.

## Resume and persistence

Repeat the same command to resume. Generation configuration binds prepared-source
hashes, selected cohort, prompt mode/style, GPT model/reasoning, rendered template,
and generation implementation. Judgment configuration separately binds that
generation identity and the Jev model, endpoint, rubric, and questions. Repair
binds both configurations. Changing bound settings is rejected before new calls.
Both modes are preflighted before a paid dual-mode invocation begins.

The eligibility expansion to include imported sources recognizes only the exact
compatible implementation change (including the earlier prompt-directory move).
Existing configurations and event identities stay unchanged; all prompt, model,
source, selection, and rendered-input checks still apply. New successes append
to the normal generation log. Before filling the historical-import gap, the
current workspace's normal `python -m parapv generate --scope all` preview shows:

| Mode | Already generated; skipped | Pending |
| --- | ---: | ---: |
| Basic | 10,007 | 2,850 |
| PV-targeted | 12,857 | 0 |

The pending basic sources match the historical imports exactly. The existing
`python -m parapv generate --scope all --run` command fills that gap without
repeating successful work. Paid execution remains user-launched. Then run
`python -m parapv materialize --prompt-mode both`; complete coverage is **12,857
current-run references per mode**, with zero selected historical imports.

Each process has its own configuration, scope log, attempt log, summary, and lock.
Annotation uses `annotation/<mode>/`. Commands use the existing immutable prepared
snapshot. Source annotation can be omitted unless the enabled generation-selection
policy explicitly requires it; the current workspace already has those annotations.

Successful initial generations, completed judgments (accepted or rejected), and
terminal repair results are skipped. Generated repair candidates are fsynced before
judging. A Jev service failure saves the candidate and deterministic idempotency key;
resume retries the same candidate without another GPT call. Technical errors consume
no completed repair attempts. Generation and judging requests have separate start
and finish timestamps, including failures, so timings can identify service latency.

Live CLI runs log timestamped progress to stderr at startup, after the first
source, roughly every 25 sources, and at the end of each variant. Each update
shows **processed/total and percentage**, elapsed time, recent processing rate,
and estimated time remaining. With `--prompt-mode both`, the total combines both
variants' selected source visits and the label identifies the active variant.
The denominator follows `--scope`; saved results are skipped during traversal.
Percentage measures visits, including sources with service errors; the final
log reports accepted, annotated, exhausted, pending, and unresolved error counts
for the eligible pool. ETA is approximate, especially while skipping saved work.
The final JSON report remains on stdout. Capture the runtime log with:

```bash
python -m parapv annotate --scope all --run 2>parapv/data/annotation-progress.log
```

Logging changes take effect when a command starts; an already running process
keeps its existing output format. Progress formatting does not change run
configuration bindings or resume behavior.

An interrupted final log fragment is archived as
`attempts.jsonl.interrupted-<fragment SHA256>` before execution truncates it.
Corruption elsewhere is rejected. Read-only previews report a torn tail until
execution repairs it. Provider responses lost before saving cannot be recovered
or priced locally. Locks prevent concurrent stage writers. Independent annotation
and unfiltered generation may run concurrently; filtered generation uses completed
annotations. Materialization refuses to race a writer.

## Exports and comparisons

```bash
python -m parapv materialize --prompt-mode both
```

Materialization can run before any paid work or after generation alone.
It reads the generation-first logs and never requires pair judgments. Both modes
select their own current-run GPT outputs. Accepted optional repairs
replace the corresponding rejected originals in the selected export. There is
no automatic cross-prompt winner.

With `--prompt-mode both` (the default), materialization also produces the final
paired dataset once both modes cover the full selected cohort and the selected
source-annotation mode is complete:

- `exports/parapv.csv`: exactly `id,target_pv,source,basic_rephrase,pv_rephrase`.
- `exports/parapv-metadata.jsonl`: exactly `id`, sorted `record_ids`, and
  `jev_rating`, containing native source-classification `confidence` and the
  unchanged `probabilities` mapping (`verb_particle`, `verb_preposition`, `other`,
  `unclear`). Missing native values remain null; confidence never falls back to
  the selected-option probability or a pair judgment.
- `exports/parapv-factsheet.md`: shared models, settings, exact saved prompts,
  annotation definitions, corpus descriptions, input hashes, and aggregate counts.

Integer IDs start at 1, assigned by sorting existing source IDs, and match in
both files in the same order. Targets retain their recorded surface expressions;
all sentence text, including whitespace, quotes, and newlines, is preserved using
UTF-8 and standard CSV quoting. The compact rows contain no model, dataset, or
lemma fields. For the current approved cohort, expect **12,857 rows in each
file**, tracking **14,824 original records**. Counts follow the saved selection
policy rather than being hard-coded into the exporter.

`comparison-report.json` and the command result include `final_dataset`: status,
selected-source count, missing references per mode, missing annotations, row count,
and hashes of the completed dataset files. While coverage is incomplete, audit
exports still refresh and the paired dataset is withheld. A later rejection or
incomplete annotation mode withdraws a previously exported pair on the next
dual-mode materialization; accepted repairs restore it. Single-mode commands
refresh only their audit exports and leave any existing paired dataset alone.
Materialization uses the existing writer locks and refuses to race generation;
run it after the active generation command exits.

Detailed audit files remain separate:

- `exports/references.jsonl` is the selected-reference audit export. Each row has
  `judgment_status`: `unjudged`, `error` (Jev failed), or `accepted`. Unjudged/error
  rows have null Jev judgment and review flag; they are never labeled accepted.
- `exports/accepted.jsonl` contains only current-run judged acceptances. It omits
  unjudged GPT outputs and historical imports.
- `exports/unresolved.jsonl` contains sources lacking a generation and judged
  rejections without an accepted repair, with saved candidates and error traces.
  A source with a historical import remains unresolved until its current-run
  generation succeeds; the import is never a fallback reference.
- Targeted output uses `exports/pv-span/` with the same filenames.
- Shared `exports/source-annotations.jsonl` covers all prepared sources, explicitly
  recording completed, failed, or missing annotation. `generation-excluded.jsonl`
  records exclusions under the existing source-selection policy.
- With both modes, `exports/prompt-comparison.jsonl` records each path's reference,
  validation status, model/stage, and historical reuse. Reports separate unjudged
  references, judged acceptances, errors, repairs, imports, and unresolved sources.

Full original provenance and generation/judgment traces remain in exported rows.
The original initial GPT responses always remain in the generation log even after
optional repairs. Historical imports remain source provenance and are never
selected in the comparison; `historical_reuse` is false for both modes.

## Cost reporting

Generation, pair judging, repair, and source annotation are separate costs.
The forecast exposes `variants.*.generation_once_usd` for the GPT-only pass and
`optional_judgment_once_usd` for optional pair judging. Its older full-workflow
ranges remain estimates for choosing to run repeated judging and repair, not a
required cost for generation. No billing provider is changed or credits purchased.
Production forecasts count every retained source in both modes, including sources
with historical imports. These are full-pass estimates, including saved work.

Prices recorded as of **2026-11-16**, in USD per million tokens:

| Service | Input | Output |
| --- | ---: | ---: |
| GPT-6.1 Terra, standard | $1.00 | $5.00 |
| GPT-6.1 Sol, standard | $2.00 | $10.00 |
| Configured `jevmodel.org`, Starter rate | $0.66 | Free |
| Direct TypeSafe, for comparison | $0.042 | Free |

Sources: [OpenAI pricing](https://developers.openai.com/api/docs/pricing),
[configured Jev provider](https://jevmodel.org/pricing/), and
[TypeSafe pricing](https://help.typesafe.ai/articles/5187202169-how-much-does-jev-cost).
Provider packs or discounts may lower rates; these are consumption estimates,
not credit-purchase amounts or invoices.

Execution/materialization creates `cost-pricing.json` outside scientific run
configuration. Edit its rates/date to match your account; this changes reports
without resetting or invalidating generation. Prices do not participate in
scientific configuration hashes.

Stage summaries and `costs.json` report that stage's saved generation and Jev
usage. Run `materialize` after annotation and after the generation pilot to
refresh shared `exports/costs.json`, which aggregates all variants and annotation
once and updates the full-workflow forecast using observed token means.

Forecast defaults: 50/110 generation input tokens for basic/targeted, 30 Terra
output tokens, 40 extra output tokens for Sol reasoning, 950 Jev pair-input tokens,
and 650 source-annotation input tokens. Assume 1.3–1.5 primary attempts and
5–10% reaching recovery with 2–2.5 recovery attempts. Observed saved usage replaces
these defaults where available. The forecast includes all work, not an extra
charge to add on top of the pilot.

Saved candidates are counted once across generated/error/completed events.
Reasoning is already included in `output_tokens` and is not charged twice.
Historical imports themselves incur zero new cost; current-run generation for
those sources is counted normally. Missing usage and unknown endpoint/model rates
are marked incomplete/unpriced rather than silently reported as zero. Use
`known_cost_usd` for the priced subtotal; `estimated_cost_usd` is null when the
saved usage cannot all be priced. Unsaved responses cannot be accounted for.

## Offline verification

```bash
python -m unittest discover -s parapv/tests -v
```

Fixtures and mocked clients cover import/deduplication/conflicts, unfiltered source retention,
reference ranking, both exact prompt inputs, import isolation, independent
legacy budgets/recovery queues, generation-first defaults, optional judging,
PAWS-only validation, unjudged exports, shared pilots, configuration protection, candidate
retries, interruption, source-only annotation, all construction classes,
particle and full-construction framing, occurrence mapping, independent mode
logs, identical limited samples, mode selection in exports and cost forecasts,
native confidence versus selected probability, ratios and empty denominators,
annotation independence, paired exports, edit diagnostics, and cost accounting
without double-counting pilot or reasoning tokens. No test makes network or paid
calls. Preparation enforces approved real-input counts separately.
