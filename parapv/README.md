# ParaPV

ParaPV builds a paired paraphrase dataset with one row per exact source sentence,
a basic GPT paraphrase, a PV-targeted GPT paraphrase, and a Jev annotation of
the source construction.

## Quick start

Run commands from the repository root with Python 3.10 or later. Place the input
files under `parapv/data/`:

| Directory | Required files |
| --- | --- |
| `pools/` | `paws.jsonl`, `magpie.jsonl`, `tu_roth_2012.jsonl`, `paraamr.jsonl`, `parasci.jsonl` |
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

Preparation, logs, and exports default to `parapv/output/`. Pass the same
`--work-dir PATH` to each command to keep a separate run. Annotation and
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
`parapv/output/source-builds/`. Use `--out-dir` to choose a directory and
manually promote reviewed outputs to the pool filenames above. The parsing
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

## Experiments

Use `--help` with any of these commands to see the experiment's options:

```bash
python -m parapv.experiments.prompt_grid --help
python -m parapv.experiments.jev_batching --help
python -m parapv.experiments.idiomaticity --help
python -m parapv.experiments.meaning --help
python -m parapv.experiments.meaning_expansion --help
```
