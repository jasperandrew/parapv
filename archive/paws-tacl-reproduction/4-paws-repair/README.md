# Recompile the final corpus with explicit exclusions

Record input problems in `tacl-repro/data/paws-exclusions.csv`, with one
`parent_record_id,reason` per instance. The list currently excludes the
`received up` extraction in `unlabeled_final:train:136498`. Other questionable
items can be added after review.

Use the existing materialization command; it makes no API calls:

```bash
python tacl-repro/4-paws-repair/4-paws-repair.py \
  tacl-repro/output/paws-validation-all-jev.jsonl \
  --materialize-final \
  --terra-results tacl-repro/output/paws-repairs-gpt-6.1-terra-none.jsonl \
  --sol-results tacl-repro/output/paws-repairs-followup-805-gpt-6.1-sol-medium.jsonl \
  --exclusions-csv tacl-repro/data/paws-exclusions.csv \
  --final-output tacl-repro/output/paws-final-repaired-filtered.jsonl
```

This preserves the original final corpus, validation judgments, and repair
logs. Reports next to the filtered copy record the exclusions, reasons, and
CSV hash. Unknown IDs are rejected here rather than checked in the notebook.
The unresolved-parent file continues to describe failed repairs; manual
exclusions are recorded separately in the report.

Copy `paws-final-repaired-filtered.jsonl` to the notebook's `PROJECT_PATH`.
The notebook now uses this file. It keeps the same seeded ordering and takes
MAX_ITEMS from the eligible records, automatically filling places vacated by
excluded instances. Recompile and copy again whenever the exclusion list changes.

Apply input exclusions during this materialization step, before generation.
Analysis uses all instances in a run's manifest; it does not take an exclusion
list. Keep previous generation files intact as records of their original runs.
