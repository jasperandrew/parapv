# Handoff

## Project Context

This project seeks same-form English phrasal-verb sentence pairs that differ in
sense and have a clear compositional versus non-compositional contrast. The
eventual use is causal analysis/intervention with TransformerLens. Candidate
pairs must be independently reviewed; model-generated content is not gold.

The active work has moved away from using GUM as the main vocabulary source:
GUM is useful for attested examples but had limited distinct PV coverage. Direct
open-model generation also had low strict-pair yield. The current direction is
lemma-conditioned generation over a larger, independently sourced PV inventory.

## Current Task: Wiktionary Candidate Inventory

`pilot/wiktionary_inventory.py` retrieves members of English Wiktionary's
`Category:English phrasal verbs` through the MediaWiki API. It keeps two-word,
alphabetic forms with at least two top-level English `Verb` definition lines.
Definitions, examples, and raw API responses are not written to disk.

The script now also extracts explicit usage/quotation examples transiently,
parses them with Stanza, and stores aggregate evidence that the target lemma
appears as a UD `compound:prt` relation. It writes these CSV columns:

```text
pv,sense_count,revision_id,retrieved_at,example_count,vpc_example_count,has_vpc_example
```

The parsing rules, provenance, and no-source-text-retention policy are comments
in the script. Transitivity was deliberately not retained: Wiktionary labels
are sparse and inconsistent, and transitivity should instead be assessed from
the generated pair's syntax.

### Current Artifacts

- `pilot/data/wiktionary_multisense_pv_candidates.json`: prior completed full
  crawl, retained only because it existed before the CSV switch.
- `pilot/data/wiktionary_multisense_pv_candidates.csv`: a local conversion of
  that prior JSON. It currently has only the original four columns (`pv`,
  `sense_count`, `revision_id`, `retrieved_at`).
- The completed crawl processed 5,169 category members and retained 2,320
  two-word candidates with `sense_count >= 2`.

The updated script has not been run over the full category yet. Running it will
overwrite the CSV with the seven-column version above. It uses a one-second
request interval and backs off on HTTP 429 responses.

Run from the activated `pv` conda environment:

```bash
python pilot/wiktionary_inventory.py --limit 5 --output /tmp/wiki-test.csv
python pilot/wiktionary_inventory.py
```

The limited live test passed after fixing a stale generator return in `pages()`:
it produced a valid CSV with one eligible candidate from five category members.
An offline mocked Stanza/example test also passed.

### Open Question

Decide whether Wiktionary example sentences may be retained and used as source
sentences under CC BY-SA rather than only processed transiently. If doing so,
record the exact revision/source URL and satisfy attribution/share-alike and any
separate quotation-source terms. The current implementation intentionally does
not retain them.

## Existing Generation Work

- `colab/qwen_minimal_pair_generation.ipynb` and
  `colab/gemma_minimal_pair_generation.ipynb` generate open-model candidates.
- Across the saved zero-shot and one-shot runs: 365 candidates, 348 nominally
  two-word PV candidates, and 40 distinct normalized PV lemmas.
- The one-shot review set is in `pilot/results/open_generation_oneshot/`.
  Stanza retained 90 of 165 raw candidates, deduplicated to 86 pairs. It has
  24 PV lemmas. The annotation script supports persistent terminal review.
- Strict acceptance requires: grammatical/sensical, same VPC, different senses,
  different compositionality, a compositionally transparent versus
  non-compositional endpoint contrast, and Stanza-derived surface-form match.

Direct open generation should be treated as a baseline/candidate source, not as
the primary scalable discovery mechanism. The intended next generation condition
is: supply a Wiktionary-selected PV lemma, request several candidate sentence
pairs, use Stanza to verify generated VPCs, and apply the same human review.

## Repository Notes

The worktree is intentionally dirty, with numerous user-created/generated data,
notebooks, scripts, and results. Do not reset, delete, or overwrite unrelated
files. The current working environment is `conda activate pv`; Stanza English
resources are installed under its default cache location.
