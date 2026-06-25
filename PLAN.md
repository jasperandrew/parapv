# Plan: Open, fully-provenanced phrasal-verb dataset for LLM tasks

## Context

The three datasets currently in `data/` are all unusable for research for the same
reason — **provenance**:

- `ALL-IN-ONE.csv` / `ALL PVS (with definitions).xlsx` — Dagtan (2024) Mendeley set
  (DOI 10.17632/pf5gmfhkvp.1). Citable (CC BY 4.0) but its corpora (BDC/TDC) are
  undocumented/self-compiled and its definition column is almost certainly verbatim
  dictionary text. No accompanying paper exists, so the source is unverifiable.
- `generated-english-phrasal-verbs/` — GitHub `WithEnglishWeCan`, **no license at all**,
  definitions match Macmillan Online. Not redistributable, not provenanced.
- `phrasal-flash/` — a flashcard app, not a research source.

In every case the only salvageable part is the **bare list of phrasal-verb forms** (facts,
not copyrightable); all definitions/examples are tainted.

**Goal:** build a new dataset from openly-licensed, citable sources where **every field
traces to a documented origin**, shaped for LLM prompting / classification rather than the
old KWIC CSV. Per the user's choices: optimize for **internal use now, license TBD** (max
coverage, track per-field provenance), support **all four tasks** (VPC detection, sense
classification, compositionality, syntactic properties), and include **open-corpus example
sentences** in addition to dictionary examples.

## Sources (each documented with URL + version + license + access date)

**Lexicon layer (PV inventory + senses + definitions):**
- **PHaVE List** (Garnier & Schmitt 2015) — 150 highest-frequency PVs, sense splits with
  frequency %, learner definitions, examples. The gold sense backbone. Cite the paper.
- **Wiktionary** via **Kaikki.org / wiktextract** JSON (CC BY-SA) — broad coverage:
  PV headwords, glosses, examples, grammatical labels (transitive/intransitive, often
  separability notes), synonyms. Largest definition source.
- **WordNet** (Princeton, via the `wn` or `nltk` library; permissive license) — multiword
  verb lemmas with glosses + example, plus hypernym relations usable as a weak
  compositionality signal.

**Sentence / example layer (authentic examples + negatives):**
- **GUM corpus** (Georgetown, CC BY) — fully redistributable and **dependency-parsed**, so
  verb+particle (`compound:prt`) vs literal verb+preposition (`prep`/`case`) is directly
  readable. Default reproducible corpus.
- **OpenSubtitles (OPUS)** — optional volume booster for colloquial PVs; parsed locally
  with spaCy. Flagged separately because of its own license terms.
- **Tu & Roth (2012)** VPC set — 1,348 BNC sentences gold-labelled VPC vs literal. Used as
  the **gold test split for Task A** (and a compositionality signal).

> Sense alignment across sources is an unsolved research problem. We will **not**
> auto-merge senses; each source's senses are attached as separately-labelled candidate
> senses under the PV entry. Inventory is unioned on the normalized lemma.

## Output layout

```
build/
  00_fetch/        raw cached downloads + manifest.json (url, license, version, sha256, date)
  10_extract/      one normalized JSONL per source (phrave.jsonl, wiktionary.jsonl, wordnet.jsonl)
  20_merge/        phrasal_verbs.jsonl  (canonical, one record per PV lemma)
  30_corpus/       mined examples + silver negatives (parsed GUM / OpenSubtitles)
  40_tasks/        per-task prompt-ready JSONL with splits
dataset/
  phrasal_verbs.jsonl         # canonical lexicon (final)
  tasks/
    vpc_detection.jsonl       # Task A
    sense_classification.jsonl# Task B
    compositionality.jsonl    # Task C
    syntactic_properties.jsonl# Task D
  DATASOURCES.md              # per-source attribution, license, how-used
  schema/*.json               # JSON Schema for each file
  README.md
scripts/                      # pipeline stages (see below)
```

### Canonical record schema (`dataset/phrasal_verbs.jsonl`)

```json
{
  "id": "pv_0042",
  "lemma": "give up",
  "verb": "give",
  "particle": "up",
  "alt_forms": ["gives up", "gave up", "given up", "giving up"],
  "senses": [
    {
      "sense_id": "give_up.phrave.1",
      "definition": "to stop trying to do something",
      "definition_source": {"source": "phrave", "ref": "Garnier & Schmitt 2015", "license": "see DATASOURCES.md"},
      "freq_pct": 0.46,
      "compositionality": {"label": "idiomatic", "source": "phrave", "confidence": "gold"},
      "examples": [
        {"text": "She refused to give up.", "source": "gum", "license": "CC BY", "is_positive": true}
      ]
    }
  ],
  "syntax": {"transitivity": "transitive", "separable": true, "source": "corpus-silver"},
  "sources": ["phrave", "wiktionary", "wordnet"],
  "provenance": {"lemma": "union", "...": "per-field origin"}
}
```

### Task files (flattened, prompt-ready, with `split` train/dev/test)

- **A — `vpc_detection.jsonl`**: `{sentence, target_verb, target_particle, label: phrasal_verb|literal, label_source: tu_roth_gold|corpus_silver}`. Tu&Roth = gold test; corpus-mined = train/dev silver.
- **B — `sense_classification.jsonl`**: `{sentence, phrasal_verb, candidate_senses:[{sense_id,definition}], answer}`. Built from senses that have at least one example sentence.
- **C — `compositionality.jsonl`**: `{phrasal_verb, sense_id?, label: literal|idiomatic, source, confidence}`. Gold from PHaVE/Tu&Roth; rest silver (heuristic) and clearly marked.
- **D — `syntactic_properties.jsonl`**: `{phrasal_verb, transitivity, separable, source}`. From Wiktionary labels (gold-ish) + corpus parse evidence (silver).

## Pipeline (scripts, Python, deterministic + cached)

1. `scripts/00_fetch.py` — download/cache each source; write `manifest.json` with url,
   license, version, sha256, access date. Idempotent (skip if cached).
2. `scripts/10_extract_{phrave,wiktionary,wordnet}.py` — per-source → normalized JSONL.
   Filter Wiktionary/WordNet to phrasal-verb entries (POS = verb + multiword/particle).
3. `scripts/20_merge.py` — union inventory on normalized lemma; attach per-source senses;
   emit canonical `phrasal_verbs.jsonl` with `sources` + `provenance`.
4. `scripts/30_corpus_mine.py` — spaCy-parse corpus sentences; extract `compound:prt`
   occurrences as positives and literal verb+prep as negatives; derive **separability**
   (object between verb and particle?) and **transitivity** (presence of `dobj`) as silver
   labels; attach example sentences to matching senses.
5. `scripts/40_build_tasks.py` — emit the four task JSONLs with deterministic
   train/dev/test splits (Tu&Roth held out as gold test for A).
6. `scripts/99_validate.py` — JSON Schema validation + coverage/balance report.
7. `scripts/run.sh` (or `Makefile`) — orchestrates stages end to end.

Seed the inventory with the **salvaged PV-form list** mined from the existing three
datasets (forms only, all definitions discarded) so coverage isn't lost — then every entry
is re-documented from open sources. Old `data/` files are kept untouched as input only.

## Tooling / dependencies

Python 3, `requests`, `wn` (or `nltk` + wordnet), `spacy` + `en_core_web_sm`,
`jsonschema`. A `requirements.txt` / venv. No network calls at query time — all fetched
once into `build/00_fetch/` and cached.

## Provenance & licensing handling

- `dataset/DATASOURCES.md`: one section per source — full citation, URL, version/access
  date, license text/link, and exactly which fields it populates.
- Per-record `provenance` + per-field `*_source` so any cell is traceable.
- CC BY-SA (Wiktionary) content is tagged at field level; because release license is TBD,
  the build keeps it but the manifest makes it trivial to later strip BY-SA fields if a
  permissive release is chosen.

## Verification

1. `scripts/99_validate.py` passes JSON Schema for all output files.
2. Coverage report: total PV inventory size; % entries with ≥1 definition; senses/PV and
   examples/sense distributions; Task A positive/negative balance.
3. Gold checks: all 150 PHaVE PVs present with their senses; Tu&Roth gold loads and every
   row maps to a Task A test item.
4. Smoke test: load each `dataset/tasks/*.jsonl`, render one example into a sample LLM
   prompt, print it — confirms the files are directly promptable.
5. Manual eyeball of 10 random canonical records for provenance completeness.

## Out of scope (this pass)

- Manual gold annotation of compositionality beyond PHaVE/Tu&Roth (silver only, marked).
- Cross-source sense alignment/merging (kept separate by design).
- Emailing Dagtan about BDC/TDC (separate track; not needed for this build).
