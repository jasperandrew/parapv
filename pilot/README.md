# PV pilot

Proof-of-concept work for the phrasal-verb study. It ran in **two phases**; the second
supersedes the first.

1. **Binary (superseded)** — classify a target PV in a short dialogue as *figurative* vs
   *literal*. Outcome: **no-go** — the task is saturated (~98%) and ill-posed (not every PV
   has a literal/figurative boundary). See `REPORT.md` Part 1.
2. **Compositionality (active)** — annotate PV occurrences with a **decomposed +
   particle-function** representation, with a frontier LLM as the annotation engine,
   calibrated against independent human gold. See `CALIBRATION.md`, `TYPOLOGY.md`, and
   `REPORT.md` Part 2.

## Layout

```
config.yaml          single source of truth (PVs, domains, readings, k, model/params)
common.py            shared paths + helpers (config load, id derivation, rendering)
llm.py               provider-agnostic LLM access (gpt | gemini); JSON out; keys from ../.env

# phase 2 — compositionality (active)
calibrate.py         model rates classic-gold PVs 3-way; --mode holistic|decomposed, --score
anno_ceiling.py      human inter-annotator ceiling from McCarthy's 3 judges (no API)
typology.py          decomposed + particle-function scheme (DECOUPLED token prompt); type-level + --token-demo
particle_axis_check.py   is the particle typology independent of compositionality? (no API)
extract_pvs.py       pull naturalistic PV occurrences from GUM (compound:prt)
run_corpus.py        token-level typology over the GUM sample
score_corpus.py      read back the verdict sheet (ok/fix vs shown model) -> agreement
blind_validate.py    blind independent annotation (no model shown) -> agreement; --make / --score
annotate.py          interactive one-at-a-time prompt that fills the blind sheet; --fresh drives the re-validation slice
fresh_slice.py       out-of-sample re-validation of the token prompt on a fresh non-overlapping GUM slice; --make / --score

# phase 1 — binary (superseded)
generate.py          config + seeds -> minimal-pair dialogues -> data/items.jsonl
validate.py          schema + balance + minimal-pair + PV-presence checks
probe.py             classify items figurative/literal -> results/binary/
probe_action.py      label-vs-action variant probe -> results/binary/

data/                inputs
  seeds.yaml           per-PV glosses + verb inflections (phase 1)
  actions.yaml         per-PV action options (phase 1, probe_action)
  items.jsonl          generated binary pilot items (phase 1)
  corpus_items.jsonl   sampled GUM PV occurrences (phase 2)
  corpus_items_fresh.jsonl  non-overlapping re-validation slice (phase 2)
  corpus_pvs.jsonl     full GUM extraction (phase 2)

docs (this folder)   README.md · REPORT.md · CALIBRATION.md · TYPOLOGY.md

results/
  binary/            phase-1 predictions + metrics (+ report_generated.md)
  calibration/       calibrate.py ratings + metrics (holistic, decomposed)
  typology/          typology.py ratings, metrics, token demo
  corpus/            run_corpus.py output + corpus_validation.csv (human sheet)
```

External human gold + corpora live under `../data/external/` (McCarthy, Bannard, GUM);
see `../DATASETS.md`.

## Run (from the project root, env activated)

Keys come from the environment; put them in `../.env` (loaded automatically):
```
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...        # only if using the gemini provider
```
Switch model in `config.yaml` (`gpt` or `gemini`); add a provider by extending `llm.py`.

```bash
conda activate pv

# phase 2 (active)
python pilot/calibrate.py --mode decomposed   # calibrate vs gold (LLM calls)
python pilot/anno_ceiling.py                   # human ceiling (no API)
python pilot/typology.py                       # scheme + per-axis validation (LLM calls)
python pilot/typology.py --token-demo          # token-level minimal-pair demo
python pilot/extract_pvs.py                    # GUM -> data/corpus_*.jsonl (no API)
python pilot/run_corpus.py                     # token-level dry-run (LLM calls)
#   validation (no API) — recommended: interactive, blind, model hidden:
python pilot/annotate.py                       #   prompts each item, fills the blind sheet
python pilot/blind_validate.py --score         #   (annotate.py also prints this on quit)
#   alternatives: edit results/corpus/corpus_blind.csv by hand (blind_validate.py --make),
#   or the quicker verdict protocol vs the shown model output (score_corpus.py).
#   out-of-sample re-validation of the (decoupled) token prompt on a fresh slice:
python pilot/fresh_slice.py --make             #   sample fresh non-overlapping items + run
python pilot/annotate.py --fresh               #   annotate them blind, then:
python pilot/fresh_slice.py --score            #   agreement vs the promoted prompt

# phase 1 (superseded; kept for reproducibility)
python pilot/generate.py && python pilot/validate.py && python pilot/probe.py
```

`--score` (calibrate, typology) re-scores from cached ratings without any API calls.

## Changing scope (phase 1)
Edit `config.yaml` only — swap a PV, add a domain, set `k: 2`. Item ids, the expected set,
and all checks re-derive. Id format: `{domain}_{pv_slug}_{reading}` (`_<n>` suffix when `k>1`).
```
