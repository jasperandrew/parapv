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

**One script per test/phase**, each with subcommands (`python pilot/<script>.py <subcommand>`).
Shared infra (`common.py`, `llm.py`) stays separate.

```
config.yaml          single source of truth (PVs, domains, readings, k, model/params)
common.py            shared paths + helpers (config load, id derivation, rendering)
llm.py               provider-agnostic LLM access (gpt | gemini); JSON out; keys from ../.env

binary.py            # phase 1 — binary figurative/literal (SUPERSEDED)
    generate [PV…]     config + seeds -> minimal-pair dialogues -> data/items.jsonl
    validate           schema + balance + minimal-pair + PV-presence checks
    probe              classify items figurative/literal -> results/binary/
    probe-action       label-vs-action variant probe -> results/binary/

calibration.py       # phase 2 — calibrate the scheme vs classic human gold
    calibrate [--mode holistic|decomposed] [--score]   model rates gold PVs 3-way vs Bannard/McCarthy
    ceiling            human inter-annotator ceiling from McCarthy's 3 judges (no API)

typology.py          # phase 2 — the decomposed + particle-function representation
    validate [--score]   type-level rate + per-axis validation vs gold (DECOUPLED token prompt)
    token-demo         token-level minimal-pair demo
    axis-check         is particle_function independent of compositionality? (no API)

corpus.py            # phase 2 — token-level validation on naturalistic GUM text
    extract            pull naturalistic PV occurrences from GUM (compound:prt) (no API)
    run                token-level typology over the GUM sample
    verdict            read back the ok/fix sheet (vs shown model) -> agreement (no API)
    blind --make|--score   blind independent annotation (no model shown) -> agreement
    annotate [--fresh]   interactive one-at-a-time prompt that fills the blind sheet
    fresh --make|--score   out-of-sample re-validation of the token prompt on a fresh GUM slice

paraphrase.py        # quiz: rate how well single-verb rewrites preserve a PV's in-context meaning
    generate           LLM proposes correct + wrong-sense + topical rewrites for the seeds (LLM calls)
    validate           read the filled sheet -> human gold (no API)
    evaluate           model rates each rewrite 0-100 -> top-1 / margin / fooling-by-type metrics

bannard_replicate.py # replicate Bannard et al. 2003 entailment experiment with the model
                       model as annotator on 40 VPCs x 5 BNC sentences; vs human majority; --score

data/                inputs
  seeds.yaml           per-PV glosses + verb inflections (phase 1)
  actions.yaml         per-PV action options (phase 1, probe-action)
  items.jsonl          generated binary pilot items (phase 1)
  corpus_items.jsonl   sampled GUM PV occurrences (phase 2)
  corpus_items_fresh.jsonl  non-overlapping re-validation slice (phase 2)
  corpus_pvs.jsonl     full GUM extraction (phase 2)
  paraphrase_seeds.yaml  10 curated polysemous-PV items for the paraphrase probe

docs (this folder)   README.md · REPORT.md · CALIBRATION.md · TYPOLOGY.md · PARAPHRASE.md

results/
  binary/            phase-1 predictions + metrics (+ report_generated.md)
  calibration/       calibrate ratings + metrics (holistic, decomposed)
  typology/          typology ratings, metrics, token demo
  corpus/            corpus run output + corpus_validation.csv (human sheet)
  bannard/           bannard_replicate ratings + metrics
  paraphrase/        candidates + validation sheet + gold + eval metrics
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
python pilot/calibration.py calibrate --mode decomposed   # calibrate vs gold (LLM calls)
python pilot/calibration.py ceiling                       # human ceiling (no API)
python pilot/typology.py validate                         # scheme + per-axis validation (LLM calls)
python pilot/typology.py token-demo                       # token-level minimal-pair demo
python pilot/corpus.py extract                            # GUM -> data/corpus_*.jsonl (no API)
python pilot/corpus.py run                                # token-level dry-run (LLM calls)
#   validation (no API) — recommended: interactive, blind, model hidden:
python pilot/corpus.py annotate                           #   prompts each item, fills the blind sheet
python pilot/corpus.py blind --score                      #   (annotate also prints this on quit)
#   alternatives: edit results/corpus/corpus_blind.csv by hand (corpus.py blind --make),
#   or the quicker verdict protocol vs the shown model output (corpus.py verdict).
#   out-of-sample re-validation of the (decoupled) token prompt on a fresh slice:
python pilot/corpus.py fresh --make                       #   sample fresh non-overlapping items + run
python pilot/corpus.py annotate --fresh                   #   annotate them blind, then:
python pilot/corpus.py fresh --score                      #   agreement vs the promoted prompt

# paraphrase-substitution probe (curated seeds; human validates gold)
python pilot/paraphrase.py generate                       # propose rewrites + write validation sheet (LLM)
#   then mark human_preserves (y/n) in results/paraphrase/paraphrase_validation.csv
python pilot/paraphrase.py validate                       # filled sheet -> gold (no API)
python pilot/paraphrase.py evaluate                       # model rates rewrites 0-100 -> metrics (LLM)

# replicate Bannard et al. 2003 entailment experiment with the model
python pilot/bannard_replicate.py                         # 40 VPCs (LLM calls); --score re-scores

# phase 1 (superseded; kept for reproducibility)
python pilot/binary.py generate && python pilot/binary.py validate && python pilot/binary.py probe
```

`--score` (calibration calibrate, typology validate, corpus blind/fresh, bannard_replicate)
re-scores from cached ratings without any API calls.

## Changing scope (phase 1)
Edit `config.yaml` only — swap a PV, add a domain, set `k: 2`. Item ids, the expected set,
and all checks re-derive. Id format: `{domain}_{pv_slug}_{reading}` (`_<n>` suffix when `k>1`).
```
