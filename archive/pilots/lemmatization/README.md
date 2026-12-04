# ParaPV lemmatization pilot

This standalone benchmark compares verb-head lemmatizers on fixed Stanza
verb–particle spans. It reads the ParaPV references, reviewed repair table,
and McCarthy inventory as local inputs.

## Reproduce the pilot

From the repository root, with the `pv` environment active and its cached
Stanza English and spaCy `en_core_web_trf` models installed:

```sh
python -m pip install --no-deps --target pilot/lemmatization/output/deps -r pilot/lemmatization/requirements.txt
python pilot/lemmatization/benchmark.py prepare
PYTHONPATH=pilot/lemmatization/output/deps python pilot/lemmatization/benchmark.py predict
python pilot/lemmatization/benchmark.py score --draft-labels pilot/lemmatization/draft-labels.csv
python -m unittest discover -s pilot/lemmatization
```

Preparation uses CUDA by default. Run it where the GPU is accessible, or use
`prepare --cpu`. Use a fresh `--output` directory to repeat preparation and
pass that directory to all three commands. The default output directory is
ignored by Git.

For a fresh review, fill in the `gold` column of `output/review.csv` before
opening the predictions. Leave uncertain labels blank and put the reason in
`note`. Run `score` without `--draft-labels` to use the edited sheet. The saved
draft labels contain IDs, lemmas, and review notes for the first run.

## First CUDA run

| Method | Ordinary targets | Reviewed repair targets |
| --- | ---: | ---: |
| Stanza | 58/58 | 0/226 |
| LemmInflect | 58/58 | 207/226 |
| spaCy | 57/58 | 203/226 |

The ordinary sample is balanced across four corpora and its labels are
provisional. One repeated target and one unclear expression were unscored.
The repair cohort was selected from historically incorrect lemmas. These
results measure recovery on that challenge set and accuracy in the sampled
ordinary cases.

The generated report shows alignment coverage, paired fixes and regressions,
abstentions, and McCarthy inventory matches. The audit retains input hashes,
model and package versions, the device, and each example's predictions.
