# 50-item multi-prompt pilot: preliminary report

600/600 expected generations completed successfully. No missing, extra, or
duplicate configurations. Manifest and current corpus hashes agree. Inputs and
references match the corpus; seeded selection and demonstration controls pass.
All 13 currently excluded IDs are absent.

| Mode | Shots | Mean distinct strings / 3 | Items with multiple strings |
| --- | ---: | ---: | ---: |
| Target unspecified | 0 | 2.78 | 50/50 |
| Target unspecified | 5 | 1.98 | 36/50 |
| Target specified | 0 | 2.52 | 45/50 |
| Target specified | 5 | 1.74 | 28/50 |

Whitespace-normalized string differences establish prompt sensitivity, not
semantic multiplicity or quality. For example, five-shot target-specified
outputs for `handed over` use both `transferred` and `delivered`; for
`brought on`, all three use `introduced`, although surrounding wording differs.
The usefulness of each alternative still requires review.

`prompt-side-by-side-review.csv` aligns all three outputs for each of the 200
item/mode/shot blocks and has blank useful-distinct-paraphrase and notes fields.
`prompt-pairwise.csv` compares each pair of prompts. `run-integrity.json`
records structural checks. `input-review-candidates.csv` records five newly
flagged input issues, including a clear `appoint up` extraction artifact. These
candidates have not been added to the exclusion log or removed from summaries.

Five completions include extra Paraphrase/Phrasal Verb annotations, all in
target-specified zero-shot prompt 2 (5/50 in that condition). There are 11 exact
input copies: 8 target-specified five-shot and 3 unspecified five-shot. These
are model outcomes, not generation-pipeline errors. No full parser/BERTScore
analysis or exhaustive semantic review has been run.
