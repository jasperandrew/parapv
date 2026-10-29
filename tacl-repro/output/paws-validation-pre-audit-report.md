# PAWS PV validation report

Pre-audit model-output summary; it is not an estimate of human-valid paraphrases.

## Run coverage

- Records: 3,665 successful / 3,665 total
- Failed requests: 0
- Judge/model: jev/jev-1.13.0

| Source set | Total | Successful |
| --- | ---: | ---: |
| labeled_final | 364 | 364 |
| labeled_swap | 3 | 3 |
| unlabeled_final | 3,298 | 3,298 |

## Model decisions

- Meaning preserved: 1,885 yes; 1,780 no
- Reference usable: 3,181 yes; 484 no
- Strict task-eligible (derived, not a separate Jev judgment): 1,090 (29.7%)
  Requires: meaning preserved = yes; reference usable = yes; PV handling = `other_equivalent`.

| PV handling | Count |
| --- | ---: |
| changed_non_equivalently | 469 |
| head_only | 1,538 |
| other_equivalent | 1,337 |
| retained | 321 |

## Uncalibrated confidence

These values are not calibrated until the blinded human audit is complete.

| Judgment | Mean selected-label confidence |
| --- | ---: |
| meaning preserved | 76.3% |
| reference usable | 84.4% |
| pv handling | 84.2% |

---

Mean per-record minimum confidence: 68.6%. (For each record, take the lowest selected-label confidence across the three judgments, then average those minima.)

| Minimum-confidence bucket | Count |
| --- | ---: |
| 0.2–0.3 | 1 |
| 0.3–0.4 | 28 |
| 0.4–0.5 | 121 |
| 0.5–0.6 | 1,016 |
| 0.6–0.7 | 866 |
| 0.7–0.8 | 694 |
| 0.8–0.9 | 596 |
| 0.9–1.0 | 343 |


## Existing reviewed development set

| Run | Semantic accuracy | Balanced accuracy | PV-type accuracy |
| --- | ---: | ---: | ---: |
| jev | 68.0% | 71.2% | 81.2% |
| gpt | 62.0% | 67.1% | 37.5% |
