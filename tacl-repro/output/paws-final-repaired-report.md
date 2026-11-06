# PAWS final repaired corpus

Retain baseline meaning/usable pairs; use the first accepted Terra repair; use Sol only when Terra has no accepted repair; do not exclude by confidence; apply explicit instance exclusions.

- Final records: 3494
- Baseline successful records: 3665
- Explicit baseline repair queue: 1813
- Sol recoveries where Terra had no accepted repair: 129
- Excluded unresolved parents: 158
- Explicitly excluded accepted pairs: 13
- Confidence review flags (< 0.70): 1408

## Final source

| Source | Count |
| --- | ---: |
| original | 1843 |
| sol_repair | 129 |
| terra_repair | 1522 |

## PV handling

| Handling | Count |
| --- | ---: |
| changed_non_equivalently | 7 |
| head_only | 705 |
| other_equivalent | 2199 |
| retained | 583 |

## Source set

| Source set | Count |
| --- | ---: |
| labeled_final | 341 |
| labeled_swap | 3 |
| unlabeled_final | 3150 |

## Explicit instance exclusions

- labeled_final:train:47003: Invalid target extraction: 'wrote in' a publication
- labeled_final:train:8398: Invalid target extraction: 'wrote in' a publication
- unlabeled_final:train:136498: Invalid target extraction: 'received up'
- unlabeled_final:train:146424: Invalid target extraction: 'wrote in' a publication
- unlabeled_final:train:179472: Invalid target extraction: 'received up'
- unlabeled_final:train:210058: Invalid target extraction: 'wrote in' a publication
- unlabeled_final:train:318709: Invalid target extraction: 'received up'
- unlabeled_final:train:377335: Invalid target extraction: 'wrote in' a publication
- unlabeled_final:train:472817: Invalid target extraction: 'wrote in' a publication
- unlabeled_final:train:598862: Invalid target extraction: 'received up'
- unlabeled_final:validation:264: Invalid target extraction: 'wrote in' a publication
- unlabeled_final:validation:3027: Invalid target extraction: 'wrote in' a publication
- unlabeled_final:validation:9597: Invalid target extraction: 'wrote in' a publication
