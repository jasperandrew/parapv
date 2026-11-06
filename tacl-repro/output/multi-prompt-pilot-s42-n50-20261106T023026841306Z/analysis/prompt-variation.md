# Variation between prompts

Prompt variants: prompt_1, prompt_2, prompt_3.

Comparisons pair the same instance within each mode, demonstration policy, and shot count. Demonstration IDs/order must match across recorded variants.

## Pairwise differences

| Mode               | Policy       | Shots | Pair                 | Different / paired | Unpaired | Mean distance | Median distance | Different ignoring case/punctuation |
| ------------------ | ------------ | ----: | -------------------- | -----------------: | -------: | ------------: | --------------: | ----------------------------------: |
| target_specified   | complex_only |     0 | prompt_1 vs prompt_2 |              35/50 |        0 |         0.150 |           0.106 |                               34/50 |
| target_specified   | complex_only |     0 | prompt_1 vs prompt_3 |              42/50 |        0 |         0.191 |           0.164 |                               42/50 |
| target_specified   | complex_only |     0 | prompt_2 vs prompt_3 |              44/50 |        0 |         0.201 |           0.152 |                               43/50 |
| target_specified   | complex_only |     5 | prompt_1 vs prompt_2 |              24/50 |        0 |         0.056 |           0.000 |                               21/50 |
| target_specified   | complex_only |     5 | prompt_1 vs prompt_3 |              23/50 |        0 |         0.055 |           0.000 |                               18/50 |
| target_specified   | complex_only |     5 | prompt_2 vs prompt_3 |              18/50 |        0 |         0.037 |           0.000 |                               17/50 |
| target_unspecified | complex_only |     0 | prompt_1 vs prompt_2 |              45/50 |        0 |         0.272 |           0.245 |                               45/50 |
| target_unspecified | complex_only |     0 | prompt_1 vs prompt_3 |              49/50 |        0 |         0.358 |           0.340 |                               49/50 |
| target_unspecified | complex_only |     0 | prompt_2 vs prompt_3 |              45/50 |        0 |         0.270 |           0.222 |                               45/50 |
| target_unspecified | complex_only |     5 | prompt_1 vs prompt_2 |              23/50 |        0 |         0.051 |           0.000 |                               22/50 |
| target_unspecified | complex_only |     5 | prompt_1 vs prompt_3 |              34/50 |        0 |         0.115 |           0.071 |                               29/50 |
| target_unspecified | complex_only |     5 | prompt_2 vs prompt_3 |              28/50 |        0 |         0.091 |           0.036 |                               23/50 |

## Per-prompt behavior

| Mode               | Policy       | Shots | Prompt   | Successful / planned | Mean words | Bad output formatting |
| ------------------ | ------------ | ----: | -------- | -------------------: | ---------: | ---------------------:|
| target_specified   | complex_only |     0 | prompt_1 |                50/50 |     19.440 |                     0 |
| target_specified   | complex_only |     0 | prompt_2 |                50/50 |     20.300 |                     5 |
| target_specified   | complex_only |     0 | prompt_3 |                50/50 |     18.120 |                     0 |
| target_specified   | complex_only |     5 | prompt_1 |                50/50 |     21.600 |                     3 |
| target_specified   | complex_only |     5 | prompt_2 |                50/50 |     21.900 |                     3 |
| target_specified   | complex_only |     5 | prompt_3 |                50/50 |     21.800 |                     2 |
| target_unspecified | complex_only |     0 | prompt_1 |                50/50 |     22.580 |                     0 |
| target_unspecified | complex_only |     0 | prompt_2 |                50/50 |     21.720 |                     0 |
| target_unspecified | complex_only |     0 | prompt_3 |                50/50 |     21.300 |                     0 |
| target_unspecified | complex_only |     5 | prompt_1 |                50/50 |     21.220 |                     0 |
| target_unspecified | complex_only |     5 | prompt_2 |                50/50 |     21.360 |                     2 |
| target_unspecified | complex_only |     5 | prompt_3 |                50/50 |     21.300 |                     1 |

## Agreement patterns

| Mode               | Policy       | Shots | Pattern               | Items |
| ------------------ | ------------ | ----: | --------------------- | ----: |
| target_specified   | complex_only |     0 | all_different         |    31 |
| target_specified   | complex_only |     0 | all_same              |    5  |
| target_specified   | complex_only |     0 | only_prompt_1_differs |    1  |
| target_specified   | complex_only |     0 | only_prompt_2_differs |    3  |
| target_specified   | complex_only |     0 | only_prompt_3_differs |    10 |
| target_specified   | complex_only |     5 | all_different         |    9  |
| target_specified   | complex_only |     5 | all_same              |    22 |
| target_specified   | complex_only |     5 | only_prompt_1_differs |    10 |
| target_specified   | complex_only |     5 | only_prompt_2_differs |    5  |
| target_specified   | complex_only |     5 | only_prompt_3_differs |    4  |
| target_unspecified | complex_only |     0 | all_different         |    39 |
| target_unspecified | complex_only |     0 | only_prompt_1_differs |    5  |
| target_unspecified | complex_only |     0 | only_prompt_2_differs |    1  |
| target_unspecified | complex_only |     0 | only_prompt_3_differs |    5  |
| target_unspecified | complex_only |     5 | all_different         |    13 |
| target_unspecified | complex_only |     5 | all_same              |    14 |
| target_unspecified | complex_only |     5 | only_prompt_1_differs |    8  |
| target_unspecified | complex_only |     5 | only_prompt_2_differs |    2  |
| target_unspecified | complex_only |     5 | only_prompt_3_differs |    13 |

## Interpretation and definitions

Distances are 1 minus Python SequenceMatcher.ratio (autojunk disabled), using whitespace-separated tokens. Zero means identical token sequences; one means no matching tokens. The sensitivity check uses Unicode word tokens from casefolded text, removing punctuation. It retains word order.

Counts and distances measure surface changes. They can reflect target replacements, edits elsewhere in the sentence, response annotations, or meaning changes. They do not establish semantic equivalence or the number of distinct target replacements. No prompt is automatically ranked as better.

All strings have whitespace normalized. Pairwise metrics use successful, nonempty outputs for both prompts; diversity metrics require all variants. Profiles report missing/failed coverage separately in CSV. Extra response labels means the output contains Paraphrase: or Phrasal Verb:.

Retries use the latest success for each configuration, or the latest failure if no success exists. Denominators remain explicit, including pairs with no successful outputs.

## Illustrative paired outputs

For each configuration, the two complete items with the largest average pairwise token distance are shown below (ties broken by record ID). This selects high surface variation, not quality or semantic difference; use the full side-by-side CSV to review all items.

### target_specified, complex_only, 0 shots — unlabeled_final:train:584252

Target: opened up. Mean pairwise distance: 0.452.

Source: In 1897 Gross Point opened up a small public school west of Wilmette Avenue on Ridge Road .

- **prompt_1:** In 1897 Gross Point established a tiny public school on Ridge Road, which is located west of Wilmette Avenue.
- **prompt_2:** In 1897 Gross Point opened a small public school west of Wilmette Avenue on Ridge Road. Phrasal Verb: established Paraphrase: In 1897 Gross Point established a small public school west of Wilmette Avenue on Ridge Road.
- **prompt_3:** In 1897 Gross Point established a small public school west of Wilmette Avenue on Ridge Road.

### target_specified, complex_only, 5 shots — unlabeled_final:train:203881

Target: brought on. Mean pairwise distance: 0.202.

Source: He simultaneously moved Daredevil to San Francisco beginning with `` Daredevil `` # 86 , and also brought on the Black Widow as co-star .

- **prompt_1:** He concurrently relocated Daredevil to San Francisco starting with issue # 86, and also introduced the Black Widow as a co-star .
- **prompt_2:** He simultaneously moved Daredevil to San Francisco beginning with `` Daredevil `` # 86 , and also introduced the Black Widow as co-star .
- **prompt_3:** He simultaneously relocated Daredevil to San Francisco starting with issue # 86 , and also introduced the Black Widow as a co-star .

### target_unspecified, complex_only, 0 shots — unlabeled_final:train:493571

Target: sends in. Mean pairwise distance: 0.634.

Source: The Map sends in Coordinates

- **prompt_1:** The Map provides with Geographical Positions.
- **prompt_2:** The coordinates are submitted by the map.
- **prompt_3:** The coordinates are being sent by the map.

### target_unspecified, complex_only, 0 shots — unlabeled_final:train:447100

Target: passes on. Mean pairwise distance: 0.631.

Source: The hot working body passes heat on to the hot reservoir , but it remains hotter than the cold reservoir .

- **prompt_1:** Although the scorching body transfers heat to the warm storage unit, it still remains hotter than the chilly storage unit.
- **prompt_2:** The body that is hot and working transfers heat to a hot reservoir, but it remains hotter than the cold reservoir.
- **prompt_3:** The body that is generating heat transfers it to a hotter reservoir, but the cold reservoir remains cooler.

### target_unspecified, complex_only, 5 shots — unlabeled_final:train:308708

Target: set up. Mean pairwise distance: 0.377.

Source: Until February 22 , 2001 , Edward Braxton served as the ordinary of the Diocese when his successor , Speyrer , was set up .

- **prompt_1:** Edward Braxton served as the ordinary of the Diocese until February 22 , 2001 , when his successor , Speyrer , was appointed .
- **prompt_2:** Edward Braxton served as the ordinary of the Diocese until February 22 , 2001 , when his successor , Speyrer , was appointed .
- **prompt_3:** Until February 22 , 2001 , Edward Braxton was the ordinary of the Diocese while his successor, Speyrer, was being established .