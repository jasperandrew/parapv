# Task-outcome stability across prompts

Outcome classes: target retained, target head only, and other expression. Other expression is a structural category, not a finding of semantic equivalence.

| Mode | Policy | Shots | Items with differing categories | Unresolved items |
| --- | --- | ---: | ---: | ---: |
| target_specified | complex_only | 0 | 8/50 | 0 |
| target_specified | complex_only | 5 | 4/49 | 1 |
| target_unspecified | complex_only | 0 | 11/50 | 0 |
| target_unspecified | complex_only | 5 | 8/50 | 0 |

## Paired changes across shot counts

Only instances with all prompts classifiable at both shot counts enter these paired comparisons. A negative change means less categorical disagreement.

| Mode | Policy | Shots | Paired items | Stabilized | Destabilized | Change | Bootstrap 95% CI | Exact McNemar p |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| target_specified | complex_only | 0 to 5 | 49 | 8 | 4 | -8.2% | [-22.4%, +4.1%] | 0.388 |
| target_unspecified | complex_only | 0 to 5 | 50 | 8 | 5 | -6.0% | [-20.0%, +8.0%] | 0.581 |

## Interpretation limits

These are parser-assisted estimates for this pilot, not human-adjudicated outcomes. Parser failures, missing generations, and target heads in another PV are unresolved, not additional task-outcome classes. No input exclusions are applied during analysis.

Statistical tests are two-sided and unadjusted. A nonsignificant change does not establish equivalence or robustness. The bootstrap resamples instances as paired units and is conditional on the supplied parser classifications. It does not model parser error or generalize to other models.

Inspect outcome-side-by-side.csv for changed items and outcomes-by-prompt.csv for UM/SV rates. Semantic validity, whole-sentence usability, and target-only instruction compliance are not established by these three classes. Source/target metadata errors can also affect classification.
