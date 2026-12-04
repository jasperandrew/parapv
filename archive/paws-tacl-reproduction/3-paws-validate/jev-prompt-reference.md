# Jev PAWS PV validation prompt

This is the prompt and typed-question contract used for the Jev 1.13 PAWS
phrasal-verb validation run. Replace the three bracketed fields in the final
target pair for each record.

## State (prompt)

```text
You validate English sentence-pair paraphrases involving a target phrasal verb.
Judge the sentences in context; topical overlap is not enough. Keep three decisions distinct:
1. semantic preservation: the reference expresses the full meaning of the source;
2. reference usability: the reference is grammatical, intelligible English on its own;
3. target-PV handling: whether the target PV is retained, reduced to its head verb,
   replaced by another equivalent expression, or changed non-equivalently.
Do not infer a final acceptance decision beyond these separate criteria.

Examples (the labels below are fixed human judgments):
VALID / other_equivalent
Source: He is shocked to find out that Lawrence White is still alive.
Reference: He is shocked to discover that Lawrence White is still alive.
Target PV: find out

VALID / other_equivalent
Source: Johan Gunnar Andersson first digged out the Yangshao sites in Henan.
Reference: Johan Gunnar Andersson first excavated the Yangshao Village sites in Henan.
Target PV: digged out

VALID / other_equivalent
Source: Liberals voted with the Tories to bring down Young's government.
Reference: Liberals voted with the Tories to topple Young's government.
Target PV: bring down

INVALID / changed_non_equivalently
Source: The Caesarian cavalry began to shoot down the Numidian troops with missiles.
Reference: The Caesarian cavalry began to wear the Numidian troops down with missiles.
Target PV: shoot down

INVALID / changed_non_equivalently
Source: He put together The David Bendeth Band.
Reference: He met The David Bendeth Band.
Target PV: put together

INVALID / changed_non_equivalently
Source: Peter escorts Marcus out.
Reference: Peter escorts Marcus.
Target PV: escorts out

Now judge this target pair:
Source: [SOURCE_SENTENCE]
Reference: [REFERENCE_SENTENCE]
Target PV: [TARGET_PV]
```

## Typed questions and output choices

The Jev request submits this state with the following `questions` object:

```json
{
  "meaning_preserved": {
    "type": "noul",
    "instructions": "Does the reference preserve the full meaning of the source sentence, including the target PV in context?"
  },
  "reference_usable": {
    "type": "noul",
    "instructions": "Is the reference grammatical, intelligible English that is usable on its own?"
  },
  "pv_handling": {
    "type": "choice",
    "instructions": "How is the target phrasal verb handled in the reference?",
    "criteria": {
      "retained": "The same phrasal verb is retained.",
      "head_only": "Only the target PV head verb remains; its particle is absent.",
      "other_equivalent": "A different expression preserves the target PV meaning in context.",
      "changed_non_equivalently": "The target PV meaning is changed, lost, or not equivalently expressed."
    }
  }
}
```

`noul` questions return only a numeric `noul` value: Jev's probability of Yes
(0 to 1). The pipeline derives a Boolean: values at least 0.5 are Yes, and
values below 0.5 are No.
`pv_handling` must select exactly one of the four listed choice keys. The
pipeline reads the probability assigned to the selected choice.

Illustrative response fields consumed by the pipeline:

```json
{
  "answers": {
    "meaning_preserved": {"noul": 0.91},
    "reference_usable": {"noul": 0.97},
    "pv_handling": {
      "choice": "other_equivalent",
      "probabilities": {
        "retained": 0.01,
        "head_only": 0.02,
        "other_equivalent": 0.94,
        "changed_non_equivalently": 0.03
      }
    }
  }
}
```

The pipeline derives (rather than asks Jev for) `task_eligible`: it is true
only when meaning is preserved, the reference is usable, and PV handling is
`other_equivalent`.
