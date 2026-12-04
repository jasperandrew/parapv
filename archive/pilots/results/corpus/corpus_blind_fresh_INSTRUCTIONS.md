# Blind validation — instructions

Fill `corpus_blind_fresh.csv` WITHOUT looking at the model's output. Judge each phrasal verb **as
used in its sentence** (the sense in context, not the word in general).

## your_particle_function  (apply in order)
1. Is the particle a literal direction/path/position? (paraphrase with `out of…`, add `right`)
   -> **spatial-directional**
2. Else, does it mark completion / result / intensification / continuation while the verb keeps
   its normal meaning (the `up` of *eat up*, the `on` of *read on*)? -> **aspectual-completive**
3. Else (verb sense shifted, meaning conventionalized, e.g. *carry out* = perform)
   -> **idiomatic**
   (abbreviations accepted: s / a / i)

## your_verb_sense  (how literal is the VERB here?)
- **literal** — the verb keeps its ordinary meaning (the *carry* of *carry the box out*).
- **partly-bleached** — the verb is recognizable but weakened/extended (the *pull* of *pull off
  a deal*, the *pick* of *pick up speed*).
- **idiomatic** — the verb's meaning is gone / unrecoverable (the *carry* of *carry out a plan*).
  (abbreviations accepted: l / p / i)

Leave both cells blank if a case is genuinely 50/50 (it is excluded from the score; we count it).
When done: `python pilot/fresh_slice.py --score`
