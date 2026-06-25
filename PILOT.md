# Pilot Plan: Figurative vs. literal phrasal-verb interpretation in conversation

## Context

Separate from the dataset-collection effort in `PLAN.md` (which is paused/unchanged), the
project lead scoped a **pilot** with a reframed task. Instead of syntactic VPC detection
(phrasal verb vs. verb+preposition), the pilot studies **how an LLM interprets a phrasal
verb inside a short multi-turn conversation**: given a mini-dialogue, is the target PV used
**figuratively or literally**?

The research goal goes beyond probing accuracy: understand *how* LLMs resolve PV meaning in
dialogue, in order to later **enable/steer** that interpretation via targeted interventions.
The pilot is therefore **probing-first but instrumented for extensibility** (minimal pairs +
explicit target spans so steering work can reuse the items).

**Locked decisions (from meeting + follow-up):**
- Pilot size: **10 phrasal verbs**.
- Task: classify **figurative vs. literal** usage of the target PV, given conversational context.
- Labels: **strict binary** (figurative | literal).
- Domain: **financial scenario + general (everyday) control** — same 10 PVs in both, to measure a domain-framing effect.
- Conversations: **LLM-generated, single-validator** (the user); minimal pairs.
- Instrumentation: **probing-first**. This is a **proof-of-concept** — defer the heavier
  machinery (target-token spans, provenance fields, multi-annotator agreement) to the full
  effort.

> Register note carried into the design: PVs are densest in *conversational* register, not
> formal financial writing — so "financial" here means **financial-themed dialogue**
> (business chat dense in both everyday PVs and money idioms like *write off / pay off /
> sell off*), which is where the density argument actually holds.

## Experimental design

Factorial, balanced for the strict-binary metric:

```
10 PVs  ×  2 domains (financial | general)  ×  2 readings (figurative | literal)  ×  1 minimal pair
```

- A **minimal pair** = two dialogues for the same PV in the same domain whose *only*
  meaningful difference is the context that flips the reading literal↔figurative. This
  isolates the interpretation cue and is the unit a later intervention would target.
- **k = 1** → 10 × 2 × 2 × 1 = **40 items (20 pairs)**. Deliberately small — this is a POC
  to see whether the task and the domain-effect are measurable before scaling.
- "Domain" is the conversation's **setting/topic**, not the PV's meaning — a PV can be used
  literally inside a financial scene (a physical action during a business meeting) and
  figuratively in an everyday scene. This keeps both readings constructible in both domains.

### The 10 PVs (confirmed; set in `config.yaml`)

Chosen for clear, constructible **both** readings and plausibility in financial + everyday
dialogue:

`pay off`, `break down`, `pick up`, `take off`, `turn around`, `pull out`, `shut down`,
`cash in`, `wipe out`, `carry out`.

(Definitions/sense backbone for these 10 are pulled, with provenance, from PHaVE +
Wiktionary per `PLAN.md` — lightweight, only the 10 needed for the pilot.)

### Reconfigurability (config-driven)

The pilot is built to absorb **dynamic changes** without code edits. A single
`pilot/config.yaml` is the source of truth for everything likely to change:

- the **PV list** (add/remove/swap PVs),
- **domains** and **readings** (currently `financial|general`, `figurative|literal`),
- **k** (items per cell — currently 1),
- generation params (turn count range, model/prompt) and probe params (model, shots).

All scripts (`generate.py`, `validate.py`, `probe.py`) read from this config and derive the
expected item set from it, so changing the PV list or bumping `k` re-derives the cells,
regenerates, and re-validates with no hardcoded assumptions. IDs are derived
(`{domain}_{pv_slug}_{reading}`) rather than fixed, so the set stays consistent as it grows.

## Item schema (`pilot/items.jsonl`)

```json
{
  "id": "fin_payoff_fig",
  "pv": "pay off",
  "verb": "pay",
  "particle": "off",
  "domain": "financial",                 // financial | general
  "reading": "figurative",               // figurative | literal   (gold label)
  "minimal_pair_id": "payoff_fin",        // links the literal/figurative twin
  "conversation": [
    "Did sticking with that supplier actually work out?",
    "Honestly, betting on them really paid off."
  ]
}
```

- `conversation` is a plain **list of strings**; speakers alternate A/B/A… and can be
  inferred from position — no per-turn speaker objects needed for the POC.
- Dropped for the POC (kept for the full effort): `target` spans, `label_source`,
  `annotator_agreement`.

## Build & verification protocol

1. **Seed templates** — per PV × domain × reading, a short spec of the intended cue
   (what makes the reading literal vs figurative).
2. **Generation** — use Claude to draft one dialogue per cell from each seed, forming each
   minimal pair by changing only the disambiguating context. Enforce: target PV present and
   correctly inflected; 3–6 turns; domain-appropriate.
3. **Validation** — the user (sole validator) reviews each item, confirms the intended
   reading is unambiguous, and edits or regenerates any that aren't. No κ / multi-annotator
   step at POC scale.
4. **Balance check** — exactly one item per (PV × domain × reading) cell; all 40 present.

## Probing protocol

- **Models**: a single **frontier model (Claude)** for the POC. The open-weight / activation-
  steering path is a **down-the-line task**, not part of this pilot — but nothing in the item
  format precludes it later.
- **Prompt**: present the conversation, mark the target PV, ask for a figurative/literal
  classification. Run **zero-shot and few-shot**.
- **Metrics**: overall accuracy; broken down **by domain, by reading, by PV**; confusion
  direction (which reading gets misread); and the headline **domain-framing effect** — does
  financial framing shift the literal↔figurative call vs. the general control on matched
  minimal pairs?

## Deliverables / layout

```
pilot/
  config.yaml            # PVs, domains, readings, k, gen/probe params (source of truth)
  seeds/                 # per-PV×domain×reading cue specs
  items.jsonl            # validated pilot items (derived from config)
  generate.py            # config + seeds -> candidate dialogues (Claude)
  validate.py            # schema + balance + PV-presence checks (cells derived from config)
  probe.py               # run model, collect predictions
  results/               # predictions + metrics
  REPORT.md              # accuracy tables + domain-effect + error patterns + go/no-go
```

## Verification (of the pilot itself)

1. Schema-validate `items.jsonl`; assert the target PV surface form actually appears in the
   `conversation` text of each item.
2. Balance assertion: each (PV × domain × reading) cell has exactly one item (40 total);
   every `minimal_pair_id` has exactly one literal + one figurative twin.
3. `probe.py` smoke test on 5 items prints a rendered prompt + parsed label, confirming the
   set is directly promptable end-to-end.
4. `REPORT.md` populated with the three breakdowns and a clear scale-up recommendation.

## Open / to confirm with lead

- Whether the POC report should already pre-register one **intervention** to try in
  phase 2 (e.g., a clarifying-turn prompt nudge), even if not run yet.
