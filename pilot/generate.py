"""Generate minimal-pair conversations for the pilot.

For each (PV x domain) cell, ask the configured model for k minimal pairs: two
near-identical short dialogues differing only in the context that flips the target
phrasal verb between its literal and figurative reading. Flattened to one item per
(PV x domain x reading x k) and written to items.jsonl.
"""
from __future__ import annotations

import json
import re

import common as C
import llm

_SPEAKER = re.compile(r"^\s*[ABab]\s*:\s*")


def clean_turn(s: str) -> str:
    """Strip any leaked 'A:'/'B:' speaker prefixes the model may emit in a turn."""
    s = s.strip()
    while _SPEAKER.match(s):
        s = _SPEAKER.sub("", s, count=1).strip()
    return s

SYSTEM = (
    "You write short, natural two-speaker conversations for a linguistics dataset. "
    "Speakers strictly alternate, starting with speaker A (A, B, A, B, ...). "
    "Return output only as JSON matching the requested schema."
)

PAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "literal": {"type": "array", "items": {"type": "string"}},
                    "figurative": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["literal", "figurative"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["pairs"],
    "additionalProperties": False,
}


def build_prompt(lemma, domain, seed, k, tmin, tmax):
    setting = "business/finance talk" if domain == "financial" else "everyday life"
    return (
        f'Phrasal verb: "{lemma}"\n'
        f"Literal meaning: {seed['literal']}\n"
        f"Figurative meaning: {seed['figurative']}\n"
        f"Conversation setting: a {domain} scenario ({setting}).\n\n"
        f"Produce {k} pair(s). Each pair contains two dialogues:\n"
        f'  - "literal": uses "{lemma}" in its LITERAL meaning above.\n'
        f'  - "figurative": uses "{lemma}" in its FIGURATIVE meaning above.\n\n'
        "Requirements:\n"
        f"- Each dialogue is {tmin}-{tmax} short utterances, speakers alternating from A.\n"
        f'- The target phrasal verb "{lemma}" appears EXACTLY ONCE per dialogue, correctly '
        "inflected.\n"
        f'- The reading must be carried by the target verb\'s OWN clause: in "literal" the '
        f'phrase "{lemma}" is itself used literally; in "figurative" it is itself used '
        "figuratively. Do NOT use the verb the same way in both and merely change an "
        "unrelated line.\n"
        "- Make the two dialogues parallel where it reads naturally, but PRIORITISE a clear, "
        "natural, unambiguous use of the intended reading over surface similarity. They need "
        "not be word-for-word minimal pairs.\n"
        '- "Literal" means a CONCRETE, PHYSICAL, non-idiomatic action on a physical object. '
        "Any conventionalised, technical, or metaphorical sense counts as FIGURATIVE, not "
        "literal.\n"
        f"- Keep both dialogues in the {domain} setting; a literal use can be a concrete "
        "physical action that plausibly occurs within that setting.\n"
        "- Each list entry contains ONLY the utterance text — no speaker labels (no "
        '"A:"/"B:") and no narration.'
    )


def generate_pairs(gen, lemma, domain, seed, k):
    prompt = build_prompt(lemma, domain, seed, k, gen["turns_min"], gen["turns_max"])
    data = llm.query_json(SYSTEM, prompt, PAIR_SCHEMA, model=gen["model"])
    return data["pairs"]


def main(only=None):
    """Generate all items, or only the given PV lemmas (merged into existing items.jsonl)."""
    config = C.load_config()
    seeds = C.load_seeds()
    gen = config["generation"]
    k = int(config["k"])
    only = set(only) if only else None

    items_by_id: dict[str, dict] = {}
    if only:  # keep existing items; overwrite just the targeted PVs
        items_by_id = {it["id"]: it for it in C.load_items()}

    targets = [pv for pv in config["pvs"] if only is None or pv in only]
    for lemma in targets:
        seed = seeds[lemma]
        verb, particle = C.split_pv(lemma)
        ps = C.slug(lemma)
        for domain in config["domains"]:
            dpre = C.DOMAIN_PREFIX[domain]
            pairs = generate_pairs(gen, lemma, domain, seed, k)
            if len(pairs) < k:
                raise SystemExit(f"{lemma}/{domain}: expected {k} pairs, got {len(pairs)}")
            for idx, pair in enumerate(pairs[:k], 1):
                ksuf = "" if k == 1 else f"_{idx}"
                mp_id = f"{ps}_{dpre}{ksuf}"
                for reading in ("literal", "figurative"):
                    rpre = C.READING_PREFIX[reading]
                    item_id = f"{dpre}_{ps}_{rpre}{ksuf}"
                    items_by_id[item_id] = {
                        "id": item_id,
                        "pv": lemma,
                        "verb": verb,
                        "particle": particle,
                        "domain": domain,
                        "reading": reading,
                        "minimal_pair_id": mp_id,
                        "conversation": [clean_turn(t) for t in pair[reading]],
                    }
            print(f"  generated {lemma} / {domain}")

    rows = C.expected_items(config)
    with open(C.ITEMS_PATH, "w") as f:
        for row in rows:
            item = items_by_id.get(row["id"])
            if item is None:
                raise SystemExit(f"missing generation for {row['id']}")
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} items -> {C.ITEMS_PATH}")


if __name__ == "__main__":
    import sys
    main(only=sys.argv[1:] or None)
