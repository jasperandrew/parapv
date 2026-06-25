"""Validate items.jsonl against the config-derived expected set.

Checks: JSON schema per item, full coverage/balance of (PV x domain x reading x k)
cells, minimal-pair completeness, metadata consistency with config, and that the
target phrasal verb actually appears in each conversation. Exits non-zero on failure.
"""
from __future__ import annotations

import re
import sys
from collections import Counter

from jsonschema import Draft202012Validator

import common as C

ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "pv": {"type": "string"},
        "verb": {"type": "string"},
        "particle": {"type": "string"},
        "domain": {"type": "string"},
        "reading": {"enum": ["figurative", "literal"]},
        "minimal_pair_id": {"type": "string"},
        "conversation": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
        },
    },
    "required": ["id", "pv", "verb", "particle", "domain", "reading",
                 "minimal_pair_id", "conversation"],
    "additionalProperties": False,
}


def main():
    config = C.load_config()
    seeds = C.load_seeds()
    expected = {r["id"]: r for r in C.expected_items(config)}
    items = C.load_items()
    by_id = {it["id"]: it for it in items}
    errors: list[str] = []

    validator = Draft202012Validator(ITEM_SCHEMA)
    for it in items:
        for e in validator.iter_errors(it):
            errors.append(f"{it.get('id', '?')}: schema: {e.message}")

    for missing in sorted(set(expected) - set(by_id)):
        errors.append(f"missing item: {missing}")
    for extra in sorted(set(by_id) - set(expected)):
        errors.append(f"unexpected item: {extra}")

    for it in items:
        exp = expected.get(it["id"])
        if exp:
            for field in ("pv", "domain", "reading", "minimal_pair_id"):
                if it.get(field) != exp[field]:
                    errors.append(
                        f"{it['id']}: {field}={it.get(field)!r} != expected {exp[field]!r}")

    # target PV presence: particle + at least one verb inflection in the conversation
    for it in items:
        text = " ".join(it.get("conversation", [])).lower()
        particle = it["particle"].lower()
        if not re.search(rf"\b{re.escape(particle)}\b", text):
            errors.append(f"{it['id']}: particle '{particle}' not in conversation")
        forms = [f.lower() for f in seeds.get(it["pv"], {}).get("forms", [])]
        if forms and not any(re.search(rf"\b{re.escape(f)}\b", text) for f in forms):
            errors.append(f"{it['id']}: no verb form {forms} in conversation")

    # minimal-pair completeness: exactly one literal + one figurative per pair
    pair_counts: dict[str, Counter] = {}
    for it in items:
        pair_counts.setdefault(it["minimal_pair_id"], Counter())[it["reading"]] += 1
    for mp, counts in sorted(pair_counts.items()):
        if counts.get("literal") != 1 or counts.get("figurative") != 1:
            errors.append(f"minimal pair {mp} unbalanced: {dict(counts)}")

    print(f"items: {len(items)} (expected {len(expected)})")
    print(f"by domain : {dict(Counter(it['domain'] for it in items))}")
    print(f"by reading: {dict(Counter(it['reading'] for it in items))}")
    print(f"by pv     : {dict(Counter(it['pv'] for it in items))}")
    if errors:
        print(f"\nFAIL: {len(errors)} problem(s):")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("\nOK: all checks passed")


if __name__ == "__main__":
    main()
