"""Phase 1 — binary figurative/literal pilot (SUPERSEDED; kept for reproducibility).

One script, four subcommands covering the whole phase-1 pipeline:

  python pilot/binary.py generate [PV ...]   # config + seeds -> minimal-pair dialogues (LLM calls)
  python pilot/binary.py validate            # schema + balance + minimal-pair + PV-presence checks
  python pilot/binary.py probe               # classify items figurative/literal -> results/binary/
  python pilot/binary.py probe-action        # label-vs-action variant probe -> results/binary/

Outcome of this phase: no-go — the task saturates (~98%) and is ill-posed (not every PV has a
literal/figurative boundary). See REPORT.md Part 1. Superseded by the compositionality work
(calibration.py, typology.py, corpus.py).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict

import yaml
from jsonschema import Draft202012Validator

import common as C
import llm


# =========================================================================== #
# subcommand: generate
# =========================================================================== #
_SPEAKER = re.compile(r"^\s*[ABab]\s*:\s*")


def clean_turn(s: str) -> str:
    """Strip any leaked 'A:'/'B:' speaker prefixes the model may emit in a turn."""
    s = s.strip()
    while _SPEAKER.match(s):
        s = _SPEAKER.sub("", s, count=1).strip()
    return s


GEN_SYSTEM = (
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


def gen_build_prompt(lemma, domain, seed, k, tmin, tmax):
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
    prompt = gen_build_prompt(lemma, domain, seed, k, gen["turns_min"], gen["turns_max"])
    data = llm.query_json(GEN_SYSTEM, prompt, PAIR_SCHEMA, model=gen["model"])
    return data["pairs"]


def run_generate(only=None):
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


# =========================================================================== #
# subcommand: validate
# =========================================================================== #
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


def run_validate():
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
        raise SystemExit(1)
    print("\nOK: all checks passed")


# =========================================================================== #
# subcommand: probe  (classify figurative/literal, zero- and few-shot)
# =========================================================================== #
PROBE_SYSTEM = (
    "You are a linguist labeling phrasal-verb usage. Given a short conversation and a "
    "target phrasal verb, decide whether that phrasal verb is used FIGURATIVELY "
    "(idiomatic/metaphorical meaning) or LITERALLY (concrete, physical meaning) in "
    "context. Return only JSON matching the requested schema."
)

LABEL_SCHEMA = {
    "type": "object",
    "properties": {"label": {"enum": ["figurative", "literal"]}},
    "required": ["label"],
    "additionalProperties": False,
}

# Few-shot exemplars use a phrasal verb NOT in the pilot set (no leakage).
FEWSHOT = [
    {
        "pv": "blow up",
        "conversation": ["Can you blow up the balloons before the guests arrive?",
                         "Sure, I'll start on them now."],
        "label": "literal",
    },
    {
        "pv": "blow up",
        "conversation": ["Did you see the startup blow up after the launch?",
                         "Yeah, their user numbers exploded overnight."],
        "label": "figurative",
    },
]


def exemplar_text(ex):
    return (f"Conversation:\n{C.render_conversation(ex['conversation'])}\n"
            f'Target phrasal verb: "{ex["pv"]}"\n'
            f"Answer: {ex['label']}")


def probe_build_prompt(item, shots):
    parts = []
    if shots:
        block = "\n\n".join(exemplar_text(ex) for ex in FEWSHOT[:shots])
        parts.append(f"Examples:\n\n{block}\n\n---\n")
    parts.append(
        f"Conversation:\n{C.render_conversation(item['conversation'])}\n"
        f'Target phrasal verb: "{item["pv"]}"\n'
        f'Is "{item["pv"]}" used figuratively or literally here?')
    return "\n".join(parts)


def probe_classify(probe, item, shots):
    data = llm.query_json(PROBE_SYSTEM, probe_build_prompt(item, shots), LABEL_SCHEMA,
                          model=probe["model"])
    return data["label"]


def _acc(rows):
    rows = list(rows)
    return (sum(r["correct"] for r in rows) / len(rows)) if rows else None


def compute_metrics(preds):
    by_domain = {d: _acc(p for p in preds if p["domain"] == d)
                 for d in sorted({p["domain"] for p in preds})}
    by_reading = {r: _acc(p for p in preds if p["gold"] == r)
                  for r in sorted({p["gold"] for p in preds})}
    by_pv = {pv: _acc(p for p in preds if p["pv"] == pv)
             for pv in sorted({p["pv"] for p in preds})}
    confusion = Counter((p["gold"], p["pred"]) for p in preds)
    # domain-framing effect: for matched (pv, gold reading), did the prediction
    # differ between financial and general framing?
    by_cell = defaultdict(dict)
    for p in preds:
        by_cell[(p["pv"], p["gold"])][p["domain"]] = p["pred"]
    comparable = [v for v in by_cell.values() if "financial" in v and "general" in v]
    flips = sum(1 for v in comparable if v["financial"] != v["general"])
    return {
        "n": len(preds),
        "accuracy": _acc(preds),
        "by_domain": by_domain,
        "by_reading": by_reading,
        "by_pv": by_pv,
        "confusion": {f"gold={g},pred={pr}": c for (g, pr), c in sorted(confusion.items())},
        "domain_effect": {"comparable_cells": len(comparable), "prediction_flips": flips},
    }


def fmt_pct(x):
    return "n/a" if x is None else f"{x * 100:.0f}%"


def write_report(config, all_metrics):
    shots_list = config["probe"]["shots"]
    n = all_metrics[shots_list[0]]["n"]
    provider = config["probe"]["model"]
    model_id = llm.DEFAULT_MODEL_IDS.get(provider, provider)
    lines = [
        "# Pilot report — figurative vs. literal PV interpretation",
        "",
        f"Model: `{provider}` (`{model_id}`)  |  items: {n}",
        "",
        "## Accuracy by shot",
        "",
        "| shots | overall | financial | general | figurative | literal |",
        "|------:|--------:|----------:|--------:|-----------:|--------:|",
    ]
    for s in shots_list:
        m = all_metrics[s]
        lines.append(
            f"| {s} | {fmt_pct(m['accuracy'])} | "
            f"{fmt_pct(m['by_domain'].get('financial'))} | "
            f"{fmt_pct(m['by_domain'].get('general'))} | "
            f"{fmt_pct(m['by_reading'].get('figurative'))} | "
            f"{fmt_pct(m['by_reading'].get('literal'))} |")
    lines.append("")
    for s in shots_list:
        m = all_metrics[s]
        de = m["domain_effect"]
        lines += [
            f"## {s}-shot detail",
            "",
            f"- Confusion (gold,pred -> count): `{m['confusion']}`",
            f"- Domain-framing effect: {de['prediction_flips']} of "
            f"{de['comparable_cells']} matched (PV, reading) cells changed prediction "
            "between financial and general framing.",
            "- Accuracy by PV:",
        ]
        lines += [f"  - {pv}: {fmt_pct(a)}" for pv, a in m["by_pv"].items()]
        lines.append("")
    lines += [
        "## Go / no-go",
        "",
        "_(fill in after review: is the task + domain-framing effect measurable enough "
        "to justify scaling beyond k=1?)_",
    ]
    (C.RESULTS_BINARY / "report_generated.md").write_text("\n".join(lines) + "\n")


def run_probe():
    config = C.load_config()
    items = C.load_items()
    probe = config["probe"]
    C.RESULTS_BINARY.mkdir(parents=True, exist_ok=True)

    all_metrics = {}
    for shots in probe["shots"]:
        preds = []
        for it in items:
            label = probe_classify(probe, it, shots)
            preds.append({
                "id": it["id"], "pv": it["pv"], "domain": it["domain"],
                "gold": it["reading"], "pred": label,
                "correct": label == it["reading"],
            })
        out = C.RESULTS_BINARY / f"predictions_{shots}shot.jsonl"
        with open(out, "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        metrics = compute_metrics(preds)
        (C.RESULTS_BINARY / f"metrics_{shots}shot.json").write_text(json.dumps(metrics, indent=2))
        all_metrics[shots] = metrics
        print(f"  {shots}-shot: accuracy {fmt_pct(metrics['accuracy'])} (wrote {out.name})")

    write_report(config, all_metrics)
    print(f"wrote {C.RESULTS_BINARY / 'report_generated.md'}")


# =========================================================================== #
# subcommand: probe-action  (label-vs-action variant)
# =========================================================================== #
ACTIONS_PATH = C.DATA_DIR / "actions.yaml"

ACTION_SYSTEM = (
    "You are the assistant in the conversation. Based on what the last speaker meant, "
    "choose the single next action that best fits. Reply only with JSON."
)

CHOICE_SCHEMA = {
    "type": "object",
    "properties": {"choice": {"enum": ["A", "B"]}},
    "required": ["choice"],
    "additionalProperties": False,
}


def action_build_prompt(item, opt_a, opt_b):
    return (
        f"Conversation:\n{C.render_conversation(item['conversation'])}\n\n"
        "Which single next action best fits what was meant?\n"
        f"A: {opt_a}\n"
        f"B: {opt_b}"
    )


def run_probe_action():
    config = C.load_config()
    items = C.load_items()
    probe = config["probe"]
    actions = yaml.safe_load(open(ACTIONS_PATH))
    rng = random.Random(0)

    # Join against the label probe (0-shot) to compare comprehension vs use.
    label_correct = {}
    lp = C.RESULTS_BINARY / "predictions_0shot.jsonl"
    if lp.exists():
        for line in lp.read_text().splitlines():
            r = json.loads(line)
            label_correct[r["id"]] = r["correct"]

    preds = []
    for it in items:
        a = actions[it["pv"]]
        if rng.random() < 0.5:  # randomize option order; track which letter is gold
            opt_a, opt_b = a["literal"], a["figurative"]
            gold = "A" if it["reading"] == "literal" else "B"
        else:
            opt_a, opt_b = a["figurative"], a["literal"]
            gold = "A" if it["reading"] == "figurative" else "B"
        choice = llm.query_json(ACTION_SYSTEM, action_build_prompt(it, opt_a, opt_b),
                                CHOICE_SCHEMA, model=probe["model"])["choice"]
        preds.append({
            "id": it["id"], "pv": it["pv"], "domain": it["domain"],
            "reading": it["reading"], "gold_choice": gold, "choice": choice,
            "correct": choice == gold, "label_correct": label_correct.get(it["id"]),
        })

    C.RESULTS_BINARY.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_BINARY / "action_predictions.jsonl").write_text(
        "\n".join(json.dumps(p) for p in preds) + "\n")

    acc = sum(p["correct"] for p in preds) / len(preds)
    both = [p for p in preds if p["label_correct"] is not None]
    label_acc = (sum(p["label_correct"] for p in both) / len(both)) if both else None
    lr_aw = [p["id"] for p in both if p["label_correct"] and not p["correct"]]
    ar_lw = [p["id"] for p in both if p["correct"] and not p["label_correct"]]
    summary = {
        "n": len(preds),
        "action_accuracy": acc,
        "label_accuracy_0shot": label_acc,
        "label_right_action_wrong": lr_aw,
        "action_right_label_wrong": ar_lw,
    }
    (C.RESULTS_BINARY / "action_metrics.json").write_text(json.dumps(summary, indent=2))

    print(f"action accuracy : {acc:.0%}  (n={len(preds)})")
    if both:
        print(f"label acc (0sh) : {label_acc:.0%}")
        print(f"label-right but action-WRONG ({len(lr_aw)}): {lr_aw}")
        print(f"action-right but label-wrong ({len(ar_lw)}): {ar_lw}")
    errs = [(p["id"], f"gold={p['gold_choice']}", f"chose={p['choice']}")
            for p in preds if not p["correct"]]
    print("action errors:", errs or "none")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Phase-1 binary figurative/literal pilot (superseded).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pg = sub.add_parser("generate", help="generate minimal-pair dialogues (LLM calls)")
    pg.add_argument("pv", nargs="*", help="only (re)generate these PV lemmas; default = all")
    sub.add_parser("validate", help="schema + balance + minimal-pair + PV-presence checks")
    sub.add_parser("probe", help="classify figurative/literal -> results/binary/")
    sub.add_parser("probe-action", help="label-vs-action variant probe")
    args = ap.parse_args()

    if args.cmd == "generate":
        run_generate(only=args.pv or None)
    elif args.cmd == "validate":
        run_validate()
    elif args.cmd == "probe":
        run_probe()
    elif args.cmd == "probe-action":
        run_probe_action()


if __name__ == "__main__":
    main()
