"""Probe a model: classify each item's target PV as figurative/literal.

Runs each shot count in config.probe.shots (zero-shot and few-shot), writes per-shot
predictions + metrics to results/, and renders REPORT.md (overall accuracy, by
domain/reading/PV, confusion, and the domain-framing effect).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import common as C
import llm

SYSTEM = (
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


def build_prompt(item, shots):
    parts = []
    if shots:
        block = "\n\n".join(exemplar_text(ex) for ex in FEWSHOT[:shots])
        parts.append(f"Examples:\n\n{block}\n\n---\n")
    parts.append(
        f"Conversation:\n{C.render_conversation(item['conversation'])}\n"
        f'Target phrasal verb: "{item["pv"]}"\n'
        f'Is "{item["pv"]}" used figuratively or literally here?')
    return "\n".join(parts)


def classify(probe, item, shots):
    data = llm.query_json(SYSTEM, build_prompt(item, shots), LABEL_SCHEMA,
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


def main():
    config = C.load_config()
    items = C.load_items()
    probe = config["probe"]
    C.RESULTS_BINARY.mkdir(parents=True, exist_ok=True)

    all_metrics = {}
    for shots in probe["shots"]:
        preds = []
        for it in items:
            label = classify(probe, it, shots)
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


if __name__ == "__main__":
    main()
