"""Label-vs-action probe (sketch).

Reuses items.jsonl but, instead of asking for the figurative/literal LABEL, embeds each
conversation in a one-turn decision: pick the next ACTION that fits what was meant, from
two options (the literal- vs figurative-appropriate action for that PV, order randomized).
Gold = the action matching the item's reading.

Compares action accuracy against the label probe's 0-shot accuracy to test whether *using*
the interpretation is harder than *classifying* it — and surfaces items where the model
labels right but acts wrong (or vice versa).
"""
from __future__ import annotations

import json
import random

import yaml

import common as C
import llm

ACTIONS_PATH = C.DATA_DIR / "actions.yaml"

SYSTEM = (
    "You are the assistant in the conversation. Based on what the last speaker meant, "
    "choose the single next action that best fits. Reply only with JSON."
)

CHOICE_SCHEMA = {
    "type": "object",
    "properties": {"choice": {"enum": ["A", "B"]}},
    "required": ["choice"],
    "additionalProperties": False,
}


def build_prompt(item, opt_a, opt_b):
    return (
        f"Conversation:\n{C.render_conversation(item['conversation'])}\n\n"
        "Which single next action best fits what was meant?\n"
        f"A: {opt_a}\n"
        f"B: {opt_b}"
    )


def main():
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
        choice = llm.query_json(SYSTEM, build_prompt(it, opt_a, opt_b),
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


if __name__ == "__main__":
    main()
