"""Prepare and score independent reviews of open-model PV generation runs.

Generation artifacts are JSON files copied from the Colab notebooks into colab/.
This script treats their PV and surface-form fields as claims, not as gold labels.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = ROOT / "colab"
OUT_DIR = ROOT / "pilot" / "results" / "open_generation"
REVIEW_PATH = OUT_DIR / "open_generation_review.csv"
ANNOTATIONS_PATH = OUT_DIR / "open_generation_annotations.csv"
MANIFEST_PATH = OUT_DIR / "open_generation_review_manifest.json"
SUMMARY_PATH = OUT_DIR / "open_generation_summary.json"

REVIEW_COLUMNS = [
    "id", "pv_reported", "pv_normalized", "surface_form_reported",
    "sentence_a", "sentence_b", "reported_pv_is_two_words",
    "reported_surface_in_a", "reported_surface_in_b",
    "same_surface_form(y/n)", "same_verb_particle_construction(y/n)",
    "different_senses(y/n)", "opposite_compositionality(y/n)",
    "both_grammatical(y/n)", "notes",
]

# These passed an initial assistant screen but remain deliberately unlabelled for
# independent human judgment. All other rows are clear rejects or fail a strict
# surface/construction requirement.
TRIAGE_REVIEW_IDS = {
    "open_0009",  # give away: donate clothes / reveal secret
    "open_0011",  # break down: machine failure / analyse a problem
    "open_0016",  # blow up: balloon burst / enlarge photograph
    "open_0028",  # put off: postpone / discourage
    "open_0029",  # blow up: argument escalation / balloon burst
    "open_0033",  # put on: clothing / stage a performance
    "open_0058",  # bring up: raise a topic / rear a child
    "open_0080",  # put out: extinguish / extinguish enthusiasm
    "open_0085",  # blow up: inflate balloon / argument escalation
    "open_0094",  # set back: delay / move backward
    "open_0140",  # get over: recover / overcome astonishment
    "open_0148",  # take down: dismantle / criticize
    "open_0152",  # turn up: increase volume / appear
    "open_0188",  # put out: place trash outside / extinguish a fire
}


def normalize(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "").replace("_", " ").strip().lower())


def phrase_in(phrase: str, sentence: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", sentence, re.I))


def read_candidates() -> list[dict]:
    rows = []
    for path in sorted(COLAB_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "batches" not in data or "model" not in data:
            continue
        for batch in data["batches"]:
            for candidate_index, candidate in enumerate(batch.get("candidates", [])):
                pv = normalize(candidate.get("pv"))
                surface = normalize(candidate.get("surface_form"))
                sentence_a = str(candidate.get("sentence_a", "")).strip()
                sentence_b = str(candidate.get("sentence_b", "")).strip()
                rows.append({
                    "source_file": path.name,
                    "model": data["model"],
                    "batch_index": batch.get("batch_index"),
                    "candidate_index": candidate_index,
                    "pv_reported": candidate.get("pv", ""),
                    "pv_normalized": pv,
                    "surface_form_reported": candidate.get("surface_form", ""),
                    "sentence_a": sentence_a,
                    "sentence_b": sentence_b,
                    "reported_pv_is_two_words": "y" if len(pv.split()) == 2 else "n",
                    "reported_surface_in_a": "y" if phrase_in(surface, sentence_a) else "n",
                    "reported_surface_in_b": "y" if phrase_in(surface, sentence_b) else "n",
                })
    return rows


def prepare() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_candidates()
    if not rows:
        raise SystemExit(f"No Colab run JSON files found in {COLAB_DIR}")

    # Keep distinct generated sentence pairs, retaining provenance privately in the manifest.
    unique = {}
    for row in rows:
        key = (row["pv_normalized"], normalize(row["sentence_a"]), normalize(row["sentence_b"]))
        unique.setdefault(key, row)
    review_rows = list(unique.values())
    random.Random(0).shuffle(review_rows)

    by_model = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)

    manifest = {}
    for index, row in enumerate(review_rows, start=1):
        row["id"] = f"open_{index:04d}"
        manifest[row["id"]] = {
            "source_file": row.pop("source_file"),
            "model": row.pop("model"),
            "batch_index": row.pop("batch_index"),
            "candidate_index": row.pop("candidate_index"),
        }

    with REVIEW_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(review_rows)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary = {
        "all_models": {
            "parsed_candidates": len(rows),
            "distinct_normalized_two_word_pvs": sorted({
                row["pv_normalized"] for row in rows if row["reported_pv_is_two_words"] == "y"
            }),
            "unique_sentence_pairs_for_review": len(review_rows),
        },
        "by_model": {
            model: {
                "parsed_candidates": len(model_rows),
                "distinct_normalized_two_word_pvs": sorted({
                    row["pv_normalized"] for row in model_rows if row["reported_pv_is_two_words"] == "y"
                }),
                "reported_surface_in_both_sentences": sum(
                    row["reported_surface_in_a"] == "y" and row["reported_surface_in_b"] == "y"
                    for row in model_rows
                ),
            }
            for model, model_rows in by_model.items()
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(review_rows)} blinded candidate pairs to {REVIEW_PATH}")
    print(f"Saved generation summary to {SUMMARY_PATH}")


def score() -> None:
    if not ANNOTATIONS_PATH.exists() or not MANIFEST_PATH.exists():
        raise SystemExit("Annotate the pairs with `python pilot/annotate_open_generation.py` first.")
    with ANNOTATIONS_PATH.open(newline="", encoding="utf-8") as f:
        reviews = list(csv.DictReader(f))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    required = [
        "same_surface_form(y/n)", "same_verb_particle_construction(y/n)",
        "different_senses(y/n)", "opposite_compositionality(y/n)", "both_grammatical(y/n)",
    ]
    relaxed_required = [column for column in required if column != "opposite_compositionality(y/n)"]
    counts = Counter()
    accepted_by_model = Counter()
    relaxed_by_model = Counter()
    for row in reviews:
        values = [row.get(column, "").strip().lower() for column in required]
        if not any(values):
            continue
        counts["reviewed"] += 1
        if all(value == "y" for value in values):
            counts["acceptable"] += 1
            accepted_by_model[manifest[row["id"]]["model"]] += 1
        if all(row.get(column, "").strip().lower() == "y" for column in relaxed_required):
            counts["acceptable_without_compositionality_requirement"] += 1
            relaxed_by_model[manifest[row["id"]]["model"]] += 1
    result = {
        "reviewed_pairs": counts["reviewed"],
        "acceptable_pairs": counts["acceptable"],
        "acceptable_by_generator": dict(accepted_by_model),
        "acceptable_without_compositionality_requirement": counts[
            "acceptable_without_compositionality_requirement"
        ],
        "acceptable_without_compositionality_by_generator": dict(relaxed_by_model),
        "assistant_triaged_rejects": sum(
            row.get("assistant_triage") == "reject" for row in reviews
        ),
        "unresolved_pairs": sum(
            row.get("assistant_triage") != "reject"
            and not any(row.get(column, "").strip() for column in required)
            for row in reviews
        ),
    }
    print(json.dumps(result, indent=2))


def triage() -> None:
    if not REVIEW_PATH.exists():
        raise SystemExit("Run `python pilot/open_generation.py prepare` first.")
    input_path = ANNOTATIONS_PATH if ANNOTATIONS_PATH.exists() else REVIEW_PATH
    with input_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    if "assistant_triage" not in columns:
        columns.append("assistant_triage")
    for row in rows:
        if row["id"] not in TRIAGE_REVIEW_IDS and not any(
            row.get(column, "").strip() for column in REVIEW_COLUMNS if column.endswith("(y/n)")
        ):
            row["assistant_triage"] = "reject"
        else:
            row.setdefault("assistant_triage", "")
    with ANNOTATIONS_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    rejected = sum(row.get("assistant_triage") == "reject" for row in rows)
    unresolved = sum(
        row.get("assistant_triage") != "reject"
        and not any(row.get(column, "").strip() for column in REVIEW_COLUMNS if column.endswith("(y/n)"))
        for row in rows
    )
    print(f"Saved {rejected} assistant-triaged rejects and {unresolved} unresolved pairs "
          f"to {ANNOTATIONS_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "triage", "score"])
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "triage":
        triage()
    else:
        score()


if __name__ == "__main__":
    main()
