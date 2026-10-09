"""Prepare and score a separate review of one-shot open-model generations."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "colab" / "output"
OUT_DIR = ROOT / "pilot" / "results" / "open_generation_oneshot"
REVIEW_PATH = OUT_DIR / "open_generation_oneshot_review.csv"
ANNOTATIONS_PATH = OUT_DIR / "open_generation_oneshot_annotations.csv"
MANIFEST_PATH = OUT_DIR / "open_generation_oneshot_review_manifest.json"
SUMMARY_PATH = OUT_DIR / "open_generation_oneshot_summary.json"
STANZA_AUDIT_PATH = OUT_DIR / "open_generation_oneshot_stanza_filter.csv"
STANZA_PROCESSORS = "tokenize,pos,lemma,depparse"

REVIEW_COLUMNS = [
    "id", "pv_reported", "pv_normalized", "sentence_a", "sentence_b",
    "reported_pv_is_two_words",
    "same_verb_particle_construction(y/n)", "both_grammatical(y/n)",
    "different_senses(y/n)",
    "different_compositionality(y/n)",
    "opposite_compositionality(y/n)",
    "notes",
]
ANNOTATION_FIELDS = [
    "same_verb_particle_construction(y/n)",
    "both_grammatical(y/n)",
    "different_senses(y/n)",
    "different_compositionality(y/n)",
    "opposite_compositionality(y/n)",
]
ENDPOINT_COMPOSITIONALITY_FIELD = "opposite_compositionality(y/n)"

def normalize(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "").replace("_", " ").strip().lower())


def load_stanza_pipeline():
    try:
        import stanza
        from stanza.resources.common import DEFAULT_MODEL_DIR
    except ModuleNotFoundError as error:
        raise SystemExit(
            "Stanza is required. Install the project environment, then run "
            "`python -c \"import stanza; stanza.download('en')\"`."
        ) from error
    resources_dir = Path(os.environ.get("STANZA_RESOURCES_DIR", DEFAULT_MODEL_DIR))
    if not (resources_dir / "en").exists():
        raise SystemExit(
            f"English Stanza resources are missing from {resources_dir}. Run "
            "`python -c \"import stanza; stanza.download('en')\"`."
        )
    pipeline = stanza.Pipeline(
        "en", processors=STANZA_PROCESSORS, dir=str(resources_dir), use_gpu=False, verbose=False
    )
    return stanza.__version__, pipeline


def stanza_vpc_matches(pipeline, sentence: str, pv: str) -> list[dict]:
    parts = pv.split()
    if len(parts) != 2:
        return []
    verb_lemma, particle_lemma = parts
    matches = []
    for parsed_sentence in pipeline(sentence).sentences:
        words = parsed_sentence.words
        for verb in words:
            if normalize(verb.lemma) != verb_lemma:
                continue
            for particle in words:
                if (
                    particle.head == verb.id
                    and particle.deprel == "compound:prt"
                    and normalize(particle.lemma) == particle_lemma
                    and isinstance(verb.id, int)
                    and isinstance(particle.id, int)
                    and particle.id == verb.id + 1
                ):
                    following_adp = next(
                        (
                            word.text for word in words
                            if word.id == particle.id + 1 and word.upos == "ADP"
                        ),
                        "",
                    )
                    matches.append({
                        "surface_form": f"{verb.text} {particle.text}",
                        "verb": verb.text,
                        "particle": particle.text,
                        "verb_id": verb.id,
                        "particle_id": particle.id,
                        "deprel": particle.deprel,
                        "following_adp": following_adp,
                    })
    return matches


def filter_with_stanza(rows: list[dict]) -> tuple[list[dict], list[dict], str]:
    stanza_version, pipeline = load_stanza_pipeline()
    kept, audit_rows = [], []
    for row in rows:
        matches_a = stanza_vpc_matches(pipeline, row["sentence_a"], row["pv_normalized"])
        matches_b = stanza_vpc_matches(pipeline, row["sentence_b"], row["pv_normalized"])
        if len(matches_a) != 1:
            status, reason = "removed", "stanza_no_unique_compound_prt_a"
        elif len(matches_b) != 1:
            status, reason = "removed", "stanza_no_unique_compound_prt_b"
        else:
            surface_match = normalize(matches_a[0]["surface_form"]) == normalize(matches_b[0]["surface_form"])
            status = "kept"
            reason = "stanza_verified_compound_prt" if surface_match else "stanza_surface_form_mismatch"
            row["stanza_surface_form_a"] = matches_a[0]["surface_form"]
            row["stanza_surface_form_b"] = matches_b[0]["surface_form"]
            row["stanza_surface_form_match"] = "y" if surface_match else "n"
            row["stanza_possible_phrasal_prepositional_a"] = matches_a[0]["following_adp"]
            row["stanza_possible_phrasal_prepositional_b"] = matches_b[0]["following_adp"]
            kept.append(row)
        audit_rows.append({
            "source_file": row["source_file"], "model": row["model"],
            "batch_index": row["batch_index"], "candidate_index": row["candidate_index"],
            "pv_reported": row["pv_reported"], "sentence_a": row["sentence_a"],
            "sentence_b": row["sentence_b"], "status": status, "reason": reason,
            "matches_a": json.dumps(matches_a), "matches_b": json.dumps(matches_b),
        })
    return kept, audit_rows, stanza_version


def read_candidates() -> list[dict]:
    rows = []
    for path in sorted(INPUT_DIR.glob("*-1shot-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "batches" not in data or "model" not in data:
            continue
        for batch in data["batches"]:
            for candidate_index, candidate in enumerate(batch.get("candidates", [])):
                pv = normalize(candidate.get("pv"))
                sentence_a = str(candidate.get("sentence_a", "")).strip()
                sentence_b = str(candidate.get("sentence_b", "")).strip()
                rows.append({
                    "source_file": path.name,
                    "model": data["model"],
                    "prompt_version": data.get("parameters", {}).get("prompt_version", ""),
                    "n_shots": data.get("parameters", {}).get("n_shots", ""),
                    "batch_index": batch.get("batch_index"),
                    "candidate_index": candidate_index,
                    "pv_reported": candidate.get("pv", ""),
                    "pv_normalized": pv,
                    "sentence_a": sentence_a,
                    "sentence_b": sentence_b,
                    "reported_pv_is_two_words": "y" if len(pv.split()) == 2 else "n",
                })
    return rows


def prepare() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if ANNOTATIONS_PATH.exists():
        raise SystemExit(
            f"Existing annotations found at {ANNOTATIONS_PATH}. Archive or remove them before "
            "preparing a new Stanza-filtered review."
        )
    rows = read_candidates()
    if not rows:
        raise SystemExit(f"No one-shot run JSON files found in {INPUT_DIR}")
    rows, stanza_audit, stanza_version = filter_with_stanza(rows)
    with STANZA_AUDIT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "source_file", "model", "batch_index", "candidate_index", "pv_reported",
            "sentence_a", "sentence_b", "status", "reason", "matches_a", "matches_b",
        ])
        writer.writeheader()
        writer.writerows(stanza_audit)
    if not rows:
        raise SystemExit("Stanza removed every candidate; see the Stanza audit CSV.")

    unique: dict[tuple[str, str, str], dict] = {}
    for row in rows:
        key = (row["pv_normalized"], normalize(row["sentence_a"]), normalize(row["sentence_b"]))
        unique.setdefault(key, row)
    review_rows = list(unique.values())
    random.Random(1).shuffle(review_rows)

    by_model = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)

    manifest = {}
    for index, row in enumerate(review_rows, start=1):
        row["id"] = f"one_{index:04d}"
        manifest[row["id"]] = {
            key: row.pop(key)
            for key in (
                "source_file", "model", "prompt_version", "n_shots", "batch_index",
                "candidate_index", "stanza_surface_form_a", "stanza_surface_form_b",
                "stanza_surface_form_match", "stanza_possible_phrasal_prepositional_a",
                "stanza_possible_phrasal_prepositional_b",
            )
        }

    with REVIEW_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(review_rows)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary = {
        "stanza_version": stanza_version,
        "parsed_candidates_after_stanza_filter": len(rows),
        "stanza_filter": {
            "kept": sum(row["status"] == "kept" for row in stanza_audit),
            "removed": sum(row["status"] == "removed" for row in stanza_audit),
            "kept_with_surface_form_mismatch": sum(
                row["reason"] == "stanza_surface_form_mismatch" for row in stanza_audit
            ),
            "kept_with_possible_phrasal_prepositional": sum(
                row["status"] == "kept" and any(
                    match.get("following_adp")
                    for matches in (json.loads(row["matches_a"]), json.loads(row["matches_b"]))
                    for match in matches
                )
                for row in stanza_audit
            ),
            "removed_by_reason": dict(Counter(
                row["reason"] for row in stanza_audit if row["status"] == "removed"
            )),
            "audit_path": str(STANZA_AUDIT_PATH.relative_to(ROOT)),
        },
        "unique_sentence_pairs_for_review": len(review_rows),
        "distinct_normalized_two_word_pvs": sorted({
            row["pv_normalized"] for row in rows if row["reported_pv_is_two_words"] == "y"
        }),
        "by_model": {
            model: {
                "parsed_candidates": len(model_rows),
                "distinct_normalized_two_word_pvs": sorted({
                    row["pv_normalized"] for row in model_rows if row["reported_pv_is_two_words"] == "y"
                }),
            }
            for model, model_rows in by_model.items()
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Stanza kept {len(rows)} of {len(stanza_audit)} candidates; audit: {STANZA_AUDIT_PATH}")
    print(f"Saved {len(review_rows)} blinded one-shot pairs to {REVIEW_PATH}")
    print(f"Saved one-shot summary to {SUMMARY_PATH}")


def score() -> None:
    if not ANNOTATIONS_PATH.exists() or not MANIFEST_PATH.exists():
        raise SystemExit("Annotate with pilot/annotate_open_generation.py first.")
    with ANNOTATIONS_PATH.open(newline="", encoding="utf-8") as f:
        reviews = list(csv.DictReader(f))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    relaxed_required = [
        field for field in ANNOTATION_FIELDS if field != ENDPOINT_COMPOSITIONALITY_FIELD
    ]
    counts = Counter()
    judgments_by_field = {field: Counter() for field in ANNOTATION_FIELDS}
    strict_by_model = Counter()
    relaxed_by_model = Counter()
    for row in reviews:
        values = [row.get(field, "").strip().lower() for field in ANNOTATION_FIELDS]
        for field, value in zip(ANNOTATION_FIELDS, values):
            judgments_by_field[field][value or "blank"] += 1
        if not any(values):
            continue
        counts["started"] += 1
        if all(value in {"y", "n", "r"} for value in values):
            counts["fully_annotated"] += 1
        if "r" in values:
            counts["review_later"] += 1
        model = manifest[row["id"]]["model"]
        stanza_surface_match = manifest[row["id"]].get("stanza_surface_form_match") == "y"
        if all(value == "y" for value in values) and stanza_surface_match:
            counts["acceptable"] += 1
            strict_by_model[model] += 1
        if stanza_surface_match and all(
            row.get(field, "").strip().lower() == "y" for field in relaxed_required
        ):
            counts["acceptable_without_compositionality_requirement"] += 1
            relaxed_by_model[model] += 1
    print(json.dumps({
        "total_pairs": len(reviews),
        "started_pairs": counts["started"],
        "fully_annotated_pairs": counts["fully_annotated"],
        "review_later_pairs": counts["review_later"],
        "unstarted_pairs": len(reviews) - counts["started"],
        "judgments_by_question": {
            field: dict(judgments_by_field[field]) for field in ANNOTATION_FIELDS
        },
        "stanza_surface_form_mismatches": sum(
            entry.get("stanza_surface_form_match") == "n" for entry in manifest.values()
        ),
        "acceptable_pairs": counts["acceptable"],
        "acceptable_by_generator": dict(strict_by_model),
        "acceptable_without_endpoint_compositionality_requirement": counts[
            "acceptable_without_compositionality_requirement"
        ],
        "acceptable_without_endpoint_compositionality_by_generator": dict(relaxed_by_model),
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "score"])
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        score()


if __name__ == "__main__":
    main()
