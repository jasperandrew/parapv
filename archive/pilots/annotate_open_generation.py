"""Interactively annotate generated PV pairs in a terminal side by side."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import termios
import textwrap
import tty
from pathlib import Path


DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results" / "open_generation"
CORE_FIELDS = [
    ("same_verb_particle_construction(y/n)", "Same verb-particle construction"),
    ("both_grammatical(y/n)", "Both grammatical and sensical"),
    ("different_senses(y/n)", "Different senses"),
    ("different_compositionality(y/n)", "Different compositionality"),
    ("opposite_compositionality(y/n)", "Compositional vs. non-compositional"),
]
SURFACE_FORM_FIELD = ("same_surface_form(y/n)", "Same surface form")
EARLY_EXIT_FIELDS = {field for field, _ in CORE_FIELDS[:4]}


def write_rows(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def emphasize(sentence: str, span: str, following_adp: str) -> str:
    if not span:
        return sentence
    if following_adp:
        continuation = re.compile(
            rf"({re.escape(span)})(\s+)({re.escape(following_adp)})", re.IGNORECASE
        )
        highlighted, substitutions = continuation.subn(
            lambda match: f"\033[1;36m{match.group(1)}\033[0m{match.group(2)}"
            f"\033[33m{match.group(3)}\033[0m",
            sentence,
            count=1,
        )
        if substitutions:
            return highlighted
    pattern = re.compile(re.escape(span), re.IGNORECASE)
    return pattern.sub(lambda match: f"\033[1;36m{match.group()}\033[0m", sentence, count=1)


def show_pair(
    row: dict[str, str], pair_position: int, total_pairs: int, label: str, value: str,
    span_a: str, span_b: str, following_adp_a: str, following_adp_b: str, show_pp_flag: bool,
) -> None:
    width = 100
    print("\n" + "=" * width)
    print(f"{pair_position}/{total_pairs}  {row['id']}  PV: {row['pv_normalized']}")
    for prefix, sentence, span, following_adp in (
        ("A", row["sentence_a"], span_a, following_adp_a),
        ("B", row["sentence_b"], span_b, following_adp_b),
    ):
        sentence = emphasize(sentence, span, following_adp)
        lines = textwrap.wrap(sentence, width=width - 3) or [""]
        print(f"{prefix}: {lines[0]}")
        for line in lines[1:]:
            print(f"   {line}")
    current = f" (Current: {value})" if value else ""
    flag = ""
    if show_pp_flag and (following_adp_a or following_adp_b):
        flag = " \033[33m(possible phrasal-prepositional continuation)\033[0m"
    print(f"{label}?{current}{flag}")


def read_key() -> str:
    prompt = "[y/a/1=yes, n/s/2=no, r/d/3=review, b/q=previous, f/e=next, x=exit]: "
    if not sys.stdin.isatty():
        return input(prompt).strip().lower()[:1]
    print(prompt, end="", flush=True)
    file_descriptor = sys.stdin.fileno()
    previous = termios.tcgetattr(file_descriptor)
    try:
        tty.setcbreak(file_descriptor)
        value = sys.stdin.read(1).lower()
    finally:
        termios.tcsetattr(file_descriptor, termios.TCSADRAIN, previous)
    print(value)
    return value


def load_state(path: Path) -> tuple[str, str] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return str(data["row_id"]), str(data["field"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def save_state(path: Path, row: dict[str, str], field: str) -> None:
    path.write_text(json.dumps({"row_id": row["id"], "field": field}) + "\n", encoding="utf-8")


def main(results_dir: Path) -> None:
    review_paths = sorted(results_dir.glob("*_review.csv"))
    if len(review_paths) != 1:
        raise SystemExit(f"Expected one review CSV in {results_dir}; found {len(review_paths)}.")
    source_review_path = review_paths[0]
    annotations_path = source_review_path.with_name(source_review_path.name.replace("_review.csv", "_annotations.csv"))
    manifest_path = source_review_path.with_name(source_review_path.name.replace("_review.csv", "_review_manifest.json"))
    state_path = annotations_path.with_suffix(".state.json")
    input_path = annotations_path if annotations_path.exists() else source_review_path
    with input_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    if "review_later_fields" in columns:
        columns.remove("review_later_fields")
        for row in rows:
            row.pop("review_later_fields", None)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    fields = CORE_FIELDS
    if not manifest or not all("stanza_surface_form_match" in manifest.get(row["id"], {}) for row in rows):
        fields = [*CORE_FIELDS, SURFACE_FORM_FIELD]
    for field, _ in fields:
        if field not in columns:
            columns.append(field)
            for row in rows:
                row[field] = ""
    targets = [
        (row, field, label)
        for row in rows
        if row.get("assistant_triage") != "reject"
        for field, label in fields
    ]
    if not targets:
        raise SystemExit("No reviewable annotation fields found.")
    reviewable_rows = [row for row in rows if row.get("assistant_triage") != "reject"]
    pair_positions = {row["id"]: index for index, row in enumerate(reviewable_rows, start=1)}

    state = load_state(state_path)
    position = 0
    if state:
        for index, (row, field, _) in enumerate(targets):
            if (row["id"], field) == state:
                position = index
                break
    else:
        for index, (row, field, _) in enumerate(targets):
            if row.get(field) not in {"y", "n"}:
                position = index
                break

    while True:
        row, field, label = targets[position]
        save_state(state_path, row, field)
        parser_data = manifest.get(row["id"], {})
        is_construction_question = field == "same_verb_particle_construction(y/n)"
        show_pair(
            row, pair_positions[row["id"]], len(reviewable_rows), label, row.get(field, ""),
            parser_data.get("stanza_surface_form_a", ""),
            parser_data.get("stanza_surface_form_b", ""),
            parser_data.get("stanza_possible_phrasal_prepositional_a", "") if is_construction_question else "",
            parser_data.get("stanza_possible_phrasal_prepositional_b", "") if is_construction_question else "",
            is_construction_question,
        )
        value = read_key()
        if value in {"b", "q"}:
            position = max(0, position - 1)
            continue
        if value in {"f", "e"}:
            position = min(len(targets) - 1, position + 1)
            continue
        if value == "x":
            print(f"Position saved to {state_path}.")
            return
        if value in {"y", "a", "1"}:
            row[field] = "y"
        elif value in {"n", "s", "2"}:
            row[field] = "n"
        elif value in {"r", "d", "3"}:
            row[field] = "r"
        else:
            print("Press y/a/1, n/s/2, r/d/3, b/q, f/e, or x.")
            continue
        write_rows(annotations_path, columns, rows)
        if value in {"n", "s", "2"} and field in EARLY_EXIT_FIELDS:
            next_pair = (position // len(fields) + 1) * len(fields)
            position = min(len(targets) - 1, next_pair)
        else:
            position = min(len(targets) - 1, position + 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    try:
        main(args.results_dir)
    except KeyboardInterrupt:
        print("\nStopped. The CSV contains the last submitted judgment only.")
        sys.exit(130)
