#!/usr/bin/env python3
"""Print summary statistics for a curated PAWS JSONL file."""

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="Curated PAWS JSONL file")
    args = parser.parse_args()

    total = 0
    source_counts: Counter[str] = Counter()
    distinct_pvs: set[str] = set()
    sentence1_words = 0
    sentence2_words = 0

    with args.jsonl.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            try:
                row = json.loads(line)
                sentence1 = row["sentence1"]
                sentence2 = row["sentence2"]
                pv = row["pv"]
                source = f"{row['src_set']}/{row['src_split']}"
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                parser.error(f"invalid row at {args.jsonl}:{line_number}: {exc}")

            total += 1
            source_counts[source] += 1
            distinct_pvs.add(pv)
            sentence1_words += len(sentence1.split())
            sentence2_words += len(sentence2.split())

    print(f"Pairs: {total:,}")
    for source, count in sorted(source_counts.items()):
        print(f"  {source}: {count:,}")
    print(f"Distinct PVs: {len(distinct_pvs):,}")
    if total:
        print(f"Average sentence1 length: {sentence1_words / total:.2f} words")
        print(f"Average sentence2 length: {sentence2_words / total:.2f} words")
    else:
        print("Average sentence lengths: n/a (empty file)")


if __name__ == "__main__":
    main()
