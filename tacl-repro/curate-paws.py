#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent
REQUIRED_COLUMNS = {"id", "sentence1", "sentence2", "label"}
_STANZA_NLP = None
_STANZA_DEVICE = None


def progress(current, total, update=True):
    if update or current == total:
        print(
            f"\r{current:,}/{total:,} ({current / total * 100:.1f}%)",
            end="",
            flush=True,
        )


def discover_paws_sets(paws_dir: Path) -> dict[str, dict[str, list[Path]]]:
    """Discover immediate subdirectories containing Parquet files and their splits."""
    paws_sets: dict[str, dict[str, list[Path]]] = {}
    for set_dir in sorted(p for p in paws_dir.iterdir() if p.is_dir()):
        split_files: dict[str, list[Path]] = {}
        for parquet_path in sorted(set_dir.glob("*.parquet")):
            split = parquet_path.name.split("-", 1)[0]
            if split.endswith(".parquet"):
                split = parquet_path.stem
            split_files.setdefault(split, []).append(parquet_path)
        if split_files:
            paws_sets[set_dir.name] = split_files
    return paws_sets


def resolve_paws_root(paws_dir: Path) -> Path:
    """Validate that the supplied path is the root of the cloned PAWS repo."""
    if not paws_dir.is_dir():
        raise SystemExit(
            f"Could not find directory {paws_dir}. Pass the root of the cloned PAWS repo."
        )
    if not discover_paws_sets(paws_dir):
        raise SystemExit(
            f"No subdirectories containing Parquet files found under {paws_dir}. "
            "Pass the root of the cloned PAWS repo."
        )
    return paws_dir


def sentence_vpcs(text: str) -> list[str]:
    """Return Stanza-detected verb-particle combinations in token order."""
    global _STANZA_NLP, _STANZA_DEVICE
    if _STANZA_NLP is None:
        try:
            import stanza
        except ImportError as exc:
            raise SystemExit("Stanza is required to identify phrasal verbs") from exc
        _STANZA_NLP = stanza.Pipeline(
            lang="en",
            processors="tokenize,pos,lemma,depparse",
            use_gpu=True,
            verbose=False,
        )
        _STANZA_DEVICE = str(_STANZA_NLP.device)
        print(f"Stanza device: {_STANZA_NLP.device}", flush=True)

    doc = _STANZA_NLP(text)
    vpcs = []
    for sentence in doc.sentences:
        words = sentence.words
        for particle in words:
            if particle.deprel != "compound:prt" or particle.head <= 0:
                continue
            head = words[particle.head - 1]
            if head.upos not in {"VERB", "AUX"}:
                continue
            verb = (head.lemma or head.text).lower()
            particle_lemma = (particle.lemma or particle.text).lower()
            vpcs.append(f"{verb} {particle_lemma}")
    return vpcs


def identify_pv(sentence1: str, sentence2: str) -> str | None:
    """Return a VPC from the pair, unless absent on both sides or shared."""
    vpcs1 = sentence_vpcs(sentence1)
    vpcs2 = sentence_vpcs(sentence2)
    if _STANZA_DEVICE and _STANZA_DEVICE.startswith("cuda"):
        import torch
        torch.cuda.synchronize(_STANZA_NLP.device)
    if not vpcs1 and not vpcs2:
        return None
    if set(vpcs1) & set(vpcs2):
        return None

    # If the pair has several distinct VPCs, select the first in sentence order.
    return next(iter(dict.fromkeys(vpcs1 + vpcs2)))


def process_paws(paws_root: Path, output_path: Path, selected_set: str) -> dict:
    """
    Step 0: Combine all PAWS splits into one dataset.
    Step 1: Filter out non-paraphrase pairs.
    Step 2: Identify PVs.
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit("pandas is required to read the PAWS Parquet files") from exc
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("A Parquet engine is required; install pyarrow in the active environment") from exc

    paws_sets = discover_paws_sets(paws_root)
    if selected_set != "all" and selected_set not in paws_sets:
        available = ", ".join(sorted(paws_sets))
        raise SystemExit(f"Unknown PAWS set {selected_set!r}. Available sets: {available}")
    set_names = tuple(sorted(paws_sets)) if selected_set == "all" else (selected_set,)
    sources = []
    for set_name in set_names:
        for split, files in sorted(paws_sets[set_name].items()):
            sources.append((set_name, split, files))

    rows_processed = 0
    total_rows = sum(
        pq.ParquetFile(path).metadata.num_rows
        for _, _, files in sources
        for path in files
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_counts: dict[str, int] = {}
    distinct_pvs: set[str] = set()
    sentence1_word_total = 0
    sentence2_word_total = 0

    with output_path.open("w", encoding="utf-8") as output:
        for config_dir_name, split, files in sources:
            source_key = f"{config_dir_name}/{split}"
            source_counts[source_key] = 0
            for parquet_path in files:
                try:
                    frame = pd.read_parquet(parquet_path)
                except ImportError as exc:
                    raise SystemExit("A Parquet engine is required; install pyarrow in the active environment") from exc

                for record in frame.to_dict(orient="records"):
                    if int(record["label"]) == 0:
                        rows_processed += 1
                        progress(rows_processed, total_rows, False)
                        continue

                    pv = identify_pv(record["sentence1"], record["sentence2"])
                    if not pv:
                        rows_processed += 1
                        progress(rows_processed, total_rows, False)
                        continue

                    row = {
                        "src_set": config_dir_name,
                        "src_split": split,
                        "src_id": int(record["id"]),
                        "sentence1": record["sentence1"],
                        "sentence2": record["sentence2"],
                        "label": int(record["label"]),
                        "pv": pv
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    source_counts[source_key] += 1
                    distinct_pvs.add(pv)
                    sentence1_word_total += len(record["sentence1"].split())
                    sentence2_word_total += len(record["sentence2"].split())

                    rows_processed += 1
                    progress(rows_processed, total_rows)
    print()

    return {
        "source_counts": source_counts,
        "distinct_pvs": distinct_pvs,
        "sentence1_word_total": sentence1_word_total,
        "sentence2_word_total": sentence2_word_total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Curate PAWS paraphrases from selected PAWS-Wiki configurations."
    )
    parser.add_argument(
        "--paws-dir",
        type=Path,
        required=True,
        help="Path to the root of the cloned PAWS repo",
    )
    parser.add_argument(
        "--set",
        metavar="SET",
        default="all",
        help="PAWS subdirectory name containing Parquet files, or all (default: all)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()

    paws_root = resolve_paws_root(args.paws_dir)
    available_sets = discover_paws_sets(paws_root)
    if args.set != "all" and args.set not in available_sets:
        parser.error(
            f"unknown set {args.set!r}; available sets: {', '.join(sorted(available_sets))}"
        )
    output_path = args.out_dir / f"paws-{args.set}-pvs.jsonl"
    stats = process_paws(paws_root, output_path, args.set)
    source_counts = stats["source_counts"]
    total = sum(source_counts.values())
    print(f"Wrote {total:,} PAWS pairs to {output_path}")
    for source, count in source_counts.items():
        print(f"  {source}: {count:,}")
    print(f"Distinct PVs: {len(stats['distinct_pvs']):,}")
    if total:
        avg_sentence1 = stats["sentence1_word_total"] / total
        avg_sentence2 = stats["sentence2_word_total"] / total
        print(f"Average sentence1 length: {avg_sentence1:.2f} words")
        print(f"Average sentence2 length: {avg_sentence2:.2f} words")


if __name__ == "__main__":
    main()
