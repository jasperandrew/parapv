#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent
REQUIRED_COLUMNS = {"id", "sentence1", "sentence2", "label"}
_STANZA_NLP = None
_STANZA_DEVICE = None
_VPC_CACHE: dict[str, list[str]] = {}
DEFAULT_BATCH_SIZE = 128


def progress(current, total):
    print(
        f"\r{current:,}/{total:,} ({current / total * 100:.2f}%)",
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


def load_stanza_pipeline():
    """Load the shared Stanza pipeline on the available CUDA device when possible."""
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
        print(f"\r{" "*100}\rStanza device: {_STANZA_NLP.device}", flush=True)
    return _STANZA_NLP


def extract_sentence_vpcs(doc) -> list[str]:
    """Return Stanza-detected verb-particle combinations in token order."""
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


def parse_sentence_batch(texts: list[str], batch_size: int) -> int:
    """Parse uncached unique texts in Stanza batches; return the number parsed."""
    missing = list(dict.fromkeys(text for text in texts if text not in _VPC_CACHE))
    if not missing:
        return 0

    nlp = load_stanza_pipeline()
    for start in range(0, len(missing), batch_size):
        batch = missing[start:start + batch_size]
        docs = nlp.bulk_process(batch)
        if len(docs) != len(batch):
            raise RuntimeError("Stanza returned a different number of documents than requested")
        for text, doc in zip(batch, docs):
            _VPC_CACHE[text] = extract_sentence_vpcs(doc)
        if _STANZA_DEVICE and _STANZA_DEVICE.startswith("cuda"):
            import torch
            torch.cuda.synchronize(nlp.device)
    return len(missing)


def identify_pv(sentence1: str, sentence2: str) -> str | None:
    """Return a VPC from the pair, unless absent on both sides or shared."""
    if sentence1 not in _VPC_CACHE or sentence2 not in _VPC_CACHE:
        parse_sentence_batch([sentence1, sentence2], batch_size=2)
    vpcs1 = _VPC_CACHE[sentence1]
    vpcs2 = _VPC_CACHE[sentence2]
    if not vpcs1 and not vpcs2:
        return None
    if set(vpcs1) & set(vpcs2):
        return None

    # If the pair has several distinct VPCs, select the first in sentence order.
    return next(iter(dict.fromkeys(vpcs1 + vpcs2)))


def process_paws(
    paws_root: Path,
    output_path: Path,
    selected_set: str,
    row_batch_size: int,
) -> None:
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
    resume_ids: dict[tuple[str, str], int] = {}

    # Resume each source split after its latest ID in the output.
    if output_path.exists():
        with output_path.open(encoding="utf-8") as existing_output:
            for line_number, line in enumerate(existing_output, start=1):
                try:
                    row = json.loads(line)
                    source = (row["src_set"], row["src_split"])
                    source_id = int(row["src_id"])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    raise SystemExit(
                        f"Invalid existing output row at {output_path}:{line_number}: {exc}"
                    ) from exc
                resume_ids[source] = max(resume_ids.get(source, source_id), source_id)

    with output_path.open("a", encoding="utf-8") as output:
        for config_dir_name, split, files in sources:
            for parquet_path in files:
                try:
                    frame = pd.read_parquet(parquet_path)
                except ImportError as exc:
                    raise SystemExit("A Parquet engine is required; install pyarrow in the active environment") from exc

                records = frame.to_dict(orient="records")
                resume_id = resume_ids.get((config_dir_name, split), -1)
                for start in range(0, len(records), row_batch_size):
                    batch = records[start:start + row_batch_size]
                    new_records = []
                    for record in batch:
                        if int(record["id"]) <= resume_id:
                            continue
                        else:
                            new_records.append(record)
                    positive_records = [record for record in new_records if int(record["label"]) != 0]
                    sentence_texts = [
                        text
                        for record in positive_records
                        for text in (record["sentence1"], record["sentence2"])
                    ]
                    parse_sentence_batch(sentence_texts, batch_size=row_batch_size * 2)

                    for record in positive_records:
                        pv = identify_pv(record["sentence1"], record["sentence2"])
                        if not pv:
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

                    rows_processed += len(batch)
                    progress(rows_processed, total_rows)
    print()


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
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"PAWS rows per processing batch (default: {DEFAULT_BATCH_SIZE})",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    paws_root = resolve_paws_root(args.paws_dir)
    available_sets = discover_paws_sets(paws_root)
    if args.set != "all" and args.set not in available_sets:
        parser.error(
            f"unknown set {args.set!r}; available sets: {', '.join(sorted(available_sets))}"
        )
    output_path = args.out_dir / f"paws-{args.set}-pvs.jsonl"
    process_paws(paws_root, output_path, args.set, args.batch_size)
    print(f"Finished writing curated pairs to {output_path}")


if __name__ == "__main__":
    main()
