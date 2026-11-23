#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from parapv.tools.io import events

from .cli_output import clear_progress, progress
from .pv_parsing import parse_unique_texts, select_pair_pv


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


def paws_splits(paws_root: Path, selected_set: str):
    if not paws_root.is_dir():
        raise ValueError(f'Missing PAWS repository: {paws_root}')
    sets = discover_paws_sets(paws_root)
    if not sets:
        raise ValueError(f'No PAWS Parquet splits found under {paws_root}')
    if selected_set != 'all' and selected_set not in sets:
        raise ValueError(f'Unknown PAWS set {selected_set!r}. Available sets: {", ".join(sets)}')
    return [
        (name, split, files)
        for name, splits in sets.items() if selected_set in ('all', name)
        for split, files in sorted(splits.items())
    ]


def process_paws(
    sources,
    output_path: Path,
    row_batch_size: int,
    *, pipeline_factory,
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

    rows_processed = 0
    total_rows = sum(
        pq.ParquetFile(path).metadata.num_rows
        for _, _, files in sources
        for path in files
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen = {(row['src_set'], row['src_split'], row['src_id'])
            for row in events(output_path, recover=True)}
    nlp = None
    cache = {}

    def synchronize_cuda(_current, _total):
        if str(nlp.device).startswith('cuda'):
            import torch
            torch.cuda.synchronize(nlp.device)

    with output_path.open("a", encoding="utf-8") as output:
        for config_dir_name, split, files in sources:
            for parquet_path in files:
                try:
                    frame = pd.read_parquet(parquet_path)
                except ImportError as exc:
                    raise SystemExit("A Parquet engine is required; install pyarrow in the active environment") from exc

                records = frame.to_dict(orient="records")
                for start in range(0, len(records), row_batch_size):
                    batch = records[start:start + row_batch_size]
                    positive_records = [
                        record for record in batch if int(record['label']) != 0
                        and (config_dir_name, split, int(record['id'])) not in seen
                    ]
                    sentence_texts = [
                        text
                        for record in positive_records
                        for text in (record["sentence1"], record["sentence2"])
                    ]
                    if sentence_texts:
                        if nlp is None:
                            nlp = pipeline_factory()
                            clear_progress()
                            print(f'Stanza device: {nlp.device}', flush=True)
                        parse_unique_texts(nlp, sentence_texts, row_batch_size * 2,
                                           cache=cache, on_batch=synchronize_cuda)

                    for record in positive_records:
                        pv = select_pair_pv(cache[record['sentence1']], cache[record['sentence2']])
                        if not pv:
                            continue

                        key = (config_dir_name, split, int(record['id']))
                        if key in seen:
                            continue
                        seen.add(key)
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
