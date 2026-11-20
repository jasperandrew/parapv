#!/usr/bin/env python3
"""Export generation records to a reduced CSV for review."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


COLUMNS = (
    'record_id', 'prompt_mode', 'shots', 'prompt_variant',
    'raw_completion', 'source_sentence', 'target_pv',
)


def export_csv(source: Path, output: Path) -> int:
    if source.resolve() == output.resolve():
        raise ValueError('Input and output paths must differ.')
    records = []
    with source.open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = [key for key in COLUMNS if key != 'raw_completion' and key not in record]
            if missing:
                raise ValueError(f'{source}:{line_number}: missing columns: {", ".join(missing)}')
            records.append({key: record.get(key) for key in COLUMNS})
    with output.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(records)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Run directory or generations JSONL file')
    parser.add_argument('--output', type=Path, help='CSV path (default: input path with .csv suffix)')
    args = parser.parse_args()
    source = args.input / 'generations.jsonl' if args.input.is_dir() else args.input
    output = args.output if args.output is not None else source.with_suffix('.csv')
    count = export_csv(source, output)
    print(f'Wrote {count} records to {output}')


if __name__ == '__main__':
    main()
