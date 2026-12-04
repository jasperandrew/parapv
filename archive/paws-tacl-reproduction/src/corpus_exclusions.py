"""Explicit instance exclusions shared by corpus compilation and analysis."""
from __future__ import annotations

import csv
from pathlib import Path


def read_exclusions(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        if not {'parent_record_id', 'reason'} <= set(reader.fieldnames or []):
            raise ValueError('Exclusions CSV requires parent_record_id and reason columns')
        exclusions = {}
        for row in reader:
            record_id, reason = row['parent_record_id'].strip(), row['reason'].strip()
            if not record_id or not reason:
                raise ValueError('Each exclusion requires a parent_record_id and reason')
            if record_id in exclusions:
                raise ValueError(f'Duplicate exclusion: {record_id}')
            exclusions[record_id] = reason
    return exclusions


def exclude_records(records: list[dict], exclusions: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """Remove every configuration of an excluded instance without changing rows."""
    kept, removed = [], []
    for row in records:
        record_id = row.get('parent_record_id', row.get('record_id'))
        (removed if record_id in exclusions else kept).append(row)
    return kept, removed
