"""Prepare Tu & Roth PVC positives from the release JSONL."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .integration_io import bind_manifest, directory_lock, write_json, write_jsonl
from parapv.tools.io import file_hash, read_jsonl


SOURCE_URL = 'https://huggingface.co/datasets/Joanne/UBMI/resolve/main/data/Full/PVC.jsonl'
EXPECTED_COUNTS = {'total': 1348, 'positive': 878, 'negative': 470, 'expression_types': 23}


def required_text(row: dict, field: str, where: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{where}: missing/nontext {field}')
    return value


def read_ubmi(path: Path) -> list[tuple[dict, dict]]:
    result, ids = [], set()
    for index, row in enumerate(read_jsonl(path), 1):
        where = f'{path.name}:{index}'
        if not isinstance(row, dict):
            raise ValueError(f'{where}: expected source object')
        identifier = required_text(row, 'id', where)
        if identifier in ids:
            raise ValueError(f'{where}: duplicate UBMI ID: {identifier}')
        ids.add(identifier)
        if row.get('label') not in ('m', 'l'):
            raise ValueError(f'{where}: label must be m or l')
        if row.get('ref_id') != 'PVC' or row.get('dataset_id') != 'PVC':
            raise ValueError(f'{where}: expected PVC ref_id and dataset_id')
        sentence, target = required_text(row, 'context', where), required_text(row, 'pme', where)
        span = row.get('position')
        if (not isinstance(span, list) or len(span) != 2
                or any(type(value) is not int for value in span)
                or not 0 <= span[0] < span[1] <= len(sentence)):
            raise ValueError(f'{where}: invalid position bounds')
        if sentence[span[0]:span[1]] != target:
            raise ValueError(f'{where}: context[position[0]:position[1]] != pme')
        try:
            metadata = json.loads(required_text(row, 'additional_information', where))
        except ValueError as exc:
            raise ValueError(f'{where}: invalid additional_information: {exc}') from exc
        if not isinstance(metadata, dict):
            raise ValueError(f'{where}: additional_information must decode to an object')
        required_text(metadata, 'lemma', where)
        required_text(metadata, 'BNC', where)
        folds = metadata.get('five_folds')
        if (not isinstance(folds, list) or len(folds) != 5
                or any(split not in ('train', 'validation', 'test') for split in folds)):
            raise ValueError(f'{where}: expected five valid fold assignments')
        result.append((row, metadata))
    return result


def prepare_tu_roth(input_path: Path, out_dir: Path, *,
                    expected_counts: dict | None = None) -> dict:
    """Offline import; strict release counts by default (fixture override in tests)."""
    input_path = input_path.resolve()
    expected = EXPECTED_COUNTS if expected_counts is None else expected_counts
    output_names = ('sources.jsonl', 'excluded-negatives.jsonl', 'coverage.json',
                    'manifest.json', 'preparation-config.json', '.integration.lock')
    if input_path in {(out_dir / name).resolve() for name in output_names}:
        raise ValueError('preparation outputs must not overwrite inputs')
    config = {
        'kind': 'tu-roth-preparation-v2', 'input_sha256': file_hash(input_path),
        'expected_counts': expected, 'selection': 'label=m; supplied targets and lemmas; no Stanza',
    }
    with directory_lock(out_dir):
        imported = read_ubmi(input_path)
        labels = Counter(row['label'] for row, _ in imported)
        expressions = Counter(metadata['lemma'] for _, metadata in imported)
        positives = Counter(metadata['lemma'] for row, metadata in imported if row['label'] == 'm')
        actual = {'total': len(imported), 'positive': labels['m'], 'negative': labels['l'],
                  'expression_types': len(expressions)}
        coverage = {**actual, 'expected_counts': expected, 'label_counts': dict(sorted(labels.items())),
                    'by_expression': dict(sorted(expressions.items())),
                    'positive_by_expression': dict(sorted(positives.items())),
                    'counts_match': actual == expected}
        bind_manifest(out_dir / 'preparation-config.json', config)
        write_json(out_dir / 'coverage.json', coverage)
        if actual != expected:
            raise ValueError('Tu & Roth release counts failed; inspect coverage.json')
        sources, excluded = [], []
        for row, metadata in sorted(imported, key=lambda item: item[0]['id']):
            record_id = f'tu_roth_2012:all:{row["id"]}'
            provenance = {'annotation': row, 'additional_information': metadata,
                          'source_url': SOURCE_URL,
                          'source_file': str(input_path), 'source_sha256': config['input_sha256']}
            if row['label'] == 'l':
                excluded.append({'record_id': record_id, 'ubmi_id': row['id'],
                                 'reason': 'negative label l (simplex verb plus preposition)',
                                 'provenance': provenance})
                continue
            sources.append({'record_id': record_id, 'dataset_source': 'tu_roth_2012',
                            'source_sentence': row['context'], 'target_pv': row['pme'],
                            'target_pv_lemma': metadata['lemma'], 'provenance': provenance})
        write_jsonl(out_dir / 'sources.jsonl', sources)
        write_jsonl(out_dir / 'excluded-negatives.jsonl', excluded)
        manifest = {'configuration': config, 'input_path': str(input_path),
                    'coverage': coverage,
                    'outputs_sha256': {name: file_hash(out_dir / name) for name in
                                       ('sources.jsonl', 'excluded-negatives.jsonl', 'coverage.json')}}
        write_json(out_dir / 'manifest.json', manifest)
        return coverage
