"""Prepare Tu & Roth PVC positives using supplied annotations, without parsing."""
from __future__ import annotations

import json
import urllib.request
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from integration_io import bind_manifest, directory_lock, write_json, write_jsonl, write_text
from paws_judge import read_jsonl, source_file_sha256


ANNOTATION_FILES = ('ids_train.jsonl', 'ids_val.jsonl', 'ids_test.jsonl')
ANNOTATION_BASE = ('https://raw.githubusercontent.com/vered1986/lexcomp/master/'
                   'diagnostic_classifiers/data/vpc_classification/')
SOURCE_URL = 'https://huggingface.co/datasets/Joanne/UBMI/resolve/main/data/Full/PVC.jsonl'
EXPECTED_COUNTS = {'total': 1348, 'positive': 878, 'negative': 470, 'expression_types': 23}


def required_text(row: dict, field: str, where: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{where}: missing/nontext {field}')
    return value


def annotation_rows(path: Path) -> list[dict]:
    rows = read_jsonl(path)
    for index, row in enumerate(rows, 1):
        where = f'{path.name}:{index}'
        if not isinstance(row, dict):
            raise ValueError(f'{where}: expected annotation object')
        required_text(row, 'bnc_id', where)
        required_text(row, 'span_text', where)
        if row.get('label') not in ('true', 'false'):
            raise ValueError(f'{where}: label must be the string true or false')
    return rows


def fetch_annotations(cache_dir: Path, *, opener=urllib.request.urlopen) -> dict:
    """Explicit download only; existing files are verified and never overwritten."""
    with directory_lock(cache_dir):
        manifest_path = cache_dir / 'download-manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            for name in ANNOTATION_FILES:
                path = cache_dir / name
                if source_file_sha256(path) != manifest['files'][name]['sha256']:
                    raise ValueError(f'annotation cache hash mismatch: {name}; use a new cache directory')
                annotation_rows(path)
            return manifest
        if any((cache_dir / name).exists() for name in ANNOTATION_FILES):
            raise ValueError('incomplete/unmanifested annotation cache; use a new cache directory')
        # Download and validate all three before publishing any cache file.
        contents = {}
        import tempfile
        with tempfile.TemporaryDirectory(prefix='tu-roth-annotations-') as temporary:
            for name in ANNOTATION_FILES:
                with opener(ANNOTATION_BASE + name, timeout=30) as response:
                    contents[name] = response.read().decode('utf-8')
                path = Path(temporary) / name
                path.write_text(contents[name], encoding='utf-8')
                annotation_rows(path)
            manifest = {
                'retrieved_at': datetime.now(timezone.utc).isoformat(),
                'files': {name: {'url': ANNOTATION_BASE + name,
                                 'sha256': source_file_sha256(Path(temporary) / name)}
                          for name in ANNOTATION_FILES},
            }
        for name, content in contents.items():
            write_text(cache_dir / name, content)
        write_json(manifest_path, manifest)
        return manifest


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
        result.append((row, metadata))
    return result


def cross_check(imported: list[tuple[dict, dict]], annotations: dict[str, list[dict]]):
    available = defaultdict(deque)
    for name in ANNOTATION_FILES:
        for line, row in enumerate(annotations[name], 1):
            key = (row['bnc_id'], row['span_text'], row['label'])
            available[key].append({'file': name, 'line': line, 'annotation': row})
    matches, missing = {}, []
    for row, metadata in sorted(imported, key=lambda item: item[0]['id']):
        key = (metadata['BNC'], metadata['lemma'], 'true' if row['label'] == 'm' else 'false')
        if available[key]:
            matches[row['id']] = available[key].popleft()
        else:
            missing.append({'ubmi_id': row['id'], 'bnc_id': key[0], 'lemma': key[1],
                            'expected_lexcomp_label': key[2]})
    unmatched = [entry for key in sorted(available) for entry in available[key]]
    return matches, {'matched': len(matches), 'missing_or_mismatched_ubmi': missing,
                     'unmatched_lexcomp': unmatched, 'success': not missing and not unmatched,
                     'matching': 'exact BNC ID, supplied lemma, m=true/l=false; multiplicity preserved',
                     'released_splits': 'provenance only; integration split is all'}


def prepare_tu_roth(input_path: Path, annotations_dir: Path, out_dir: Path, *,
                    expected_counts: dict | None = None) -> dict:
    """Offline import; strict release counts by default (fixture override in tests)."""
    expected = EXPECTED_COUNTS if expected_counts is None else expected_counts
    annotation_paths = [annotations_dir / name for name in ANNOTATION_FILES]
    download_manifest = annotations_dir / 'download-manifest.json'
    inputs = [input_path, *annotation_paths]
    if download_manifest.exists():
        inputs.append(download_manifest)
    output_names = ('sources.jsonl', 'excluded-negatives.jsonl', 'cross-check.json',
                    'coverage.json', 'manifest.json', 'preparation-config.json', '.integration.lock')
    if any(path.resolve() in {(out_dir / name).resolve() for name in output_names} for path in inputs):
        raise ValueError('preparation outputs must not overwrite inputs')
    config = {
        'kind': 'tu-roth-preparation-v1', 'input_sha256': source_file_sha256(input_path),
        'annotation_sha256': {path.name: source_file_sha256(path) for path in annotation_paths},
        'download_manifest_sha256': source_file_sha256(download_manifest) if download_manifest.exists() else None,
        'implementation_sha256': source_file_sha256(Path(__file__)),
        'expected_counts': expected, 'selection': 'label=m; supplied targets and lemmas; no Stanza',
    }
    if download_manifest.exists():
        download = json.loads(download_manifest.read_text(encoding='utf-8'))
        for name, sha256 in config['annotation_sha256'].items():
            if download['files'][name]['sha256'] != sha256:
                raise ValueError(f'annotation cache hash mismatch: {name}')
    with directory_lock(out_dir):
        bind_manifest(out_dir / 'preparation-config.json', config)
        imported = read_ubmi(input_path)
        annotations = {path.name: annotation_rows(path) for path in annotation_paths}
        matches, check = cross_check(imported, annotations)
        labels = Counter(row['label'] for row, _ in imported)
        expressions = Counter(metadata['lemma'] for _, metadata in imported)
        positives = Counter(metadata['lemma'] for row, metadata in imported if row['label'] == 'm')
        actual = {'total': len(imported), 'positive': labels['m'], 'negative': labels['l'],
                  'expression_types': len(expressions)}
        coverage = {**actual, 'expected_counts': expected, 'label_counts': dict(sorted(labels.items())),
                    'by_expression': dict(sorted(expressions.items())),
                    'positive_by_expression': dict(sorted(positives.items())),
                    'cross_check_success': check['success'], 'counts_match': actual == expected}
        write_json(out_dir / 'cross-check.json', check)
        write_json(out_dir / 'coverage.json', coverage)
        if not check['success'] or actual != expected:
            raise ValueError('Tu & Roth cross-check or release counts failed; inspect cross-check.json and coverage.json')
        sources, excluded = [], []
        for row, metadata in sorted(imported, key=lambda item: item[0]['id']):
            record_id = f'tu_roth_2012:all:{row["id"]}'
            provenance = {'annotation': row, 'additional_information': metadata,
                          'lexcomp': matches[row['id']], 'source_url': SOURCE_URL,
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
                    'annotation_paths': [str(path) for path in annotation_paths],
                    'annotation_urls': {name: ANNOTATION_BASE + name for name in ANNOTATION_FILES},
                    'coverage': coverage,
                    'outputs_sha256': {name: source_file_sha256(out_dir / name) for name in
                                       ('sources.jsonl', 'excluded-negatives.jsonl', 'cross-check.json', 'coverage.json')}}
        write_json(out_dir / 'manifest.json', manifest)
        return coverage
