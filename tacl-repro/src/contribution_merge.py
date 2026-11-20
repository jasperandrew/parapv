"""Deterministic explicit-input merging without implicit deduplication."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from integration_io import write_json, write_jsonl
from paws_judge import read_jsonl, source_file_sha256


FINAL_FIELDS = {
    'parent_record_id', 'final_source', 'source_sentence', 'target_pv', 'target_pv_lemma',
    'original_reference_sentence', 'selected_reference_sentence', 'repair_attempt',
    'generation_model', 'generation_config', 'generation_response_id', 'generation_usage',
    'jev_judgment', 'uncalibrated_confidence', 'review_flag',
}


def bnc_identifiers(row: dict) -> set[tuple[str, str]]:
    """Read available BNC identifiers, including UBMI's path-form BNC field."""
    result = set()
    def visit(value):
        if isinstance(value, dict):
            document = value.get('bnc_document_id', value.get('document_id'))
            sentence = value.get('bnc_sentence_no', value.get('sentence_no'))
            if document is not None and sentence is not None:
                result.add((str(document), str(sentence)))
            for key, child in value.items():
                if key.lower() in {'bnc', 'bnc_id'} and isinstance(child, str):
                    match = re.search(r'(?:^|/)([^/]+?)(?:\.xml)?/(\d+)$', child)
                    if match:
                        result.add((match[1], match[2]))
                if key == 'additional_information' and isinstance(child, str):
                    try:
                        visit(json.loads(child))
                    except ValueError:
                        pass
                elif isinstance(child, (dict, list)):
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(row.get('provenance', {}))
    return result


def merge_contributions(contributions: list[tuple[str, list[dict]]]) -> tuple[list[dict], dict]:
    merged, ids = [], set()
    sentences, bnc = defaultdict(list), defaultdict(list)
    counts = Counter()
    available_bnc = Counter()
    for dataset, rows in contributions:
        if not dataset:
            raise ValueError('dataset source must be nonempty')
        counts[dataset] += 0
        available_bnc[dataset] += 0
        for row in rows:
            if missing := FINAL_FIELDS - row.keys():
                raise ValueError(f'incomplete final row; missing {sorted(missing)}')
            for field in ('parent_record_id', 'final_source', 'source_sentence', 'target_pv',
                          'selected_reference_sentence'):
                if not isinstance(row[field], str) or not row[field].strip():
                    raise ValueError(f'invalid final row field: {field}')
            if not isinstance(row['jev_judgment'], dict) or type(row['review_flag']) is not bool:
                raise ValueError('invalid final judgment or review flag')
            if any(type(row['jev_judgment'].get(field, {}).get('value')) is not bool
                   for field in ('meaning_preserved', 'reference_usable')):
                raise ValueError('incomplete final Jev decisions')
            identifier = row['parent_record_id']
            if identifier in ids:
                raise ValueError(f'duplicate parent ID: {identifier}')
            if row.get('dataset_source', dataset) != dataset:
                raise ValueError(f'dataset_source disagrees with explicit input: {identifier}')
            ids.add(identifier)
            merged.append({**row, 'dataset_source': dataset})
            counts[dataset] += 1
            entry = {'dataset_source': dataset, 'parent_record_id': identifier}
            sentences[row['source_sentence']].append(entry)
            identifiers = bnc_identifiers(row)
            available_bnc[dataset] += bool(identifiers)
            for bnc_id in sorted(identifiers):
                bnc[bnc_id].append(entry)
    def cross_dataset(entries):
        return len({entry['dataset_source'] for entry in entries}) > 1
    for mapping in (sentences, bnc):
        for entries in mapping.values():
            entries.sort(key=lambda entry: entry['parent_record_id'])
    sentence_overlaps = [{'source_sentence': text, 'records': entries} for text, entries in sorted(sentences.items())
                         if cross_dataset(entries)]
    bnc_overlaps = [{'bnc_document_id': key[0], 'bnc_sentence_no': key[1], 'records': entries}
                    for key, entries in sorted(bnc.items()) if cross_dataset(entries)]
    pairs = []
    for left, right in combinations(sorted(counts), 2):
        def shared(mapping):
            return sum({left, right} <= {e['dataset_source'] for e in entries} for entries in mapping.values())
        pairs.append({'left': left, 'right': right, 'exact_source_sentences': shared(sentences),
                      'bnc_identifiers': shared(bnc)})
    merged.sort(key=lambda row: row['parent_record_id'])
    return merged, {'total': len(merged), 'per_source_counts': dict(sorted(counts.items())),
                    'records_with_bnc_identifier': dict(sorted(available_bnc.items())), 'overlap_pairs': pairs,
                    'sentence_overlaps': sentence_overlaps, 'bnc_identifier_overlaps': bnc_overlaps,
                    'deduplication': 'none; distinct parent IDs retained',
                    'description': 'Contributions contain Jev-validated original or generated references; human review remains pending.'}


def merge_files(inputs: list[tuple[str, Path]], output: Path) -> dict:
    report_path = output.with_suffix('.report.json')
    if output.resolve() == report_path.resolve():
        raise ValueError('merged output must differ from report path')
    if any(path.resolve() in {output.resolve(), report_path.resolve()} for _, path in inputs):
        raise ValueError('merge outputs must not overwrite contribution inputs')
    rows, report = merge_contributions([(name, read_jsonl(path)) for name, path in inputs])
    report['inputs'] = [{'dataset_source': name, 'path': str(path), 'sha256': source_file_sha256(path)}
                        for name, path in inputs]
    write_jsonl(output, rows)
    write_json(report_path, report)
    return report
