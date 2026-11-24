"""Validate and align the completed paired release for downstream analysis."""

import csv

from parapv.dataset.dataset_export import CSV_FIELDS, DATASET_FILES, FINAL_CSV_FIELDS, FINAL_DATASET_FILES, LEGACY_ARCHIVE_FILES, STATS_FILE
from parapv.dataset.prepare import DATASETS, source_id
from parapv.pipeline.prompts import MODES
from parapv.tools.io import events, file_hash, read_json
from parapv.tools.jev import corpus

FINAL_REFERENCES = {'basic': 'basic', 'pv-span': 'pv_span'}
REFERENCES = {'basic': 'basic_rephrase', 'pv-span': 'pv_rephrase'}


def valid_record_ids(ids):
    return (isinstance(ids, list) and bool(ids)
            and all(isinstance(record, str) and record.strip() for record in ids)
            and ids == sorted(set(ids)))


def load_release(work):
    root = work / 'exports'
    manifest = root / 'comparison-report.json'
    manifest_hash = file_hash(manifest)
    release_report = read_json(manifest)
    release = release_report['final_dataset']
    files = release.get('output_sha256') or {}
    archive_files = FINAL_DATASET_FILES if FINAL_DATASET_FILES[2] in files else LEGACY_ARCHIVE_FILES
    if STATS_FILE in files:
        archive_files = (*archive_files, STATS_FILE)
    final = files.keys() == set(archive_files)
    dataset_files = archive_files if final else DATASET_FILES
    if files.keys() != set(dataset_files):
        raise ValueError('ParaPV export is incomplete or has an unexpected file list')
    names = (*dataset_files, 'prompt-comparison.jsonl')
    hashes = {'comparison-report.json': manifest_hash, **{name: file_hash(root / name) for name in names}}
    fields = FINAL_CSV_FIELDS if final else CSV_FIELDS
    references = FINAL_REFERENCES if final else REFERENCES
    count = release.get('rows')
    if (release.get('status') != 'complete' or type(count) is not int or count <= 0
            or release.get('selected_sources') != count
            or release.get('missing_references') != dict.fromkeys(MODES, 0)
            or release.get('missing_annotations') != 0
            or release.get('output_sha256') != {name: hashes[name] for name in dataset_files}):
        raise ValueError('ParaPV export is incomplete or differs from its recorded hashes')

    # Older releases predate the separate comparison hash.
    comparison_hash = hashes['prompt-comparison.jsonl']
    if release_report.get('prompt_comparison_sha256', comparison_hash) != comparison_hash:
        raise ValueError('prompt comparison differs from its recorded hash')

    comparison = {}
    source_ids = set()
    for row in events(root / 'prompt-comparison.jsonl'):
        source, sid = row['source_sentence'], row['source_id']
        datasets = row['datasets']
        if (not isinstance(source, str) or not source.strip() or source in comparison
                or sid != source_id(source) or sid in source_ids
                or not isinstance(datasets, list) or not datasets
                or any(d not in DATASETS for d in datasets) or len(set(datasets)) != len(datasets)
                or not valid_record_ids(row.get('record_ids'))
                or set(row['references']) != set(MODES)):
            raise ValueError('invalid or duplicate comparison row')
        comparison[source] = row
        source_ids.add(sid)
    if len(comparison) != count:
        raise ValueError('comparison row count differs from the complete ParaPV export')

    metadata = {}
    for row in events(root / dataset_files[1]):
        number = row.get('id')
        if type(number) is not int or number in metadata or not 1 <= number <= count:
            raise ValueError('invalid or duplicate ParaPV metadata ID')
        if final:
            annotation = row['jev_annotation']
            meaning = annotation['meaning_retainment']
            row = {**row, 'jev_annotation': {
                'verb_construction': annotation['source_construction'],
                'meaning_retainment': {'basic_probabilities': meaning['basic'],
                                       'pv_probabilities': meaning['pv_span']},
            }}
        metadata[number] = row
    if len(metadata) != count:
        raise ValueError('ParaPV metadata row count differs from the complete export')

    rows = []
    ordered_ids = sorted(source_ids)
    with (root / 'parapv.csv').open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames != list(fields):
            raise ValueError('unexpected ParaPV CSV header')
        for number, row in enumerate(reader, 1):
            if (set(row) != set(fields) or row['id'] != str(number)
                    or any(not value or not value.strip() for value in row.values())):
                raise ValueError(f'malformed ParaPV CSV row {number}')
            aligned = comparison.pop(row['source'], None)
            if aligned is None or aligned['target_pv'] != row['target_pv']:
                raise ValueError(f'ParaPV source or target mismatch at row {number}')
            if (number > count or aligned['source_id'] != ordered_ids[number - 1]
                    or ('id' in aligned and (type(aligned['id']) is not int or aligned['id'] != number))
                    or aligned['record_ids'] != metadata[number].get('record_ids')):
                raise ValueError(f'ParaPV dataset ID or original record mismatch at row {number}')
            for mode in MODES:
                if aligned['references'][mode]['selected_reference_sentence'] != row[references[mode]]:
                    raise ValueError(f'ParaPV {mode} reference mismatch at row {number}')
            rows.append({**aligned, 'id': number, 'metadata': metadata[number]})
    if comparison or len(rows) != count:
        raise ValueError('ParaPV export has incomplete rows')
    if any(file_hash(root / name) != sha for name, sha in hashes.items()):
        raise ValueError('ParaPV inputs changed during validation')
    return rows, hashes


def load_export(work):
    """Return the historical Jev pair payload without changing its digest."""
    rows, hashes = load_release(work)
    return [
        {'id': row['id'], 'source_id': row['source_id'], 'corpus': corpus(row),
         'prompt_mode': mode, 'source_sentence': row['source_sentence'],
         'reference_sentence': row['references'][mode]['selected_reference_sentence']}
        for row in rows for mode in MODES
    ], hashes
