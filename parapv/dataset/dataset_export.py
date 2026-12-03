"""Compact, aligned ParaPV files derived only from validated current-run selections."""
import csv
import io
import json
import re

from pathlib import Path

from parapv.tools.io import file_hash, read_json, write_bytes, write_json, write_jsonl
from parapv.pipeline.prompts import MODES

CSV_FIELDS = ('id', 'target_pv', 'source', 'basic_rephrase', 'pv_rephrase')
DATASET_FILES = ('parapv.csv', 'parapv-metadata.jsonl', 'parapv-factsheet.md')
FINAL_CSV_FIELDS = ('id', 'target_pv', 'source', 'basic', 'pv_span')
LEGACY_ARCHIVE_FILES = ('parapv.csv', 'parapv-details.jsonl', 'parapv-factsheet.md')
FINAL_DATASET_FILES = ('parapv.csv', 'parapv-details.jsonl', 'parapv-description.md')
LAYOUT = Path(__file__).resolve().parents[1] / 'dataset-layout.txt'
STATS_FILE = 'parapv-stats.json'
FINAL_DIRECTORY = 'final'
CORPORA = {
    'paws': 'PAWS: saved PV-oriented source sentences from paraphrase pairs.',
    'magpie': 'MAGPIE: saved sources with a syntactic PV selected inside the annotated expression.',
    'tu_roth_2012': 'Tu & Roth (2012): positive PV instances with targets and lemmas supplied in the release.',
    'paraamr': 'ParaAMR: saved source-only, lowest-perplexity selections.',
    'parasci': 'ParaSCI: saved candidates oriented with the selected PV side as the source.',
}


def dataset_rows(sources, results, annotations):
    """Preflight the entire pair before any exports are replaced."""
    ordered = sorted(sources, key=lambda s: s['source_id'])
    ids = {s['source_id'] for s in ordered}
    if len(ids) != len(ordered):
        raise ValueError('duplicate dataset source ID')
    selected = {}
    for mode in MODES:
        rows = results[mode][0]
        selected[mode] = {r['source_id']: r for r in rows}
        if len(selected[mode]) != len(rows) or set(selected[mode]) - ids:
            raise ValueError(f'inconsistent {mode} dataset selections')
    summary = {'status': 'pending', 'selected_sources': len(ordered), 'rows': 0,
               'missing_references': {mode: len(ids - set(selected[mode])) for mode in MODES},
               'missing_annotations': sum(annotations[sid]['status'] != 'completed' for sid in ids)}
    if any(summary['missing_references'].values()) or summary['missing_annotations']:
        return summary, [], []
    data, metadata = [], []
    for number, source in enumerate(ordered, 1):
        sid = source['source_id']
        record_ids = sorted({c['record_id'] for c in source['contributions']})
        if source['record_ids'] != record_ids:
            raise ValueError(f'incomplete dataset record tracking: {sid}')
        for mode in MODES:
            if selected[mode][sid]['generation_stage'] != 'generation':
                raise ValueError(f'dataset requires current-run {mode} output: {sid}')
        data.append({'id': number, 'target_pv': source['target_pv'], 'source': source['source_sentence'],
                     'basic_rephrase': selected['basic'][sid]['selected_reference_sentence'],
                     'pv_rephrase': selected['pv-span'][sid]['selected_reference_sentence']})
        annotation = annotations[sid]
        metadata.append({'id': number, 'record_ids': record_ids,
                         'jev_annotation': {'verb_construction': {
                             'confidence': annotation.get('confidence'),
                             'probabilities': annotation.get('probabilities'),
                         }}})
    return {**summary, 'status': 'complete', 'rows': len(data)}, data, metadata


def dataset_statistics(sources, all_sources):
    corpora = {}
    for dataset in sorted({d for s in all_sources for d in s['datasets']}):
        retained = [s for s in sources if dataset in s['datasets']]
        corpora[dataset] = {
            'description': CORPORA.get(dataset, 'Supplied prepared source pool.'),
            'prepared_sources': sum(dataset in s['datasets'] for s in all_sources),
            'selected_sources': len(retained),
            'original_records': sum(c['dataset'] == dataset for s in retained for c in s['contributions']),
        }
    return {
        'prepared_sources': len(all_sources), 'selected_sources': len(sources),
        'original_records': sum(len(s['contributions']) for s in sources),
        'corpora': corpora,
    }


def fact_sheet(work, sources, statistics, selection, snapshots, annotation_runs, annotation_mode, reports, *, meaning=None, metrics=None, revised=False):
    """Use saved run specifications, including historical annotation wording."""
    if metrics is not None:
        schema = ['# ParaPV dataset description']
        for block in LAYOUT.read_text(encoding='utf-8').strip().split('\n\n'):
            name, fields = block.split('\n', 1)
            if not revised and name == 'parapv-id-map.csv':
                continue
            if not revised and name == 'parapv-details.jsonl':
                fields = '\n'.join(line for line in fields.splitlines()
                                   if not line.lstrip().startswith('target_pv_lemma '))
            schema.extend([f'## `{name}`', '```text\n' + fields + '\n```'])
        return ('\n\n'.join(schema) + '\n').encode('utf-8')
    generations = {mode: snapshots[mode][0] for mode in MODES}
    specifications = {
        'generation': generations,
        'source_annotation': {mode: config for mode, (_, config) in annotation_runs.items() if config},
        'metadata_annotation_mode': annotation_mode,
        'generation_selection': selection,
        'prepared_manifest': read_json(work / 'prepared/manifest.json'),
        'prepared_inputs': read_json(work / 'prepared/config.json')['inputs'],
    }
    if meaning is not None:
        specifications['meaning_retainment'] = meaning
    statistics = {
        **statistics,
        'unique_record_ids': len({rid for s in sources for rid in s['record_ids']}),
        'variants': {mode: {key: reports[mode][key] for key in (
            'references', 'remaining_failures')} for mode in MODES},
    }
    # Detailed row traces remain in the independent audit files.
    sections = [
        '# ParaPV fact sheet',
        'One row per exact selected source sentence. Integer IDs start at 1 in ascending existing source-ID order. '
        'IDs are specific to this cohort. Targets retain the recorded expression; no lemmatization is applied. '
        'Sentence text is preserved exactly; CSV uses standard quoting and UTF-8.',
        'parapv.csv contains id, target_pv, source, basic_rephrase, pv_rephrase. '
         'parapv-metadata.jsonl has matching IDs and ordering, all sorted original record_ids, and jev_annotation. '
         "jev_annotation.verb_construction.confidence is Jev’s native source-classification confidence. "
         'Probabilities are copied unchanged. Missing native values remain null.',
        'Each paraphrase is the corresponding mode’s selected generation. '
        'Source classification describes the source target.',
        ('jev_annotation.meaning_retainment contains basic_probabilities and pv_probabilities. '
         'Each contains the native full_meaning_preserved and core_message_preserved probabilities.'
         if meaning is not None else 'Meaning scores can be attached using a completed full meaning run.'),
        '## Aggregate statistics and corpus descriptions',
        '```json\n' + json.dumps(statistics, ensure_ascii=False, sort_keys=True, indent=2) + '\n```',
        '## Shared models, settings, exact prompts, and annotation definitions',
        'Specifications below come from the configurations bound to the saved runs. '
        'Corpus counts may overlap when an exact source has contributions from multiple corpora. '
        'Record IDs retain corpus prefixes; released splits remain provenance and do not create dataset splits.',
        '```json\n' + json.dumps(specifications, ensure_ascii=False, sort_keys=True, indent=2) + '\n```',
        '## Detailed audit exports',
        'references.jsonl and unresolved.jsonl and their pv-span/ counterparts retain full provenance, '
        'model and generation traces. prompt-comparison.jsonl aligns both modes with existing source IDs. '
        'source-annotations.jsonl and annotations/<mode>/ preserve source classifications; '
        'generation-excluded.jsonl records cohort exclusions. costs.json reports aggregate usage and estimates.',
    ]
    return ('\n\n'.join(sections) + '\n').encode('utf-8')


def single_line(value):
    if not isinstance(value, str) or ('\n' not in value and '\r' not in value):
        return value
    return re.sub(r'[ \t]*(?:\r\n|\r|\n)[ \t\r\n]*', ' ', value).strip()


def dataset_csv_bytes(data, fields, *, flatten=False):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    if flatten:
        data = ({key: single_line(value) for key, value in row.items()} for row in data)
    writer.writerows(data)
    return buffer.getvalue().encode('utf-8')


def write_dataset(root, summary, data, metadata, facts=None, *, metrics=None, stats=None):
    if summary['status'] != 'complete':
        # An incomplete generation or annotation pass withdraws a stale complete release.
        for name in {*DATASET_FILES, *FINAL_DATASET_FILES, STATS_FILE}:
            (root / name).unlink(missing_ok=True)
        return summary
    names = FINAL_DATASET_FILES if metrics is not None else DATASET_FILES
    fields = FINAL_CSV_FIELDS if metrics is not None else CSV_FIELDS
    final_bundle = metrics is not None and stats is not None
    if final_bundle:
        root = root / FINAL_DIRECTORY
    write_bytes(root / names[0], dataset_csv_bytes(data, fields, flatten=metrics is not None))
    write_jsonl(root / names[1], metadata)
    write_bytes(root / names[2], facts)
    if stats is not None:
        write_json(root / STATS_FILE, stats)
        names = (*names, STATS_FILE)
    else:
        (root / STATS_FILE).unlink(missing_ok=True)
    other = DATASET_FILES if metrics is not None else FINAL_DATASET_FILES
    for name in set(other) - set(names):
        (root / name).unlink(missing_ok=True)
    return {**summary, 'output_sha256': {name: file_hash(root / name) for name in names},
            **({'metrics': metrics, 'csv_text_format': 'single_line'} if metrics is not None else {}),
            **({'dataset_directory': FINAL_DIRECTORY} if final_bundle else {})}
