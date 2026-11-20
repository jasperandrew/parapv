"""Compact, aligned ParaPV files derived only from validated current-run selections."""
import csv
import io
import json

from .io import file_hash, read_json, write_bytes, write_jsonl
from .prompts import MODES

CSV_FIELDS = ('id', 'target_pv', 'source', 'basic_rephrase', 'pv_rephrase')
DATASET_FILES = ('parapv.csv', 'parapv-metadata.jsonl', 'parapv-factsheet.md')
CORPORA = {
    'paws': 'PAWS: saved PV-oriented source sentences from paraphrase pairs.',
    'magpie': 'MAGPIE: saved sources with a syntactic PV selected inside the annotated expression.',
    'tu_roth_2012': 'Tu & Roth (2012): supplied positive PV instances, cross-checked against lexcomp annotations.',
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
            if selected[mode][sid]['generation_stage'] not in ('generation', 'repair'):
                raise ValueError(f'dataset requires current-run {mode} output: {sid}')
        data.append({'id': number, 'target_pv': source['target_pv'], 'source': source['source_sentence'],
                     'basic_rephrase': selected['basic'][sid]['selected_reference_sentence'],
                     'pv_rephrase': selected['pv-span'][sid]['selected_reference_sentence']})
        annotation = annotations[sid]
        metadata.append({'id': number, 'record_ids': record_ids,
                         'jev_rating': {'confidence': annotation.get('confidence'),
                                        'probabilities': annotation.get('probabilities')}})
    return {**summary, 'status': 'complete', 'rows': len(data)}, data, metadata


def fact_sheet(work, sources, all_sources, selection, snapshots, annotation_runs, annotation_mode, reports):
    """Use saved run specifications, including historical annotation wording."""
    corpora = {}
    for dataset in sorted({d for s in all_sources for d in s['datasets']}):
        retained = [s for s in sources if dataset in s['datasets']]
        corpora[dataset] = {
            'description': CORPORA.get(dataset, 'Supplied prepared source pool.'),
            'prepared_sources': sum(dataset in s['datasets'] for s in all_sources),
            'selected_sources': len(retained),
            'original_records': sum(c['dataset'] == dataset for s in retained for c in s['contributions']),
        }
    generations = {mode: snapshots[mode][0] for mode in MODES}
    optional = {}
    for mode in MODES:
        root = work if mode == 'basic' else work / 'variants/pv-span'
        optional[mode] = {stage: read_json(root / stage / 'config.json') for stage in ('judgment', 'repair')
                          if (root / stage / 'config.json').exists()}
    specifications = {
        'generation': generations,
        'source_annotation': {mode: config for mode, (_, config) in annotation_runs.items() if config},
        'metadata_annotation_mode': annotation_mode,
        'generation_selection': selection,
        'optional_judgment_and_repair': optional,
        'prepared_manifest': read_json(work / 'prepared/manifest.json'),
        'prepared_inputs': read_json(work / 'prepared/config.json')['inputs'],
    }
    statistics = {
        'prepared_sources': len(all_sources), 'selected_sources': len(sources),
        'original_records': sum(len(s['contributions']) for s in sources),
        'unique_record_ids': len({rid for s in sources for rid in s['record_ids']}),
        'corpora': corpora,
        'variants': {mode: {key: reports[mode][key] for key in (
            'references', 'accepted', 'unjudged', 'judgment_errors', 'repaired_references', 'remaining_failures')}
                     for mode in MODES},
        'selected_generation_stages': {mode: {'repair': report['repaired_references'],
                                             'generation': report['references'] - report['repaired_references']}
                                       for mode, report in reports.items()},
    }
    # Detailed row traces remain in the independent audit files.
    sections = [
        '# ParaPV fact sheet',
        'One row per exact selected source sentence. Integer IDs start at 1 in ascending existing source-ID order. '
        'IDs are specific to this cohort. Targets retain the recorded expression; no lemmatization is applied. '
        'Sentence text is preserved exactly; CSV uses standard quoting and UTF-8.',
        'parapv.csv contains id, target_pv, source, basic_rephrase, pv_rephrase. '
        'parapv-metadata.jsonl has matching IDs and ordering, all sorted original record_ids, and jev_rating. '
        'jev_rating.confidence is Jev\'s native source-classification confidence; probabilities are copied unchanged. '
        'Missing native values remain null; confidence is never replaced by the selected-option probability.',
        'Each paraphrase is the corresponding mode\'s selected current-run generation or accepted optional repair. '
        'Historical imports are provenance only. Pair judgments are optional: an exported paraphrase may be unjudged. '
        'Source classification describes the source target, not paraphrase quality.',
        '## Aggregate statistics and corpus descriptions',
        '```json\n' + json.dumps(statistics, ensure_ascii=False, sort_keys=True, indent=2) + '\n```',
        '## Shared models, settings, exact prompts, and annotation definitions',
        'Specifications below come from the configurations bound to the saved runs. '
        'Corpus counts may overlap when an exact source has contributions from multiple corpora. '
        'Record IDs retain corpus prefixes; released splits remain provenance and do not create dataset splits.',
        '```json\n' + json.dumps(specifications, ensure_ascii=False, sort_keys=True, indent=2) + '\n```',
        '## Detailed audit exports',
        'references.jsonl, accepted.jsonl, unresolved.jsonl and their pv-span/ counterparts retain full provenance, '
        'model and generation/judgment traces. prompt-comparison.jsonl aligns both modes with existing source IDs. '
        'source-annotations.jsonl and annotations/<mode>/ preserve source classifications; '
        'generation-excluded.jsonl records cohort exclusions. costs.json reports aggregate usage and estimates.',
    ]
    return ('\n\n'.join(sections) + '\n').encode('utf-8')


def write_dataset(root, summary, data, metadata, facts=None):
    if summary['status'] != 'complete':
        # A later rejected judgment must not leave a stale complete release available.
        for name in DATASET_FILES:
            (root / name).unlink(missing_ok=True)
        return summary
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(data)
    write_bytes(root / DATASET_FILES[0], buffer.getvalue().encode('utf-8'))
    write_jsonl(root / DATASET_FILES[1], metadata)
    write_bytes(root / DATASET_FILES[2], facts)
    return {**summary, 'output_sha256': {name: file_hash(root / name) for name in DATASET_FILES}}
