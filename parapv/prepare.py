"""Snapshot prepared inputs, deduplicate exact sources, and reuse GPT references."""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict, deque
from pathlib import Path

from .io import bind, digest, events, file_hash, lock, read_json, write_bytes, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261116
DATASETS = ('paws', 'magpie', 'tu_roth_2012', 'paraamr', 'parasci')
EXPECTED = {
    'paws': (3610, 1632, 1978), 'magpie': (1110, 1037, 73),
    'tu_roth_2012': (878, 837, 41), 'paraamr': (7517, 0, 7517),
    'parasci': (2608, 0, 2608),
}
EXPECTED_RECORDS = dict(zip(DATASETS, (3665, 1114, 878, 7524, 4903)))


def source_id(sentence):
    return 'parapv:' + hashlib.sha256(sentence.encode('utf-8')).hexdigest()


def accepted(judgment):
    return isinstance(judgment, dict) and all(
        judgment.get(k, {}).get('value') is True for k in ('meaning_preserved', 'reference_usable'))


def default_inputs(root=ROOT):
    out = Path(root) / 'tacl-repro/output'
    pools = {d: out / (f'{n}-prepared/sources.jsonl' if n else 'paws-all-pvs-prepared.jsonl')
             for d, n in zip(DATASETS, ('', 'magpie', 'tu-roth', 'paraamr', 'parasci'))}
    references = {d: out / f'{n}-final.jsonl' for d, n in
                  [('magpie', 'magpie'), ('tu_roth_2012', 'tu-roth')]}
    references['paws'] = out / 'paws-final-repaired.jsonl'
    return pools, references


def released_strata(dataset, row):
    provenance = row.get('provenance', {})
    if dataset == 'paws':
        parts = row['record_id'].split(':')
        return {parts[0]: parts[1]}
    if dataset == 'magpie':
        return provenance.get('released_splits', {})
    if dataset == 'tu_roth_2012':
        info = provenance.get('additional_information', {})
        result = {f'fold_{i}': split for i, split in enumerate(info.get('five_folds', []))}
        lexcomp = provenance.get('lexcomp', {}).get('file')
        if lexcomp:
            result['lexcomp'] = lexcomp
        return result or {'all': 'all'}
    annotation = provenance.get('annotation', {})
    return {annotation.get('src_set', dataset): annotation.get('src_split', 'all')}


def reference_rank(reference):
    confidence = reference['jev_judgment'].get('uncalibrated_confidence')
    score = float(confidence) if isinstance(confidence, (int, float)) else float('-inf')
    return (-score, reference['original_record_id'], reference['dataset'], reference['reference_sentence'])


def build_sources(pools, references):
    """Import every supplied source; construction labels are assigned later by Jev."""
    grouped, originals = {}, {}
    for dataset in sorted(pools):
        seen = set()
        for row in pools[dataset]:
            for field in ('record_id', 'source_sentence', 'target_pv', 'target_pv_lemma'):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f'{dataset}: missing field {field}')
            rid = row['record_id']
            if rid in seen:
                raise ValueError(f'duplicate input ID: {dataset}:{rid}')
            seen.add(rid)
            sentence = row['source_sentence']
            sid = source_id(sentence)
            source = grouped.setdefault(sid, {
                'source_id': sid, 'source_sentence': sentence, 'target_pv': row['target_pv'],
                'target_pv_lemma': row['target_pv_lemma'], 'contributions': [],
                'accepted_alternatives': [],
            })
            if (source['target_pv'], source['target_pv_lemma']) != (row['target_pv'], row['target_pv_lemma']):
                raise ValueError(f'target conflict for {sid}: existing={source["contributions"]!r}, incoming={row!r}')
            contribution = {'dataset': dataset, 'record_id': rid,
                            'released_strata': released_strata(dataset, row), 'record': row}
            source['contributions'].append(contribution)
            originals[dataset, rid] = source
    for dataset in sorted(references):
        for row in references[dataset]:
            rid = row['parent_record_id']
            # Original corpus references never enter the ranking, regardless of judgment.
            if row.get('final_source') == 'original':
                continue
            if not str(row.get('generation_model', '')).startswith('gpt-'):
                raise ValueError(f'non-GPT reference in finalized input: {dataset}:{rid}')
            source = originals.get((dataset, rid))
            if source is None or any(row.get(k) != source[k] for k in
                                     ('source_sentence', 'target_pv', 'target_pv_lemma')):
                raise ValueError(f'reference source/target mismatch: {dataset}:{rid}')
            if not accepted(row.get('jev_judgment')):
                raise ValueError(f'finalized GPT reference lacks successful judgments: {dataset}:{rid}')
            text = row.get('selected_reference_sentence')
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f'empty finalized reference: {dataset}:{rid}')
            source['accepted_alternatives'].append({
                'dataset': dataset, 'original_record_id': rid, 'reference_sentence': text,
                'origin': row['final_source'], 'model': row['generation_model'],
                'attempt': row.get('reference_generation_attempt') or row.get('repair_attempt'),
                'generation_config': row.get('generation_config'),
                'jev_judgment': row['jev_judgment'], 'original_final_row': row,
            })
    sources = sorted(grouped.values(), key=lambda r: r['source_id'])
    for source in sources:
        source['contributions'].sort(key=lambda c: (c['dataset'], c['record_id']))
        source['datasets'] = sorted({c['dataset'] for c in source['contributions']})
        source['record_ids'] = sorted({c['record_id'] for c in source['contributions']})
        source['accepted_alternatives'].sort(key=reference_rank)
        source['imported_reference'] = next(iter(source['accepted_alternatives']), None)
    return sources, []


def pilot_ids(sources, *, eligible=lambda s: True, size=100):
    """Seeded hash ordering and round-robin over each available released stratum."""
    chosen, selected = [], set()
    for dataset in sorted({d for s in sources for d in s['datasets']}):
        strata = defaultdict(dict)
        for source in sources:
            if dataset not in source['datasets'] or not eligible(source):
                continue
            for contribution in source['contributions']:
                if contribution['dataset'] == dataset:
                    for subset, split in contribution['released_strata'].items():
                        strata[subset, split][source['source_id']] = source
        queues = [deque(sorted(group, key=lambda sid: digest([SEED, dataset, key, sid])))
                  for key, group in sorted(strata.items())]
        dataset_selected = set()
        while queues and len(dataset_selected) < size:
            remaining = []
            for queue in queues:
                while queue and queue[0] in dataset_selected:
                    queue.popleft()
                if queue and len(dataset_selected) < size:
                    sid = queue.popleft()
                    dataset_selected.add(sid)
                    if sid not in selected:
                        selected.add(sid)
                        chosen.append(sid)
                if queue:
                    remaining.append(queue)
            queues = remaining
    return chosen


def audit(sources, excluded):
    by_dataset = {}
    for dataset in sorted({d for s in sources for d in s['datasets']}):
        pool = [s for s in sources if dataset in s['datasets']]
        imported = sum(s['imported_reference'] is not None for s in pool)
        by_dataset[dataset] = {
            'original_records': sum(c['dataset'] == dataset for s in pool for c in s['contributions']),
            'unique_sources': len(pool), 'imported_references': imported,
            'need_generation': len(pool) - imported,
        }
    return {'original_records': sum(len(s['contributions']) for s in sources),
            'unique_sources': len(sources),
            'imported_references': sum(s['imported_reference'] is not None for s in sources),
            'need_generation': sum(s['imported_reference'] is None for s in sources),
            'excluded_records': excluded, 'by_dataset': by_dataset}


def prepare(work, *, pools=None, references=None, verify_counts=True):
    defaults = default_inputs()
    pools = pools if pools is not None else defaults[0]
    references = references if references is not None else defaults[1]
    work = Path(work)
    inputs = {**{f'pool-{d}.jsonl': Path(p) for d, p in pools.items()},
              **{f'references-{d}.jsonl': Path(p) for d, p in references.items()}}
    config = {'version': 2, 'seed': SEED, 'verify_approved_counts': verify_counts,
              'source_exclusion_policy': 'none',
              'inputs': {name: {'path': str(p.resolve()), 'sha256': file_hash(p)}
                         for name, p in sorted(inputs.items())},
              'implementation_sha256': file_hash(Path(__file__))}
    with lock(work):
        prepared = work / 'prepared'
        bind(prepared / 'config.json', config)
        if (prepared / 'manifest.json').exists():
            sources = load_prepared(work)
            return read_json(prepared / 'audit.json')
        # Snapshots are byte-identical, and all subsequent reads use these local copies.
        for name, p in inputs.items():
            target = prepared / 'snapshots' / name
            data = p.read_bytes()
            if hashlib.sha256(data).hexdigest() != config['inputs'][name]['sha256']:
                raise ValueError(f'input changed while snapshotting: {p}')
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f'snapshot conflict: {target}')
            write_bytes(target, data)
        snap = prepared / 'snapshots'
        try:
            sources, excluded = build_sources(
                {d: events(snap / f'pool-{d}.jsonl') for d in pools},
                {d: events(snap / f'references-{d}.jsonl') for d in references})
            report = audit(sources, excluded)
            report['primary_pilot_count'] = len(pilot_ids(sources, eligible=lambda s: not s['imported_reference']))
            if verify_counts:
                for d, expected in EXPECTED.items():
                    actual = report['by_dataset'].get(d, {})
                    if tuple(actual.get(k) for k in ('unique_sources', 'imported_references', 'need_generation')) != expected:
                        raise ValueError(f'approved count mismatch for {d}: {actual}, expected {expected}')
                    if actual['original_records'] != EXPECTED_RECORDS[d]:
                        raise ValueError(f'original record count mismatch for {d}: {actual}')
                if excluded or len(sources) != 15723 or report['primary_pilot_count'] != 414:
                    raise ValueError(f'approved global counts differ: {report}')
        except ValueError as exc:
            write_json(prepared / 'diagnostics.json', {'error': str(exc)})
            raise
        write_jsonl(prepared / 'sources.jsonl', sources)
        write_json(prepared / 'audit.json', report)
        for stage, predicate in [('primary', lambda s: not s['imported_reference']), ('annotation', lambda s: True)]:
            write_json(prepared / f'pilot-{stage}.json', {'seed': SEED, 'source_ids': pilot_ids(sources, eligible=predicate)})
        protected = ['sources.jsonl', 'audit.json', 'config.json', 'pilot-primary.json', 'pilot-annotation.json']
        manifest = {'version': 1, 'files': {n: file_hash(prepared / n) for n in protected},
                    'snapshots': {n: file_hash(snap / n) for n in sorted(inputs)}}
        write_json(prepared / 'manifest.json', manifest)
        return report


def load_prepared(work):
    prepared = Path(work) / 'prepared'
    manifest = read_json(prepared / 'manifest.json')
    for name, sha in {**manifest['files'], **{f'snapshots/{n}': h for n, h in manifest['snapshots'].items()}}.items():
        if file_hash(prepared / name) != sha:
            raise ValueError(f'prepared data changed: {name}')
    sources = events(prepared / 'sources.jsonl')
    if len({s['source_id'] for s in sources}) != len(sources):
        raise ValueError('duplicate prepared source ID')
    return sources
