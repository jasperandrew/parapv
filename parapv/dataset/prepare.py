"""Snapshot prepared inputs, and deduplicate exact sources."""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict, deque
from pathlib import Path

from parapv.tools.io import bind, digest, events, file_hash, lock, read_json, write_bytes, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261116
DATASETS = ('paws', 'magpie', 'tu_roth_2012', 'paraamr', 'parasci')
EXPECTED_SOURCES = dict(zip(DATASETS, (3610, 1110, 878, 7517, 2608)))
EXPECTED_RECORDS = dict(zip(DATASETS, (3665, 1114, 878, 7524, 4903)))


def source_id(sentence):
    return 'parapv:' + hashlib.sha256(sentence.encode('utf-8')).hexdigest()


def default_pools(root=ROOT):
    directory = Path(root) / 'parapv/data/prepared'
    return {dataset: directory / f'{dataset}.jsonl' for dataset in DATASETS}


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
        return result or {'all': 'all'}
    annotation = provenance.get('annotation', {})
    return {annotation.get('src_set', dataset): annotation.get('src_split', 'all')}


def build_sources(pools):
    """Import every supplied source; construction labels are assigned later by Jev."""
    grouped = {}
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
            })
            if (source['target_pv'], source['target_pv_lemma']) != (row['target_pv'], row['target_pv_lemma']):
                raise ValueError(f'target conflict for {sid}: existing={source["contributions"]!r}, incoming={row!r}')
            contribution = {'dataset': dataset, 'record_id': rid,
                            'released_strata': released_strata(dataset, row), 'record': row}
            source['contributions'].append(contribution)
    sources = sorted(grouped.values(), key=lambda r: r['source_id'])
    for source in sources:
        source['contributions'].sort(key=lambda c: (c['dataset'], c['record_id']))
        source['datasets'] = sorted({c['dataset'] for c in source['contributions']})
        source['record_ids'] = sorted({c['record_id'] for c in source['contributions']})
    return sources


def pilot_ids(sources, *, size=100):
    """Seeded hash ordering and round-robin over each available released stratum."""
    chosen, selected = [], set()
    for dataset in sorted({d for s in sources for d in s['datasets']}):
        strata = defaultdict(dict)
        for source in sources:
            if dataset not in source['datasets']:
                continue
            for contribution in source['contributions']:
                if contribution['dataset'] == dataset:
                    for subset, split in contribution['released_strata'].items():
                        if dataset == 'tu_roth_2012' and subset == 'lexcomp':
                            continue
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


def audit(sources):
    by_dataset = {}
    for dataset in sorted({d for s in sources for d in s['datasets']}):
        pool = [s for s in sources if dataset in s['datasets']]
        by_dataset[dataset] = {
            'original_records': sum(c['dataset'] == dataset for s in pool for c in s['contributions']),
            'unique_sources': len(pool),
        }
    return {'original_records': sum(len(s['contributions']) for s in sources),
            'unique_sources': len(sources),
            'excluded_records': [], 'by_dataset': by_dataset}


def prepare(work, *, pools=None, verify_counts=True):
    using_defaults = pools is None
    pools = default_pools() if using_defaults else pools
    work = Path(work)
    inputs = {f'pool-{dataset}.jsonl': Path(path) for dataset, path in pools.items()}
    config = {'version': 3, 'seed': SEED, 'verify_approved_counts': verify_counts,
              'source_exclusion_policy': 'none',
              'inputs': {name: {'path': str(p.resolve()), 'sha256': file_hash(p)}
                         for name, p in sorted(inputs.items())}}
    with lock(work):
        prepared = work / 'prepared'
        config_path = prepared / 'config.json'
        if using_defaults and config_path.exists():
            legacy_inputs = {}
            for name, entry in config['inputs'].items():
                path = Path(entry['path'])
                old_path = path.parent.with_name('pools') / path.name
                legacy_inputs[name] = {**entry, 'path': str(old_path)}
            legacy_config = {**config, 'inputs': legacy_inputs}
            if read_json(config_path) == legacy_config:
                config = legacy_config
        bind(config_path, config)
        if (prepared / 'manifest.json').exists():
            load_prepared(work)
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
            sources = build_sources({d: events(snap / f'pool-{d}.jsonl') for d in pools})
            report = audit(sources)
            if verify_counts:
                for d, expected in EXPECTED_SOURCES.items():
                    actual = report['by_dataset'].get(d, {})
                    if actual.get('unique_sources') != expected:
                        raise ValueError(f'approved count mismatch for {d}: {actual}, expected {expected}')
                    if actual['original_records'] != EXPECTED_RECORDS[d]:
                        raise ValueError(f'original record count mismatch for {d}: {actual}')
                if len(sources) != 15723 or report['original_records'] != sum(EXPECTED_RECORDS.values()):
                    raise ValueError(f'approved global counts differ: {report}')
        except ValueError as exc:
            write_json(prepared / 'diagnostics.json', {'error': str(exc)})
            raise
        write_jsonl(prepared / 'sources.jsonl', sources)
        write_json(prepared / 'audit.json', report)
        write_json(prepared / 'pilot-annotation.json', {'seed': SEED, 'source_ids': pilot_ids(sources)})
        protected = ['sources.jsonl', 'audit.json', 'config.json', 'pilot-annotation.json']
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
