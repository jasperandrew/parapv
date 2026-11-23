"""Configurable generation cohort derived from completed source annotations."""
from collections import Counter
from functools import lru_cache
import math
from pathlib import Path

from parapv.pipeline.annotation import DEFAULT_ANNOTATION_MODE, validate_mode
from parapv.tools.io import digest, events, file_hash, read_json
from parapv.dataset.prepare import load_prepared

DEFAULT_POLICY = {'version': 1, 'enabled': True, 'annotation_mode': DEFAULT_ANNOTATION_MODE,
                  'pv_only': True, 'min_confidence': .70}


def selection_policy(work):
    path = Path(work) / 'generation-selection.json'
    if not path.exists():
        return None
    saved = read_json(path)
    if not isinstance(saved, dict) or set(saved) - set(DEFAULT_POLICY):
        raise ValueError(f'invalid generation selection settings: {path}')
    policy = {**DEFAULT_POLICY, **saved}
    if (type(policy['version']) is not int or policy['version'] != 1
            or type(policy['enabled']) is not bool or type(policy['pv_only']) is not bool):
        raise ValueError(f'invalid generation selection settings: {path}')
    validate_mode(policy['annotation_mode'])
    threshold = policy['min_confidence']
    if threshold is not None and (type(threshold) not in (int, float)
                                  or not math.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError('min_confidence must be null or a number from 0 to 1')
    return policy


@lru_cache(maxsize=4)
def _annotation_snapshot(work, mode, config_hash, log_hash, source_hash, manifest_hash):
    # Imported lazily to keep the executor/selection dependency acyclic at import time.
    from parapv.pipeline.workflow import validate_events, verify_annotation_inputs
    work = Path(work)
    directory = work / 'annotation' / mode
    config = read_json(directory / 'config.json')
    if (config.get('stage') != 'annotation' or config.get('annotation_mode') != mode
            or config.get('sources_sha256') != source_hash
            or config.get('prepared_manifest_sha256') != manifest_hash
            or digest(config.get('rubric')) != config.get('rubric_sha256')
            or digest(config.get('questions')) != config.get('questions_sha256')):
        raise ValueError('generation selection annotation/source binding is inconsistent')
    sources = load_prepared(work)
    log = events(directory / 'attempts.jsonl')
    validate_events(log, {s['source_id'] for s in sources}, config)
    verify_annotation_inputs(sources, log, config)
    completed = {event['source_id']: event['source_pv_annotation'] for event in log if event['status'] == 'completed'}
    missing = len(sources) - len(completed)
    if missing:
        raise ValueError(f'generation selection requires completed {mode} annotation; {missing} sources missing')
    if (file_hash(directory / 'config.json') != config_hash
            or file_hash(directory / 'attempts.jsonl') != log_hash):
        raise ValueError('annotation changed while loading generation selection')
    return sources, completed


def generation_cohort(work, sources):
    """Return the retained input rows plus an auditable, configuration-bound rule."""
    policy = selection_policy(work)
    if policy is None or not policy['enabled']:
        return sources, None
    work = Path(work)
    directory = work / 'annotation' / policy['annotation_mode']
    if not (directory / 'config.json').exists() or not (directory / 'attempts.jsonl').exists():
        raise ValueError(f'generation selection requires saved {policy["annotation_mode"]} annotations')
    config_hash = file_hash(directory / 'config.json')
    log_hash = file_hash(directory / 'attempts.jsonl')
    all_sources, labels = _annotation_snapshot(str(work.resolve()), policy['annotation_mode'], config_hash, log_hash,
                                               file_hash(work / 'prepared/sources.jsonl'),
                                               file_hash(work / 'prepared/manifest.json'))
    eligible, excluded = set(), Counter()
    excluded_records = Counter()
    by_dataset = {}
    for source in all_sources:
        annotation = labels[source['source_id']]
        confidence = annotation.get('confidence')
        if confidence is not None and (type(confidence) not in (int, float)
                                        or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            raise ValueError(f'invalid saved annotation confidence for {source["source_id"]}')
        reason = ('non_pv_label' if policy['pv_only'] and annotation['class'] != 'verb_particle'
                  else 'missing_confidence' if policy['min_confidence'] is not None and confidence is None
                  else 'below_confidence' if policy['min_confidence'] is not None and confidence < policy['min_confidence']
                  else None)
        for dataset in source['datasets']:
            counts = by_dataset.setdefault(dataset, {'prepared_sources': 0, 'retained_sources': 0, 'excluded_sources': 0})
            counts['prepared_sources'] += 1
            counts['excluded_sources' if reason else 'retained_sources'] += 1
        if reason:
            excluded[reason] += 1
            excluded_records[reason] += len(source['contributions'])
        else:
            eligible.add(source['source_id'])
    retained = [s for s in sources if s['source_id'] in eligible]
    metadata = {'policy': policy, 'policy_file': str((work / 'generation-selection.json').resolve()),
                'policy_sha256': digest(policy), 'annotation_config_sha256': config_hash,
                'annotation_attempts_sha256': log_hash,
                'eligible_source_ids_sha256': digest(sorted(eligible)),
                'prepared_sources': len(all_sources), 'retained_sources': len(eligible),
                'excluded_sources': sum(excluded.values()),
                'retained_records': sum(len(s['contributions']) for s in all_sources if s['source_id'] in eligible),
                'excluded_records': sum(excluded_records.values()),
                'excluded_by_reason': dict(excluded), 'by_dataset': by_dataset}
    return retained, metadata


def excluded_sources(sources, retained, metadata):
    if metadata is None:
        return []
    policy = metadata['policy']
    keep = {s['source_id'] for s in retained}
    _, labels = _annotation_snapshot(
        str(Path(metadata['policy_file']).parent), policy['annotation_mode'],
        metadata['annotation_config_sha256'], metadata['annotation_attempts_sha256'],
        file_hash(Path(metadata['policy_file']).parent / 'prepared/sources.jsonl'),
        file_hash(Path(metadata['policy_file']).parent / 'prepared/manifest.json'))
    return [{**{k: s[k] for k in ('source_id', 'source_sentence', 'target_pv', 'target_pv_lemma', 'datasets', 'record_ids')},
             'annotation_class': labels[s['source_id']]['class'],
             'annotation_confidence': labels[s['source_id']].get('confidence'),
             'selection_reason': 'non_pv_label' if policy['pv_only'] and labels[s['source_id']]['class'] != 'verb_particle'
                                 else 'missing_confidence' if labels[s['source_id']].get('confidence') is None
                                 else 'below_confidence'} for s in sources if s['source_id'] not in keep]
