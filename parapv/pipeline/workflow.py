"""Configuration-bound, append-only source annotation."""
from __future__ import annotations

import os
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from parapv.pipeline.annotation import DEFAULT_ANNOTATION_MODE, annotation_payload, annotation_spec, particle_targets, validate_mode
from parapv.pipeline.clients import (JEV_ENDPOINT, JEV_MODEL,
                      annotation_state, make_judge,
                      validate_annotation)
from parapv.tools.io import append, bind, digest, events, file_hash, lock, read_json, write_bytes, write_json
from parapv.tools.costs import cost_report
from parapv.dataset.prepare import load_prepared

from parapv.tools.reporting import annotation_markdown, annotation_summary

def stage_directory(work, stage, *, annotation_mode=DEFAULT_ANNOTATION_MODE):
    if stage != 'annotation':
        raise ValueError(f'unknown stage: {stage}')
    return Path(work) / 'annotation' / validate_mode(annotation_mode)


def configuration(work, stage, *, jev_model=JEV_MODEL, jev_endpoint=JEV_ENDPOINT,
                  annotation_mode=DEFAULT_ANNOTATION_MODE):
    if stage != 'annotation':
        raise ValueError(f'unknown stage: {stage}')
    config = {
        'version': 4, 'stage': stage,
        'prepared_manifest_sha256': file_hash(Path(work) / 'prepared/manifest.json'),
        'sources_sha256': file_hash(Path(work) / 'prepared/sources.jsonl'),
        'jev_model': jev_model, 'jev_endpoint': jev_endpoint,
    }
    spec = annotation_spec(annotation_mode)
    config.update(annotation_mode=validate_mode(annotation_mode),
                  target_payload_version=4 if annotation_mode == 'particle' else 3,
                  input_rendering='named_placeholders',
                  rubric_sha256=digest(spec['rubric']), questions_sha256=digest(spec['questions']), **spec)
    return config


def verify_annotation_inputs(sources, log, config):
    """Check the current payload and rendered state against every saved request."""
    lookup = {source['source_id']: source for source in sources}
    mode = config['annotation_mode']
    for event in log:
        payload = annotation_payload(lookup[event['source_id']], mode)
        saved_payload = event['request_payload']
        if (payload != saved_payload or
                annotation_state(payload, mode, rubric=config['rubric']) != config['rubric'].format_map(saved_payload)):
            raise ValueError(f'saved annotation input changed for {event["source_id"]}; use a new work directory')


def group_events(log):
    grouped = defaultdict(list)
    for event in log:
        grouped[event['source_id']].append(event)
    return grouped


def validate_events(log, eligible_ids, config):
    """Replay the state machine to reject conflicting, reordered, or mixed logs."""
    histories = defaultdict(list)
    signature = digest(config)
    for event in log:
        sid = event.get('source_id')
        if (sid not in eligible_ids or event.get('configuration_sha256') != signature
                or event.get('stage') != config['stage']):
            raise ValueError('incompatible event source, stage, or configuration')
        done = any(e['status'] == 'completed' for e in histories[sid])
        if done or type(event.get('attempt')) is not int or event['attempt'] != 1:
            raise ValueError('event after terminal state or outside sequential attempt budget')
        status = event.get('status')
        allowed = {'judge_error', 'completed'}
        if status not in allowed:
            raise ValueError('unknown event status')
        if (event.get('annotation_mode') != config['annotation_mode']
                or digest(event.get('request_payload')) != event.get('request_payload_sha256')
                or annotation_payload(event['request_payload'], config['annotation_mode']) != event['request_payload']):
            raise ValueError('annotation mode or request payload differs from bound configuration')
        if status == 'completed':
            result = validate_annotation(event.get('source_pv_annotation'))
            if result != event['source_pv_annotation']:
                raise ValueError('inconsistent derived annotation label')
        histories[sid].append(event)


def read_stage(work, stage, config, eligible_ids, *, recover=False):
    directory = stage_directory(work, stage,
                                annotation_mode=config.get('annotation_mode', DEFAULT_ANNOTATION_MODE))
    manifest, log_path = directory / 'config.json', directory / 'attempts.jsonl'
    if not manifest.exists() and log_path.exists():
        raise ValueError('event log exists without a configuration')
    bind(manifest, config, create=False)
    log = events(log_path, recover=recover)
    validate_events(log, eligible_ids, config)
    return log


def summary(sources, log, stage):
    grouped, counts = group_events(log), Counter()
    for source in sources:
        status = 'annotated' if any(e['status'] == 'completed' for e in grouped[source['source_id']]) else 'pending'
        counts[status] += 1
        history = grouped[source['source_id']]
        if status == 'pending' and history and history[-1]['status'].endswith('_error'):
            counts['unresolved_errors'] += 1
    report = {'stage': stage, 'total': len(sources), **{k: counts[k] for k in
            ('accepted', 'annotated', 'exhausted', 'pending', 'unresolved_errors')},
            'completed_attempts': sum(e['status'] == 'completed' for e in log),
            'error_events': dict(Counter(e['status'] for e in log if e['status'].endswith('_error')))}
    if stage == 'annotation':
        report['source_pv_distribution'] = annotation_summary(sources, log)
    return report


def execute(work, stage, *, scope='pilot', run=False, judge_factory=make_judge,
            jev_model=JEV_MODEL, jev_endpoint=None, on_progress=None,
            prompt_mode='basic', annotation_mode=DEFAULT_ANNOTATION_MODE, limit=None):
    if stage != 'annotation' or prompt_mode != 'basic':
        raise ValueError('only shared source annotation is supported')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('limit must be a positive integer')
    validate_mode(annotation_mode)
    if scope not in ('pilot', 'all'):
        raise ValueError('scope must be pilot or all')
    work = Path(work)
    endpoint = jev_endpoint or os.environ.get('JEV_API_URL', JEV_ENDPOINT)
    directory = stage_directory(work, stage, annotation_mode=annotation_mode)
    with ExitStack() as stack:
        if run:
            stack.enter_context(lock(work, shared=True))
            stack.enter_context(lock(directory))
        sources = load_prepared(work)
        config = configuration(work, stage, jev_model=jev_model, jev_endpoint=endpoint,
                                 annotation_mode=annotation_mode)
        ids = {s['source_id'] for s in sources}
        log_path = directory / 'attempts.jsonl'
        log = read_stage(work, stage, config, ids, recover=run)
        verify_annotation_inputs(sources, log, config)
        pilot_set = set(read_json(work / 'prepared/pilot-annotation.json')['source_ids'])
        selected = sources if scope == 'all' else [s for s in sources if s['source_id'] in pilot_set]
        if limit is not None:
            selected = selected[:limit]
        completed_ids = {e['source_id'] for e in log if e['status'] == 'completed'}
        framing = {'annotation_mode': annotation_mode, 'prompt_mode': 'shared', 'selected_count': len(selected)}
        if annotation_mode == 'particle':
            # Resolve all selected targets before any charge; retain mapping diagnostics locally.
            targets = {s['source_id']: particle_targets(s) for s in selected}
            framing['target_mapping'] = {
                'head_methods': dict(Counter(target['head']['mapping_method'] for target in targets.values())),
                'word_methods': dict(Counter(target['word']['mapping_method'] for target in targets.values())),
                'ambiguous_sources': [sid for sid, target in targets.items() if target['ambiguous']],
            }
        if not run:
            return {**summary(sources, log, stage), **framing, 'preview': True, 'network_calls': 0,
                    'selected_pending_count': sum(s['source_id'] not in completed_ids for s in selected),
                    'configuration': config,
                    'sample_inputs': [{'source_id': s['source_id'],
                                       'request_payload': annotation_payload(s, annotation_mode),
                                       'rendered_state': annotation_state(s, annotation_mode, rubric=config['rubric'])}
                                      for s in selected[:3]],
                    'costs': cost_report(work, sources, [log], endpoint=endpoint, annotation_mode=annotation_mode)}
        bind(directory / 'config.json', config)
        events(directory / 'scopes.jsonl', recover=True)
        append(directory / 'scopes.jsonl', {'scope': scope, 'source_ids': [s['source_id'] for s in selected],
                                          'limit': limit,
                                          'pilot_basis': 'variant', 'created_unix': time.time(),
                                          'configuration_sha256': digest(config)})
        judge = None

        def save(event):
            append(log_path, event)
            log.append(event)

        for index, source in enumerate(selected):
            if source['source_id'] not in completed_ids:
                if judge is None:
                    judge = judge_factory(config)
                    if judge.model != config['jev_model'] or judge.endpoint != config['jev_endpoint']:
                        raise ValueError('judge adapter differs from bound configuration')
                common = {'source_id': source['source_id'], 'stage': stage, 'attempt': 1,
                          'configuration_sha256': digest(config), 'created_unix': time.time(),
                          'jev_model': config['jev_model'], 'jev_endpoint': config['jev_endpoint']}
                payload = annotation_payload(source, annotation_mode)
                key = 'parapv-annotation-' + digest([config, payload])
                common.update(judge_idempotency_key=key, request_payload_sha256=digest(payload),
                              rubric_sha256=config['rubric_sha256'], annotation_mode=annotation_mode,
                              request_payload=payload)
                if annotation_mode == 'particle':
                    common['target_mapping'] = targets[source['source_id']]
                try:
                    annotation = validate_annotation(judge.annotate(payload, idempotency_key=key))
                except Exception as exc:
                    save({**common, 'status': 'judge_error', 'error': str(exc)[:1000]})
                else:
                    save({**common, 'status': 'completed', 'source_pv_annotation': annotation})
                    completed_ids.add(source['source_id'])
            if on_progress and (index % 25 == 0 or index + 1 == len(selected)):
                on_progress({'stage': stage, 'processed': index + 1, 'selected': len(selected)})
        report = {**summary(sources, log, stage), **framing, 'preview': False,
                  'selected_pending_count': sum(s['source_id'] not in completed_ids for s in selected)}
        report['costs'] = cost_report(work, sources, [log], endpoint=endpoint, save=True,
                                     annotation_mode=annotation_mode)
        write_json(directory / 'costs.json', report['costs'])
        distribution = report['source_pv_distribution']
        distribution['annotation_mode'] = annotation_mode
        write_json(directory / 'distribution.json', distribution)
        write_bytes(directory / 'distribution.md', annotation_markdown(distribution).encode())
        write_json(directory / 'summary.json', report)
        return report
