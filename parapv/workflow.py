"""Configuration-bound, append-only primary, recovery, and annotation stages."""
from __future__ import annotations

import os
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from .annotation import DEFAULT_ANNOTATION_MODE, annotation_payload, annotation_spec, particle_targets, validate_mode
from .clients import (JEV_ENDPOINT, JEV_MODEL,
                      annotation_state, generate_candidate, make_judge, paraphrase_payload,
                      validate_annotation, validate_judgment)
from .io import append, bind, digest, events, file_hash, lock, read_json, write_bytes, write_json
from .costs import cost_report
from .generation import generate_rendered
from .prepare import accepted, load_prepared, pilot_ids
from .prompt_layout import compatible_configuration
from .prompts import MODES, STYLES, generation_input, prompt_text
from .reporting import annotation_markdown, annotation_summary
from .rubric import judgment_spec
from .selection import generation_cohort, selection_policy

STAGES = ('primary', 'recovery', 'annotation')


class RecoveryNotReady(ValueError):
    """One variant's primary pool still has unresolved work."""


def stage_directory(work, stage, prompt_mode='basic', *, annotation_mode=DEFAULT_ANNOTATION_MODE):
    if stage not in STAGES or prompt_mode not in MODES:
        raise ValueError('invalid stage or prompt mode')
    root = Path(work)
    if stage == 'annotation':
        return root / 'annotation' / validate_mode(annotation_mode)
    if stage != 'annotation' and prompt_mode == 'pv-span':
        root = root / 'variants/pv-span'
    return root / stage


def eligible_sources(sources, prompt_mode):
    return [s for s in sources if prompt_mode == 'pv-span' or not s['imported_reference']]


def configuration(work, stage, *, jev_model=JEV_MODEL, jev_endpoint=JEV_ENDPOINT, prompt_mode='basic',
                  annotation_mode=DEFAULT_ANNOTATION_MODE, generation_selection=None, prompt_style='normal'):
    if stage not in STAGES:
        raise ValueError(f'unknown stage: {stage}')
    directory = Path(__file__).parent
    config = {
        'version': 2, 'stage': stage,
        'prepared_manifest_sha256': file_hash(Path(work) / 'prepared/manifest.json'),
        'sources_sha256': file_hash(Path(work) / 'prepared/sources.jsonl'),
        'jev_model': jev_model, 'jev_endpoint': jev_endpoint,
        'implementation_sha256': {n: file_hash(directory / n) for n in
                                  ('clients.py', 'io.py', 'prepare.py', 'prompts.py', 'rubric.py', 'workflow.py')},
    }
    if stage == 'annotation':
        spec = annotation_spec(annotation_mode)
        config.update(version=4, annotation_mode=validate_mode(annotation_mode),
                      target_payload_version=4 if annotation_mode == 'particle' else 3,
                      input_rendering='named_placeholders',
                      rubric_sha256=digest(spec['rubric']), questions_sha256=digest(spec['questions']), **spec)
        config['implementation_sha256']['annotation.py'] = file_hash(directory / 'annotation.py')
    else:
        spec = judgment_spec()
        if generation_selection is None:
            _, generation_selection = generation_cohort(work, [])
        prompt = prompt_text(prompt_mode, prompt_style)
        config.update(version=5, input_rendering='named_placeholders', prompt_style=prompt_style,
                      model='gpt-6.1-terra' if stage == 'primary' else 'gpt-6.1-sol',
                      reasoning_effort='none' if stage == 'primary' else 'medium',
                      prompt_mode=prompt_mode, prompt=prompt, prompt_sha256=digest(prompt),
                      rubric_sha256=digest(spec['rubric']), **spec,
                      questions_sha256=digest(spec['questions']), max_completed_attempts=4,
                      acceptance='meaning_preserved.value and reference_usable.value', review_threshold=.70)
        config['implementation_sha256']['generation.py'] = file_hash(directory / 'generation.py')
        if generation_selection is not None:
            config['generation_selection'] = generation_selection
            config['implementation_sha256']['selection.py'] = file_hash(directory / 'selection.py')
    return compatible_configuration(stage_directory(work, stage, prompt_mode, annotation_mode=annotation_mode) / 'config.json', config)


def annotation_run_configuration(work, expected):
    """Retain the saved identity across compatible workflow/target helper edits.

    Request settings and schema versions must match exactly. Provider adapters,
    persistence code, and other bound implementations still require exact hashes.
    Saved per-source inputs are checked separately before resuming execution.
    """
    path = stage_directory(work, 'annotation', annotation_mode=expected['annotation_mode']) / 'config.json'
    if not path.exists():
        return expected, False
    saved = read_json(path)
    settings = lambda config: {key: value for key, value in config.items() if key != 'implementation_sha256'}
    previous, current = saved.get('implementation_sha256', {}), expected['implementation_sha256']
    changed = {name for name in previous.keys() | current.keys() if previous.get(name) != current.get(name)}
    # Generation prompt rendering is independent of annotation; its source hash
    # was historically bound here even though annotation never uses it.
    if settings(saved) != settings(expected) or changed - {'annotation.py', 'workflow.py', 'prompts.py'}:
        bind(path, expected, create=False)
    return saved, bool(changed)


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


def state(history, *, annotation=False):
    complete = [e for e in history if e['status'] == 'completed']
    if annotation:
        return (complete[0] if complete else None), 1, None
    for event in complete:
        if accepted(event['jev_judgment']):
            return event, event['attempt'], None
    attempt = len(complete) + 1
    pending = next((e for e in reversed(history)
                    if e['attempt'] == attempt and e['status'] in ('generated', 'judge_error')), None)
    return None, attempt, pending


def group_events(log):
    grouped = defaultdict(list)
    for event in log:
        grouped[event['source_id']].append(event)
    return grouped


def validate_events(log, eligible_ids, config):
    """Replay the state machine to reject conflicting, reordered, or mixed logs."""
    histories = defaultdict(list)
    signature = digest(config)
    annotation = config['stage'] == 'annotation'
    for event in log:
        sid = event.get('source_id')
        if (sid not in eligible_ids or event.get('configuration_sha256') != signature
                or event.get('stage') != config['stage']):
            raise ValueError('incompatible event source, stage, or configuration')
        done, attempt, pending = state(histories[sid], annotation=annotation)
        if done or attempt > 4 or type(event.get('attempt')) is not int or event['attempt'] != attempt:
            raise ValueError('event after terminal state or outside sequential attempt budget')
        status = event.get('status')
        allowed = {'judge_error', 'completed'} if annotation else {'generated', 'generation_error', 'judge_error', 'completed'}
        if status not in allowed:
            raise ValueError('unknown event status')
        if annotation:
            if (event.get('annotation_mode') != config['annotation_mode']
                    or digest(event.get('request_payload')) != event.get('request_payload_sha256')
                    or annotation_payload(event['request_payload'], config['annotation_mode']) != event['request_payload']):
                raise ValueError('annotation mode or request payload differs from bound configuration')
            if status == 'completed':
                result = validate_annotation(event.get('source_pv_annotation'))
                if result != event['source_pv_annotation']:
                    raise ValueError('inconsistent derived annotation label')
        else:
            if (event.get('model') != config['model'] or event.get('reasoning_effort') != config['reasoning_effort']
                    or event.get('prompt_mode') != config['prompt_mode']
                    or event.get('prompt_style') != config['prompt_style']):
                raise ValueError('event generation settings do not match configuration')
            if (not isinstance(event.get('generation_input'), str)
                    or digest(event['generation_input']) != event.get('generation_input_sha256')):
                raise ValueError('missing or inconsistent rendered generation input')
            if status in ('generated', 'generation_error'):
                if pending is not None:
                    raise ValueError('cannot replace an unjudged saved candidate')
            else:
                if pending is None:
                    raise ValueError('judge event without a saved candidate')
                for field in ('candidate_reference_sentence', 'response_id', 'usage', 'judge_idempotency_key',
                              'generation_input', 'generation_input_sha256'):
                    if event.get(field) != pending.get(field):
                        raise ValueError('saved candidate or request metadata changed')
            if status != 'generation_error' and (not isinstance(event.get('candidate_reference_sentence'), str)
                                                 or not event['candidate_reference_sentence'].strip()):
                raise ValueError('missing saved candidate')
            if status == 'completed':
                validate_judgment(event.get('jev_judgment'))
                if event.get('accepted') is not accepted(event['jev_judgment']):
                    raise ValueError('inconsistent acceptance')
        histories[sid].append(event)


def read_stage(work, stage, config, eligible_ids, *, recover=False, prompt_mode='basic'):
    directory = stage_directory(work, stage, prompt_mode,
                                annotation_mode=config.get('annotation_mode', DEFAULT_ANNOTATION_MODE))
    manifest, log_path = directory / 'config.json', directory / 'attempts.jsonl'
    if not manifest.exists() and log_path.exists():
        raise ValueError('event log exists without a configuration')
    bind(manifest, config, create=False)
    log = events(log_path, recover=recover)
    validate_events(log, eligible_ids, config)
    return log


def log_hash(work, stage, prompt_mode='basic', *, annotation_mode=DEFAULT_ANNOTATION_MODE):
    path = stage_directory(work, stage, prompt_mode, annotation_mode=annotation_mode) / 'attempts.jsonl'
    return file_hash(path) if path.exists() else None


def summary(sources, log, stage):
    grouped, counts = group_events(log), Counter()
    for source in sources:
        result, attempt, _ = state(grouped[source['source_id']], annotation=stage == 'annotation')
        status = ('annotated' if stage == 'annotation' else 'accepted') if result else (
            'exhausted' if attempt > 4 else 'pending')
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


def primary_results(work, sources, *, recover=False, prompt_mode='basic', prompt_style=None):
    sources, selection = generation_cohort(work, sources)
    config_path = stage_directory(work, 'primary', prompt_mode) / 'config.json'
    saved = read_json(config_path) if config_path.exists() else {}
    prompt_style = saved.get('prompt_style', 'normal') if prompt_style is None else prompt_style
    config = configuration(work, 'primary', jev_model=saved.get('jev_model', JEV_MODEL),
                           jev_endpoint=saved.get('jev_endpoint', JEV_ENDPOINT), prompt_mode=prompt_mode,
                           generation_selection=selection, prompt_style=prompt_style)
    pending = eligible_sources(sources, prompt_mode)
    log = read_stage(work, 'primary', config, {s['source_id'] for s in pending}, recover=recover, prompt_mode=prompt_mode)
    return config, log, summary(pending, log, 'primary')


def recovery_queue(work, sources, *, create=False, prompt_mode='basic', prompt_style=None):
    """Freeze ONLY after the entire primary pool is terminal, with no pending errors."""
    sources, _ = generation_cohort(work, sources)
    primary_config, primary_log, report = primary_results(work, sources, prompt_mode=prompt_mode, prompt_style=prompt_style)
    if report['pending']:
        raise RecoveryNotReady(f'{prompt_mode} recovery requires the complete primary pool to resolve; {report["pending"]} pending '
                         f'({report["unresolved_errors"]} service errors)')
    grouped = group_events(primary_log)
    exhausted = [s for s in eligible_sources(sources, prompt_mode)
                 if state(grouped[s['source_id']])[0] is None]
    expected = {'version': 2, 'prompt_mode': prompt_mode, 'prompt_style': primary_config['prompt_style'],
                'prepared_manifest_sha256': file_hash(Path(work) / 'prepared/manifest.json'),
                'primary_configuration_sha256': digest(primary_config),
                'primary_attempts_sha256': log_hash(work, 'primary', prompt_mode),
                'source_ids': sorted(s['source_id'] for s in exhausted),
                'pilot_source_ids': pilot_ids(exhausted)}
    path = stage_directory(work, 'recovery', prompt_mode) / 'queue.json'
    bind(path, expected, create=create)
    return expected


def verify_frozen_primary(work, prompt_mode='basic'):
    queue = stage_directory(work, 'recovery', prompt_mode) / 'queue.json'
    if queue.exists() and read_json(queue)['primary_attempts_sha256'] != log_hash(work, 'primary', prompt_mode):
        raise ValueError('primary attempt log changed after recovery queue was frozen')


def execute(work, stage, *, scope='pilot', run=False, generator=generate_candidate,
            judge_factory=make_judge, jev_model=JEV_MODEL, jev_endpoint=None, on_progress=None,
            prompt_mode='basic', annotation_mode=DEFAULT_ANNOTATION_MODE, limit=None, prompt_style=None):
    validate_mode(annotation_mode)
    if prompt_style is not None and prompt_style not in STYLES:
        raise ValueError(f'unknown prompt style: {prompt_style}')
    if stage == 'annotation' and prompt_style not in (None, 'normal'):
        raise ValueError('generation prompt style does not apply to annotation')
    if limit is not None and (stage != 'annotation' or type(limit) is not int or limit < 1):
        raise ValueError('limit must be a positive integer and is only supported for annotation')
    if prompt_mode not in (*MODES, 'both') or (stage == 'annotation' and prompt_mode != 'basic'):
        raise ValueError('annotation is shared; generation/recovery prompt mode must be basic, pv-span, or both')
    kwargs = dict(scope=scope, run=run, generator=generator, judge_factory=judge_factory,
                  jev_model=jev_model, jev_endpoint=jev_endpoint, on_progress=on_progress,
                  annotation_mode=annotation_mode, limit=limit, prompt_style=prompt_style)
    if prompt_mode != 'both':
        return _execute_one(work, stage, prompt_mode=prompt_mode, **kwargs)
    shared_pilot = read_json(Path(work) / 'prepared/pilot-annotation.json')['source_ids'] if stage == 'primary' else None
    variants = {}
    for mode in MODES:
        try:
            variants[mode] = _execute_one(work, stage, prompt_mode=mode, shared_pilot=shared_pilot, **kwargs)
        except RecoveryNotReady as exc:
            variants[mode] = {'blocked': True, 'error': str(exc)}
    return {'prompt_mode': 'both', 'stage': stage, 'preview': not run, 'variants': variants,
            'network_calls': 0 if not run else None,
            'blocked_variants': [m for m, r in variants.items() if r.get('blocked')],
            'unresolved_errors': sum(r.get('unresolved_errors', 0) for r in variants.values())}


def _execute_one(work, stage, *, scope, run, generator, judge_factory, jev_model,
                 jev_endpoint, on_progress, prompt_mode, annotation_mode, limit, prompt_style, shared_pilot=None):
    if scope not in ('pilot', 'all'):
        raise ValueError('scope must be pilot or all')
    work = Path(work)
    if prompt_style is None:
        path = stage_directory(work, 'primary', prompt_mode) / 'config.json'
        prompt_style = (read_json(path).get('prompt_style', 'normal')
                        if stage == 'recovery' and path.exists() else 'normal')
    endpoint = jev_endpoint or os.environ.get('JEV_API_URL', JEV_ENDPOINT)
    # Shared preparation lock permits generation and independent annotation together.
    with ExitStack() as stack:
        if run:
            stack.enter_context(lock(work, shared=True))
            policy = selection_policy(work) if stage != 'annotation' else None
            if policy and policy['enabled']:
                stack.enter_context(lock(stage_directory(work, 'annotation', annotation_mode=policy['annotation_mode']),
                                         shared=True))
            # Recovery holds the primary lock for queue creation and execution.
            if stage == 'recovery':
                stack.enter_context(lock(stage_directory(work, 'primary', prompt_mode)))
            stack.enter_context(lock(stage_directory(work, stage, prompt_mode, annotation_mode=annotation_mode)))
        all_sources = sources = load_prepared(work)
        selection = None
        if stage != 'annotation':
            sources, selection = generation_cohort(work, sources)
            verify_frozen_primary(work, prompt_mode)
        config = configuration(work, stage, jev_model=jev_model, jev_endpoint=endpoint, prompt_mode=prompt_mode,
                               annotation_mode=annotation_mode, generation_selection=selection, prompt_style=prompt_style)
        implementation = config['implementation_sha256']
        implementation_changed = False
        if stage == 'annotation':
            config, implementation_changed = annotation_run_configuration(work, config)
        if stage == 'primary':
            eligible = eligible_sources(sources, prompt_mode)
            pilots = shared_pilot if shared_pilot is not None else read_json(
                work / ('prepared/pilot-primary.json' if prompt_mode == 'basic' else 'prepared/pilot-annotation.json'))['source_ids']
        elif stage == 'annotation':
            eligible = sources
            pilots = read_json(work / 'prepared/pilot-annotation.json')['source_ids']
        else:
            if run:
                primary_results(work, sources, recover=True, prompt_mode=prompt_mode, prompt_style=prompt_style)
            queue = recovery_queue(work, sources, create=run, prompt_mode=prompt_mode, prompt_style=prompt_style)
            config['queue_sha256'] = digest(queue)
            config = compatible_configuration(stage_directory(work, stage, prompt_mode) / 'config.json', config)
            queue_ids = set(queue['source_ids'])
            eligible = [s for s in sources if s['source_id'] in queue_ids]
            pilots = queue['pilot_source_ids']
        ids = {s['source_id'] for s in eligible}
        directory = stage_directory(work, stage, prompt_mode, annotation_mode=annotation_mode)
        log_path = directory / 'attempts.jsonl'
        log = read_stage(work, stage, config, ids, recover=run, prompt_mode=prompt_mode)
        if stage == 'annotation':
            verify_annotation_inputs(sources, log, config)
        pilot_set = set(pilots)
        selected = eligible if scope == 'all' else [s for s in eligible if s['source_id'] in pilot_set]
        if limit is not None:
            selected = selected[:limit]
        framing = ({'annotation_mode': annotation_mode} if stage == 'annotation' else
                   {'generation_selection': selection} if selection is not None else {})
        if stage != 'annotation':
            framing['prompt_style'] = prompt_style
        if stage == 'annotation':
            completed_ids = {event['source_id'] for event in log if event['status'] == 'completed'}
            framing['selected_pending_count'] = sum(source['source_id'] not in completed_ids for source in selected)
            framing['resumed_with_implementation_change'] = implementation_changed
            framing['current_implementation_sha256'] = implementation
        if stage == 'annotation' and annotation_mode == 'particle':
            # Resolve all selected targets before any charge; retain mapping diagnostics locally.
            targets = {s['source_id']: particle_targets(s) for s in selected}
            framing['target_mapping'] = {
                'head_methods': dict(Counter(target['head']['mapping_method'] for target in targets.values())),
                'word_methods': dict(Counter(target['word']['mapping_method'] for target in targets.values())),
                'ambiguous_sources': [sid for sid, target in targets.items() if target['ambiguous']],
            }
        if not run:
            return {**summary(eligible, log, stage), **framing, 'preview': True, 'network_calls': 0,
                    'prompt_mode': 'shared' if stage == 'annotation' else prompt_mode,
                    'selected_count': len(selected), 'configuration': config,
                    **({'sample_inputs': [{'source_id': s['source_id'],
                                           'request_payload': annotation_payload(s, annotation_mode),
                                           'rendered_state': annotation_state(s, annotation_mode, rubric=config['rubric'])}
                                          for s in selected[:3]]} if stage == 'annotation' else {
                        'sample_inputs': [{'source_id': s['source_id'],
                                           'rendered_input': generation_input(
                                               s['source_sentence'], prompt_mode,
                                               target_pv=s['target_pv'], target_pv_lemma=s['target_pv_lemma'],
                                               template=config['prompt'])} for s in selected[:3]]}),
                    'costs': cost_report(work, all_sources, [log], endpoint=endpoint, annotation_mode=annotation_mode,
                                         generation_sources=sources if stage != 'annotation' else None)}
        bind(directory / 'config.json', config)
        events(directory / 'scopes.jsonl', recover=True)
        append(directory / 'scopes.jsonl', {'scope': scope, 'source_ids': [s['source_id'] for s in selected],
                                          'limit': limit,
                                          'implementation_sha256': implementation,
                                          'pilot_basis': 'shared_full_pool' if shared_pilot is not None else 'variant',
                                          'created_unix': time.time(), 'configuration_sha256': digest(config)})
        histories, judge = group_events(log), None

        def save(event):
            append(log_path, event)
            log.append(event)
            histories[event['source_id']].append(event)

        for index, source in enumerate(selected):
            while True:
                result, attempt, pending = state(histories[source['source_id']], annotation=stage == 'annotation')
                if result or attempt > 4:
                    break
                # Fail missing credentials/configuration before any generation charge.
                if judge is None:
                    judge = judge_factory(config)
                    if judge.model != config['jev_model'] or judge.endpoint != config['jev_endpoint']:
                        raise ValueError('judge adapter differs from bound configuration')
                common = {'source_id': source['source_id'], 'stage': stage, 'attempt': attempt,
                          'configuration_sha256': digest(config), 'created_unix': time.time(),
                          'jev_model': config['jev_model'], 'jev_endpoint': config['jev_endpoint']}
                if stage == 'annotation':
                    payload = annotation_payload(source, annotation_mode)
                    key = 'parapv-annotation-' + digest([config, payload])
                    common.update(judge_idempotency_key=key, request_payload_sha256=digest(payload),
                                  rubric_sha256=config['rubric_sha256'], annotation_mode=annotation_mode,
                                  request_payload=payload, implementation_sha256=implementation)
                    if annotation_mode == 'particle':
                        common['target_mapping'] = targets[source['source_id']]
                    try:
                        annotation = validate_annotation(judge.annotate(payload, idempotency_key=key))
                    except Exception as exc:
                        save({**common, 'status': 'judge_error', 'error': str(exc)[:1000]})
                        break
                    save({**common, 'status': 'completed', 'source_pv_annotation': annotation})
                    break
                rendered = generation_input(source['source_sentence'], prompt_mode,
                                            target_pv=source['target_pv'], target_pv_lemma=source['target_pv_lemma'],
                                            template=config['prompt'])
                common.update(model=config['model'], reasoning_effort=config['reasoning_effort'],
                              prompt_mode=prompt_mode, prompt_style=prompt_style,
                              generation_input=rendered, generation_input_sha256=digest(rendered))
                if pending:
                    generated = {**pending, **common}
                    generated.pop('error', None)
                else:
                    try:
                        target_args = {} if prompt_mode == 'basic' else {
                            'prompt_mode': prompt_mode, 'target_pv': source['target_pv'],
                            'target_pv_lemma': source['target_pv_lemma']}
                        if generator is generate_candidate:
                            candidate, response_id, usage = generate_rendered(config['model'], rendered,
                                                                              config['reasoning_effort'])
                        else:
                            if prompt_style != 'normal':
                                target_args['prompt_style'] = prompt_style
                            candidate, response_id, usage = generator(config['model'], source['source_sentence'],
                                                                      config['reasoning_effort'], **target_args)
                        if not isinstance(candidate, str) or not candidate.strip():
                            raise ValueError('generator returned an empty reference')
                    except Exception as exc:
                        save({**common, 'status': 'generation_error', 'error': str(exc)[:1000]})
                        break
                    key = 'parapv-reference-' + digest([config, source['source_id'], attempt, candidate, digest(rendered)])
                    generated = {**common, 'status': 'generated', 'candidate_reference_sentence': candidate,
                                 'response_id': response_id, 'usage': usage, 'judge_idempotency_key': key}
                    save(generated)
                payload = {**paraphrase_payload(source), 'reference_sentence': generated['candidate_reference_sentence']}
                try:
                    judgment = validate_judgment(judge.judge(payload, idempotency_key=generated['judge_idempotency_key']))
                except Exception as exc:
                    save({**generated, 'status': 'judge_error', 'error': str(exc)[:1000]})
                    break
                save({**generated, 'status': 'completed', 'jev_judgment': judgment,
                      'accepted': accepted(judgment), 'validated_unix': time.time()})
            if on_progress and (index % 25 == 0 or index + 1 == len(selected)):
                on_progress({'stage': stage, 'processed': index + 1, 'selected': len(selected)})
        report = {**summary(eligible, log, stage), **framing, 'selected_count': len(selected), 'preview': False}
        if stage == 'annotation':
            report['selected_pending_count'] = sum(state(histories[source['source_id']], annotation=True)[0] is None
                                                   for source in selected)
        report['prompt_mode'] = 'shared' if stage == 'annotation' else prompt_mode
        report['costs'] = cost_report(work, all_sources, [log], endpoint=endpoint, save=True,
                                     annotation_mode=annotation_mode,
                                     generation_sources=sources if stage != 'annotation' else None)
        write_json(directory / 'costs.json', report['costs'])
        if stage == 'annotation':
            distribution = report['source_pv_distribution']
            distribution['annotation_mode'] = annotation_mode
            write_json(directory / 'distribution.json', distribution)
            write_bytes(directory / 'distribution.md', annotation_markdown(distribution).encode())
        write_json(directory / 'summary.json', report)
        return report
