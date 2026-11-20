"""Generate once with GPT; optionally judge and repair in separate saved passes."""
from __future__ import annotations

import os
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from .clients import JEV_ENDPOINT, JEV_MODEL, make_judge, paraphrase_payload, validate_judgment
from .costs import cost_report
from .generation import generate_rendered
from .io import append, bind, digest, events, file_hash, lock, read_json, write_json
from .prepare import DATASETS, accepted, load_prepared
from .prompt_layout import compatible_configuration
from .prompts import MODES, STYLES, generation_input, prompt_text
from .rubric import format_judgment, judgment_spec
from .selection import generation_cohort, selection_policy
from .workflow import group_events, stage_directory, state, validate_events

STAGES = ('generation', 'judgment', 'repair')


def directory(work, stage, mode='basic'):
    if stage not in STAGES or mode not in MODES:
        raise ValueError('invalid batch stage or prompt mode')
    root = Path(work) if mode == 'basic' else Path(work) / 'variants/pv-span'
    return root / stage


def generation_configuration(work, mode, selection, style=None):
    path = directory(work, 'generation', mode) / 'config.json'
    saved = read_json(path) if path.exists() else {}
    style = style or saved.get('prompt_style', 'naturalistic')
    if style not in STYLES:
        raise ValueError(f'unknown prompt style: {style}')
    prompt = prompt_text(mode, style)
    config = {'version': 1, 'pipeline': 'generation-first', 'stage': 'generation',
            'prepared_manifest_sha256': file_hash(Path(work) / 'prepared/manifest.json'),
            'sources_sha256': file_hash(Path(work) / 'prepared/sources.jsonl'),
            'generation_selection': selection, 'prompt_mode': mode, 'prompt_style': style,
            'prompt': prompt, 'prompt_sha256': digest(prompt), 'input_rendering': 'named_placeholders',
            'model': 'gpt-6.1-terra', 'reasoning_effort': 'none',
            'implementation_sha256': {name: file_hash(Path(__file__).with_name(name)) for name in
                                      ('batch.py', 'generation.py', 'prompts.py', 'io.py', 'selection.py')}}
    return compatible_configuration(path, config)


def judgment_configuration(generation, *, model, endpoint):
    spec = judgment_spec()
    return {'version': 1, 'pipeline': 'generation-first', 'stage': 'judgment',
            'generation_configuration_sha256': digest(generation),
            'jev_model': model, 'jev_endpoint': endpoint, **spec,
            'rubric_sha256': digest(spec['rubric']), 'questions_sha256': digest(spec['questions']),
            'acceptance': 'meaning_preserved.value and reference_usable.value',
            'implementation_sha256': {name: file_hash(Path(__file__).with_name(name)) for name in
                                      ('batch.py', 'clients.py', 'rubric.py', 'io.py')}}


def repair_configuration(generation, judgment):
    return {**generation, **judgment, 'stage': 'repair',
            'judgment_configuration_sha256': digest(judgment),
            'model': 'gpt-6.1-sol', 'reasoning_effort': 'medium', 'max_completed_attempts': 4,
            'implementation_sha256': {**generation['implementation_sha256'], **judgment['implementation_sha256']}}


def read_log(work, stage, mode, config, sources, *, recover=False, generations=None, judgments=None):
    """Validate saved inputs and replay each source before any calls or exports."""
    root = directory(work, stage, mode)
    path = root / 'attempts.jsonl'
    if path.exists() and not (root / 'config.json').exists():
        raise ValueError(f'{stage} event log exists without a configuration')
    bind(root / 'config.json', config, create=False)
    log = events(path, recover=recover)
    lookup = {s['source_id']: s for s in sources}
    if stage == 'repair':
        validate_events(log, set(lookup), config)
    terminal, pending = set(), {}
    for event in log:
        sid = event.get('source_id')
        if (sid not in lookup or event.get('stage') != stage
                or event.get('configuration_sha256') != digest(config)):
            raise ValueError(f'incompatible {stage} event binding')
        source = lookup[sid]
        if stage != 'repair' and (sid in terminal or event.get('attempt') != 1):
            raise ValueError(f'{stage} event after terminal result or invalid attempt')
        if stage in ('generation', 'repair'):
            rendered = render(source, config)
            if any(event.get(key) != value for key, value in {
                    'generation_input': rendered, 'generation_input_sha256': digest(rendered),
                    'model': config['model'], 'reasoning_effort': config['reasoning_effort'],
                    'prompt_mode': mode, 'prompt_style': config['prompt_style']}.items()):
                raise ValueError('saved generation input or settings changed')
            if stage == 'generation':
                if event['status'] not in ('generated', 'generation_error'):
                    raise ValueError('invalid generation status')
                if event['status'] == 'generated':
                    if not isinstance(event.get('candidate_reference_sentence'), str) or not event['candidate_reference_sentence'].strip():
                        raise ValueError('missing saved generation')
                    terminal.add(sid)
        if stage == 'judgment':
            generated = generations.get(sid)
            if generated is None or any(event.get(key) != value for key, value in {
                    'generation_event_sha256': digest(generated),
                    'candidate_reference_sentence': generated['candidate_reference_sentence']}.items()):
                raise ValueError('judgment candidate changed')
            if event['status'] not in ('completed', 'judge_error'):
                raise ValueError('invalid judgment status')
            payload = {**paraphrase_payload(source), 'reference_sentence': generated['candidate_reference_sentence']}
            if (event.get('request_payload_sha256') != digest(payload)
                    or event.get('judge_idempotency_key') != judge_key(config, source, generated)):
                raise ValueError('judgment request metadata changed')
            if event['status'] == 'completed':
                validate_judgment(event.get('jev_judgment'))
                if event.get('accepted') is not accepted(event['jev_judgment']):
                    raise ValueError('inconsistent judgment acceptance')
                terminal.add(sid)
        if stage == 'repair':
            rejected = judgments.get(sid)
            if rejected is None or rejected['accepted'] or event.get('rejected_judgment_sha256') != digest(rejected):
                raise ValueError('repair lacks a matching rejected judgment')
            if event['status'] == 'generated':
                pending[sid] = event
            elif event['status'] in ('completed', 'judge_error'):
                if event.get('judge_idempotency_key') != judge_key(config, source, pending[sid]):
                    raise ValueError('repair judgment key changed')
        if stage != 'generation' and event['status'] in ('completed', 'judge_error'):
            payload = {**paraphrase_payload(source), 'reference_sentence': event['candidate_reference_sentence']}
            if (event.get('jev_model') != config['jev_model'] or event.get('jev_endpoint') != config['jev_endpoint']
                    or event.get('request_payload_sha256') != digest(payload)):
                raise ValueError('saved judgment settings or payload changed')
    return log


def render(source, config):
    return generation_input(source['source_sentence'], config['prompt_mode'],
                            target_pv=source['target_pv'], target_pv_lemma=source['target_pv_lemma'],
                            template=config['prompt'])


def judge_key(config, source, generated):
    # Only immutable generation identity enters the key, never retry timestamps/status.
    return 'parapv-batch-judge-' + digest([config, source['source_id'], generated['attempt'],
                                         generated['candidate_reference_sentence'], generated['response_id'],
                                         generated['generation_input_sha256']])


def generated_by_source(log):
    return {e['source_id']: e for e in log if e['status'] == 'generated'}


def completed_by_source(log):
    return {e['source_id']: e for e in log if e['status'] == 'completed'}


def report(sources, log, stage):
    histories = group_events(log)
    counts = Counter()
    for source in sources:
        history = histories[source['source_id']]
        if stage == 'generation':
            status = 'generated' if any(e['status'] == 'generated' for e in history) else 'pending'
        elif stage == 'judgment':
            done = next((e for e in history if e['status'] == 'completed'), None)
            status = ('accepted' if done['accepted'] else 'rejected') if done else 'pending'
        else:
            done, attempt, _ = state(history)
            status = 'accepted' if done else 'exhausted' if attempt > 4 else 'pending'
        counts[status] += 1
        if status == 'pending' and history and history[-1]['status'].endswith('_error'):
            counts['unresolved_errors'] += 1
    return {'stage': stage, 'total': len(sources), **{k: counts[k] for k in
            ('generated', 'accepted', 'rejected', 'exhausted', 'pending', 'unresolved_errors')},
            'error_events': dict(Counter(e['status'] for e in log if e['status'].endswith('_error')))}


def execute(work, stage, *, prompt_mode='both', prompt_style=None, scope='pilot', limit=None,
            run=False, generator=generate_rendered, judge_factory=make_judge,
            jev_model=JEV_MODEL, jev_endpoint=None, on_progress=None, datasets=None):
    if stage not in STAGES or prompt_mode not in (*MODES, 'both') or scope not in ('pilot', 'all'):
        raise ValueError('invalid stage, prompt mode, or scope')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('limit must be a positive integer')
    if datasets is not None and (stage == 'generation' or not datasets or set(datasets) - set(DATASETS)):
        raise ValueError('datasets must name prepared datasets and only applies to judging or repair')
    modes = MODES if prompt_mode == 'both' else (prompt_mode,)
    # Preflight both variants before any charge in either one.
    if run and prompt_mode == 'both':
        execute(work, stage, prompt_mode=prompt_mode, prompt_style=prompt_style, scope=scope,
                limit=limit, jev_model=jev_model, jev_endpoint=jev_endpoint, datasets=datasets)
    results = {mode: execute_one(work, stage, mode, prompt_style=prompt_style, scope=scope, limit=limit,
                               run=run, generator=generator, judge_factory=judge_factory,
                               jev_model=jev_model, jev_endpoint=jev_endpoint, on_progress=on_progress, datasets=datasets)
               for mode in modes}
    if prompt_mode != 'both':
        return results[prompt_mode]
    return {'stage': stage, 'prompt_mode': 'both', 'preview': not run, 'variants': results,
            'network_calls': 0 if not run else None,
            'unresolved_errors': sum(r['unresolved_errors'] for r in results.values())}


def execute_one(work, stage, mode, *, prompt_style, scope, limit, run, generator,
                judge_factory, jev_model, jev_endpoint, on_progress, datasets):
    work = Path(work)
    endpoint = jev_endpoint or os.environ.get('JEV_API_URL', JEV_ENDPOINT)
    with ExitStack() as stack:
        if run:
            stack.enter_context(lock(work, shared=True))
            policy = selection_policy(work)
            if policy and policy['enabled']:
                stack.enter_context(lock(stage_directory(work, 'annotation', annotation_mode=policy['annotation_mode']), shared=True))
            for name in STAGES[:STAGES.index(stage) + 1]:
                stack.enter_context(lock(directory(work, name, mode), shared=name != stage))
        all_sources = load_prepared(work)
        sources, selection = generation_cohort(work, all_sources)
        eligible = sources
        gen_config = generation_configuration(work, mode, selection, prompt_style)
        gen_log = read_log(work, 'generation', mode, gen_config, eligible, recover=run and stage == 'generation')
        generations = generated_by_source(gen_log)
        config, log, inputs = gen_config, gen_log, eligible
        judge_config, judge_log = None, []
        if stage != 'generation':
            if not (directory(work, 'generation', mode) / 'config.json').exists():
                raise ValueError(f'{mode}: run generate before {stage}')
            judge_config = judgment_configuration(gen_config, model=jev_model, endpoint=endpoint)
            judge_config = compatible_configuration(directory(work, 'judgment', mode) / 'config.json', judge_config)
            judged_sources = [s for s in eligible if s['source_id'] in generations]
            judge_log = read_log(work, 'judgment', mode, judge_config, judged_sources,
                                 recover=run and stage == 'judgment', generations=generations)
            config, log, inputs = judge_config, judge_log, judged_sources
        judgments = completed_by_source(judge_log)
        if stage == 'repair':
            if not (directory(work, 'judgment', mode) / 'config.json').exists():
                raise ValueError(f'{mode}: run judge before repair')
            inputs = [s for s in eligible if s['source_id'] in judgments and not judgments[s['source_id']]['accepted']]
            config = repair_configuration(gen_config, judge_config)
            config = compatible_configuration(directory(work, stage, mode) / 'config.json', config)
            log = read_log(work, stage, mode, config, inputs, recover=run, judgments=judgments)
        pilots = set(read_json(work / 'prepared/pilot-annotation.json')['source_ids'])
        selected = inputs if scope == 'all' else [s for s in inputs if s['source_id'] in pilots]
        if datasets is not None:
            selected = [s for s in selected if set(s['datasets']) & set(datasets)]
        if limit is not None:
            selected = selected[:limit]
        root = directory(work, stage, mode)
        framing = {'prompt_mode': mode, 'prompt_style': gen_config['prompt_style'],
                   'generation_selection': selection, 'selected_count': len(selected),
                   'datasets': list(datasets) if datasets is not None else None,
                   'eligible_generated_count': len(generations), 'judging_optional': True}
        if not run:
            samples = [{'source_id': s['source_id'], **(
                {'rendered_state': format_judgment(config['rubric'], {
                    **paraphrase_payload(s), 'reference_sentence': generations[s['source_id']]['candidate_reference_sentence']})}
                if stage == 'judgment' else {'rendered_input': render(s, config)})} for s in selected[:3]]
            return {**report(inputs, log, stage), **framing, 'preview': True, 'network_calls': 0,
                    'configuration': config, 'sample_inputs': samples}
        bind(root / 'config.json', config)
        events(root / 'scopes.jsonl', recover=True)
        append(root / 'scopes.jsonl', {'scope': scope, 'limit': limit, 'created_unix': time.time(),
                                      'datasets': list(datasets) if datasets is not None else None,
                                      'source_ids': [s['source_id'] for s in selected],
                                      'configuration_sha256': digest(config)})
        histories, judge = group_events(log), None

        def save(event):
            append(root / 'attempts.jsonl', event)
            log.append(event)
            histories[event['source_id']].append(event)

        for index, source in enumerate(selected):
            sid = source['source_id']
            while True:
                if stage == 'generation':
                    if sid in generations:
                        break
                    attempt, pending = 1, None
                elif stage == 'judgment':
                    if sid in judgments:
                        break
                    attempt, pending = 1, generations[sid]
                else:
                    done, attempt, pending = state(histories[sid])
                    if done or attempt > 4:
                        break
                if stage != 'generation' and judge is None:
                    judge = judge_factory(config)
                    if judge.model != config['jev_model'] or judge.endpoint != config['jev_endpoint']:
                        raise ValueError('judge adapter differs from bound configuration')
                common = {'stage': stage, 'source_id': sid, 'attempt': attempt,
                          'configuration_sha256': digest(config), 'created_unix': time.time()}
                if stage == 'repair':
                    common['rejected_judgment_sha256'] = digest(judgments[sid])
                if stage != 'judgment' and pending is None:
                    rendered = render(source, config)
                    common.update(model=config['model'], reasoning_effort=config['reasoning_effort'],
                                  prompt_mode=mode, prompt_style=config['prompt_style'], generation_input=rendered,
                                  generation_input_sha256=digest(rendered), generation_started_unix=time.time())
                    try:
                        candidate, response_id, usage = generator(config['model'], rendered, config['reasoning_effort'])
                        if not isinstance(candidate, str) or not candidate.strip():
                            raise ValueError('generator returned an empty reference')
                    except Exception as exc:
                        save({**common, 'status': 'generation_error', 'error': str(exc)[:1000],
                              'generation_finished_unix': time.time()})
                        break
                    pending = {**common, 'status': 'generated', 'candidate_reference_sentence': candidate,
                               'response_id': response_id, 'usage': usage, 'generation_finished_unix': time.time()}
                    if stage == 'repair':
                        pending['judge_idempotency_key'] = judge_key(config, source, pending)
                    save(pending)
                    if stage == 'generation':
                        generations[sid] = pending
                        break
                payload = {**paraphrase_payload(source), 'reference_sentence': pending['candidate_reference_sentence']}
                key = judge_key(config, source, pending)
                judging = {**(pending if stage == 'repair' else common), 'judge_idempotency_key': key,
                           'candidate_reference_sentence': pending['candidate_reference_sentence'],
                           'request_payload_sha256': digest(payload), 'judgment_started_unix': time.time(),
                           'jev_model': config['jev_model'], 'jev_endpoint': config['jev_endpoint']}
                judging.pop('error', None)
                if stage == 'judgment':
                    judging['generation_event_sha256'] = digest(pending)
                try:
                    decision = validate_judgment(judge.judge(payload, idempotency_key=key))
                except Exception as exc:
                    save({**judging, 'status': 'judge_error', 'error': str(exc)[:1000],
                          'judgment_finished_unix': time.time()})
                    break
                completed = {**judging, 'status': 'completed', 'jev_judgment': decision,
                             'accepted': accepted(decision), 'judgment_finished_unix': time.time()}
                save(completed)
                if stage == 'judgment':
                    judgments[sid] = completed
                    break
            if on_progress and (index % 25 == 0 or index + 1 == len(selected)):
                on_progress({'stage': stage, 'processed': index + 1, 'selected': len(selected)})
        logs = [gen_log] if stage == 'generation' else [gen_log, log] if stage == 'judgment' else [gen_log, judge_log, log]
        result = {**report(inputs, log, stage), **framing, 'preview': False,
                  'costs': cost_report(work, all_sources, logs, endpoint=endpoint, save=True,
                                       generation_sources=sources, include_imported=True)}
        write_json(root / 'summary.json', result)
        return result
