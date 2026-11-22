"""Generate one GPT paraphrase per source and prompt mode."""
from __future__ import annotations

import os
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from .clients import JEV_ENDPOINT
from .costs import cost_report
from .generation import generate_rendered
from .io import append, bind, digest, events, file_hash, lock, read_json, write_json
from .prepare import load_prepared
from .prompt_layout import compatible_configuration
from .prompts import MODES, STYLES, generation_input, prompt_text
from .selection import generation_cohort, selection_policy
from .workflow import group_events, stage_directory

STAGES = ('generation',)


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


def read_log(work, stage, mode, config, sources, *, recover=False):
    """Validate saved inputs and replay each source before any calls or exports."""
    root = directory(work, stage, mode)
    path = root / 'attempts.jsonl'
    if path.exists() and not (root / 'config.json').exists():
        raise ValueError(f'{stage} event log exists without a configuration')
    bind(root / 'config.json', config, create=False)
    log = events(path, recover=recover)
    lookup = {s['source_id']: s for s in sources}
    terminal = set()
    for event in log:
        sid = event.get('source_id')
        if (sid not in lookup or event.get('stage') != stage
                or event.get('configuration_sha256') != digest(config)):
            raise ValueError(f'incompatible {stage} event binding')
        source = lookup[sid]
        if sid in terminal or event.get('attempt') != 1:
            raise ValueError(f'{stage} event after terminal result or invalid attempt')
        rendered = render(source, config)
        if any(event.get(key) != value for key, value in {
                'generation_input': rendered, 'generation_input_sha256': digest(rendered),
                'model': config['model'], 'reasoning_effort': config['reasoning_effort'],
                'prompt_mode': mode, 'prompt_style': config['prompt_style']}.items()):
            raise ValueError('saved generation input or settings changed')
        if event['status'] not in ('generated', 'generation_error'):
            raise ValueError('invalid generation status')
        if event['status'] == 'generated':
            if not isinstance(event.get('candidate_reference_sentence'), str) or not event['candidate_reference_sentence'].strip():
                raise ValueError('missing saved generation')
            terminal.add(sid)
    return log


def render(source, config):
    return generation_input(source['source_sentence'], config['prompt_mode'],
                            target_pv=source['target_pv'], target_pv_lemma=source['target_pv_lemma'],
                            template=config['prompt'])


def generated_by_source(log):
    return {e['source_id']: e for e in log if e['status'] == 'generated'}


def report(sources, log, stage):
    histories = group_events(log)
    counts = Counter()
    for source in sources:
        history = histories[source['source_id']]
        status = 'generated' if any(e['status'] == 'generated' for e in history) else 'pending'
        counts[status] += 1
        if status == 'pending' and history and history[-1]['status'].endswith('_error'):
            counts['unresolved_errors'] += 1
    return {'stage': stage, 'total': len(sources), **{k: counts[k] for k in
            ('generated', 'pending', 'unresolved_errors')},
            'error_events': dict(Counter(e['status'] for e in log if e['status'].endswith('_error')))}


def execute(work, stage, *, prompt_mode='both', prompt_style=None, scope='pilot', limit=None,
            run=False, generator=generate_rendered,
            jev_endpoint=None, on_progress=None):
    if stage not in STAGES or prompt_mode not in (*MODES, 'both') or scope not in ('pilot', 'all'):
        raise ValueError('invalid stage, prompt mode, or scope')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('limit must be a positive integer')
    modes = MODES if prompt_mode == 'both' else (prompt_mode,)
    # Preflight both variants before any charge in either one.
    if run and prompt_mode == 'both':
        execute(work, stage, prompt_mode=prompt_mode, prompt_style=prompt_style, scope=scope,
                limit=limit, jev_endpoint=jev_endpoint)
    results = {mode: execute_one(work, stage, mode, prompt_style=prompt_style, scope=scope, limit=limit,
                               run=run, generator=generator,
                               jev_endpoint=jev_endpoint, on_progress=on_progress)
               for mode in modes}
    if prompt_mode != 'both':
        return results[prompt_mode]
    return {'stage': stage, 'prompt_mode': 'both', 'preview': not run, 'variants': results,
            'network_calls': 0 if not run else None,
            'unresolved_errors': sum(r['unresolved_errors'] for r in results.values())}


def execute_one(work, stage, mode, *, prompt_style, scope, limit, run, generator,
                jev_endpoint, on_progress):
    work = Path(work)
    endpoint = jev_endpoint or os.environ.get('JEV_API_URL', JEV_ENDPOINT)
    with ExitStack() as stack:
        if run:
            stack.enter_context(lock(work, shared=True))
            policy = selection_policy(work)
            if policy and policy['enabled']:
                stack.enter_context(lock(stage_directory(work, 'annotation', annotation_mode=policy['annotation_mode']), shared=True))
            stack.enter_context(lock(directory(work, stage, mode)))
        all_sources = load_prepared(work)
        sources, selection = generation_cohort(work, all_sources)
        config = generation_configuration(work, mode, selection, prompt_style)
        log = read_log(work, stage, mode, config, sources, recover=run)
        generations = generated_by_source(log)
        pilots = set(read_json(work / 'prepared/pilot-annotation.json')['source_ids'])
        selected = sources if scope == 'all' else [s for s in sources if s['source_id'] in pilots]
        if limit is not None:
            selected = selected[:limit]
        root = directory(work, stage, mode)
        framing = {'prompt_mode': mode, 'prompt_style': config['prompt_style'],
                   'generation_selection': selection, 'selected_count': len(selected),
                   'eligible_generated_count': len(generations)}
        if not run:
            samples = [{'source_id': s['source_id'], 'rendered_input': render(s, config)}
                       for s in selected[:3]]
            return {**report(sources, log, stage), **framing, 'preview': True, 'network_calls': 0,
                    'configuration': config, 'sample_inputs': samples}
        bind(root / 'config.json', config)
        events(root / 'scopes.jsonl', recover=True)
        append(root / 'scopes.jsonl', {'scope': scope, 'limit': limit, 'created_unix': time.time(),
                                                         'source_ids': [s['source_id'] for s in selected],
                                      'configuration_sha256': digest(config)})
        config_hash = digest(config)
        for index, source in enumerate(selected):
            sid = source['source_id']
            if sid not in generations:
                rendered = render(source, config)
                common = {'stage': stage, 'source_id': sid, 'attempt': 1,
                          'configuration_sha256': config_hash, 'created_unix': time.time(),
                          'model': config['model'], 'reasoning_effort': config['reasoning_effort'],
                          'prompt_mode': mode, 'prompt_style': config['prompt_style'],
                          'generation_input': rendered, 'generation_input_sha256': digest(rendered),
                          'generation_started_unix': time.time()}
                try:
                    candidate, response_id, usage = generator(config['model'], rendered, config['reasoning_effort'])
                    if not isinstance(candidate, str) or not candidate.strip():
                        raise ValueError('generator returned an empty reference')
                except Exception as exc:
                    event = {**common, 'status': 'generation_error', 'error': str(exc)[:1000]}
                else:
                    event = {**common, 'status': 'generated', 'candidate_reference_sentence': candidate,
                             'response_id': response_id, 'usage': usage}
                event['generation_finished_unix'] = time.time()
                append(root / 'attempts.jsonl', event)
                log.append(event)
            if on_progress and (index % 25 == 0 or index + 1 == len(selected)):
                on_progress({'stage': stage, 'processed': index + 1, 'selected': len(selected)})
        result = {**report(sources, log, stage), **framing, 'preview': False,
                  'costs': cost_report(work, all_sources, [log], endpoint=endpoint, save=True,
                                       generation_sources=sources)}
        write_json(root / 'summary.json', result)
        return result
