"""Paired generation experiment: prompt wording, targeting, and demonstrations.

One candidate per source/cell; technical failures resume saved candidates.
No production imports, retries for quality, or automatic winner selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from pathlib import Path

from parapv.tools.progress import ProgressLogger
from parapv.pipeline import prompts
from parapv.pipeline.clients import (JEV_ENDPOINT, JEV_MODEL, judge_state, load_env, make_judge,
                      paraphrase_payload, validate_judgment)
from parapv.tools.costs import pricing_for, usage_costs
from parapv.tools.io import append, bind, digest, events, file_hash, lock, read_json, write_bytes, write_json
from parapv.tools.paths import OUTPUT, default_path_help
from parapv.dataset.prepare import ROOT, load_prepared, pilot_ids

from parapv.pipeline.rubric import PV_HANDLING_CLASSES, judgment_spec
from parapv.pipeline.selection import generation_cohort, selection_policy

STYLES = ('normal', 'naturalistic')
DEMO_PATHS = {
    'basic': ROOT / 'parapv/data/demos/target-unspecified-final-demos.csv',
    'pv-span': ROOT / 'parapv/data/demos/target-specified-final-demos.csv',
}


def accepted(judgment):
    return isinstance(judgment, dict) and all(
        judgment.get(k, {}).get('value') is True for k in ('meaning_preserved', 'reference_usable'))


def pilot_directory(work, name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', name):
        raise ValueError('pilot name must be a simple label of at most 80 characters')
    return Path(work) / 'generation-pilots' / name


def demo_pools(sources, paths):
    by_text = {s['source_sentence']: s for s in sources}
    pools, provenance = {}, {}
    for mode, path in paths.items():
        raw = Path(path).read_bytes()
        rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
        pool, seen = [], set()
        for row in rows:
            source = by_text.get(row['source_sentence'])
            if (source is None or row['target_pv'].casefold() != source['target_pv'].casefold()
                    or row.get('meaning_preserved') != '1' or not row['reference_sentence'].strip()):
                raise ValueError(f'invalid or unmapped reviewed demonstration: {row.get("record_id")}')
            sid = source['source_id']
            if sid in seen:
                raise ValueError(f'duplicate demonstration source: {sid}')
            seen.add(sid)
            pool.append({**row, 'source_id': sid, 'target_pv_lemma': source['target_pv_lemma']})
        pools[mode] = sorted(pool, key=lambda row: row['source_id'])
        provenance[mode] = {'path': str(Path(path).resolve()),
                            'sha256': hashlib.sha256(raw).hexdigest()}
    return pools, provenance


def sample_sources(sources, limit, excluded):
    """Balance datasets, with the existing sampler balancing released strata."""
    eligible = [s for s in sources if s['source_id'] not in excluded]
    datasets = sorted({d for s in eligible for d in s['datasets']})
    if not datasets or limit > len(eligible):
        raise ValueError('pilot size exceeds available sources after demonstration holdout')
    ids = pilot_ids(eligible, size=math.ceil(limit / len(datasets)))
    if len(ids) < limit:
        ids = pilot_ids(eligible, size=limit)
    lookup = {s['source_id']: s for s in eligible}
    queues = []
    for dataset in datasets:
        preferred = [lookup[sid] for sid in ids if dataset in lookup[sid]['datasets']]
        preferred_ids = {s['source_id'] for s in preferred}
        # Missing released-split metadata must not silently remove a dataset.
        fallback = sorted((s for s in eligible if dataset in s['datasets'] and s['source_id'] not in preferred_ids),
                          key=lambda s: digest(['pilot-fallback', dataset, s['source_id']]))
        queues.append(deque(preferred + fallback))
    chosen, seen = [], set()
    while len(chosen) < limit and any(queues):
        for queue in queues:
            while queue and queue[0]['source_id'] in seen:
                queue.popleft()
            if queue and len(chosen) < limit:
                source = queue.popleft()
                seen.add(source['source_id'])
                chosen.append(source)
    if len(chosen) != limit:
        raise ValueError('could not fill balanced pilot sample')
    return chosen


def configuration(work, *, limit=50, shots=(0, 1, 5), styles=STYLES, prompt_mode='both', seed=42,
                  jev_model=JEV_MODEL, jev_endpoint=JEV_ENDPOINT, demo_paths=None):
    if type(limit) is not int or limit < 1:
        raise ValueError('pilot limit must be a positive integer')
    if not shots or any(type(n) is not int or not 0 <= n <= 10 for n in shots) or len(set(shots)) != len(shots):
        raise ValueError('shots must be distinct integers from 0 to 10')
    if not styles or any(style not in STYLES for style in styles) or len(set(styles)) != len(styles):
        raise ValueError('unknown or duplicate pilot prompt style')
    if prompt_mode not in (*prompts.MODES, 'both'):
        raise ValueError('unknown pilot prompt mode')
    sources = load_prepared(work)
    modes = prompts.MODES if prompt_mode == 'both' else (prompt_mode,)
    paths = demo_paths or DEMO_PATHS
    pools, provenance = demo_pools(sources, {mode: paths[mode] for mode in modes})
    holdout = {row['source_id'] for pool in pools.values() for row in pool}
    generation_sources, selection = generation_cohort(work, sources)
    selected = sample_sources(generation_sources, limit, holdout)
    templates = {}
    for mode, style in itertools.product(modes, styles):
        path = prompts.PROMPT_DIRECTORY / f'{mode}{"-naturalistic" if style == "naturalistic" else ""}.txt'
        template = (prompts.prompt_text(mode) if style == 'normal'
                    else path.read_text(encoding='utf-8').strip())
        prompts.format_generation(template, {field: 'example' for field in prompts.TEMPLATE_FIELDS[mode]}, mode)
        templates[mode, style] = template, path
    cells = []
    for mode, style, count in itertools.product(modes, styles, shots):
        template, path = templates[mode, style]
        cells.append({'cell_id': f'{mode}-{style}-{count}shot', 'prompt_mode': mode,
                      'style': style, 'shots': count, 'template': template,
                      'template_file': str(path.resolve()), 'template_sha256': digest(template)})
    spec = judgment_spec()
    config = {
        'version': 2, 'stage': 'pilot', 'model': 'gpt-6.1-terra', 'reasoning_effort': 'none',
        'jev_model': jev_model, 'jev_endpoint': jev_endpoint, 'seed': seed,
        'limit': limit, 'source_ids': [s['source_id'] for s in selected], 'cells': cells,
        'sampling': 'dataset round-robin over released-stratum pilot candidates; demonstration sources held out',
        'demonstration_policy': 'reviewed mode-specific pools; exact source and lemma disjoint; nested shot prefixes; shared across styles',
        'demo_pools': pools, 'demo_files': provenance,
        'prepared_manifest_sha256': file_hash(Path(work) / 'prepared/manifest.json'),
        'sources_sha256': file_hash(Path(work) / 'prepared/sources.jsonl'),
        **spec, 'rubric_sha256': digest(spec['rubric']), 'questions_sha256': digest(spec['questions']),
        'acceptance': 'meaning_preserved.value and reference_usable.value',
        'attempt_policy': 'one completed candidate and judgment per cell/source; technical failures resume',
    }
    if selection is not None:
        config['generation_selection'] = selection
    for cell in cells:
        for source in selected:
            messages_for(source, cell, config)  # Validate all cells before any paid call.
    return config, selected


def messages_for(source, cell, config):
    mode = cell['prompt_mode']
    pool = [row for row in config['demo_pools'][mode]
            if row['source_id'] != source['source_id']
            and row['target_pv_lemma'].casefold() != source['target_pv_lemma'].casefold()]
    # No style or shot count in the seed: the comparison shares example identity/order.
    rng = random.Random(int(digest([config['seed'], source['source_id'], mode]), 16))
    rng.shuffle(pool)
    if len(pool) < cell['shots']:
        raise ValueError(f'insufficient lemma-disjoint demonstrations for {source["source_id"]}, {cell["cell_id"]}')
    demos = pool[:cell['shots']]
    messages = []
    for demo in demos:
        text = prompts.generation_input(demo['source_sentence'], mode, target_pv=demo['target_pv'],
                                        target_pv_lemma=demo['target_pv_lemma'], template=cell['template'])
        messages.extend([{'role': 'user', 'content': text},
                         {'role': 'assistant', 'content': demo['reference_sentence']}])
    messages.append({'role': 'user', 'content': prompts.generation_input(
        source['source_sentence'], mode, target_pv=source['target_pv'],
        target_pv_lemma=source['target_pv_lemma'], template=cell['template'])})
    return messages, [row['record_id'] for row in demos]


def generate_messages(model, messages, effort):
    load_env()
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError('Install the openai package to execute generation') from exc
    response = OpenAI().responses.create(model=model, input=messages, reasoning={'effort': effort})
    candidate = (response.output_text or '').strip()
    if not candidate:
        raise ValueError('generator returned an empty reference')
    usage = getattr(response, 'usage', None)
    return candidate, getattr(response, 'id', None), usage.model_dump() if usage else None


def replay(log, config, sources):
    lookup = {s['source_id']: s for s in sources}
    cells = {cell['cell_id']: cell for cell in config['cells']}
    histories = defaultdict(list)
    for event in log:
        key = event.get('cell_id'), event.get('source_id')
        if key[0] not in cells or key[1] not in lookup:
            raise ValueError('unknown pilot cell or source in log')
        cell, source = cells[key[0]], lookup[key[1]]
        messages, demo_ids = messages_for(source, cell, config)
        expected = {'experiment_configuration_sha256': digest(config),
                    'configuration_sha256': digest([config, cell['cell_id']]),
                    'stage': 'pilot', 'attempt': 1, 'prompt_mode': cell['cell_id'],
                    'model': config['model'], 'reasoning_effort': config['reasoning_effort'],
                    'jev_model': config['jev_model'], 'jev_endpoint': config['jev_endpoint'],
                    'generation_messages': messages, 'generation_input_sha256': digest(messages),
                    'demonstration_ids': demo_ids}
        if any(event.get(k) != v for k, v in expected.items()):
            raise ValueError('pilot request or configuration differs from saved log')
        history = histories[key]
        if history and history[-1]['status'] == 'completed':
            raise ValueError('pilot event follows completed cell/source')
        pending = next((r for r in history if r['status'] == 'generated'), None)
        status = event.get('status')
        if status in ('generated', 'generation_error'):
            if pending:
                raise ValueError('cannot replace saved pilot candidate')
        elif status in ('judge_error', 'completed'):
            if not pending or any(event.get(k) != pending.get(k) for k in
                                  ('candidate_reference_sentence', 'response_id', 'usage', 'judge_idempotency_key')):
                raise ValueError('pilot judgment lacks matching saved candidate')
        else:
            raise ValueError('unknown pilot event status')
        if status != 'generation_error':
            if not isinstance(event.get('candidate_reference_sentence'), str) or not event['candidate_reference_sentence'].strip():
                raise ValueError('pilot candidate is empty')
            expected_key = 'parapv-pilot-' + digest([event['configuration_sha256'], source['source_id'],
                                                   messages, event['candidate_reference_sentence']])
            if event.get('judge_idempotency_key') != expected_key:
                raise ValueError('pilot judgment idempotency key changed')
        if status == 'completed':
            validate_judgment(event.get('jev_judgment'))
            if event['jev_judgment'].get('pv_handling', {}).get('value') not in PV_HANDLING_CLASSES:
                raise ValueError('pilot judge omitted target handling')
            if event.get('accepted') is not accepted(event['jev_judgment']):
                raise ValueError('inconsistent pilot acceptance')
        history.append(event)
    return histories


def csv_bytes(rows, fields):
    handle = io.StringIO(newline='')
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue().encode('utf-8')


def report(config, sources, log, pricing, directory=None):
    histories = replay(log, config, sources)
    variants, review, completed_by_cell = {}, [], {}
    for cell in config['cells']:
        cid = cell['cell_id']
        complete = {sid: history[-1] for (cell_id, sid), history in histories.items()
                    if cell_id == cid and history[-1]['status'] == 'completed'}
        completed_by_cell[cid] = complete
        errors = sum(bool(history and history[-1]['status'].endswith('_error'))
                     for (cell_id, _), history in histories.items() if cell_id == cid)
        equivalent = sum(r['accepted'] and r['jev_judgment']['pv_handling']['value'] == 'other_equivalent'
                         for r in complete.values())
        accepted_count = sum(r['accepted'] for r in complete.values())
        costs = usage_costs([[r for r in log if r['cell_id'] == cid]], pricing)
        dataset_stats = {}
        for dataset in sorted({d for s in sources for d in s['datasets']}):
            ids = {s['source_id'] for s in sources if dataset in s['datasets']}
            done = [r for sid, r in complete.items() if sid in ids]
            dataset_stats[dataset] = {
                'selected': len(ids), 'completed': len(done),
                'accepted': sum(r['accepted'] for r in done),
                'accepted_other_equivalent': sum(r['accepted'] and r['jev_judgment']['pv_handling']['value'] == 'other_equivalent'
                                                 for r in done),
            }
        stats = {
            'cell_id': cid, 'prompt_mode': cell['prompt_mode'], 'style': cell['style'], 'shots': cell['shots'],
            'selected_count': len(sources), 'completed': len(complete), 'accepted': accepted_count,
            'pending': len(sources) - len(complete), 'unresolved_errors': errors,
            'meaning_preserved': sum(r['jev_judgment']['meaning_preserved']['value'] for r in complete.values()),
            'reference_usable': sum(r['jev_judgment']['reference_usable']['value'] for r in complete.values()),
            'accepted_other_equivalent': equivalent,
            'acceptance_rate_completed': accepted_count / len(complete) if complete else None,
            'equivalent_rate_completed': equivalent / len(complete) if complete else None,
            'pv_handling': dict(Counter(r['jev_judgment']['pv_handling']['value'] for r in complete.values())),
            'costs': costs, 'local_edit_verified': 0, 'local_edit_verifiable': 0,
            'by_dataset': dataset_stats,
        }
        for source in sources:
            sid = source['source_id']
            history = histories.get((cid, sid), [])
            last = history[-1] if history else {}
            done = complete.get(sid)
            candidate = last.get('candidate_reference_sentence')
            diagnostic = prompts.edit_diagnostics(source, candidate) if candidate is not None else {}
            if done:
                stats['local_edit_verifiable'] += diagnostic.get('status') == 'verified'
                stats['local_edit_verified'] += diagnostic.get('pv_only_edit_verified') is True
            judgment = done['jev_judgment'] if done else {}
            messages, demo_ids = messages_for(source, cell, config)
            review.append({
                'cell_id': cid, 'source_id': sid, 'datasets': '|'.join(source['datasets']),
                'source_sentence': source['source_sentence'], 'target_pv': source['target_pv'],
                'target_pv_lemma': source['target_pv_lemma'], 'status': last.get('status', 'pending'),
                'reference_sentence': candidate or '', 'accepted': done['accepted'] if done else '',
                'meaning_preserved': judgment.get('meaning_preserved', {}).get('value', ''),
                'reference_usable': judgment.get('reference_usable', {}).get('value', ''),
                'pv_handling': judgment.get('pv_handling', {}).get('value', ''),
                'confidence': judgment.get('uncalibrated_confidence', ''),
                'outside_span_unchanged': diagnostic.get('outside_span_unchanged'),
                'pv_only_edit_verified': diagnostic.get('pv_only_edit_verified'),
                'edit_diagnostic_status': diagnostic.get('status', ''),
                'demonstration_ids': '|'.join(demo_ids), 'generation_input_sha256': digest(messages),
                'error': last.get('error', ''),
            })
        variants[cid] = stats
    pairs = []
    for a, b in itertools.combinations(completed_by_cell, 2):
        left, right = completed_by_cell[a], completed_by_cell[b]
        shared = set(left) & set(right)
        equivalent_a = {s for s in shared if left[s]['accepted'] and left[s]['jev_judgment']['pv_handling']['value'] == 'other_equivalent'}
        equivalent_b = {s for s in shared if right[s]['accepted'] and right[s]['jev_judgment']['pv_handling']['value'] == 'other_equivalent'}
        pairs.append({'cell_a': a, 'cell_b': b, 'paired_completed': len(shared),
                      'both_accepted': sum(left[s]['accepted'] and right[s]['accepted'] for s in shared),
                      'only_a_accepted': sum(left[s]['accepted'] and not right[s]['accepted'] for s in shared),
                      'only_b_accepted': sum(right[s]['accepted'] and not left[s]['accepted'] for s in shared),
                      'neither_accepted': sum(not left[s]['accepted'] and not right[s]['accepted'] for s in shared),
                      'both_accepted_equivalent': len(equivalent_a & equivalent_b),
                      'only_a_accepted_equivalent': len(equivalent_a - equivalent_b),
                      'only_b_accepted_equivalent': len(equivalent_b - equivalent_a),
                      'identical_outputs': sum(left[s]['candidate_reference_sentence'] == right[s]['candidate_reference_sentence']
                                               for s in shared)})
    result = {'stage': 'pilot', 'prompt_mode': 'grid', 'preview': False,
              'source_count': len(sources), 'cell_count': len(variants), 'variants': variants,
              'completed': sum(r['completed'] for r in variants.values()),
              'selected_count': len(sources) * len(variants),
              'unresolved_errors': sum(r['unresolved_errors'] for r in variants.values()),
              'costs': usage_costs([log], pricing), 'paired_comparisons': pairs,
              'by_dataset': dict(Counter(d for s in sources for d in s['datasets'])),
              'interpretation': 'Rates use completed judgments; compare common sources and inspect edits. '
                                'Acceptance is meaning AND usability; equivalent replacement is reported separately. '
                                'Jev judgments are provisional. No automatic winner or production promotion.'}
    if directory is not None:
        write_json(directory / 'summary.json', result)
        write_bytes(directory / 'review.csv', csv_bytes(review, list(review[0])))
        wide = [{'source_id': s['source_id'], 'source_sentence': s['source_sentence'], 'target_pv': s['target_pv'],
                 **{cid: completed_by_cell[cid].get(s['source_id'], {}).get('candidate_reference_sentence', '')
                    for cid in variants}} for s in sources]
        write_bytes(directory / 'side-by-side.csv', csv_bytes(wide, list(wide[0])))
        by_dataset = [{'cell_id': cid, 'dataset': dataset, **stats}
                      for cid, row in variants.items() for dataset, stats in row['by_dataset'].items()]
        write_bytes(directory / 'by-dataset.csv', csv_bytes(by_dataset, list(by_dataset[0])))
        if pairs:
            write_bytes(directory / 'paired-comparisons.csv', csv_bytes(pairs, list(pairs[0])))
        text = ['# Generation prompt pilot', '',
                f'{len(sources)} sources × {len(variants)} configurations = {result["selected_count"]} cells. '
                f'{result["completed"]} completed; {result["unresolved_errors"]} unresolved service errors.', '',
                '| Configuration | Completed | Accepted | Accepted + equivalent replacement | Known cost (USD) |',
                '|---|---:|---:|---:|---:|']
        for cid, row in variants.items():
            text.append(f'| {cid} | {row["completed"]} | {row["accepted"]} | '
                        f'{row["accepted_other_equivalent"]} | ${row["costs"]["known_cost_usd"]:.4f} |')
        text.extend(['', result['interpretation'], '',
                     'Local edit verification requires one exact contiguous target occurrence; '
                     'separated targets are unverifiable, not automatically wrong.', ''])
        write_bytes(directory / 'comparison.md', '\n'.join(text).encode())
    return result


def estimate_cost(config, sources, pricing):
    """Rough char/4 estimate, explicitly separate from observed provider usage."""
    input_tokens, output_tokens, judge_tokens = 0, 0, 0
    for cell in config['cells']:
        for source in sources:
            messages, _ = messages_for(source, cell, config)
            input_tokens += math.ceil(sum(len(m['content']) for m in messages) / 4) + 5 * len(messages)
            output_tokens += max(30, math.ceil(len(source['source_sentence']) / 4))
            judge_tokens += math.ceil((len(judge_state({**source, 'reference_sentence': source['source_sentence']},
                                                     rubric=config['rubric']))
                                       + len(json.dumps(config['questions']))) / 4)
    from urllib.parse import urlsplit
    generation = pricing['generation_per_million'].get(config['model'])
    judging = pricing['jev_input_per_million_by_host'].get(urlsplit(config['jev_endpoint']).hostname)
    return {'basis': 'Rough characters/4 plus message overhead; output length approximated by source length. '
                    'No discounts or caching assumed; not a spending cap.',
            'generation_input_tokens': input_tokens, 'generation_output_tokens': output_tokens,
            'judge_input_tokens': judge_tokens,
            'generation_usd': ((input_tokens * generation['input'] + output_tokens * generation['output']) / 1e6
                               if generation else None),
            'judging_usd': judge_tokens * judging / 1e6 if judging is not None else None}


def execute_pilot(work, *, name='prompt-grid', run=False, report_only=False, generator=generate_messages,
                  judge_factory=make_judge, on_progress=None, **options):
    work, directory = Path(work), pilot_directory(work, name)
    if (directory / 'attempts.jsonl').exists() and not (directory / 'config.json').exists():
        raise ValueError('pilot log exists without bound configuration')
    with ExitStack() as stack:
        if run or report_only:
            stack.enter_context(lock(work, shared=True))
            stack.enter_context(lock(directory))
        if run:
            policy = selection_policy(work)
            if policy and policy['enabled']:
                stack.enter_context(lock(work / 'annotation' / policy['annotation_mode'], shared=True))
        if report_only:
            config = read_json(directory / 'config.json')
            all_sources = load_prepared(work)
            if (config['prepared_manifest_sha256'] != file_hash(work / 'prepared/manifest.json')
                    or config['sources_sha256'] != file_hash(work / 'prepared/sources.jsonl')):
                raise ValueError('pilot prepared source pool changed')
            lookup = {s['source_id']: s for s in all_sources}
            sources = [lookup[sid] for sid in config['source_ids']]
        else:
            load_env()
            options['jev_endpoint'] = options.get('jev_endpoint') or os.environ.get('JEV_API_URL', JEV_ENDPOINT)
            config, sources = configuration(work, **options)
            bind(directory / 'config.json', config, create=run)
        path = directory / 'attempts.jsonl'
        if path.exists() and not (directory / 'config.json').exists():
            raise ValueError('pilot log exists without bound configuration')
        log = events(path, recover=run)
        histories = replay(log, config, sources)
        pricing = pricing_for(work, save=run)
        if report_only:
            return report(config, sources, log, pricing, directory)
        if not run:
            result = report(config, sources, log, pricing)
            return {**result, 'preview': True, 'network_calls': 0, 'configuration': config,
                    'directory': str(directory), 'estimated_cost': estimate_cost(config, sources, pricing),
                    'sample_inputs': [{'cell_id': cell['cell_id'], 'source_id': sources[0]['source_id'],
                                       'messages': messages_for(sources[0], cell, config)[0],
                                       'demonstration_ids': messages_for(sources[0], cell, config)[1]}
                                      for cell in config['cells']]}
        judge = None
        for cell in config['cells']:
            cid = cell['cell_id']
            for index, source in enumerate(sources):
                key = cid, source['source_id']
                history = histories[key]
                if not history or history[-1]['status'] != 'completed':
                    if judge is None:
                        if generator is generate_messages:
                            try:
                                from openai import OpenAI  # Fail once, before visiting the paid grid.
                            except ImportError as exc:
                                raise RuntimeError('Install the openai package to execute generation') from exc
                        judge = judge_factory(config)
                        if judge.model != config['jev_model'] or judge.endpoint != config['jev_endpoint']:
                            raise ValueError('pilot judge differs from bound configuration')
                    messages, demo_ids = messages_for(source, cell, config)
                    common = {'stage': 'pilot', 'cell_id': cid, 'source_id': source['source_id'], 'attempt': 1,
                              'experiment_configuration_sha256': digest(config),
                              'configuration_sha256': digest([config, cid]), 'prompt_mode': cid,
                              'model': config['model'], 'reasoning_effort': config['reasoning_effort'],
                              'jev_model': config['jev_model'], 'jev_endpoint': config['jev_endpoint'],
                              'generation_messages': messages, 'generation_input_sha256': digest(messages),
                              'demonstration_ids': demo_ids, 'created_unix': time.time()}
                    pending = next((r for r in history if r['status'] == 'generated'), None)
                    if pending:
                        generated = {**pending, **common}
                    else:
                        try:
                            candidate, rid, usage = generator(config['model'], messages, config['reasoning_effort'])
                            if not isinstance(candidate, str) or not candidate.strip():
                                raise ValueError('generator returned an empty reference')
                        except Exception as exc:
                            error = {**common, 'status': 'generation_error', 'error': str(exc)[:1000]}
                            append(path, error); log.append(error); history.append(error)
                            if on_progress:
                                on_progress({'processed': index + 1, 'selected': len(sources)})
                            continue
                        generated = {**common, 'status': 'generated', 'candidate_reference_sentence': candidate,
                                     'response_id': rid, 'usage': usage,
                                     'judge_idempotency_key': 'parapv-pilot-' + digest([
                                         common['configuration_sha256'], source['source_id'], messages, candidate])}
                        append(path, generated); log.append(generated); history.append(generated)
                    try:
                        judgment = validate_judgment(judge.judge(
                            {**paraphrase_payload(source), 'reference_sentence': generated['candidate_reference_sentence']},
                            idempotency_key=generated['judge_idempotency_key']))
                        if judgment.get('pv_handling', {}).get('value') not in PV_HANDLING_CLASSES:
                            raise ValueError('pilot judge omitted target handling')
                        outcome = {**generated, 'status': 'completed', 'jev_judgment': judgment,
                                   'accepted': accepted(judgment), 'validated_unix': time.time()}
                    except Exception as exc:
                        outcome = {**generated, 'status': 'judge_error', 'error': str(exc)[:1000]}
                    append(path, outcome); log.append(outcome); history.append(outcome)
                if on_progress:
                    on_progress({'processed': index + 1, 'selected': len(sources)})
            report(config, sources, log, pricing, directory)
        return report(config, sources, log, pricing, directory)


def main(argv=None):
    command = argparse.ArgumentParser(
        prog='python -m parapv.experiments.prompt_grid',
        description='Compare prompt wording, target specification, and demonstration counts on the same sources. '
                    'The default previews the trial design, sample prompts, and estimated cost.',
        epilog='The experiment uses reviewed demonstration pools in parapv/data/demos and saves results under '
               'WORK_DIR/generation-pilots/NAME. Repeat the same run settings to resume.',
    )
    command.add_argument('--work-dir', type=Path, default=OUTPUT,
                         help=f'Workspace containing the prepared source snapshot {default_path_help(OUTPUT)}')
    command.add_argument('--prompt-mode', choices=(*prompts.MODES, 'both'), default='both',
                         help='Compare sentence-level prompts, target-span prompts, or both (default: %(default)s).')
    command.add_argument('--pilot-name', default='prompt-grid', metavar='NAME',
                         help='Name of the saved experiment directory (default: %(default)s).')
    command.add_argument('--limit', type=int, default=50, metavar='N',
                         help='Total number of sources to sample across all corpora (default: %(default)s).')
    command.add_argument('--shots', nargs='+', type=int, default=[0, 1, 5], metavar='N',
                         help='Distinct demonstration counts from 0 to 10 (default: %(default)s).')
    command.add_argument('--styles', nargs='+', choices=STYLES, default=list(STYLES),
                         help='Prompt wording styles to compare. The default compares normal and naturalistic.')
    command.add_argument('--seed', type=int, default=42,
                         help='Seed for deterministic demonstration selection (default: %(default)s).')
    action = command.add_mutually_exclusive_group()
    action.add_argument('--run', action='store_true',
                        help='Generate candidates with OpenAI and judge them with Jev. Requires OPENAI_API_KEY '
                             'and JEV_API_KEY.')
    action.add_argument('--report-only', action='store_true',
                        help='Rebuild reports from the saved trial without making API calls.')
    command.add_argument('--jev-model', default=JEV_MODEL,
                         help='Jev model used to judge candidates (default: %(default)s).')
    command.add_argument('--jev-endpoint', default=None, metavar='URL',
                         help='Jev judgment URL. Defaults to JEV_API_URL or the built-in Jev endpoint.')
    args = command.parse_args(argv)
    try:
        options = dict(name=args.pilot_name, limit=args.limit, shots=tuple(args.shots), styles=tuple(args.styles),
                       prompt_mode=args.prompt_mode, seed=args.seed,
                       jev_model=args.jev_model, jev_endpoint=args.jev_endpoint)
        if args.report_only:
            result = execute_pilot(args.work_dir, report_only=True, **options)
        elif args.run:
            preview = execute_pilot(args.work_dir, **options)
            progress = ProgressLogger(preview)
            progress.start()
            result = execute_pilot(args.work_dir, run=True, on_progress=progress, **options)
            progress.finish(result)
        else:
            result = execute_pilot(args.work_dir, **options)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 2 if result.get('unresolved_errors') else 0
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f'parapv: {exc}', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('parapv: interrupted; repeat the command to resume saved progress.', file=sys.stderr, flush=True)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
