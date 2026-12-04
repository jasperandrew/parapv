"""Isolated Jev batching experiment; preview is read-only, --run is paid."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import time
from urllib.parse import urlsplit

from parapv.tools.jev import corpus, csv_bytes, pilot_directory, report_lock, usage
from parapv.pipeline.batch import directory as generation_directory, generated_by_source, read_log
from parapv.pipeline.clients import JEV_ENDPOINT, JEV_MODEL, judge_state, make_judge
from parapv.tools.costs import pricing_for
from parapv.tools.io import append, bind, digest, events, file_hash, lock, read_json, write_bytes, write_json, write_jsonl
from parapv.dataset.prepare import DATASETS, load_prepared
from parapv.tools.paths import OUTPUT, default_path_help
from parapv.pipeline.prompts import MODES
from parapv.pipeline.rubric import PV_HANDLING_CLASSES, judgment_spec
from parapv.pipeline.selection import generation_cohort

MEANING, USABILITY, HANDLING = 'meaning_preserved', 'reference_usable', 'pv_handling'
WORKFLOWS = {
    'bundled': ((MEANING, USABILITY, HANDLING),),
    'two-stages': ((MEANING,), (USABILITY, HANDLING)),
    'sequential': ((MEANING,), (USABILITY,), (HANDLING,)),
}
BOOTSTRAPS = 2000
MAX_ATTEMPTS = 3  # Per unfinished logical request, per invocation; resume may retry again.


def sample_sources(sources, count, seed, excluded):
    if type(count) is not int or count < 5 or count % 5:
        raise ValueError('source count must be a positive multiple of five')
    selected, available = [], {}
    for dataset in DATASETS:
        pool = sorted((s for s in sources if corpus(s) == dataset and s['source_sentence'] not in excluded),
                      key=lambda s: digest([seed, dataset, s['source_id']]))
        available[dataset] = len(pool)
        if len(pool) < count // 5:
            raise ValueError(f'{dataset}: need {count // 5} sources with both saved generations; have {len(pool)}')
        selected.extend(pool[:count // 5])
    return selected, available


def execution_order(pairs, repeats, seed):
    rng = random.Random(seed)
    comparisons = [(p['pair_id'], repeat) for p in pairs for repeat in range(1, repeats + 1)]
    rng.shuffle(comparisons)
    permutations = list(itertools.permutations(WORKFLOWS))
    orders = []
    for index, (pair_id, repeat) in enumerate(comparisons):
        if index % len(permutations) == 0:
            rng.shuffle(permutations)
        orders.append({'pair_id': pair_id, 'repeat': repeat,
                       'workflows': list(permutations[index % len(permutations)])})
    return orders


def configuration(work, *, source_count=25, repeats=3, seed=42,
                  jev_model=JEV_MODEL, jev_endpoint=JEV_ENDPOINT):
    if type(repeats) is not int or repeats < 1 or source_count * 2 * repeats * 6 > 900:
        raise ValueError('repeats must be positive and the unfiltered design must require at most 900 successful calls')
    if not re.fullmatch(r'jev-\d+\.\d+\.\d+', jev_model):
        raise ValueError('a pinned Jev model version is required')
    if urlsplit(jev_endpoint).scheme != 'https' or not urlsplit(jev_endpoint).hostname:
        raise ValueError('Jev endpoint must be an HTTPS URL')
    work = Path(work)
    spec = judgment_spec()
    excluded = sorted(set(re.findall(r'^Source:\s*(.+)$', spec['rubric'], re.MULTILINE)))
    inputs = [work / 'prepared' / name for name in ('manifest.json', 'sources.jsonl')]
    for mode in MODES:
        inputs.extend(generation_directory(work, 'generation', mode) / name
                      for name in ('config.json', 'attempts.jsonl'))
    # Never acquire production locks (which may create files). Verify stable reads instead.
    hashes = {str(p.relative_to(work)): file_hash(p) for p in inputs}
    sources = load_prepared(work)
    retained, selection = generation_cohort(work, sources)
    generations = {}
    for mode in MODES:
        saved = read_json(generation_directory(work, 'generation', mode) / 'config.json')
        if (saved.get('sources_sha256') != hashes['prepared/sources.jsonl']
                or saved.get('prepared_manifest_sha256') != hashes['prepared/manifest.json']
                or saved.get('generation_selection') != selection):
            raise ValueError('saved production generations differ from the current prepared cohort')
        generations[mode] = generated_by_source(read_log(work, 'generation', mode, saved, retained))
    eligible = [s for s in retained if all(s['source_id'] in generations[m] for m in MODES)]
    selected, available = sample_sources(eligible, source_count, seed, excluded)
    pairs = []
    for source in selected:
        for mode in MODES:
            generated = generations[mode][source['source_id']]
            pair = {k: source[k] for k in ('source_id', 'source_sentence', 'target_pv', 'target_pv_lemma', 'datasets')}
            pair.update(pair_id=digest([source['source_id'], mode]), corpus=corpus(source), prompt_mode=mode,
                        reference_sentence=generated['candidate_reference_sentence'],
                        generation_event_sha256=digest(generated))
            pair['state'] = judge_state(pair, rubric=spec['rubric'])
            pairs.append(pair)
    if any(file_hash(work / name) != sha for name, sha in hashes.items()):
        raise ValueError('production inputs changed during pilot preparation; retry preview')
    population = dict(Counter(corpus(s) for s in retained))
    config = {
        'version': 1, 'source_count': source_count, 'repeats': repeats, 'seed': seed,
        'jev_model': jev_model, 'jev_endpoint': jev_endpoint, 'rubric': spec['rubric'],
        'questions': spec['questions'], 'threshold': .5, 'sampling': 'provider defaults; no sampling parameters sent',
        'routing': 'answers only control routing; never included in later prompts',
        'workflows': {k: [list(g) for g in v] for k, v in WORKFLOWS.items()},
        'input_sha256': hashes, 'pairs_sha256': digest(pairs), 'demonstration_sources_excluded': excluded,
        'available_paired_sources': available, 'production_corpus_counts': population,
        'corpus_assignment': 'first membership in DATASETS order; exact sources counted once',
        'corpus_order': list(DATASETS), 'source_sampling': 'equal per corpus; seeded SHA256 ordering',
        'order': execution_order(pairs, repeats, seed), 'bootstrap_draws': BOOTSTRAPS,
        'max_attempts_per_invocation': MAX_ATTEMPTS, 'pricing': pricing_for(work),
    }
    return config, pairs


def request_for(config, pair, workflow, stage):
    names = config['workflows'][workflow][stage]
    return {'model': config['jev_model'], 'state': pair['state'],
            'questions': {name: config['questions'][name] for name in names}}


def request_key(config, pair, workflow, repeat, stage):
    return 'parapv-jev-pilot-' + digest([config, pair['pair_id'], workflow, repeat, stage])


def parse_answers(raw, request):
    if not isinstance(raw, dict):
        raise ValueError('Jev response is not an object')
    if raw.get('model') != request['model']:
        raise ValueError(f'resolved model drift: expected {request["model"]}, got {raw.get("model")!r}')
    answers = raw.get('answers', {})
    result = {}
    for name in request['questions']:
        answer = answers.get(name, {})
        if name == HANDLING:
            value = answer.get('choice')
            if value not in PV_HANDLING_CLASSES:
                raise ValueError('invalid PV handling answer')
            result[name] = {'value': value}
        else:
            p = answer.get('noul')
            if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError(f'invalid yes probability: {name}')
            result[name] = {'value': p >= .5, 'probability_yes': p}
    return result


def filtered_by(workflow, stage, answers):
    if stage == 0 or workflow == 'bundled':
        return None
    if answers.get(MEANING, {}).get('value') is False:
        return MEANING
    if workflow == 'sequential' and stage == 2 and answers.get(USABILITY, {}).get('value') is False:
        return USABILITY
    return None


def trial_ids(config):
    for comparison in config['order']:
        for workflow in comparison['workflows']:
            yield comparison['pair_id'], comparison['repeat'], workflow


def replay(config, pairs, log):
    """Validate all persisted routing, requests, responses and attempt transitions."""
    lookup = {p['pair_id']: p for p in pairs}
    if len(lookup) != len(pairs) or digest(pairs) != config['pairs_sha256']:
        raise ValueError('frozen pairs changed')
    expected_order = execution_order(pairs, config['repeats'], config['seed'])
    if config['order'] != expected_order or config['workflows'] != {k: [list(g) for g in v] for k, v in WORKFLOWS.items()}:
        raise ValueError('frozen execution order or workflow changed')
    trials = {identity: defaultdict(list) for identity in trial_ids(config)}
    binding = digest(config)
    for event in log:
        identity = event.get('pair_id'), event.get('repeat'), event.get('workflow')
        if identity not in trials or event.get('configuration_sha256') != binding:
            raise ValueError('incompatible pilot log binding')
        pid, repeat, workflow = identity
        stage = event.get('stage')
        if type(stage) is not int or not 0 <= stage < len(config['workflows'][workflow]):
            raise ValueError('invalid pilot stage')
        history = trials[identity]
        prior_answers = {}
        for previous in range(stage):
            previous_events = history[previous]
            if not previous_events or previous_events[-1]['status'] not in ('completed', 'filtered'):
                raise ValueError('pilot stage reached before prerequisite completed')
            prior_answers.update(previous_events[-1].get('answers', {}))
        gate = filtered_by(workflow, stage, prior_answers)
        saved = history[stage]
        if saved and saved[-1]['status'] in ('completed', 'filtered'):
            raise ValueError('event follows a saved successful or filtered stage')
        status = event.get('status')
        if status == 'filtered':
            if saved or gate is None or event.get('filtered_by') != gate:
                raise ValueError('inconsistent filtered stage')
        else:
            request = request_for(config, lookup[pid], workflow, stage)
            if (gate is not None or event.get('request') != request or event.get('endpoint') != config['jev_endpoint']
                    or event.get('idempotency_key') != request_key(config, lookup[pid], workflow, repeat, stage)):
                raise ValueError('saved request or routing changed')
            starts = [e for e in saved if e['status'] == 'started']
            attempt = event.get('attempt')
            if status == 'started':
                if attempt != len(starts) + 1:
                    raise ValueError('invalid attempt sequence')
            elif status in ('completed', 'error'):
                if not saved or saved[-1]['status'] != 'started' or attempt != len(starts):
                    raise ValueError('response lacks matching start')
                if event.get('duration_seconds', -1) < 0 or not math.isfinite(event['duration_seconds']):
                    raise ValueError('invalid monotonic duration')
                raw = event.get('raw_response')
                if (event.get('usage') != (raw.get('usage') if isinstance(raw, dict) else None)
                        or event.get('resolved_model') != (raw.get('model') if isinstance(raw, dict) else None)):
                    raise ValueError('saved usage or resolved model changed')
                if status == 'completed' and event.get('answers') != parse_answers(raw, request):
                    raise ValueError('saved answers changed')
            else:
                raise ValueError('invalid pilot event status')
        saved.append(event)
    return trials


def load_frozen(directory):
    config, pairs = read_json(directory / 'config.json'), events(directory / 'pairs.jsonl')
    manifest = read_json(directory / 'manifest.json')
    if manifest != {'config_sha256': digest(config), 'pairs_sha256': digest(pairs)}:
        raise ValueError('pilot snapshot changed')
    return config, pairs


def execute_pilot(work=OUTPUT, *, name='batching-v1', run=False, report_only=False,
                  judge_factory=make_judge, clock=time.monotonic, **options):
    if run and report_only:
        raise ValueError('--run and --report-only are mutually exclusive')
    directory = pilot_directory(work, name)
    if report_only:
        with report_lock(directory):
            config, pairs = load_frozen(directory)
            log = events(directory / 'attempts.jsonl')
            return report(config, pairs, log, directory)
    config, pairs = configuration(work, **options)
    config['pilot_name'] = name
    if directory.exists():
        if (directory / 'manifest.json').exists():
            saved_config, saved_pairs = load_frozen(directory)
            if config != saved_config or pairs != saved_pairs:
                raise ValueError('incompatible pilot configuration or production inputs; use a new pilot name')
        else:
            bind(directory / 'config.json', config, create=False)
            if (directory / 'attempts.jsonl').exists():
                raise ValueError('pilot log lacks frozen manifest')
    if not run:
        log = events(directory / 'attempts.jsonl')
        result = report(config, pairs, log)
        return {**result, 'preview': True, 'network_calls': 0, 'directory': str(directory),
                'maximum_successful_calls': len(pairs) * config['repeats'] * 6,
                'configuration': config, 'sample_requests': {
                    workflow: [request_for(config, pairs[0], workflow, i) for i in range(len(groups))]
                    for workflow, groups in WORKFLOWS.items()}}
    with lock(directory):
        bind(directory / 'config.json', config)
        if (directory / 'manifest.json').exists():
            if load_frozen(directory) != (config, pairs):
                raise ValueError('pilot snapshot changed before execution')
        else:
            write_jsonl(directory / 'pairs.jsonl', pairs)
            write_json(directory / 'manifest.json', {'config_sha256': digest(config), 'pairs_sha256': digest(pairs)})
        path = directory / 'attempts.jsonl'
        log = events(path, recover=True)
        trials = replay(config, pairs, log)
        if any(e.get('model_drift') for e in log):
            raise ValueError('saved model drift; inspect reports and use a new pilot name')
        lookup, client = {p['pair_id']: p for p in pairs}, None

        def save(event, stage_events):
            append(path, event)
            log.append(event)
            stage_events.append(event)

        for pid, repeat, workflow in trial_ids(config):
            answers, history = {}, trials[pid, repeat, workflow]
            for stage in range(len(config['workflows'][workflow])):
                stage_events = history[stage]
                if stage_events and stage_events[-1]['status'] in ('completed', 'filtered'):
                    answers.update(stage_events[-1].get('answers', {}))
                    continue
                common = {'configuration_sha256': digest(config), 'pair_id': pid, 'repeat': repeat,
                          'workflow': workflow, 'stage': stage}
                gate = filtered_by(workflow, stage, answers)
                if gate:
                    save({**common, 'status': 'filtered', 'filtered_by': gate}, stage_events)
                    continue
                if client is None:
                    client = judge_factory(config)
                    if client.model != config['jev_model'] or client.endpoint != config['jev_endpoint']:
                        raise ValueError('pilot client differs from pinned model or endpoint')
                request = request_for(config, lookup[pid], workflow, stage)
                common.update(request=request, endpoint=config['jev_endpoint'],
                              idempotency_key=request_key(config, lookup[pid], workflow, repeat, stage))
                for _ in range(config['max_attempts_per_invocation']):
                    attempt = 1 + sum(e['status'] == 'started' for e in stage_events)
                    start = {**common, 'status': 'started', 'attempt': attempt, 'created_unix': time.time()}
                    save(start, stage_events)
                    raw, resolved, error = None, None, None
                    started = clock()
                    try:
                        raw = client.request(request['state'], request['questions'], common['idempotency_key'])
                    except (Exception, KeyboardInterrupt, SystemExit) as exc:
                        error = exc
                    duration = clock() - started
                    result = {**common, 'attempt': attempt, 'duration_seconds': duration,
                              'raw_response': raw, 'resolved_model': raw.get('model') if isinstance(raw, dict) else None,
                              'usage': raw.get('usage') if isinstance(raw, dict) else None}
                    if error is None:
                        try:
                            resolved = parse_answers(raw, request)
                        except Exception as exc:
                            error = exc
                    if error is None:
                        save({**result, 'status': 'completed', 'answers': resolved}, stage_events)
                        answers.update(resolved)
                        break
                    drift = isinstance(raw, dict) and raw.get('model') != config['jev_model']
                    save({**result, 'status': 'error', 'error': str(error),
                          'error_type': type(error).__name__, 'model_drift': drift}, stage_events)
                    if drift or isinstance(error, (KeyboardInterrupt, SystemExit)):
                        report(config, pairs, log, directory)
                        raise error
                if stage_events[-1]['status'] != 'completed':
                    break  # Downstream remains blocked by error, never marked as filtered.
        return report(config, pairs, log, directory)


def total_or_none(values):
    return None if any(v is None for v in values) else sum(values)


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def distribution(values):
    values = [v for v in values if v is not None]
    return {'n': len(values), **({name: percentile(values, p) for name, p in
            [('min', 0), ('p50', .5), ('p90', .9), ('p95', .95), ('max', 1)]} if values else {}),
            'mean': statistics.mean(values) if values else None}


def rows_for(config, pairs, log):
    trials = replay(config, pairs, log)
    lookup = {p['pair_id']: p for p in pairs}
    requests, rows = [], []
    for (pid, repeat, workflow), stages in trials.items():
        pair = lookup[pid]
        base = {k: pair[k] for k in ('pair_id', 'source_id', 'corpus', 'prompt_mode')}
        base.update(repeat=repeat, workflow=workflow)
        answers, statuses, successes, attempted = {}, [], [], []
        previous_error = False
        for stage, names in enumerate(config['workflows'][workflow]):
            saved = stages[stage]
            status = saved[-1]['status'] if saved else ('blocked_error' if previous_error else 'pending')
            if status == 'started':
                status = 'interrupted'
            if status in ('error', 'interrupted', 'blocked_error'):
                previous_error = True
            statuses.append(status)
            if saved and saved[-1]['status'] == 'completed':
                successes.append(saved[-1])
                answers.update(saved[-1]['answers'])
            for event in saved:
                if event['status'] != 'started':
                    continue
                outcome = next((e for e in saved if e.get('attempt') == event['attempt']
                                and e['status'] in ('completed', 'error')), None)
                tokens, usd = usage(outcome.get('usage') if outcome else None, config)
                request_row = {**base, 'stage': stage, 'questions': ','.join(names), 'attempt': event['attempt'],
                               'retry': event['attempt'] > 1, 'status': outcome['status'] if outcome else 'interrupted',
                               'duration_seconds': outcome['duration_seconds'] if outcome else None,
                               'input_tokens': tokens, 'estimated_usd': usd, 'unpriced': usd is None,
                               'idempotency_key': event['idempotency_key'], 'endpoint': event['endpoint'],
                               'request': event['request'], 'raw_response': outcome.get('raw_response') if outcome else None,
                               'resolved_model': outcome.get('resolved_model') if outcome else None,
                               'usage': outcome.get('usage') if outcome else None,
                               'error': outcome.get('error') if outcome else 'process ended without a saved outcome'}
                requests.append(request_row)
                attempted.append(request_row)
        complete = all(s in ('completed', 'filtered') for s in statuses)
        acceptance = (False if answers.get(MEANING, {}).get('value') is False else
                      answers.get(USABILITY, {}).get('value') if answers.get(MEANING, {}).get('value') is True else None)
        successful_usage = [usage(e.get('usage'), config) for e in successes]
        row = {**base, 'complete': complete, 'stage_statuses': statuses,
               'successful_requests': len(successes), 'attempted_requests': len(attempted),
               'retry_requests': sum(r['retry'] for r in attempted),
               'failures': sum(r['status'] == 'error' for r in attempted),
               'interrupted_requests': sum(r['status'] == 'interrupted' for r in attempted),
               'input_tokens': total_or_none([v[0] for v in successful_usage]),
               'estimated_usd': total_or_none([v[1] for v in successful_usage]),
               'request_seconds': sum(e['duration_seconds'] for e in successes),
               'attempted_input_tokens': total_or_none([r['input_tokens'] for r in attempted]),
               'attempted_estimated_usd': total_or_none([r['estimated_usd'] for r in attempted]),
               'attempted_seconds': total_or_none([r['duration_seconds'] for r in attempted]),
               'accepted': acceptance, 'answers': answers}
        for name in (MEANING, USABILITY, HANDLING):
            row[name] = answers.get(name, {}).get('value')
            if name != HANDLING:
                row[name + '_probability_yes'] = answers.get(name, {}).get('probability_yes')
        rows.append(row)
    return requests, rows


def assessment(interval):
    if interval is None:
        return 'insufficient matched data'
    low, high = interval
    if low > .10:
        return 'meaningful saving'
    if low >= -.10 and high <= .10:
        return 'practical equivalence'
    if high < -.10:
        return 'meaningful increase'
    return 'uncertain'


def paired_statistics(config, pairs, rows, workflow, metric, *, draws=None):
    """Source-cluster bootstrap, stratified by corpus; preserve modes and repeats."""
    lookup = {(r['pair_id'], r['repeat'], r['workflow']): r for r in rows}
    by_source = defaultdict(list)
    for p in pairs:
        by_source[p['source_id']].append(p)
    clusters = {d: [] for d in DATASETS}
    for source_pairs in by_source.values():
        observations = []
        for pair in source_pairs:
            for repeat in range(1, config['repeats'] + 1):
                bundled = lookup[pair['pair_id'], repeat, 'bundled']
                other = lookup[pair['pair_id'], repeat, workflow]
                if any(not r['complete'] or r['retry_requests'] or r[metric] is None for r in (bundled, other)):
                    break
                observations.append((bundled[metric], other[metric]))
        if len(source_pairs) == 2 and len(observations) == 2 * config['repeats']:
            clusters[source_pairs[0]['corpus']].append(tuple(statistics.mean(v[i] for v in observations) for i in (0, 1)))
    counts = {d: len(c) for d, c in clusters.items()}
    result = {'matched_sources_by_corpus': counts, 'matched_pair_repeats': sum(counts.values()) * 2 * config['repeats'],
              'excluded_sources': config['source_count'] - sum(counts.values()), 'estimates': {}}
    for weighting in ('balanced', 'production'):
        weights = {d: 1 / len(DATASETS) if weighting == 'balanced' else
                   config['production_corpus_counts'][d] / sum(config['production_corpus_counts'].values()) for d in DATASETS}
        estimate = {'weights': weights, 'saving_fraction': None, 'ci95': None}
        if all(clusters.values()):
            def saving(sample):
                baseline, candidate = (sum(weights[d] * statistics.mean(v[i] for v in sample[d]) for d in DATASETS)
                                       for i in (0, 1))
                return (baseline - candidate) / baseline if baseline > 0 else None
            point = saving(clusters)
            rng = random.Random(digest([config['seed'], workflow, metric, weighting]))
            boot = []
            for _ in range(draws if draws is not None else config['bootstrap_draws']):
                sample = {d: rng.choices(values, k=len(values)) for d, values in clusters.items()}
                value = saving(sample)
                if value is not None:
                    boot.append(value)
            estimate.update(saving_fraction=point,
                            ci95=[percentile(boot, .025), percentile(boot, .975)] if boot and point is not None else None)
        estimate['assessment'] = assessment(estimate['ci95'])
        result['estimates'][weighting] = estimate
    return result


def agreement(rows, workflow):
    lookup = {(r['pair_id'], r['repeat'], r['workflow']): r for r in rows}
    result = {}
    for name in (MEANING, USABILITY, HANDLING, 'accepted'):
        values = [(r[name], lookup[r['pair_id'], r['repeat'], workflow][name]) for r in rows if r['workflow'] == 'bundled']
        values = [(a, b) for a, b in values if a is not None and b is not None]
        agreed = sum(a == b for a, b in values)
        result[name] = {'compared': len(values), 'agreed': agreed,
                        'agreement': agreed / len(values) if values else None}
    return result


def accounting(requests, denominator):
    return {'attempted_requests': len(requests), 'completed_requests': sum(r['status'] == 'completed' for r in requests),
            'failures': sum(r['status'] == 'error' for r in requests),
            'interrupted_requests': sum(r['status'] == 'interrupted' for r in requests),
            'known_input_tokens': sum(r['input_tokens'] or 0 for r in requests),
            'input_tokens': total_or_none([r['input_tokens'] for r in requests]),
            'known_cost_usd': sum(r['estimated_usd'] or 0 for r in requests),
            'estimated_usd': total_or_none([r['estimated_usd'] for r in requests]),
            'unpriced_requests': sum(r['unpriced'] for r in requests),
            'known_request_seconds': sum(r['duration_seconds'] or 0 for r in requests),
            'request_seconds': total_or_none([r['duration_seconds'] for r in requests]),
            'per_original_pair_repeat': {
                'requests': len(requests) / denominator,
                'input_tokens': (total_or_none([r['input_tokens'] for r in requests]) / denominator
                                 if all(r['input_tokens'] is not None for r in requests) else None),
                'estimated_usd': (sum(r['estimated_usd'] for r in requests) / denominator
                                  if all(r['estimated_usd'] is not None for r in requests) else None),
                'request_seconds': (sum(r['duration_seconds'] for r in requests) / denominator
                                    if all(r['duration_seconds'] is not None for r in requests) else None)},
            'latency_seconds': distribution([r['duration_seconds'] for r in requests])}


def stage_summary(config, rows, requests, workflow):
    selected = [r for r in rows if r['workflow'] == workflow]
    result = []
    for stage, names in enumerate(config['workflows'][workflow]):
        statuses = Counter(r['stage_statuses'][stage] for r in selected)
        reached = sum(r['stage_statuses'][stage] in ('completed', 'error', 'interrupted') for r in selected)
        result.append({'stage': stage, 'questions': names, 'statuses': dict(statuses), 'reached': reached,
                       'survival_rate': reached / len(selected),
                       'latency_seconds': distribution([r['duration_seconds'] for r in requests
                           if r['workflow'] == workflow and r['stage'] == stage and r['status'] == 'completed'])})
    return result


def break_even(config, rows, requests, workflow, metric):
    def stage_mean(which, stage):
        # Stage means exclude retries, including first attempts that failed.
        vals = [r[metric] for r in requests if r['workflow'] == which and r['stage'] == stage
                and r['status'] == 'completed' and not r['retry'] and r[metric] is not None]
        return statistics.mean(vals) if vals else None
    bundled = stage_mean('bundled', 0)
    means = [stage_mean(workflow, i) for i in range(len(config['workflows'][workflow]))]
    selected = [r for r in rows if r['workflow'] == workflow and not r['retry_requests']]
    meaning = [r[MEANING] for r in selected if r[MEANING] is not None]
    usability = [r[USABILITY] for r in selected if r[MEANING] is True and r[USABILITY] is not None]
    pm = statistics.mean(meaning) if meaning else None
    pu = statistics.mean(usability) if usability else None
    result = {'bundled_stage_mean': bundled, 'stage_means': means, 'observed_meaning_pass_rate': pm,
              'observed_usability_pass_given_meaning': pu, 'meaning_pass_rate_below': None,
              'usability_pass_given_meaning_below': None}
    if bundled is not None and all(v is not None for v in means):
        if workflow == 'two-stages' and means[1] > 0:
            result['meaning_pass_rate_below'] = (bundled - means[0]) / means[1]
        elif workflow == 'sequential' and pu is not None:
            denominator = means[1] + pu * means[2]
            if denominator > 0:
                result['meaning_pass_rate_below'] = (bundled - means[0]) / denominator
            if pm is not None and pm > 0 and means[2] > 0:
                result['usability_pass_given_meaning_below'] = (bundled - means[0] - pm * means[1]) / (pm * means[2])
    return result


def report(config, pairs, log, directory=None):
    requests, rows = rows_for(config, pairs, log)
    denominator = len(pairs) * config['repeats']
    result = {
        'experimental': True, 'configuration_sha256': digest(config), 'source_count': config['source_count'],
        'frozen_pairs': len(pairs), 'original_pair_repeats_per_workflow': denominator,
        'workflows': {}, 'paired_savings': {}, 'agreement': {}, 'break_even': {},
        'analysis_notes': [
            'Agreement measures consistency, not accuracy; no production workflow changes automatically.',
            'Per-pair denominators include all frozen input pairs and repeats, including filtered and unfinished work. '
            'Partial-run totals are accumulated work, not forecasts of completed trials.',
            'Savings use matched completed source clusters with no retries in either compared workflow; '
            'both modes and all repeats must be present. Cost also requires returned usage for every included call.',
            'Exploratory percentile 95% intervals resample sources within each corpus, retaining both modes and all '
            'repeats together. Small samples and missing/error exclusions limit inference.',
            'Production weights count retained production source inputs once, assigning corpus overlaps in fixed '
            'DATASETS order. Paired-generation availability is reported separately; extrapolation assumes representativeness.',
            'Missing usage is unpriced. Known totals are lower bounds; provider errors or interrupted requests can incur '
            'unobserved charges/time. Monotonic timings cover request adapter calls, excluding routing, reporting and retry delays.',
            'Retry overhead is attempts after the first for each logical request (including a successful retry). '
            'All attempted work also includes failed first attempts; repeated idempotency responses may overstate billed usage.',
            'Break-even estimates hold observed stage means fixed; pass rates below 0 are infeasible and above 1 '
            'cover all feasible rates. Sequential thresholds condition on the other observed pass rate.',
        ],
    }
    for workflow in WORKFLOWS:
        selected = [r for r in rows if r['workflow'] == workflow]
        calls = [r for r in requests if r['workflow'] == workflow]
        passes = {}
        for question in (MEANING, USABILITY):
            values = [r[question] for r in selected if r[question] is not None]
            passes[question] = {'answered': len(values), 'passed': sum(values),
                                'pass_rate': statistics.mean(values) if values else None}
        result['workflows'][workflow] = {
            'complete_trials': sum(r['complete'] for r in selected), 'total_trials': len(selected),
            'all_attempted_work': accounting(calls, denominator),
            'successful_work': accounting([r for r in calls if r['status'] == 'completed'], denominator),
            'retry_overhead': accounting([r for r in calls if r['retry']], denominator),
            'stages': stage_summary(config, rows, requests, workflow), 'filter_pass_rates': passes,
            'errors': dict(Counter(r['error'] for r in calls if r['status'] != 'completed')),
        }
        if workflow == 'bundled':
            continue
        result['paired_savings'][workflow] = {metric: paired_statistics(config, pairs, rows, workflow, metric)
                                             for metric in ('estimated_usd', 'request_seconds')}
        result['agreement'][workflow] = agreement(rows, workflow)
        result['break_even'][workflow] = {metric: break_even(config, rows, requests, workflow, metric)
                                          for metric in ('estimated_usd', 'duration_seconds')}
    if directory is not None:
        out = Path(directory) / 'reports'
        write_json(out / 'summary.json', result)
        write_bytes(out / 'requests.csv', csv_bytes(requests))
        write_bytes(out / 'pairs.csv', csv_bytes(rows))
        write_bytes(out / 'report.md', markdown_report(result).encode())
    return result


def markdown_report(result):
    def number(value):
        return 'unpriced/unknown' if value is None else f'{value:.6g}'

    lines = ['# Experimental Jev batching pilot', '',
             f'{result["source_count"]} sources; {result["frozen_pairs"]} frozen pairs; '
             f'{result["original_pair_repeats_per_workflow"]} original pair-repeats per workflow.', '',
             'All attempted work, including failures and retries; averages include filtered-out inputs.', '',
             '| Workflow | Completed trials | Calls/pair | Input tokens/pair | USD/pair | Seconds/pair | Unpriced calls |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for workflow, row in result['workflows'].items():
        work = row['all_attempted_work']
        avg = work['per_original_pair_repeat']
        lines.append(f'| {workflow} | {row["complete_trials"]}/{row["total_trials"]} | '
                     f'{avg["requests"]:.3f} | {number(avg["input_tokens"])} | {number(avg["estimated_usd"])} | '
                     f'{number(avg["request_seconds"])} | {work["unpriced_requests"]} |')
    lines.extend(['', 'Paired savings against bundled: positive values favor staging. Primary latency uses completed '
                  'trials without retries. Each included source retains both modes and every repeat.', '',
                  '| Workflow | Metric | Weights | Matched sources | Saving | Exploratory 95% CI | Assessment |',
                  '|---|---|---|---:|---:|---|---|'])
    for workflow, metrics in result['paired_savings'].items():
        for metric, comparison in metrics.items():
            for weighting, estimate in comparison['estimates'].items():
                point, interval = estimate['saving_fraction'], estimate['ci95']
                interval_text = f'{interval[0]:.1%} to {interval[1]:.1%}' if interval else 'unavailable'
                point_text = f'{point:.1%}' if point is not None else 'unavailable'
                lines.append(f'| {workflow} | {metric} | {weighting} | '
                             f'{sum(comparison["matched_sources_by_corpus"].values())} | '
                             f'{point_text} | {interval_text} | {estimate["assessment"]} |')
    lines.extend(['', 'Stage survival and successful-call latency (seconds):', '',
                  '| Workflow/stage | Questions | Reached | Status counts | p50 | p95 |',
                  '|---|---|---:|---|---:|---:|'])
    for workflow, row in result['workflows'].items():
        for stage in row['stages']:
            lines.append(f'| {workflow}/{stage["stage"]} | {", ".join(stage["questions"])} | '
                         f'{stage["survival_rate"]:.1%} | {stage["statuses"]} | '
                         f'{number(stage["latency_seconds"].get("p50"))} | {number(stage["latency_seconds"].get("p95"))} |')
    for workflow, row in result['workflows'].items():
        retry, all_work = row['retry_overhead'], row['all_attempted_work']
        lines.extend(['', f'{workflow}: {all_work["failures"]} failed attempts; '
                      f'{all_work["interrupted_requests"]} interrupted attempts. Retry overhead: '
                      f'{retry["attempted_requests"]} calls, {number(retry["estimated_usd"])} USD, '
                      f'{number(retry["request_seconds"])} seconds. Errors: {row["errors"]}.', ''])
    lines.extend(['', 'Answer agreement (consistency, not accuracy):', '',
                  '| Workflow | Question | Compared | Agreed | Agreement |', '|---|---|---:|---:|---:|'])
    for workflow, questions in result['agreement'].items():
        for question, row in questions.items():
            lines.append(f'| {workflow} | {question} | {row["compared"]} | {row["agreed"]} | {number(row["agreement"])} |')
    lines.extend(['', 'Approximate break-even filter pass rates (strictly below these thresholds):', '',
                  '| Workflow | Metric | Meaning pass rate | Usability given meaning |', '|---|---|---:|---:|'])
    for workflow, metrics in result['break_even'].items():
        for metric, row in metrics.items():
            lines.append(f'| {workflow} | {metric} | {number(row["meaning_pass_rate_below"])} | '
                         f'{number(row["usability_pass_given_meaning_below"])} |')
    lines.extend(['', *result['analysis_notes'], ''])
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m parapv.experiments.jev_batching',
        description='Compare bundled, two-stage, and sequential Jev judgments on saved paraphrases. '
                    'The default previews the sample, planned requests, and call limit.',
        epilog='The full unfiltered design may require at most 900 calls. Results go under '
               'WORK_DIR/jev-pilots/NAME. Repeat the same settings to resume.',
    )
    parser.add_argument('--work-dir', type=Path, default=OUTPUT,
                        help='Workspace with prepared sources and both saved generation modes '
                             f'{default_path_help(OUTPUT)}')
    parser.add_argument('--pilot-name', default='batching-v1', metavar='NAME',
                        help='Name of the saved pilot directory (default: %(default)s).')
    parser.add_argument('--source-count', type=int, default=25, metavar='N',
                        help='Positive multiple of five, sampled evenly across corpora. Each source '
                             'contributes both paraphrase modes (default: %(default)s).')
    parser.add_argument('--repeats', type=int, default=3, metavar='N',
                        help='Number of repeats per source, mode, and judgment workflow (default: %(default)s).')
    parser.add_argument('--seed', type=int, default=42,
                        help='Seed for deterministic sampling and execution order (default: %(default)s).')
    parser.add_argument('--jev-model', default=JEV_MODEL,
                        help='Exact version of the Jev judging model (default: %(default)s).')
    parser.add_argument('--jev-endpoint', default=JEV_ENDPOINT, metavar='URL',
                        help='HTTPS URL for Jev requests (default: %(default)s).')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run', action='store_true',
                        help='Make paid Jev calls and save the results. Requires JEV_API_KEY.')
    action.add_argument('--report-only', action='store_true',
                        help='Rebuild reports from the saved pilot without making API calls.')
    args = parser.parse_args(argv)
    try:
        result = execute_pilot(args.work_dir, name=args.pilot_name, run=args.run, report_only=args.report_only,
                               source_count=args.source_count, repeats=args.repeats, seed=args.seed,
                               jev_model=args.jev_model, jev_endpoint=args.jev_endpoint)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f'Jev pilot: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
