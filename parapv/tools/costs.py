"""Usage estimates and dated prices; never part of scientific configuration hashes."""
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlsplit

from parapv.pipeline.annotation import DEFAULT_ANNOTATION_MODE
from parapv.tools.io import lock, read_json, write_json

DEFAULT_PRICING = {
    'as_of': '2026-11-16', 'currency': 'USD',
    'generation_per_million': {
        'gpt-6.1-terra': {'input': 1., 'output': 5.},
        'gpt-6.1-sol': {'input': 2., 'output': 10.},
    },
    'jev_input_per_million_by_host': {'jevmodel.org': .66, 'api.typesafe.ai': .042},
    'sources': ['https://developers.openai.com/api/docs/pricing', 'https://jevmodel.org/pricing/',
                'https://help.typesafe.ai/articles/5187202169-how-much-does-jev-cost'],
    'assumptions': 'Standard uncached list rates; no discounts, taxes or credit-pack minimums. '
                   'Output usage already includes reasoning tokens. Estimates are not provider invoices.',
}


def pricing_for(work, *, save=False):
    path = Path(work) / 'cost-pricing.json'
    if save:
        with lock(Path(work) / '.costs'):
            if not path.exists():
                write_json(path, DEFAULT_PRICING)
    return read_json(path) if path.exists() else deepcopy(DEFAULT_PRICING)


def usage_records(logs):
    """Count saved generation once even across generated/error/completed events."""
    records, seen = [], set()
    for log in logs:
        for event in log:
            identity = (event['configuration_sha256'], event['source_id'], event['attempt'])
            stage, mode = event['stage'], event.get('prompt_mode', 'shared')
            if stage not in ('annotation', 'judgment') and event.get('candidate_reference_sentence'):
                key = (*identity, 'generation')
                if key not in seen:
                    seen.add(key)
                    records.append({'phase': 'generation', 'stage': stage, 'prompt_mode': mode,
                                    'model': event['model'], 'usage': event.get('usage')})
            if event['status'] == 'completed':
                key = (*identity, 'judge')
                if key not in seen:
                    seen.add(key)
                    result = event['source_pv_annotation'] if stage == 'annotation' else event['jev_judgment']
                    records.append({'phase': 'annotation' if stage == 'annotation' else 'judging',
                                    'stage': stage, 'prompt_mode': mode, 'model': event['jev_model'],
                                    'endpoint': event['jev_endpoint'], 'usage': result.get('usage'),
                                    **({'annotation_mode': event.get('annotation_mode', DEFAULT_ANNOTATION_MODE)}
                                       if stage == 'annotation' else {})})
    return records


def usage_costs(logs, pricing):
    records = usage_records(logs)
    groups = {}
    for record in records:
        key = (record['phase'], record['stage'], record['prompt_mode'], record['model'], record.get('endpoint'),
               record.get('annotation_mode'))
        group = groups.setdefault(key, {k: v for k, v in record.items() if k != 'usage'})
        group.setdefault('requests', 0)
        group.setdefault('input_tokens', 0)
        group.setdefault('output_tokens', 0)
        group.setdefault('usage_missing_requests', 0)
        group.setdefault('unpriced_requests', 0)
        group.setdefault('known_cost_usd', 0.)
        group['requests'] += 1
        usage = record['usage'] or {}
        if (not isinstance(usage.get('input_tokens'), (int, float))
                or (record['phase'] == 'generation' and not isinstance(usage.get('output_tokens'), (int, float)))):
            group['usage_missing_requests'] += 1
            continue
        it, ot = usage['input_tokens'], usage.get('output_tokens', 0)
        group['input_tokens'] += it
        group['output_tokens'] += ot
        if record['phase'] == 'generation':
            rate = pricing['generation_per_million'].get(record['model'])
        else:
            input_rate = pricing['jev_input_per_million_by_host'].get(urlsplit(record['endpoint']).hostname)
            rate = {'input': input_rate, 'output': 0.} if input_rate is not None else None
        if rate is None:
            group['unpriced_requests'] += 1
        else:
            group['known_cost_usd'] += (it * rate['input'] + ot * rate['output']) / 1e6
    rows = list(groups.values())
    complete = not any(r['usage_missing_requests'] or r['unpriced_requests'] for r in rows)
    total = sum(r['known_cost_usd'] for r in rows)
    return {'pricing': pricing, 'phases': rows, 'saved_requests': len(records),
            'known_cost_usd': total, 'estimated_cost_usd': total if complete else None,
            'usage_complete_and_priced': complete,
            'limitations': 'Counts saved responses only. Unsaved provider responses and errors without usage '
                           'cannot be priced. Historical imports themselves incur zero new cost; '
                           'fresh generations for those sources are counted normally.'}


def forecast(sources, logs, pricing, *, endpoint='https://jevmodel.org/v1/systemone',
             annotation_mode=DEFAULT_ANNOTATION_MODE, generation_sources=None):
    records = usage_records(logs)

    def mean(field, fallback, *, phase, mode=None, model=None):
        values = [(r.get('usage') or {}).get(field) for r in records if r['phase'] == phase
                  and (phase != 'annotation' or r.get('annotation_mode') == annotation_mode)
                  and (mode is None or r['prompt_mode'] == mode) and (model is None or r['model'] == model)]
        values = [v for v in values if isinstance(v, (int, float))]
        return sum(values) / len(values) if values else fallback

    rate = pricing['jev_input_per_million_by_host'].get(urlsplit(endpoint).hostname)
    if rate is None:
        return {'status': 'unpriced_endpoint', 'endpoint': endpoint}
    annotation_tokens = mean('input_tokens', 650, phase='annotation')
    annotation = len(sources) * annotation_tokens * rate / 1e6
    variants = {}
    generation_sources = sources if generation_sources is None else generation_sources
    count = len(generation_sources)
    for mode in ('basic', 'pv-span'):
        it = mean('input_tokens', 50 if mode == 'basic' else 110, phase='generation', mode=mode, model='gpt-6.1-terra')
        ot = mean('output_tokens', 30, phase='generation', mode=mode, model='gpt-6.1-terra')
        terra = pricing['generation_per_million']['gpt-6.1-terra']
        variants[mode] = {'eligible_sources': count, 'mean_generation_input_tokens': it,
                          'mean_generation_output_tokens': ot,
                          'generation_once_usd': count * (it * terra['input'] + ot * terra['output']) / 1e6}
    generation = sum(v['generation_once_usd'] for v in variants.values())
    return {'status': 'estimate', 'annotation_mode': annotation_mode,
            'basis': 'One generation per pair. Source annotation counts once.',
            'endpoint_rate_used': endpoint, 'annotation_usd': annotation, 'variants': variants,
            'total_once_usd': annotation + generation}


def cost_report(work, sources, logs, *, endpoint='https://jevmodel.org/v1/systemone', save=False,
                annotation_mode=DEFAULT_ANNOTATION_MODE, generation_sources=None):
    pricing = pricing_for(work, save=save)
    return {**usage_costs(logs, pricing), 'full_workflow_forecast': forecast(
        sources, logs, pricing, endpoint=endpoint, annotation_mode=annotation_mode,
        generation_sources=generation_sources)}
