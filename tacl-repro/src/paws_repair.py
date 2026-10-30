"""Resumable GPT repairs for PAWS rows with explicit Jev failures.

The repair prompt is intentionally small and source-only.  Selection and report
helpers live here so the command line runner and tests share the same rules.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from paws_judge import latest_successful_judgments, source_file_sha256


REPAIR_PROMPT = 'Paraphrase the following sentence. Return only the paraphrase.'
FAILURE_STRATA = ('meaning_only', 'meaning_and_usability', 'usability_only')


def source_set(record_id: str) -> str:
    return record_id.split(':', 1)[0]


def failure_stratum(judgment: dict[str, Any]) -> str | None:
    """Classify only the two failures that make a parent repairable."""
    meaning = judgment.get('meaning_preserved', {}).get('value')
    usable = judgment.get('reference_usable', {}).get('value')
    if meaning is False and usable is False:
        return 'meaning_and_usability'
    if meaning is False:
        return 'meaning_only'
    if usable is False:
        return 'usability_only'
    return None


def repair_queue(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Latest successful Jev failures, ordered deterministically by parent id."""
    queue = []
    for row in latest_successful_judgments(results):
        stratum = failure_stratum(row.get('judgment', {}))
        if stratum:
            queue.append({**row, '_failure_stratum': stratum,
                          '_source_set': source_set(row['record_id'])})
    return queue


def largest_remainder(counts: dict[str, int], total: int, order: tuple[str, ...] | None = None) -> dict[str, int]:
    """Allocate ``total`` proportionally, breaking equal remainders stably."""
    if total < 0 or sum(counts.values()) < total:
        raise ValueError('allocation total exceeds available candidates')
    keys = tuple(order or sorted(counts))
    if not total:
        return {key: 0 for key in keys}
    denominator = sum(counts.values())
    raw = {key: total * counts[key] / denominator for key in keys}
    allocated = {key: int(raw[key]) for key in keys}
    for key in sorted(keys, key=lambda key: (-(raw[key] - allocated[key]), keys.index(key)))[:total - sum(allocated.values())]:
        allocated[key] += 1
    return allocated


def pilot_sample(queue: list[dict[str, Any]], *, size: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Take a deterministic, stratified parent sample from the repair queue."""
    if size < 1 or size > len(queue):
        raise ValueError(f'pilot size must be between 1 and {len(queue)}')
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in queue:
        by_stratum[row['_failure_stratum']].append(row)
    stratum_counts = {name: len(by_stratum[name]) for name in FAILURE_STRATA}
    stratum_quotas = largest_remainder(stratum_counts, size, FAILURE_STRATA)
    selected: list[dict[str, Any]] = []
    source_quotas: dict[str, dict[str, int]] = {}
    source_counts: dict[str, dict[str, int]] = {}
    for stratum_index, stratum in enumerate(FAILURE_STRATA):
        rows = sorted(by_stratum[stratum], key=lambda row: row['record_id'])
        sources: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            sources[row['_source_set']].append(row)
        counts = {name: len(sources[name]) for name in sorted(sources)}
        source_counts[stratum] = counts
        quotas = largest_remainder(counts, stratum_quotas[stratum])
        source_quotas[stratum] = quotas
        for source_index, source in enumerate(sorted(sources)):
            candidates = sorted(sources[source], key=lambda row: row['record_id'])
            # Separate streams make adding another source set unable to perturb old ones.
            rng = random.Random(f'{seed}:{stratum_index}:{source_index}:{stratum}:{source}')
            selected.extend(rng.sample(candidates, quotas[source]))
    selected.sort(key=lambda row: row['record_id'])
    return selected, {
        'stratum_counts': stratum_counts,
        'stratum_quotas': stratum_quotas,
        'source_set_counts': source_counts,
        'source_set_quotas': source_quotas,
    }


def pilot_manifest(queue: list[dict[str, Any]], selected: list[dict[str, Any]], *, size: int,
                   seed: int, source_results_sha256: str, threshold: float,
                   allocation: dict[str, Any]) -> dict[str, Any]:
    return {
        'pilot_size': size,
        'seed': seed,
        'source_results_sha256': source_results_sha256,
        'queue_size': len(queue),
        'review_threshold': threshold,
        'selected_parent_ids': [row['record_id'] for row in selected],
        **allocation,
    }


def write_or_validate_manifest(path: Path, queue: list[dict[str, Any]], *, size: int, seed: int,
                               source_results_sha256: str, threshold: float) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    """Create a pilot manifest once, or ensure an existing one is still valid."""
    selected, allocation = pilot_sample(queue, size=size, seed=seed)
    expected = pilot_manifest(queue, selected, size=size, seed=seed,
                              source_results_sha256=source_results_sha256,
                              threshold=threshold, allocation=allocation)
    if path.exists():
        saved = json.loads(path.read_text(encoding='utf-8'))
        for key in ('pilot_size', 'seed', 'source_results_sha256', 'queue_size', 'selected_parent_ids'):
            if saved.get(key) != expected[key]:
                raise ValueError(f'pilot manifest mismatch for {key}; create a new pilot manifest')
        return selected, saved, True
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(expected, indent=2) + '\n', encoding='utf-8')
    return selected, expected, False


def followup_queue(queue: list[dict[str, Any]], records: list[dict[str, Any]], *, threshold: float) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select terminal failures plus accepted repairs below the review threshold."""
    parents = {row['record_id']: row for row in queue}
    accepted: dict[str, dict[str, Any]] = {}
    successful_attempts: dict[str, set[int]] = defaultdict(set)
    for row in records:
        parent_id = row.get('parent_record_id')
        if parent_id not in parents or row.get('status') != 'ok':
            continue
        successful_attempts[parent_id].add(int(row.get('attempt', 0)))
        if is_accepted(row.get('jev_judgment')):
            old = accepted.get(parent_id)
            if old is None or row['attempt'] < old['attempt']:
                accepted[parent_id] = row
    exhausted = {parent_id for parent_id in parents
                 if parent_id not in accepted and successful_attempts[parent_id] >= {1, 2}}
    low_confidence = {
        parent_id for parent_id, row in accepted.items()
        if isinstance(row.get('jev_judgment', {}).get('uncalibrated_confidence'), (int, float))
        and row['jev_judgment']['uncalibrated_confidence'] < threshold
    }
    selected = [{**parents[parent_id], '_followup_reasons': sorted(
        (['exhausted'] if parent_id in exhausted else [])
        + (['low_confidence'] if parent_id in low_confidence else []))}
        for parent_id in sorted(exhausted | low_confidence)]
    return selected, {'exhausted_count': len(exhausted), 'low_confidence_count': len(low_confidence),
                      'selected_count': len(selected)}


def write_or_validate_followup_manifest(path: Path, queue: list[dict[str, Any]], records: list[dict[str, Any]], *,
                                        source_repairs_sha256: str, threshold: float) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    """Freeze the iterative hard-case queue so later models see identical parents."""
    selected, counts = followup_queue(queue, records, threshold=threshold)
    expected = {
        'kind': 'repair_followup', 'source_repairs_sha256': source_repairs_sha256,
        'queue_size': len(queue), 'review_threshold': threshold,
        'selected_parent_ids': [row['record_id'] for row in selected], **counts,
    }
    if path.exists():
        saved = json.loads(path.read_text(encoding='utf-8'))
        for key in ('kind', 'source_repairs_sha256', 'queue_size', 'review_threshold', 'selected_parent_ids'):
            if saved.get(key) != expected[key]:
                raise ValueError(f'follow-up manifest mismatch for {key}; create a new follow-up manifest')
        return selected, saved, True
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(expected, indent=2) + '\n', encoding='utf-8')
    return selected, expected, False


def prompt_hash() -> str:
    return hashlib.sha256(REPAIR_PROMPT.encode('utf-8')).hexdigest()


def output_filename(*, pilot_size: int | None, model: str, reasoning_effort: str | None,
                    queue_label: str | None = None) -> str:
    """Make the default append-only output unique to a model configuration."""
    safe = re.sub(r'[^A-Za-z0-9._-]+', '-', f'{model}-{reasoning_effort or "default"}').strip('-')
    prefix = (f'{queue_label}-' if queue_label else
              f'pilot-{pilot_size}-' if pilot_size is not None else '')
    return f'paws-repairs-{prefix}{safe}.jsonl'


def is_accepted(judgment: dict[str, Any] | None) -> bool:
    return bool(judgment and judgment.get('meaning_preserved', {}).get('value') is True
                and judgment.get('reference_usable', {}).get('value') is True)


def repair_summary(queue: list[dict[str, Any]], records: list[dict[str, Any]], *, threshold: float) -> dict[str, Any]:
    """Summarize append-only attempts, choosing the first accepted row per parent."""
    parents = {row['record_id']: row for row in queue}
    relevant = [row for row in records if row.get('parent_record_id') in parents]
    accepted: dict[str, dict[str, Any]] = {}
    successful_attempts: dict[str, set[int]] = defaultdict(set)
    status_counts = Counter()
    for row in relevant:
        status_counts[row.get('status', 'unknown')] += 1
        if row.get('status') == 'ok':
            successful_attempts[row['parent_record_id']].add(int(row.get('attempt', 0)))
            if is_accepted(row.get('jev_judgment')):
                old = accepted.get(row['parent_record_id'])
                if old is None or row['attempt'] < old['attempt']:
                    accepted[row['parent_record_id']] = row
    explicit_failures = sum(1 for parent in parents if parent not in accepted
                            and successful_attempts[parent] >= {1, 2})
    pv = Counter(row.get('jev_judgment', {}).get('pv_handling', {}).get('value')
                 for row in accepted.values())
    pv.pop(None, None)
    review_flagged = sum(
        isinstance(row.get('jev_judgment', {}).get('uncalibrated_confidence'), (int, float))
        and row['jev_judgment']['uncalibrated_confidence'] < threshold
        for row in accepted.values()
    )
    report: dict[str, Any] = {
        'queue_count': len(queue), 'completed_count': len(accepted) + explicit_failures,
        'accepted_count': len(accepted),
        'first_attempt_accepted': sum(row['attempt'] == 1 for row in accepted.values()),
        'second_attempt_accepted': sum(row['attempt'] == 2 for row in accepted.values()),
        'explicit_failures': explicit_failures,
        # Retain historical errors for auditability, while separating them from errors
        # that still prevent a parent from reaching a terminal outcome.
        'api_errors': status_counts['generation_error'], 'jev_errors': status_counts['jev_error'],
        'unresolved_api_errors': sum(parent not in accepted and not successful_attempts[parent]
                                     and any(row.get('parent_record_id') == parent and row.get('status') == 'generation_error'
                                             for row in relevant) for parent in parents),
        'unresolved_jev_errors': sum(parent not in accepted and not successful_attempts[parent]
                                     and any(row.get('parent_record_id') == parent and row.get('status') == 'jev_error'
                                             for row in relevant) for parent in parents),
        'accepted_with_numeric_confidence': sum(
            isinstance(row.get('jev_judgment', {}).get('uncalibrated_confidence'), (int, float))
            for row in accepted.values()),
        'review_flagged_count': review_flagged, 'review_threshold': threshold,
        'accepted_pv_handling': dict(sorted(pv.items())),
    }
    for dimension, key in (('baseline_failure_stratum', '_failure_stratum'), ('source_sets', '_source_set')):
        groups: dict[str, Any] = {}
        for value in sorted({row[key] for row in queue}):
            ids = {row['record_id'] for row in queue if row[key] == value}
            groups[value] = repair_summary([parents[parent] for parent in ids],
                                           [row for row in relevant if row.get('parent_record_id') in ids],
                                           threshold=threshold) if False else None
        # Avoid recursive reports: report the compact outcome counts per group.
        for value in groups:
            ids = {row['record_id'] for row in queue if row[key] == value}
            accepted_n = sum(parent in accepted for parent in ids)
            failed_n = sum(parent not in accepted and successful_attempts[parent] >= {1, 2} for parent in ids)
            groups[value] = {'queue_count': len(ids), 'accepted_count': accepted_n,
                             'explicit_failures': failed_n, 'completed_count': accepted_n + failed_n}
        report[dimension] = groups
    return report


def markdown_summary(report: dict[str, Any], *, title: str = 'PAWS repair run summary') -> str:
    lines = [f'# {title}', '',
             f"- Queue/completed: {report['queue_count']} / {report['completed_count']}",
             f"- Accepted: {report['accepted_count']} (first attempt: {report['first_attempt_accepted']}; second: {report['second_attempt_accepted']})",
             f"- Explicit failures after two attempts: {report['explicit_failures']}",
             (f"- Preserved API/Jev errors: {report['api_errors']} / {report['jev_errors']}; "
              f"unresolved: {report['unresolved_api_errors']} / {report['unresolved_jev_errors']}"),
             f"- Review flags (< {report['review_threshold']:.2f}): {report['review_flagged_count']}", '',
             '## Accepted PV handling', '']
    lines.extend(f'- {name}: {count}' for name, count in report['accepted_pv_handling'].items())
    for label, groups in (('Baseline failure stratum', report['baseline_failure_stratum']),
                          ('Source set', report['source_sets'])):
        lines.extend(['', f'## {label}', '', '| Group | Queue | Accepted | Explicit failures |',
                      '| --- | ---: | ---: | ---: |'])
        lines.extend(f"| {name} | {value['queue_count']} | {value['accepted_count']} | {value['explicit_failures']} |"
                     for name, value in groups.items())
    return '\n'.join(lines) + '\n'


def generate_candidate(model: str, source_sentence: str, reasoning_effort: str | None) -> tuple[str, str | None, Any]:
    """Call Responses once; kept small so tests can replace it with a fake."""
    import openai
    client = openai.OpenAI()
    kwargs: dict[str, Any] = {'model': model, 'input': f'{REPAIR_PROMPT}\n\n{source_sentence}'}
    if reasoning_effort is not None:
        kwargs['reasoning'] = {'effort': reasoning_effort}
    response = client.responses.create(**kwargs)
    candidate = (getattr(response, 'output_text', '') or '').strip()
    if not candidate:
        raise RuntimeError('OpenAI response contained no text')
    usage = getattr(response, 'usage', None)
    return candidate, getattr(response, 'id', None), usage.model_dump() if usage else None


def attempt_record(parent: dict[str, Any], *, attempt: int, model: str, reasoning_effort: str | None,
                   jev_judge: Any, generator: Callable[[str, str, str | None], tuple[str, str | None, Any]] = generate_candidate,
                   candidate: str | None = None, response_id: str | None = None, usage: Any = None) -> dict[str, Any]:
    """Generate then immediately validate one candidate, preserving either error."""
    now = time.time()
    common = {'parent_record_id': parent['record_id'], 'source_sentence': parent['source_sentence'],
              'original_reference_sentence': parent['reference_sentence'], 'target_pv': parent['target_pv'],
              'target_pv_lemma': parent.get('target_pv_lemma'), 'attempt': attempt, 'model': model,
              'generation_config': {'reasoning_effort': reasoning_effort}, 'prompt': REPAIR_PROMPT,
              'prompt_sha256': prompt_hash(), 'baseline_failure_stratum': parent['_failure_stratum'],
              'source_set': parent['_source_set'], 'created_unix': now}
    if candidate is None:
        try:
            candidate, response_id, usage = generator(model, parent['source_sentence'], reasoning_effort)
        except Exception as error:
            return {**common, 'status': 'generation_error', 'generation_error': str(error)[:500]}
    record = {**common, 'candidate_reference_sentence': candidate, 'response_id': response_id,
              'usage': usage, 'generation_status': 'ok'}
    try:
        validation_row = {**parent, 'reference_sentence': candidate}
        candidate_sha256 = hashlib.sha256(candidate.encode('utf-8')).hexdigest()
        judgment = jev_judge.judge(
            validation_row,
            idempotency_key=f"paws-repair-{parent['record_id']}-{attempt}-{candidate_sha256}-{getattr(jev_judge, 'model', 'jev')}",
        )
    except Exception as error:
        return {**record, 'status': 'jev_error', 'jev_error': str(error)[:500]}
    confidence = judgment.get('uncalibrated_confidence')
    return {**record, 'status': 'ok', 'jev_model': getattr(jev_judge, 'model', None),
            'jev_judgment': judgment, 'accepted': is_accepted(judgment),
            'review_flag': bool(isinstance(confidence, (int, float)) and confidence < .70),
            'validated_unix': time.time()}

