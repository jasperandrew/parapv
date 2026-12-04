"""Shared source-only generation, Jev validation, and final materialization.

No PAWS repair strata or invented original references are used here. Prepared
sources from MAGPIE and Tu & Roth can use the same runner and final schema.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from integration_io import (append_event, bind_manifest, digest, directory_lock,
                            read_events, write_json, write_jsonl)
from paws_judge import (JEV_QUESTIONS, JevJudge, read_jsonl,
                        source_file_sha256)
from paws_repair import REPAIR_PROMPT, generate_candidate, is_accepted, prompt_hash


def read_sources(path: Path) -> list[dict]:
    rows = read_jsonl(path)
    ids = set()
    for row in rows:
        for field in ('record_id', 'dataset_source', 'source_sentence', 'target_pv', 'target_pv_lemma'):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f'missing prepared source field: {field}')
        if row['record_id'] in ids:
            raise ValueError(f'duplicate source ID: {row["record_id"]}')
        ids.add(row['record_id'])
    return sorted(rows, key=lambda row: row['record_id'])


def run_configuration(source_path: Path, *, model='gpt-6.1-terra', reasoning_effort='none',
                      jev_model=JevJudge.model, jev_endpoint=JevJudge.endpoint) -> dict:
    return {
        'kind': 'source-reference-generation-v1',
        'input_sha256': source_file_sha256(source_path),
        'model': model, 'reasoning_effort': reasoning_effort,
        'prompt': REPAIR_PROMPT, 'prompt_sha256': prompt_hash(),
        'judge': 'jev', 'jev_model': jev_model, 'jev_endpoint': jev_endpoint,
        'judge_questions_sha256': digest(JEV_QUESTIONS),
        'implementation_sha256': {name: source_file_sha256(Path(__file__).with_name(name))
                                 for name in ('source_references.py', 'paws_judge.py', 'paws_repair.py')},
        'max_completed_attempts': 2, 'review_threshold': .70,
        'acceptance': 'meaning_preserved.value and reference_usable.value',
    }


def source_state(events: list[dict]) -> tuple[dict | None, int, dict | None]:
    completed = {}
    for event in events:
        if event['status'] == 'ok':
            completed.setdefault(event['attempt'], event)
    for attempt in sorted(completed):
        if is_accepted(completed[attempt].get('jev_judgment')):
            return completed[attempt], attempt, None
    attempt = 1
    while attempt in completed:
        attempt += 1
    pending = next((event for event in reversed(events)
                    if event['attempt'] == attempt and event['status'] in {'generated', 'jev_error'}), None)
    return None, attempt, pending


def generation_summary(sources: list[dict], events: list[dict]) -> dict:
    grouped = defaultdict(list)
    for event in events:
        grouped[event['parent_record_id']].append(event)
    counts = Counter()
    for row in sources:
        history = grouped[row['record_id']]
        accepted, attempt, _ = source_state(history)
        state = 'accepted' if accepted else 'exhausted' if attempt > 2 else 'pending'
        counts[state] += 1
        if state == 'pending' and history and history[-1]['status'] in {'generation_error', 'jev_error'}:
            counts['unresolved_errors'] += 1
    return {'total': len(sources), 'completed': counts['accepted'] + counts['exhausted'],
            **{key: counts[key] for key in ('accepted', 'exhausted', 'pending', 'unresolved_errors')},
            'error_events': dict(Counter(e['status'] for e in events if e['status'].endswith('_error')))}


def validate_events(events: list[dict], sources: list[dict], config: dict) -> None:
    """Prevent mixing logs from different source/configuration namespaces."""
    ids = {source['record_id'] for source in sources}
    signature = digest(config)
    for event in events:
        if (event.get('configuration_sha256') != signature
                or event.get('parent_record_id') not in ids
                or type(event.get('attempt')) is not int or event['attempt'] not in {1, 2}
                or event.get('status') not in {'generated', 'generation_error', 'jev_error', 'ok'}):
            raise ValueError('incompatible or malformed attempt log')
        if event['status'] != 'generation_error' and not event.get('candidate_reference_sentence'):
            raise ValueError('attempt log missing saved candidate')
        if event['status'] == 'ok' and any(
                type(event.get('jev_judgment', {}).get(field, {}).get('value')) is not bool
                for field in ('meaning_preserved', 'reference_usable')):
            raise ValueError('completed attempt log missing Jev boolean decisions')


def execute_generation(source_path: Path, run_dir: Path, *, config: dict | None = None,
                       run=False, limit: int | None = None, judge_factory=None,
                       generator=generate_candidate, on_progress=None) -> dict:
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive')
    sources = read_sources(source_path)
    config = config or run_configuration(source_path)
    if config['input_sha256'] != source_file_sha256(source_path):
        raise ValueError('configuration input hash mismatch')
    scope = sources if limit is None else sources[:limit]
    manifest_path, log_path = run_dir / 'run-config.json', run_dir / 'attempts.jsonl'
    if not manifest_path.exists() and log_path.exists():
        raise ValueError('attempt log exists without its configuration manifest')
    if not run:
        bind_manifest(manifest_path, config, create=False)
        events = read_events(log_path)
        validate_events(events, sources, config)
        return {**generation_summary(sources, events), 'selected_count': len(scope),
                'network_calls': 0, 'preview': True, 'configuration': config}
    if judge_factory is None:
        raise ValueError('judge_factory required for execution')
    with directory_lock(run_dir):
        bind_manifest(manifest_path, config)
        events = read_events(log_path, recover=True)
        validate_events(events, sources, config)
        read_events(run_dir / 'scopes.jsonl', recover=True)
        append_event(run_dir / 'scopes.jsonl', {
            'created_unix': time.time(), 'limit': limit,
            'selected_parent_ids': [row['record_id'] for row in scope]})
        grouped = defaultdict(list)
        for event in events:
            grouped[event['parent_record_id']].append(event)
        judge = None
        def save(event):
            append_event(log_path, event)
            events.append(event)
            grouped[event['parent_record_id']].append(event)
        for source in scope:
            while True:
                accepted, attempt, pending = source_state(grouped[source['record_id']])
                if accepted or attempt > 2:
                    break
                if judge is None:
                    judge = judge_factory()
                    if (getattr(judge, 'model', None) != config['jev_model']
                            or getattr(judge, 'endpoint', config['jev_endpoint']) != config['jev_endpoint']):
                        raise ValueError('judge does not match bound configuration')
                common = {
                    'parent_record_id': source['record_id'], 'attempt': attempt,
                    'model': config['model'],
                    'generation_config': {'reasoning_effort': config['reasoning_effort']},
                    'prompt': config['prompt'], 'prompt_sha256': config['prompt_sha256'],
                    'configuration_sha256': digest(config), 'created_unix': time.time(),
                }
                if pending:
                    generated = {**pending, **common}
                else:
                    try:
                        candidate, response_id, usage = generator(
                            config['model'], source['source_sentence'], config['reasoning_effort'])
                        if not isinstance(candidate, str) or not candidate.strip():
                            raise ValueError('generator returned an empty reference')
                    except Exception as exc:
                        save({**common, 'status': 'generation_error', 'error': str(exc)[:1000]})
                        break
                    generated = {**common, 'status': 'generated',
                                 'candidate_reference_sentence': candidate,
                                 'response_id': response_id, 'usage': usage}
                    save(generated)
                try:
                    # Only the target and sentence pair are exposed to Jev;
                    # MAGPIE labels/context remain provenance.
                    validation = {key: source[key] for key in (
                        'record_id', 'source_sentence', 'target_pv', 'target_pv_lemma')}
                    validation['reference_sentence'] = generated['candidate_reference_sentence']
                    key = digest({'configuration': config, 'parent': source['record_id'],
                                  'attempt': attempt, 'candidate': validation['reference_sentence']})
                    judgment = judge.judge(validation, idempotency_key=f'source-reference-{key}')
                    for field in ('meaning_preserved', 'reference_usable'):
                        if type(judgment.get(field, {}).get('value')) is not bool:
                            raise ValueError(f'Jev omitted boolean {field}')
                except Exception as exc:
                    save({**generated, 'status': 'jev_error', 'error': str(exc)[:1000]})
                    break
                # Strip an old judge error on successful saved-candidate retry.
                generated.pop('error', None)
                save({**generated, 'status': 'ok', 'jev_model': config['jev_model'],
                      'jev_judgment': judgment, 'accepted': is_accepted(judgment),
                      'validated_unix': time.time()})
            if on_progress:
                on_progress(generation_summary(sources, events))
        summary = generation_summary(sources, events)
        write_json(run_dir / 'summary.json', summary)
        return summary


def materialize_sources(sources: list[dict], events: list[dict]) -> tuple[list[dict], list[dict]]:
    grouped = defaultdict(list)
    for event in events:
        grouped[event['parent_record_id']].append(event)
    final, unresolved = [], []
    for source in sources:
        accepted, attempt, pending = source_state(grouped[source['record_id']])
        if accepted is None:
            unresolved.append({**source, 'resolution_status': 'exhausted' if attempt > 2 else 'pending',
                               'next_attempt': attempt if attempt <= 2 else None,
                               'saved_candidate': pending,
                               'last_event': grouped[source['record_id']][-1] if grouped[source['record_id']] else None})
            continue
        judgment = accepted['jev_judgment']
        confidence = judgment.get('uncalibrated_confidence')
        final.append({
            'parent_record_id': source['record_id'], 'dataset_source': source['dataset_source'],
            'final_source': 'generated_reference', 'source_sentence': source['source_sentence'],
            'target_pv': source['target_pv'], 'target_pv_lemma': source['target_pv_lemma'],
            'original_reference_sentence': None, 'selected_reference_sentence': accepted['candidate_reference_sentence'],
            'repair_attempt': None, 'reference_generation_attempt': accepted['attempt'],
            'generation_model': accepted['model'], 'generation_config': accepted['generation_config'],
            'generation_response_id': accepted.get('response_id'), 'generation_usage': accepted.get('usage'),
            'generation_prompt_sha256': accepted['prompt_sha256'],
            'generation_configuration_sha256': accepted['configuration_sha256'],
            'jev_model': accepted.get('jev_model'), 'jev_judgment': judgment,
            'uncalibrated_confidence': confidence,
            'review_flag': isinstance(confidence, (int, float)) and confidence < .70,
            'provenance': source.get('provenance', {}),
        })
    return sorted(final, key=lambda r: r['parent_record_id']), unresolved


def materialize_run(source_path: Path, run_dir: Path, output: Path, unresolved: Path) -> dict:
    outputs = (output, unresolved, output.with_suffix('.report.json'))
    protected = {source_path.resolve(), *(p.resolve() for p in run_dir.iterdir() if p.is_file())}
    if len({p.resolve() for p in outputs}) != len(outputs) or any(p.resolve() in protected for p in outputs):
        raise ValueError('materialization outputs must be distinct and must not overwrite inputs or run files')
    config = json.loads((run_dir / 'run-config.json').read_text(encoding='utf-8'))
    expected = run_configuration(source_path, model=config['model'], reasoning_effort=config['reasoning_effort'],
                                 jev_model=config['jev_model'], jev_endpoint=config['jev_endpoint'])
    bind_manifest(run_dir / 'run-config.json', expected, create=False)
    sources = read_sources(source_path)
    events = read_events(run_dir / 'attempts.jsonl')
    validate_events(events, sources, config)
    final, pending = materialize_sources(sources, events)
    write_jsonl(output, final)
    write_jsonl(unresolved, pending)
    report = {'description': 'Generated and Jev-validated references; original source annotations preserved.',
              'accepted': len(final), 'unresolved': len(pending), 'configuration': config,
              'attempts_sha256': source_file_sha256(run_dir / 'attempts.jsonl')
              if (run_dir / 'attempts.jsonl').exists() else None,
              'output_sha256': source_file_sha256(output)}
    write_json(output.with_suffix('.report.json'), report)
    return report
