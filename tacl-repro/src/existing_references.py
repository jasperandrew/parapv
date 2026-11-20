"""Validate corpus-provided references with Jev; never generate replacements."""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from integration_io import append_event, bind_manifest, digest, directory_lock, read_events, write_json, write_jsonl
from paws_judge import JEV_QUESTIONS, JevJudge, source_file_sha256
from paws_repair import is_accepted
from source_references import read_sources


def read_references(path: Path) -> list[dict]:
    rows = read_sources(path)
    for row in rows:
        reference = row.get('reference_sentence')
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f'missing corpus reference_sentence: {row["record_id"]}')
    return rows


def validation_configuration(path: Path, *, jev_model=JevJudge.model, jev_endpoint=JevJudge.endpoint) -> dict:
    return {
        'kind': 'existing-reference-validation-v1', 'input_sha256': source_file_sha256(path),
        'judge': 'jev', 'jev_model': jev_model, 'jev_endpoint': jev_endpoint,
        'judge_questions_sha256': digest(JEV_QUESTIONS),
        'implementation_sha256': {name: source_file_sha256(Path(__file__).with_name(name))
                                 for name in ('existing_references.py', 'source_references.py',
                                              'paws_judge.py', 'paws_repair.py', 'integration_io.py')},
        'acceptance': 'meaning_preserved.value and reference_usable.value',
        'reference_policy': 'validate the exact supplied reference; no generation or automatic repair',
        'review_threshold': .70,
    }


def validate_events(events: list[dict], rows: list[dict], config: dict) -> dict[str, dict]:
    indexed = {row['record_id']: row for row in rows}
    completed = {}
    for event in events:
        if (not isinstance(event, dict) or event.get('parent_record_id') not in indexed
                or event.get('configuration_sha256') != digest(config)
                or event.get('status') not in {'ok', 'jev_error'}
                or event.get('jev_model') != config['jev_model']):
            raise ValueError('incompatible or malformed reference-validation log')
        identifier = event['parent_record_id']
        row = indexed[identifier]
        for field in ('source_sentence', 'reference_sentence', 'target_pv', 'target_pv_lemma'):
            if event.get(field) != row[field]:
                raise ValueError(f'validation log disagrees with prepared pair: {identifier}')
        if identifier in completed:
            raise ValueError(f'validation event follows a completed judgment: {identifier}')
        if event['status'] == 'ok':
            judgment = event.get('jev_judgment')
            if (not isinstance(judgment, dict)
                    or any(not isinstance(judgment.get(field), dict)
                           or type(judgment[field].get('value')) is not bool
                           for field in ('meaning_preserved', 'reference_usable'))):
                raise ValueError('validation log missing Jev boolean decisions')
            if type(event.get('accepted')) is not bool or event['accepted'] != is_accepted(judgment):
                raise ValueError('validation log acceptance disagrees with Jev decisions')
            completed[identifier] = event
    return completed


def validation_summary(rows: list[dict], events: list[dict], completed: dict[str, dict]) -> dict:
    latest = {event['parent_record_id']: event for event in events}
    accepted = sum(event['accepted'] for event in completed.values())
    return {
        'total': len(rows), 'completed': len(completed), 'accepted': accepted,
        'rejected': len(completed) - accepted, 'pending': len(rows) - len(completed),
        'unresolved_errors': sum(identifier not in completed and event['status'] == 'jev_error'
                                 for identifier, event in latest.items()),
        'error_events': dict(Counter(event['status'] for event in events if event['status'] == 'jev_error')),
    }


def execute_validation(path: Path, run_dir: Path, *, config: dict | None = None,
                       run=False, limit: int | None = None, judge_factory=None, on_progress=None) -> dict:
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive')
    rows = read_references(path)
    config = config or validation_configuration(path)
    expected = validation_configuration(path, jev_model=config['jev_model'], jev_endpoint=config['jev_endpoint'])
    if config != expected:
        raise ValueError('incompatible validation configuration')
    selected = rows if limit is None else rows[:limit]
    manifest_path, log_path = run_dir / 'run-config.json', run_dir / 'judgments.jsonl'
    if log_path.exists() and not manifest_path.exists():
        raise ValueError('validation log exists without its configuration manifest')
    if not run:
        bind_manifest(manifest_path, config, create=False)
        events = read_events(log_path)
        completed = validate_events(events, rows, config)
        return {**validation_summary(rows, events, completed), 'preview': True,
                'selected_count': len(selected), 'network_calls': 0, 'configuration': config}
    if judge_factory is None:
        raise ValueError('judge_factory required for execution')
    with directory_lock(run_dir):
        bind_manifest(manifest_path, config)
        events = read_events(log_path, recover=True)
        completed = validate_events(events, rows, config)
        read_events(run_dir / 'scopes.jsonl', recover=True)
        append_event(run_dir / 'scopes.jsonl', {
            'created_unix': time.time(), 'limit': limit,
            'selected_parent_ids': [row['record_id'] for row in selected]})
        judge = None
        for row in selected:
            if row['record_id'] in completed:
                continue
            if judge is None:
                judge = judge_factory()
                if (getattr(judge, 'model', None) != config['jev_model']
                        or getattr(judge, 'endpoint', config['jev_endpoint']) != config['jev_endpoint']):
                    raise ValueError('judge does not match bound validation configuration')
            pair = {field: row[field] for field in ('record_id', 'source_sentence', 'reference_sentence',
                                                   'target_pv', 'target_pv_lemma')}
            common = {**{key: value for key, value in pair.items() if key != 'record_id'},
                      'parent_record_id': row['record_id'], 'configuration_sha256': digest(config),
                      'jev_model': config['jev_model'], 'created_unix': time.time()}
            key = digest({'configuration': config, 'parent_record_id': row['record_id'],
                          'reference_sentence': row['reference_sentence']})
            try:
                judgment = judge.judge(pair, idempotency_key=f'existing-reference-{key}')
                if (not isinstance(judgment, dict)
                        or any(not isinstance(judgment.get(field), dict)
                               or type(judgment[field].get('value')) is not bool
                               for field in ('meaning_preserved', 'reference_usable'))):
                    raise ValueError('Jev omitted boolean decisions')
                event = {**common, 'status': 'ok', 'jev_judgment': judgment,
                         'accepted': is_accepted(judgment)}
            except Exception as exc:
                event = {**common, 'status': 'jev_error', 'error': str(exc)[:1000]}
            append_event(log_path, event)
            events.append(event)
            if event['status'] == 'ok':
                completed[row['record_id']] = event
            if on_progress:
                on_progress(validation_summary(rows, events, completed))
        summary = validation_summary(rows, events, completed)
        write_json(run_dir / 'summary.json', summary)
        return summary


def materialize_validation_run(path: Path, run_dir: Path, output: Path, unresolved: Path) -> dict:
    outputs = (output, unresolved, output.with_suffix('.report.json'))
    protected = {path.resolve(), *(p.resolve() for p in run_dir.iterdir() if p.is_file())}
    if len({p.resolve() for p in outputs}) != len(outputs) or any(p.resolve() in protected for p in outputs):
        raise ValueError('materialization outputs must be distinct and must not overwrite inputs or run files')
    config = json.loads((run_dir / 'run-config.json').read_text(encoding='utf-8'))
    if config.get('kind') != 'existing-reference-validation-v1':
        raise ValueError('requires an existing-reference validation run, not a generation run')
    expected = validation_configuration(path, jev_model=config['jev_model'], jev_endpoint=config['jev_endpoint'])
    bind_manifest(run_dir / 'run-config.json', expected, create=False)
    rows = read_references(path)
    events = read_events(run_dir / 'judgments.jsonl')
    completed = validate_events(events, rows, config)
    latest = {event['parent_record_id']: event for event in events}
    final, pending = [], []
    for row in rows:
        event = completed.get(row['record_id'])
        if event is None or not event['accepted']:
            pending.append({**row, 'resolution_status': 'rejected' if event else 'pending',
                            'last_event': latest.get(row['record_id'])})
            continue
        judgment = event['jev_judgment']
        confidence = judgment.get('uncalibrated_confidence')
        final.append({
            'parent_record_id': row['record_id'], 'dataset_source': row['dataset_source'],
            'final_source': 'original', 'source_sentence': row['source_sentence'],
            'target_pv': row['target_pv'], 'target_pv_lemma': row['target_pv_lemma'],
            'original_reference_sentence': row['reference_sentence'],
            'selected_reference_sentence': row['reference_sentence'],
            'repair_attempt': None, 'reference_generation_attempt': None,
            'generation_model': None, 'generation_config': None,
            'generation_response_id': None, 'generation_usage': None,
            'jev_model': event['jev_model'], 'jev_judgment': judgment,
            'uncalibrated_confidence': confidence,
            'review_flag': isinstance(confidence, (int, float)) and confidence < .70,
            'validation_configuration_sha256': digest(config), 'provenance': row.get('provenance', {}),
        })
    write_jsonl(output, final)
    write_jsonl(unresolved, pending)
    log = run_dir / 'judgments.jsonl'
    report = {**validation_summary(rows, events, completed), 'unresolved': len(pending),
              'description': 'Corpus-provided references accepted by Jev; human review pending.',
              'configuration': config, 'judgments_sha256': source_file_sha256(log) if log.exists() else None,
              'output_sha256': source_file_sha256(output)}
    write_json(output.with_suffix('.report.json'), report)
    return report
