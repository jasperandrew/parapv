"""Offline tests for Jev-only validation of exact corpus-provided references."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO / 'src'))
from contribution_merge import merge_contributions
from existing_references import execute_validation, materialize_validation_run, validation_configuration
from integration_io import directory_lock, read_events, write_jsonl
from paws_judge import JevJudge, read_jsonl, source_file_sha256


def pairs(tmp_path, count=1):
    path = tmp_path / 'sources.jsonl'
    write_jsonl(path, [{
        'record_id': f'paraamr:paraamr_small:all:{index}', 'dataset_source': 'paraamr',
        'source_sentence': 'They gave it up.', 'target_pv': 'gave up', 'target_pv_lemma': 'give up',
        'reference_sentence': f'  Original reference {index}.  ',
        'provenance': {'annotation': {'perplexity': 10., 'source_line': index},
                       'orientation': {'source': 'sentence1', 'reference': 'sentence2'}},
    } for index in range(count)])
    return path


def judgment(meaning=True, usable=True, handling='retained', confidence=.6):
    return {'meaning_preserved': {'value': meaning}, 'reference_usable': {'value': usable},
            'pv_handling': {'value': handling}, 'uncalibrated_confidence': confidence,
            'task_eligible': False, 'usage': {'tokens': 3}}


class Judge:
    model, endpoint = JevJudge.model, JevJudge.endpoint
    def __init__(self, outcomes):
        self.outcomes, self.calls, self.keys = iter(outcomes), [], []
    def judge(self, pair, **kwargs):
        self.calls.append(pair)
        self.keys.append(kwargs['idempotency_key'])
        outcome = next(self.outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def test_default_preview_has_no_clients_network_or_output_writes(tmp_path):
    path, run = pairs(tmp_path, 2), tmp_path / 'run'
    report = execute_validation(path, run, limit=1, judge_factory=lambda: pytest.fail('preview'))
    assert report['network_calls'] == 0 and report['preview']
    assert report['total'] == 2 and report['selected_count'] == 1
    assert not run.exists()
    assert 'model' not in report['configuration'] and 'max_completed_attempts' not in report['configuration']


@pytest.mark.parametrize('reference', [None, '', '  ', 1])
def test_corpus_reference_required_without_fallback_generation(tmp_path, reference):
    path = pairs(tmp_path)
    rows = read_jsonl(path)
    rows[0]['reference_sentence'] = reference
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match='missing corpus reference_sentence'):
        execute_validation(path, tmp_path / 'run')


@pytest.mark.parametrize('meaning,usable,handling,accepted', [
    (True, True, 'retained', 1), (True, True, 'head_only', 1),
    (False, True, 'other_equivalent', 0), (True, False, 'other_equivalent', 0),
])
def test_exact_original_reference_acceptance_and_terminal_resume(tmp_path, meaning, usable, handling, accepted):
    path, run = pairs(tmp_path), tmp_path / 'run'
    before = source_file_sha256(path)
    judge = Judge([judgment(meaning, usable, handling)])
    report = execute_validation(path, run, run=True, judge_factory=lambda: judge)
    assert report['accepted'] == accepted and report['rejected'] == 1 - accepted
    assert report['completed'] == 1 and report['pending'] == 0
    assert judge.calls[0]['reference_sentence'] == '  Original reference 0.  '
    assert set(judge.calls[0]) == {'record_id', 'source_sentence', 'reference_sentence', 'target_pv', 'target_pv_lemma'}
    execute_validation(path, run, run=True, judge_factory=lambda: pytest.fail('completed pair must be skipped'))
    assert len(read_events(run / 'judgments.jsonl')) == 1
    assert source_file_sha256(path) == before


def test_service_errors_retry_exact_reference_and_key_and_limited_scope_extends(tmp_path):
    path, run = pairs(tmp_path, 3), tmp_path / 'run'
    first = Judge([RuntimeError('Jev unavailable')])
    report = execute_validation(path, run, run=True, limit=1, judge_factory=lambda: first)
    assert report['completed'] == 0 and report['unresolved_errors'] == 1
    second = Judge([judgment(), judgment(False), judgment()])
    report = execute_validation(path, run, run=True, judge_factory=lambda: second)
    assert (report['accepted'], report['rejected'], report['pending'], report['unresolved_errors']) == (2, 1, 0, 0)
    assert report['error_events'] == {'jev_error': 1}
    assert first.calls[0] == second.calls[0] and first.keys[0] == second.keys[0]
    assert [scope['limit'] for scope in read_events(run / 'scopes.jsonl')] == [1, None]


def test_interrupted_judge_retry_uses_same_key_without_altering_reference(tmp_path):
    path, run = pairs(tmp_path), tmp_path / 'run'
    first = Judge([KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        execute_validation(path, run, run=True, judge_factory=lambda: first)
    second = Judge([judgment()])
    execute_validation(path, run, run=True, judge_factory=lambda: second)
    assert first.keys == second.keys and first.calls == second.calls


@pytest.mark.parametrize('bad', [{}, {'meaning_preserved': {'value': 'yes'}, 'reference_usable': {'value': True}}])
def test_malformed_jev_decisions_remain_retryable(tmp_path, bad):
    path, run = pairs(tmp_path), tmp_path / 'run'
    report = execute_validation(path, run, run=True, judge_factory=lambda: Judge([bad]))
    assert report['unresolved_errors'] == 1 and report['completed'] == 0
    report = execute_validation(path, run, run=True, judge_factory=lambda: Judge([judgment()]))
    assert report['accepted'] == 1 and report['pending'] == 0


@pytest.mark.parametrize('change', ['reference', 'source', 'judge', 'implementation'])
def test_configuration_changes_reject_preview_resume_and_materialization(tmp_path, change):
    path, run = pairs(tmp_path), tmp_path / 'run'
    execute_validation(path, run, run=True, judge_factory=lambda: Judge([judgment()]))
    config = None
    if change in ('reference', 'source'):
        rows = read_jsonl(path)
        rows[0]['reference_sentence' if change == 'reference' else 'source_sentence'] += ' Changed.'
        write_jsonl(path, rows)
    elif change == 'judge':
        config = validation_configuration(path, jev_model='changed')
    else:
        saved = json.loads((run / 'run-config.json').read_text())
        saved['implementation_sha256']['existing_references.py'] = 'changed'
        (run / 'run-config.json').write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='incompatible resume'):
        execute_validation(path, run, config=config)
    with pytest.raises(ValueError, match='incompatible resume'):
        execute_validation(path, run, config=config, run=True, judge_factory=lambda: pytest.fail())
    if change != 'judge':
        with pytest.raises(ValueError, match='incompatible resume'):
            materialize_validation_run(path, run, tmp_path / 'final.jsonl', tmp_path / 'pending.jsonl')


def test_materialization_preserves_originals_and_separates_rejections_errors_and_unseen(tmp_path):
    path, run = pairs(tmp_path, 4), tmp_path / 'run'
    execute_validation(path, run, run=True, limit=3, judge_factory=lambda: Judge([
        judgment(), judgment(False), RuntimeError('unavailable')]))
    final, unresolved = tmp_path / 'final.jsonl', tmp_path / 'unresolved.jsonl'
    report = materialize_validation_run(path, run, final, unresolved)
    assert report['accepted'] == 1 and report['rejected'] == 1 and report['unresolved'] == 3
    assert report['pending'] == 2 and report['unresolved_errors'] == 1
    row = read_jsonl(final)[0]
    assert row['final_source'] == 'original' and row['dataset_source'] == 'paraamr'
    assert row['original_reference_sentence'] == row['selected_reference_sentence'] == '  Original reference 0.  '
    for field in ('generation_model', 'generation_config', 'generation_response_id', 'generation_usage',
                  'reference_generation_attempt', 'repair_attempt'):
        assert row[field] is None
    assert row['provenance'] == read_jsonl(path)[0]['provenance']
    assert row['review_flag'] is True and row['jev_judgment']['task_eligible'] is False
    assert [item['resolution_status'] for item in read_jsonl(unresolved)] == ['rejected', 'pending', 'pending']
    assert read_jsonl(unresolved)[0]['reference_sentence'] == '  Original reference 1.  '
    prior = {**copy.deepcopy(row), 'parent_record_id': 'paws:1', 'dataset_source': 'paws'}
    merged, merge_report = merge_contributions([('paraamr', [row]), ('paws', [prior])])
    assert len(merged) == 2 and merge_report['overlap_pairs'][0]['exact_source_sentences'] == 1
    assert next(item for item in merged if item['dataset_source'] == 'paws') == prior


def test_process_lock_and_output_protection(tmp_path):
    path, run = pairs(tmp_path), tmp_path / 'run'
    with directory_lock(run):
        with pytest.raises(ValueError, match='another process'):
            execute_validation(path, run, run=True, judge_factory=lambda: pytest.fail())
    execute_validation(path, run, run=True, judge_factory=lambda: Judge([judgment()]))
    with pytest.raises(ValueError, match='must not overwrite'):
        materialize_validation_run(path, run, path, tmp_path / 'pending.jsonl')
    with pytest.raises(ValueError, match='must be distinct'):
        materialize_validation_run(path, run, tmp_path / 'same.jsonl', tmp_path / 'same.jsonl')


def test_torn_log_recovery_archives_fragment_and_preserves_completed_judgments(tmp_path):
    path, run = pairs(tmp_path, 2), tmp_path / 'run'
    execute_validation(path, run, run=True, limit=1, judge_factory=lambda: Judge([judgment()]))
    with (run / 'judgments.jsonl').open('ab') as handle:
        handle.write(b'{"interrupted":')
    report = execute_validation(path, run, run=True, judge_factory=lambda: Judge([judgment()]))
    assert report['accepted'] == 2
    assert (run / 'judgments.interrupted-tail').read_bytes() == b'{"interrupted":'


def test_log_requires_manifest_and_matching_reference_and_no_duplicate_verdict(tmp_path):
    path, run = pairs(tmp_path), tmp_path / 'run'
    execute_validation(path, run, run=True, judge_factory=lambda: Judge([judgment()]))
    log = read_events(run / 'judgments.jsonl')
    changed = copy.deepcopy(log)
    changed[0]['reference_sentence'] = 'Wrong reference.'
    write_jsonl(run / 'judgments.jsonl', changed)
    with pytest.raises(ValueError, match='disagrees with prepared pair'):
        execute_validation(path, run)
    write_jsonl(run / 'judgments.jsonl', log + log)
    with pytest.raises(ValueError, match='follows a completed judgment'):
        execute_validation(path, run)
    (run / 'run-config.json').unlink()
    with pytest.raises(ValueError, match='without its configuration manifest'):
        execute_validation(path, run)


def test_empty_input_and_generation_directory_rejection(tmp_path):
    path, run = pairs(tmp_path, 0), tmp_path / 'run'
    report = execute_validation(path, run, run=True, judge_factory=lambda: pytest.fail('no pairs'))
    assert report['total'] == report['accepted'] == 0
    materialize_validation_run(path, run, tmp_path / 'final.jsonl', tmp_path / 'pending.jsonl')
    assert read_jsonl(tmp_path / 'final.jsonl') == []
    config = json.loads((run / 'run-config.json').read_text())
    config['kind'] = 'source-reference-generation-v1'
    (run / 'run-config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError, match='incompatible resume'):
        execute_validation(path, run)
    with pytest.raises(ValueError, match='not a generation run'):
        materialize_validation_run(path, run, tmp_path / 'final.jsonl', tmp_path / 'pending.jsonl')


def test_cli_preview_and_generation_guard_and_materialization_help(tmp_path):
    path, run = pairs(tmp_path), tmp_path / 'run'
    folder = REPRO / '7-dataset-integration'
    result = subprocess.run([sys.executable, str(folder / 'validate-references.py'), str(path),
                             '--run-dir', str(run), '--limit', '1'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['network_calls'] == 0 and not run.exists()
    # Even --run cannot generate a replacement for an input containing a reference.
    result = subprocess.run([sys.executable, str(folder / 'generate-references.py'), str(path),
                             '--run-dir', str(run), '--run'], capture_output=True, text=True)
    assert result.returncode != 0 and 'use validate-references.py' in result.stderr
    assert not run.exists()
    result = subprocess.run([sys.executable, str(folder / 'materialize-validated-references.py'), '--help'],
                            capture_output=True, text=True)
    assert result.returncode == 0 and '--unresolved-output' in result.stdout
