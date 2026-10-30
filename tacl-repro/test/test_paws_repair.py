from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from paws_repair import (attempt_record, followup_queue, output_filename, pilot_sample, repair_summary,
                         write_or_validate_manifest)


def parent(record_id: str, stratum: str, source: str) -> dict:
    return {
        'record_id': record_id, 'source_sentence': 'The source sentence.',
        'reference_sentence': 'The old reference.', 'target_pv': 'take off',
        '_failure_stratum': stratum, '_source_set': source,
    }


def queue() -> list[dict]:
    sizes = {'meaning_only': 1329, 'meaning_and_usability': 451, 'usability_only': 33}
    return [parent(f'{source}:{stratum}:{index:04}', stratum, source)
            for stratum, size in sizes.items()
            for index in range(size)
            for source in (['a'] if index < size * 2 // 3 else ['b'])]


def test_pilot_has_stable_73_25_2_quotas_and_reproducible_selection():
    rows = queue()
    first, allocation = pilot_sample(rows, size=100, seed=7)
    second, _ = pilot_sample(rows, size=100, seed=7)
    assert allocation['stratum_quotas'] == {
        'meaning_only': 73, 'meaning_and_usability': 25, 'usability_only': 2,
    }
    assert [row['record_id'] for row in first] == [row['record_id'] for row in second]
    assert sum(allocation['source_set_quotas']['meaning_only'].values()) == 73
    assert sum(allocation['source_set_quotas']['meaning_and_usability'].values()) == 25
    assert sum(allocation['source_set_quotas']['usability_only'].values()) == 2


def test_manifest_reuses_and_rejects_changed_source_or_parent_ids(tmp_path: Path):
    rows = queue()
    manifest = tmp_path / 'pilot.json'
    selected, saved, reused = write_or_validate_manifest(
        manifest, rows, size=100, seed=7, source_results_sha256='one', threshold=.7)
    assert not reused and saved['selected_parent_ids'] == [row['record_id'] for row in selected]
    _, _, reused = write_or_validate_manifest(
        manifest, rows, size=100, seed=7, source_results_sha256='one', threshold=.7)
    assert reused
    with pytest.raises(ValueError, match='source_results_sha256'):
        write_or_validate_manifest(manifest, rows, size=100, seed=7,
                                   source_results_sha256='two', threshold=.7)
    changed = rows[1:]
    with pytest.raises(ValueError, match='queue_size|selected_parent_ids'):
        write_or_validate_manifest(manifest, changed, size=100, seed=7,
                                   source_results_sha256='one', threshold=.7)


def test_attempt_records_errors_and_neutral_prompt_without_old_reference():
    row = parent('a:meaning_only:1', 'meaning_only', 'a')

    class Judge:
        model = 'jev-1.13.0'
        def judge(self, value, **_):
            assert value['reference_sentence'] == 'New sentence.'
            return {'meaning_preserved': {'value': True}, 'reference_usable': {'value': True},
                    'pv_handling': {'value': 'head_only'}, 'uncalibrated_confidence': .69}

    record = attempt_record(row, attempt=1, model='gpt-x', reasoning_effort='none', jev_judge=Judge(),
                            generator=lambda *_: ('New sentence.', 'resp_1', {'output_tokens': 3}))
    assert record['status'] == 'ok' and record['accepted'] and record['review_flag']
    assert record['prompt'] == 'Paraphrase the following sentence. Return only the paraphrase.'
    assert 'old reference' not in record['prompt'].lower()
    error = attempt_record(row, attempt=1, model='gpt-x', reasoning_effort=None, jev_judge=Judge(),
                           generator=lambda *_: (_ for _ in ()).throw(RuntimeError('network unavailable')))
    assert error['status'] == 'generation_error' and 'network unavailable' in error['generation_error']


def test_summary_has_attempts_errors_and_pilot_breakdowns():
    rows = [parent('a:1', 'meaning_only', 'a'), parent('b:2', 'usability_only', 'b')]
    accepted = {'parent_record_id': 'a:1', 'attempt': 1, 'status': 'ok',
                'jev_judgment': {'meaning_preserved': {'value': True}, 'reference_usable': {'value': True},
                                 'pv_handling': {'value': 'retained'}, 'uncalibrated_confidence': .6}}
    failed1 = {'parent_record_id': 'b:2', 'attempt': 1, 'status': 'ok',
               'jev_judgment': {'meaning_preserved': {'value': False}, 'reference_usable': {'value': True}}}
    failed2 = {**failed1, 'attempt': 2}
    report = repair_summary(rows, [accepted, failed1, failed2, {'parent_record_id': 'a:1', 'status': 'generation_error'}], threshold=.7)
    assert report['queue_count'] == 2 and report['first_attempt_accepted'] == 1
    assert report['explicit_failures'] == 1 and report['api_errors'] == 1
    assert report['review_flagged_count'] == 1
    assert report['baseline_failure_stratum']['meaning_only']['accepted_count'] == 1
    assert report['source_sets']['b']['explicit_failures'] == 1


def test_default_output_isolated_by_model_and_reasoning_configuration():
    assert output_filename(pilot_size=100, model='gpt-6.1-terra', reasoning_effort='none') == (
        'paws-repairs-pilot-100-gpt-6.1-terra-none.jsonl')
    assert output_filename(pilot_size=100, model='gpt-6.2-terra', reasoning_effort='none') != output_filename(
        pilot_size=100, model='gpt-6.1-terra', reasoning_effort='none')


def test_followup_queue_combines_exhausted_and_low_confidence_acceptances():
    rows = [parent('a:1', 'meaning_only', 'a'), parent('b:2', 'usability_only', 'b'), parent('c:3', 'meaning_only', 'a')]
    accepted_low = {'parent_record_id': 'a:1', 'attempt': 1, 'status': 'ok',
                    'jev_judgment': {'meaning_preserved': {'value': True}, 'reference_usable': {'value': True},
                                     'uncalibrated_confidence': .69}}
    accepted_high = {**accepted_low, 'parent_record_id': 'b:2',
                     'jev_judgment': {**accepted_low['jev_judgment'], 'uncalibrated_confidence': .9}}
    exhausted = {'parent_record_id': 'c:3', 'attempt': 1, 'status': 'ok',
                 'jev_judgment': {'meaning_preserved': {'value': False}, 'reference_usable': {'value': True}}}
    selected, counts = followup_queue(rows, [accepted_low, accepted_high, exhausted, {**exhausted, 'attempt': 2}], threshold=.7)
    assert [row['record_id'] for row in selected] == ['a:1', 'c:3']
    assert counts == {'exhausted_count': 1, 'low_confidence_count': 1, 'selected_count': 2}
