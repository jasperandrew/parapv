from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from paws_judge import validation_summary


def test_validation_summary_counts_successes_and_failures():
    rows = [
        {'record_id': 'unlabeled_final:train:1', 'target_pv': 'find out', 'status': 'ok',
         'judge': 'jev', 'model': 'jev-1.13.0',
         'judgment': {'meaning_preserved': {'value': True}, 'reference_usable': {'value': True},
                      'pv_handling': {'value': 'other_equivalent'}, 'task_eligible': True,
                      'uncalibrated_confidence': .8}},
        {'record_id': 'labeled_final:test:2', 'status': 'error', 'judge': 'jev',
         'model': 'jev-1.13.0', 'error': 'busy'},
    ]
    report = validation_summary(rows)
    assert report['records_successful'] == 1
    assert report['records_failed'] == 1
    assert report['task_eligible_n'] == 1
    assert report['criterion_confidence_means']['meaning_preserved'] is None
