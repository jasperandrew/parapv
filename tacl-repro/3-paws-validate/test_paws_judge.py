from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from paws_judge import (
    confidence_audit_sample,
    criterion_confidence,
    derived_decision,
    development_report,
    judgment_confidence,
    pool_rows,
)


def test_derived_decision_requires_all_three_criteria():
    result = {
        'meaning_preserved': {'value': True, 'probability': 0.92},
        'reference_usable': {'value': True, 'probability': 0.88},
        'pv_handling': {'value': 'head_only', 'probability': 0.91},
    }
    assert derived_decision(result) == {'task_eligible': False, 'uncalibrated_confidence': 0.88}


def test_confidence_audit_spans_low_and_high_confidence():
    rows = [
        {'record_id': str(i), 'status': 'ok',
         'judgment': {'uncalibrated_confidence': i / 99}}
        for i in range(100)
    ]
    sample = confidence_audit_sample(rows, size=10, seed=1)
    confidences = [row['judgment']['uncalibrated_confidence'] for row in sample]
    assert len(sample) == 10
    assert min(confidences) < 0.1
    assert max(confidences) > 0.9


def test_jev_confidence_uses_the_selected_no_label():
    judgment = {
        'raw': {'answers': {
            'meaning_preserved': {'noul': 0.02},
            'reference_usable': {'noul': 0.95},
            'pv_handling': {
                'choice': 'other_equivalent',
                'probabilities': {'other_equivalent': 0.90},
            },
        }},
    }
    assert judgment_confidence(judgment) == 0.90
    assert criterion_confidence(judgment, 'meaning_preserved') == 0.98


def test_development_report_uses_balanced_accuracy():
    results = [
        {'status': 'ok', 'human': {'meaning_preserved': '1', 'paraphrase_type': '2'},
         'judgment': {'meaning_preserved': {'value': True}, 'pv_handling': {'value': 'other_equivalent'},
                      'uncalibrated_confidence': .9}},
        {'status': 'ok', 'human': {'meaning_preserved': '0', 'paraphrase_type': '1'},
         'judgment': {'meaning_preserved': {'value': True}, 'pv_handling': {'value': 'head_only'},
                      'uncalibrated_confidence': .6}},
    ]
    report = development_report(results)
    assert report['semantic_accuracy'] == .5
    assert report['semantic_balanced_accuracy'] == .5
    assert report['pv_type_accuracy'] == 1.0


def test_pool_rows_all_preserves_every_source_set():
    rows = [{'record_id': 'unlabeled_final:train:1'}, {'record_id': 'labeled_final:test:2'}]
    assert pool_rows(rows, 'all') == rows
