from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from paws_judge import threshold_audit_report, threshold_audit_sample, write_threshold_audit


ANNOTATOR_PATH = Path(__file__).resolve().parents[1] / '3-paws-validate' / 'annotate-validation-audit.py'


def load_annotator():
    spec = importlib.util.spec_from_file_location('annotate_validation_audit', ANNOTATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def judgment(confidence: float, *, meaning: bool = True, usable: bool = True,
             handling: str = 'other_equivalent') -> dict:
    return {
        'meaning_preserved': {'value': meaning, 'probability': confidence},
        'reference_usable': {'value': usable, 'probability': confidence},
        'pv_handling': {'value': handling, 'probability': confidence},
        'task_eligible': meaning and usable and handling == 'other_equivalent',
    }


def row(record_id: str, confidence: float, *, status: str = 'ok') -> dict:
    result = {
        'record_id': record_id, 'judge': 'jev', 'model': 'jev-1.13', 'status': status,
        'source_sentence': f'Source {record_id}', 'reference_sentence': f'Reference {record_id}',
        'target_pv': 'find out',
    }
    if status == 'ok':
        result['judgment'] = judgment(confidence)
    return result


def fixture_rows() -> list[dict]:
    return ([row(f'low:{index:02}', .60 + index / 1000) for index in range(16)]
            + [row(f'high:{index:02}', .70 + index / 1000) for index in range(16)])


def test_threshold_sample_is_balanced_bound_aware_and_deduplicated():
    rows = fixture_rows() + [row('low:00', .95), row('outside', .80)]
    selected = threshold_audit_sample(rows, per_band=15, seed=7)
    assert len(selected) == 30
    assert sum(item['_audit_band'] == '[0.60, 0.70)' for item in selected) == 15
    assert sum(item['_audit_band'] == '[0.70, 0.80)' for item in selected) == 15
    assert 'low:00' not in {item['record_id'] for item in selected}


def test_threshold_sample_fails_when_a_band_is_undersupplied():
    with pytest.raises(ValueError, match='need 15'):
        threshold_audit_sample(fixture_rows()[:14], per_band=15)


def test_threshold_export_hides_model_data_and_writes_manifest(tmp_path: Path):
    public, private, manifest = tmp_path / 'public.csv', tmp_path / 'private.csv', tmp_path / 'manifest.json'
    summary = write_threshold_audit(
        fixture_rows(), public, private, manifest, source_sha256='abc', per_band=15, seed=5,
    )
    with public.open(newline='', encoding='utf-8') as handle:
        public_rows = list(csv.DictReader(handle))
    assert len(public_rows) == 30
    assert set(public_rows[0]) == {
        'opaque_id', 'target_pv', 'source_sentence', 'reference_sentence',
        'meaning_preserved', 'reference_usable', 'pv_handling', 'reviewer', 'notes',
    }
    assert not {'record_id', 'model', 'judge', 'uncalibrated_confidence'} & set(public_rows[0])
    assert json.loads(manifest.read_text())['source_results_sha256'] == 'abc'
    assert summary['selected_counts'] == {'[0.60, 0.70)': 15, '[0.70, 0.80)': 15}


def test_threshold_report_validates_labels_and_separates_bands(tmp_path: Path):
    public = tmp_path / 'public.csv'
    private = tmp_path / 'private.csv'
    rows = fixture_rows()
    write_threshold_audit(rows, public, private, tmp_path / 'manifest.json',
                          source_sha256='abc', per_band=15)
    with public.open(newline='', encoding='utf-8') as handle:
        annotated = list(csv.DictReader(handle))
    fields = list(annotated[0])
    for item in annotated:
        item.update({'meaning_preserved': '1', 'reference_usable': '1',
                     'pv_handling': 'other_equivalent'})
    with public.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(annotated)
    report = threshold_audit_report(public, private, rows)
    assert set(report['bands']) == {'[0.60, 0.70)', '[0.70, 0.80)'}
    assert all(value['sample_n'] == 15 for value in report['bands'].values())
    annotated[0]['pv_handling'] = ''
    with public.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(annotated)
    with pytest.raises(ValueError, match='incomplete or invalid'):
        threshold_audit_report(public, private, rows)


def test_threshold_annotator_advances_after_each_answer(tmp_path: Path, monkeypatch):
    audit = tmp_path / 'audit.csv'
    fields = ('opaque_id', 'target_pv', 'source_sentence', 'reference_sentence',
              'meaning_preserved', 'reference_usable', 'pv_handling', 'reviewer', 'notes')
    with audit.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({'opaque_id': 'opaque', 'target_pv': 'take over',
                         'source_sentence': 'They take over.', 'reference_sentence': 'They assume control.'})
    annotator = load_annotator()
    answers = iter(('d', 'y', 'y'))
    monkeypatch.setattr(annotator, 'read_key', lambda _prompt: next(answers))
    annotator.annotate(audit, audit, 'reviewer')
    with audit.open(newline='', encoding='utf-8') as handle:
        result = next(csv.DictReader(handle))
    assert result['pv_handling'] == 'other_equivalent'
    assert result['meaning_preserved'] == result['reference_usable'] == '1'


def test_threshold_annotator_skips_a_completed_saved_field(tmp_path: Path, monkeypatch):
    audit = tmp_path / 'audit.csv'
    fields = ('opaque_id', 'target_pv', 'source_sentence', 'reference_sentence',
              'meaning_preserved', 'reference_usable', 'pv_handling', 'reviewer', 'notes')
    with audit.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({'opaque_id': 'opaque', 'target_pv': 'take over',
                         'source_sentence': 'They take over.', 'reference_sentence': 'They assume control.',
                         'pv_handling': 'other_equivalent'})
    audit.with_suffix('.state.json').write_text(
        json.dumps({'opaque_id': 'opaque', 'field': 'pv_handling'}), encoding='utf-8',
    )
    annotator = load_annotator()
    answers = iter(('y', 'y'))
    monkeypatch.setattr(annotator, 'read_key', lambda _prompt: next(answers))
    annotator.annotate(audit, audit, 'reviewer')
    with audit.open(newline='', encoding='utf-8') as handle:
        result = next(csv.DictReader(handle))
    assert result['meaning_preserved'] == result['reference_usable'] == '1'


def test_threshold_annotator_accepts_invalid_target_pv(tmp_path: Path, monkeypatch):
    audit = tmp_path / 'audit.csv'
    fields = ('opaque_id', 'target_pv', 'source_sentence', 'reference_sentence',
              'meaning_preserved', 'reference_usable', 'pv_handling', 'reviewer', 'notes')
    with audit.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({'opaque_id': 'opaque', 'target_pv': 'called off',
                         'source_sentence': 'An album called Off.', 'reference_sentence': 'An album called Off.'})
    annotator = load_annotator()
    answers = iter(('i', 'y', 'y'))
    monkeypatch.setattr(annotator, 'read_key', lambda _prompt: next(answers))
    annotator.annotate(audit, audit, 'reviewer')
    with audit.open(newline='', encoding='utf-8') as handle:
        result = next(csv.DictReader(handle))
    assert result['pv_handling'] == 'invalid_target_pv'
