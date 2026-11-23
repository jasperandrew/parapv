"""Reusable rubric, sampling, and API adapters for PAWS paraphrase validation.

The validator intentionally keeps the three decisions separate: semantic
preservation, reference usability, and treatment of the target phrasal verb.
Task eligibility is derived from those decisions rather than elicited as a
fourth, potentially contradictory, model judgment.
"""

from __future__ import annotations

import json
import os
import random
import hashlib
import time
import urllib.error
import urllib.request
import uuid
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from .paths import PACKAGE
from typing import Any, Protocol


EXAMPLE_RECORD_IDS = {
    'unlabeled_final:train:327961',  # find out -> discover
    'unlabeled_final:train:316407',  # digged out -> excavated
    'unlabeled_final:train:496700',  # bring down -> topple
    'unlabeled_final:train:102044',  # shoot down -> wear down
    'unlabeled_final:train:17652',   # put together -> met
    'unlabeled_final:train:29122',   # escorts out -> escorts
}


FEW_SHOT_EXAMPLES = """Examples (the labels below are fixed human judgments):
VALID / other_equivalent
Source: He is shocked to find out that Lawrence White is still alive.
Reference: He is shocked to discover that Lawrence White is still alive.
Target PV: find out

VALID / other_equivalent
Source: Johan Gunnar Andersson first digged out the Yangshao sites in Henan.
Reference: Johan Gunnar Andersson first excavated the Yangshao Village sites in Henan.
Target PV: digged out

VALID / other_equivalent
Source: Liberals voted with the Tories to bring down Young's government.
Reference: Liberals voted with the Tories to topple Young's government.
Target PV: bring down

INVALID / changed_non_equivalently
Source: The Caesarian cavalry began to shoot down the Numidian troops with missiles.
Reference: The Caesarian cavalry began to wear the Numidian troops down with missiles.
Target PV: shoot down

INVALID / changed_non_equivalently
Source: He put together The David Bendeth Band.
Reference: He met The David Bendeth Band.
Target PV: put together

INVALID / changed_non_equivalently
Source: Peter escorts Marcus out.
Reference: Peter escorts Marcus.
Target PV: escorts out"""


RUBRIC = """You validate English sentence-pair paraphrases involving a target phrasal verb.
Judge the sentences in context; topical overlap is not enough. Keep three decisions distinct:
1. semantic preservation: the reference expresses the full meaning of the source;
2. reference usability: the reference is grammatical, intelligible English on its own;
3. target-PV handling: whether the target PV is retained, reduced to its head verb,
   replaced by another equivalent expression, or changed non-equivalently.
Do not infer a final acceptance decision beyond these separate criteria."""


JEV_QUESTIONS = {
    'meaning_preserved': {
        'type': 'noul',
        'instructions': 'Does the reference preserve the full meaning of the source sentence, including the target PV in context?',
    },
    'reference_usable': {
        'type': 'noul',
        'instructions': 'Is the reference grammatical, intelligible English that is usable on its own?',
    },
    'pv_handling': {
        'type': 'choice',
        'instructions': 'How is the target phrasal verb handled in the reference?',
        'criteria': {
            'retained': 'The same phrasal verb is retained.',
            'head_only': 'Only the target PV head verb remains; its particle is absent.',
            'other_equivalent': 'A different expression preserves the target PV meaning in context.',
            'changed_non_equivalently': 'The target PV meaning is changed, lost, or not equivalently expressed.',
        },
    },
}


GPT_SCHEMA = {
    'type': 'object',
    'properties': {
        'meaning_preserved': {'type': 'boolean'},
        'reference_usable': {'type': 'boolean'},
        'pv_handling': {'enum': list(JEV_QUESTIONS['pv_handling']['criteria'])},
    },
    'required': ['meaning_preserved', 'reference_usable', 'pv_handling'],
    'additionalProperties': False,
}


def load_dotenv() -> None:
    """Load a project-root .env when python-dotenv is installed."""
    try:
        from dotenv import load_dotenv
        load_dotenv(PACKAGE.parent / '.env')
    except ImportError:
        pass


def render_state(row: dict[str, Any]) -> str:
    """Render the fixed few-shot prompt plus one target pair."""
    return '\n\n'.join((
        RUBRIC,
        FEW_SHOT_EXAMPLES,
        'Now judge this target pair:\n'
        f"Source: {row['source_sentence']}\n"
        f"Reference: {row['reference_sentence']}\n"
        f"Target PV: {row['target_pv']}",
    ))


def derived_decision(result: dict[str, Any]) -> dict[str, Any]:
    """Derive a conservative task-eligibility flag without treating scores as calibrated."""
    meaning = result.get('meaning_preserved')
    usable = result.get('reference_usable')
    handling = result.get('pv_handling')
    meaning_yes = meaning.get('value') if isinstance(meaning, dict) else None
    usable_yes = usable.get('value') if isinstance(usable, dict) else None
    handling_value = handling.get('value') if isinstance(handling, dict) else None
    confidence_values = [
        meaning.get('probability') if isinstance(meaning, dict) else None,
        usable.get('probability') if isinstance(usable, dict) else None,
        handling.get('probability') if isinstance(handling, dict) else None,
    ]
    confidence = min((value for value in confidence_values if value is not None), default=None)
    return {
        'task_eligible': (
            meaning_yes is True and usable_yes is True and handling_value == 'other_equivalent'
        ),
        'uncalibrated_confidence': confidence,
    }


def _noul(answer: dict[str, Any]) -> dict[str, Any]:
    probability_yes = float(answer['noul'])
    value = probability_yes >= 0.5
    return {
        'value': value,
        'probability_yes': probability_yes,
        # ``probability`` consistently means confidence in the selected label.
        'probability': probability_yes if value else 1 - probability_yes,
    }


def _choice(answer: dict[str, Any]) -> dict[str, Any]:
    choice = answer['choice']
    probabilities = answer.get('probabilities', {})
    return {'value': choice, 'probability': probabilities.get(choice), 'probabilities': probabilities}


class Judge(Protocol):
    name: str

    def judge(self, row: dict[str, Any]) -> dict[str, Any]: ...


@dataclass
class JevJudge:
    """Jev's typed-decision API adapter.  URL/key stay configurable by environment."""

    api_key: str
    endpoint: str = 'https://jevmodel.org/v1/systemone'
    model: str = 'jev-1.13.0'
    name: str = 'jev'

    def judge(self, row: dict[str, Any], *, idempotency_key: str | None = None) -> dict[str, Any]:
        payload = {
            'model': self.model,
            'state': render_state(row),
            'questions': JEV_QUESTIONS,
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode('utf-8'),
            headers={
                'Authorization': f'Bearer {self.api_key}',
                'Content-Type': 'application/json',
                'Idempotency-Key': idempotency_key or f"paws-{row['record_id']}-{self.model}",
            },
            method='POST',
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                raw = json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as error:
            detail = error.read().decode('utf-8', errors='replace')[:500]
            raise RuntimeError(f'Jev HTTP {error.code}: {detail}') from error
        answers = raw['answers']
        result = {
            'meaning_preserved': _noul(answers['meaning_preserved']),
            'reference_usable': _noul(answers['reference_usable']),
            'pv_handling': _choice(answers['pv_handling']),
        }
        return {**result, **derived_decision(result), 'usage': raw.get('usage'), 'raw': raw}


@dataclass
class GPTJudge:
    """Structured-output GPT adapter; it deliberately reports no pseudo-probability."""

    api_key: str
    model: str = 'gpt-5.4-mini-2026-03-17'
    name: str = 'gpt'

    def judge(self, row: dict[str, Any], *, idempotency_key: str | None = None) -> dict[str, Any]:
        try:
            import openai
        except ImportError as exc:
            raise RuntimeError('The openai package is required for --judge gpt') from exc
        client = openai.OpenAI(api_key=self.api_key)
        response = client.responses.create(
            model=self.model,
            input=[
                {'role': 'system', 'content': RUBRIC},
                {'role': 'user', 'content': render_state(row)},
            ],
            text={'format': {'type': 'json_schema', 'name': 'paws_judgment',
                             'schema': GPT_SCHEMA, 'strict': True}},
        )
        parsed = json.loads(response.output_text)
        result = {
            'meaning_preserved': {'value': parsed['meaning_preserved'], 'probability': None},
            'reference_usable': {'value': parsed['reference_usable'], 'probability': None},
            'pv_handling': {'value': parsed['pv_handling'], 'probability': None},
        }
        usage = getattr(response, 'usage', None)
        return {**result, **derived_decision(result),
                'usage': usage.model_dump() if usage else None, 'raw': parsed}


def make_judge(name: str, *, model: str | None = None, endpoint: str | None = None) -> Judge:
    """Construct a configured adapter without exposing credentials in CLI arguments."""
    load_dotenv()
    if name == 'jev':
        key = os.environ.get('JEV_API_KEY') or os.environ.get('JEVMODEL_API_KEY')
        if not key:
            raise RuntimeError('Set JEV_API_KEY in .env or the environment')
        return JevJudge(key, endpoint or os.environ.get('JEV_API_URL', JevJudge.endpoint),
                        model or 'jev-1.13.0')
    if name == 'gpt':
        key = os.environ.get('OPENAI_API_KEY')
        if not key:
            raise RuntimeError('Set OPENAI_API_KEY in .env or the environment')
        return GPTJudge(key, model or 'gpt-5.4-mini-2026-03-17')
    raise ValueError(f'unknown judge {name!r}')


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def read_review_labels(paths: list[Path]) -> dict[str, dict[str, str]]:
    """Merge completed review rows by record id, rejecting contradictory annotations."""
    import csv

    labels: dict[str, dict[str, str]] = {}
    for path in paths:
        with path.open(newline='', encoding='utf-8') as handle:
            for row in csv.DictReader(handle):
                meaning = row.get('meaning_preserved', '').strip()
                if meaning not in {'0', '1'}:
                    continue
                label = {'meaning_preserved': meaning, 'paraphrase_type': row.get('paraphrase_type', '').strip()}
                old = labels.get(row['record_id'])
                if old and old != label:
                    raise ValueError(f'conflicting completed labels for {row["record_id"]}')
                labels[row['record_id']] = label
    return labels


def development_sample(rows: list[dict[str, Any]], labels: dict[str, dict[str, str]], *, size: int,
                       seed: int) -> list[dict[str, Any]]:
    """Return an as-balanced-as-possible labeled sample, excluding prompt examples."""
    candidates = [
        {**row, 'human': labels[row['record_id']]}
        for row in rows
        if row['record_id'] in labels and row['record_id'] not in EXAMPLE_RECORD_IDS
    ]
    invalid = [row for row in candidates if row['human']['meaning_preserved'] == '0']
    valid = [row for row in candidates if row['human']['meaning_preserved'] == '1']
    rng = random.Random(seed)
    take_invalid = min(len(invalid), size // 2)
    selected = rng.sample(invalid, take_invalid)
    selected.extend(rng.sample(valid, min(len(valid), size - len(selected))))
    rng.shuffle(selected)
    return selected


def pool_rows(rows: list[dict[str, Any]], source_set: str) -> list[dict[str, Any]]:
    """Select a source corpus using the stable record-id provenance prefix."""
    if source_set == 'all':
        return rows
    return [row for row in rows if row['record_id'].split(':', 1)[0] == source_set]


def completed_ids(path: Path, judge: str) -> set[str]:
    if not path.exists():
        return set()
    return {
        row['record_id'] for row in read_jsonl(path)
        if row.get('judge') == judge and row.get('status') == 'ok'
    }


def result_record(row: dict[str, Any], judge: Judge, result: dict[str, Any] | None,
                  error: Exception | None = None) -> dict[str, Any]:
    """Keep enough provenance to reproduce or audit every API decision."""
    record = {
        'record_id': row['record_id'],
        'source_sentence': row['source_sentence'],
        'reference_sentence': row['reference_sentence'],
        'target_pv': row['target_pv'],
        'target_pv_lemma': row.get('target_pv_lemma'),
        'judge': judge.name,
        'model': getattr(judge, 'model', None),
        'prompt_version': 'paws-pv-validation-v1',
        'prompt_id': str(uuid.uuid5(uuid.NAMESPACE_URL, render_state(row))),
        'created_unix': time.time(),
        'status': 'ok' if error is None else 'error',
    }
    if 'human' in row:
        record['human'] = row['human']
    if error is None:
        record['judgment'] = result
    else:
        record['error'] = str(error)[:500]
    return record


def confidence_audit_sample(results: list[dict[str, Any]], *, size: int, seed: int) -> list[dict[str, Any]]:
    """Sample evenly across confidence deciles for a blinded calibration audit."""
    eligible = [
        row for row in results
        if row.get('status') == 'ok'
        and isinstance(judgment_confidence(row.get('judgment', {})), (int, float))
    ]
    if not eligible:
        raise ValueError('no successful judgments with a numeric confidence')
    ordered = sorted(eligible, key=lambda row: judgment_confidence(row['judgment']))
    rng, selected = random.Random(seed), []
    bucket_count = min(10, len(ordered), size)
    for bucket in range(bucket_count):
        start = len(ordered) * bucket // bucket_count
        end = len(ordered) * (bucket + 1) // bucket_count
        quota = size // bucket_count + (bucket < size % bucket_count)
        selected.extend(rng.sample(ordered[start:end], min(quota, end - start)))
    rng.shuffle(selected)
    return selected


def write_blind_audit(results: list[dict[str, Any]], public_path: Path, private_path: Path, *,
                      size: int, seed: int) -> int:
    """Write a model-blind reviewer CSV and its separate private provenance map."""
    sample = confidence_audit_sample(results, size=size, seed=seed)
    public_fields = (
        'opaque_id', 'target_pv', 'source_sentence', 'reference_sentence',
        'meaning_preserved', 'reference_usable', 'paraphrase_type', 'reviewer', 'notes',
    )
    private_fields = ('opaque_id', 'record_id', 'judge', 'model', 'uncalibrated_confidence')
    public_path.parent.mkdir(parents=True, exist_ok=True)
    with public_path.open('w', newline='', encoding='utf-8') as public, \
            private_path.open('w', newline='', encoding='utf-8') as private:
        public_writer = csv.DictWriter(public, fieldnames=public_fields)
        private_writer = csv.DictWriter(private, fieldnames=private_fields)
        public_writer.writeheader()
        private_writer.writeheader()
        for row in sample:
            opaque_id = uuid.uuid5(uuid.NAMESPACE_URL, f'{seed}:{row["record_id"]}').hex[:16]
            public_writer.writerow({
                'opaque_id': opaque_id,
                'target_pv': row['target_pv'],
                'source_sentence': row['source_sentence'],
                'reference_sentence': row['reference_sentence'],
            })
            private_writer.writerow({
                'opaque_id': opaque_id,
                'record_id': row['record_id'],
                'judge': row['judge'],
                'model': row.get('model'),
                'uncalibrated_confidence': judgment_confidence(row['judgment']),
            })
    return len(sample)


THRESHOLD_AUDIT_PV_VALUES = (
    'retained', 'head_only', 'other_equivalent', 'changed_non_equivalently', 'invalid_target_pv',
)


def latest_successful_judgments(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the last successful Jev judgment for each record, in record-id order."""
    latest: dict[str, dict[str, Any]] = {}
    for row in results:
        if row.get('judge') == 'jev' and row.get('status') == 'ok' and row.get('judgment'):
            latest[row.get('record_id', '')] = row
    return [latest[record_id] for record_id in sorted(latest) if record_id]


def threshold_audit_sample(results: list[dict[str, Any]], *, threshold: float = .70,
                           band_width: float = .10, per_band: int = 15,
                           seed: int = 20261021) -> list[dict[str, Any]]:
    """Deterministically sample equal-sized confidence bands around a threshold."""
    if not 0 < threshold < 1 or not 0 < band_width <= min(threshold, 1 - threshold):
        raise ValueError('threshold and band width must define two in-range confidence bands')
    if per_band < 1:
        raise ValueError('per_band must be positive')
    bands = ((threshold - band_width, threshold), (threshold, threshold + band_width))
    candidates = latest_successful_judgments(results)
    selected: list[dict[str, Any]] = []
    for index, (lower, upper) in enumerate(bands):
        band_rows = [
            row for row in candidates
            if isinstance(judgment_confidence(row['judgment']), (int, float))
            and lower <= judgment_confidence(row['judgment']) < upper
        ]
        if len(band_rows) < per_band:
            raise ValueError(
                f'confidence band [{lower:.2f}, {upper:.2f}) has {len(band_rows)} candidates; '
                f'need {per_band}'
            )
        rng = random.Random(seed + index)
        for row in rng.sample(band_rows, per_band):
            selected.append({**row, '_audit_band': f'[{lower:.2f}, {upper:.2f})'})
    return sorted(selected, key=lambda row: (row['_audit_band'], row['record_id']))


def source_file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_threshold_audit(results: list[dict[str, Any]], public_path: Path, private_path: Path,
                          manifest_path: Path, *, source_sha256: str, threshold: float = .70,
                          band_width: float = .10, per_band: int = 15,
                          seed: int = 20261021, write: bool = True) -> dict[str, Any]:
    """Create the 30-row blind boundary-audit package without leaking Jev data publicly."""
    sample = threshold_audit_sample(
        results, threshold=threshold, band_width=band_width, per_band=per_band, seed=seed,
    )
    bands = [f'[{threshold - band_width:.2f}, {threshold:.2f})',
             f'[{threshold:.2f}, {threshold + band_width:.2f})']
    manifest = {
        'source_results_sha256': source_sha256,
        'threshold': threshold,
        'band_width': band_width,
        'seed': seed,
        'per_band': per_band,
        'successful_deduplicated_jev_records': len(latest_successful_judgments(results)),
        'selected_counts': {band: sum(row['_audit_band'] == band for row in sample) for band in bands},
        'public_csv': str(public_path),
        'private_map_csv': str(private_path),
    }
    if not write:
        return manifest
    public_fields = (
        'opaque_id', 'target_pv', 'source_sentence', 'reference_sentence',
        'meaning_preserved', 'reference_usable', 'pv_handling', 'reviewer', 'notes',
    )
    private_fields = ('opaque_id', 'record_id', 'judge', 'model', 'uncalibrated_confidence', 'band')
    for path in (public_path, private_path, manifest_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    with public_path.open('w', newline='', encoding='utf-8') as public, \
            private_path.open('w', newline='', encoding='utf-8') as private:
        public_writer = csv.DictWriter(public, fieldnames=public_fields)
        private_writer = csv.DictWriter(private, fieldnames=private_fields)
        public_writer.writeheader()
        private_writer.writeheader()
        for row in sample:
            opaque_id = uuid.uuid5(uuid.NAMESPACE_URL, f'{seed}:threshold:{row["record_id"]}').hex[:16]
            public_writer.writerow({
                'opaque_id': opaque_id,
                'target_pv': row['target_pv'],
                'source_sentence': row['source_sentence'],
                'reference_sentence': row['reference_sentence'],
            })
            private_writer.writerow({
                'opaque_id': opaque_id,
                'record_id': row['record_id'],
                'judge': row['judge'],
                'model': row.get('model'),
                'uncalibrated_confidence': judgment_confidence(row['judgment']),
                'band': row['_audit_band'],
            })
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def threshold_audit_report(public_path: Path, private_path: Path, results: list[dict[str, Any]]) -> dict[str, Any]:
    """Join a completed blind threshold audit to Jev results after strict validation."""
    public_fields, public_rows = _read_csv_rows(public_path)
    private_fields, private_rows = _read_csv_rows(private_path)
    required_public = {'opaque_id', 'meaning_preserved', 'reference_usable', 'pv_handling', 'notes'}
    required_private = {'opaque_id', 'record_id', 'uncalibrated_confidence', 'band'}
    if missing := required_public - set(public_fields):
        raise ValueError(f'public audit is missing columns: {", ".join(sorted(missing))}')
    if missing := required_private - set(private_fields):
        raise ValueError(f'private map is missing columns: {", ".join(sorted(missing))}')
    public_by_id = {row.get('opaque_id', ''): row for row in public_rows}
    private_by_id = {row.get('opaque_id', ''): row for row in private_rows}
    if (not public_by_id or len(public_by_id) != len(public_rows)
            or len(private_by_id) != len(private_rows) or set(public_by_id) != set(private_by_id)):
        raise ValueError('public audit and private map must have one-to-one non-empty opaque IDs')
    if len({row['record_id'] for row in private_rows}) != len(private_rows):
        raise ValueError('private map has duplicate record IDs')
    model_by_id = {row['record_id']: row for row in latest_successful_judgments(results)}
    joined = []
    for opaque_id, public in public_by_id.items():
        private = private_by_id[opaque_id]
        meaning, usable, handling = (public.get('meaning_preserved', '').strip(),
                                     public.get('reference_usable', '').strip(),
                                     public.get('pv_handling', '').strip())
        if meaning not in {'0', '1'} or usable not in {'0', '1'} or handling not in THRESHOLD_AUDIT_PV_VALUES:
            raise ValueError(f'incomplete or invalid human labels for opaque ID {opaque_id}')
        if private['record_id'] not in model_by_id:
            raise ValueError(f'private-map record has no successful Jev result: {private["record_id"]}')
        try:
            confidence = float(private['uncalibrated_confidence'])
        except ValueError as error:
            raise ValueError(f'invalid private confidence for opaque ID {opaque_id}') from error
        judgment = model_by_id[private['record_id']]['judgment']
        joined.append({
            'opaque_id': opaque_id, 'band': private['band'], 'confidence': confidence,
            'notes': public.get('notes', '').strip(), 'human_meaning': meaning == '1',
            'human_usable': usable == '1', 'human_pv_handling': handling,
            'judgment': judgment,
        })

    expected_bands = {'[0.60, 0.70)', '[0.70, 0.80)'}
    actual_bands = {row['band'] for row in joined}
    if actual_bands != expected_bands or any(
            sum(row['band'] == band for row in joined) != 15 for band in expected_bands):
        raise ValueError('threshold audit must contain exactly 15 rows in each fixed confidence band')

    def agreement(rows: list[dict[str, Any]], key: str, model_value) -> float | None:
        return (sum(model_value(row) == row[key] for row in rows) / len(rows)) if rows else None

    by_band: dict[str, dict[str, Any]] = {}
    for band in sorted({row['band'] for row in joined}):
        rows = [row for row in joined if row['band'] == band]
        confidences = [row['confidence'] for row in rows]
        strict_human = lambda row: (row['human_meaning'] and row['human_usable']
                                    and row['human_pv_handling'] == 'other_equivalent')
        strict_model = lambda row: bool(row['judgment'].get('task_eligible'))
        pv_rows = [row for row in rows if row['human_pv_handling'] != 'invalid_target_pv']
        by_band[band] = {
            'sample_n': len(rows),
            'confidence': {'mean': sum(confidences) / len(confidences), 'min': min(confidences),
                           'max': max(confidences)},
            'criterion_agreement': {
                'meaning_preserved': agreement(rows, 'human_meaning',
                                               lambda row: row['judgment']['meaning_preserved']['value']),
                'reference_usable': agreement(rows, 'human_usable',
                                              lambda row: row['judgment']['reference_usable']['value']),
                'pv_handling': agreement(pv_rows, 'human_pv_handling',
                                         lambda row: row['judgment']['pv_handling']['value']),
            },
            'criterion_sample_n': {
                'meaning_preserved': len(rows), 'reference_usable': len(rows), 'pv_handling': len(pv_rows),
            },
            'invalid_target_pv_n': len(rows) - len(pv_rows),
            'strict_eligibility_agreement': (
                sum(strict_model(row) == strict_human(row) for row in pv_rows) / len(pv_rows)
                if pv_rows else None
            ),
            'strict_eligibility_sample_n': len(pv_rows),
            'unclear_or_ambiguous_notes': [
                {'opaque_id': row['opaque_id'], 'notes': row['notes']}
                for row in rows if row['notes']
            ],
        }
    return {
        'design_note': ('Conditional boundary analysis with fixed 15/15 stratified sampling; '
                        'not an unweighted corpus-wide accuracy estimate.'),
        'bands': by_band,
    }


def criterion_confidence(judgment: dict[str, Any], criterion: str) -> float | None:
    """Return selected-label confidence for one criterion, including old Jev rows."""
    raw_answers = judgment.get('raw', {}).get('answers', {})
    if raw_answers:
        answer = raw_answers.get(criterion, {})
        if criterion in {'meaning_preserved', 'reference_usable'}:
            probability_yes = answer.get('noul')
            return (max(float(probability_yes), 1 - float(probability_yes))
                    if isinstance(probability_yes, (int, float)) else None)
        if criterion == 'pv_handling':
            selected_probability = answer.get('probabilities', {}).get(
                answer.get('choice'), answer.get('confidence')
            )
            return float(selected_probability) if isinstance(selected_probability, (int, float)) else None
    probability = judgment.get(criterion, {}).get('probability')
    return float(probability) if isinstance(probability, (int, float)) else None


def judgment_confidence(judgment: dict[str, Any]) -> float | None:
    """Return the minimum confidence in the model's *selected* three labels.

    Older saved Jev records stored ``P(yes)`` in the generic ``probability``
    field.  Their raw Jev response lets this function recover the selected-label
    confidence without re-running or rewriting the records.
    """
    selected = [
        criterion_confidence(judgment, criterion)
        for criterion in ('meaning_preserved', 'reference_usable', 'pv_handling')
    ]
    selected = [value for value in selected if value is not None]
    if selected:
        return min(selected)
    # Some early development records only contain this derived value.
    confidence = judgment.get('uncalibrated_confidence')
    return confidence if isinstance(confidence, (int, float)) else None


def development_report(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize a development run against the human labels embedded in its records."""
    rows = [
        row for row in results
        if row.get('status') == 'ok' and row.get('human') and row.get('judgment')
    ]
    predicted = [row for row in rows if isinstance(row['judgment']['meaning_preserved'].get('value'), bool)]
    correct = [
        row for row in predicted
        if row['judgment']['meaning_preserved']['value'] == (row['human']['meaning_preserved'] == '1')
    ]
    positives = [row for row in predicted if row['human']['meaning_preserved'] == '1']
    negatives = [row for row in predicted if row['human']['meaning_preserved'] == '0']

    def accuracy(group: list[dict[str, Any]]) -> float | None:
        if not group:
            return None
        return sum(
            row['judgment']['meaning_preserved']['value'] == (row['human']['meaning_preserved'] == '1')
            for row in group
        ) / len(group)

    type_map = {'0': 'retained', '1': 'head_only', '2': 'other_equivalent'}
    typed = [
        row for row in predicted
        if row['human']['paraphrase_type'] in type_map
    ]
    confidence_correct = [
        judgment_confidence(row['judgment']) for row in correct
        if judgment_confidence(row['judgment']) is not None
    ]
    confidence_wrong = [
        judgment_confidence(row['judgment']) for row in predicted
        if row not in correct and judgment_confidence(row['judgment']) is not None
    ]
    positive_accuracy, negative_accuracy = accuracy(positives), accuracy(negatives)
    return {
        'human_labeled_n': len(rows),
        'successful_semantic_n': len(predicted),
        'semantic_accuracy': accuracy(predicted),
        'semantic_positive_accuracy': positive_accuracy,
        'semantic_negative_accuracy': negative_accuracy,
        'semantic_balanced_accuracy': (
            (positive_accuracy + negative_accuracy) / 2
            if positive_accuracy is not None and negative_accuracy is not None else None
        ),
        'pv_type_n': len(typed),
        'pv_type_accuracy': (
            sum(row['judgment']['pv_handling']['value'] == type_map[row['human']['paraphrase_type']]
                for row in typed) / len(typed) if typed else None
        ),
        'mean_confidence_correct': sum(confidence_correct) / len(confidence_correct) if confidence_correct else None,
        'mean_confidence_wrong': sum(confidence_wrong) / len(confidence_wrong) if confidence_wrong else None,
        'failed_n': sum(row.get('status') == 'error' for row in results),
    }


def validation_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate model outputs without implying human-grounded accuracy."""
    # A resumed run appends a successful retry after its earlier error.  Reports
    # describe the current state of each record, not the history of attempts.
    latest = {row['record_id']: row for row in results}
    results = list(latest.values())
    successful = [row for row in results if row.get('status') == 'ok' and row.get('judgment')]
    source_sets = Counter(row['record_id'].split(':', 1)[0] for row in results)
    successes = Counter(row['record_id'].split(':', 1)[0] for row in successful)
    failures = [row for row in results if row.get('status') == 'error']
    meaning = Counter(row['judgment']['meaning_preserved']['value'] for row in successful)
    usable = Counter(row['judgment']['reference_usable']['value'] for row in successful)
    handling = Counter(row['judgment']['pv_handling']['value'] for row in successful)
    confidences = [judgment_confidence(row['judgment']) for row in successful
                   if isinstance(judgment_confidence(row['judgment']), (int, float))]
    criterion_confidences = {
        criterion: [
            criterion_confidence(row['judgment'], criterion) for row in successful
            if criterion_confidence(row['judgment'], criterion) is not None
        ]
        for criterion in ('meaning_preserved', 'reference_usable', 'pv_handling')
    }
    buckets = Counter(
        f'{index / 10:.1f}–{(index + 1) / 10:.1f}'
        for value in confidences for index in [min(9, int(value * 10))]
    )
    lowest = sorted(
        (row for row in successful if isinstance(judgment_confidence(row['judgment']), (int, float))),
        key=lambda row: judgment_confidence(row['judgment']),
    )[:20]
    return {
        'records_total': len(results),
        'records_successful': len(successful),
        'records_failed': len(failures),
        'source_sets': {name: {'total': source_sets[name], 'successful': successes[name]}
                        for name in sorted(source_sets)},
        'models': sorted({(row.get('judge'), row.get('model')) for row in results}),
        'meaning_preserved': dict(meaning),
        'reference_usable': dict(usable),
        'pv_handling': dict(handling),
        'task_eligible_n': sum(row['judgment']['task_eligible'] for row in successful),
        'task_eligible_rate': (sum(row['judgment']['task_eligible'] for row in successful) / len(successful)
                               if successful else None),
        'confidence_mean': sum(confidences) / len(confidences) if confidences else None,
        'criterion_confidence_means': {
            criterion: sum(values) / len(values) if values else None
            for criterion, values in criterion_confidences.items()
        },
        'confidence_buckets': dict(sorted(buckets.items())),
        'failures': [{'record_id': row['record_id'], 'error': row.get('error')} for row in failures],
        'lowest_confidence_preview': [
            {'record_id': row['record_id'], 'target_pv': row['target_pv'],
             'confidence': judgment_confidence(row['judgment']),
             'meaning_preserved': row['judgment']['meaning_preserved']['value'],
             'pv_handling': row['judgment']['pv_handling']['value']}
            for row in lowest
        ],
    }
