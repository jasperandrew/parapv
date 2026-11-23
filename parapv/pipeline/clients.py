"""Lazy paid-service adapters. Preview and preparation need only Python's stdlib."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from parapv.pipeline.annotation import (ANNOTATION_CLASSES, DEFAULT_ANNOTATION_MODE, annotation_payload,
                         annotation_spec, format_annotation)
from parapv.pipeline.rubric import PV_HANDLING_CLASSES, format_judgment, judgment_spec
from parapv.pipeline.prompts import PROMPT, generation_input

JEV_MODEL = 'jev-1.13.0'
JEV_ENDPOINT = 'https://jevmodel.org/v1/systemone'


def load_env():
    """Existing environment wins. Load the repo-root .env without evaluating code."""
    path = Path(__file__).resolve().parents[2] / '.env'
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('export '):
                line = line[7:]
            key, sep, value = line.partition('=')
            if sep and key.strip().isidentifier():
                value = value.strip()
                if value[:1] in ('"', "'") and value[-1:] == value[:1]:
                    value = value[1:-1]
                else:
                    value = value.split(' #', 1)[0].rstrip()
                os.environ.setdefault(key.strip(), value)


def paraphrase_payload(source):
    return {k: source[k] for k in ('source_sentence', 'target_pv', 'target_pv_lemma')}


def judge_state(row, *, rubric=None):
    if rubric is None:
        rubric = judgment_spec()['rubric']
    return format_judgment(rubric, {key: row[key] for key in
                                  ('source_sentence', 'reference_sentence', 'target_pv', 'target_pv_lemma')})


def annotation_state(row, annotation_mode=DEFAULT_ANNOTATION_MODE, *, rubric=None):
    if rubric is None:
        rubric = annotation_spec(annotation_mode)['rubric']
    return format_annotation(rubric, annotation_payload(row, annotation_mode), annotation_mode)


def validate_judgment(result):
    if not isinstance(result, dict) or any(type(result.get(k, {}).get('value')) is not bool
                                         for k in ('meaning_preserved', 'reference_usable')):
        raise ValueError('Jev omitted boolean meaning/usability decisions')
    return result


def validate_annotation(result):
    if not isinstance(result, dict) or result.get('class') not in ANNOTATION_CLASSES:
        raise ValueError('Jev omitted a valid source construction class')
    result = dict(result)
    result.setdefault('confidence', None)
    result.setdefault('selected_option_probability', (result.get('probabilities') or {}).get(result['class']))
    result['is_true_pv'] = {'verb_particle': True, 'verb_preposition': False,
                            'other': False, 'unclear': None}[result['class']]
    return result


@dataclass
class JevClient:
    api_key: str
    model: str = JEV_MODEL
    endpoint: str = JEV_ENDPOINT
    annotation_mode: str = DEFAULT_ANNOTATION_MODE
    annotation_rubric: str | None = None
    annotation_questions: dict | None = None
    judgment_rubric: str | None = None
    judgment_questions: dict | None = None

    def request(self, state, questions, key):
        payload = {'model': self.model, 'state': state, 'questions': questions}
        request = urllib.request.Request(self.endpoint, data=json.dumps(payload).encode(), method='POST',
                                         headers={'Authorization': f'Bearer {self.api_key}',
                                                  'Content-Type': 'application/json', 'Idempotency-Key': key})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f'Jev HTTP {exc.code}: {exc.read().decode(errors="replace")[:500]}') from exc

    def judge(self, row, *, idempotency_key):
        if self.judgment_rubric is None or self.judgment_questions is None:
            spec = judgment_spec()
            self.judgment_rubric, self.judgment_questions = spec['rubric'], spec['questions']
        raw = self.request(judge_state(row, rubric=self.judgment_rubric), self.judgment_questions, idempotency_key)
        answers, result = raw['answers'], {}
        for name in ('meaning_preserved', 'reference_usable'):
            p = float(answers[name]['noul'])
            if not 0 <= p <= 1:
                raise ValueError(f'invalid Jev probability: {name}')
            value = p >= .5
            result[name] = {'value': value, 'probability_yes': p, 'probability': p if value else 1 - p}
        handling = answers['pv_handling']
        choice = handling['choice']
        if choice not in PV_HANDLING_CLASSES:
            raise ValueError('invalid Jev PV handling')
        result['pv_handling'] = {'value': choice, 'probability': handling.get('probabilities', {}).get(choice),
                                 'probabilities': handling.get('probabilities', {})}
        confidence = min((r['probability'] for r in result.values() if r['probability'] is not None), default=None)
        return validate_judgment({**result, 'uncalibrated_confidence': confidence,
                                  'task_eligible': all(result[k]['value'] for k in ('meaning_preserved', 'reference_usable'))
                                  and choice == 'other_equivalent', 'raw': raw, 'usage': raw.get('usage')})

    def annotate(self, row, *, idempotency_key):
        if self.annotation_rubric is None or self.annotation_questions is None:
            spec = annotation_spec(self.annotation_mode)
            self.annotation_rubric, self.annotation_questions = spec['rubric'], spec['questions']
        raw = self.request(annotation_state(row, self.annotation_mode, rubric=self.annotation_rubric),
                           self.annotation_questions, idempotency_key)
        answer = raw['answers']['source_construction']
        choice, probabilities = answer['choice'], answer.get('probabilities', {})
        return validate_annotation({'class': choice, 'confidence': answer.get('confidence'),
                                    'selected_option_probability': probabilities.get(choice),
                                    'probabilities': probabilities, 'raw': raw, 'usage': raw.get('usage')})


def make_judge(config):
    load_env()
    key = os.environ.get('JEV_API_KEY') or os.environ.get('JEVMODEL_API_KEY')
    if not key:
        raise RuntimeError('Set JEV_API_KEY or JEVMODEL_API_KEY in the environment or repository .env')
    annotation = config.get('stage') == 'annotation' or 'annotation_mode' in config
    return JevClient(key, config['jev_model'], config['jev_endpoint'],
                     annotation_mode=config.get('annotation_mode', DEFAULT_ANNOTATION_MODE),
                     annotation_rubric=config.get('rubric') if annotation else None,
                     annotation_questions=config.get('questions') if annotation else None,
                     judgment_rubric=config.get('rubric') if not annotation else None,
                     judgment_questions=config.get('questions') if not annotation else None)


def generate_candidate(model, source_sentence, reasoning_effort, *, prompt_mode='basic',
                       target_pv=None, target_pv_lemma=None):
    load_env()
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError('Install the openai package to execute generation') from exc
    rendered = generation_input(source_sentence, prompt_mode, target_pv=target_pv, target_pv_lemma=target_pv_lemma)
    response = OpenAI().responses.create(model=model, input=rendered,
                                        reasoning={'effort': reasoning_effort})
    candidate = (response.output_text or '').strip()
    if not candidate:
        raise ValueError('OpenAI returned an empty candidate')
    usage = getattr(response, 'usage', None)
    return candidate, getattr(response, 'id', None), usage.model_dump() if usage else None
