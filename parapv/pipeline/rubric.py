"""Editable Jev paraphrase-judgment template and typed questions."""
import json
from pathlib import Path
from string import Formatter

PROMPT_DIRECTORY = Path(__file__).resolve().parents[1] / 'prompts' / 'judgment'
TEMPLATE_FIELDS = ('source_sentence', 'reference_sentence', 'target_pv', 'target_pv_lemma')
PV_HANDLING_CLASSES = ('retained', 'head_only', 'other_equivalent', 'changed_non_equivalently')


def format_judgment(rubric, payload):
    """Substitute named fields once, preserving braces in source/reference text."""
    try:
        if not rubric.strip():
            raise ValueError('empty template')
        fields = {field for _, field, _, _ in Formatter().parse(rubric) if field is not None}
        unknown = fields - set(TEMPLATE_FIELDS)
        if unknown:
            raise ValueError(f'unknown placeholders: {", ".join(sorted(unknown))}')
        missing = {'source_sentence', 'reference_sentence', 'target_pv'} - fields
        if missing:
            raise ValueError(f'missing placeholders: {", ".join(sorted(missing))}')
        return rubric.format_map(payload)
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise ValueError(f'invalid paraphrase judgment template: {exc}') from exc


def judgment_spec():
    """Validate editable files before constructing a client or saving paid state."""
    rubric_file = PROMPT_DIRECTORY / 'paraphrase.txt'
    questions_file = PROMPT_DIRECTORY / 'paraphrase.questions.json'
    rubric = rubric_file.read_text(encoding='utf-8').strip()
    questions = json.loads(questions_file.read_text(encoding='utf-8'))
    format_judgment(rubric, {field: 'example' for field in TEMPLATE_FIELDS})
    expected = {'meaning_preserved': 'noul', 'reference_usable': 'noul', 'pv_handling': 'choice'}
    if not isinstance(questions, dict) or set(questions) != set(expected):
        raise ValueError(f'paraphrase questions must define meaning_preserved, reference_usable, and pv_handling: {questions_file}')
    for name, kind in expected.items():
        question = questions[name]
        if (not isinstance(question, dict) or question.get('type') != kind
                or not isinstance(question.get('instructions'), str) or not question['instructions'].strip()):
            raise ValueError(f'invalid {name} question: {questions_file}')
    criteria = questions['pv_handling'].get('criteria')
    if (not isinstance(criteria, dict) or set(criteria) != set(PV_HANDLING_CLASSES)
            or any(not isinstance(text, str) or not text.strip() for text in criteria.values())):
        raise ValueError(f'pv_handling must define the four handling class criteria: {questions_file}')
    return {'rubric': rubric, 'questions': questions,
            'rubric_file': str(rubric_file), 'questions_file': str(questions_file)}
