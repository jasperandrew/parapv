"""Annotation target framing and independently editable mode-specific prompts."""
import json
import re
from pathlib import Path
from string import Formatter

ANNOTATION_MODES = ('full-construction', 'particle')
DEFAULT_ANNOTATION_MODE = 'full-construction'
ANNOTATION_CLASSES = ('verb_particle', 'verb_preposition', 'other', 'unclear')
PROMPT_DIRECTORY = Path(__file__).resolve().parents[1] / 'prompts' / 'annotation'
TEMPLATE_FIELDS = {
    'full-construction': ('source_sentence', 'target_pv', 'target_pv_lemma'),
    'particle': ('source_sentence', 'target_head', 'target_head_start', 'target_word', 'target_word_start'),
}


def format_annotation(rubric, payload, mode=DEFAULT_ANNOTATION_MODE):
    """Substitute only this mode's fields, once; source braces remain literal."""
    validate_mode(mode)
    try:
        fields = {field for _, field, _, _ in Formatter().parse(rubric) if field is not None}
        unknown = fields - set(TEMPLATE_FIELDS[mode])
        if unknown:
            raise ValueError(f'unknown placeholders: {", ".join(sorted(unknown))}')
        required = {'source_sentence', 'target_head', 'target_word'} if mode == 'particle' else {'source_sentence', 'target_pv'}
        missing = required - fields
        if missing:
            raise ValueError(f'missing placeholders: {", ".join(sorted(missing))}')
        return rubric.format_map(payload)
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise ValueError(f'invalid {mode} annotation template: {exc}') from exc


def validate_mode(mode):
    if mode not in ANNOTATION_MODES:
        raise ValueError(f'unknown annotation mode: {mode}')
    return mode


def annotation_spec(mode=DEFAULT_ANNOTATION_MODE):
    """Read the selected mode only; editing the other mode leaves it unchanged."""
    validate_mode(mode)
    rubric_file = PROMPT_DIRECTORY / f'{mode}.txt'
    questions_file = PROMPT_DIRECTORY / f'{mode}.questions.json'
    rubric = rubric_file.read_text(encoding='utf-8').strip()
    questions = json.loads(questions_file.read_text(encoding='utf-8'))
    if not rubric:
        raise ValueError(f'annotation prompt is empty: {rubric_file}')
    # Validate before creating a client or charging for any source.
    format_annotation(rubric, {field: 'example' for field in TEMPLATE_FIELDS[mode]}, mode)
    if not isinstance(questions, dict) or set(questions) != {'source_construction'}:
        raise ValueError(f'annotation questions must define source_construction: {questions_file}')
    question = questions['source_construction']
    if not isinstance(question, dict):
        raise ValueError(f'source_construction must be a question object: {questions_file}')
    criteria = question.get('criteria')
    if (question.get('type') != 'choice'
            or not isinstance(question.get('instructions'), str) or not question['instructions'].strip()
            or not isinstance(criteria, dict) or set(criteria) != set(ANNOTATION_CLASSES)
            or any(not isinstance(text, str) or not text.strip() for text in criteria.values())):
        raise ValueError(f'annotation questions must define source_construction and the four class criteria: {questions_file}')
    return {'rubric': rubric, 'questions': questions,
            'rubric_file': str(rubric_file), 'questions_file': str(questions_file)}


def head_target(source):
    """Locate the candidate head without asserting that it is a verb.

    Saved offsets take priority. Older pools lack offsets, so matching the
    complete target or its separated words supplies a deterministic fallback.
    Repeated indistinguishable targets use the first occurrence, explicitly
    recorded in local metadata. No parser or linguistic decision is added.
    """
    sentence = source['source_sentence']
    words = source['target_pv'].split()
    head = words[0]
    saved = set()
    for contribution in source.get('contributions', []):
        provenance = contribution['record'].get('provenance', {})
        span = provenance.get('selection', {}).get('head_span')
        position = provenance.get('annotation', {}).get('position')
        candidates = [span]
        if isinstance(position, list) and len(position) == 2 and type(position[0]) is int:
            candidates.append([position[0], position[0] + len(head)])
        for candidate in candidates:
            if (isinstance(candidate, list) and len(candidate) == 2
                    and all(type(i) is int for i in candidate)
                    and 0 <= candidate[0] < candidate[1] <= len(sentence)
                    and sentence[candidate[0]:candidate[1]].casefold() == head.casefold()):
                saved.add(tuple(candidate))
    if saved:
        spans, method = sorted(saved), 'saved_offset'
    else:
        pattern = (r'(?<!\w)(' + re.escape(head) + ')' +
                   ''.join(r'(?:\s+|-)'+re.escape(word) for word in words[1:]) + r'(?!\w)')
        spans = [match.span(1) for match in re.finditer(pattern, sentence, re.IGNORECASE)]
        method = 'target_match'
        if not spans:
            spans = [match.span() for match in re.finditer(
                r'(?<!\w)' + re.escape(head) + r'(?!\w)', sentence, re.IGNORECASE)]
            method = 'head_match'
            if len(spans) > 1 and len(words) > 1:
                # Prefer the closest head preceding a matching ordered tail.
                tail = r'.*?'.join(r'(?<!\w)'+re.escape(word)+r'(?!\w)' for word in words[1:])
                pairs = [(match.start(), start, end)
                         for start, end in spans
                         for match in [re.search(tail, sentence[end:], re.IGNORECASE | re.DOTALL)]
                         if match is not None]
                if pairs:
                    closest = min(distance for distance, _, _ in pairs)
                    spans = [(start, end) for distance, start, end in pairs if distance == closest]
                    method = 'separated_target_match'
    if not spans:
        raise ValueError(f'cannot locate target head {head!r} in source {source.get("source_id", "")}')
    start, end = spans[0]
    return {'text': sentence[start:end], 'span': [start, end], 'mapping_method': method,
            'ambiguous': len(spans) > 1, 'candidate_spans': [list(span) for span in spans]}


def annotation_payload(source, mode=DEFAULT_ANNOTATION_MODE):
    validate_mode(mode)
    if mode == 'full-construction':
        return {key: source[key] for key in ('source_sentence', 'target_pv', 'target_pv_lemma')}
    if 'target_head' in source:
        # Already rendered payload passed to the paid adapter.
        payload = {key: source[key] for key in TEMPLATE_FIELDS[mode]}
        for name in ('target_head', 'target_word'):
            word, start = payload[name], payload[name + '_start']
            if (not isinstance(word, str) or not word or type(start) is not int
                    or not 0 <= start < len(payload['source_sentence'])
                    or payload['source_sentence'][start:start + len(word)] != word):
                raise ValueError(f'particle annotation requires a matching source character start index for {name}')
        return payload
    mapping = particle_targets(source)
    return {'source_sentence': source['source_sentence'], 'target_head': mapping['head']['text'],
            'target_head_start': mapping['head']['span'][0], 'target_word': mapping['word']['text'],
            'target_word_start': mapping['word']['span'][0]}


def particle_targets(source):
    """Locate two separate candidate words without asserting their relationship."""
    sentence = source['source_sentence']
    words = source['target_pv'].split()
    head = head_target(source)
    # Compact corpus targets can contain an object pronoun: e.g. got it on.
    tail = [word for word in words[1:] if word.casefold() not in
            {'it', 'him', 'her', 'them', 'me', 'us', 'you'}]
    if not tail:
        raise ValueError(f'cannot identify candidate target word in {source["target_pv"]!r}')
    word = tail[0]
    saved = set()
    for contribution in source.get('contributions', []):
        selection = contribution['record'].get('provenance', {}).get('selection', {})
        span = selection.get('particle_span')
        if (selection.get('head_span') == head['span'] and isinstance(span, list) and len(span) == 2
                and all(type(i) is int for i in span) and 0 <= span[0] < span[1] <= len(sentence)
                and sentence[span[0]:span[1]].casefold() == word.casefold()):
            saved.add(tuple(span))
    if saved:
        spans, method = sorted(saved), 'saved_offset'
    else:
        spans = [match.span() for match in re.finditer(
            r'(?<!\w)' + re.escape(word) + r'(?!\w)', sentence, re.IGNORECASE)
                 if match.start() >= head['span'][1]]
        method = 'following_word_match'
        if not spans:
            spans = [match.span() for match in re.finditer(
                r'(?<!\w)' + re.escape(word) + r'(?!\w)', sentence, re.IGNORECASE)]
            spans.sort(key=lambda span: abs(span[0] - head['span'][0]))
            method = 'preceding_word_match'
    if not spans:
        raise ValueError(f'cannot locate target word {word!r} for {source.get("source_id", "")}')
    start, end = spans[0]
    target = {'text': sentence[start:end], 'span': [start, end], 'mapping_method': method,
              'ambiguous': len(spans) > 1, 'candidate_spans': [list(span) for span in spans]}
    return {'head': head, 'word': target, 'ambiguous': head['ambiguous'] or target['ambiguous']}
