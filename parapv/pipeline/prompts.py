"""Versioned generation inputs and conservative, informational edit checks."""
from functools import cache
from pathlib import Path
from string import Formatter

MODES = ('basic', 'pv-span')
STYLES = ('normal', 'naturalistic')
# Legacy instruction constants; execution reads the editable templates below.
PROMPT = 'Paraphrase the following sentence. Return only the paraphrase.'
PV_PROMPT = ('Replace only the designated target expression in the following sentence with an expression that is semantically equivalent within the sentence context. '
             'Keep all other text unchanged. Return only the complete sentence.')
PROMPT_DIRECTORY = Path(__file__).resolve().parents[1] / 'prompts' / 'generation'
TEMPLATE_FIELDS = {
    'basic': {'source_sentence'},
    'pv-span': {'source_sentence', 'target_pv', 'target_pv_lemma'},
}


@cache
def _read_template(path):
    # Freeze each mode at first use so edits cannot change requests mid-run.
    return path.read_text(encoding='utf-8').strip()


def format_generation(template, payload, mode):
    if mode not in MODES:
        raise ValueError(f'unknown prompt mode: {mode}')
    try:
        if not template.strip():
            raise ValueError('empty template')
        fields = {field for _, field, _, _ in Formatter().parse(template) if field is not None}
        unknown = fields - TEMPLATE_FIELDS[mode]
        if unknown:
            raise ValueError(f'unknown placeholders: {", ".join(sorted(unknown))}')
        required = {'source_sentence', 'target_pv'} if mode == 'pv-span' else {'source_sentence'}
        missing = required - fields
        if missing:
            raise ValueError(f'missing placeholders: {", ".join(sorted(missing))}')
        return template.format_map(payload)
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise ValueError(f'invalid {mode} generation template: {exc}') from exc


def prompt_text(mode, style='normal'):
    if mode not in MODES:
        raise ValueError(f'unknown prompt mode: {mode}')
    if style not in STYLES:
        raise ValueError(f'unknown prompt style: {style}')
    suffix = '-naturalistic' if style == 'naturalistic' else ''
    template = _read_template(PROMPT_DIRECTORY / f'{mode}{suffix}.txt')
    format_generation(template, {field: 'example' for field in TEMPLATE_FIELDS[mode]}, mode)
    return template


def generation_input(sentence, mode='basic', *, target_pv=None, target_pv_lemma=None, template=None, prompt_style='normal'):
    if mode == 'pv-span' and (not target_pv or not target_pv_lemma):
        raise ValueError('pv-span generation requires the saved target surface and lemma')
    return format_generation(prompt_text(mode, prompt_style) if template is None else template, {
        'source_sentence': sentence, 'target_pv': target_pv, 'target_pv_lemma': target_pv_lemma,
    }, mode)


def edit_diagnostics(source, reference):
    sentence, target = source['source_sentence'], source['target_pv']
    occurrences = sentence.count(target)
    result = {'literal_source_occurrences': occurrences, 'reference_unchanged': reference == sentence,
              'target_surface_present_in_reference': target in reference,
              'outside_span_unchanged': None, 'replacement_changed': None,
              'pv_only_edit_verified': None, 'replacement_text': None,
              'status': 'unverifiable'}
    if occurrences != 1:
        result['reason'] = 'target_not_literal_or_separated' if not occurrences else 'repeated_target'
        return result
    prefix, suffix = sentence.split(target)
    outside = (reference.startswith(prefix) and reference.endswith(suffix)
               and len(reference) >= len(prefix) + len(suffix))
    replacement = reference[len(prefix):len(reference) - len(suffix) if suffix else None] if outside else None
    changed = bool(replacement) and replacement != target if outside else None
    return {**result, 'status': 'verified', 'outside_span_unchanged': outside,
            'replacement_changed': changed, 'replacement_text': replacement,
            'pv_only_edit_verified': outside and changed is True}
