"""Validate a completed archive metrics run and project the release details."""

import hashlib
import json
import math
from pathlib import Path

from parapv.dataset.metrics import archive_digest, normalize_targets, validate_publication, validate_rows
from parapv.dataset.metrics_values import FORMS, meaning_scores
from parapv.pipeline.prompts import MODES
from parapv.tools.io import digest

MODE_FIELDS = {'basic': 'basic', 'pv-span': 'pv_span'}


def number(value, low=-math.inf, high=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def mode_metrics(row):
    bert = row['bertscore']
    cola = row['cola']
    result = {
        'bertscore': {key: bert[key] for key in ('precision', 'recall')} if bert is not None else None,
        'cola_class_1_probability': cola['class_1_probability'] if cola is not None else None,
        **{key: row[key] for key in ('percent_modified', 'target_pv_retained', 'target_only_edit', 'sentence_form')},
    }
    probability = result['cola_class_1_probability']
    if ((bert is not None and not all(number(value) for value in result['bertscore'].values()))
            or (cola is not None and not number(probability, 0, 1))
            or not number(result['percent_modified'], 0, 100)
            or any(result[key] is not None and type(result[key]) is not bool
                   for key in ('target_pv_retained', 'target_only_edit'))):
        raise ValueError('invalid release metric value')
    return result


def source_form_and_reason(row):
    form = row['source_sentence_form']
    reasons = row['missing_reasons']
    if (form is not None and form not in FORMS
            or not isinstance(reasons, dict)
            or any(not isinstance(reason, str) for reason in reasons.values())):
        raise ValueError('invalid source sentence form or missing reasons')
    return form, reasons.get('source_sentence_form')


def project_details(sources, by_key):
    details = []
    for source in sources:
        number = source['id']
        basic, pv_span = (by_key[number, mode] for mode in MODES)
        source_form, source_reason = source_form_and_reason(basic)
        if (source_form, source_reason) != source_form_and_reason(pv_span):
            raise ValueError(f'metrics disagree on source sentence form or missing reason for ID {number}')
        meaning = {mode: meaning_scores(source, mode) for mode in MODES}
        if any(by_key[number, mode]['jev_meaning'] != meaning[mode] for mode in MODES):
            raise ValueError(f'metrics Jev meaning differs from archive for ID {number}')
        meta = source['metadata']
        details.append({
            'id': number, 'record_ids': meta['record_ids'],
            'jev_annotation': {
                'source_construction': meta['jev_annotation']['verb_construction'],
                'meaning_retainment': {MODE_FIELDS[mode]: meaning[mode] for mode in MODES},
            },
            'metrics': {
                'source_sentence_form': source_form,
                'basic': mode_metrics(basic),
                'pv_span': mode_metrics(pv_span),
            },
        })
    return details


def headline_metrics(group):
    def rounded(value):
        return None if value is None else round(value, 3)

    result = {}
    for mode in MODES:
        stats = group['modes'][mode]
        numeric, categorical = stats['numeric'], stats['categorical']
        result[MODE_FIELDS[mode]] = {
            'mean_percent_modified': rounded(numeric['percent_modified']['mean']),
            'mean_full_meaning_preserved': rounded(numeric['jev_meaning.full_meaning_preserved']['mean']),
            **{f'{field}_rate': rounded(categorical[field]['categories']['true']['rate'])
               for field in ('target_pv_retained', 'target_only_edit', 'meaning_preserved_and_target_replaced')},
            'target_only_edit_missing': categorical['target_only_edit']['missing'],
        }
    return result


def release_stats(dataset, report, sources):
    overall, by_corpus = report['overall'], report['by_corpus']
    counts = {name: group['selected_sources'] for name, group in dataset['corpora'].items()}
    if (overall['sources'] != dataset['selected_sources']
            or any(group['sources'] != counts.get(name, 0) for name, group in by_corpus.items())
            or counts.keys() - by_corpus.keys()):
        raise ValueError('metrics summary source counts differ from the release cohort')
    lemmas = set()
    lemmas_by_corpus = {name: set() for name in counts}
    for source in sources:
        lemma = source['target_pv_lemma']
        lemmas.add(lemma)
        for name in source['datasets']:
            lemmas_by_corpus[name].add(lemma)
    return {
        'dataset': {**{key: dataset[key] for key in ('prepared_sources', 'selected_sources', 'original_records')},
                    'selected_sources_by_corpus': counts},
        'metrics': {
            'overall': {'pv_types': len(lemmas), **headline_metrics(overall)},
            'by_corpus': {
                name: {'pv_types': len(lemmas_by_corpus[name]), **headline_metrics(by_corpus[name])}
                for name in counts
            },
        },
    }


def load_metrics(path, replay, *, revision=None, include_rows=False):
    summary, data, _ = replay.dataset
    path = Path(path).resolve()
    summary_bytes = (path / 'summary.json').read_bytes()
    report = json.loads(summary_bytes)
    config = report['configuration']
    run_id = 'full-' + digest(config)
    if config.get('release_revision') != revision:
        raise ValueError('metrics release decisions differ from the requested release')
    count = len(data)
    cohort = report['cohort']
    if (config.get('input_kind') != 'final_archive' or config['limit'] is not None
            or path.name != run_id or cohort['smoke_run'] is not False
            or any(cohort[key] != count for key in ('selected_sources', 'full_sources'))
            or any(cohort[key] != count * len(MODES) for key in ('selected_paraphrases', 'full_paraphrases'))):
        raise ValueError('--metrics-run requires a completed full metrics run from the final archive')
    if validate_publication(path, config, run_id) != report:
        raise ValueError('metrics publication changed during validation')

    sources = replay.scoring_rows()
    normalize_targets(sources)
    if config['input_sha256'].get('scoring_inputs') != archive_digest(sources):
        raise ValueError('metrics scoring inputs differ from the final archive')

    report_bytes = (path / 'per-paraphrase.jsonl').read_bytes()
    if hashlib.sha256(report_bytes).hexdigest() != report['output_sha256']['per-paraphrase.jsonl']:
        raise ValueError('metrics publication changed during validation')
    by_key = {}
    for line in report_bytes.splitlines():
        row = json.loads(line)
        if not isinstance(row, dict) or type(row.get('id')) is not int or not isinstance(row.get('mode'), str):
            raise ValueError('invalid metrics ID or mode')
        key = row['id'], row['mode']
        if key in by_key:
            raise ValueError('duplicate metrics ID and mode')
        by_key[key] = row
    expected = [(source['id'], mode) for source in sources for mode in MODES]
    if by_key.keys() != set(expected):
        raise ValueError('metrics ID and mode coverage differs from the final archive')
    validate_rows([by_key[key] for key in expected], sources)
    details = project_details(sources, by_key)
    if revision is not None:
        for source, detail in zip(sources, details, strict=True):
            detail['target_pv_lemma'] = source['target_pv_lemma']
    release_rows = [{'id': row['id'], 'target_pv': row['target_pv'], 'source': row['source'],
                     'basic': row['basic_rephrase'], 'pv_span': row['pv_rephrase']} for row in data]
    result = (summary, release_rows, details), {
        'run_id': run_id, 'configuration': config,
        'output_sha256': {**report['output_sha256'], 'summary.json': hashlib.sha256(summary_bytes).hexdigest()},
    }, report
    return (*result, by_key) if include_rows else result
