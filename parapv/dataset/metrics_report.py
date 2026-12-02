"""Aggregations for paired ParaPV measurements."""

from collections import Counter, defaultdict
from statistics import mean, median, pstdev

from parapv.dataset.metrics_frequency import BANDS
from parapv.dataset.metrics_values import FORMS, TRANSITIONS
from parapv.dataset.prepare import DATASETS
from parapv.pipeline.prompts import MODES
from parapv.tools.meaning import CORE, FULL

JOINT = 'meaning_preserved_and_target_replaced'
OUTCOMES = ('both', 'basic_only', 'pv_span_only', 'neither')
NUMERIC = (
    'source_length_words', 'paraphrase_length_words', 'length_difference_words', 'percent_modified',
    'bertscore.precision', 'bertscore.recall', 'bertscore.f1', 'cola.class_1_probability',
    f'jev_meaning.{FULL}', f'jev_meaning.{CORE}',
)
CATEGORICAL = {
    'exact_source_copy': (False, True), 'target_pv_retained': (False, True),
    'target_only_edit': (False, True), JOINT: (False, True),
    'source_sentence_form': FORMS, 'sentence_form': FORMS,
    'cola.label': ('unacceptable', 'acceptable'),
}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def numeric_summary(values, total):
    return {'valid': len(values), 'missing': total - len(values),
            'mean': mean(values) if values else None,
            'median': median(values) if values else None,
            'standard_deviation': pstdev(values) if values else None}


def categorical_summary(values, total, labels):
    counts = Counter(values)
    return {'valid': len(values), 'missing': total - len(values),
            'categories': {str(label).lower(): {'count': counts[label], 'rate': ratio(counts[label], len(values))}
                           for label in labels}}


def values_for(rows, field):
    outer, _, inner = field.partition('.')
    values = (row[outer] if not inner else (row[outer] or {}).get(inner) for row in rows)
    return [value for value in values if value is not None]


def mode_summary(rows):
    total = len(rows)
    transitions = values_for(rows, 'sentence_form_transition')
    counts = Counter(transitions)
    transition_summary = {'valid': len(transitions), 'missing': total - len(transitions), 'categories': {}}
    for source in FORMS:
        denominator = sum(counts[f'{source}_to_{form}'] for form in FORMS)
        for form in FORMS:
            name = f'{source}_to_{form}'
            transition_summary['categories'][name] = {
                'count': counts[name], 'denominator': denominator, 'rate': ratio(counts[name], denominator),
            }
    return {
        'rows': total,
        'numeric': {field: numeric_summary(values_for(rows, field), total) for field in NUMERIC},
        'categorical': {
            **{field: categorical_summary(values_for(rows, field), total, labels)
               for field, labels in CATEGORICAL.items()},
            'sentence_form_transition': transition_summary,
        },
    }


def paired_joint(pairs):
    counts = Counter()
    for basic, pv_span in pairs:
        if basic[JOINT] is not None and pv_span[JOINT] is not None:
            label = {(True, True): 'both', (True, False): 'basic_only',
                     (False, True): 'pv_span_only', (False, False): 'neither'}
            counts[label[basic[JOINT], pv_span[JOINT]]] += 1
    valid = sum(counts.values())
    return {'valid': valid, 'excluded': len(pairs) - valid,
            'outcomes': {name: {'count': counts[name], 'rate': ratio(counts[name], valid)}
                         for name in OUTCOMES},
            'pv_span_minus_basic_pp': ratio(100 * (counts['pv_span_only'] - counts['basic_only']), valid)}


def group_summary(pairs):
    return {'sources': len(pairs), 'paired_joint': paired_joint(pairs),
            'modes': {mode: mode_summary([pair[i] for pair in pairs]) for i, mode in enumerate(MODES)}}


def equal_lemma_summary(pairs):
    by_lemma = defaultdict(list)
    for pair in pairs:
        by_lemma[pair[0]['target_pv_lemma']].append(pair)
    groups = [group_summary(group) for group in by_lemma.values()]
    size = len(groups)

    def distribution(values):
        return numeric_summary([value for value in values if value is not None], size)

    modes = {}
    for mode in MODES:
        metrics = [group['modes'][mode] for group in groups]
        modes[mode] = {
            'numeric': {name: distribution(metric['numeric'][name]['mean'] for metric in metrics)
                        for name in NUMERIC},
            'categorical': {
                name: {str(label).lower(): distribution(
                    metric['categorical'][name]['categories'][str(label).lower()]['rate'] for metric in metrics)
                    for label in labels}
                for name, labels in {**CATEGORICAL, 'sentence_form_transition': TRANSITIONS}.items()
            },
        }
    joint = [group['paired_joint'] for group in groups]
    return {
        'lemmas': size, 'modes': modes,
        'paired_joint': {
            'outcomes': {name: distribution(pair['outcomes'][name]['rate'] for pair in joint) for name in OUTCOMES},
            'pv_span_minus_basic_pp': distribution(pair['pv_span_minus_basic_pp'] for pair in joint),
        },
    }


def frequency_band_view(pairs, frequencies, view, labels=BANDS):
    bands = {}
    for label in labels:
        selected = [pair for pair in pairs if frequencies[pair[0]['target_pv_lemma']][view] == label]
        bands[label] = {'source_weighted': group_summary(selected), 'equal_lemma': equal_lemma_summary(selected)}
    return bands


def frequency_views(pairs, frequencies):
    return {
        'parapv_band': frequency_band_view(pairs, frequencies, 'parapv_band'),
        'mccarthy_band': frequency_band_view(pairs, frequencies, 'mccarthy_band', (*BANDS, 'unmatched')),
    }


def summarize(rows, frequencies):
    pairs = list(zip(rows[::2], rows[1::2]))
    return {
        'overall': group_summary(pairs),
        'by_corpus': {dataset: group_summary([pair for pair in pairs if dataset in pair[0]['datasets']])
                      for dataset in DATASETS},
        'frequency_views': frequency_views(pairs, frequencies),
    }


def display(value):
    if value is None:
        return '—'
    return str(value) if isinstance(value, (int, str)) else f'{value:.4f}'


def markdown_table(lines, headers, rows):
    for row in (headers, ['---'] * len(headers), *rows):
        lines.append('| ' + ' | '.join(display(value) for value in row) + ' |')
    lines.append('')


def render_group(lines, group, *, paired_measure=None):
    joint = group['paired_joint']
    paired_outcomes = (f'{paired_measure} outcomes for paired paraphrases'
                       if paired_measure else 'Paired joint outcomes')
    lines.extend([f"{group['sources']:,} sources. {paired_outcomes} use {joint['valid']:,} sources "
                  f"and exclude {joint['excluded']:,}. PV-span minus basic is "
                  f"{display(joint['pv_span_minus_basic_pp'])} percentage points.", ''])
    markdown_table(lines, ['Paired outcome', 'Count', 'Rate'],
                   [(name, value['count'], value['rate']) for name, value in joint['outcomes'].items()])
    for mode, stats in group['modes'].items():
        lines.extend([f'**{mode}**', ''])
        markdown_table(lines, ['Numeric metric', 'Valid', 'Missing', 'Mean', 'Median', 'Population SD'],
                       [(name, *[value[key] for key in ('valid', 'missing', 'mean', 'median', 'standard_deviation')])
                        for name, value in stats['numeric'].items()])
        markdown_table(lines, ['Categorical metric', 'Category', 'Valid', 'Missing', 'Count', 'Rate denominator', 'Rate'],
                       [(name, label, value['valid'], value['missing'], category['count'],
                         category.get('denominator', value['valid']), category['rate'])
                        for name, value in stats['categorical'].items() for label, category in value['categories'].items()])


def render_equal_lemma(lines, group):
    lines.extend([f"**Equal-lemma estimates ({group['lemmas']:,} evaluated lemmas)**", ''])
    joint = group['paired_joint']
    metrics = [('Paired', name, value) for name, value in joint['outcomes'].items()]
    metrics.append(('Paired', 'pv_span_minus_basic_pp', joint['pv_span_minus_basic_pp']))
    for mode, values in group['modes'].items():
        metrics.extend((mode, name, value) for name, value in values['numeric'].items())
        metrics.extend((mode, f'{name} = {label}', value) for name, labels in values['categorical'].items()
                       for label, value in labels.items())
    markdown_table(lines, ['Mode', 'Metric or category', 'Valid lemmas', 'Missing lemmas',
                           'Mean', 'Median', 'Population SD'],
                   [(mode, name, *[value[key] for key in ('valid', 'missing', 'mean', 'median', 'standard_deviation')])
                    for mode, name, value in metrics])


def render_report(summary):
    cohort, frequency = summary['cohort'], summary['frequency']
    lines = ['# ParaPV metrics', '', f"Run `{summary['run_id']}`.", '',
             f"Evaluated {cohort['selected_sources']:,} of {cohort['full_sources']:,} paired sources "
             f"({'smoke run' if cohort['smoke_run'] else 'full release'}).", '',
             'Joint success requires a Jev full-meaning probability of at least 0.70 and a usable '
             'paraphrase parse with no retained target lemma. Rates range from 0 to 1. '
             'Transition rates are conditional on source form among pairs with both forms available. '
             'A source contributes to every corpus it belongs to.', '',
             '## Overall', '']
    render_group(lines, summary['overall'])
    for dataset, group in summary['by_corpus'].items():
        lines.extend([f'## {dataset}', ''])
        render_group(lines, group)
    lines.extend(['## Frequency', '',
                  f"McCarthy matched {frequency['matched_lemmas']:,} of {frequency['parapv_lemmas']:,} lemmas "
                  f"({frequency['lemma_match_rate']:.2%}) and {frequency['matched_sources']:,} sources "
                  f"({frequency['source_match_rate']:.2%}). Spearman correlation on matched counts is "
                  f"{display(frequency['matched_count_spearman'])}.", '',
                  'Bands use full-cohort unique lemma counts for ParaPV and the full McCarthy table for '
                  'McCarthy. Boundary ties stay in the lower band. Equal-lemma estimates give each lemma '
                  'with valid data equal weight.', ''])
    render_frequency_views(lines, summary['frequency_views'])
    return '\n'.join(lines) + '\n'


def render_frequency_views(lines, views, *, paired_measure=None):
    for view, groups in views.items():
        for band, group in groups.items():
            lines.extend([f'### {view} · {band}', '', '**Source-weighted estimates**', ''])
            render_group(lines, group['source_weighted'], paired_measure=paired_measure)
            render_equal_lemma(lines, group['equal_lemma'])
