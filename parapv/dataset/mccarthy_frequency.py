"""Compare ParaPV and McCarthy frequencies with reviewed, analysis-only lemma repairs."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

from parapv.dataset.metrics import (
    DEFAULT_MCCARTHY, DEFAULT_WORK, archive_digest, normalize_targets, release_inputs,
    validate_publication, validate_rows,
)
from parapv.dataset.metrics_frequency import (
    BANDS, compare_mccarthy_counts, frequency_table_from_counts, load_mccarthy_counts, normalize_lemma,
)
from parapv.dataset.metrics_report import (
    JOINT, categorical_summary, display, frequency_band_view, frequency_views, markdown_table,
    numeric_summary, render_frequency_views,
)
from parapv.dataset.metrics_values import MEANING_THRESHOLD, parse_metrics, target_measurements
from parapv.dataset.prepare import ROOT
from parapv.tools.paths import default_path_help
from parapv.pipeline.prompts import MODES
from parapv.sources.pv_parsing import build_stanza_pipeline, parse_unique_texts, parser_fingerprint
from parapv.tools.io import digest, file_hash, lock, read_json, write_bytes, write_json
from parapv.tools.jev import csv_bytes
from parapv.tools.meaning import FULL

DEFAULT_REPLACEMENTS = ROOT / 'parapv/data/analysis/mccarthy-lemma-replacements.csv'
ANALYSIS_VERSION = 10
REPLACEMENT_FIELDS = ('old_lemma', 'new_lemma', 'source_id', 'reason')
AUDIT_FIELDS = ('id', *REPLACEMENT_FIELDS, 'rule_scope', 'original_mccarthy_count',
                'repaired_mccarthy_count', 'basic_target_metrics', 'pv_span_target_metrics')
TARGET_FIELDS = ('target_pv_retained', 'target_only_edit', JOINT)
FREQUENCY_SUMMARY = 'frequency-summary.md'
MCCARTHY_COUNTS = 'mccarthy-lemma-counts.csv'
MATCHED_BAND = 'parapv_mccarthy_matched_band'
REPORT_FILES = ('pv-frequency.csv', 'applied-replacements.csv', 'report.md', FREQUENCY_SUMMARY, MCCARTHY_COUNTS)
MEANING_PRESERVING_REPLACEMENT = 'Meaning-preserving PV replacement'
TARGET_ONLY_EDIT = 'Target-only edit'
MEANING_PRESERVING_TARGET_ONLY_EDIT = 'Meaning-preserving target-only edit'
MEAN_FULL_MEANING = 'Mean Jev full-meaning probability'


@dataclass(frozen=True)
class Replacement:
    old_lemma: str
    new_lemma: str
    source_id: str
    reason: str


def load_replacements(data, sources):
    saved_lemmas = {row['source_id']: row['target_pv_lemma'] for row in sources}
    all_lemmas = set(saved_lemmas.values())
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''), strict=True)
    if reader.fieldnames != list(REPLACEMENT_FIELDS):
        raise ValueError(f"replacement CSV requires columns {','.join(REPLACEMENT_FIELDS)}")
    global_rules, source_rules = {}, {}
    for row in reader:
        if set(row) != set(REPLACEMENT_FIELDS) or any(value is None for value in row.values()):
            raise ValueError(f'malformed replacement rule at line {reader.line_num}')
        old = normalize_lemma(row['old_lemma'])
        new = normalize_lemma(row['new_lemma'])
        sid, reason = row['source_id'].strip(), row['reason'].strip()
        if old not in all_lemmas or len(new.split()) < 2 or not reason:
            raise ValueError(f'unknown lemma, invalid replacement, or missing reason at line {reader.line_num}')
        rule = Replacement(old, new, sid, reason)
        if sid:
            if sid in source_rules or saved_lemmas.get(sid) != old:
                raise ValueError(f'duplicate, unknown, or mismatched source ID at line {reader.line_num}')
            source_rules[sid] = rule
        else:
            if old in global_rules or old == new:
                raise ValueError(f'duplicate or unchanged global rule at line {reader.line_num}')
            global_rules[old] = rule
    for rule in source_rules.values():
        inherited = global_rules.get(rule.old_lemma)
        default = inherited.new_lemma if inherited else rule.old_lemma
        if rule.new_lemma == default:
            raise ValueError(f'redundant source rule for {rule.source_id}')
    return global_rules, source_rules


def apply_replacements(sources, global_rules, source_rules):
    repaired, changed = [], {}
    for row in sources:
        sid, old = row['source_id'], row['target_pv_lemma']
        rule = source_rules.get(sid, global_rules.get(old))
        if rule is not None and rule.new_lemma != old:
            changed[sid] = rule
            row = {**row, 'target_pv_lemma': rule.new_lemma}
        repaired.append(row)
    return repaired, changed


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def saved_measurements(work, sources, release_hashes, metrics_run):
    manifest = work / 'exports/comparison-report.json'
    manifest_bytes = manifest.read_bytes()
    if sha256(manifest_bytes) != release_hashes[manifest.name]:
        raise ValueError('release manifest changed during validation')
    binding = json.loads(manifest_bytes)['final_dataset'].get('metrics')
    if metrics_run is None:
        if not binding:
            raise ValueError('release has no attached metrics run, supply --metrics-run')
        run_id = binding['run_id']
        if run_id != 'full-' + digest(binding['configuration']):
            raise ValueError('invalid metrics run ID in release manifest')
        metrics_run = work / 'metrics' / run_id

    summary_bytes = (metrics_run / 'summary.json').read_bytes()
    summary = json.loads(summary_bytes)
    config = summary['configuration']
    run_id = 'full-' + digest(config)
    if config.get('limit') is not None or summary['cohort'].get('smoke_run') is not False:
        raise ValueError('frequency analysis requires completed full-cohort metrics')
    if validate_publication(metrics_run, config, run_id) != summary:
        raise ValueError('metrics summary changed during validation')
    if config.get('input_kind') == 'final_archive':
        aligned = config['input_sha256'].get('scoring_inputs') == archive_digest(sources)
    else:
        aligned = all(config['input_sha256'].get(key) == value for key, value in release_hashes.items())
    if not aligned:
        raise ValueError('metrics inputs differ from the current release')
    input_hashes = {**summary['output_sha256'], 'summary.json': sha256(summary_bytes)}
    if binding and binding['run_id'] == run_id and input_hashes != binding['output_sha256']:
        raise ValueError('metrics hashes differ from the release manifest')
    rows = (metrics_run / 'per-paraphrase.jsonl').read_bytes()
    if sha256(rows) != input_hashes['per-paraphrase.jsonl']:
        raise ValueError('metrics rows changed during validation')
    measured = [json.loads(line) for line in rows.splitlines()]
    validate_rows(measured, sources)
    return run_id, input_hashes, measured


def parser_configuration(*, download_models=False):
    import torch

    return parser_fingerprint(cpu=not torch.cuda.is_available(), download_models=download_models)


def reparse(sources, use_gpu):
    texts = [text for row in sources for text in (
        row['source_sentence'],
        *(row['references'][mode]['selected_reference_sentence'] for mode in MODES),
    )]
    nlp = build_stanza_pipeline(use_gpu=use_gpu, local_only=True)
    return parse_unique_texts(nlp, texts, batch_size=16, extractor=parse_metrics)


def resolve_source_target(source, rule, parsed):
    if parsed is None:
        return None
    surface = normalize_lemma(source['target_pv'])
    candidates = [vpc for vpc in parsed['vpcs']
                  if vpc['lemma'] in (rule.old_lemma, rule.new_lemma)
                  and normalize_lemma(vpc['surface']) == surface]
    if len(candidates) != 1:
        return None
    target, = candidates
    if any(vpc is not target and vpc['lemma'] == rule.new_lemma for vpc in parsed['vpcs']):
        return None
    return {**parsed, 'vpcs': [{**vpc, 'lemma': rule.new_lemma} if vpc is target else vpc
                               for vpc in parsed['vpcs']]}


def repair_target_metrics(saved, source, rule, parsed):
    original = source['source_sentence']
    paraphrase = source['references'][saved['mode']]['selected_reference_sentence']
    source_parse = resolve_source_target(source, rule, parsed[original])
    paraphrase_parse = source_parse if paraphrase == original else parsed[paraphrase]
    output_lemmas = {vpc['lemma'] for vpc in paraphrase_parse['vpcs']} if paraphrase_parse else set()
    unavailable = None
    if parsed[original] is None:
        unavailable = 'unusable_source_parse'
    elif source_parse is None:
        unavailable = 'corrected_source_target_missing_or_ambiguous'
    elif rule.old_lemma in output_lemmas and rule.new_lemma not in output_lemmas:
        unavailable = 'paraphrase_parse_uses_original_lemma'
    if unavailable:
        target = dict.fromkeys(TARGET_FIELDS)
        reasons = dict.fromkeys(TARGET_FIELDS, unavailable)
    else:
        target, reasons = target_measurements(rule.new_lemma, source_parse, paraphrase_parse,
                                              saved['jev_meaning'][FULL])
    other_reasons = {key: value for key, value in saved['missing_reasons'].items() if key not in TARGET_FIELDS}
    row = {**saved, **target, 'target_pv_lemma': rule.new_lemma, 'missing_reasons': {**other_reasons, **reasons}}
    return row, {**target, 'missing_reasons': reasons}


def corrected_measurements(measured, repaired, changed, parsed, original_table, repaired_table):
    pairs, audit = [], []
    for source, basic, pv_span in zip(repaired, measured[::2], measured[1::2], strict=True):
        sid = source['source_id']
        rule = changed.get(sid)
        if rule is not None:
            basic, basic_target = repair_target_metrics(basic, source, rule, parsed)
            pv_span, span_target = repair_target_metrics(pv_span, source, rule, parsed)
            audit.append({
                'id': source['id'], 'old_lemma': rule.old_lemma, 'new_lemma': rule.new_lemma,
                'source_id': sid, 'reason': rule.reason, 'rule_scope': 'source' if rule.source_id else 'global',
                'original_mccarthy_count': original_table[rule.old_lemma]['mccarthy_count'],
                'repaired_mccarthy_count': repaired_table[rule.new_lemma]['mccarthy_count'],
                'basic_target_metrics': basic_target, 'pv_span_target_metrics': span_target,
            })
        pairs.append((basic, pv_span))
    return pairs, audit


def render_report(summary):
    repair = summary['repairs']
    lines = ['# ParaPV and McCarthy PV frequencies', '',
             f"Compared {summary['sources']:,} paired sources. Applied corrections to "
             f"{repair['changed_sources']:,} sources. {repair['gained_match']:,} gained a McCarthy match "
             f"and {repair['lost_match']:,} lost one.", '',
             f"{repair['paraphrases_with_unavailable_target_metrics']:,} repaired paraphrases have one or "
             'more unavailable target-dependent values. See the applied replacements CSV for reasons.', '',
             'McCarthy bands use its full frequency table. ParaPV bands use nearest-rank tertiles '
             'over the unique lemmas in each view. Boundary ties stay in the lower band. '
             'Equal-lemma estimates give each lemma with valid data equal weight.', '']
    markdown_table(lines, ['View', 'ParaPV lemmas', 'Matched lemmas', 'Matched sources', 'Spearman',
                           'ParaPV cutoffs', 'McCarthy cutoffs'], [
        (title, view['parapv_lemmas'], f"{view['matched_lemmas']:,} ({view['lemma_match_rate']:.2%})",
         f"{view['matched_sources']:,} ({view['source_match_rate']:.2%})",
         display(view['matched_count_spearman']),
         ', '.join(map(str, view['cutoffs']['parapv_band'])),
         ', '.join(map(str, view['cutoffs']['mccarthy_band'] or ())) or '—')
        for title, view in summary['frequency'].items()
    ])
    for title, views in summary['frequency_views'].items():
        lines.extend([f'## {title.title()} lemmas', ''])
        render_frequency_views(lines, views, paired_measure=MEANING_PRESERVING_REPLACEMENT)
    return ('\n'.join(lines) + '\n').encode('utf-8')


def percent(rate):
    return '—' if rate is None else f'{rate:.1%}'


def success_cell(stats):
    success = stats['categories']['true']
    return f"{percent(success['rate'])} ({success['count']:,}/{stats['valid']:,})"


def difference(low, high):
    return high - low if low is not None and high is not None else None


def success_gap(low, high):
    return difference(*(stats['categories']['true']['rate'] for stats in (low, high)))


def gap_cell(gap):
    return '—' if gap is None else f'{100 * gap:+.1f} pp'


def average_row(measure, weighting, unit, low, high, *, rate=False):
    format_value = percent if rate else display
    cells = []
    for stats in (low, high):
        count = stats['valid']
        units = unit if count == 1 else f'{unit}s'
        cells.append(f"{format_value(stats['mean'])} ({count:,} {units})")
    gap = difference(low['mean'], high['mean'])
    formatted_gap = gap_cell(gap) if rate else ('—' if gap is None else f'{gap:+.4f}')
    return (measure, weighting, *cells, formatted_gap)


def matched_frequency_view(pairs, counts):
    matched = [pair for pair in pairs if pair[0]['target_pv_lemma'] in counts]
    return frequency_band_view(matched, counts, MATCHED_BAND)


def summarize_target_only_success(by_lemma):
    per_lemma, valid = [], []
    total = 0
    for outcomes in by_lemma.values():
        total += len(outcomes)
        scores = [value for value in outcomes if value is not None]
        if scores:
            valid.extend(scores)
            per_lemma.append(sum(scores) / len(scores))
    return {**categorical_summary(valid, total, (False, True)),
            'equal_lemma': numeric_summary(per_lemma, len(by_lemma))}


def joint_target_only_by_band(pairs, frequencies, mccarthy_counts):
    results = []
    for _, targeted in pairs:
        joint, target_only = targeted[JOINT], targeted['target_only_edit']
        success = joint and target_only if joint is not None and target_only is not None else None
        results.append((targeted['target_pv_lemma'], success))
    views = {}
    for view, table, labels in (
        ('mccarthy_band', frequencies, (*BANDS, 'unmatched')),
        ('parapv_band', frequencies, BANDS),
        (MATCHED_BAND, mccarthy_counts, BANDS),
    ):
        by_band = {label: defaultdict(list) for label in labels}
        for lemma, success in results:
            if lemma in table:
                by_band[table[lemma][view]][lemma].append(success)
        views[view] = {label: summarize_target_only_success(scores) for label, scores in by_band.items()}
    return views


def render_count_comparison(lines, comparison, coverage):
    rows = []
    same_band = 0
    for band in BANDS:
        group = comparison['by_mccarthy_band'][band]
        counts = group['lemma_counts']
        same_band += counts[band]
        rows.append((band.title(), *(counts[label] for label in (*BANDS, 'absent')),
                     f"{group['parapv_sources']:,}"))
    lines.extend(['## How the two count sources line up', '',
                  f"{coverage['matched_lemmas']:,} of the {coverage['mccarthy_lemmas']:,} McCarthy lemmas "
                  f"occur in ParaPV and account for {coverage['matched_sources']:,} ParaPV sources. "
                  'The first four numeric columns count lemmas. The ParaPV bands here are based on counts '
                  'for the shared lemmas. The last column counts ParaPV sources.', ''])
    markdown_table(lines, ['McCarthy band', 'ParaPV low', 'ParaPV middle', 'ParaPV high',
                           'Absent in ParaPV', 'ParaPV sources'], rows)
    matched = coverage['matched_lemmas']
    if matched:
        rho = coverage['matched_count_spearman']
        rank_result = f' Spearman rank correlation between the two counts was {rho:.3f}.' if rho is not None else ''
        lines.extend([f'{same_band:,} of {matched:,} matched lemmas fell in the same band.{rank_result}', ''])


def frequency_result_rows(groups, strict):
    low, high = (groups[band] for band in ('low', 'high'))
    source_low, source_high = (group['source_weighted']['modes']['pv-span'] for group in (low, high))
    lemma_low, lemma_high = (group['equal_lemma']['modes']['pv-span'] for group in (low, high))
    rates = []
    for name, field in ((MEANING_PRESERVING_REPLACEMENT, JOINT), (TARGET_ONLY_EDIT, 'target_only_edit')):
        rates.append((name, source_low['categorical'][field], source_high['categorical'][field],
                      lemma_low['categorical'][field]['true'], lemma_high['categorical'][field]['true']))
    rates.append((MEANING_PRESERVING_TARGET_ONLY_EDIT, strict['low'], strict['high'],
                  strict['low']['equal_lemma'], strict['high']['equal_lemma']))

    rows = []
    for name, low_sources, high_sources, low_lemmas, high_lemmas in rates:
        rows.append((name, 'Source-weighted', success_cell(low_sources), success_cell(high_sources),
                     gap_cell(success_gap(low_sources, high_sources))))
        rows.append(average_row(name, 'Equal-lemma', 'lemma', low_lemmas, high_lemmas, rate=True))
    meaning_key = f'jev_meaning.{FULL}'
    rows.append(average_row(MEAN_FULL_MEANING, 'Source-weighted', 'paraphrase',
                            source_low['numeric'][meaning_key], source_high['numeric'][meaning_key]))
    rows.append(average_row(MEAN_FULL_MEANING, 'Equal-lemma', 'lemma',
                            lemma_low['numeric'][meaning_key], lemma_high['numeric'][meaning_key]))
    return rows


def frequency_band_description(boundaries):
    if boundaries is None:
        return 'Frequency cutoffs are unavailable for this grouping.'
    low, upper = boundaries
    middle = 'empty' if low == upper else f'{low + 1:,}–{upper:,}'
    return f'Low ≤{low:,}, middle {middle}, high ≥{upper + 1:,}.'


def render_frequency_summary(summary):
    views = summary['frequency_views']['repaired']
    coverage = summary['frequency']['repaired']
    comparison = summary['mccarthy_count_comparison']
    bases = (
        ('parapv_band', 'ParaPV source counts across the full cohort', coverage['cutoffs']['parapv_band'],
         f"The main analysis uses ParaPV source counts to group all {coverage['parapv_lemmas']:,} repaired "
         'ParaPV lemmas and evaluates their ParaPV paraphrases.'),
        (MATCHED_BAND, 'ParaPV source counts for shared McCarthy lemmas', comparison['matched_parapv_cutoffs'],
         f"This comparison uses ParaPV source counts to group the {coverage['matched_lemmas']:,} lemmas "
         f"shared with McCarthy and evaluates their {coverage['matched_sources']:,} ParaPV paraphrases."),
        ('mccarthy_band', 'External McCarthy frequencies for shared lemmas', coverage['cutoffs']['mccarthy_band'],
         f"The published counts for all {coverage['mccarthy_lemmas']:,} McCarthy lemmas determine the "
         f"frequency cutoffs. The results evaluate the same {coverage['matched_sources']:,} ParaPV "
         'paraphrases as the preceding table. Every rate and probability in this table comes from ParaPV.'),
    )
    primary_gap = success_gap(*(views['parapv_band'][band]['source_weighted']['modes']['pv-span']['categorical'][JOINT]
                                for band in ('low', 'high')))
    lines = [
        '# Are targeted paraphrases more reliable for high-frequency phrasal verbs?', '',
        'A phrasal verb (PV) combines a verb with a particle, as in *give up*. '
        'ParaPV provides a targeted paraphrase (PV-span) for each source sentence, generated with a '
        'prompt that identifies the target PV. '
        f'This analysis compares the targeted paraphrases for {summary["sources"]:,} ParaPV sources ' +
        ('using the approved target lemmas, or base forms, in the release.'
         if summary.get('materialized_lemmas') else
         'using reviewed corrections to the target lemmas, or base forms.'), '',
    ]
    if primary_gap is not None:
        lines.extend([
            'Using frequency within the full ParaPV cohort, the high-minus-low difference for '
            f'meaning-preserving PV replacement was {100 * primary_gap:+.1f} percentage points under source weighting.',
            '',
        ])
    strict = summary['joint_success_and_target_only']
    strict_source_gaps = [success_gap(strict[view]['low'], strict[view]['high']) for view, _, _, _ in bases]
    mccarthy_lemma_gaps = [
        difference(strict[view]['low']['equal_lemma']['mean'], strict[view]['high']['equal_lemma']['mean'])
        for view in ('mccarthy_band', MATCHED_BAND)
    ]
    if (all(gap is not None and gap > 0 for gap in strict_source_gaps)
            and all(gap is not None and gap < 0 for gap in mccarthy_lemma_gaps)):
        lines.extend([
            'Meaning-preserving target-only edits were also more frequent in every high band under source '
            'weighting. With equal weight per lemma, the high band had a lower rate in both groupings of '
            'the shared McCarthy lemmas.', '',
        ])
    lines.extend(['## What the measures mean', ''])
    markdown_table(lines, ['Measure', 'Definition'], [
        (MEANING_PRESERVING_REPLACEMENT,
         f'Jev full-meaning probability is at least {MEANING_THRESHOLD:.2f}, and a usable Stanza parse '
         'finds no retained target PV.'),
        (TARGET_ONLY_EDIT,
         'Stanza identifies the source target uniquely and verifies a replacement that preserves the '
         'surrounding parsed tokens. The paraphrase has no retained target PV.'),
        (MEANING_PRESERVING_TARGET_ONLY_EDIT,
         'The same paraphrase meets both criteria above. Both results must be available.'),
        (MEAN_FULL_MEANING,
         'Mean of the Jev probabilities that the paraphrase preserves the full source meaning, on a 0–1 scale.'),
    ])
    lines.extend([
        '**Source-weighted** results give each valid paraphrase equal weight. Rate cells show successes over '
        'valid paraphrases. Mean probability cells show the number of valid paraphrases.', '',
        '**Equal-lemma** results first calculate the rate or mean for each lemma, then average those values '
        'with equal weight. Parentheses show the number of lemmas with a valid result.', '',
        'High minus low is calculated before rounding. Differences for rates are in percentage points (pp). '
        'Differences for mean probabilities are on the 0–1 scale. An em dash marks an unavailable value.', '',
        '## How the groups are formed', '',
        'Each grouping sorts one count per lemma. The cutoffs are the counts at the one-third and two-thirds '
        'ranks, rounding each rank up. Ties at a cutoff stay in the lower band. Each ParaPV source inherits '
        'its target lemma’s band. The reliability tables compare the low and high bands.', '',
        'The first two tables group lemmas using ParaPV counts. The last table is an external-frequency check '
        'on the shared lemmas. It uses McCarthy’s published counts to assign frequency bands and ParaPV '
        'paraphrases to measure reliability.', '',
    ])
    lines.extend(['## Targeted paraphrase results', ''])
    for view, label, boundaries, population in bases:
        lines.extend([f'### {label}', '', f'{population} {frequency_band_description(boundaries)}', ''])
        markdown_table(lines, ['Measure', 'Weighting', 'Low frequency', 'High frequency', 'High minus low'],
                       frequency_result_rows(views[view], strict[view]))
    render_count_comparison(lines, comparison, coverage)
    mccarthy_low = views['mccarthy_band']['low']
    lines.extend([
        f"The McCarthy low band contains {mccarthy_low['source_weighted']['sources']:,} ParaPV sources "
        f"across {mccarthy_low['equal_lemma']['lemmas']:,} lemmas. The differences describe this cohort.", '',
        '## Sources', '',
        'Paraphrases and quality measures come from the final ParaPV release and the repaired frequency analysis. '
        'External counts come from the frequency table for McCarthy, Keller, and Carroll (2003). '
        '[Detecting a Continuum of Compositionality in Phrasal Verbs](https://aclanthology.org/W03-1810/)',
    ])
    return ('\n'.join(lines) + '\n').encode('utf-8')


def execute(work=DEFAULT_WORK, *, replacements=None, mccarthy_csv=DEFAULT_MCCARTHY,
            metrics_run=None, run=False):
    work = Path(work)
    sources, release_hashes = release_inputs(work)
    normalize_targets(sources)
    run_id, metrics_hashes, measured = saved_measurements(
        work, sources, release_hashes, Path(metrics_run) if metrics_run is not None else None)
    release = read_json(work / 'exports/comparison-report.json')['final_dataset']
    materialized = 'release_revision' in release
    if replacements is None and materialized:
        replacement_bytes = (','.join(REPLACEMENT_FIELDS) + '\n').encode()
    else:
        replacement_bytes = Path(replacements if replacements is not None else DEFAULT_REPLACEMENTS).read_bytes()
    global_rules, source_rules = load_replacements(replacement_bytes, sources)
    repaired, changed = apply_replacements(sources, global_rules, source_rules)
    external = Path(mccarthy_csv).read_bytes()
    external_counts = load_mccarthy_counts(external)
    original_table, original_coverage = frequency_table_from_counts(sources, external_counts)
    repaired_table, repaired_coverage = frequency_table_from_counts(repaired, external_counts)
    changes = Counter((original_table[rule.old_lemma]['mccarthy_count'] is not None,
                       repaired_table[rule.new_lemma]['mccarthy_count'] is not None)
                      for rule in changed.values())
    repairs = {'global_rules': len(global_rules), 'source_rules': len(source_rules),
               'changed_sources': len(changed), 'gained_match': changes[False, True],
               'lost_match': changes[True, False]}
    config = {'version': ANALYSIS_VERSION, 'release_sha256': release_hashes, 'metrics_run': run_id,
              'metrics_sha256': metrics_hashes, 'replacements_sha256': sha256(replacement_bytes),
              'mccarthy_sha256': sha256(external)}
    summary = {'status': 'preview', 'sources': len(sources), 'repairs': repairs,
               'frequency': {'original': original_coverage, 'repaired': repaired_coverage},
               'configuration': config}
    if materialized:
        summary['materialized_lemmas'] = True
    if not run:
        return summary

    config['stanza'] = parser_configuration() if changed else None
    analysis_id = digest(config)
    root = work / 'frequency-analysis'
    directory = root / analysis_id
    with lock(root):
        if directory.exists():
            saved = read_json(directory / 'summary.json')
            hashes = {name: file_hash(directory / name) for name in REPORT_FILES}
            if (saved.get('status') != 'complete' or saved.get('analysis_id') != analysis_id
                    or saved.get('configuration') != config or saved.get('output_sha256') != hashes):
                raise ValueError(f'invalid completed frequency analysis: {directory}')
            return saved

        parsed = reparse([row for row in repaired if row['source_id'] in changed],
                         config['stanza']['use_gpu']) if changed else {}
        corrected, audit = corrected_measurements(measured, repaired, changed, parsed, original_table, repaired_table)
        target_scores = [row[key] for row in audit for key in ('basic_target_metrics', 'pv_span_target_metrics')]
        repairs['paraphrases_with_unavailable_target_metrics'] = sum(
            bool(scores['missing_reasons']) for scores in target_scores)
        repairs['unavailable_target_metrics'] = {
            field: sum(scores[field] is None for scores in target_scores) for field in TARGET_FIELDS}
        original_pairs = list(zip(measured[::2], measured[1::2], strict=True))
        mccarthy_counts, comparison = compare_mccarthy_counts(
            repaired_table, external_counts, repaired_coverage['cutoffs']['mccarthy_band'])
        repaired_views = frequency_views(corrected, repaired_table)
        repaired_views[MATCHED_BAND] = matched_frequency_view(corrected, mccarthy_counts)
        summary.update(status='complete', analysis_id=analysis_id, frequency_views={
            'original': frequency_views(original_pairs, original_table),
            'repaired': repaired_views,
        }, mccarthy_count_comparison=comparison,
            joint_success_and_target_only=joint_target_only_by_band(corrected, repaired_table, mccarthy_counts))
        staged = root / f'.staging-{analysis_id}'
        write_bytes(staged / 'pv-frequency.csv', csv_bytes(list(repaired_table.values())))
        audit_bytes = csv_bytes(audit) if audit else (','.join(AUDIT_FIELDS) + '\r\n').encode('utf-8')
        write_bytes(staged / 'applied-replacements.csv', audit_bytes)
        write_bytes(staged / 'report.md', render_report(summary))
        write_bytes(staged / FREQUENCY_SUMMARY, render_frequency_summary(summary))
        counts_csv = csv_bytes(list(mccarthy_counts.values()))
        write_bytes(staged / MCCARTHY_COUNTS, counts_csv or
                    b'target_pv_lemma,mccarthy_count,parapv_count,mccarthy_band,parapv_mccarthy_matched_band\r\n')
        summary['output_sha256'] = {name: file_hash(staged / name) for name in REPORT_FILES}
        write_json(staged / 'summary.json', summary)
        staged.rename(directory)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m parapv.dataset.mccarthy_frequency', description=__doc__,
        epilog='The default previews match coverage. A run writes frequency comparisons, reports, and '
               'a repair audit under WORK_DIR/frequency-analysis/ANALYSIS_ID.',
    )
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK,
                        help='Workspace containing the completed paired release and metrics '
                             f'{default_path_help(DEFAULT_WORK)}')
    parser.add_argument('--lemma-replacements', type=Path, metavar='CSV',
                        help=f'Reviewed lemma repairs used for this analysis {default_path_help(DEFAULT_REPLACEMENTS)}')
    parser.add_argument('--mccarthy-csv', type=Path, default=DEFAULT_MCCARTHY, metavar='CSV',
                        help='McCarthy frequency table with pv and freq columns '
                             f'{default_path_help(DEFAULT_MCCARTHY)}')
    parser.add_argument('--metrics-run', type=Path, metavar='DIR',
                        help='Compatible full metrics directory. The default uses the run attached to the release.')
    parser.add_argument('--run', action='store_true',
                        help='Reparse repaired sources with local Stanza and publish the analysis. '
                             'Keep the release and its saved metrics as read-only inputs.')
    args = parser.parse_args(argv)
    try:
        summary = execute(args.work_dir, replacements=args.lemma_replacements, mccarthy_csv=args.mccarthy_csv,
                          metrics_run=args.metrics_run, run=args.run)
    except (ValueError, OSError, ImportError, KeyError, RuntimeError, csv.Error) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
    result = {key: summary[key] for key in ('status', 'sources', 'repairs', 'frequency')}
    if args.run:
        result['directory'] = str(args.work_dir / 'frequency-analysis' / summary['analysis_id'])
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
