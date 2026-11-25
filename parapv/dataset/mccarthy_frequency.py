"""Compare ParaPV and McCarthy frequencies with reviewed, analysis-only lemma repairs."""

import argparse
from collections import Counter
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
from parapv.dataset.metrics_frequency import frequency_table, normalize_lemma
from parapv.dataset.metrics_report import JOINT, display, frequency_views, markdown_table, render_frequency_views
from parapv.dataset.metrics_values import MEANING_THRESHOLD, parse_metrics, target_measurements
from parapv.dataset.prepare import ROOT
from parapv.pipeline.prompts import MODES
from parapv.sources.pv_parsing import build_stanza_pipeline, parse_unique_texts, parser_fingerprint
from parapv.tools.io import digest, file_hash, lock, read_json, write_bytes, write_json
from parapv.tools.jev import csv_bytes
from parapv.tools.meaning import FULL

DEFAULT_REPLACEMENTS = ROOT / 'parapv/data/analysis/mccarthy-lemma-replacements.csv'
ANALYSIS_VERSION = 3
REPLACEMENT_FIELDS = ('old_lemma', 'new_lemma', 'source_id', 'reason')
AUDIT_FIELDS = ('id', *REPLACEMENT_FIELDS, 'rule_scope', 'original_mccarthy_count',
                'repaired_mccarthy_count', 'basic_target_metrics', 'pv_span_target_metrics')
TARGET_FIELDS = ('target_pv_retained', 'target_only_edit', JOINT)
FREQUENCY_SUMMARY = 'frequency-summary.md'
REPORT_FILES = ('pv-frequency.csv', 'applied-replacements.csv', 'report.md', FREQUENCY_SUMMARY)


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


def parser_configuration():
    import torch

    return parser_fingerprint(cpu=not torch.cuda.is_available(), download_models=False)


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
        render_frequency_views(lines, views)
    return ('\n'.join(lines) + '\n').encode('utf-8')


def percent(rate):
    return '—' if rate is None else f'{rate:.1%}'


def joint_success_cell(stats):
    success = stats['categories']['true']
    return f"{percent(success['rate'])} ({success['count']:,}/{stats['valid']:,})"


def render_frequency_summary(summary):
    views = summary['frequency_views']['repaired']
    cutoffs = summary['frequency']['repaired']['cutoffs']
    joint_rows, secondary_rows, gaps = [], [], []
    for view, label in (('mccarthy_band', 'McCarthy corpus counts'), ('parapv_band', 'ParaPV source counts')):
        boundaries = cutoffs[view]
        low_cutoff, high_cutoff = (f'≤{boundaries[0]:,}', f'>{boundaries[1]:,}') if boundaries else ('—', '—')
        low, high = (views[view][band]['source_weighted']['modes']['pv-span'] for band in ('low', 'high'))
        low_joint, high_joint = (mode['categorical'][JOINT] for mode in (low, high))
        low_rate, high_rate = (joint['categories']['true']['rate'] for joint in (low_joint, high_joint))
        gap = 100 * (high_rate - low_rate) if low_rate is not None and high_rate is not None else None
        gaps.append(gap)
        joint_rows.append((label, low_cutoff, joint_success_cell(low_joint), high_cutoff,
                           joint_success_cell(high_joint), '—' if gap is None else f'{gap:+.1f} pp'))
        equal_lemma = [views[view][band]['equal_lemma']['modes']['pv-span']['categorical'][JOINT]['true']['mean']
                       for band in ('low', 'high')]
        meaning = [mode['numeric'][f'jev_meaning.{FULL}']['mean'] for mode in (low, high)]
        full_sentence = [mode['categorical']['sentence_form']['categories']['full_sentence']['rate']
                         for mode in (low, high)]
        secondary_rows.extend([
            (label, 'Equal-lemma joint success', *map(percent, equal_lemma)),
            (label, 'Mean Jev full-meaning probability', *map(display, meaning)),
            (label, 'Full-sentence rate', *map(percent, full_sentence)),
        ])

    lines = ['# Targeted paraphrase reliability by PV frequency', '',
             'This comparison uses the repaired lemmas for the PV-span paraphrases.', '']
    if all(gap is not None and gap > 0 for gap in gaps):
        lines.extend(['Joint success was higher for high-frequency PVs under both frequency measures.', ''])
    lines.extend([
        f'Joint success requires a Jev full-meaning probability of at least {MEANING_THRESHOLD:.2f} '
        'and a usable paraphrase parse with no retained target PV. Counts in parentheses are '
        'successes over valid sources. pp means percentage points.', '',
    ])
    markdown_table(lines, ['Frequency basis', 'Low cutoff', 'Low success', 'High cutoff',
                           'High success', 'High minus low'], joint_rows)
    lines.extend(['Equal-lemma joint success gives each lemma with valid scores the same weight.', ''])
    markdown_table(lines, ['Frequency basis', 'Metric', 'Low frequency', 'High frequency'], secondary_rows)
    mccarthy_low = views['mccarthy_band']['low']
    lines.extend([
        f"The low-frequency McCarthy band contains {mccarthy_low['source_weighted']['sources']:,} sources "
        f"across {mccarthy_low['equal_lemma']['lemmas']:,} lemmas. "
        'The differences describe this cohort.', '',
        '[Detailed frequency analysis](report.md)',
    ])
    return ('\n'.join(lines) + '\n').encode('utf-8')


def execute(work=DEFAULT_WORK, *, replacements=DEFAULT_REPLACEMENTS, mccarthy_csv=DEFAULT_MCCARTHY,
            metrics_run=None, run=False):
    work = Path(work)
    sources, release_hashes = release_inputs(work)
    normalize_targets(sources)
    run_id, metrics_hashes, measured = saved_measurements(
        work, sources, release_hashes, Path(metrics_run) if metrics_run is not None else None)
    replacement_bytes = Path(replacements).read_bytes()
    global_rules, source_rules = load_replacements(replacement_bytes, sources)
    repaired, changed = apply_replacements(sources, global_rules, source_rules)
    external = Path(mccarthy_csv).read_bytes()
    original_table, original_coverage = frequency_table(sources, external)
    repaired_table, repaired_coverage = frequency_table(repaired, external)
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
        summary.update(status='complete', analysis_id=analysis_id, frequency_views={
            'original': frequency_views(original_pairs, original_table),
            'repaired': frequency_views(corrected, repaired_table),
        })
        staged = root / f'.staging-{analysis_id}'
        write_bytes(staged / 'pv-frequency.csv', csv_bytes(list(repaired_table.values())))
        audit_bytes = csv_bytes(audit) if audit else (','.join(AUDIT_FIELDS) + '\r\n').encode('utf-8')
        write_bytes(staged / 'applied-replacements.csv', audit_bytes)
        write_bytes(staged / 'report.md', render_report(summary))
        write_bytes(staged / FREQUENCY_SUMMARY, render_frequency_summary(summary))
        summary['output_sha256'] = {name: file_hash(staged / name) for name in REPORT_FILES}
        write_json(staged / 'summary.json', summary)
        staged.rename(directory)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK)
    parser.add_argument('--lemma-replacements', type=Path, default=DEFAULT_REPLACEMENTS)
    parser.add_argument('--mccarthy-csv', type=Path, default=DEFAULT_MCCARTHY)
    parser.add_argument('--metrics-run', type=Path, help='compatible full run, defaults to the attached run')
    parser.add_argument('--run', action='store_true', help='reparse repaired sources and publish analysis')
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
