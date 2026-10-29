#!/usr/bin/env python3
"""Report current PAWS validation outputs before the human calibration audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPRO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO_DIR / 'src'))
from paws_judge import development_report, read_jsonl, threshold_audit_report, validation_summary


def pct(value: float | None) -> str:
    return 'n/a' if value is None else f'{value:.1%}'


def render(report: dict, development: dict[str, dict]) -> str:
    lines = [
        '# PAWS PV validation report', '',
        'Pre-audit model-output summary; it is not an estimate of human-valid paraphrases.', '',
        '## Run coverage', '',
        f"- Records: {report['records_successful']:,} successful / {report['records_total']:,} total",
        f"- Failed requests: {report['records_failed']}",
        f"- Judge/model: {', '.join(f'{judge}/{model}' for judge, model in report['models'])}", '',
        '| Source set | Total | Successful |', '| --- | ---: | ---: |',
    ]
    lines.extend(f"| {name} | {counts['total']:,} | {counts['successful']:,} |"
                 for name, counts in report['source_sets'].items())
    lines.extend([
        '', '## Model decisions', '',
        f"- Meaning preserved: {report['meaning_preserved'].get(True, 0):,} yes; {report['meaning_preserved'].get(False, 0):,} no",
        f"- Reference usable: {report['reference_usable'].get(True, 0):,} yes; {report['reference_usable'].get(False, 0):,} no",
        (f"- Strict task-eligible (derived, not a separate Jev judgment): "
         f"{report['task_eligible_n']:,} ({pct(report['task_eligible_rate'])})"),
        ('  Requires: meaning preserved = yes; reference usable = yes; '
         'PV handling = `other_equivalent`.'), '',
        '| PV handling | Count |', '| --- | ---: |',
    ])
    lines.extend(f'| {label} | {count:,} |' for label, count in sorted(report['pv_handling'].items()))
    lines.extend(['', '## Uncalibrated confidence', '',
                  (f"- Mean per-record minimum confidence: {pct(report['confidence_mean'])}. "
                   'For each record, take the lowest selected-label confidence across the three '
                   'judgments, then average those minima.'),
                  '- These values are not calibrated until the blinded human audit is complete.', '',
                  '| Judgment | Mean selected-label confidence |', '| --- | ---: |'])
    lines.extend(
        f'| {criterion.replace("_", " ")} | {pct(mean)} |'
        for criterion, mean in report['criterion_confidence_means'].items()
    )
    lines.extend(['', '| Minimum-confidence bucket | Count |', '| --- | ---: |'])
    lines.extend(f'| {bucket} | {count:,} |' for bucket, count in report['confidence_buckets'].items())
    if development:
        lines.extend(['', '## Existing reviewed development set', '',
                      '| Run | Semantic accuracy | Balanced accuracy | PV-type accuracy |',
                      '| --- | ---: | ---: | ---: |'])
        for name, metrics in development.items():
            lines.append(f"| {name} | {pct(metrics['semantic_accuracy'])} | "
                         f"{pct(metrics['semantic_balanced_accuracy'])} | {pct(metrics['pv_type_accuracy'])} |")
    if report['failures']:
        lines.extend(['', '## Retryable failures', ''])
        lines.extend(f"- `{row['record_id']}`: {row['error']}" for row in report['failures'])
    return '\n'.join(lines) + '\n'


def render_threshold_audit(report: dict) -> str:
    lines = ['# PAWS PV threshold-audit report', '', report['design_note'], '']
    for band, summary in report['bands'].items():
        confidence = summary['confidence']
        lines.extend([
            f'## Confidence band {band}', '',
            f"- Sample size: {summary['sample_n']}",
            (f"- Selected-label confidence: mean {pct(confidence['mean'])}; "
             f"range {pct(confidence['min'])}–{pct(confidence['max'])}"),
            (f"- Strict eligibility agreement (n={summary['strict_eligibility_sample_n']}): "
             f"{pct(summary['strict_eligibility_agreement'])}"), '',
            '| Criterion | Jev/human agreement |', '| --- | ---: |',
        ])
        lines.extend(
            f'| {criterion.replace("_", " ")} (n={summary["criterion_sample_n"][criterion]}) | {pct(value)} |'
            for criterion, value in summary['criterion_agreement'].items()
        )
        if summary['invalid_target_pv_n']:
            lines.extend(['', f"- Invalid target-PV extractions excluded from PV-handling agreement: "
                          f"{summary['invalid_target_pv_n']}"])
        notes = summary['unclear_or_ambiguous_notes']
        lines.extend(['', '### Reviewer notes', ''])
        if notes:
            lines.extend(f"- `{row['opaque_id']}`: {row['notes']}" for row in notes)
        else:
            lines.append('- None.')
        lines.append('')
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Full validation JSONL')
    parser.add_argument('--development-result', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, help='Markdown report path')
    parser.add_argument('--json-output', type=Path, help='Machine-readable summary path')
    parser.add_argument('--threshold-audit-csv', type=Path,
                        help='Completed public 30-item threshold-audit CSV')
    parser.add_argument('--threshold-audit-private-map', type=Path,
                        help='Private map for --threshold-audit-csv')
    args = parser.parse_args()
    if bool(args.threshold_audit_csv) != bool(args.threshold_audit_private_map):
        parser.error('--threshold-audit-csv and --threshold-audit-private-map must be supplied together')
    if args.threshold_audit_csv:
        report = threshold_audit_report(
            args.threshold_audit_csv, args.threshold_audit_private_map, read_jsonl(args.results),
        )
        output = args.output or args.results.with_name('paws-jev-threshold-audit-0.70-30-report.md')
        json_output = args.json_output or output.with_suffix('.json')
        output.write_text(render_threshold_audit(report), encoding='utf-8')
        json_output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(f'Wrote {output} and {json_output}')
        return
    report = validation_summary(read_jsonl(args.results))
    development = {path.stem.replace('paws-validation-development-', ''): development_report(read_jsonl(path))
                   for path in args.development_result}
    output = args.output or args.results.with_name('paws-validation-pre-audit-report.md')
    json_output = args.json_output or output.with_suffix('.json')
    output.write_text(render(report, development), encoding='utf-8')
    json_output.write_text(json.dumps({'run': report, 'development': development}, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {output} and {json_output}')


if __name__ == '__main__':
    main()
