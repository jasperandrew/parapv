#!/usr/bin/env python3
"""LLM-assisted, resumable validation of curated PAWS phrasal-verb pairs.

Examples:
  # inspect the 50-item Jev development run; no network request is made
  python tacl-repro/3-paws-validate/3-paws-validate.py tacl-repro/output/paws-all-pvs-prepared.jsonl \
    --mode development --dry-run

  # run it after setting JEV_API_KEY in .env
  python tacl-repro/3-paws-validate/3-paws-validate.py tacl-repro/output/paws-all-pvs-prepared.jsonl \
    --mode development --judge jev --run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPRO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO_DIR / 'src'))
from paws_judge import (
    completed_ids,
    development_report,
    development_sample,
    make_judge,
    pool_rows,
    read_jsonl,
    read_review_labels,
    render_state,
    result_record,
    source_file_sha256,
    write_threshold_audit,
    write_blind_audit,
)


DEFAULT_REVIEWS = (
    REPRO_DIR / 'data' / 'demo-candidate-review.csv',
    REPRO_DIR / 'data' / 'target-specified-demo-candidate-review.csv',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', type=Path, help='Prepared PAWS JSONL from 2-paws-pv-prepare/2-paws-pv-prepare.py')
    parser.add_argument('--mode', choices=('development', 'pool'), default='development')
    parser.add_argument('--judge', choices=('jev', 'gpt'), default='jev')
    parser.add_argument('--model', help='Provider-specific model id')
    parser.add_argument('--jev-url', help='Override the Jev decision API endpoint')
    parser.add_argument('--source-set', default='unlabeled_final',
                        help='Provenance set for --mode pool, or all (default: unlabeled_final)')
    parser.add_argument('--review-csv', type=Path, action='append', default=[],
                        help='Completed review CSV; may be supplied twice')
    parser.add_argument('--limit', type=int, default=50,
                        help='Maximum records to run; use 0 for every eligible record')
    parser.add_argument('--seed', type=int, default=20261021)
    parser.add_argument('--output', type=Path,
                        help='Append-only JSONL output (default depends on mode and judge)')
    parser.add_argument('--audit-results', type=Path,
                        help='Existing validator JSONL: export a blinded confidence-stratified audit and exit')
    parser.add_argument('--audit-size', type=int, default=100)
    parser.add_argument('--audit-csv', type=Path,
                        help='Public blinded audit CSV (required with --audit-results)')
    parser.add_argument('--audit-private-map', type=Path,
                        help='Private audit provenance map (required with --audit-results)')
    parser.add_argument('--threshold-audit-results', type=Path,
                        help='Existing Jev JSONL: create the fixed 30-item boundary audit and exit')
    parser.add_argument('--threshold-audit-csv', type=Path,
                        help='Public boundary-audit CSV (default: tacl-repro/data/paws-jev-threshold-audit-0.70-30.csv)')
    parser.add_argument('--threshold-audit-private-map', type=Path,
                        help='Private boundary-audit map (default beside the public CSV)')
    parser.add_argument('--threshold-audit-manifest', type=Path,
                        help='Boundary-audit manifest JSON (default beside the public CSV)')
    parser.add_argument('--threshold-audit-seed', type=int, default=20261021)
    parser.add_argument('--report', type=Path,
                        help='Existing development-run JSONL: print human-agreement metrics and exit')
    parser.add_argument('--dry-run', action='store_true', help='Print a representative prompt; never call an API')
    parser.add_argument('--run', action='store_true', help='Permit network calls and API spending')
    args = parser.parse_args()
    if args.limit < 0 or args.audit_size < 1:
        parser.error('--limit must be non-negative and --audit-size must be positive')
    if args.dry_run and args.run:
        parser.error('--dry-run and --run are mutually exclusive')
    selected_modes = sum(bool(value) for value in (args.audit_results, args.threshold_audit_results, args.report))
    if selected_modes > 1:
        parser.error('--audit-results, --threshold-audit-results, and --report cannot be combined')
    return args


def choose_rows(args: argparse.Namespace, rows: list[dict]) -> list[dict]:
    if args.mode == 'pool':
        chosen = pool_rows(rows, args.source_set)
    else:
        review_paths = args.review_csv or list(DEFAULT_REVIEWS)
        labels = read_review_labels(review_paths)
        chosen = development_sample(rows, labels, size=args.limit or len(rows), seed=args.seed)
    return chosen if args.limit == 0 or args.mode == 'development' else chosen[:args.limit]


def main() -> None:
    args = parse_args()
    if args.report:
        print(json.dumps(development_report(read_jsonl(args.report)), indent=2))
        return
    if args.audit_results:
        if not args.audit_csv or not args.audit_private_map:
            raise SystemExit('--audit-results requires --audit-csv and --audit-private-map')
        count = write_blind_audit(
            read_jsonl(args.audit_results), args.audit_csv, args.audit_private_map,
            size=args.audit_size, seed=args.seed,
        )
        print(json.dumps({
            'audit_rows': count,
            'audit_csv': str(args.audit_csv),
            'private_map': str(args.audit_private_map),
        }, indent=2))
        return
    if args.threshold_audit_results:
        public = args.threshold_audit_csv or REPRO_DIR / 'data' / 'paws-jev-threshold-audit-0.70-30.csv'
        private = args.threshold_audit_private_map or public.with_name(
            'paws-jev-threshold-audit-0.70-30-private-map.csv')
        manifest = args.threshold_audit_manifest or public.with_name(
            'paws-jev-threshold-audit-0.70-30-manifest.json')
        result_path = args.threshold_audit_results
        summary = write_threshold_audit(
            read_jsonl(result_path), public, private, manifest,
            source_sha256=source_file_sha256(result_path), seed=args.threshold_audit_seed,
            write=not args.dry_run,
        )
        print(json.dumps({
            **summary,
            'dry_run': args.dry_run,
            'manifest': str(manifest),
        }, indent=2))
        return
    rows = read_jsonl(args.input)
    chosen = choose_rows(args, rows)
    output = args.output or REPRO_DIR / 'output' / f'paws-validation-{args.mode}-{args.judge}.jsonl'
    if args.dry_run or not args.run:
        if not chosen:
            raise SystemExit('No eligible rows selected.')
        print(json.dumps({
            'mode': args.mode,
            'selected_records': len(chosen),
            'judge': args.judge,
            'would_write': str(output),
            'first_record_id': chosen[0]['record_id'],
            'first_prompt': render_state(chosen[0]),
            'network_calls': 0,
        }, indent=2, ensure_ascii=False))
        if not args.run:
            print('\nNo API calls were made. Add --run to execute the selected records.')
        return

    judge = make_judge(args.judge, model=args.model, endpoint=args.jev_url)
    done = completed_ids(output, judge.name)
    todo = [row for row in chosen if row['record_id'] not in done]
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f'Running {len(todo)} records (cached {len(chosen) - len(todo)}); output={output}')
    with output.open('a', encoding='utf-8') as handle:
        for index, row in enumerate(todo, start=1):
            try:
                record = result_record(row, judge, judge.judge(row))
                state = 'ok'
            except Exception as error:  # preserve failures so they are inspectable and retryable
                record = result_record(row, judge, None, error)
                state = f'error: {record["error"]}'
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            handle.flush()
            print(f'[{index}/{len(todo)}] {row["record_id"]} {state}', flush=True)


if __name__ == '__main__':
    main()
