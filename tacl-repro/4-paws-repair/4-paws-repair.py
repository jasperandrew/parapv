#!/usr/bin/env python3
"""Run or summarize resumable GPT repairs for explicit PAWS Jev failures."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPRO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO_DIR / 'src'))
from paws_judge import make_judge, read_jsonl, source_file_sha256
from paws_repair import (attempt_record, markdown_summary, repair_queue, repair_summary,
                         write_or_validate_manifest, write_or_validate_followup_manifest,
                         output_filename)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Jev validation JSONL used to build the repair queue')
    parser.add_argument('--model', help='OpenAI Responses model (required to run repairs)')
    parser.add_argument('--reasoning-effort', help='Optional Responses reasoning.effort, e.g. none')
    parser.add_argument('--pilot-size', type=int, help='Select a deterministic pilot instead of the full queue')
    parser.add_argument('--pilot-seed', type=int, default=20261029)
    parser.add_argument('--pilot-manifest', type=Path, help='Reusable pilot manifest path')
    parser.add_argument('--followup-results', type=Path,
                        help='Completed repair JSONL: rerun exhausted and accepted low-confidence parents only')
    parser.add_argument('--followup-manifest', type=Path, help='Reusable hard-case follow-up manifest path')
    parser.add_argument('--threshold', type=float, default=.70, help='Flag accepted confidence below this value')
    parser.add_argument('--output', type=Path, help='Append-only repair JSONL')
    parser.add_argument('--summary-json', type=Path)
    parser.add_argument('--summary-markdown', type=Path)
    parser.add_argument('--summary', action='store_true', help='Write/print a summary without API calls')
    parser.add_argument('--dry-run', action='store_true', help='Select queue/manifest but make no API calls')
    parser.add_argument('--run', action='store_true', help='Permit OpenAI and Jev requests')
    args = parser.parse_args()
    if args.pilot_size is not None and args.pilot_size < 1:
        parser.error('--pilot-size must be positive')
    if not 0 <= args.threshold <= 1:
        parser.error('--threshold must be between zero and one')
    if args.pilot_manifest and args.pilot_size is None:
        parser.error('--pilot-manifest requires --pilot-size')
    if args.pilot_size is not None and args.followup_results:
        parser.error('--pilot-size and --followup-results cannot be combined')
    if args.followup_manifest and not args.followup_results:
        parser.error('--followup-manifest requires --followup-results')
    if args.dry_run and args.run:
        parser.error('--dry-run and --run are mutually exclusive')
    if args.run and not args.model:
        parser.error('--model is required with --run')
    return args


def main() -> None:
    args = parse_args()
    queue = repair_queue(read_jsonl(args.results))
    source_hash = source_file_sha256(args.results)
    manifest = None
    followup = bool(args.followup_results)
    if args.pilot_size is not None:
        manifest_path = args.pilot_manifest or REPRO_DIR / 'data' / f'paws-repair-pilot-{args.pilot_size}-manifest.json'
        queue, manifest, reused = write_or_validate_manifest(
            manifest_path, queue, size=args.pilot_size, seed=args.pilot_seed,
            source_results_sha256=source_hash, threshold=args.threshold)
    elif followup:
        if not args.followup_results.exists():
            raise SystemExit(f'follow-up results do not exist: {args.followup_results}')
        manifest_path = args.followup_manifest or REPRO_DIR / 'data' / 'paws-repair-followup-0.70-manifest.json'
        queue, manifest, reused = write_or_validate_followup_manifest(
            manifest_path, queue, read_jsonl(args.followup_results),
            source_repairs_sha256=source_file_sha256(args.followup_results), threshold=args.threshold)
    else:
        manifest_path, reused = None, False
    output = args.output or REPRO_DIR / 'output' / output_filename(
        pilot_size=args.pilot_size, model=args.model or 'unconfigured', reasoning_effort=args.reasoning_effort,
        queue_label=f'followup-{len(queue)}' if followup else None)
    if args.summary:
        report = repair_summary(queue, read_jsonl(output) if output.exists() else [], threshold=args.threshold)
        text = markdown_summary(report, title=('PAWS repair pilot summary' if args.pilot_size
                                                else 'PAWS repair follow-up summary' if followup
                                                else 'PAWS repair run summary'))
        json_path = args.summary_json or output.with_suffix('.summary.json')
        md_path = args.summary_markdown or output.with_suffix('.summary.md')
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        md_path.write_text(text, encoding='utf-8')
        print(text, end='')
        return
    if args.dry_run or not args.run:
        print(json.dumps({'queue_count': len(queue), 'pilot': args.pilot_size is not None, 'followup': followup,
                          'manifest': str(manifest_path) if manifest_path else None,
                          'manifest_reused': reused, 'output': str(output),
                          'model': args.model, 'reasoning_effort': args.reasoning_effort,
                          'network_calls': 0}, indent=2))
        if not args.run:
            print('\nNo API calls were made. Add --run --model MODEL to execute repairs.')
        return
    jev = make_judge('jev')
    prior = read_jsonl(output) if output.exists() else []
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('a', encoding='utf-8') as handle:
        for parent in queue:
            parent_records = [row for row in prior if row.get('parent_record_id') == parent['record_id']]
            successful = {int(row.get('attempt', 0)) for row in parent_records if row.get('status') == 'ok'}
            if any(row.get('status') == 'ok' and row.get('accepted') for row in parent_records) or successful >= {1, 2}:
                continue
            attempt = 2 if 1 in successful else 1
            while True:
                # A Jev outage must not cause another paid generation: validate the
                # preserved candidate again under the repair-specific request key.
                retryable_validation = next((row for row in reversed(parent_records)
                                             if row.get('status') == 'jev_error'
                                             and row.get('attempt') == attempt
                                             and row.get('candidate_reference_sentence')), None)
                record = attempt_record(parent, attempt=attempt, model=args.model,
                                        reasoning_effort=args.reasoning_effort, jev_judge=jev,
                                        candidate=(retryable_validation or {}).get('candidate_reference_sentence'),
                                        response_id=(retryable_validation or {}).get('response_id'),
                                        usage=(retryable_validation or {}).get('usage'))
                # The command-level threshold is authoritative for the persisted review flag.
                if record.get('status') == 'ok':
                    confidence = record['jev_judgment'].get('uncalibrated_confidence')
                    record['review_flag'] = bool(isinstance(confidence, (int, float)) and confidence < args.threshold)
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
                handle.flush()
                prior.append(record)
                print(f"{parent['record_id']} attempt {attempt}: {record['status']}", flush=True)
                # Errors are preserved and retried on a later invocation.  A completed,
                # explicit first failure immediately earns one fresh independent attempt.
                if record.get('status') != 'ok' or record.get('accepted') or attempt == 2:
                    break
                attempt = 2


if __name__ == '__main__':
    main()
