#!/usr/bin/env python3
"""Preview or Jev-validate existing corpus references; never generate text."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from existing_references import execute_validation, validation_configuration
from paws_judge import JevJudge, load_dotenv, make_judge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path, help='Prepared pairs with reference_sentence')
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--limit', type=int, help='First N pairs in stable ID order; omit to extend to all')
    parser.add_argument('--jev-model', default=JevJudge.model)
    parser.add_argument('--jev-endpoint', help='Defaults to JEV_API_URL or the existing Jev endpoint')
    parser.add_argument('--run', action='store_true', help='Permit paid Jev calls (no Terra calls)')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    load_dotenv()
    endpoint = args.jev_endpoint or os.environ.get('JEV_API_URL', JevJudge.endpoint)
    def progress(report):
        print(f"Completed {report['completed']}/{report['total']}; accepted {report['accepted']}; "
              f"rejected {report['rejected']}; unresolved errors {report['unresolved_errors']}",
              file=sys.stderr, flush=True)
    try:
        config = validation_configuration(args.sources, jev_model=args.jev_model, jev_endpoint=endpoint)
        report = execute_validation(
            args.sources, args.run_dir, config=config, run=args.run, limit=args.limit,
            judge_factory=lambda: make_judge('jev', model=args.jev_model, endpoint=endpoint), on_progress=progress)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
