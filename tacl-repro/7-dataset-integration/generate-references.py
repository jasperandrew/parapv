#!/usr/bin/env python3
"""Preview or run source-only reference generation and Jev validation."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from paws_judge import JevJudge, load_dotenv, make_judge
from source_references import execute_generation, read_sources, run_configuration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--limit', type=int, help='First N sources in stable ID order; omit to extend to all')
    parser.add_argument('--model', default='gpt-6.1-terra')
    parser.add_argument('--reasoning-effort', default='none')
    parser.add_argument('--jev-model', default=JevJudge.model)
    parser.add_argument('--jev-endpoint', help='Defaults to JEV_API_URL or the existing Jev endpoint')
    parser.add_argument('--run', action='store_true', help='Permit paid OpenAI and Jev calls')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if any('reference_sentence' in row for row in read_sources(args.sources)):
        parser.error('input already contains corpus references; use validate-references.py '
                     'to validate them with Jev instead of generating replacements')
    load_dotenv()
    endpoint = args.jev_endpoint or os.environ.get('JEV_API_URL', JevJudge.endpoint)
    config = run_configuration(args.sources, model=args.model, reasoning_effort=args.reasoning_effort,
                               jev_model=args.jev_model, jev_endpoint=endpoint)
    def progress(report):
        print(f"Completed {report['completed']}/{report['total']}; accepted {report['accepted']}; "
              f"exhausted {report['exhausted']}; unresolved errors {report['unresolved_errors']}",
              file=sys.stderr, flush=True)
    report = execute_generation(args.sources, args.run_dir, config=config, run=args.run, limit=args.limit,
                                judge_factory=lambda: make_judge('jev', model=args.jev_model, endpoint=endpoint),
                                on_progress=progress)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
