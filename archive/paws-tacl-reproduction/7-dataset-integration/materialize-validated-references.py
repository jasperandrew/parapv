#!/usr/bin/env python3
"""Export accepted original corpus references and unresolved pairs offline."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from existing_references import materialize_validation_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--unresolved-output', type=Path)
    args = parser.parse_args()
    unresolved = args.unresolved_output or args.output.with_name(args.output.stem + '-unresolved.jsonl')
    try:
        report = materialize_validation_run(args.sources, args.run_dir, args.output, unresolved)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
