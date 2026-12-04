#!/usr/bin/env python3
"""Export accepted generated references and unresolved sources offline."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from source_references import materialize_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--unresolved-output', type=Path)
    args = parser.parse_args()
    unresolved = args.unresolved_output or args.output.with_name(args.output.stem + '-unresolved.jsonl')
    print(json.dumps(materialize_run(args.sources, args.run_dir, args.output, unresolved), indent=2))


if __name__ == '__main__':
    main()
