#!/usr/bin/env python3
"""Merge an explicit list of finalized contributions offline."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from contribution_merge import merge_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', action='append', required=True, metavar='DATASET=PATH',
                        help='Repeat once per finalized contribution, e.g. paws=path.jsonl')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    inputs = []
    for spec in args.input:
        dataset, separator, path = spec.partition('=')
        if not separator or not dataset or not path:
            parser.error('--input must be DATASET=PATH')
        inputs.append((dataset, Path(path)))
    print(json.dumps(merge_files(inputs, args.output), indent=2))


if __name__ == '__main__':
    main()
