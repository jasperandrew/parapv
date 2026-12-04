#!/usr/bin/env python3
"""Prepare Tu & Roth PVC offline, or explicitly fetch its lexcomp annotations."""
import argparse
import json
import sys
from pathlib import Path

REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO / 'src'))
from tu_roth_prepare import fetch_annotations, prepare_tu_roth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=REPRO.parent / 'other-data' / 'tu-and-roth-2012.jsonl')
    parser.add_argument('--annotations-dir', type=Path, default=REPRO.parent / 'other-data' / 'lexcomp-vpc')
    parser.add_argument('--out-dir', type=Path, default=REPRO / 'output' / 'tu-roth-prepared')
    parser.add_argument('--fetch-annotations', action='store_true',
                        help='Only download/cache lexcomp annotations; do not prepare the corpus')
    args = parser.parse_args()
    try:
        report = (fetch_annotations(args.annotations_dir) if args.fetch_annotations else
                  prepare_tu_roth(args.input, args.annotations_dir, args.out_dir))
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
