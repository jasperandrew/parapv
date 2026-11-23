#!/usr/bin/env python3
"""Prepare Tu & Roth PVC positives from the local release JSONL."""
import argparse
import json
from pathlib import Path
from .paths import BUILD

from .tu_roth_prepare import prepare_tu_roth


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Tu & Roth release JSONL')
    parser.add_argument('--out-dir', type=Path, default=BUILD / 'tu-roth-prepared')
    args = parser.parse_args(argv)
    try:
        report = prepare_tu_roth(args.input, args.out_dir)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
