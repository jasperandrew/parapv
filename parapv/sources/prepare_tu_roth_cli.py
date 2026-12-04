#!/usr/bin/env python3
"""Validate the Tu & Roth PVC release and build a source pool from positive examples."""
import argparse
import json
from pathlib import Path

from parapv.tools.paths import default_path_help

from .paths import BUILD

from .tu_roth_prepare import prepare_tu_roth


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m parapv.sources prepare-tu-roth', description=__doc__)
    parser.add_argument('input', type=Path, metavar='JSONL', help='Local Tu & Roth PVC release file.')
    out_dir = BUILD / 'tu-roth-prepared'
    parser.add_argument('--out-dir', type=Path, default=out_dir,
                        help=f'Directory for sources.jsonl, excluded negatives, and coverage {default_path_help(out_dir)}')
    args = parser.parse_args(argv)
    try:
        report = prepare_tu_roth(args.input, args.out_dir)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
