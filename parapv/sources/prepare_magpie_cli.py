#!/usr/bin/env python3
"""Build a MAGPIE source pool with resumable local Stanza parsing."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from parapv.tools.paths import default_path_help

from .paths import BUILD

from .magpie_prepare import prepare_magpie
from .pv_parsing import build_stanza_pipeline, parser_fingerprint


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m parapv.sources prepare-magpie', description=__doc__)
    parser.add_argument('input', type=Path, metavar='MAGPIE_DIR',
                        help='Directory containing MAGPIE_filtered_split_random.jsonl and '
                             'MAGPIE_filtered_split_typebased.jsonl.')
    out_dir = BUILD / 'magpie-prepared'
    parser.add_argument('--out-dir', type=Path, default=out_dir,
                        help='Directory for sources.jsonl, coverage reports, and parse state '
                             f'{default_path_help(out_dir)}')
    parser.add_argument('--cpu', action='store_true', help='Force Stanza to run on CPU. The default requests GPU.')
    parser.add_argument('--batch-size', type=int, default=32, metavar='N',
                        help='Number of unique sentences per parse batch (default: %(default)s).')
    parser.add_argument('--download-models', action='store_true',
                        help='Download missing Stanza English models. The default uses local models.')
    parser.add_argument('--retry-failures', action='store_true',
                        help='Redo sentences with saved parser failures and reuse successful parses.')
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    random_input = args.input / 'MAGPIE_filtered_split_random.jsonl'
    typebased_input = args.input / 'MAGPIE_filtered_split_typebased.jsonl'
    for path in (random_input, typebased_input):
        if not path.is_file():
            parser.error(f'Missing input: {path}')
    try:
        config = parser_fingerprint(cpu=args.cpu, download_models=args.download_models)
        def pipeline():
            # Models were fingerprinted above; prohibit implicit downloads that
            # could otherwise change the parser after its cache was bound.
            return build_stanza_pipeline(use_gpu=not args.cpu, local_only=True)
        def progress(done, total):
            print(f'Unique sentences: {done}/{total} ({100 * done / total if total else 100:.1f}%)',
                  file=sys.stderr, flush=True)
        report = prepare_magpie(random_input, typebased_input, args.out_dir,
                                parser_config=config, pipeline_factory=pipeline,
                                batch_size=args.batch_size, retry_failures=args.retry_failures,
                                on_progress=progress)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    print(f"Prepared {report['prepared_count']} / {report['annotation_count']} annotations. "
          f"Inspect {args.out_dir / 'coverage.json'}")


if __name__ == '__main__':
    main()
