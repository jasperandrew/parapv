#!/usr/bin/env python3
"""Prepare MAGPIE sources with resumable Stanza parsing; no paid API calls."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from .paths import BUILD

from .magpie_prepare import prepare_magpie
from .pv_parsing import build_stanza_pipeline, parser_fingerprint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='MAGPIE repo containing the two filtered releases')
    parser.add_argument('--out-dir', type=Path, default=BUILD / 'magpie-prepared')
    parser.add_argument('--cpu', action='store_true', help='Explicit CPU operation (default requests GPU)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--download-models', action='store_true')
    parser.add_argument('--retry-failures', action='store_true', help='Retry cached parser failures')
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
