#!/usr/bin/env python3
"""Prepare MAGPIE sources with resumable Stanza parsing; no paid API calls."""
from __future__ import annotations

import argparse
import importlib.metadata
import sys
from pathlib import Path

REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO / 'src'))
from magpie_prepare import prepare_magpie
from paws_judge import source_file_sha256
from pv_parsing import build_stanza_pipeline


def parser_fingerprint(*, cpu: bool, download_models: bool) -> dict:
    import stanza
    from stanza.resources.common import DEFAULT_MODEL_DIR
    if download_models:
        stanza.download('en', processors='tokenize,pos,lemma,depparse', verbose=False)
    model_dir = Path(DEFAULT_MODEL_DIR)
    # Hash resources metadata and all English model artifacts, including
    # pretrains/charLM dependencies chosen by Stanza's default packages.
    files = sorted([path for path in (model_dir / 'en').rglob('*') if path.is_file()])
    resources = model_dir / 'resources.json'
    if resources.exists():
        files.append(resources)
    if not files:
        raise ValueError('no Stanza English models found; use --download-models once')
    return {'stanza_version': importlib.metadata.version('stanza'),
            'processors': 'tokenize,pos,lemma,depparse', 'lang': 'en', 'use_gpu': not cpu,
            'model_dir': str(model_dir.resolve()),
            'model_sha256': {str(path.relative_to(model_dir)): source_file_sha256(path) for path in files}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus = REPRO.parent / 'other-data' / 'magpie-corpus'
    parser.add_argument('--random-input', type=Path, default=corpus / 'MAGPIE_filtered_split_random.jsonl')
    parser.add_argument('--typebased-input', type=Path, default=corpus / 'MAGPIE_filtered_split_typebased.jsonl')
    parser.add_argument('--out-dir', type=Path, default=REPRO / 'output' / 'magpie-prepared')
    parser.add_argument('--cpu', action='store_true', help='Explicit CPU operation (default requests GPU)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--download-models', action='store_true')
    parser.add_argument('--retry-failures', action='store_true', help='Retry cached parser failures')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    config = parser_fingerprint(cpu=args.cpu, download_models=args.download_models)
    def pipeline():
        # Models were fingerprinted above; prohibit implicit downloads that
        # could otherwise change the parser after its cache was bound.
        return build_stanza_pipeline(use_gpu=not args.cpu, local_only=True)
    def progress(done, total):
        print(f'Unique sentences: {done}/{total} ({100 * done / total if total else 100:.1f}%)',
              file=sys.stderr, flush=True)
    report = prepare_magpie(args.random_input, args.typebased_input, args.out_dir,
                            parser_config=config, pipeline_factory=pipeline,
                            batch_size=args.batch_size, retry_failures=args.retry_failures,
                            on_progress=progress)
    print(f"Prepared {report['prepared_count']} / {report['annotation_count']} annotations. "
          f"Inspect {args.out_dir / 'coverage.json'}")


if __name__ == '__main__':
    main()
