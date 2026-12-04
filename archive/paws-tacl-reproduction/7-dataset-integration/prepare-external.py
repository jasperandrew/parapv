#!/usr/bin/env python3
"""Prepare saved ParaAMR/ParaSCI sources; no original-corpus scan or paid calls."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO / 'src'))
from external_prepare import prepare_external, read_candidates, source_field
from pv_parsing import build_stanza_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', choices=('paraamr', 'parasci', 'all'), default='all')
    parser.add_argument('--scan-dir', type=Path, default=REPRO / 'output' / 'external-pv-scan')
    parser.add_argument('--input', type=Path, help='Override one candidate input; requires a single --corpus')
    parser.add_argument('--out-root', type=Path, default=REPRO / 'output')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--cpu', action='store_true', help='Use CPU rather than requesting GPU')
    parser.add_argument('--download-models', action='store_true', help='Explicit Stanza model download')
    parser.add_argument('--retry-failures', action='store_true')
    parser.add_argument('--preview', action='store_true', help='Inspect saved candidate counts without parsing or writing')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.input and args.corpus == 'all':
        parser.error('--input requires a single --corpus')
    config = None
    try:
        for corpus in (('paraamr', 'parasci') if args.corpus == 'all' else (args.corpus,)):
            folder = (args.scan_dir / 'source-only' / 'lowest-perplexity'
                      if corpus == 'paraamr' else args.scan_dir)
            input_path = args.input or folder / f'{corpus}-pvs.jsonl'
            if args.preview:
                rows = read_candidates(input_path, corpus)
                print(json.dumps({'corpus': corpus, 'input': str(input_path), 'candidate_source_count': len(rows),
                                  'unique_sentence_count': len({row[source_field(row)] for row in rows}),
                                  'reversed_pairs': sum(source_field(row) == 'sentence2' for row in rows),
                                  'parser_calls': 0, 'network_calls': 0}, indent=2))
                continue
            if config is None:
                # Reuse the existing model/device fingerprint without editing
                # MAGPIE's preparation or any configuration-bound generation code.
                spec = importlib.util.spec_from_file_location('magpie_cli', Path(__file__).with_name('prepare-magpie.py'))
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                config = module.parser_fingerprint(cpu=args.cpu, download_models=args.download_models)
            evidence_dirs = ([args.scan_dir, args.scan_dir / 'source-only', input_path.parent]
                             if corpus == 'paraamr' else [args.scan_dir, input_path.parent])
            evidence = list(dict.fromkeys(
                path for directory in evidence_dirs
                if (path := directory / f'{corpus}-manifest.json').is_file()))
            def progress(done, total):
                print(f'{corpus}: source sentences {done}/{total}', file=sys.stderr, flush=True)
            report = prepare_external(
                input_path, args.out_root / f'{corpus}-prepared', corpus=corpus,
                parser_config=config, pipeline_factory=lambda: build_stanza_pipeline(use_gpu=not args.cpu, local_only=True),
                evidence_paths=evidence, batch_size=args.batch_size,
                retry_failures=args.retry_failures, on_progress=progress)
            print(json.dumps(report, indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
