"""Shared raw-to-pool command for ParaAMR and ParaSCI."""
import argparse
import json
import sys
from pathlib import Path

from parapv.tools.io import read_json
from parapv.tools.paths import default_path_help

from .external_prepare import prepare_external, read_candidates, source_field
from .external_scan import input_files, scan
from .external_selection import filter_results
from .integration_io import directory_lock
from .paths import BUILD
from .pv_parsing import build_stanza_pipeline, parser_fingerprint


def main(corpus, argv=None):
    if corpus == 'paraamr':
        description = 'Build a ParaAMR pool using the lowest-perplexity eligible paraphrase for each source record.'
        input_help = 'Local ParaAMR Small release file with one JSON record per line.'
    else:
        description = 'Build a ParaSCI pool from the aligned ACL and arXiv train, validation, and test files.'
        input_help = 'Local ParaSCI repository containing the aligned src and tgt files under Data/.'
    parser = argparse.ArgumentParser(prog=f'python -m parapv.sources prepare-{corpus}', description=description)
    parser.add_argument('input', type=Path, help=input_help)
    out_dir = BUILD / f'{corpus}-prepared'
    parser.add_argument('--out-dir', type=Path, default=out_dir,
                        help='Directory for sources.jsonl, candidate scans, and diagnostics '
                             f'{default_path_help(out_dir)}')
    parser.add_argument('--scan-batch-size', type=int, default=128, metavar='N',
                        help='Number of input pairs per candidate scan batch (default: %(default)s).')
    parser.add_argument('--batch-size', type=int, default=32, metavar='N',
                        help='Number of unique source sentences per preparation parse batch (default: %(default)s).')
    parser.add_argument('--cpu', action='store_true', help='Force Stanza to run on CPU. The default requests GPU.')
    parser.add_argument('--download-models', action='store_true',
                        help='Download missing Stanza English models. The default uses local models.')
    parser.add_argument('--retry-failures', action='store_true',
                        help='Redo saved preparation parse failures and reuse successful parses.')
    parser.add_argument('--preview', action='store_true',
                        help='List required input files and saved candidate counts. Skip parsing and file writes.')
    args = parser.parse_args(argv)
    if min(args.scan_batch_size, args.batch_size) < 1:
        parser.error('batch sizes must be positive')
    curation = args.out_dir / 'curation'
    selected = curation / 'lowest-perplexity' if corpus == 'paraamr' else curation
    candidate_path = selected / f'{corpus}-pvs.jsonl'
    try:
        files = input_files(args.input, corpus)
        if args.preview:
            report = {'corpus': corpus, 'raw_inputs': [str(path) for path in files]}
            scanned = curation / f'{corpus}-pvs.jsonl'
            if scanned.is_file():
                with scanned.open(encoding='utf-8') as handle:
                    report['scan_candidate_count'] = sum(bool(line.strip()) for line in handle)
            if candidate_path.is_file():
                rows = read_candidates(candidate_path, corpus)
                report['candidate_source_count'] = len(rows)
                report['reversed_pairs'] = sum(source_field(row) == 'sentence2' for row in rows)
            print(json.dumps(report, indent=2))
            return

        nlp = None

        def pipeline():
            nonlocal nlp
            if nlp is None:
                nlp = build_stanza_pipeline(use_gpu=not args.cpu, local_only=True)
            return nlp

        def progress(done, total):
            print(f'{corpus}: source sentences {done}/{total}', file=sys.stderr, flush=True)

        outputs = [args.out_dir / name for name in (
            '.integration.lock', 'preparation-config.json', 'manifest.json', 'coverage.json',
            'sources.jsonl', 'selection-diagnostics.jsonl', 'parses.sqlite3', 'parses.sqlite3-journal',
        )]
        outputs.extend(directory / f'{corpus}-{suffix}' for directory in {curation, selected}
                       for suffix in ('pvs.jsonl', 'manifest.json', 'summary.json'))
        output_paths = {path.resolve() for output in outputs
                        for path in (output, output.with_name(output.name + '.tmp'))}
        for path in files:
            if path.resolve() in output_paths:
                raise ValueError(f'build outputs must not overwrite input: {path}')

        with directory_lock(args.out_dir):
            prep_config = args.out_dir / 'preparation-config.json'
            if prep_config.exists():
                saved = read_json(prep_config)
                if (saved.get('kind'), saved.get('dataset_source')) != ('external-source-preparation-v1', corpus):
                    raise ValueError(f'incompatible resume: {prep_config}; use a separate output directory')
            config = parser_fingerprint(cpu=args.cpu, download_models=args.download_models)
            scan(args.input, corpus, curation, args.scan_batch_size,
                 parser_config=config, pipeline_factory=pipeline)
            evidence = [curation / f'{corpus}-manifest.json']
            if corpus == 'paraamr':
                filter_results(curation, selected, corpus, lowest_perplexity=True)
                evidence.append(selected / f'{corpus}-manifest.json')
            report = prepare_external(
                candidate_path, args.out_dir, corpus=corpus, parser_config=config,
                pipeline_factory=pipeline, evidence_paths=evidence, batch_size=args.batch_size,
                retry_failures=args.retry_failures, on_progress=progress,
            )
        print(json.dumps(report, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f'{exc}\n')
