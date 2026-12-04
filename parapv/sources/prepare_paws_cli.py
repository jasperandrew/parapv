#!/usr/bin/env python3
"""Build an oriented PAWS source pool and demonstration review sheets."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from parapv.tools.io import file_hash, read_json, read_jsonl
from parapv.tools.paths import default_path_help

from .cli_output import progress
from .integration_io import bind_manifest, directory_lock, write_json, write_jsonl
from .paths import BUILD
from .paws_curation import paws_splits, process_paws
from .pv_parsing import (
    build_stanza_pipeline,
    extract_sentence_vpc_parse,
    is_pv_only_paraphrase,
    parse_unique_texts,
    parser_fingerprint,
)


OUTPUT_FIELDS = (
    'record_id',
    'source_sentence',
    'reference_sentence',
    'source_vpcs',
    'reference_vpcs',
    'target_pv',
    'target_pv_lemma',
    'sentence1',
    'sentence2',
    'orientation_status',
    'pv_only_paraphrase',
    'exclusion_reason',
)


def parse_all(nlp, texts: list[str], batch_size: int) -> dict[str, dict]:
    parsed = parse_unique_texts(
        nlp, texts, batch_size, on_batch=progress, extractor=extract_sentence_vpc_parse
    )
    print()
    return parsed


def write_prepared(path: Path, rows: list[dict]) -> None:
    def ordered_rows():
        for row in rows:
            ordered = {field: row.get(field) for field in OUTPUT_FIELDS}
            ordered.update((field, value) for field, value in row.items() if field not in ordered)
            yield ordered

    write_jsonl(path, ordered_rows())


def export_review(rows: list[dict], path: Path, sample_size: int, seed: int) -> None:
    candidates = random.Random(seed).sample(rows, min(sample_size, len(rows)))
    fields = [
        'record_id', 'target_pv', 'source_sentence', 'reference_sentence',
        'meaning_preserved', 'paraphrase_type',
        'reviewer', 'notes',
    ]
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in candidates:
            writer.writerow({
                'record_id': row['record_id'],
                'target_pv': row['target_pv'],
                'source_sentence': row['source_sentence'],
                'reference_sentence': row['reference_sentence'],
            })


REVIEW_FIELDS = (
    'record_id', 'target_pv', 'source_sentence', 'reference_sentence',
    'meaning_preserved', 'paraphrase_type', 'reviewer', 'notes',
)


def accepted_candidates(path: Path) -> list[dict[str, str]]:
    """Read completed, meaning-preserving non-retention annotations from ``path``."""
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        missing = set(REVIEW_FIELDS[:6]) - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f'{path} is missing required columns: {", ".join(sorted(missing))}')
    return [
        {field: row.get(field, '') for field in REVIEW_FIELDS}
        for row in rows
        if row.get('meaning_preserved', '').strip() == '1'
        and row.get('paraphrase_type', '').strip() == '2'
    ]


def deduplicate_record_ids(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    result = []
    for row in rows:
        if row['record_id'] not in seen:
            seen.add(row['record_id'])
            result.append(row)
    return result


def write_demo_set(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def finalize_demo_sets(general_review_path: Path, target_specified_review_path: Path, out_dir: Path) -> None:
    """Export the reviewed pools used for the two prompt modes.

    The target-specified review CSV is produced from only ``pv_only_paraphrase``
    rows, so accepting rows from it preserves that prerequisite without adding
    parser metadata back to the streamlined review sheet.
    """
    general = accepted_candidates(general_review_path)
    target_specified = deduplicate_record_ids(accepted_candidates(target_specified_review_path))
    target_unspecified = deduplicate_record_ids([*general, *target_specified])
    specified_path = out_dir / 'target-specified-final-demos.csv'
    unspecified_path = out_dir / 'target-unspecified-final-demos.csv'
    write_demo_set(specified_path, target_specified)
    write_demo_set(unspecified_path, target_unspecified)
    print(json.dumps({
        'target_specified_demos': len(target_specified),
        'target_unspecified_demos': len(target_unspecified),
        'target_specified_demo_csv': str(specified_path),
        'target_unspecified_demo_csv': str(unspecified_path),
    }, indent=2))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog='python -m parapv.sources prepare-paws', description=__doc__,
        epilog='The build writes sources.jsonl, coverage, and two review sheets. '
               'Use review-demos to label the sheets before finalizing them.',
    )
    parser.add_argument('input', type=Path, nargs='?', metavar='PAWS_DIR',
                        help='Local PAWS repository with Parquet splits. Required when building a source pool.')
    out_dir = BUILD / 'paws-prepared'
    parser.add_argument('--out-dir', type=Path, default=out_dir,
                        help=f'Directory for pool files, build state, and demo CSVs {default_path_help(out_dir)}')
    parser.add_argument('--set', default='all', metavar='NAME',
                        help='PAWS data set directory to scan. Use all for every set (default: %(default)s).')
    parser.add_argument('--scan-batch-size', type=int, default=128, metavar='N',
                        help='Number of Parquet rows per scan batch (default: %(default)s).')
    parser.add_argument('--batch-size', type=int, default=64, metavar='N',
                        help='Number of unique sentences per orientation parse batch (default: %(default)s).')
    parser.add_argument('--seed', type=int, default=20261015,
                        help='Random seed for sampling both review sheets (default: %(default)s).')
    parser.add_argument('--review-sample-size', type=int, default=100, metavar='N',
                        help='Maximum number of pairs in the general review sheet (default: %(default)s).')
    parser.add_argument(
        '--target-specified-review-sample-size',
        type=int,
        default=100,
        metavar='N',
        help='Maximum number of pairs that edit only the target in the target-specified review sheet '
             '(default: %(default)s).',
    )
    parser.add_argument('--download-models', action='store_true',
                        help='Download missing Stanza English models. The default uses local models.')
    parser.add_argument('--cpu', action='store_true', help='Force Stanza to run on CPU. The default requests GPU.')
    parser.add_argument(
        '--finalize-demo-sets', action='store_true',
        help='Write the two final demonstration CSVs from the completed review sheets. '
             'Supply both review options and omit PAWS_DIR.',
    )
    parser.add_argument('--review-csv', type=Path, metavar='CSV',
                        help='Completed general review sheet for --finalize-demo-sets.')
    parser.add_argument(
        '--target-specified-review-csv', type=Path, metavar='CSV',
        help='Completed target-only review sheet for --finalize-demo-sets.',
    )
    args = parser.parse_args(argv)
    if args.finalize_demo_sets:
        if args.input:
            parser.error('input is not used with --finalize-demo-sets')
        if not args.review_csv or not args.target_specified_review_csv:
            parser.error('--finalize-demo-sets requires --review-csv and --target-specified-review-csv')
        try:
            with directory_lock(args.out_dir):
                finalize_demo_sets(args.review_csv, args.target_specified_review_csv, args.out_dir)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    if not args.input:
        parser.error('input is required unless --finalize-demo-sets is used')
    if min(args.scan_batch_size, args.batch_size, args.review_sample_size, args.target_specified_review_sample_size) < 1:
        parser.error('batch size and review sample sizes must be positive')

    try:
        splits = paws_splits(args.input, args.set)
        with directory_lock(args.out_dir):
            build_paws(args, splits)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')


def build_paws(args, splits):
    curation = args.out_dir / 'curation'
    candidates = curation / f'paws-{args.set}-pvs.jsonl'
    manifest = curation / 'manifest.json'
    completion = curation / 'summary.json'
    config = {
        'kind': 'paws-curation-v1', 'set': args.set,
        'inputs': [{'path': str(path.resolve()), 'sha256': file_hash(path)}
                   for _, _, paths in splits for path in paths],
        'parser_config': parser_fingerprint(cpu=args.cpu, download_models=args.download_models),
    }
    if not manifest.exists() and candidates.exists():
        raise ValueError('Existing output has no manifest; use a new output directory')
    build_config = args.out_dir / 'preparation-config.json'
    bind_manifest(manifest, config, create=False)
    bind_manifest(build_config, config)
    bind_manifest(manifest, config)

    nlp = None

    def pipeline():
        nonlocal nlp
        if nlp is None:
            nlp = build_stanza_pipeline(use_gpu=not args.cpu, local_only=True)
        return nlp

    if completion.exists():
        saved = read_json(completion)
        if not candidates.is_file() or file_hash(candidates) != saved['candidate_sha256']:
            raise ValueError(f'Completed candidate scan has changed: {candidates}')
    else:
        process_paws(splits, candidates, args.scan_batch_size, pipeline_factory=pipeline)

    raw = read_jsonl(candidates)
    candidate_sha256 = file_hash(candidates)
    write_json(completion, {'candidate_count': len(raw), 'candidate_sha256': candidate_sha256})
    cache_path = args.out_dir / 'parses.json'
    if cache_path.exists():
        cache = read_json(cache_path)
        if cache['candidate_sha256'] != candidate_sha256:
            raise ValueError(f'Incompatible parse cache: {cache_path}')
        parses = cache['parses']
    else:
        texts = [row[key] for row in raw for key in ('sentence1', 'sentence2')]
        parses = parse_all(pipeline(), texts, args.batch_size) if texts else {}
        write_json(cache_path, {'candidate_sha256': candidate_sha256, 'parses': parses})
    kept, rejected = [], []
    print('Orienting pairs:')
    for index, row in enumerate(raw, start=1):
        target_lemma = row['pv'].lower().strip()
        one_parse, two_parse = parses[row['sentence1']], parses[row['sentence2']]
        one_details, two_details = one_parse['vpcs'], two_parse['vpcs']
        one = [vpc['lemma'] for vpc in one_details]
        two = [vpc['lemma'] for vpc in two_details]
        one_has, two_has = target_lemma in one, target_lemma in two
        base = {
            'record_id': f'{row["src_set"]}:{row["src_split"]}:{row["src_id"]}',
            'target_pv_lemma': target_lemma,
        }
        if one_has == two_has:
            rejected.append({**base, 'orientation_status': 'excluded', 'exclusion_reason': 'target_on_both_sides' if one_has else 'target_on_neither_side'})
            progress(index, len(raw))
            continue
        source, reference = (row['sentence1'], row['sentence2']) if one_has else (row['sentence2'], row['sentence1'])
        source_vpcs, reference_vpcs = (one, two) if one_has else (two, one)
        source_details = one_details if one_has else two_details
        source_parse, reference_parse = (one_parse, two_parse) if one_has else (two_parse, one_parse)
        target_surface = next(vpc['surface'] for vpc in source_details if vpc['lemma'] == target_lemma)
        kept.append({**base, 'source_sentence': source, 'reference_sentence': reference,
                     'sentence1': 'source_sentence' if one_has else 'reference_sentence',
                     'sentence2': 'reference_sentence' if one_has else 'source_sentence',
                     'target_pv': target_surface,
                     'pv_only_paraphrase': is_pv_only_paraphrase(source_parse, reference_parse, target_lemma),
                     'source_vpcs': source_vpcs, 'reference_vpcs': reference_vpcs,
                     'orientation_status': 'valid', 'exclusion_reason': None})
        progress(index, len(raw))

    print()

    prepared_path = args.out_dir / 'sources.jsonl'
    write_prepared(prepared_path, kept)
    write_prepared(args.out_dir / 'preparation-exclusions.jsonl', rejected)
    export_review(kept, args.out_dir / 'demo-candidate-review.csv', args.review_sample_size, args.seed)
    pv_only_rows = [row for row in kept if row['pv_only_paraphrase']]
    target_specified_review_path = args.out_dir / 'target-specified-demo-candidate-review.csv'
    export_review(
        pv_only_rows,
        target_specified_review_path,
        args.target_specified_review_sample_size,
        args.seed,
    )
    coverage = {
        'input_pairs': len(raw), 'prepared_pairs': len(kept), 'excluded_pairs': len(rejected),
        'distinct_pv_lemmas': len({r['target_pv_lemma'] for r in kept}),
        'pv_only_paraphrase_pairs': sum(row['pv_only_paraphrase'] for row in kept),
        'prepared': str(prepared_path),
        'review_csv': str(args.out_dir / 'demo-candidate-review.csv'),
        'target_specified_review_csv': str(target_specified_review_path),
    }
    write_json(args.out_dir / 'coverage.json', coverage)
    print(json.dumps(coverage, indent=2))


if __name__ == '__main__':
    main()
