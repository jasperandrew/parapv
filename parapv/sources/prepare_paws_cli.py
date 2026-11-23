#!/usr/bin/env python3
"""Prepare oriented PAWS PV pairs and auditable demonstration-review CSVs.

The input is the curated paws-all-pvs.jsonl supplied with this repository.  The
script reparses both sentences to make orientation explicit rather than assuming
the one ``pv`` field is sufficient provenance.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from .cli_output import progress
from .pv_parsing import (
    build_stanza_pipeline,
    extract_sentence_vpc_parse,
    is_pv_only_paraphrase,
    parse_unique_texts,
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


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            ordered = {field: row.get(field) for field in OUTPUT_FIELDS}
            ordered.update((field, value) for field, value in row.items() if field not in ordered)
            handle.write(json.dumps(ordered, ensure_ascii=False) + '\n')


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, nargs='?', help='Curated paws-all-pvs.jsonl')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=20261015)
    parser.add_argument('--review-sample-size', type=int, default=100)
    parser.add_argument(
        '--target-specified-review-sample-size',
        type=int,
        default=100,
        help='Number of PV-only candidates to export for target-specified demos',
    )
    parser.add_argument('--download-models', action='store_true')
    parser.add_argument('--cpu', action='store_true', help='Do not use Stanza GPU parsing')
    parser.add_argument(
        '--finalize-demo-sets', action='store_true',
        help='Build final demo pools from the two completed review CSVs without reparsing',
    )
    parser.add_argument('--review-csv', type=Path, help='Completed general demo review CSV')
    parser.add_argument(
        '--target-specified-review-csv', type=Path,
        help='Completed PV-only target-specified demo review CSV',
    )
    args = parser.parse_args(argv)
    if args.finalize_demo_sets:
        if args.input:
            parser.error('input is not used with --finalize-demo-sets')
        if not args.review_csv or not args.target_specified_review_csv:
            parser.error('--finalize-demo-sets requires --review-csv and --target-specified-review-csv')
        args.out_dir.mkdir(parents=True, exist_ok=True)
        try:
            finalize_demo_sets(args.review_csv, args.target_specified_review_csv, args.out_dir)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    if not args.input:
        parser.error('input is required unless --finalize-demo-sets is used')
    if min(args.batch_size, args.review_sample_size, args.target_specified_review_sample_size) < 1:
        parser.error('batch size and review sample sizes must be positive')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = [json.loads(line) for line in args.input.read_text(encoding='utf-8').splitlines() if line]
    nlp = build_stanza_pipeline(use_gpu=not args.cpu, download_models=args.download_models, local_only=not args.download_models)
    print(f'Stanza device: {nlp.device}')
    print('Parsing unique sentences:')
    parses = parse_all(nlp, [r[key] for r in raw for key in ('sentence1', 'sentence2')], args.batch_size)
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

    prepared_path = args.out_dir / f'{args.input.stem}-prepared{args.input.suffix}'
    write_jsonl(prepared_path, kept)
    write_jsonl(args.out_dir / 'preparation-exclusions.jsonl', rejected)
    export_review(kept, args.out_dir / 'demo-candidate-review.csv', args.review_sample_size, args.seed)
    pv_only_rows = [row for row in kept if row['pv_only_paraphrase']]
    target_specified_review_path = args.out_dir / 'target-specified-demo-candidate-review.csv'
    export_review(
        pv_only_rows,
        target_specified_review_path,
        args.target_specified_review_sample_size,
        args.seed,
    )
    print(json.dumps({
        'input_pairs': len(raw), 'prepared_pairs': len(kept), 'excluded_pairs': len(rejected),
        'distinct_pv_lemmas': len({r['target_pv_lemma'] for r in kept}),
        'pv_only_paraphrase_pairs': sum(row['pv_only_paraphrase'] for row in kept),
        'prepared': str(prepared_path),
        'review_csv': str(args.out_dir / 'demo-candidate-review.csv'),
        'target_specified_review_csv': str(target_specified_review_path),
    }, indent=2))


if __name__ == '__main__':
    main()
