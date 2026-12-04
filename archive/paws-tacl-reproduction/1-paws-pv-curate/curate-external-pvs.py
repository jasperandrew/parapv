#!/usr/bin/env python3
"""Scan local ParaAMR/ParaSCI with the PAWS Stanza VPC curation rule."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import islice, zip_longest
import json
from pathlib import Path
import sys

REPRO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO_DIR / 'src'))
from pv_parsing import build_stanza_pipeline, parse_unique_texts, select_pair_pv


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def input_files(data_dir: Path, corpus: str) -> list[Path]:
    if corpus == 'paraamr':
        files = [data_dir / 'ParaAMR_small.json']
    else:
        files = [data_dir / 'ParaSCI' / 'Data' / subset / split / f'{split}.{suffix}'
                 for subset in ('ParaSCI-ACL', 'ParaSCI-arXiv')
                 for split in ('train', 'val', 'test') for suffix in ('src', 'tgt')]
    for path in files:
        if not path.is_file():
            raise ValueError(f'Missing input: {path}')
    return files


def text(value, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'Expected nonempty sentence at {location}')
    return value


def iter_pairs(data_dir: Path, corpus: str):
    """Preserve release direction; IDs are deterministic in original file order."""
    files = input_files(data_dir, corpus)
    if corpus == 'paraamr':
        pair_id = 0
        with files[0].open(encoding='utf-8') as handle:
            for line_number, line in enumerate(handle, 1):
                row = json.loads(line)
                source = text(row['text'], f'{files[0]}:{line_number}')
                if not isinstance(row['paraphrases'], list):
                    raise ValueError(f'Expected paraphrases list at line {line_number}')
                for para_index, para in enumerate(row['paraphrases'], 1):
                    pair_id += 1
                    yield {
                        'src_set': 'paraamr_small', 'src_split': 'all', 'src_id': pair_id,
                        'source_line': line_number, 'paraphrase_index': para_index,
                        'sentence1': source,
                        'sentence2': text(para['para_text'], f'line {line_number}, paraphrase {para_index}'),
                        'perplexity': para.get('perplexity'),
                    }
    else:
        for source_path, target_path in zip(files[::2], files[1::2]):
            with source_path.open(encoding='utf-8') as src, target_path.open(encoding='utf-8') as tgt:
                for line_number, pair in enumerate(zip_longest(src, tgt), 1):
                    source, target = pair
                    if source is None or target is None:
                        raise ValueError(f'Unequal line counts: {source_path}, {target_path}')
                    yield {
                        'src_set': source_path.parent.parent.name.lower().replace('-', '_'),
                        'src_split': source_path.parent.name, 'src_id': line_number,
                        'source_line': line_number,
                        'sentence1': text(source.rstrip('\r\n'), f'{source_path}:{line_number}'),
                        'sentence2': text(target.rstrip('\r\n'), f'{target_path}:{line_number}'),
                    }


def scan(data_dir: Path, corpus: str, out_dir: Path, batch_size: int, *, use_gpu=True):
    """Append candidates, resuming each split after its highest written pair ID."""
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    files = input_files(data_dir, corpus)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f'{corpus}-pvs.jsonl'
    manifest_path = out_dir / f'{corpus}-manifest.json'
    provenance = {
        'corpus': corpus,
        'inputs': [{'path': str(p.resolve()), 'sha256': sha256(p)} for p in files],
        'scanner_sha256': sha256(Path(__file__)),
        'pv_parsing_sha256': sha256(REPRO_DIR / 'src' / 'pv_parsing.py'),
        'criterion': 'PAWS: at least one VPC, no shared VPC; first distinct VPC',
        'status': 'unvalidated candidate pairs; no human paraphrase labels',
    }
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding='utf-8'))
        if saved != provenance:
            raise ValueError('Inputs or scanner changed; use a new output directory')
    elif output.exists() and output.stat().st_size:
        raise ValueError('Existing output has no manifest; use a new output directory')
    else:
        manifest_path.write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')

    resume = {}
    if output.exists():
        with output.open(encoding='utf-8') as handle:
            for line in handle:
                row = json.loads(line)
                key = (row['src_set'], row['src_split'])
                resume[key] = max(resume.get(key, 0), row['src_id'])

    print(f'{corpus}: counting input pairs (no parsing)...', flush=True)
    total_pairs = sum(1 for _ in iter_pairs(data_dir, corpus))
    print(f'{corpus}: {total_pairs:,} input pairs', flush=True)
    nlp = None
    cache = {}
    scanned = Counter()
    skipped = new_candidates = 0
    pairs = iter(iter_pairs(data_dir, corpus))
    with output.open('a', encoding='utf-8') as handle:
        while batch := list(islice(pairs, batch_size)):
            for row in batch:
                scanned[f'{row["src_set"]}:{row["src_split"]}'] += 1
            pending = [row for row in batch
                       if row['src_id'] > resume.get((row['src_set'], row['src_split']), 0)]
            skipped += len(batch) - len(pending)
            if pending:
                if nlp is None:
                    nlp = build_stanza_pipeline(use_gpu=use_gpu)
                    print(f'{corpus}: Stanza device: {nlp.device}', flush=True)
                texts = [row[field] for row in pending for field in ('sentence1', 'sentence2')]
                parse_unique_texts(nlp, texts, batch_size * 2, cache=cache)
                for row in pending:
                    first, second = cache[row['sentence1']], cache[row['sentence2']]
                    pv = select_pair_pv(first, second)
                    if pv:
                        candidate = dict(row, pv=pv, sentence1_vpcs=first, sentence2_vpcs=second)
                        handle.write(json.dumps(candidate, ensure_ascii=False) + '\n')
                        new_candidates += 1
                handle.flush()
                # Bound memory on the multi-million-pair release; parsing is unchanged.
                if len(cache) > 10000:
                    cache.clear()
            current = sum(scanned.values())
            percent = current / total_pairs * 100 if total_pairs else 100.0
            print(f'\r{corpus}: {current:,}/{total_pairs:,} ({percent:.2f}%); '
                  f'{new_candidates:,} new candidates; {skipped:,} skipped on resume',
                  end='', flush=True)
    print()
    counts, pvs, source_records = Counter(), Counter(), set()
    with output.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            counts[f'{row["src_set"]}:{row["src_split"]}'] += 1
            pvs[row['pv']] += 1
            source_records.add((row['src_set'], row['src_split'], row['source_line']))
    summary = {
        'input_pairs': sum(scanned.values()), 'input_pairs_by_split': dict(scanned),
        'candidate_pairs': sum(counts.values()), 'candidate_pairs_by_split': dict(counts),
        'source_records_with_candidates': len(source_records), 'distinct_selected_pvs': len(pvs),
        'selected_pv_pair_counts': dict(pvs.most_common()),
        'note': 'Selected-PV counts, not exhaustive VPC frequency. ParaAMR references share sources. '
                'Candidates may have a VPC only in sentence2. No semantic validation performed.',
    }
    (out_dir / f'{corpus}-summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'{corpus}: {summary["candidate_pairs"]:,} candidates, {len(pvs):,} selected PVs -> {output}')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', choices=('paraamr', 'parasci', 'all'), default='all')
    parser.add_argument('--data-dir', type=Path, default=REPRO_DIR.parent / 'other-data')
    parser.add_argument('--out-dir', type=Path, default=REPRO_DIR / 'output' / 'external-pv-scan')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    try:
        for corpus in (('paraamr', 'parasci') if args.corpus == 'all' else (args.corpus,)):
            scan(args.data_dir, corpus, args.out_dir, args.batch_size, use_gpu=not args.cpu)
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
