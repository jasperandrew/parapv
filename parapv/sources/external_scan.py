#!/usr/bin/env python3
"""Scan local ParaAMR/ParaSCI with the PAWS Stanza VPC curation rule."""
from __future__ import annotations

from collections import Counter
from itertools import islice, zip_longest
import json
from pathlib import Path

from parapv.tools.io import events, file_hash

from .integration_io import bind_manifest, write_json
from .pv_parsing import parse_unique_texts, select_pair_pv


def input_files(raw_input: Path, corpus: str) -> list[Path]:
    if corpus == 'paraamr':
        files = [raw_input]
    else:
        files = [raw_input / 'Data' / subset / split / f'{split}.{suffix}'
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


def iter_pairs(raw_input: Path, corpus: str):
    """Preserve release direction; IDs are deterministic in original file order."""
    files = input_files(raw_input, corpus)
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


def scan(raw_input: Path, corpus: str, out_dir: Path, batch_size: int, *, parser_config, pipeline_factory):
    """Append candidates, resuming each split after its highest written pair ID."""
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    files = input_files(raw_input, corpus)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f'{corpus}-pvs.jsonl'
    manifest_path = out_dir / f'{corpus}-manifest.json'
    provenance = {
        'corpus': corpus,
        'inputs': [{'path': str(p.resolve()), 'sha256': file_hash(p)} for p in files],
        'parser_config': parser_config,
        'criterion': 'PAWS: at least one VPC, no shared VPC; first distinct VPC',
        'status': 'unvalidated candidate pairs; no human paraphrase labels',
    }
    summary_path = out_dir / f'{corpus}-summary.json'
    if not manifest_path.exists() and output.exists():
        raise ValueError('Existing output has no manifest; use a new output directory')
    bind_manifest(manifest_path, provenance)
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        if not output.is_file() or file_hash(output) != summary['candidate_sha256']:
            raise ValueError(f'Completed candidate scan has changed: {output}')
        return summary

    resume = {}
    for row in events(output, recover=True):
        key = (row['src_set'], row['src_split'])
        resume[key] = max(resume.get(key, 0), row['src_id'])

    print(f'{corpus}: counting input pairs (no parsing)...', flush=True)
    total_pairs = sum(1 for _ in iter_pairs(raw_input, corpus))
    print(f'{corpus}: {total_pairs:,} input pairs', flush=True)
    nlp = None
    cache = {}
    scanned = Counter()
    skipped = new_candidates = 0
    pairs = iter(iter_pairs(raw_input, corpus))
    with output.open('a', encoding='utf-8') as handle:
        while batch := list(islice(pairs, batch_size)):
            for row in batch:
                scanned[f'{row["src_set"]}:{row["src_split"]}'] += 1
            pending = [row for row in batch
                       if row['src_id'] > resume.get((row['src_set'], row['src_split']), 0)]
            skipped += len(batch) - len(pending)
            if pending:
                if nlp is None:
                    nlp = pipeline_factory()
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
        'candidate_sha256': file_hash(output),
        'input_pairs': sum(scanned.values()), 'input_pairs_by_split': dict(scanned),
        'candidate_pairs': sum(counts.values()), 'candidate_pairs_by_split': dict(counts),
        'source_records_with_candidates': len(source_records), 'distinct_selected_pvs': len(pvs),
        'selected_pv_pair_counts': dict(pvs.most_common()),
        'note': 'Selected-PV counts, not exhaustive VPC frequency. ParaAMR references share sources. '
                'Candidates may have a VPC only in sentence2. No semantic validation performed.',
    }
    write_json(summary_path, summary)
    print(f'{corpus}: {summary["candidate_pairs"]:,} candidates, {len(pvs):,} selected PVs -> {output}')
    return summary
