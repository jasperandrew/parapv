#!/usr/bin/env python3
"""Filter saved external scan results; never reparse corpus sentences."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def filter_results(input_dir: Path, out_dir: Path, corpus: str, *, lowest_perplexity=False):
    if lowest_perplexity and corpus != 'paraamr':
        raise ValueError('Lowest-perplexity selection is only supported for ParaAMR')
    source = input_dir / f'{corpus}-pvs.jsonl'
    output = out_dir / source.name
    if source.resolve() == output.resolve():
        raise ValueError('Use a separate output directory to preserve the scan')
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total = 0
    source_only_count = 0
    retained, best = [], {}
    counts, pvs, sources = Counter(), Counter(), set()
    with source.open('rb') as handle:
        for line in handle:
            digest.update(line)
            row = json.loads(line)
            total += 1
            if row['pv'] not in row['sentence1_vpcs']:
                continue
            source_only_count += 1
            if lowest_perplexity:
                perplexity = row.get('perplexity')
                if (isinstance(perplexity, bool) or not isinstance(perplexity, (int, float))
                        or not math.isfinite(perplexity)):
                    raise ValueError(f'Invalid perplexity for pair {row["src_id"]}')
                key = (row['src_set'], row['src_split'], row['source_line'])
                if key not in best or perplexity < best[key][0]:
                    best[key] = (perplexity, line)
            else:
                retained.append(line)
    if lowest_perplexity:
        retained = [value[1] for value in best.values()]
    with output.open('w', encoding='utf-8') as target:
        for line in retained:
            row = json.loads(line)
            target.write(line.decode('utf-8'))
            counts[f'{row["src_set"]}:{row["src_split"]}'] += 1
            pvs[row['pv']] += 1
            sources.add((row['src_set'], row['src_split'], row['source_line']))
    summary_path = input_dir / f'{corpus}-summary.json'
    original = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
    summary = {
        **{k: original[k] for k in ('input_pairs', 'input_pairs_by_split') if k in original},
        'original_candidate_pairs': total,
        'removed_reference_only_pairs': total - source_only_count,
        'removed_extra_source_pairs': source_only_count - sum(counts.values()),
        'candidate_pairs': sum(counts.values()),
        'candidate_pairs_by_split': dict(counts),
        'source_records_with_candidates': len(sources),
        'distinct_selected_pvs': len(pvs),
        'selected_pv_pair_counts': dict(pvs.most_common()),
        'note': 'Selected PV must occur in saved sentence1_vpcs. Original direction preserved. '
                + ('One pair per source record, lowest perplexity among eligible saved pairs; '
                   'ties keep the first input pair. ' if lowest_perplexity else '')
                + 'No parsing or semantic validation performed.',
    }
    (out_dir / f'{corpus}-summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    manifest = {
        'operation': 'filter saved candidates where pv is in sentence1_vpcs',
        'input': str(source.resolve()), 'input_sha256': digest.hexdigest(),
        'filter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'lowest_perplexity_per_source': lowest_perplexity,
        'tie_break': 'first pair in input order' if lowest_perplexity else None,
    }
    (out_dir / f'{corpus}-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'{corpus}: retained {summary["candidate_pairs"]:,}/{total:,} pairs; '
          f'{len(sources):,} source records; {len(pvs):,} distinct selected PVs')
    return summary


def main():
    default_input = Path(__file__).resolve().parents[1] / 'output' / 'external-pv-scan'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=default_input)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--corpus', choices=('paraamr', 'parasci', 'all'), default='all')
    parser.add_argument('--lowest-perplexity-per-source', action='store_true',
                        help='ParaAMR only: keep the lowest-perplexity eligible pair per source record')
    args = parser.parse_args()
    if args.lowest_perplexity_per_source and args.corpus != 'paraamr':
        parser.error('--lowest-perplexity-per-source requires --corpus paraamr')
    out_dir = args.out_dir or args.input_dir / ('lowest-perplexity' if args.lowest_perplexity_per_source else 'source-only')
    for corpus in (('paraamr', 'parasci') if args.corpus == 'all' else (args.corpus,)):
        filter_results(args.input_dir, out_dir, corpus,
                       lowest_perplexity=args.lowest_perplexity_per_source)


if __name__ == '__main__':
    main()
