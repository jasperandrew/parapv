#!/usr/bin/env python3
"""Export exact and punctuation-only PV span matches from prepared MAGPIE sources."""
from __future__ import annotations

import argparse
import sys
import unicodedata
from collections import Counter
from pathlib import Path

REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO / 'src'))
from integration_io import directory_lock, write_jsonl
from paws_judge import read_jsonl


def nonspace_positions(text, spans):
    return {index for start, end in spans for index in range(start, end)
            if not text[index].isspace()}


def export_pv_span_matches(out_dir: Path) -> None:
    output = out_dir / 'pv-span-matches.jsonl'
    with directory_lock(out_dir):
        matches = []
        counts = Counter()
        for row in read_jsonl(out_dir / 'sources.jsonl'):
            text = row['source_sentence']
            provenance = row['provenance']
            annotation = provenance['annotation']
            selected = provenance['selection']
            marked = nonspace_positions(text, annotation['offsets'])
            pv = nonspace_positions(text, [selected['head_span'], selected['particle_span']])
            if not pv <= marked:
                continue
            extra = marked - pv
            if not extra:
                kind = 'exact'
            elif all(unicodedata.category(text[index]).startswith('P') for index in extra):
                kind = 'punctuation_only'
            else:
                continue
            matches.append({**row, 'pv_span_match': kind})
            counts[kind] += 1
        write_jsonl(output, matches)
    print(f'Wrote {len(matches)} matches to {output} '
          f'({counts["exact"]} exact, {counts["punctuation_only"]} punctuation only).')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=REPRO / 'output' / 'magpie-prepared',
                        help='Prepared MAGPIE directory containing sources.jsonl')
    args = parser.parse_args()
    export_pv_span_matches(args.out_dir)


if __name__ == '__main__':
    main()
