"""Full-release lemma frequencies and comparison with McCarthy (2003)."""

from collections import Counter
import csv
import io
import math
from statistics import correlation


BANDS = ('low', 'middle', 'high')


def normalize_lemma(lemma):
    return ' '.join(lemma.casefold().split())


def cutoffs(counts):
    values = sorted(counts)
    if not values:
        return None
    return [values[math.ceil(len(values) * quantile / 3) - 1] for quantile in (1, 2)]


def band(count, boundaries):
    return BANDS[sum(count > boundary for boundary in boundaries)]


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranked = [0.] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[start]] == values[order[end]]:
            end += 1
        for index in order[start:end]:
            ranked[index] = (start + 1 + end) / 2
        start = end
    return ranked


def load_mccarthy_counts(mccarthy_bytes):
    reader = csv.DictReader(io.StringIO(mccarthy_bytes.decode('utf-8-sig')))
    reader.fieldnames = [name.strip() for name in reader.fieldnames or []]
    if not {'pv', 'freq'} <= set(reader.fieldnames):
        raise ValueError('McCarthy CSV requires pv and freq columns')
    external = {}
    for row in reader:
        lemma = normalize_lemma(row['pv'].replace('+', ' '))
        count = int(row['freq'])
        if not lemma or lemma in external or count < 0:
            raise ValueError(f'invalid or duplicate McCarthy frequency for {lemma!r}')
        external[lemma] = count
    return external


def frequency_table(rows, mccarthy_bytes):
    return frequency_table_from_counts(rows, load_mccarthy_counts(mccarthy_bytes))


def frequency_table_from_counts(rows, external):
    counts = Counter(row['target_pv_lemma'] for row in rows)
    thresholds = {'parapv_band': cutoffs(counts.values()), 'mccarthy_band': cutoffs(external.values())}
    table = {
        lemma: {
            'target_pv_lemma': lemma, 'parapv_count': count, 'mccarthy_count': external.get(lemma),
            'parapv_band': band(count, thresholds['parapv_band']),
            'mccarthy_band': band(external[lemma], thresholds['mccarthy_band'])
            if lemma in external else 'unmatched',
        }
        for lemma, count in sorted(counts.items())
    }
    matched = [(counts[lemma], external[lemma]) for lemma in counts.keys() & external.keys()]
    spearman = None
    if matched:
        left, right = zip(*matched)
        if len(set(left)) > 1 and len(set(right)) > 1:
            spearman = correlation(ranks(left), ranks(right))
    matched_sources = sum(left for left, _ in matched)
    return table, {
        'cutoffs': thresholds, 'mccarthy_lemmas': len(external), 'parapv_lemmas': len(counts),
        'matched_lemmas': len(matched), 'lemma_match_rate': len(matched) / len(counts),
        'matched_sources': matched_sources, 'source_match_rate': matched_sources / len(rows),
        'matched_count_spearman': spearman,
    }


def compare_mccarthy_counts(table, external, mccarthy_cutoffs):
    """Show both counts for the McCarthy inventory, grouping positive ParaPV counts separately."""
    parapv_cutoffs = cutoffs(table[lemma]['parapv_count'] for lemma in external.keys() & table.keys())
    by_mccarthy_band = {
        label: {'lemma_counts': dict.fromkeys((*BANDS, 'absent'), 0), 'parapv_sources': 0}
        for label in BANDS
    }
    rows = {}
    for lemma, mccarthy_count in sorted(external.items()):
        parapv_count = table.get(lemma, {}).get('parapv_count', 0)
        mccarthy_band = band(mccarthy_count, mccarthy_cutoffs)
        matched_band = band(parapv_count, parapv_cutoffs) if parapv_count else 'absent'
        rows[lemma] = {
            'target_pv_lemma': lemma, 'mccarthy_count': mccarthy_count, 'parapv_count': parapv_count,
            'mccarthy_band': mccarthy_band, 'parapv_mccarthy_matched_band': matched_band,
        }
        group = by_mccarthy_band[mccarthy_band]
        group['lemma_counts'][matched_band] += 1
        group['parapv_sources'] += parapv_count
    return rows, {'matched_parapv_cutoffs': parapv_cutoffs, 'by_mccarthy_band': by_mccarthy_band}
