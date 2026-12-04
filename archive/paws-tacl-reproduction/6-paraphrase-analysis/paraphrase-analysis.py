#!/usr/bin/env python3
"""Parser-assisted metrics and blind human-review export for paraphrase generations."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import uuid
from pathlib import Path


import pandas as pd


BERTSCORE_MODEL = 'roberta-large'


def vpcs(doc) -> list[str]:
    result = []
    for sentence in doc.sentences:
        for word in sentence.words:
            if word.deprel == 'compound:prt' and word.head > 0:
                head = sentence.words[word.head - 1]
                if head.upos in {'VERB', 'AUX'}:
                    result.append(f'{(head.lemma or head.text).lower()} {(word.lemma or word.text).lower()}')
    return result


def analyse(nlp, text: str, target: str) -> dict:
    if not text or not text.strip():
        return {'class': 'parse_failure', 'reason': 'empty_completion'}
    try:
        doc = nlp(text)
        words = [word for sentence in doc.sentences for word in sentence.words]
        if not words:
            return {'class': 'parse_failure', 'reason': 'no_tokens'}
        found, head = vpcs(doc), target.split()[0]
        verb_heads = {(w.lemma or w.text).lower() for w in words if w.upos in {'VERB', 'AUX'}}
        particle_heads = set()
        for sentence in doc.sentences:
            particle_heads.update((sentence.words[w.head - 1].lemma or sentence.words[w.head - 1].text).lower()
                                  for w in sentence.words if w.deprel == 'compound:prt' and w.head > 0)
        if target in found:
            label = 'unmodified'
        elif head in particle_heads:
            label = 'ambiguous_target_head_in_other_vpc'
        elif head in verb_heads:
            label = 'simplex_head_only'
        else:
            label = 'other_expression'
        return {'class': label, 'output_vpcs': found, 'target_retained': target in found,
                'target_head_without_target_particle': head in verb_heads and target not in found,
                'target_head_absent': head not in verb_heads,
                'other_output_vpcs': [pv for pv in found if pv != target]}
    except Exception as exc:
        return {'class': 'parse_failure', 'reason': repr(exc)}


def blind_export(diagnostics: pd.DataFrame, output_dir: Path, sample_size: int, seed: int) -> None:
    eligible = diagnostics[diagnostics['status'].eq('ok')].copy()
    rng, chosen = random.Random(seed), []
    groups = [group for _, group in eligible.groupby(['prompt_variant', 'prompt_mode', 'demo_policy', 'shots', 'class'], dropna=False)]
    while groups and len(chosen) < min(sample_size, len(eligible)):
        next_groups = []
        for group in groups:
            available = group[~group.index.isin(chosen)]
            if len(available) and len(chosen) < sample_size:
                chosen.append(rng.choice(available.index.tolist()))
            if len(available) > 1:
                next_groups.append(group)
        groups = next_groups
    sample = eligible.loc[chosen].copy()
    sample['opaque_id'] = [uuid.uuid5(uuid.NAMESPACE_URL, f'{seed}:{index}').hex[:16] for index in sample.index]
    public = sample[['opaque_id', 'target_pv', 'source_sentence', 'normalized_completion']].rename(columns={'source_sentence': 'sentence', 'normalized_completion': 'paraphrase'})
    for reviewer in ('a', 'b'):
        public[f'meaning_preservation_{reviewer}_0_1'] = ''
        public[f'pv_paraphrasing_{reviewer}_0_retained_1_head_2_equivalent'] = ''
        public[f'fluency_{reviewer}_1_4'] = ''
    public.to_csv(output_dir / 'blind-human-review.csv', index=False)
    sample[['opaque_id', 'record_id', 'prompt_variant', 'prompt_mode', 'demo_policy', 'shots', 'class']].to_csv(output_dir / 'blind-human-review-private-map.csv', index=False)


def reviewer_agreement(path: Path) -> pd.DataFrame:
    """Report exact agreement from the blind sheet; joins are always by opaque ID."""
    review = pd.read_csv(path, dtype=str).fillna('')
    if 'opaque_id' not in review:
        raise ValueError('review sheet has no opaque_id column')
    labels = ('meaning_preservation', 'pv_paraphrasing', 'fluency')
    report = []
    for label in labels:
        left = next(c for c in review if c.startswith(label + '_a_'))
        right = next(c for c in review if c.startswith(label + '_b_'))
        paired = review[(review[left] != '') & (review[right] != '')]
        report.append({
            'label': label, 'paired_n': len(paired),
            'exact_agreement': (paired[left] == paired[right]).mean() if len(paired) else None,
        })
    return pd.DataFrame(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='generations.jsonl from the generation notebook')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--review-sample-size', type=int, default=100)
    parser.add_argument('--seed', type=int, default=20261015)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--review-csv', type=Path, help='Completed blind sheet: emit reviewer agreement')
    args = parser.parse_args()
    import stanza
    from evaluate import load

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stanza.download('en', processors='tokenize,pos,lemma,depparse', verbose=False)
    nlp = stanza.Pipeline('en', processors='tokenize,pos,lemma,depparse', use_gpu=not args.cpu, verbose=False)
    records = [json.loads(line) for line in args.results.read_text(encoding='utf-8').splitlines() if line]
    for row in records:
        row.setdefault('prompt_variant', 'legacy')
    # Retries are append-only; retain the latest success per experimental cell.
    deduplicated = {}
    for row in records:
        key = tuple(row[k] for k in ('record_id', 'prompt_variant', 'prompt_mode', 'demo_policy', 'shots'))
        if key not in deduplicated or row['status'] == 'ok' or deduplicated[key]['status'] != 'ok':
            deduplicated[key] = row
    records = list(deduplicated.values())
    for row in records:
        if row['status'] == 'ok':
            row['exact_input_copy'] = row['normalized_completion'] == ' '.join(row['source_sentence'].strip().split())
            row.update(analyse(nlp, row['normalized_completion'], row.get('target_pv_lemma', row['target_pv'])))
    frame = pd.DataFrame(records)
    frame['bertscore_f1'] = None
    successful = frame[frame['status'].eq('ok')].copy()
    valid = successful[~successful['class'].isin(['parse_failure', 'ambiguous_target_head_in_other_vpc'])].copy()
    if len(valid):
        score = load('bertscore').compute(
            predictions=valid['normalized_completion'].tolist(),
            references=valid['reference_sentence'].tolist(),
            model_type=BERTSCORE_MODEL,
        )['f1']
        successful.loc[valid.index, 'bertscore_f1'] = score
        frame.loc[valid.index, 'bertscore_f1'] = score
    summary = []
    for key, group in successful.groupby(['prompt_mode', 'demo_policy', 'shots', 'prompt_variant']):
        denominator = group[~group['class'].isin(['parse_failure', 'ambiguous_target_head_in_other_vpc'])]
        summary.append({'prompt_mode': key[0], 'demo_policy': key[1], 'shots': key[2], 'prompt_variant': key[3],
                        'generated_n': len(group), 'metric_denominator_n': len(denominator),
                        'bertscore_denominator_n': denominator['bertscore_f1'].notna().sum(),
                        'BERTScore_model': BERTSCORE_MODEL,
                        'BERTScore_F1': denominator['bertscore_f1'].mean(),
                        'UM_ratio': (denominator['class'] == 'unmodified').mean(),
                        'SV_ratio': (denominator['class'] == 'simplex_head_only').mean(),
                        'parse_failures_n': (group['class'] == 'parse_failure').sum(),
                        'ambiguous_n': (group['class'] == 'ambiguous_target_head_in_other_vpc').sum(),
                        'exact_input_copy_n': group['exact_input_copy'].sum()})
    frame.to_json(args.output_dir / 'per_item_diagnostics.jsonl', orient='records', lines=True, force_ascii=False)
    pd.DataFrame(summary).sort_values(['prompt_mode', 'shots', 'demo_policy', 'prompt_variant']).to_csv(args.output_dir / 'metrics-by-configuration.csv', index=False)
    if args.review_csv:
        reviewer_agreement(args.review_csv).to_csv(args.output_dir / 'human-review-agreement.csv', index=False)
    else:
        blind_export(frame, args.output_dir, args.review_sample_size, args.seed)
    print(f'Wrote diagnostics, metrics, and blind review files to {args.output_dir}')


if __name__ == '__main__':
    main()
