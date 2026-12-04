#!/usr/bin/env python3
"""Paired prompt sensitivity of parser-assisted PV-handling outcomes (no API calls)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

VALID = {'unmodified', 'simplex_head_only', 'other_expression'}
KEY_FIELDS = ('record_id', 'prompt_mode', 'demo_policy', 'shots', 'prompt_variant')


def key(row):
    return tuple(row[f] for f in KEY_FIELDS)


def paired_change(before, after, seed=42, samples=20000):
    """Paired binary disagreement change; bootstrap resamples instances, not outputs."""
    if len(before) != len(after):
        raise ValueError('Paired observations must have matching lengths')
    n = len(before)
    if not n:
        return dict(paired_items_n=0, before_unstable_n=0, after_unstable_n=0,
                    stabilized_n=0, destabilized_n=0, disagreement_change=None,
                    ci95_low=None, ci95_high=None, exact_mcnemar_p=None)
    differences = [int(b) - int(a) for a, b in zip(before, after)]
    stabilized = sum(a and not b for a, b in zip(before, after))
    destabilized = sum(b and not a for a, b in zip(before, after))
    discordant = stabilized + destabilized
    p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(stabilized, destabilized) + 1))
            / 2 ** discordant) if discordant else 1.
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(samples))
    return dict(paired_items_n=n, before_unstable_n=sum(before), after_unstable_n=sum(after),
                stabilized_n=stabilized, destabilized_n=destabilized,
                disagreement_change=statistics.mean(differences),
                ci95_low=means[int((samples - 1) * .025)], ci95_high=means[int((samples - 1) * .975)],
                exact_mcnemar_p=p)


def summarize(records, variants, expected_keys, seed=42, samples=20000):
    by_key = {key(r): r for r in records}
    groups = defaultdict(dict)
    for rid, mode, policy, shots, variant in expected_keys:
        groups[(mode, policy, shots, rid)][variant] = by_key.get((rid, mode, policy, shots, variant), {})
    profiles, triplets, pairs = [], [], []
    by_config = defaultdict(list)
    for (mode, policy, shots, rid), block in sorted(groups.items()):
        base = dict(prompt_mode=mode, demo_policy=policy, shots=shots, record_id=rid)
        labels = {v: block[v].get('class', 'missing') for v in variants}
        eligible = all(block[v].get('status') == 'ok' and labels[v] in VALID for v in variants)
        row = {**base, 'eligible': eligible, 'outcomes_disagree': len(set(labels.values())) > 1 if eligible else None}
        exemplar = next((r for r in block.values() if r), {})
        row.update(source_sentence=exemplar.get('source_sentence', ''), target_pv=exemplar.get('target_pv', ''))
        for v in variants:
            row[v + '_class'] = labels[v]
            row[v + '_output'] = block[v].get('normalized_completion', '')
        triplets.append(row)
        by_config[(mode, policy, shots)].append((labels, block))
        for left, right in itertools.combinations(variants, 2):
            usable = all(block[v].get('status') == 'ok' and labels[v] in VALID for v in (left, right))
            pairs.append({**base, 'left': left, 'right': right, 'left_class': labels[left], 'right_class': labels[right],
                          'eligible': usable, 'outcomes_disagree': labels[left] != labels[right] if usable else None})
    stability = []
    for (mode, policy, shots), blocks in sorted(by_config.items()):
        eligible = [r for r in triplets if (r['prompt_mode'], r['demo_policy'], r['shots']) == (mode, policy, shots) and r['eligible']]
        n = len(eligible)
        stability.append(dict(prompt_mode=mode, demo_policy=policy, shots=shots,
            planned_items_n=len(blocks), eligible_items_n=n, unresolved_items_n=len(blocks) - n,
            disagreeing_items_n=sum(r['outcomes_disagree'] for r in eligible),
            disagreement_ratio=sum(r['outcomes_disagree'] for r in eligible) / n if n else None))
        for v in variants:
            counts = Counter(labels[v] for labels, block in blocks if block[v].get('status') == 'ok' and labels[v] in VALID)
            denominator = sum(counts.values())
            profiles.append(dict(prompt_mode=mode, demo_policy=policy, shots=shots, prompt_variant=v,
                planned_items_n=len(blocks), eligible_items_n=denominator, unresolved_items_n=len(blocks) - denominator,
                retained_n=counts['unmodified'], head_only_n=counts['simplex_head_only'], other_expression_n=counts['other_expression'],
                UM_ratio=counts['unmodified'] / denominator if denominator else None,
                SV_ratio=counts['simplex_head_only'] / denominator if denominator else None))
    changes = []
    modes_policies = sorted({(r['prompt_mode'], r['demo_policy']) for r in triplets})
    for mode, policy in modes_policies:
        relevant = [r for r in triplets if (r['prompt_mode'], r['demo_policy']) == (mode, policy)]
        by_item = defaultdict(dict)
        for r in relevant:
            if r['eligible']:
                by_item[r['record_id']][r['shots']] = r['outcomes_disagree']
        for before_shots, after_shots in itertools.combinations(sorted({r['shots'] for r in relevant}), 2):
            paired = [item for _, item in sorted(by_item.items()) if before_shots in item and after_shots in item]
            changes.append(dict(prompt_mode=mode, demo_policy=policy, before_shots=before_shots, after_shots=after_shots,
                **paired_change([r[before_shots] for r in paired], [r[after_shots] for r in paired], seed, samples)))
    pair_summary = []
    for mode, policy, shots in sorted(by_config):
        for left, right in itertools.combinations(variants, 2):
            selected = [r for r in pairs if (r['prompt_mode'], r['demo_policy'], r['shots'], r['left'], r['right']) == (mode, policy, shots, left, right)]
            eligible = [r for r in selected if r['eligible']]
            n = len(eligible)
            pair_summary.append(dict(prompt_mode=mode, demo_policy=policy, shots=shots, left=left, right=right,
                planned_items_n=len(selected), eligible_items_n=n,
                disagreeing_items_n=sum(r['outcomes_disagree'] for r in eligible),
                disagreement_ratio=sum(r['outcomes_disagree'] for r in eligible) / n if n else None))
    return profiles, stability, changes, pair_summary, triplets


def parse_outputs(records):
    import stanza
    import torch
    source = Path(__file__).with_name('paraphrase-analysis.py')
    spec = importlib.util.spec_from_file_location('paraphrase_metrics', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.set_num_threads(4)
    nlp = stanza.Pipeline('en', processors='tokenize,pos,lemma,depparse', use_gpu=False,
                         download_method=None, verbose=False)
    cache = {}
    def cached_nlp(text):
        if text not in cache:
            cache[text] = nlp(text)
        return cache[text]
    results = []
    for index, row in enumerate(records, 1):
        parsed = dict(row)
        if row['status'] == 'ok':
            parsed.update(module.analyse(cached_nlp, row['normalized_completion'], row['target_pv_lemma']))
        results.append(parsed)
        if index % 100 == 0:
            print(f'Parsed {index}/{len(records)} outputs', flush=True)
    return results, {'stanza': stanza.__version__, 'torch': torch.__version__,
                     'classifier_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}


def write_csv(path, records):
    with path.open('w', newline='', encoding='utf-8') as handle:
        if records:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--diagnostics', type=Path, help='Reuse parser diagnostics instead of parsing again')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--bootstrap-samples', type=int, default=20000)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error('--bootstrap-samples must be positive')
    manifest_path = args.run / 'run-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    spec = manifest.get('spec', manifest)
    digest = hashlib.sha256(json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    results_path = args.run / 'generations.jsonl'
    originals = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
    if any(r['run_manifest_sha256'] != digest for r in originals):
        raise ValueError('Generation rows do not match the run manifest')
    latest = {}
    for r in originals:
        if key(r) not in latest or r['status'] == 'ok' or latest[key(r)]['status'] != 'ok':
            latest[key(r)] = r
    versions = {}
    if args.diagnostics:
        records = [json.loads(line) for line in args.diagnostics.read_text().splitlines() if line.strip()]
        if len({key(r) for r in records}) != len(records) or {key(r) for r in records} != latest.keys():
            raise ValueError('Diagnostics must cover exactly the current generation configurations')
        for r in records:
            original = latest[key(r)]
            if any(r.get(f) != original.get(f) for f in ('run_manifest_sha256', 'normalized_completion', 'status', 'target_pv_lemma', 'source_sentence')):
                raise ValueError('Diagnostics do not match current generation content')
    else:
        records, versions = parse_outputs(list(latest.values()))
    expected = list(itertools.product(spec['selected_record_ids'], spec['prompt_modes'], spec['demo_policies'], spec['shots'], spec['prompt_variants']))
    if latest.keys() - set(expected):
        raise ValueError('Generation configurations are absent from manifest')
    outputs = summarize(records, spec['prompt_variants'], expected, args.seed, args.bootstrap_samples)
    output = args.output_dir or args.run / 'analysis' / 'task-outcomes'
    output.mkdir(parents=True, exist_ok=True)
    diagnostics_path = output / 'per_item_diagnostics.jsonl'
    diagnostics_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
    for name, data in zip(('outcomes-by-prompt.csv', 'outcome-stability.csv', 'shot-stability-change.csv',
                           'outcome-pairwise.csv', 'outcome-side-by-side.csv'), outputs):
        write_csv(output / name, data)
    lines = ['# Task-outcome stability across prompts', '',
        'Outcome classes: target retained, target head only, and other expression. '
        'Other expression is a structural category, not a finding of semantic equivalence.', '',
        '| Mode | Policy | Shots | Items with differing categories | Unresolved items |',
        '| --- | --- | ---: | ---: | ---: |']
    for r in outputs[1]:
        lines.append(f"| {r['prompt_mode']} | {r['demo_policy']} | {r['shots']} | "
                     f"{r['disagreeing_items_n']}/{r['eligible_items_n']} | {r['unresolved_items_n']} |")
    lines += ['', '## Paired changes across shot counts', '',
        'Only instances with all prompts classifiable at both shot counts enter these paired comparisons. '
        'A negative change means less categorical disagreement.', '',
        '| Mode | Policy | Shots | Paired items | Stabilized | Destabilized | Change | Bootstrap 95% CI | Exact McNemar p |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |']
    for r in outputs[2]:
        if r['disagreement_change'] is not None:
            lines.append(f"| {r['prompt_mode']} | {r['demo_policy']} | {r['before_shots']} to {r['after_shots']} | "
                         f"{r['paired_items_n']} | {r['stabilized_n']} | {r['destabilized_n']} | "
                         f"{r['disagreement_change']:+.1%} | [{r['ci95_low']:+.1%}, {r['ci95_high']:+.1%}] | "
                         f"{r['exact_mcnemar_p']:.3f} |")
    lines += ['', '## Interpretation limits', '',
        'These are parser-assisted estimates for this pilot, not human-adjudicated outcomes. '
        'Parser failures, missing generations, and target heads in another PV are unresolved, '
        'not additional task-outcome classes. No input exclusions are applied during analysis.', '',
        'Statistical tests are two-sided and unadjusted. A nonsignificant change does not establish '
        'equivalence or robustness. The bootstrap resamples instances as paired units and is conditional '
        'on the supplied parser classifications. It does not model parser error or generalize to other models.', '',
        'Inspect outcome-side-by-side.csv for changed items and outcomes-by-prompt.csv for UM/SV rates. '
        'Semantic validity, whole-sentence usability, and target-only instruction compliance are not '
        'established by these three classes. Source/target metadata errors can also affect classification.', '']
    (output / 'outcome-stability.md').write_text('\n'.join(lines))
    metadata = {'results_sha256': hashlib.sha256(results_path.read_bytes()).hexdigest(),
                'run_manifest_canonical_sha256': digest, 'parser_versions': versions,
                'supplied_diagnostics': str(args.diagnostics) if args.diagnostics else None,
                'diagnostics_sha256': hashlib.sha256(diagnostics_path.read_bytes()).hexdigest(),
                'bootstrap_seed': args.seed, 'bootstrap_samples': args.bootstrap_samples,
                'report_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'method': 'Instance-paired percentile bootstrap for change in any-prompt categorical disagreement; exact two-sided McNemar test.',
                'limitation': 'Parser-assisted PV handling only. Other expression does not establish semantic equivalence or output quality.'}
    (output / 'analysis-manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    for row in outputs[1]:
        print(json.dumps(row))
    for row in outputs[2]:
        print(json.dumps(row))
    print('Results: ' + str(output))


if __name__ == '__main__':
    main()
