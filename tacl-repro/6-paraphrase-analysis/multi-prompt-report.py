#!/usr/bin/env python3
"""Compare paired prompt variants without downloading models or parser resources."""
from __future__ import annotations

import argparse
import csv
import itertools
import hashlib
import re
import statistics
import json
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path



def normalized(text):
    return ' '.join(text.split())


def compare(records, variants, expected_keys=None):
    """Use complete blocks only for diversity; keep missing outputs visible in review."""
    latest = {}
    for row in records:
        key = tuple(row[k] for k in ('record_id', 'prompt_mode', 'demo_policy', 'shots', 'prompt_variant'))
        if row['prompt_variant'] not in variants:
            raise ValueError(f'Unexpected prompt variant: {row["prompt_variant"]}')
        if key not in latest or row['status'] == 'ok' or latest[key]['status'] != 'ok':
            latest[key] = row
    groups = defaultdict(dict)
    for key, row in latest.items():
        groups[key[:-1]][key[-1]] = row
    if expected_keys is not None:
        for key in expected_keys:
            groups[key]  # Include blocks with no output at all.
        unexpected = set(groups) - set(expected_keys)
        if unexpected:
            raise ValueError('Results contain items/configurations absent from manifest')
    review, by_config, pairs = [], defaultdict(list), defaultdict(list)
    for key, block in sorted(groups.items()):
        record_id, mode, policy, shots = key
        exemplar = next(iter(block.values()), {})
        for row in block.values():
            for field in ('source_sentence', 'reference_sentence', 'target_pv', 'demonstration_ids'):
                if row.get(field) != exemplar.get(field):
                    raise ValueError(f'Inconsistent {field} for {key}')
        output = {variant: normalized(block[variant]['normalized_completion'])
                  for variant in variants if variant in block and block[variant]['status'] == 'ok'
                  and (block[variant].get('normalized_completion') or '').strip()}
        aligned = {'record_id': record_id, 'prompt_mode': mode, 'demo_policy': policy, 'shots': shots,
                   **{f: exemplar.get(f, '') for f in ('target_pv', 'source_sentence', 'reference_sentence')}}
        for variant in variants:
            aligned[variant] = output.get(variant, '')
            aligned[f'{variant}_status'] = block.get(variant, {}).get('status', 'missing')
        complete = len(output) == len(variants)
        aligned.update(complete=complete, distinct_outputs=len(set(output.values())) if complete else '',
                       useful_distinct_paraphrases='', meaning_fluency_and_target_notes='')
        review.append(aligned)
        by_config[(mode, policy, shots)].append(aligned)
        for left, right in itertools.combinations(variants, 2):
            if left in output and right in output:
                # Surface overlap only: no claim about semantic difference.
                a, b = output[left].split(), output[right].split()
                pairs[(mode, policy, shots, left, right)].append(
                    (output[left] != output[right], 1 - SequenceMatcher(None, a, b, autojunk=False).ratio()))
    summary = []
    for (mode, policy, shots), rows in sorted(by_config.items()):
        complete = [r for r in rows if r['complete']]
        n = len(complete)
        summary.append({'prompt_mode': mode, 'demo_policy': policy, 'shots': shots,
                        'planned_items_n': len(rows), 'complete_items_n': n, 'incomplete_items_n': len(rows) - n,
                        'mean_distinct_outputs': sum(r['distinct_outputs'] for r in complete) / n if n else None,
                        'items_with_multiple_outputs_n': sum(r['distinct_outputs'] > 1 for r in complete),
                        'multiple_outputs_ratio': sum(r['distinct_outputs'] > 1 for r in complete) / n if n else None})
    pairwise = [{'prompt_mode': m, 'demo_policy': p, 'shots': s, 'left': a, 'right': b,
                 'paired_items_n': len(values), 'different_output_ratio': sum(x for x, _ in values) / len(values),
                 'mean_token_sequence_distance': sum(x for _, x in values) / len(values)}
                for (m, p, s, a, b), values in sorted(pairs.items())]
    return summary, pairwise, review


def write_csv(path, rows):
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def token_distance(left, right):
    return 1 - SequenceMatcher(None, left, right, autojunk=False).ratio()


def target_only_edit(source, target, output):
    """Classify literal target-span edits; this does not judge meaning."""
    source, target, output = map(normalized, (source, target, output))
    if not target or source.count(target) != 1:
        return 'uncheckable_target'
    if output == source:
        return 'unchanged'
    prefix, suffix = source.split(target)
    if (output.startswith(prefix) and output.endswith(suffix)
            and len(output) >= len(prefix) + len(suffix)):
        return 'target_only'
    return 'outside_target_edit'


def target_only_results(review, variants):
    results = []
    for block in review:
        for variant in variants:
            usable = block[f'{variant}_status'] == 'ok' and bool(block[variant])
            results.append({**{key: block[key] for key in
                ('record_id', 'prompt_mode', 'demo_policy', 'shots', 'target_pv', 'source_sentence')},
                'prompt_variant': variant, 'output': block[variant],
                'status': block[f'{variant}_status'],
                'target_only_edit_result': target_only_edit(
                    block['source_sentence'], block['target_pv'], block[variant]) if usable else 'unavailable_output'})
    return results


def detailed_comparison(review, variants):
    """Pair the same instances within each mode/policy/shot configuration.

    Missing, failed, or empty outputs contribute to coverage counts, never to
    distance means. Pairwise denominators may differ from complete-block ones.
    """
    configurations = defaultdict(list)
    for row in review:
        configurations[(row['prompt_mode'], row['demo_policy'], row['shots'])].append(row)
    comparisons, profiles, patterns, item_pairs = [], [], [], []
    for (mode, policy, shots), blocks in sorted(configurations.items()):
        configuration = dict(prompt_mode=mode, demo_policy=policy, shots=shots)
        for variant in variants:
            successful = [b for b in blocks if b[f'{variant}_status'] == 'ok' and b[variant]]
            missing = sum(b[f'{variant}_status'] == 'missing' for b in blocks)
            edit_results = [target_only_edit(b['source_sentence'], b['target_pv'], b[variant])
                            for b in successful]
            checkable = sum(result != 'uncheckable_target' for result in edit_results)
            profiles.append({**configuration, 'prompt_variant': variant,
                'planned_items_n': len(blocks), 'successful_items_n': len(successful),
                'missing_items_n': missing, 'failed_or_empty_items_n': len(blocks) - len(successful) - missing,
                'mean_word_count': statistics.mean(len(b[variant].split()) for b in successful) if successful else None,
                'exact_input_copies_n': sum(b[variant] == normalized(b['source_sentence']) for b in successful),
                'target_only_checkable_n': checkable,
                'target_only_uncheckable_n': edit_results.count('uncheckable_target'),
                'target_only_edits_n': edit_results.count('target_only'),
                'target_only_unchanged_n': edit_results.count('unchanged'),
                'outside_target_edits_n': edit_results.count('outside_target_edit'),
                'target_only_edit_ratio': edit_results.count('target_only') / checkable if checkable else None,
                'extra_response_labels_n': sum('Paraphrase:' in b[variant] or 'Phrasal Verb:' in b[variant] for b in successful)})
        for left, right in itertools.combinations(variants, 2):
            paired = []
            for block in blocks:
                a, b = block[left], block[right]
                usable = (block[f'{left}_status'] == block[f'{right}_status'] == 'ok' and bool(a) and bool(b))
                lexical_a = re.findall(r'\w+', a.casefold())
                lexical_b = re.findall(r'\w+', b.casefold())
                pair = {**configuration, 'record_id': block['record_id'], 'left': left, 'right': right,
                    'left_status': block[f'{left}_status'], 'right_status': block[f'{right}_status'],
                    'paired': usable,
                    'different_strings': a != b if usable else None,
                    'token_sequence_distance': token_distance(a.split(), b.split()) if usable else None,
                    'different_after_case_and_punctuation_normalization': lexical_a != lexical_b if usable else None,
                    'case_and_punctuation_normalized_distance': token_distance(lexical_a, lexical_b) if usable else None}
                item_pairs.append(pair)
                if usable:
                    paired.append(pair)
            n = len(paired)
            distances = [p['token_sequence_distance'] for p in paired]
            comparisons.append({**configuration, 'left': left, 'right': right,
                'planned_items_n': len(blocks), 'paired_items_n': n, 'unpaired_items_n': len(blocks) - n,
                'different_strings_n': sum(p['different_strings'] for p in paired),
                'different_output_ratio': sum(p['different_strings'] for p in paired) / n if n else None,
                'mean_token_sequence_distance': statistics.mean(distances) if n else None,
                'median_token_sequence_distance': statistics.median(distances) if n else None,
                'different_after_case_and_punctuation_normalization_n': sum(
                    p['different_after_case_and_punctuation_normalization'] for p in paired),
                'mean_case_and_punctuation_normalized_distance': statistics.mean(
                    p['case_and_punctuation_normalized_distance'] for p in paired) if n else None})
        for block in blocks:
            groups = defaultdict(list)
            for variant in variants:
                if block[f'{variant}_status'] == 'ok' and block[variant]:
                    groups[block[variant]].append(variant)
            complete = sum(len(vs) for vs in groups.values()) == len(variants)
            if not complete:
                pattern = 'incomplete'
            elif len(groups) == 1:
                pattern = 'all_same'
            elif len(groups) == len(variants):
                pattern = 'all_different'
            elif len(groups) == 2 and sorted(map(len, groups.values())) == [1, len(variants) - 1]:
                outlier = next(vs[0] for vs in groups.values() if len(vs) == 1)
                pattern = f'only_{outlier}_differs'
            else:
                pattern = 'mixed_groups'
            patterns.append({**configuration, 'record_id': block['record_id'], 'complete': complete,
                'agreement_pattern': pattern, 'agreement_groups': json.dumps(list(groups.values()))})
    return comparisons, profiles, patterns, item_pairs


def markdown_report(summary, comparisons, profiles, patterns, review, variants):
    """Generate descriptive comparisons and examples, without semantic judgments."""
    lines = ['# Variation between prompts', '',
        f'Prompt variants: {", ".join(variants)}.', '',
        'Comparisons pair the same instance within each mode, demonstration policy, and shot count. '
        'Demonstration IDs/order must match across recorded variants.', '',
        '## Pairwise differences', '',
        '| Mode | Policy | Shots | Pair | Different / paired | Unpaired | Mean distance | Median distance | Different ignoring case/punctuation |',
        '| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    def number(value):
        return f'{value:.3f}' if value is not None else 'n/a'
    for p in comparisons:
        lines.append(f"| {p['prompt_mode']} | {p['demo_policy']} | {p['shots']} | {p['left']} vs {p['right']} | "
            f"{p['different_strings_n']}/{p['paired_items_n']} | {p['unpaired_items_n']} | "
            f"{number(p['mean_token_sequence_distance'])} | {number(p['median_token_sequence_distance'])} | "
            f"{p['different_after_case_and_punctuation_normalization_n']}/{p['paired_items_n']} |")
    lines += ['', '## Per-prompt behavior', '',
        '| Mode | Policy | Shots | Prompt | Successful / planned | Mean words | Unchanged | Extra response labels |',
        '| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |']
    for p in profiles:
        lines.append(f"| {p['prompt_mode']} | {p['demo_policy']} | {p['shots']} | {p['prompt_variant']} | "
            f"{p['successful_items_n']}/{p['planned_items_n']} | {number(p['mean_word_count'])} | "
            f"{p['exact_input_copies_n']} | {p['extra_response_labels_n']} |")
    lines += ['', '## Target-only edit check', '',
        '| Mode | Policy | Shots | Prompt | Target-only / checkable | Unchanged (checkable) | Outside-target edits | Uncheckable targets |',
        '| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |']
    for p in profiles:
        lines.append(f"| {p['prompt_mode']} | {p['demo_policy']} | {p['shots']} | {p['prompt_variant']} | "
            f"{p['target_only_edits_n']}/{p['target_only_checkable_n']} | {p['target_only_unchanged_n']} | "
            f"{p['outside_target_edits_n']} | {p['target_only_uncheckable_n']} |")
    lines += ['', 'The check requires exactly one literal target occurrence in the source after whitespace '
        'normalization. A changed output passes only if the source prefix and suffix outside that span '
        'are preserved exactly, including case and punctuation. Unchanged outputs are counted separately '
        'and do not pass. Missing, failed, and empty outputs are excluded from the checkable denominator. '
        'Sources without a unique literal target span are uncheckable; separable targets are not aligned. '
        'This is a strict surface check: punctuation-only edits outside the target fail, while deletion '
        'or a non-equivalent replacement inside it can pass. It does not validate meaning or the target extraction. '
        'Per-record results are in target-only-edits.csv; aggregate counts are also in prompt-profiles.csv.', '']
    lines += ['', '## Agreement patterns', '',
        '| Mode | Policy | Shots | Pattern | Items |', '| --- | --- | ---: | --- | ---: |']
    counts = defaultdict(int)
    for p in patterns:
        counts[(p['prompt_mode'], p['demo_policy'], p['shots'], p['agreement_pattern'])] += 1
    for (mode, policy, shots, pattern), n in sorted(counts.items()):
        lines.append(f'| {mode} | {policy} | {shots} | {pattern} | {n} |')
    lines += ['', '## Interpretation and definitions', '',
        'Distances are 1 minus Python SequenceMatcher.ratio (autojunk disabled), using whitespace-separated tokens. '
        'Zero means identical token sequences; one means no matching tokens. The sensitivity check uses '
        'Unicode word tokens from casefolded text, removing punctuation. It retains word order.', '',
        'Counts and distances measure surface changes. They can reflect target replacements, edits elsewhere '
        'in the sentence, response annotations, or meaning changes. They do not establish semantic equivalence '
        'or the number of distinct target replacements. No prompt is automatically ranked as better.', '',
        'Unchanged means the output matches the source sentence after whitespace normalization; case and punctuation must match. '
        'All strings have whitespace normalized. Pairwise metrics use successful, nonempty outputs for both '
        'prompts; diversity metrics require all variants. Profiles report missing/failed coverage separately '
        'in CSV. Extra response labels means the output contains Paraphrase: or Phrasal Verb:.', '',
        'Retries use the latest success for each configuration, or the latest failure if no success exists. '
        'Denominators remain explicit, including pairs '
        'with no successful outputs.', '', '## Illustrative paired outputs', '',
        'For each configuration, the two complete items with the largest average pairwise token distance '
        'are shown below (ties broken by record ID). This selects high surface variation, not quality or '
        'semantic difference; use the full side-by-side CSV to review all items.']
    configurations = defaultdict(list)
    for b in review:
        if b['complete']:
            distances = [token_distance(b[a].split(), b[c].split()) for a, c in itertools.combinations(variants, 2)]
            score = statistics.mean(distances) if distances else 0
            configurations[(b['prompt_mode'], b['demo_policy'], b['shots'])].append((score, b))
    for (mode, policy, shots), candidates in sorted(configurations.items()):
        for score, b in sorted(candidates, key=lambda x: (-x[0], x[1]['record_id']))[:2]:
            lines += ['', f"### {mode}, {policy}, {shots} shots — {b['record_id']}", '',
                f"Target: {b['target_pv']}. Mean pairwise distance: {score:.3f}.", '',
                'Source: ' + b['source_sentence'], '']
            for variant in variants:
                lines += [f"- **{variant}:** {b[variant]}"]
    if not summary:
        lines += ['', 'No item/configuration blocks are specified by the run manifest.']
    lines += ['', '## Files', '',
        '- `prompt-comparison.csv` / `prompt-pairwise.csv`: identical pairwise summaries.',
        '- `prompt-pairwise-items.csv`: per-item distances and pair coverage.',
        '- `prompt-profiles.csv`: per-prompt coverage, length, unchanged outputs, and response labels.',
        '- `target-only-edits.csv`: per-record target-only edit classifications for each prompt.',
        '- `prompt-agreement-patterns.csv`: agreement groups for each item/configuration.',
        '- `prompt-diversity.csv`: distinct-output counts on complete blocks.',
        '- `prompt-side-by-side-review.csv`: aligned outputs with blank human-review fields.',
        '- `analysis-manifest.json`: input hashes and reporting-script hash.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Run directory or generations.jsonl')
    parser.add_argument('--manifest', type=Path, help='Defaults to run-manifest.json beside results')
    parser.add_argument('--output-dir', type=Path, help='Defaults to analysis/ beside results')
    args = parser.parse_args()
    results_path = args.results / 'generations.jsonl' if args.results.is_dir() else args.results
    manifest_path = args.manifest or results_path.with_name('run-manifest.json')
    output_dir = args.output_dir or results_path.parent / 'analysis'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    spec = manifest.get('spec', manifest)
    records = [json.loads(line) for line in results_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    digest = hashlib.sha256(json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if any(r.get('run_manifest_sha256') != digest for r in records):
        raise ValueError('Results do not match the supplied run manifest')
    selected_ids = spec['selected_record_ids']
    variants = spec['prompt_variants']
    if not variants or len(set(variants)) != len(variants):
        raise ValueError('Manifest must specify distinct prompt variants')
    keys = list(itertools.product(selected_ids, spec['prompt_modes'], spec['demo_policies'], spec['shots']))
    summary, _, review = compare(records, variants, keys)
    comparisons, profiles, patterns, item_pairs = detailed_comparison(review, variants)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('prompt-diversity.csv', summary), ('prompt-pairwise.csv', comparisons),
                           ('prompt-comparison.csv', comparisons), ('prompt-profiles.csv', profiles),
                           ('prompt-agreement-patterns.csv', patterns), ('prompt-pairwise-items.csv', item_pairs),
                           ('target-only-edits.csv', target_only_results(review, variants)),
                           ('prompt-side-by-side-review.csv', review)]:
        destination = output_dir / filename
        # Preserve manual annotations when regenerating the side-by-side sheet.
        if filename == 'prompt-side-by-side-review.csv' and destination.exists():
            with destination.open(newline='', encoding='utf-8') as handle:
                existing = {tuple(r[k] for k in ('record_id', 'prompt_mode', 'demo_policy', 'shots')): r
                            for r in csv.DictReader(handle)}
            for r in rows:
                old = existing.get(tuple(str(r[k]) for k in ('record_id', 'prompt_mode', 'demo_policy', 'shots')), {})
                if all(old.get(v) == r[v] for v in variants):
                    for field in ('useful_distinct_paraphrases', 'meaning_fluency_and_target_notes'):
                        r[field] = old.get(field, '')
        write_csv(destination, rows)
    report = markdown_report(summary, comparisons, profiles, patterns, review, variants)
    (output_dir / 'prompt-variation.md').write_text(report, encoding='utf-8')
    def file_hash(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    provenance = {'results_path': str(results_path), 'results_sha256': file_hash(results_path),
        'run_manifest_path': str(manifest_path), 'run_manifest_file_sha256': file_hash(manifest_path),
        'run_manifest_canonical_sha256': digest,
        'selected_instance_ids': selected_ids, 'report_script_sha256': file_hash(Path(__file__)),
        'python_version': sys.version, 'comparison_version': 'paired-prompt-variation-v2'}
    (output_dir / 'analysis-manifest.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Wrote {len(review)} aligned blocks to {output_dir}')
    print('Report: ' + str(output_dir / 'prompt-variation.md'))
    print('Distances measure surface variation; target replacements and meaning require qualitative review.')


if __name__ == '__main__':
    main()
