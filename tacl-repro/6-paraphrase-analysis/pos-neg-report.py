#!/usr/bin/env python3
"""Report the pos/neg trial without models, API calls, or parser resources."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('pos_neg_locality', Path(__file__).with_name('multi-prompt-report.py'))
LOCALITY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LOCALITY)
KEY_FIELDS = ('record_id', 'prompt_mode', 'demo_policy', 'shots', 'prompt_variant', 'negative_condition')
REVIEW_FIELDS = ('meaning_preserved', 'target_replaced', 'usable', 'notes')
OCCURRENCES = {'positive_only': 0, 'negative_once': 1, 'negative_every_turn': 6}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return tuple(row[f] for f in KEY_FIELDS)


def load_run(run_dir):
    manifest = json.loads((run_dir / 'run-manifest.json').read_text())
    if manifest.get('experiment') != 'pos-neg-trial':
        raise ValueError('Expected a pos-neg-trial manifest')
    if (manifest['prompt_modes'] != ['target_specified'] or manifest['demo_policies'] != ['complex_only']
            or manifest['shots'] != [5]):
        raise ValueError('This report requires specified, complex-only, five-shot configurations')
    if not manifest['negative_conditions'] or not set(manifest['negative_conditions']) <= set(OCCURRENCES):
        raise ValueError('Unknown negative condition in manifest')
    expected = list(itertools.product(manifest['selected_record_ids'], manifest['prompt_modes'],
        manifest['demo_policies'], manifest['shots'], manifest['prompt_variants'], manifest['negative_conditions']))
    if len(set(expected)) != len(expected):
        raise ValueError('Duplicate configurations in manifest')
    expected_set = set(expected)
    plan = {r['record_id']: r for r in manifest['trial_plan']['evaluations']}
    manifest_hash = sha(canonical(manifest).encode())
    latest = {}
    for line in (run_dir / 'generations.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        config = key(row)
        if config not in expected_set:
            raise ValueError(f'Unexpected generation configuration: {config}')
        if row.get('run_manifest_sha256') != manifest_hash:
            raise ValueError('Generation manifest hash mismatch')
        entry = plan[row['record_id']]
        for field in ('source_sentence', 'target_pv', 'target_pv_lemma', 'evaluation_group'):
            if row[field] != entry[field]:
                raise ValueError(f'Inconsistent {field}: {config}')
        if row['demonstration_ids'] != manifest['demonstrations_by_record'][row['record_id']]:
            raise ValueError('Unmatched positive demonstrations')
        negatives = [] if row['negative_condition'] == 'positive_only' else manifest['trial_plan']['negative_example_ids']
        if row['negative_example_ids'] != negatives:
            raise ValueError('Unmatched negative examples')
        if row['negative_block_occurrences'] != OCCURRENCES[row['negative_condition']]:
            raise ValueError('Inconsistent negative exposure count')
        # Keep the latest success, or the latest failure when there is no success.
        if config not in latest or row['status'] == 'ok' or latest[config]['status'] != 'ok':
            latest[config] = row
    return manifest, expected, latest, plan


def build_outputs(manifest, expected, latest, plan):
    results, blind, mapping = [], [], []
    for config in expected:
        identity = dict(zip(KEY_FIELDS, config))
        entry = plan[identity['record_id']]
        row = latest.get(config, {})
        output = row.get('normalized_completion') or ''
        success = row.get('status') == 'ok' and bool(output.strip())
        locality = LOCALITY.target_only_edit(entry['source_sentence'], entry['target_pv'], output) if success else 'unavailable_output'
        result = {**identity, 'evaluation_group': entry['evaluation_group'],
                  'source_sentence': entry['source_sentence'], 'target_pv': entry['target_pv'],
                  'output': output, 'status': row.get('status', 'missing'), 'successful_nonempty': success,
                  'target_only_edit_result': locality,
                  **{f: row.get(f) for f in ('input_token_count', 'output_token_count', 'reached_token_limit')}}
        results.append(result)
        if success:
            review_id = 'review_' + sha(canonical(config).encode())[:20]
            blind.append({'review_id': review_id, 'source_sentence': entry['source_sentence'],
                          'target_pv': entry['target_pv'], 'output': output,
                          **{field: '' for field in REVIEW_FIELDS}})
            mapping.append({'review_id': review_id, **identity, 'evaluation_group': entry['evaluation_group']})
    random.Random(manifest['seed']).shuffle(blind)
    return results, blind, mapping


def preserve_reviews(path, blind):
    if not path.exists():
        return
    previous = read_csv(path)
    if len({r['review_id'] for r in previous}) != len(previous):
        raise ValueError('Duplicate review IDs in the filled review sheet')
    by_id = {r['review_id']: r for r in previous}
    current_ids = {r['review_id'] for r in blind}
    if any(r['review_id'] not in current_ids and any(r.get(f) for f in REVIEW_FIELDS) for r in previous):
        raise ValueError('Annotated outputs disappeared; use another output directory')
    for row in blind:
        old = by_id.get(row['review_id'])
        if old is None:
            continue
        if any(old[field] != row[field] for field in ('source_sentence', 'target_pv', 'output')):
            if any(old.get(f) for f in REVIEW_FIELDS):
                raise ValueError('An annotated output changed; use another output directory')
            continue
        for field in REVIEW_FIELDS:
            value = old.get(field, '')
            if field != 'notes' and value not in ('', '0', '1', 'uncertain'):
                raise ValueError(f'Invalid {field} label for {row["review_id"]}: {value}')
            row[field] = value


def summaries(results, blind, mapping):
    profiles = []
    buckets = defaultdict(list)
    for row in results:
        buckets[(row['evaluation_group'], row['prompt_variant'], row['negative_condition'])].append(row)
    for (group, variant, condition), rows in sorted(buckets.items()):
        checkable = [r for r in rows if r['target_only_edit_result'] not in ('uncheckable_target', 'unavailable_output')]
        counts = {name: sum(r['target_only_edit_result'] == name for r in rows)
                  for name in ('target_only', 'unchanged', 'outside_target_edit', 'uncheckable_target')}
        lengths = [r['input_token_count'] for r in rows if isinstance(r['input_token_count'], int)]
        profiles.append(dict(evaluation_group=group, prompt_variant=variant, negative_condition=condition,
            planned_n=len(rows), successful_nonempty_n=sum(r['successful_nonempty'] for r in rows),
            missing_n=sum(r['status'] == 'missing' for r in rows),
            failed_or_empty_n=sum(r['status'] != 'missing' and not r['successful_nonempty'] for r in rows),
            checkable_n=len(checkable), **{f'{k}_n': v for k, v in counts.items()},
            target_only_ratio=counts['target_only'] / len(checkable) if checkable else None,
            token_limit_hits_n=sum(r['reached_token_limit'] is True for r in rows),
            mean_input_tokens=sum(lengths) / len(lengths) if lengths else None))
    reviews_by_id = {r['review_id']: r for r in blind}
    annotations = {key(r): reviews_by_id[r['review_id']] for r in mapping}
    paired = []
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in results:
        grouped[(row['evaluation_group'], row['prompt_variant'])][row['record_id']][row['negative_condition']] = row
    for (group, variant), items in sorted(grouped.items()):
        conditions = sorted({c for block in items.values() for c in block}, key=list(OCCURRENCES).index)
        for left, right in itertools.combinations(conditions, 2):
            valid = [(block[left], block[right]) for block in items.values()
                     if block[left]['successful_nonempty'] and block[right]['successful_nonempty']]
            record = dict(evaluation_group=group, prompt_variant=variant, left=left, right=right,
                          planned_pairs_n=len(items), successful_pairs_n=len(valid),
                          different_outputs_n=sum(LOCALITY.normalized(a['output']) != LOCALITY.normalized(b['output']) for a, b in valid))
            for metric, fields in [('meaning', ('meaning_preserved',)),
                                   ('task_success', ('meaning_preserved', 'target_replaced', 'usable'))]:
                evaluated = []
                for a, b in valid:
                    aa, bb = annotations.get(key(a), {}), annotations.get(key(b), {})
                    if all(r.get(f) in ('0', '1') for r in (aa, bb) for f in fields):
                        evaluated.append((all(aa[f] == '1' for f in fields), all(bb[f] == '1' for f in fields)))
                record.update({f'{metric}_reviewed_pairs_n': len(evaluated),
                    f'{metric}_improved_n': sum(not a and b for a, b in evaluated),
                    f'{metric}_regressed_n': sum(a and not b for a, b in evaluated),
                    f'{metric}_both_success_n': sum(a and b for a, b in evaluated),
                    f'{metric}_both_failed_n': sum(not a and not b for a, b in evaluated)})
            paired.append(record)
    return profiles, paired


def report(run_dir, output_dir=None):
    run_dir = Path(run_dir)
    output_dir = Path(output_dir) if output_dir else run_dir / 'analysis/pos-neg'
    manifest, expected, latest, plan = load_run(run_dir)
    results, blind, mapping = build_outputs(manifest, expected, latest, plan)
    preserve_reviews(output_dir / 'blind-review.csv', blind)
    profiles, paired = summaries(results, blind, mapping)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / 'per-output.csv', results)
    write_csv(output_dir / 'condition-profiles.csv', profiles)
    write_csv(output_dir / 'paired-comparison.csv', paired, fields=list(paired[0]) if paired else
              ['evaluation_group', 'prompt_variant', 'left', 'right', 'successful_pairs_n'])
    write_csv(output_dir / 'blind-review.csv', blind,
              fields=['review_id', 'source_sentence', 'target_pv', 'output', *REVIEW_FIELDS])
    write_csv(output_dir / 'private-condition-map.csv', mapping,
              fields=['review_id', *KEY_FIELDS, 'evaluation_group'])
    text = ['# Positive/negative trial', '',
            'A small purposive diagnostic trial. Failure cases and controls are reported separately. '
            'Repeated negatives change both placement and exposure count. No statistical quality claim follows from this sample.', '',
            '## Surface locality', '',
            '| Group | Prompt | Condition | Successful / planned | Target-only / checkable | Unchanged | Outside edits | Token-limit hits |',
            '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in profiles:
        text.append(f'| {r["evaluation_group"]} | {r["prompt_variant"]} | {r["negative_condition"]} | '
                    f'{r["successful_nonempty_n"]}/{r["planned_n"]} | {r["target_only_n"]}/{r["checkable_n"]} | '
                    f'{r["unchanged_n"]} | {r["outside_target_edit_n"]} | {r["token_limit_hits_n"]} |')
    text += ['', '## Human review', '',
             'Use `1`, `0`, or `uncertain` for meaning_preserved, target_replaced, and usable. '
             'Assess full sentence meaning; target_replaced requires an actual replacement rather than retention or deletion. '
             'Usable means grammatical and coherent as a standalone paraphrase. Task success requires all three to be 1 '
             'and is separate from the automatic locality check. Blank/uncertain judgments are excluded from the corresponding paired counts. '
             'Keep private-condition-map.csv out of the reviewer copy. Rerun after filling blind-review.csv.', '',
             '| Group | Prompt | Left → right | Meaning reviewed | Meaning improved / regressed | Task reviewed | Task improved / regressed |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for r in paired:
        text.append(f'| {r["evaluation_group"]} | {r["prompt_variant"]} | {r["left"]} → {r["right"]} | '
                    f'{r["meaning_reviewed_pairs_n"]} | {r["meaning_improved_n"]}/{r["meaning_regressed_n"]} | '
                    f'{r["task_success_reviewed_pairs_n"]} | {r["task_success_improved_n"]}/{r["task_success_regressed_n"]} |')
    text += ['', 'Improvements count left-failure/right-success; regressions count left-success/right-failure. '
             'Read baseline comparisons on known failures as corrections and on controls as possible regressions. '
             'Local deletions can pass the surface check; unchanged outputs are not successful replacements. '
             'Review all conditions without assuming the historical control labels hold for regenerated outputs.', '']
    (output_dir / 'report.md').write_text('\n'.join(text), encoding='utf-8')
    provenance = {'generation_sha256': sha((run_dir / 'generations.jsonl').read_bytes()),
                  'run_manifest_sha256': sha((run_dir / 'run-manifest.json').read_bytes()),
                  'report_script_sha256': sha(Path(__file__).read_bytes()),
                  'locality_script_sha256': sha(Path(LOCALITY.__file__).read_bytes()),
                  'blind_review_sha256': sha((output_dir / 'blind-review.csv').read_bytes()),
                  'planned_n': len(expected), 'present_n': len(latest), 'reviewable_n': len(blind)}
    (output_dir / 'analysis-manifest.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Reported {len(latest)}/{len(expected)} configurations in {output_dir}')
    return results, profiles, paired


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    report(args.run_dir, args.output_dir)
