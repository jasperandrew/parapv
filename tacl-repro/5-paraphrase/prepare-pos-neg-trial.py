#!/usr/bin/env python3
"""Freeze the small pos/neg trial from local artifacts; no model or API calls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = 'output/multi-prompt-pilot-s42-n50-20261113T041951431936Z'
FAILURES = ('79473', '505297', '384356', '434116', '524051', '192045')
CONTROLS = ('5050', '571588', '91324', '584252', '336474', '511172')
CONDITIONS = ['positive_only', 'negative_once', 'negative_every_turn']
BLOCK_HEADER = 'Examples of unacceptable paraphrases for this target-only task:'
PREFIX = 'unlabeled_final:train:'
# New curation is explicitly provisional; these are not new human annotations.
CANDIDATES = [
    ('592032', 'context_edit', 'saved_generation',
     'The replacement of “breaks up” is acceptable, but “starts” also changes to “begins”. Preserve text outside the target span.'),
    ('380330', 'context_edit', 'saved_generation',
     'The fire-specific meaning is preserved, but “moved” also changes to “relocated”, with additional wording changes outside the target span.'),
    ('17652', 'meaning_error', 'reviewed_pair',
     '“Put together” means formed the band here. “Met” changes that action to encountering the band.'),
    ('29122', 'meaning_error', 'reviewed_pair',
     'The source says Marcus is escorted out. Removing “out” loses the direction of the action.'),
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_csv(path, records):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def write_layout_preview(output, plan, negatives, positives):
    """Exact message layouts, without claiming tokenizer or chat-template validation."""
    block = [plan['negative_block_header']]
    for row in negatives:
        block.append('\n'.join((f'Source: {row["source_sentence"]}', f'Phrasal verb: {row["target_pv"]}',
                                f'Unacceptable paraphrase: {row["rejected_paraphrase"]}', f'Reason: {row["explanation"]}')))
    block = '\n\n'.join(block)
    item = plan['evaluations'][0]
    by_id = {r['record_id']: r for r in positives}
    layouts = []
    for variant in plan['prompt_variants']:
        template = plan['task_templates']['target_specified'][variant].strip()
        for condition in plan['negative_conditions']:
            messages = []
            for record_id in item['demonstration_ids']:
                demo = by_id[record_id]
                content = template.format(source_sentence=demo['source_sentence'], target_pv=demo['target_pv'])
                if condition == 'negative_every_turn':
                    content = block + '\n\n' + content
                messages.extend([{'role': 'user', 'content': content},
                                 {'role': 'assistant', 'content': demo['reference_sentence']}])
            content = template.format(source_sentence=item['source_sentence'], target_pv=item['target_pv'])
            if condition != 'positive_only':
                content = block + '\n\n' + content
            messages.append({'role': 'user', 'content': content})
            layouts.append({'record_id': item['record_id'], 'prompt_variant': variant,
                            'negative_condition': condition, 'messages': messages})
    (output / 'prompt-preview.json').write_text(json.dumps({
        'note': 'Exact message layouts before applying the model chat template; no tokenizer-based token counts.',
        'layouts': layouts}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def prepare(root=ROOT, output=None):
    root = Path(root)
    output = Path(output) if output else root / 'data/pos-neg-trial'
    corpus_path = root / 'output/paws-final-repaired.jsonl'
    specified_path = root / 'data/target-specified-final-demos.csv'
    unspecified_path = root / 'data/target-unspecified-final-demos.csv'
    generation_path = root / 'output/generations(1).jsonl'
    review_path = root / 'data/target-specified-demo-candidate-review.csv'
    pilot_path = root / PILOT / 'run-manifest.json'
    corpus = {r['parent_record_id']: r for r in read_jsonl(corpus_path)}
    positives = read_csv(specified_path)
    lemma_by_surface = {r['target_pv'].casefold(): r['target_pv_lemma'] for r in corpus.values()}
    for row in positives:
        row['target_pv_lemma'] = (corpus[row['record_id']]['target_pv_lemma'] if row['record_id'] in corpus
                                  else lemma_by_surface[row['target_pv'].casefold()])
    pilot = json.loads(pilot_path.read_text())
    pilot_ids = set(pilot['selected_record_ids'])
    all_positive_ids = {r['record_id'] for r in positives + read_csv(unspecified_path)}
    generations = read_jsonl(generation_path)
    reviewed = {r['record_id']: r for r in read_csv(review_path)}
    selected_ids = [PREFIX + suffix for suffix in FAILURES + CONTROLS]
    if not set(selected_ids) <= pilot_ids:
        raise ValueError('Trial evaluation must be a subset of the historical pilot')
    negatives = []
    for suffix, category, origin, explanation in CANDIDATES:
        record_id = PREFIX + suffix
        if record_id in pilot_ids | all_positive_ids:
            raise ValueError(f'Negative source overlaps pilot/positive demonstrations: {record_id}')
        if origin == 'saved_generation':
            matches = [(i, r) for i, r in enumerate(generations, 1)
                       if r['record_id'] == record_id and r['prompt_mode'] == 'target_specified'
                       and r['demo_policy'] == 'complex_only' and r['shots'] == 5 and r['status'] == 'ok']
            if len(matches) != 1:
                raise ValueError(f'Expected one saved generation for {record_id}, found {len(matches)}')
            line_number, row = matches[0]
            rejected = row['normalized_completion']
            provenance = {'path': str(generation_path.relative_to(root)), 'line': line_number,
                          'sha256': digest(generation_path),
                          **{k: row[k] for k in ('prompt_mode', 'demo_policy', 'shots', 'prompt_hash', 'run_manifest_sha256')}}
            human_judgment = {}
        else:
            row = reviewed[record_id]
            if row['meaning_preserved'] != '0' or row['notes'].strip():
                raise ValueError(f'Expected an unambiguous reviewed rejection for {record_id}')
            rejected = row['reference_sentence']
            provenance = {'path': str(review_path.relative_to(root)), 'record_id': record_id,
                          'sha256': digest(review_path)}
            human_judgment = {k: row[k] for k in ('meaning_preserved', 'reviewer', 'notes')}
        if row['source_sentence'] != corpus[record_id]['source_sentence']:
            raise ValueError(f'Source text changed for {record_id}')
        negatives.append(dict(example_id=f'negative_{len(negatives) + 1}', record_id=record_id,
                              source_sentence=row['source_sentence'], target_pv=row['target_pv'],
                              target_pv_lemma=corpus[record_id]['target_pv_lemma'],
                              rejected_paraphrase=rejected, error_category=category, explanation=explanation,
                              curation_status='proposed', curator='assistant',
                              original_human_judgment=json.dumps(human_judgment, ensure_ascii=False, sort_keys=True),
                              provenance=json.dumps(provenance, ensure_ascii=False, sort_keys=True)))
    negative_lemmas = {r['target_pv_lemma'].casefold() for r in negatives}
    evaluations = []
    for record_id in selected_ids:
        item = corpus[record_id]
        if item['target_pv_lemma'].casefold() in negative_lemmas or record_id in all_positive_ids:
            raise ValueError(f'Evaluation overlaps demonstrations: {record_id}')
        eligible = [r for r in positives if r['record_id'] != record_id
                    and r['target_pv_lemma'] != item['target_pv_lemma']]
        seed = int(hashlib.sha256(f'42|{record_id}|complex_only|target_specified|5'.encode()).hexdigest()[:16], 16)
        demos = random.Random(seed).sample(eligible, 5)
        evaluations.append({'record_id': record_id,
                            'evaluation_group': 'known_failure' if record_id in {PREFIX + s for s in FAILURES} else 'control',
                            **{k: item[k] for k in ('source_sentence', 'target_pv', 'target_pv_lemma')},
                            'demonstration_ids': [r['record_id'] for r in demos]})
    output.mkdir(parents=True, exist_ok=True)
    review = [{**r, 'reviewer': '', 'review_decision': '', 'review_notes': ''} for r in negatives]
    # Do not destroy any annotations on a repeated preparation.
    review_path_out = output / 'negative-example-review.csv'
    if review_path_out.exists():
        old = read_csv(review_path_out)
        for new, previous in zip(review, old):
            if {k: previous[k] for k in negatives[0]} != {k: new[k] for k in negatives[0]}:
                raise ValueError('Existing review has different examples; use a new output directory')
        if len(old) != len(review):
            raise ValueError('Existing review has different coverage')
    else:
        write_csv(review_path_out, review)
    write_csv(output / 'negative-examples.csv', negatives)
    paths = [corpus_path, specified_path, unspecified_path, generation_path, root / 'data/target-specified-demo-candidate-review.csv', pilot_path]
    plan = {'schema_version': 1, 'seed': 42, 'shots': [5], 'prompt_modes': ['target_specified'],
            'demo_policies': ['complex_only'], 'prompt_variants': ['prompt_1', 'prompt_2'],
            'negative_conditions': CONDITIONS, 'negative_example_ids': [r['example_id'] for r in negatives],
            'negative_examples_sha256': digest(output / 'negative-examples.csv'),
            'negative_block_header': BLOCK_HEADER, 'negative_curation_status': 'proposed; new labels are not human annotations',
            'evaluations': evaluations, 'excluded_pilot_ids': sorted(pilot_ids),
            'input_hashes': {str(p.relative_to(root)): digest(p) for p in paths},
            'preparation_script_sha256': digest(__file__),
            'model_id': pilot['model_id'], 'model_revision': pilot['model_revision_resolved'],
            'task_templates': {'target_specified': pilot['task_templates']['target_specified']},
            'generation': pilot['generation'],
            'note': 'Purposive diagnostic sample; review new curation before interpreting results. Repetition changes exposure and placement.'}
    (output / 'trial-plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_layout_preview(output, plan, negatives, positives)
    print(f'Prepared {len(negatives)} negatives, {len(evaluations)} items, 72 planned outputs in {output}')
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    prepare(output=args.output_dir)
