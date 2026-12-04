from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('multi_prompt_report', ROOT / '6-paraphrase-analysis/multi-prompt-report.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def pilot_namespace(tmp_path):
    nb = json.loads((ROOT / '5-paraphrase/paraphrase-multi-prompt.ipynb').read_text())
    ns = dict(Path=Path, json=json, csv=csv, hashlib=hashlib, random=random)
    sources = [''.join(c['source']) for c in nb['cells']]
    config = next(s for s in sources if 'TASK_TEMPLATES = ' in s)
    # Run offline configuration and planning without importing GPU/Colab packages.
    config = config[config.index('# Configuration.'):]
    ns.update(DATA_PATH=ROOT / 'output/paws-final-repaired.jsonl',
              TARGET_UNSPECIFIED_DEMOS_PATH=ROOT / 'data/target-unspecified-final-demos.csv',
              TARGET_SPECIFIED_DEMOS_PATH=ROOT / 'data/target-specified-final-demos.csv',
              OUTPUT_DIR=tmp_path)
    exec(config, ns)
    ns.update(RESULTS_PATH=tmp_path / 'generations.jsonl', MANIFEST_PATH=tmp_path / 'run-manifest.json')
    exec(next(s for s in sources if s.startswith('pv_data = ')), ns)
    source = next(s for s in sources if 'def evaluation_rows():' in s)
    exec(source[source.index('def evaluation_rows():'):], ns)
    return ns


def test_real_pilot_selection_and_matched_demonstrations(tmp_path):
    ns = pilot_namespace(tmp_path)
    # Supply test-only templates; the notebook's user-editable slots stay blank.
    for mode in ns['PROMPT_MODES']:
        for variant in ns['PROMPT_VARIANTS']:
            ns['TASK_TEMPLATES'][mode][variant] = variant + ' {target_pv} {source_sentence}'
    ns['validate_prompt_templates']()
    items = ns['evaluation_rows']()
    assert len(items) == 50
    assert ns['evaluation_rows']() == items
    all_demos = [r for pool in ns['complex_pools'].values() for r in pool]
    for mode, csv_name in [('target_unspecified', 'target-unspecified-final-demos.csv'),
                           ('target_specified', 'target-specified-final-demos.csv')]:
        with (ROOT / 'data' / csv_name).open() as handle:
            reviewed = {r['record_id']: r for r in csv.DictReader(handle)}
        assert len(ns['complex_pools'][mode]) == len(reviewed)
        for demo in ns['complex_pools'][mode]:
            assert demo['source_sentence'] == reviewed[demo['record_id']]['source_sentence']
            assert demo['reference_sentence'] == reviewed[demo['record_id']]['reference_sentence']
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages
    for item in items:
        assert item['reference_sentence'] == item['selected_reference_sentence']
        for mode in ns['PROMPT_MODES']:
            selected = ns['demos'](item, ns['complex_pools'][mode], 5, 'complex_only', mode)
            assert len(selected) == 5
            assert all(r['target_pv_lemma'] != item['target_pv_lemma'] for r in selected)
            prompts = [ns['prompt'](Tokenizer(), item, selected, mode, v) for v in ns['PROMPT_VARIANTS']]
            assert all([t['content'] for t in p if t['role'] == 'assistant'] ==
                       [r['reference_sentence'] for r in selected] for p in prompts)
            assert len({p[-1]['content'] for p in prompts}) == 3
            assert all(item['reference_sentence'] not in p[-1]['content'] for p in prompts)


def row(variant, text, status='ok', record_id='a'):
    return dict(record_id=record_id, prompt_mode='target_specified', demo_policy='complex_only', shots=0,
                prompt_variant=variant, normalized_completion=text, status=status,
                source_sentence='They gave up.', reference_sentence='They quit.', target_pv='give up')


def test_complete_blocks_and_retry_deduplication():
    rows = [row('a', None, 'generation_error'), row('a', 'They quit.'),
            row('a', None, 'generation_error'), row('b', 'They  quit.'), row('c', 'They stopped.'),
            row('a', 'They quit.', record_id='b')]
    keys = [(i, 'target_specified', 'complex_only', 0) for i in ('a', 'b', 'c')]
    summary, pairs, review = report.compare(rows, ('a', 'b', 'c'), keys)
    assert summary[0]['planned_items_n'] == 3
    assert summary[0]['complete_items_n'] == 1
    assert summary[0]['mean_distinct_outputs'] == 2
    assert pairs[0]['paired_items_n'] == 1
    assert pairs[0]['different_output_ratio'] == 0
    assert review[0]['a'] == 'They quit.'
    assert review[2]['a_status'] == 'missing'


def test_empty_completions_do_not_count_as_diversity():
    summary, _, _ = report.compare([row('a', ' '), row('b', 'They quit.')], ('a', 'b'))
    assert summary[0]['complete_items_n'] == 0
    assert summary[0]['mean_distinct_outputs'] is None


def test_notebook_code_compiles():
    nb = json.loads((ROOT / '5-paraphrase/paraphrase-multi-prompt.ipynb').read_text())
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code' and not ''.join(cell['source']).startswith('%'):
            compile(''.join(cell['source']), f'cell-{i}', 'exec')


def test_resume_uses_original_behavior_with_variant_key(tmp_path):
    ns = pilot_namespace(tmp_path)
    a, b = row('prompt_1', 'They quit.'), row('prompt_2', None, 'generation_error')
    ns['RESULTS_PATH'].write_text('\n'.join(json.dumps(r) for r in (a, b)))
    assert ns['completed']() == {('a', 'target_specified', 'complex_only', 0, 'prompt_1'),
                                 ('a', 'target_specified', 'complex_only', 0, 'prompt_2')}


def test_report_rejects_unmatched_demonstrations():
    a, b = row('a', 'They quit.'), row('b', 'They stopped.')
    a['demonstration_ids'], b['demonstration_ids'] = ['demo1'], ['demo2']
    with pytest.raises(ValueError, match='demonstration_ids'):
        report.compare([a, b], ('a', 'b'))


def test_blank_and_incomplete_templates_fail_before_generation(tmp_path):
    ns = pilot_namespace(tmp_path)
    for prompts in ns['TASK_TEMPLATES'].values():
        for variant in prompts:
            prompts[variant] = ''
    with pytest.raises(ValueError, match='Fill in'):
        ns['validate_prompt_templates']()
    for mode in ns['PROMPT_MODES']:
        for variant in ns['PROMPT_VARIANTS']:
            ns['TASK_TEMPLATES'][mode][variant] = 'Sentence: {source_sentence}'
    with pytest.raises(ValueError, match='must include.*target_pv'):
        ns['validate_prompt_templates']()
    for variant in ns['PROMPT_VARIANTS']:
        ns['TASK_TEMPLATES']['target_specified'][variant] += '\nTarget: {target_pv}'
    ns['validate_prompt_templates']()
    ns['TASK_TEMPLATES']['target_unspecified']['prompt_1'] += ' {reference_sentence}'
    with pytest.raises(ValueError, match='Invalid placeholder'):
        ns['validate_prompt_templates']()


def test_pairwise_distances_profiles_and_agreement_patterns():
    rows = [row('a', 'They quit.'), row('b', 'They quit!'), row('c', 'They stopped.')]
    _, _, review = report.compare(rows, ('a', 'b', 'c'))
    pairs, profiles, patterns, item_pairs = report.detailed_comparison(review, ('a', 'b', 'c'))
    pair = pairs[0]
    assert pair['paired_items_n'] == 1 and pair['different_strings_n'] == 1
    assert pair['mean_token_sequence_distance'] == .5
    assert pair['median_token_sequence_distance'] == .5
    assert pair['different_after_case_and_punctuation_normalization_n'] == 0
    assert pair['mean_case_and_punctuation_normalized_distance'] == 0
    assert patterns[0]['agreement_pattern'] == 'all_different'
    assert profiles[0]['mean_word_count'] == 2
    assert len(item_pairs) == 3


@pytest.mark.parametrize('source,target,output,expected', [
    ('They gave up yesterday.', 'gave up', 'They quit yesterday.', 'target_only'),
    ('They  gave up yesterday.', 'gave up', 'They gave up yesterday.', 'unchanged'),
    ('They gave up yesterday.', 'gave up', 'They quit yesterday!', 'outside_target_edit'),
    ('They gave up.', 'gave up', 'They .', 'target_only'),
    ('Gave up', 'Gave up', 'Quit', 'target_only'),
    ('They gave up yesterday.', 'give up', 'They quit yesterday.', 'uncheckable_target'),
    ('They gave up and gave up.', 'gave up', 'They quit.', 'uncheckable_target'),
    ('They gave up.', '', 'They quit.', 'uncheckable_target'),
    ('They gave it up.', 'gave up', 'They quit.', 'uncheckable_target'),
])
def test_target_only_edit_classifications(source, target, output, expected):
    assert report.target_only_edit(source, target, output) == expected


def test_target_only_coverage_and_per_record_results():
    records = []
    for record_id, text, status, target in [
        ('local', 'They quit.', 'ok', 'gave up'),
        ('unchanged', 'They gave up.', 'ok', 'gave up'),
        ('outside', 'They quit!', 'ok', 'gave up'),
        ('no-span', 'They quit.', 'ok', 'give up'),
        ('failed', None, 'generation_error', 'gave up'),
        ('empty', ' ', 'ok', 'gave up'),
    ]:
        records.append({**row('a', text, status, record_id), 'target_pv': target})
    _, _, review = report.compare(records, ('a',))
    _, profiles, _, _ = report.detailed_comparison(review, ('a',))
    p = profiles[0]
    assert p['target_only_checkable_n'] == 3
    assert p['target_only_uncheckable_n'] == 1
    assert p['target_only_edits_n'] == p['target_only_unchanged_n'] == p['outside_target_edits_n'] == 1
    assert p['target_only_edit_ratio'] == 1 / 3
    results = {r['record_id']: r['target_only_edit_result']
               for r in report.target_only_results(review, ('a',))}
    assert results == dict(local='target_only', unchanged='unchanged', outside='outside_target_edit',
                          **{'no-span': 'uncheckable_target', 'failed': 'unavailable_output',
                             'empty': 'unavailable_output'})


def test_pairwise_denominators_include_missing_and_failed_coverage():
    rows = [row('a', 'They quit.'), row('b', None, 'generation_error')]
    expected = [('a', 'target_specified', 'complex_only', 0), ('missing', 'target_specified', 'complex_only', 0)]
    _, _, review = report.compare(rows, ('a', 'b', 'c'), expected)
    pairs, profiles, patterns, _ = report.detailed_comparison(review, ('a', 'b', 'c'))
    assert all(p['planned_items_n'] == 2 and p['paired_items_n'] == 0 and p['unpaired_items_n'] == 2 for p in pairs)
    assert all(p['mean_token_sequence_distance'] is None for p in pairs)
    assert profiles[0]['successful_items_n'] == 1 and profiles[0]['missing_items_n'] == 1
    assert profiles[1]['failed_or_empty_items_n'] == 1 and profiles[1]['missing_items_n'] == 1
    assert all(p['agreement_pattern'] == 'incomplete' for p in patterns)


def test_demo_policies_stay_separate_and_profiles_detect_response_labels():
    rows = [row('a', 'They gave up.'), row('b', 'Paraphrase: They quit.'), row('c', 'They quit.')]
    rows += [{**r, 'demo_policy': 'raw', 'normalized_completion': 'They stopped.'} for r in rows]
    _, _, review = report.compare(rows, ('a', 'b', 'c'))
    pairs, profiles, patterns, _ = report.detailed_comparison(review, ('a', 'b', 'c'))
    assert len(pairs) == 6 and len(profiles) == 6
    assert profiles[0]['exact_input_copies_n'] == 1
    assert profiles[1]['extra_response_labels_n'] == 1
    assert [p['agreement_pattern'] for p in patterns] == ['all_different', 'all_same']


def test_report_cli_is_repeatable_preserves_annotations_and_keeps_all_run_items(tmp_path):
    import subprocess
    import sys

    manifest = {'selected_record_ids': ['a', 'b'], 'prompt_modes': ['target_specified'],
                'demo_policies': ['complex_only'], 'shots': [0], 'prompt_variants': ['a', 'b', 'c']}
    manifest_path = tmp_path / 'run-manifest.json'
    manifest_path.write_text(json.dumps(manifest))
    digest = hashlib.sha256(json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    records = [row('a', 'They quit.'), row('b', 'They quit!'), row('c', 'They stopped.')]
    records += [{**r, 'record_id': 'b'} for r in records]
    for r in records:
        r['run_manifest_sha256'] = digest
    (tmp_path / 'generations.jsonl').write_text('\n'.join(json.dumps(r) for r in records))
    command = [sys.executable, str(ROOT / '6-paraphrase-analysis/multi-prompt-report.py'), str(tmp_path)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    output = tmp_path / 'analysis'
    with (output / 'prompt-profiles.csv').open() as handle:
        assert all(r['planned_items_n'] == '2' for r in csv.DictReader(handle))
    provenance = json.loads((output / 'analysis-manifest.json').read_text())
    assert provenance['selected_instance_ids'] == ['a', 'b']
    assert not any('exclu' in key for key in provenance)
    assert provenance['results_sha256'] == hashlib.sha256((tmp_path / 'generations.jsonl').read_bytes()).hexdigest()
    side_by_side = output / 'prompt-side-by-side-review.csv'
    with side_by_side.open(newline='') as handle:
        aligned = list(csv.DictReader(handle))
    aligned[0]['meaning_fluency_and_target_notes'] = 'Keep my annotation'
    with side_by_side.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aligned[0]))
        writer.writeheader()
        writer.writerows(aligned)
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    subprocess.run(command, check=True, capture_output=True, text=True)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    assert 'Keep my annotation' in side_by_side.read_text()
    assert '| a vs b | 2/2 |' in (output / 'prompt-variation.md').read_text()
