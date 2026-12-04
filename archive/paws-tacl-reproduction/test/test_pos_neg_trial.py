from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.util
import io
import itertools
import json
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


PREP = module('pos_neg_prep', '5-paraphrase/prepare-pos-neg-trial.py')
REPORT = module('pos_neg_report', '6-paraphrase-analysis/pos-neg-report.py')


def namespace():
    notebook = json.loads((ROOT / '5-paraphrase/paraphrase-pos-neg-prompt.ipynb').read_text())
    sources = [''.join(cell['source']) for cell in notebook['cells']]
    ns = dict(Path=Path, DATA_PATH=ROOT / 'output/paws-final-repaired.jsonl',
              TARGET_SPECIFIED_DEMOS_PATH=ROOT / 'data/target-specified-final-demos.csv',
              NEGATIVES_PATH=ROOT / 'data/pos-neg-trial/negative-examples.csv',
              TRIAL_PLAN_PATH=ROOT / 'data/pos-neg-trial/trial-plan.json')
    with contextlib.redirect_stdout(io.StringIO()):
        for index in (2, 3, 4):
            exec(sources[index], ns)
        exec(sources[5].split('\nif DRY_RUN:')[0], ns)
    return ns, sources


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages, ensure_ascii=False)

    def __call__(self, text, **kwargs):
        return {'input_ids': list(range(len(text.split())))}


def test_real_preparation_reproducible_and_annotations_preserved(tmp_path):
    expected = json.loads((ROOT / 'data/pos-neg-trial/trial-plan.json').read_text())
    actual = PREP.prepare(output=tmp_path)
    assert actual == expected
    assert len(actual['evaluations']) == 12
    rows = PREP.read_csv(tmp_path / 'negative-examples.csv')
    assert [r['error_category'] for r in rows] == ['context_edit'] * 2 + ['meaning_error'] * 2
    for row in rows:
        assert row['curation_status'] == 'proposed'
        provenance = json.loads(row['provenance'])
        assert PREP.digest(ROOT / provenance['path']) == provenance['sha256']
        if 'line' in provenance:
            saved = PREP.read_jsonl(ROOT / provenance['path'])[provenance['line'] - 1]
            assert row['rejected_paraphrase'] == saved['normalized_completion']
        else:
            assert json.loads(row['original_human_judgment'])['meaning_preserved'] == '0'
    review_path = tmp_path / 'negative-example-review.csv'
    review = PREP.read_csv(review_path)
    review[0].update(reviewer='test reviewer', review_decision='accept', review_notes='keep this note')
    PREP.write_csv(review_path, review)
    PREP.prepare(output=tmp_path)
    assert PREP.read_csv(review_path)[0]['review_notes'] == 'keep this note'


def test_notebook_compiles_and_templates_match_original():
    ns, sources = namespace()
    for i, source in enumerate(sources):
        if i in (0, 6):
            continue
        compile(source, f'cell-{i}', 'exec')
    original = json.loads((ROOT / '5-paraphrase/paraphrase-multi-prompt.ipynb').read_text())
    original_ns = {}
    source = ''.join(original['cells'][2]['source'])
    start = source.index('TASK_TEMPLATES =')
    exec(source[start:source.index('\ndef validate_prompt_templates', start)], original_ns)
    assert ns['TASK_TEMPLATES']['target_specified'] == original_ns['TASK_TEMPLATES']['target_specified']
    assert ns['DRY_RUN'] is True


def test_all_prompts_are_matched_and_negatives_only_in_user_turns():
    ns, _ = namespace()
    keys = set()
    negative_ids = {r['record_id'] for r in ns['negative_examples']}
    assert not negative_ids & set(ns['trial_plan']['excluded_pilot_ids'])
    for item in ns['evaluation_rows']():
        selected = ns['demos'](item)
        assert len(selected) == 5
        assert all(d['record_id'] != item['record_id'] and d['target_pv_lemma'] != item['target_pv_lemma'] for d in selected)
        for variant, condition in itertools.product(ns['PROMPT_VARIANTS'], ns['NEGATIVE_CONDITIONS']):
            messages = ns['prompt_messages'](item, selected, variant, condition)
            assert [m['role'] for m in messages] == ['user', 'assistant'] * 5 + ['user']
            assert [m['content'] for m in messages if m['role'] == 'assistant'] == [d['reference_sentence'] for d in selected]
            occurrences = sum(m['content'].count(ns['trial_plan']['negative_block_header']) for m in messages)
            assert occurrences == REPORT.OCCURRENCES[condition]
            baseline = ns['prompt_messages'](item, selected, variant, 'positive_only')
            for i, message in enumerate(messages):
                if message['role'] == 'user':
                    assert message['content'].endswith(baseline[i]['content'])
                    if condition == 'negative_once' and i != 10:
                        assert message == baseline[i]
            row = dict(record_id=item['record_id'], prompt_mode='target_specified', demo_policy='complex_only',
                       shots=5, prompt_variant=variant, negative_condition=condition)
            keys.add(ns['configuration_key'](row))
    assert len(keys) == 72


def test_saved_preview_matches_notebook_messages():
    ns, _ = namespace()
    preview = json.loads((ROOT / 'data/pos-neg-trial/prompt-preview.json').read_text())
    assert len(preview['layouts']) == 6
    for layout in preview['layouts']:
        item = ns['final_by_id'][layout['record_id']]
        assert layout['messages'] == ns['prompt_messages'](
            item, ns['demos'](item), layout['prompt_variant'], layout['negative_condition'])


def test_preview_and_direct_generate_do_not_load_model_or_create_run():
    ns, _ = namespace()
    def forbidden(*args, **kwargs):
        raise AssertionError('Model loading or output mutation attempted')
    ns.update(load_generator=forbidden, start_run=forbidden, load_tokenizer=lambda: Tokenizer(), DRY_RUN_MAX=1)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        ns['generate']()
    assert output.getvalue().count('===') == 12  # six headers, opening and closing markers
    assert 'Input tokens:' in output.getvalue()
    assert 'negative_every_turn' in output.getvalue()


def test_frozen_plan_detects_input_changes(tmp_path):
    ns, sources = namespace()
    modified = tmp_path / 'negative-examples.csv'
    modified.write_bytes(ns['NEGATIVES_PATH'].read_bytes() + b'\n')
    ns['NEGATIVES_PATH'] = modified
    with pytest.raises(ValueError, match='differs from frozen'):
        exec(sources[3], ns)


def test_mock_generation_round_trip_records_all_conditions(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    import importlib.metadata
    ns, _ = namespace()

    class Encoded(dict):
        def to(self, device):
            return self

    class FakeTokenizer(Tokenizer):
        eos_token_id = 0

        def __call__(self, text, **kwargs):
            return Encoded(input_ids=torch.ones((1, 10), dtype=torch.long))

        def decode(self, tokens, **kwargs):
            return 'A synthetic test answer.'

    class FakeModel:
        device = 'cpu'
        config = types.SimpleNamespace(_commit_hash=ns['MODEL_REVISION'], max_position_embeddings=32768)

        def generate(self, input_ids, **kwargs):
            return torch.cat([input_ids, torch.ones((1, 96), dtype=torch.long)], dim=1)

    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda _: 'mock CPU test')
    monkeypatch.setattr(importlib.metadata, 'version', lambda _: 'test-version')
    ns.update(OUTPUT_ROOT=tmp_path, DRY_RUN=False,
              load_generator=lambda: (FakeTokenizer(), FakeModel()))
    with contextlib.redirect_stdout(io.StringIO()):
        output = ns['generate']()
        results, _, _ = REPORT.report(output.parent)
    records = PREP.read_jsonl(output)
    assert len(records) == len({ns['configuration_key'](r) for r in records}) == 72
    assert len(ns['completed']()) == 72
    assert len(results) == 72
    assert all(r['input_token_count'] == 10 and r['output_token_count'] == 96
               and r['reached_token_limit'] is True for r in records)
    assert {r['negative_block_occurrences'] for r in records} == {0, 1, 6}


def fixture_run(path):
    entries = []
    for rid, group in [('failure', 'known_failure'), ('control', 'control')]:
        entries.append(dict(record_id=rid, evaluation_group=group, source_sentence='They gave up yesterday.',
                            target_pv='gave up', target_pv_lemma='give up'))
    manifest = dict(experiment='pos-neg-trial', selected_record_ids=['failure', 'control'],
        prompt_modes=['target_specified'], demo_policies=['complex_only'], shots=[5], prompt_variants=['prompt_1'],
        negative_conditions=list(REPORT.OCCURRENCES), seed=42,
        trial_plan=dict(evaluations=entries, negative_example_ids=['n1', 'n2', 'n3', 'n4']),
        demonstrations_by_record={r['record_id']: ['d1', 'd2', 'd3', 'd4', 'd5'] for r in entries})
    path.mkdir(exist_ok=True)
    (path / 'run-manifest.json').write_text(json.dumps(manifest))
    rows = []
    outputs = ['They gave up yesterday.', 'They quit yesterday.', 'They continued yesterday.']
    for entry in entries:
        for condition, output in zip(REPORT.OCCURRENCES, outputs):
            rows.append({**entry, 'prompt_mode': 'target_specified', 'demo_policy': 'complex_only', 'shots': 5,
                'prompt_variant': 'prompt_1', 'negative_condition': condition, 'status': 'ok',
                'normalized_completion': output, 'raw_completion': output,
                'demonstration_ids': manifest['demonstrations_by_record'][entry['record_id']],
                'negative_example_ids': [] if condition == 'positive_only' else ['n1', 'n2', 'n3', 'n4'],
                'negative_block_occurrences': REPORT.OCCURRENCES[condition],
                'run_manifest_sha256': REPORT.sha(REPORT.canonical(manifest).encode()),
                'input_token_count': 100, 'output_token_count': 8, 'reached_token_limit': condition == 'negative_every_turn'})
    write_generations(path, rows)
    return rows


def write_generations(path, rows):
    (path / 'generations.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


def test_report_keeps_conditions_separate_and_preserves_blind_annotations(tmp_path):
    rows = fixture_run(tmp_path)
    results, profiles, paired = REPORT.report(tmp_path)
    assert len(results) == len(profiles) == len(paired) == 6
    assert all(p['meaning_reviewed_pairs_n'] == 0 for p in paired)
    assert sum(p['token_limit_hits_n'] for p in profiles) == 2
    # A meaning-changing replacement passes locality; semantic judgments stay separate.
    assert [r['target_only_edit_result'] for r in results[:3]] == ['unchanged', 'target_only', 'target_only']
    analysis = tmp_path / 'analysis/pos-neg'
    blind = REPORT.read_csv(analysis / 'blind-review.csv')
    assert len(blind) == 6
    assert set(blind[0]) == {'review_id', 'source_sentence', 'target_pv', 'output', *REPORT.REVIEW_FIELDS}
    mapping = {r['review_id']: r for r in REPORT.read_csv(analysis / 'private-condition-map.csv')}
    for row in blind:
        condition = mapping[row['review_id']]['negative_condition']
        row.update(meaning_preserved='0' if condition == 'negative_every_turn' else '1',
                   target_replaced='1' if condition == 'negative_once' else '0', usable='1', notes='retained annotation')
    REPORT.write_csv(analysis / 'blind-review.csv', blind)
    _, _, paired = REPORT.report(tmp_path)
    once = next(r for r in paired if r['evaluation_group'] == 'known_failure' and r['left'] == 'positive_only' and r['right'] == 'negative_once')
    assert once['task_success_improved_n'] == 1
    repeated = next(r for r in paired if r['evaluation_group'] == 'control' and r['left'] == 'positive_only' and r['right'] == 'negative_every_turn')
    assert repeated['meaning_regressed_n'] == 1
    assert all(r['notes'] == 'retained annotation' for r in REPORT.read_csv(analysis / 'blind-review.csv'))
    rows[0]['normalized_completion'] = 'A changed answer.'
    write_generations(tmp_path, rows)
    with pytest.raises(ValueError, match='annotated output changed'):
        REPORT.report(tmp_path)


def test_report_missing_failed_empty_and_latest_success(tmp_path):
    rows = fixture_run(tmp_path)
    rows.pop()
    rows[1].update(status='generation_error', normalized_completion=None)
    rows[2]['normalized_completion'] = ' '
    failure_after_success = {**rows[0], 'status': 'generation_error', 'normalized_completion': None}
    write_generations(tmp_path, rows + [failure_after_success])
    results, profiles, _ = REPORT.report(tmp_path)
    assert results[0]['status'] == 'ok'
    assert sum(p['missing_n'] for p in profiles) == 1
    assert sum(p['failed_or_empty_n'] for p in profiles) == 2
    assert len(REPORT.read_csv(tmp_path / 'analysis/pos-neg/blind-review.csv')) == 3


@pytest.mark.parametrize('field,value', [('demonstration_ids', ['different']), ('negative_example_ids', ['wrong']),
                                       ('run_manifest_sha256', 'wrong'), ('negative_block_occurrences', 42)])
def test_report_rejects_unmatched_provenance(tmp_path, field, value):
    rows = fixture_run(tmp_path)
    rows[0][field] = value
    write_generations(tmp_path, rows)
    with pytest.raises(ValueError):
        REPORT.report(tmp_path)
