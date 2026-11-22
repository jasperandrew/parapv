"""Experiment integrity, paired demonstrations, and resumability without paid calls."""
import copy
import csv
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from parapv.tests.test_parapv import use_legacy_judgment_questions
from unittest.mock import Mock, patch

from parapv import pilot, prompts
from parapv.io import digest, events, file_hash, lock, read_json, write_jsonl
from parapv.prepare import load_prepared, prepare
from parapv.progress import ProgressLogger
from parapv.tests.test_parapv import FakeJudge, judgment, reference, source


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        use_legacy_judgment_questions(self, self.root / 'legacy-judgment-prompts')
        self.work = self.root / 'work'
        self.demos = [source(f'd:train:{i}', f'Example {i} took part.', 'took part', f'lemma {i}')
                      for i in range(6)]
        # The first evaluation lemma overlaps one demo and must exclude it.
        self.eval = [source(f'e:train:{i}', f'Person {i} took part with {{braces}}.', 'took part', 'lemma 0')
                     for i in range(2)]
        self.pools = {}
        pools, refs = {}, {}
        for dataset, rows in [('paws', self.demos + self.eval[:1]), ('magpie', self.eval[1:])]:
            path = self.root / f'{dataset}.jsonl'
            rp = self.root / f'{dataset}-refs.jsonl'
            write_jsonl(path, rows)
            write_jsonl(rp, [reference(row) for row in rows])
            pools[dataset], refs[dataset] = path, rp
        prepare(self.work, pools=pools, references=refs, verify_counts=False)
        for mode in prompts.MODES:
            path = self.root / f'{mode}-demos.csv'
            with path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['record_id', 'source_sentence', 'target_pv',
                                                      'reference_sentence', 'meaning_preserved'])
                writer.writeheader()
                writer.writerows({k: v for k, v in {**row, 'reference_sentence': f'Demo paraphrase {i}.',
                                                   'meaning_preserved': '1'}.items() if k in writer.fieldnames}
                                 for i, row in enumerate(self.demos))
            self.pools[mode] = path
        self.generator = Mock(return_value=('A paraphrase.', 'response', {'input_tokens': 100, 'output_tokens': 20}))
        self.judge = FakeJudge()

    def execute(self, **kwargs):
        return pilot.execute_pilot(self.work, limit=2, demo_paths=self.pools,
                                   generator=self.generator, judge_factory=lambda config: self.judge, **kwargs)

    def test_preview_grid_balanced_holdout_nested_style_matched_examples(self):
        before = sorted(str(p) for p in self.work.rglob('*'))
        result = self.execute()
        self.assertTrue(result['preview'])
        self.assertEqual(result['network_calls'], 0)
        self.assertEqual(result['cell_count'], 12)
        self.assertEqual(result['selected_count'], 24)
        self.assertEqual(result['by_dataset'], {'magpie': 1, 'paws': 1})
        self.assertEqual(before, sorted(str(p) for p in self.work.rglob('*')))
        self.generator.assert_not_called()
        samples = {s['cell_id']: s for s in result['sample_inputs']}
        for mode in prompts.MODES:
            zero = samples[f'{mode}-normal-0shot']
            one = samples[f'{mode}-normal-1shot']
            five = samples[f'{mode}-normal-5shot']
            natural = samples[f'{mode}-naturalistic-5shot']
            self.assertEqual(len(zero['messages']), 1)
            self.assertEqual(len(one['messages']), 3)
            self.assertEqual(len(five['messages']), 11)
            self.assertEqual(one['demonstration_ids'], five['demonstration_ids'][:1])
            self.assertEqual(five['demonstration_ids'], natural['demonstration_ids'])
            self.assertNotIn('d:train:0', five['demonstration_ids'])
            self.assertEqual([m['role'] for m in five['messages']], ['user', 'assistant'] * 5 + ['user'])
            self.assertIn('{braces}', five['messages'][-1]['content'])
            self.assertNotIn('Demo paraphrase', five['messages'][-1]['content'])
        demo_ids = {row['source_id'] for pool in result['configuration']['demo_pools'].values() for row in pool}
        self.assertFalse(set(result['configuration']['source_ids']) & demo_ids)

    def test_fresh_all_cells_even_for_imports_and_quality_failures_no_retries(self):
        self.judge.judgments = [judgment(False)] * 24
        output = io.StringIO()
        logger = ProgressLogger(self.execute(), stream=output)
        result = self.execute(run=True, on_progress=logger)
        self.assertEqual(result['completed'], 24)
        self.assertEqual(self.generator.call_count, 24)
        self.assertEqual(len(self.judge.judge_calls), 24)
        self.assertEqual(sum(v['accepted'] for v in result['variants'].values()), 0)
        self.assertEqual(len(result['paired_comparisons']), 66)
        self.assertTrue(all(p['paired_completed'] == 2 for p in result['paired_comparisons']))
        self.assertIn('24/24 (100.0%)', output.getvalue())
        self.assertFalse((self.work / 'primary').exists())
        self.assertFalse((self.work / 'annotation').exists())
        with (pilot.pilot_directory(self.work, 'prompt-grid') / 'review.csv').open() as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 24)
        self.execute(run=True)
        self.assertEqual(self.generator.call_count, 24)

    def test_judge_retry_reuses_candidate_and_idempotency_with_correct_costs(self):
        self.judge.judgments = [RuntimeError('service down'),
                               {**judgment(handling='other_equivalent'), 'usage': {'input_tokens': 900}}]
        options = dict(shots=(0,), styles=('normal',), prompt_mode='basic')
        first = self.execute(run=True, **options)
        self.assertEqual(first['unresolved_errors'], 1)
        self.assertEqual(first['completed'], 1)
        before = self.generator.call_count
        second = self.execute(run=True, **options)
        self.assertEqual(second['completed'], 2)
        self.assertEqual(second['unresolved_errors'], 0)
        self.assertEqual(self.generator.call_count, before)
        self.assertEqual(self.judge.judge_calls[0], self.judge.judge_calls[2])
        self.assertEqual(second['costs']['saved_requests'], 4)
        self.assertEqual(second['variants']['basic-normal-0shot']['accepted_other_equivalent'], 1)
        log = events(pilot.pilot_directory(self.work, 'prompt-grid') / 'attempts.jsonl')
        self.assertEqual(sum(e['status'] == 'generated' for e in log), 2)

    def test_generation_failure_resumes_without_spending_quality_attempts(self):
        self.generator.side_effect = [RuntimeError('service down'), ('A paraphrase.', 'r', None),
                                      ('Another paraphrase.', 'r2', None)]
        options = dict(shots=(0,), styles=('normal',), prompt_mode='basic')
        self.assertEqual(self.execute(run=True, **options)['unresolved_errors'], 1)
        result = self.execute(run=True, **options)
        self.assertEqual(result['completed'], 2)
        self.assertEqual(result['unresolved_errors'], 0)
        self.assertEqual(self.generator.call_count, 3)

    def test_changed_settings_refuse_resume_and_reports_use_saved_templates(self):
        options = dict(shots=(0,), styles=('naturalistic',), prompt_mode='basic')
        self.execute(run=True, **options)
        cfg = pilot.pilot_directory(self.work, 'prompt-grid') / 'config.json'
        before = file_hash(cfg)
        with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
            self.execute(run=True, shots=(0, 1), styles=('naturalistic',), prompt_mode='basic')
        with patch.object(pilot, 'configuration', side_effect=AssertionError('read live templates')):
            result = self.execute(report_only=True)
        self.assertEqual(result['completed'], 2)
        self.assertEqual(file_hash(cfg), before)

    def test_request_and_candidate_tampering_rejected(self):
        self.execute(run=True, shots=(0,), styles=('normal',), prompt_mode='basic')
        directory = pilot.pilot_directory(self.work, 'prompt-grid')
        config = read_json(directory / 'config.json')
        sources = [s for s in load_prepared(self.work) if s['source_id'] in config['source_ids']]
        log = events(directory / 'attempts.jsonl')
        for field, value in [('generation_messages', []), ('demonstration_ids', ['wrong']),
                             ('configuration_sha256', 'wrong'), ('judge_idempotency_key', 'wrong')]:
            changed = copy.deepcopy(log)
            changed[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                pilot.replay(changed, config, sources)
        changed = copy.deepcopy(log)
        changed[1]['candidate_reference_sentence'] = 'Changed candidate.'
        with self.assertRaisesRegex(ValueError, 'matching saved candidate'):
            pilot.replay(changed, config, sources)

    def test_shared_preparation_lock_allows_annotation_and_pilot(self):
        with lock(self.work, shared=True), lock(self.work / 'annotation/full-construction'):
            self.execute(run=True, shots=(0,), styles=('normal',), prompt_mode='basic')

    def test_invalid_templates_or_insufficient_demos_fail_before_paid_calls(self):
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            self.execute(run=True, shots=(10,))
        self.generator.assert_not_called()
        self.assertFalse(pilot.pilot_directory(self.work, 'prompt-grid').joinpath('config.json').exists())
        with self.assertRaises(ValueError):
            pilot.pilot_directory(self.work, '../bad')

    def test_paid_adapter_sends_actual_demonstration_messages(self):
        messages = self.execute()['sample_inputs'][2]['messages']
        response = SimpleNamespace(output_text=' Paraphrase. ', id='r', usage=None)
        create = Mock(return_value=response)
        with patch.dict('sys.modules', {'openai': SimpleNamespace(OpenAI=lambda: SimpleNamespace(
                responses=SimpleNamespace(create=create)))}), patch.object(pilot, 'load_env'):
            self.assertEqual(pilot.generate_messages('gpt-6.1-terra', messages, 'none'), ('Paraphrase.', 'r', None))
        self.assertEqual(create.call_args.kwargs['input'], messages)
        self.assertEqual(len(messages), 11)

    def test_missing_sdk_fails_once_before_judge_or_network_calls(self):
        factory = Mock()
        with patch.dict('sys.modules', {'openai': None}), \
                self.assertRaisesRegex(RuntimeError, 'Install the openai package'):
            pilot.execute_pilot(self.work, run=True, limit=2, demo_paths=self.pools, judge_factory=factory)
        factory.assert_not_called()
        self.assertFalse((pilot.pilot_directory(self.work, 'prompt-grid') / 'attempts.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
