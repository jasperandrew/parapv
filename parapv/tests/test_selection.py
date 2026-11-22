"""Generation selection: native confidence, retained imports, and exports."""
import copy
import unittest
from unittest.mock import patch

from parapv import pilot
from parapv.io import events, file_hash, read_json, write_json, write_jsonl
from parapv.batch_materialize import materialize
from parapv.prepare import load_prepared
from parapv.selection import DEFAULT_POLICY, generation_cohort, selection_policy
from parapv.tests import test_parapv as fixtures
from parapv.workflow import execute, stage_directory
from parapv.batch import execute as generate


class SelectionTests(unittest.TestCase):
    make_pool = fixtures.WorkflowTests.make_pool

    def setUp(self):
        fixtures.WorkflowTests.setUp(self)
        self.rows = [fixtures.source(f's:train:{i}', f'Person {i} sat down.') for i in range(8)]
        self.make_pool(self.rows, [fixtures.reference(self.rows[i]) for i in (0, 2)])
        labels = [('verb_particle', .95), ('verb_particle', .70), ('verb_particle', .69),
                  ('verb_preposition', .99), ('other', .99), ('unclear', .99),
                  ('verb_particle', None), ('other', .20)]
        by_text = {row['source_sentence']: {'class': label, 'confidence': conf}
                   for row, (label, conf) in zip(self.rows, labels)}
        self.sources = load_prepared(self.work)
        self.judge.annotations = [by_text[s['source_sentence']] for s in self.sources]
        execute(self.work, 'annotation', run=True, scope='all', judge_factory=lambda c: self.judge)
        self.policy()

    def policy(self, **kwargs):
        write_json(self.work / 'generation-selection.json', {**DEFAULT_POLICY, **kwargs})

    def execute(self, stage='generation', **kwargs):
        return generate(self.work, stage, scope='all', run=True, generator=self.generator, **kwargs)

    def test_native_confidence_boundary_and_label_filter_preview(self):
        selected, metadata = generation_cohort(self.work, self.sources)
        self.assertEqual({s['source_sentence'] for s in selected}, {self.rows[i]['source_sentence'] for i in (0, 1)})
        self.assertEqual(metadata['retained_sources'], 2)
        self.assertEqual(metadata['excluded_by_reason'], {'below_confidence': 1, 'non_pv_label': 4, 'missing_confidence': 1})
        result = generate(self.work, 'generation', scope='all', prompt_mode='both')
        self.assertEqual(result['network_calls'], 0)
        self.assertEqual(result['variants']['basic']['selected_count'], 2)
        self.assertEqual(result['variants']['pv-span']['selected_count'], 2)
        self.assertEqual(result['variants']['pv-span']['configuration']['generation_selection'], metadata)
        self.generator.assert_not_called()

    def test_production_includes_retained_imports_in_generation_exports_and_forecasts(self):
        from parapv.batch import execute as generate
        from parapv.batch_materialize import materialize as export
        preview = generate(self.work, 'generation', scope='all')
        self.assertTrue(all(v['total'] == 2 for v in preview['variants'].values()))
        generate(self.work, 'generation', scope='all', run=True, generator=self.generator)
        self.assertEqual(self.generator.call_count, 4)
        report = export(self.work)
        for mode in ('basic', 'pv-span'):
            self.assertEqual(report['variants'][mode]['references'], 2)
            self.assertEqual(report['variants'][mode]['imported_references'], 0)
            self.assertEqual(report['costs']['full_workflow_forecast']['variants'][mode]['eligible_sources'], 2)
        self.assertEqual(len(events(self.work / 'exports/generation-excluded.jsonl')), 6)

    def test_policy_is_configurable_and_can_be_disabled(self):
        self.policy(min_confidence=.90)
        self.assertEqual(len(generation_cohort(self.work, self.sources)[0]), 1)
        self.policy(pv_only=False)
        self.assertEqual(len(generation_cohort(self.work, self.sources)[0]), 5)
        self.policy(min_confidence=None)
        self.assertEqual(len(generation_cohort(self.work, self.sources)[0]), 4)
        self.policy(enabled=False)
        self.assertEqual(generation_cohort(self.work, self.sources), (self.sources, None))

    def test_resume_rejects_policy_and_annotation_snapshot_changes(self):
        self.execute(prompt_mode='pv-span')
        config_path = self.work / 'variants/pv-span/generation/config.json'
        before = file_hash(config_path)
        self.policy(min_confidence=.90)
        with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
            self.execute(prompt_mode='pv-span')
        self.assertEqual(file_hash(config_path), before)
        self.policy()
        path = self.work / 'annotation/full-construction/attempts.jsonl'
        log = events(path)
        changed = copy.deepcopy(log)
        # A changed confidence is request-compatible but must invalidate the saved selection snapshot.
        changed[0]['source_pv_annotation']['confidence'] = .80
        write_jsonl(path, changed)
        with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
            self.execute(prompt_mode='pv-span')
        self.assertEqual(file_hash(config_path), before)

    def test_incomplete_annotation_fails_before_generation(self):
        path = self.work / 'annotation/full-construction/attempts.jsonl'
        write_jsonl(path, events(path)[:-1])
        with self.assertRaisesRegex(ValueError, 'sources missing'):
            self.execute()
        self.generator.assert_not_called()

    def test_invalid_policy_fails_before_generation(self):
        for value in (70, -.1, True, '0.7'):
            self.policy(min_confidence=value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'min_confidence'):
                self.execute()
        self.generator.assert_not_called()

    def test_annotation_execution_stays_independent_of_selection(self):
        config_path = self.work / 'annotation/full-construction/config.json'
        before = file_hash(config_path)
        self.policy(min_confidence=.99)
        result = execute(self.work, 'annotation', scope='all', run=True, judge_factory=lambda _: self.judge)
        self.assertEqual(result['annotated'], 8)
        self.assertEqual(file_hash(config_path), before)

    def test_new_experiment_samples_use_same_generation_rule(self):
        row = next(s for s in self.sources if s['source_sentence'] == self.rows[2]['source_sentence'])
        demo = {**row, 'reference_sentence': 'Example paraphrase.', 'record_id': 'demo'}
        with patch('parapv.pilot.demo_pools', return_value=({'basic': [demo], 'pv-span': [demo]}, {})):
            config, selected = pilot.configuration(self.work, limit=2, shots=(0,), styles=('normal',))
        self.assertEqual(len(selected), 2)
        self.assertEqual(config['generation_selection']['policy']['min_confidence'], .7)
        self.assertEqual({s['source_sentence'] for s in selected}, {self.rows[i]['source_sentence'] for i in (0, 1)})


if __name__ == '__main__':
    unittest.main()
