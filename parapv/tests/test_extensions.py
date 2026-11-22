"""Mocked integration tests for prompt variants, annotation reports, and costs."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from parapv.tests import test_parapv as fixtures
from parapv import clients
from parapv import prompts as prompt_module
from parapv.annotation import annotation_spec
from parapv.costs import DEFAULT_PRICING, cost_report, forecast, usage_costs, usage_records
from parapv.io import digest, events, file_hash, read_json, write_json
from parapv.batch_materialize import materialize
from parapv.prepare import build_sources, load_prepared, source_id
from parapv.prompts import PROMPT, edit_diagnostics, format_generation, generation_input, prompt_text
from parapv.reporting import annotation_summary
from parapv.workflow import configuration, execute, stage_directory, validate_events


class VariantTests(unittest.TestCase):
    setUp = fixtures.WorkflowTests.setUp
    make_pool = fixtures.WorkflowTests.make_pool
    execute = fixtures.WorkflowTests.execute
    log = fixtures.WorkflowTests.log

    def test_target_renderer_exact_source_and_only_saved_target(self):
        sentence = 'Keep the prophets out.\n'
        rendered = generation_input(sentence, 'pv-span', target_pv='keep out', target_pv_lemma='keep out')
        self.assertEqual(rendered, prompt_text('pv-span').format_map({
            'source_sentence': sentence, 'target_pv': 'keep out', 'target_pv_lemma': 'keep out'}))
        self.assertIn('Source sentence:\n' + sentence, rendered)
        self.assertNotIn('"source_sentence":', rendered)
        self.assertEqual(generation_input(sentence), PROMPT + '\n\n' + sentence)
        with self.assertRaises(ValueError):
            generation_input(sentence, 'pv-span')

    def test_generation_template_substitution_is_single_pass(self):
        sentence = 'They took {source_sentence} up.\nα remains.'
        rendered = generation_input(sentence, 'pv-span', target_pv='took up', target_pv_lemma='take up',
                                    template='{target_pv} / {target_pv_lemma}\n{source_sentence}\n{{example}}')
        self.assertEqual(rendered, 'took up / take up\n' + sentence + '\n{example}')

    def test_invalid_generation_template_fails_before_paid_calls(self):
        invalid = ('{source_sentence} {unknown}', '{target_pv}', '{source_sentence',
                   '{source_sentence.__class__} {target_pv}', '{source_sentence}')
        for template in invalid:
            with self.subTest(template=template), self.assertRaisesRegex(ValueError, 'generation template'):
                format_generation(template, {'source_sentence': 'A sentence.', 'target_pv': 'sat down'}, 'pv-span')
        with tempfile.TemporaryDirectory() as folder, patch.object(prompt_module, 'PROMPT_DIRECTORY', Path(folder)):
            from parapv.batch import execute as generate
            (Path(folder) / 'basic.txt').write_text('Missing the required sentence.')
            with self.assertRaisesRegex(ValueError, 'generation template'):
                generate(self.work, 'generation', prompt_mode='basic', prompt_style='normal',
                         run=True, generator=self.generator)
        self.generator.assert_not_called()
        self.assertFalse((self.work / 'generation/config.json').exists())

    def test_paid_target_adapter_uses_targeted_input(self):
        response = SimpleNamespace(output_text='They took a seat.', id='r', usage=None)
        create = Mock(return_value=response)
        fake = SimpleNamespace(responses=SimpleNamespace(create=create))
        with patch.dict('sys.modules', {'openai': SimpleNamespace(OpenAI=lambda: fake)}), patch.object(clients, 'load_env'):
            clients.generate_candidate('gpt-6.1-terra', 'They sat down.', 'none', prompt_mode='pv-span',
                                       target_pv='sat down', target_pv_lemma='sit down')
        self.assertEqual(create.call_args.kwargs['input'], generation_input(
            'They sat down.', 'pv-span', target_pv='sat down', target_pv_lemma='sit down'))

    def test_annotation_distribution_and_cost_refresh_without_generation(self):
        self.judge.annotations = [{'class': 'unclear', 'confidence': .99, 'selected_option_probability': .995,
                                   'usage': {'input_tokens': 500, 'output_tokens': 20}}]
        report = self.execute('annotation')
        distribution = report['source_pv_distribution']
        self.assertIsNone(distribution['pv_fraction_determinate'])
        self.assertEqual(distribution['classes']['unclear'], 1)
        self.assertEqual(report['costs']['full_workflow_forecast']['annotation_usd'], .00033)
        self.assertTrue((self.work / 'annotation/full-construction/distribution.md').exists())
        self.generator.assert_not_called()
        materialize(self.work)
        annotation = events(self.work / 'exports/source-annotations.jsonl')[0]['source_pv_annotation']
        self.assertEqual(annotation['class'], 'unclear')
        self.assertEqual(annotation['confidence'], .99)
        self.assertEqual(annotation['selected_option_probability'], .995)


class PureReportTests(unittest.TestCase):
    def test_annotation_renderer_uses_editable_rubric_and_questions(self):
        client = clients.JevClient('fake')
        client.request = Mock(return_value={'answers': {'source_construction': {
            'choice': 'verb_preposition', 'confidence': .9,
            'probabilities': {'verb_preposition': .925, 'verb_particle': .075, 'other': 0, 'unclear': 0}}}})
        result = client.annotate(fixtures.source(text='He looked up at the sky.', target='looked up', lemma='look up'),
                                 idempotency_key='test')
        rendered, questions, _ = client.request.call_args.args
        self.assertEqual(rendered, annotation_spec()['rubric'].format_map({
            'source_sentence': 'He looked up at the sky.', 'target_pv': 'looked up', 'target_pv_lemma': 'look up'}))
        self.assertEqual(questions, annotation_spec()['questions'])
        self.assertFalse(result['is_true_pv'])

    def test_native_confidence_differs_from_selected_probability(self):
        client = clients.JevClient('fake')
        client.request = Mock(return_value={'answers': {'source_construction': {
            'choice': 'verb_particle', 'confidence': .6,
            'probabilities': {'verb_particle': .7, 'verb_preposition': .3, 'other': 0, 'unclear': 0}}}})
        annotation = client.annotate(fixtures.source(), idempotency_key='test')
        self.assertEqual(annotation['confidence'], .6)
        self.assertEqual(annotation['selected_option_probability'], .7)
        self.assertEqual(annotation['class'], 'verb_particle')

    def test_low_confidence_does_not_change_annotation_class(self):
        result = clients.validate_annotation({'class': 'verb_particle', 'confidence': .01})
        self.assertTrue(result['is_true_pv'])
        self.assertEqual(result['class'], 'verb_particle')
        self.assertIsNone(result['selected_option_probability'])

    def test_distribution_denominators_and_per_dataset(self):
        pool, _ = build_sources({'paws': [fixtures.source(f'a:train:{i}', f'{i} sat down.') for i in range(6)]}, {})
        log = [{'source_id': pool[i]['source_id'], 'status': 'completed', 'source_pv_annotation': {'class': label}}
               for i, label in enumerate(('verb_particle', 'verb_preposition', 'other', 'unclear'))]
        log += [{'source_id': pool[4]['source_id'], 'status': 'judge_error'}]
        report = annotation_summary(pool, log)
        self.assertEqual(report['coverage'], {'completed': 4, 'pending': 1, 'failed': 1})
        self.assertEqual(report['determinate_count'], 3)
        self.assertEqual(report['pv_fraction_determinate'], 1 / 3)
        self.assertEqual(report['class_proportions_completed']['verb_particle'], .25)
        self.assertEqual(report['by_dataset']['paws']['classes'], report['classes'])
        empty = annotation_summary([], [])
        self.assertIsNone(empty['pv_fraction_determinate'])
        self.assertIsNone(empty['coverage_fraction'])
        self.assertTrue(all(v is None for v in empty['class_proportions_completed'].values()))

    def test_edit_diagnostics_exact_locality(self):
        a = fixtures.source()
        self.assertTrue(edit_diagnostics(a, 'They took a seat.')['pv_only_edit_verified'])
        self.assertFalse(edit_diagnostics(a, 'They took a seat!')['pv_only_edit_verified'])
        self.assertFalse(edit_diagnostics(a, a['source_sentence'])['pv_only_edit_verified'])
        self.assertFalse(edit_diagnostics(a, 'They .')['pv_only_edit_verified'])
        for sentence, reason in [('They sat down and sat down.', 'repeated_target'),
                                 ('They sat themselves down.', 'target_not_literal_or_separated')]:
            r = edit_diagnostics({**a, 'source_sentence': sentence}, 'They took a seat.')
            self.assertIsNone(r['pv_only_edit_verified'])
            self.assertEqual(r['reason'], reason)

    def test_unpriced_or_missing_usage_never_silently_zero(self):
        event = {'configuration_sha256': 'config', 'source_id': 'id', 'attempt': 1, 'stage': 'annotation',
                 'status': 'completed', 'jev_model': clients.JEV_MODEL, 'jev_endpoint': 'https://unpriced.example/v1',
                 'source_pv_annotation': {'usage': {'input_tokens': 100}}}
        report = usage_costs([[event]], DEFAULT_PRICING)
        self.assertIsNone(report['estimated_cost_usd'])
        self.assertEqual(report['phases'][0]['unpriced_requests'], 1)
        event['source_pv_annotation']['usage'] = None
        report = usage_costs([[event]], DEFAULT_PRICING)
        self.assertEqual(report['phases'][0]['usage_missing_requests'], 1)
        self.assertIsNone(report['estimated_cost_usd'])

    def test_endpoint_pricing_and_reasoning_tokens(self):
        event = {'configuration_sha256': 'config', 'source_id': 'id', 'attempt': 1, 'stage': 'annotation',
                 'status': 'completed', 'jev_model': clients.JEV_MODEL, 'jev_endpoint': 'https://api.typesafe.ai/v1',
                 'source_pv_annotation': {'usage': {'input_tokens': 1000, 'output_tokens': 100}}}
        report = usage_costs([[event]], DEFAULT_PRICING)
        self.assertAlmostEqual(report['estimated_cost_usd'], .000042)
        self.assertEqual(len(usage_records([[event], [event]])), 1)


if __name__ == '__main__':
    unittest.main()
