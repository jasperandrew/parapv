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
from parapv.materialize import materialize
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

    def test_template_edits_are_frozen_for_process_and_bound_on_next_load(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(prompt_module, 'PROMPT_DIRECTORY', Path(folder)):
            basic = Path(folder) / 'basic.txt'
            target = Path(folder) / 'pv-span.txt'
            basic.write_text('Original: {source_sentence}')
            target.write_text('{target_pv}: {source_sentence}')
            config = configuration(self.work, 'primary')
            basic.write_text('Changed: {source_sentence}')
            self.assertEqual(generation_input('A sentence.'), 'Original: A sentence.')
            self.assertEqual(configuration(self.work, 'primary'), config)
            self.assertEqual(generation_input('A sentence.', 'pv-span', target_pv='sat down', target_pv_lemma='sit down'),
                             'sat down: A sentence.')
            prompt_module._read_template.cache_clear()
            self.assertNotEqual(configuration(self.work, 'primary')['prompt_sha256'], config['prompt_sha256'])

    def test_invalid_generation_template_fails_before_paid_calls(self):
        invalid = ('{source_sentence} {unknown}', '{target_pv}', '{source_sentence',
                   '{source_sentence.__class__} {target_pv}', '{source_sentence}')
        for template in invalid:
            with self.subTest(template=template), self.assertRaisesRegex(ValueError, 'generation template'):
                format_generation(template, {'source_sentence': 'A sentence.', 'target_pv': 'sat down'}, 'pv-span')
        with tempfile.TemporaryDirectory() as folder, patch.object(prompt_module, 'PROMPT_DIRECTORY', Path(folder)):
            (Path(folder) / 'basic.txt').write_text('Missing the required sentence.')
            with self.assertRaisesRegex(ValueError, 'generation template'):
                self.execute()
        self.generator.assert_not_called()
        self.assertFalse((self.work / 'primary/config.json').exists())

    def test_preview_exposes_exact_generation_input(self):
        for mode in ('basic', 'pv-span'):
            preview = execute(self.work, 'primary', prompt_mode=mode)
            sample = preview['sample_inputs'][0]
            source = next(s for s in load_prepared(self.work) if s['source_id'] == sample['source_id'])
            self.assertEqual(sample['rendered_input'], generation_input(
                source['source_sentence'], mode, target_pv=source['target_pv'], target_pv_lemma=source['target_pv_lemma']))
            self.assertEqual(preview['configuration']['input_rendering'], 'named_placeholders')

    def test_paid_target_adapter_uses_targeted_input(self):
        response = SimpleNamespace(output_text='They took a seat.', id='r', usage=None)
        create = Mock(return_value=response)
        fake = SimpleNamespace(responses=SimpleNamespace(create=create))
        with patch.dict('sys.modules', {'openai': SimpleNamespace(OpenAI=lambda: fake)}), patch.object(clients, 'load_env'):
            clients.generate_candidate('gpt-6.1-terra', 'They sat down.', 'none', prompt_mode='pv-span',
                                       target_pv='sat down', target_pv_lemma='sit down')
        self.assertEqual(create.call_args.kwargs['input'], generation_input(
            'They sat down.', 'pv-span', target_pv='sat down', target_pv_lemma='sit down'))

    def test_basic_import_is_not_a_targeted_acceptance(self):
        a = fixtures.source()
        self.make_pool([a], [fixtures.reference(a)])
        before = materialize(self.work, prompt_mode='both')
        self.assertEqual(before['variants']['basic']['accepted'], 1)
        self.assertEqual(before['variants']['pv-span']['accepted'], 0)
        self.execute(prompt_mode='pv-span')
        self.generator.assert_called_once_with('gpt-6.1-terra', a['source_sentence'], 'none',
                                                prompt_mode='pv-span', target_pv=a['target_pv'], target_pv_lemma=a['target_pv_lemma'])
        report = materialize(self.work, prompt_mode='both')
        self.assertEqual(report['paired_status_counts'], {'both_accepted': 1})
        row = events(self.work / 'exports/prompt-comparison.jsonl')[0]
        self.assertTrue(row['references']['basic']['historical_reuse'])
        self.assertFalse(row['references']['pv-span']['historical_reuse'])
        target = events(self.work / 'exports/pv-span/accepted.jsonl')[0]
        self.assertEqual(target['generation_stage'], 'primary')
        self.assertEqual(target['imported_reference']['reference_sentence'], 'They took a seat.')
        self.assertEqual(report['costs']['saved_requests'], 2)

    def test_both_paths_independent_acceptance_and_budgets(self):
        self.judge.judgments = [fixtures.judgment()] + [fixtures.judgment(False)] * 4
        result = self.execute(prompt_mode='both')
        self.assertEqual(result['variants']['basic']['accepted'], 1)
        self.assertEqual(result['variants']['pv-span']['exhausted'], 1)
        self.assertEqual(self.generator.call_count, 5)
        self.judge.judgments = [fixtures.judgment(False)] * 4
        recovery = self.execute('recovery', prompt_mode='both')
        self.assertEqual(recovery['variants']['basic']['total'], 0)
        self.assertEqual(recovery['variants']['pv-span']['exhausted'], 1)
        self.assertEqual(self.generator.call_count, 9)
        self.generator.assert_called_with('gpt-6.1-sol', 'They sat down.', 'medium',
                                          prompt_mode='pv-span', target_pv='sat down', target_pv_lemma='sit down')
        target_queue = read_json(self.work / 'variants/pv-span/recovery/queue.json')
        self.assertEqual(target_queue['prompt_mode'], 'pv-span')
        self.assertEqual(read_json(self.work / 'recovery/queue.json')['source_ids'], [])
        self.execute('recovery', prompt_mode='pv-span')
        self.assertEqual(self.generator.call_count, 9)

    def test_both_recovery_handles_blocked_variant_independently(self):
        self.judge.judgments = [fixtures.judgment(False)] * 4
        self.execute()
        result = self.execute('recovery', prompt_mode='both')
        self.assertEqual(result['variants']['basic']['accepted'], 1)
        self.assertEqual(result['blocked_variants'], ['pv-span'])
        self.assertFalse((self.work / 'variants/pv-span/recovery/queue.json').exists())

    def test_variant_idempotency_and_input_binding(self):
        self.execute(prompt_mode='both')
        basic = self.log()[0]
        target_log = events(self.work / 'variants/pv-span/primary/attempts.jsonl')
        target = target_log[0]
        self.assertNotEqual(basic['judge_idempotency_key'], target['judge_idempotency_key'])
        self.assertEqual(target['generation_input_sha256'], digest(target['generation_input']))
        config = read_json(self.work / 'variants/pv-span/primary/config.json')
        with self.assertRaisesRegex(ValueError, 'configuration'):
            validate_events(self.log(), {basic['source_id']}, config)
        changed = copy.deepcopy(target_log)
        changed[0]['generation_input'] += 'Wrong source'
        with self.assertRaisesRegex(ValueError, 'rendered generation input'):
            validate_events(changed, {target['source_id']}, config)

    def test_target_judge_error_reuses_saved_input_and_candidate(self):
        self.judge.judgments = [RuntimeError('down'), fixtures.judgment()]
        self.execute(prompt_mode='pv-span')
        self.execute(prompt_mode='pv-span')
        self.generator.assert_called_once()
        self.assertEqual(self.judge.judge_calls[0], self.judge.judge_calls[1])
        log = events(self.work / 'variants/pv-span/primary/attempts.jsonl')
        self.assertEqual([r['status'] for r in log], ['generated', 'judge_error', 'completed'])
        self.assertEqual(log[0]['generation_input'], log[-1]['generation_input'])

    def test_target_queue_freeze_does_not_freeze_basic(self):
        self.judge.judgments = [fixtures.judgment(False)] * 4
        self.execute(prompt_mode='pv-span')
        self.execute('recovery', prompt_mode='pv-span')
        self.assertEqual(self.execute()['accepted'], 1)
        with (self.work / 'variants/pv-span/primary/attempts.jsonl').open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, 'changed after recovery'):
            self.execute('recovery', prompt_mode='pv-span')
        self.execute()
        self.assertEqual(self.execute('annotation')['annotated'], 1)

    def test_shared_pilot_then_full_and_standalone_resume(self):
        rows = [fixtures.source(f's:train:{i}', f'Person {i} sat down.') for i in range(102)]
        self.make_pool(rows, [fixtures.reference(r) for r in rows[:10]])
        pool = load_prepared(self.work)
        shared = set(read_json(self.work / 'prepared/pilot-annotation.json')['source_ids'])
        expected_basic = sum(s['source_id'] in shared and not s['imported_reference'] for s in pool)
        first = self.execute(prompt_mode='both')
        self.assertEqual(first['variants']['basic']['selected_count'], expected_basic)
        self.assertEqual(first['variants']['pv-span']['selected_count'], 100)
        scoped = events(self.work / 'primary/scopes.jsonl')[0]
        self.assertEqual(scoped['pilot_basis'], 'shared_full_pool')
        self.execute(scope='all', prompt_mode='both')
        self.execute(scope='pilot')
        self.assertEqual(self.generator.call_count, 92 + 102)
        report = materialize(self.work, prompt_mode='both')
        self.assertEqual(report['costs']['saved_requests'], 2 * (92 + 102))

    def test_both_preview_has_no_writes_or_client_calls(self):
        before = sorted(str(p) for p in self.work.rglob('*'))
        result = execute(self.work, 'primary', prompt_mode='both')
        self.assertEqual(result['network_calls'], 0)
        self.assertEqual(before, sorted(str(p) for p in self.work.rglob('*')))
        self.generator.assert_not_called()

    def test_annotation_shared_once_with_both_generation_paths(self):
        self.execute('annotation')
        config_hash = file_hash(self.work / 'annotation/full-construction/config.json')
        self.execute(prompt_mode='both')
        self.execute('annotation')
        report = materialize(self.work, prompt_mode='both')
        self.assertEqual(len(self.judge.annotation_calls), 1)
        self.assertEqual(file_hash(self.work / 'annotation/full-construction/config.json'), config_hash)
        self.assertEqual(report['costs']['saved_requests'], 5)
        for mode in ('basic', 'pv-span'):
            self.assertEqual(report['variants'][mode]['source_pv_distribution']['classes']['verb_particle'], 1)

    def test_existing_incompatible_config_is_not_rebound(self):
        self.execute()
        config = read_json(self.work / 'primary/config.json')
        config['version'] = 1
        write_json(self.work / 'primary/config.json', config)
        old = file_hash(self.work / 'primary/config.json')
        with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
            self.execute()
        self.assertEqual(old, file_hash(self.work / 'primary/config.json'))

    def test_diagnostics_do_not_gate_target_acceptance(self):
        self.generator.return_value = ('They sat down.', 'r', {'input_tokens': 50, 'output_tokens': 30})
        self.assertEqual(self.execute(prompt_mode='pv-span')['accepted'], 1)
        materialize(self.work, prompt_mode='pv-span')
        row = events(self.work / 'exports/pv-span/accepted.jsonl')[0]
        self.assertFalse(row['edit_diagnostics']['pv_only_edit_verified'])
        self.assertFalse(row['review_flag'])

    def test_costs_price_changes_do_not_invalidate_scientific_resume(self):
        self.generator.return_value = ('They took a seat.', 'r', {'input_tokens': 50, 'output_tokens': 30})
        self.judge.judgments = [{**fixtures.judgment(), 'usage': {'input_tokens': 950, 'output_tokens': 98}}]
        first = self.execute()
        signature = file_hash(self.work / 'primary/config.json')
        self.assertAlmostEqual(first['costs']['estimated_cost_usd'], .0002 + .000627)
        pricing = read_json(self.work / 'cost-pricing.json')
        pricing['generation_per_million']['gpt-6.1-terra']['input'] = 2.
        write_json(self.work / 'cost-pricing.json', pricing)
        resumed = self.execute()
        self.generator.assert_called_once()
        self.assertEqual(signature, file_hash(self.work / 'primary/config.json'))
        self.assertAlmostEqual(resumed['costs']['estimated_cost_usd'], .00025 + .000627)

    def test_observed_token_usage_refreshes_forecast(self):
        self.generator.return_value = ('They took a seat.', 'r', {'input_tokens': 100, 'output_tokens': 200,
                                                               'output_tokens_details': {'reasoning_tokens': 150}})
        self.judge.judgments = [{**fixtures.judgment(), 'usage': {'input_tokens': 1200, 'output_tokens': 98}}]
        report = self.execute()
        forecasted = report['costs']['full_workflow_forecast']['variants']['basic']
        self.assertEqual(forecasted['mean_generation_output_tokens'], 200)
        self.assertAlmostEqual(report['costs']['estimated_cost_usd'], .0011 + .000792)
        repeated = usage_costs([self.log(), self.log()], DEFAULT_PRICING)
        self.assertEqual(repeated['saved_requests'], 2)
        self.assertAlmostEqual(repeated['estimated_cost_usd'], report['costs']['estimated_cost_usd'])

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
