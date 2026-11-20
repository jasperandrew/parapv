"""One production wording style across both prompt modes, without an experiment grid."""
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from parapv import __main__ as cli, generation, prompts
from parapv.io import events, file_hash, read_json
from parapv.materialize import materialize
from parapv.tests import test_parapv as fixtures
from parapv.workflow import execute


class ProductionStyleTests(unittest.TestCase):
    setUp = fixtures.WorkflowTests.setUp
    make_pool = fixtures.WorkflowTests.make_pool
    execute = fixtures.WorkflowTests.execute

    def test_both_naturalistic_previews_exactly_two_templates(self):
        result = execute(self.work, 'primary', prompt_mode='both', prompt_style='naturalistic')
        self.assertEqual(set(result['variants']), {'basic', 'pv-span'})
        for mode, preview in result['variants'].items():
            template = (prompts.PROMPT_DIRECTORY / f'{mode}-naturalistic.txt').read_text().strip()
            self.assertEqual(preview['configuration']['prompt'], template)
            self.assertEqual(preview['prompt_style'], 'naturalistic')
            expected = template.format(source_sentence='They sat down.', target_pv='sat down', target_pv_lemma='sit down')
            self.assertEqual(preview['sample_inputs'][0]['rendered_input'], expected)
        self.generator.assert_not_called()

    def test_production_api_receives_the_exact_logged_naturalistic_text(self):
        response = ('They took a seat.', 'r', None)
        with patch('parapv.workflow.generate_rendered', return_value=response) as generate:
            result = execute(self.work, 'primary', prompt_mode='both', prompt_style='naturalistic', run=True,
                             judge_factory=lambda cfg: self.judge)
        self.assertEqual(generate.call_count, 2)
        for (mode, result), call in zip(result['variants'].items(), generate.call_args_list):
            path = self.work / ('primary' if mode == 'basic' else 'variants/pv-span/primary')
            saved = events(path / 'attempts.jsonl')[0]
            self.assertEqual(saved['prompt_style'], 'naturalistic')
            self.assertEqual(call.args, ('gpt-6.1-terra', saved['generation_input'], 'none'))
            self.assertEqual(saved['generation_input'], prompts.generation_input(
                'They sat down.', mode, target_pv='sat down', target_pv_lemma='sit down', prompt_style='naturalistic'))

    def test_recovery_and_exports_follow_saved_style_without_repeating_flag(self):
        self.judge.judgments = [fixtures.judgment(False)] * 8
        self.execute(prompt_mode='both', prompt_style='naturalistic')
        recovered = self.execute('recovery', prompt_mode='both')
        self.assertEqual(self.generator.call_count, 10)
        for mode, result in recovered['variants'].items():
            self.assertEqual(result['prompt_style'], 'naturalistic')
        exported = materialize(self.work, prompt_mode='both')
        self.assertEqual(exported['prompt_styles'], {'basic': 'naturalistic', 'pv-span': 'naturalistic'})
        for folder in ('recovery', 'variants/pv-span/recovery'):
            self.assertEqual(read_json(self.work / folder / 'queue.json')['prompt_style'], 'naturalistic')
        self.assertEqual(events(self.work / 'exports/accepted.jsonl')[0]['generation_config']['prompt_style'], 'naturalistic')

    def test_changing_style_rejects_resume_and_same_style_skips_saved_results(self):
        self.execute(prompt_style='naturalistic')
        path = self.work / 'primary/config.json'
        before = file_hash(path)
        with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
            self.execute(prompt_style='normal')
        self.execute(prompt_style='naturalistic')
        self.generator.assert_called_once()
        self.assertEqual(file_hash(path), before)

    def test_basic_imports_remain_reusable_when_new_generation_is_naturalistic(self):
        row = fixtures.source()
        self.make_pool([row], [fixtures.reference(row)])
        result = self.execute(prompt_mode='both', prompt_style='naturalistic')
        self.assertEqual(result['variants']['basic']['total'], 0)
        self.assertEqual(result['variants']['pv-span']['accepted'], 1)
        self.generator.assert_called_once()

    def test_sdk_adapter_passes_already_rendered_input_unchanged(self):
        create = Mock(return_value=SimpleNamespace(output_text=' Result. ', id='r', usage=None))
        fake = SimpleNamespace(responses=SimpleNamespace(create=create))
        with patch.dict('sys.modules', {'openai': SimpleNamespace(OpenAI=lambda: fake)}), \
                patch.object(generation, 'load_env'):
            result = generation.generate_rendered('gpt-6.1-terra', 'Exact {source} text.\n', 'none')
        self.assertEqual(result, ('Result.', 'r', None))
        create.assert_called_once_with(model='gpt-6.1-terra', input='Exact {source} text.\n', reasoning={'effort': 'none'})

    def test_cli_forwards_one_style_and_both_modes(self):
        with patch.object(cli, 'execute', return_value={'preview': True}) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['generate', '--prompt-mode', 'both', '--prompt-style', 'naturalistic']), 0)
        self.assertEqual(run.call_args.kwargs['prompt_mode'], 'both')
        self.assertEqual(run.call_args.kwargs['prompt_style'], 'naturalistic')


if __name__ == '__main__':
    unittest.main()
