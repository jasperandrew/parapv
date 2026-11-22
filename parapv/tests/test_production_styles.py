"""One production wording style across both prompt modes, without an experiment grid."""
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from parapv import __main__ as cli, generation, prompts
from parapv.io import events, file_hash, read_json
from parapv.batch_materialize import materialize
from parapv.tests import test_parapv as fixtures
from parapv.workflow import execute


class ProductionStyleTests(unittest.TestCase):
    setUp = fixtures.WorkflowTests.setUp
    make_pool = fixtures.WorkflowTests.make_pool
    execute = fixtures.WorkflowTests.execute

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
