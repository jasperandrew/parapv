"""Editable pair-judgment prompts, configuration binding, and request snapshots."""
import copy
import json
import shutil
import unittest
from unittest.mock import Mock, patch

from parapv import clients, rubric
from parapv.io import events, file_hash
from parapv.tests import test_parapv as fixtures
from parapv.tests import test_pilot as pilot_fixtures
from parapv.workflow import configuration, execute


class JudgmentPromptTests(unittest.TestCase):
    setUp = fixtures.WorkflowTests.setUp
    make_pool = fixtures.WorkflowTests.make_pool
    execute = fixtures.WorkflowTests.execute

    def prompt_copy(self):
        folder = self.root / 'judgment-prompts'
        folder.mkdir()
        for path in rubric.PROMPT_DIRECTORY.iterdir():
            if path.is_file():
                shutil.copyfile(path, folder / path.name)
        return folder

    def test_renderer_substitutes_once_and_excludes_other_metadata(self):
        row = {**fixtures.source(text='They sat {x} down.\nα'),
               'reference_sentence': 'They took {a} seat.\nβ', 'secret': 'HIDDEN'}
        template = ('Target: {target_pv} / {target_pv_lemma}\n'
                    '{source_sentence}\n{reference_sentence}\nLiteral: {{example}}')
        self.assertEqual(clients.judge_state(row, rubric=template),
                         'Target: sat down / sit down\nThey sat {x} down.\nα\n'
                         'They took {a} seat.\nβ\nLiteral: {example}')
        spec = rubric.judgment_spec()
        self.assertEqual(clients.judge_state(row), spec['rubric'].format_map(row))

    def test_client_uses_bound_template_and_questions_after_files_are_edited(self):
        folder = self.prompt_copy()
        with patch.object(rubric, 'PROMPT_DIRECTORY', folder):
            spec = rubric.judgment_spec()
            config = {**spec, 'jev_model': clients.JEV_MODEL, 'jev_endpoint': clients.JEV_ENDPOINT}
            with patch.object(clients, 'load_env'), patch.dict('os.environ', {'JEV_API_KEY': 'fake'}):
                client = clients.make_judge(config)
            (folder / 'paraphrase.txt').write_text('Changed {source_sentence} {reference_sentence} {target_pv}')
            questions = copy.deepcopy(spec['questions'])
            questions['pv_handling']['instructions'] = 'A changed question?'
            (folder / 'paraphrase.questions.json').write_text(json.dumps(questions))
            client.request = Mock(return_value={'answers': {
                'meaning_preserved': {'noul': .8}, 'reference_usable': {'noul': .9},
                'pv_handling': {'choice': 'retained', 'probabilities': {'retained': .95}}}})
            row = {**fixtures.source(), 'reference_sentence': 'They took a seat.'}
            client.judge(row, idempotency_key='test')
            state, sent_questions, key = client.request.call_args.args
            self.assertEqual(state, spec['rubric'].format_map(row))
            self.assertEqual(sent_questions, spec['questions'])
            self.assertEqual(key, 'test')
            self.assertTrue(client.judge(row, idempotency_key='again')['meaning_preserved']['value'])


class PilotJudgmentPromptTests(unittest.TestCase):
    setUp = pilot_fixtures.PilotTests.setUp
    execute = pilot_fixtures.PilotTests.execute

    def test_pilot_uses_the_same_bound_specification_and_rejects_later_edits(self):
        folder = self.root / 'judgment-prompts'
        folder.mkdir()
        for path in rubric.PROMPT_DIRECTORY.iterdir():
            if path.is_file():
                shutil.copyfile(path, folder / path.name)
        with patch.object(rubric, 'PROMPT_DIRECTORY', folder):
            preview = self.execute(shots=(0,), styles=('naturalistic',), prompt_mode='basic')
            spec = rubric.judgment_spec()
            self.assertEqual(preview['configuration']['rubric'], spec['rubric'])
            self.assertEqual(preview['configuration']['questions'], spec['questions'])
            self.execute(run=True, shots=(0,), styles=('naturalistic',), prompt_mode='basic')
            path = self.work / 'generation-pilots/prompt-grid/attempts.jsonl'
            before = events(path)
            template = folder / 'paraphrase.txt'
            template.write_text(template.read_text() + '\nA new instruction.')
            with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
                self.execute(run=True, shots=(0,), styles=('naturalistic',), prompt_mode='basic')
            self.assertEqual(events(path), before)
