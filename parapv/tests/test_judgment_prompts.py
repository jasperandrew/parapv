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
            config = configuration(self.work, 'primary')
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

    def test_edits_bind_both_production_stages_and_leave_annotation_settings_independent(self):
        folder = self.prompt_copy()
        with patch.object(rubric, 'PROMPT_DIRECTORY', folder):
            before = {stage: configuration(self.work, stage) for stage in ('primary', 'recovery', 'annotation')}
            template = folder / 'paraphrase.txt'
            template.write_text(template.read_text() + '\nAdditional instruction.')
            questions = json.loads((folder / 'paraphrase.questions.json').read_text())
            questions['pv_handling']['criteria']['retained'] = 'Custom retained criterion.'
            (folder / 'paraphrase.questions.json').write_text(json.dumps(questions))
            for stage in ('primary', 'recovery'):
                after = configuration(self.work, stage)
                self.assertNotEqual(before[stage]['rubric_sha256'], after['rubric_sha256'])
                self.assertNotEqual(before[stage]['questions_sha256'], after['questions_sha256'])
                self.assertEqual(after['rubric'], template.read_text().strip())
                self.assertEqual(after['questions'], questions)
            self.assertEqual(configuration(self.work, 'annotation'), before['annotation'])

    def test_prompt_or_question_edit_rejects_resume_and_preserves_saved_work(self):
        folder = self.prompt_copy()
        with patch.object(rubric, 'PROMPT_DIRECTORY', folder):
            self.execute()
            config_path = self.work / 'primary/config.json'
            log_path = self.work / 'primary/attempts.jsonl'
            before = file_hash(config_path), file_hash(log_path)
            for name in ('paraphrase.txt', 'paraphrase.questions.json'):
                path = folder / name
                original = path.read_text()
                if name.endswith('.txt'):
                    changed = original + '\nNew instruction.'
                else:
                    questions = json.loads(original)
                    questions['pv_handling']['instructions'] = 'Changed handling question?'
                    changed = json.dumps(questions)
                path.write_text(changed)
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'incompatible configuration'):
                    self.execute()
                self.assertEqual((file_hash(config_path), file_hash(log_path)), before)
                path.write_text(original)
            self.execute()
            self.generator.assert_called_once()

    def test_invalid_templates_fail_before_clients_generation_or_bound_state(self):
        folder = self.prompt_copy()
        factory = Mock()
        with patch.object(rubric, 'PROMPT_DIRECTORY', folder):
            for template in ('', '{source_sentence} {reference_sentence}',
                             '{source_sentence} {target_pv}',
                             '{source_sentence} {reference_sentence} {target_pv} {unknown}',
                             '{source_sentence} {reference_sentence} {target_pv'):
                (folder / 'paraphrase.txt').write_text(template)
                with self.subTest(template=template), self.assertRaisesRegex(ValueError, 'judgment template'):
                    execute(self.work, 'primary', run=True, generator=self.generator, judge_factory=factory)
        factory.assert_not_called()
        self.generator.assert_not_called()
        self.assertFalse((self.work / 'primary/config.json').exists())

    def test_invalid_questions_fail_before_clients_generation_or_bound_state(self):
        folder = self.prompt_copy()
        valid = rubric.judgment_spec()['questions']
        malformed = [[], {}, {**valid, 'pv_handling': 'bad'},
                     {**valid, 'meaning_preserved': {'type': 'choice', 'instructions': 'Wrong type'}},
                     {**valid, 'reference_usable': {'type': 'noul', 'instructions': ''}},
                     {**valid, 'pv_handling': {**valid['pv_handling'], 'criteria': {}}},
                     {**valid, 'pv_handling': {**valid['pv_handling'], 'criteria': {
                         **valid['pv_handling']['criteria'], 'retained': ''}}}]
        factory = Mock()
        with patch.object(rubric, 'PROMPT_DIRECTORY', folder):
            for questions in malformed:
                (folder / 'paraphrase.questions.json').write_text(json.dumps(questions))
                with self.subTest(questions=questions), self.assertRaises(ValueError):
                    execute(self.work, 'primary', run=True, generator=self.generator, judge_factory=factory)
        factory.assert_not_called()
        self.generator.assert_not_called()
        self.assertFalse((self.work / 'primary/config.json').exists())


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
