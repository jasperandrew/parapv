"""The prompt directory move preserves runs without accepting other changes."""
import copy
import tempfile
import unittest
from pathlib import Path

from parapv.io import file_hash, write_json
from parapv.prompt_layout import ELIGIBILITY_HASHES, RELOCATION_HASHES, compatible_configuration


class PromptLayoutTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'config.json'
        package = Path(__file__).resolve().parents[1]
        self.saved = {
            'prompt': 'Unchanged instructions.',
            'rubric_file': str(package / 'judgment_prompts/paraphrase.txt'),
            'questions_file': str(package / 'annotation_prompts/particle.questions.json'),
            'cells': [{'template_file': str(package / 'generation_prompts/basic.txt')}],
            'implementation_sha256': {name: pair[0] for name, pair in RELOCATION_HASHES.items()},
        }
        self.expected = copy.deepcopy(self.saved)
        self.expected['rubric_file'] = str(package / 'prompts/judgment/paraphrase.txt')
        self.expected['questions_file'] = str(package / 'prompts/annotation/particle.questions.json')
        self.expected['cells'][0]['template_file'] = str(package / 'prompts/generation/basic.txt')
        self.expected['implementation_sha256'] = {name: pair[1] for name, pair in RELOCATION_HASHES.items()}
        write_json(self.path, self.saved)

    def test_relocation_preserves_saved_identity_and_file(self):
        before = file_hash(self.path)
        self.assertEqual(compatible_configuration(self.path, self.expected), self.saved)
        self.assertEqual(file_hash(self.path), before)

    def test_other_changes_still_require_new_configuration(self):
        for field in ('prompt', 'implementation_sha256', 'rubric_file'):
            changed = copy.deepcopy(self.expected)
            if field == 'implementation_sha256':
                changed[field]['prompts.py'] = 'unrecognized implementation'
            else:
                changed[field] += ' changed'
            with self.subTest(field=field):
                self.assertEqual(compatible_configuration(self.path, changed), changed)

    def test_new_runs_keep_current_paths_and_real_source_hashes(self):
        self.path.unlink()
        self.assertEqual(compatible_configuration(self.path, self.expected), self.expected)
        package = Path(__file__).resolve().parents[1]
        for name, (_, after) in RELOCATION_HASHES.items():
            after = ELIGIBILITY_HASHES.get(name, (None, after))[1]
            self.assertEqual(file_hash(package / name), after)

    def test_eligibility_change_preserves_generation_first_identity_across_layout_move(self):
        self.saved.update(pipeline='generation-first', stage='generation')
        self.expected.update(pipeline='generation-first', stage='generation')
        self.expected['implementation_sha256']['batch.py'] = ELIGIBILITY_HASHES['batch.py'][1]
        for stage in ('generation', 'judgment', 'repair'):
            for before in (RELOCATION_HASHES['batch.py'][0], ELIGIBILITY_HASHES['batch.py'][0]):
                with self.subTest(stage=stage, before=before):
                    self.saved['stage'] = self.expected['stage'] = stage
                    self.saved['implementation_sha256']['batch.py'] = before
                    write_json(self.path, self.saved)
                    signature = file_hash(self.path)
                    self.assertEqual(compatible_configuration(self.path, self.expected), self.saved)
                    self.assertEqual(file_hash(self.path), signature)

    def test_eligibility_compatibility_requires_all_other_bindings(self):
        self.saved.update(pipeline='generation-first', stage='generation', model='gpt-6.1-terra',
                          reasoning_effort='none', sources_sha256='sources', prepared_manifest_sha256='manifest',
                          generation_selection={'retained_sources': 1})
        self.expected.update({k: self.saved[k] for k in ('pipeline', 'stage', 'model', 'reasoning_effort',
                                                       'sources_sha256', 'prepared_manifest_sha256', 'generation_selection')})
        self.expected['implementation_sha256']['batch.py'] = ELIGIBILITY_HASHES['batch.py'][1]
        write_json(self.path, self.saved)
        for field in ('prompt', 'model', 'reasoning_effort', 'sources_sha256', 'prepared_manifest_sha256',
                      'generation_selection', 'implementation_sha256'):
            changed = copy.deepcopy(self.expected)
            if field == 'implementation_sha256':
                changed[field]['batch.py'] = 'unknown implementation'
            else:
                changed[field] = 'changed'
            with self.subTest(field=field):
                self.assertEqual(compatible_configuration(self.path, changed), changed)

    def test_eligibility_change_does_not_apply_to_other_pipelines(self):
        self.expected['implementation_sha256']['batch.py'] = ELIGIBILITY_HASHES['batch.py'][1]
        self.assertEqual(compatible_configuration(self.path, self.expected), self.expected)
