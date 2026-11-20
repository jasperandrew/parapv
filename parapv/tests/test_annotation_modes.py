"""Mode-specific inputs, durable state, exports, and sampling without paid calls."""
import copy
import json
import shutil
import unittest
from unittest.mock import Mock, patch

from parapv import clients
from parapv import annotation as annotation_module
from parapv.annotation import annotation_payload, annotation_spec, format_annotation, head_target, particle_targets
from parapv.io import digest, events, file_hash, read_json
from parapv.materialize import materialize
from parapv.prepare import load_prepared
from parapv.tests import test_parapv as fixtures
from parapv.workflow import configuration, execute, stage_directory, validate_events


class TargetTests(unittest.TestCase):
    def test_particle_input_keeps_head_and_word_separate(self):
        sentence = 'We take in our analysis the values as free parameters.\n'
        row = {**fixtures.source(text=sentence, target='take in', lemma='take in'), 'secret': 'HIDDEN'}
        payload = annotation_payload(row, 'particle')
        self.assertEqual(payload, {'source_sentence': sentence, 'target_head': 'take', 'target_head_start': 3, 'target_word': 'in', 'target_word_start': 8})
        self.assertNotIn('target_pv', payload)
        self.assertNotIn('target_pv_lemma', payload)
        rendered = clients.annotation_state(row, 'particle')
        rubric = annotation_spec('particle')['rubric']
        self.assertEqual(rendered, rubric.format_map(payload))
        self.assertIn(sentence, rendered)
        self.assertNotIn('HIDDEN', rendered)
        self.assertEqual(annotation_payload(payload, 'particle'), payload)

    def test_full_construction_preserves_existing_payload(self):
        row = fixtures.source()
        self.assertEqual(annotation_payload(row, 'full-construction'), clients.paraphrase_payload(row))
        self.assertEqual(clients.annotation_state(row), clients.annotation_state(row, 'full-construction'))

    def test_template_substitution_preserves_source_braces_and_unicode(self):
        sentence = 'They took {x} up.\nα stays unchanged.'
        row = fixtures.source(text=sentence, target='took up', lemma='take up')
        rubric = 'Classify {target_word!r} relative to {target_head!r}:\n{source_sentence}\nLiteral: {{example}}'
        rendered = clients.annotation_state(row, 'particle', rubric=rubric)
        self.assertEqual(rendered, "Classify 'up' relative to 'took':\n" + sentence + '\nLiteral: {example}')
        self.assertNotIn('"source_sentence":', rendered)

    def test_full_template_can_place_all_fields_inline(self):
        row = fixtures.source()
        rubric = '{target_pv} ({target_pv_lemma}) occurs in: {source_sentence}'
        self.assertEqual(clients.annotation_state(row, rubric=rubric),
                         'sat down (sit down) occurs in: They sat down.')

    def test_invalid_template_fields_and_braces_are_rejected(self):
        payload = annotation_payload(fixtures.source(), 'particle')
        for rubric in ('{source_sentence} {target_pv}', '{target_head}', '{source_sentence}',
                       '{source_sentence} {target_head} {unknown}', '{source_sentence} {target_head'):
            with self.subTest(rubric=rubric), self.assertRaisesRegex(ValueError, 'annotation template'):
                format_annotation(rubric, payload, 'particle')

    def test_saved_occurrence_offsets_take_precedence(self):
        sentence = 'They took up painting and later took up dancing.'
        second = sentence.rindex('took')
        row = fixtures.source(text=sentence, target='took up', lemma='take up')
        row['contributions'] = [{'record': {'provenance': {'selection': {'head_span': [second, second + 4]}}}}]
        self.assertEqual(head_target(row)['span'], [second, second + 4])
        self.assertEqual(annotation_payload(row, 'particle')['target_head_start'], second)
        row['contributions'][0]['record']['provenance'] = {'annotation': {'position': [second, second + 7]}}
        self.assertEqual(head_target(row)['span'], [second, second + 4])

    def test_particle_word_mapping_uses_saved_offsets_and_handles_multiple_words(self):
        text = 'They set down a note and set it down.'
        start, word_start = text.rindex('set'), text.rindex('down')
        row = fixtures.source(text=text, target='set down', lemma='set down')
        row['contributions'] = [{'record': {'provenance': {'selection': {
            'head_span': [start, start + 3], 'particle_span': [word_start, word_start + 4]}}}}]
        result = annotation_payload(row, 'particle')
        self.assertEqual(result['target_head_start'], start)
        self.assertEqual(result['target_word_start'], word_start)
        self.assertEqual(particle_targets(row)['word']['mapping_method'], 'saved_offset')
        for text, target, expected in [('Have you got it on?', 'got it on', 'on'),
                                       ('They get on with it.', 'get on with', 'on'),
                                       ('It broke-up.', 'broke up', 'up'),
                                       ('The film This Way Up was nominated.', 'nominated Up', 'Up')]:
            with self.subTest(text=text):
                result = annotation_payload(fixtures.source(text=text, target=target), 'particle')
                self.assertEqual(result['target_word'], expected)
                self.assertEqual(result['target_word_start'], text.index(expected))

    def test_invalid_target_word_index_is_rejected(self):
        payload = annotation_payload(fixtures.source(), 'particle')
        for start in (-1, 0, 100, True, '9'):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, 'target_word'):
                annotation_payload({**payload, 'target_word_start': start}, 'particle')

    def test_separated_repeated_hyphenated_and_three_word_targets(self):
        sentence = 'He sold it back and later sold it on to a goldsmith.'
        row = fixtures.source(text=sentence, target='sold on', lemma='sell on')
        self.assertEqual(head_target(row)['span'][0], sentence.rindex('sold'))
        repeated = fixtures.source(text='They set up and later set up.', target='set up', lemma='set up')
        mapped = head_target(repeated)
        self.assertTrue(mapped['ambiguous'])
        self.assertEqual(mapped['span'][0], 5)
        self.assertEqual(len(mapped['candidate_spans']), 2)
        for text, target, expected in [('It broke-up.', 'broke up', 'broke'),
                                       ('We got it on.', 'got it on', 'got'),
                                       ('It is susceptible to mildew down.', 'mildew down', 'mildew')]:
            with self.subTest(text=text):
                result = annotation_payload(fixtures.source(text=text, target=target), 'particle')
                self.assertEqual(result['target_head'], expected)
                start = result['target_head_start']
                self.assertEqual(text[start:start + len(expected)], expected)

    def test_paid_adapter_uses_configured_mode(self):
        client = clients.JevClient('fake', annotation_mode='particle')
        client.request = Mock(return_value={'answers': {'source_construction': {
            'choice': 'verb_particle', 'confidence': .8, 'probabilities': {'verb_particle': .85}}}})
        row = fixtures.source()
        payload = annotation_payload(row, 'particle')
        client.annotate(payload, idempotency_key='test')
        self.assertEqual(client.request.call_args.args[0], clients.annotation_state(row, 'particle'))
        config = {'jev_model': clients.JEV_MODEL, 'jev_endpoint': clients.JEV_ENDPOINT, 'annotation_mode': 'particle'}
        with patch.object(clients, 'load_env'), patch.dict('os.environ', {'JEV_API_KEY': 'fake'}):
            self.assertEqual(clients.make_judge(config).annotation_mode, 'particle')

    def test_invalid_mode_and_invalid_head_start_fail(self):
        with self.assertRaisesRegex(ValueError, 'unknown annotation mode'):
            annotation_payload(fixtures.source(), 'invalid')
        for start in (0, -1, 100, True, '5', [5, 8]):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, 'matching source character start index'):
                annotation_payload({'source_sentence': 'They sat down.', 'target_head': 'sat',
                                    'target_head_start': start, 'target_word': 'down', 'target_word_start': 9}, 'particle')


class AnnotationModeTests(unittest.TestCase):
    setUp = fixtures.WorkflowTests.setUp
    make_pool = fixtures.WorkflowTests.make_pool
    execute = fixtures.WorkflowTests.execute

    def test_mode_prompts_are_independent_and_client_uses_bound_snapshot(self):
        folder = self.root / 'prompts'
        folder.mkdir()
        for path in annotation_module.PROMPT_DIRECTORY.iterdir():
            shutil.copyfile(path, folder / path.name)
        with patch.object(annotation_module, 'PROMPT_DIRECTORY', folder):
            full_before = configuration(self.work, 'annotation')
            head_before = configuration(self.work, 'annotation', annotation_mode='particle')
            (folder / 'particle.txt').write_text('Custom head prompt.\n{source_sentence}\nHead: {target_head}\nWord: {target_word}')
            questions_path = folder / 'particle.questions.json'
            questions = json.loads(questions_path.read_text())
            questions['source_construction']['instructions'] = 'Custom head question?'
            questions_path.write_text(json.dumps(questions))
            head_after = configuration(self.work, 'annotation', annotation_mode='particle')
            self.assertEqual(configuration(self.work, 'annotation'), full_before)
            self.assertNotEqual(head_before['rubric_sha256'], head_after['rubric_sha256'])
            self.assertNotEqual(head_before['questions_sha256'], head_after['questions_sha256'])
            with patch.object(clients, 'load_env'), patch.dict('os.environ', {'JEV_API_KEY': 'fake'}):
                client = clients.make_judge(head_after)
            # Editing a file during a run must not alter an already bound request.
            (folder / 'particle.txt').write_text('A later revision.\n{source_sentence}\nHead: {target_head}\nWord: {target_word}')
            client.request = Mock(return_value={'answers': {'source_construction': {
                'choice': 'verb_particle', 'confidence': .8, 'probabilities': {'verb_particle': .85}}}})
            client.annotate(annotation_payload(fixtures.source(), 'particle'), idempotency_key='test')
            state, sent_questions, _ = client.request.call_args.args
            self.assertEqual(state, 'Custom head prompt.\nThey sat down.\nHead: sat\nWord: down')
            self.assertEqual(sent_questions['source_construction']['instructions'], 'Custom head question?')

    def test_invalid_question_file_fails_before_client_or_paid_state(self):
        folder = self.root / 'prompts'
        folder.mkdir()
        (folder / 'particle.txt').write_text('Custom head prompt.\n{source_sentence}\nHead: {target_head}\nWord: {target_word}')
        questions_path = folder / 'particle.questions.json'
        factory = Mock()
        with patch.object(annotation_module, 'PROMPT_DIRECTORY', folder):
            for bad in ([], {'source_construction': 'not an object'}, {'source_construction': {'type': 'choice'}}):
                questions_path.write_text(json.dumps(bad))
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    execute(self.work, 'annotation', annotation_mode='particle', run=True, judge_factory=factory)
        factory.assert_not_called()
        self.assertFalse((stage_directory(self.work, 'annotation', annotation_mode='particle') / 'config.json').exists())

    def test_invalid_template_file_fails_before_client_or_paid_state(self):
        folder = self.root / 'prompts'
        folder.mkdir()
        shutil.copyfile(annotation_module.PROMPT_DIRECTORY / 'particle.questions.json',
                        folder / 'particle.questions.json')
        (folder / 'particle.txt').write_text('Wrong mode: {source_sentence} {target_pv}')
        factory = Mock()
        with patch.object(annotation_module, 'PROMPT_DIRECTORY', folder), \
                self.assertRaisesRegex(ValueError, 'unknown placeholders'):
            execute(self.work, 'annotation', annotation_mode='particle', run=True, judge_factory=factory)
        factory.assert_not_called()
        self.assertFalse((stage_directory(self.work, 'annotation', annotation_mode='particle') / 'config.json').exists())

    def test_modes_have_independent_logs_keys_and_resume(self):
        row = fixtures.source()
        full = self.execute('annotation')
        head = self.execute('annotation', annotation_mode='particle')
        self.assertEqual((full['annotated'], head['annotated']), (1, 1))
        full_payload, full_key = self.judge.annotation_calls[0]
        head_payload, head_key = self.judge.annotation_calls[1]
        self.assertEqual(full_payload, clients.paraphrase_payload(row))
        self.assertEqual(head_payload, annotation_payload(row, 'particle'))
        self.assertNotEqual(full_key, head_key)
        for mode in ('particle', 'full-construction'):
            self.execute('annotation', annotation_mode=mode)
            directory = stage_directory(self.work, 'annotation', annotation_mode=mode)
            self.assertEqual(read_json(directory / 'config.json')['annotation_mode'], mode)
            event = events(directory / 'attempts.jsonl')[0]
            self.assertEqual(event['annotation_mode'], mode)
            self.assertEqual(event['request_payload_sha256'], digest(event['request_payload']))
        self.assertEqual(len(self.judge.annotation_calls), 2)
        self.generator.assert_not_called()

    def test_resume_after_compatible_helper_edit_keeps_config_and_skips_saved_sources(self):
        self.make_pool([fixtures.source('s:train:1'), fixtures.source('s:train:2', 'We sat down.')])
        self.execute('annotation', scope='all', limit=1)
        directory = stage_directory(self.work, 'annotation')
        config_hash = file_hash(directory / 'config.json')
        saved_event = events(directory / 'attempts.jsonl')[0]
        actual_hash = file_hash

        def changed_hash(path):
            return ('changed-helper-implementation'
                    if str(path).endswith(('/workflow.py', '/prompts.py')) else actual_hash(path))

        with patch('parapv.workflow.file_hash', side_effect=changed_hash):
            preview = execute(self.work, 'annotation', scope='all', limit=2)
            self.assertTrue(preview['resumed_with_implementation_change'])
            self.assertEqual(preview['selected_pending_count'], 1)
            report = self.execute('annotation', scope='all', limit=2)
        self.assertEqual(report['annotated'], 2)
        self.assertEqual(report['selected_pending_count'], 0)
        self.assertEqual(len(self.judge.annotation_calls), 2)
        self.assertEqual(file_hash(directory / 'config.json'), config_hash)
        log = events(directory / 'attempts.jsonl')
        self.assertEqual(log[0], saved_event)
        self.assertEqual(log[0]['configuration_sha256'], log[1]['configuration_sha256'])
        self.assertEqual(log[1]['implementation_sha256']['workflow.py'], 'changed-helper-implementation')
        self.assertEqual(log[1]['implementation_sha256']['prompts.py'], 'changed-helper-implementation')
        self.assertEqual(events(directory / 'scopes.jsonl')[-1]['implementation_sha256']['workflow.py'],
                         'changed-helper-implementation')

    def test_resume_still_rejects_adapter_or_saved_payload_changes(self):
        self.execute('annotation')
        actual_hash = file_hash

        def changed_adapter(path):
            return 'changed-adapter' if str(path).endswith('/clients.py') else actual_hash(path)

        with patch('parapv.workflow.file_hash', side_effect=changed_adapter), \
                self.assertRaisesRegex(ValueError, 'incompatible configuration'):
            self.execute('annotation')
        original_payload = annotation_payload

        def changed_payload(source, mode):
            result = original_payload(source, mode)
            return {**result, 'target_pv': 'different target'} if 'source_id' in source else result

        with patch('parapv.workflow.annotation_payload', side_effect=changed_payload), \
                self.assertRaisesRegex(ValueError, 'saved annotation input changed'):
            self.execute('annotation')
        self.assertEqual(len(self.judge.annotation_calls), 1)

    def test_historical_full_run_can_be_exported_without_rebinding(self):
        folder = self.root / 'prompts'
        folder.mkdir()
        for path in annotation_module.PROMPT_DIRECTORY.iterdir():
            shutil.copyfile(path, folder / path.name)
        with patch.object(annotation_module, 'PROMPT_DIRECTORY', folder):
            self.execute('annotation')
            path = stage_directory(self.work, 'annotation') / 'config.json'
            before = file_hash(path)
            rubric = folder / 'full-construction.txt'
            rubric.write_text(rubric.read_text() + '\nA later prompt revision.')
            with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
                self.execute('annotation')
            report = materialize(self.work, annotation_mode='particle')
            self.assertEqual(report['costs']['saved_requests'], 1)
            materialize(self.work)
            annotation = events(self.work / 'exports/source-annotations.jsonl')[0]['source_pv_annotation']
            self.assertEqual(annotation['class'], 'verb_particle')
            self.assertEqual(file_hash(path), before)

    def test_identical_pilots_and_limits_in_both_modes(self):
        self.make_pool([fixtures.source(f's:train:{i}', f'Person {i} sat down.') for i in range(5)])
        for mode in ('particle', 'full-construction'):
            preview = execute(self.work, 'annotation', scope='all', annotation_mode=mode, limit=2)
            self.assertEqual(preview['selected_count'], 2)
            self.assertEqual(preview['network_calls'], 0)
            self.execute('annotation', scope='all', annotation_mode=mode, limit=2)
        paths = [stage_directory(self.work, 'annotation', annotation_mode=mode) for mode in ('particle', 'full-construction')]
        ids = [[e['source_id'] for e in events(path / 'attempts.jsonl')] for path in paths]
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(ids[0], [s['source_id'] for s in load_prepared(self.work)[:2]])
        for mode in ('particle', 'full-construction'):
            self.assertEqual(self.execute('annotation', scope='all', annotation_mode=mode)['annotated'], 5)
        self.assertEqual(len(self.judge.annotation_calls), 10)
        with self.assertRaisesRegex(ValueError, 'positive integer'):
            execute(self.work, 'annotation', limit=0)

    def test_materialize_selects_one_mode_and_counts_costs_for_both(self):
        row = fixtures.source()
        self.make_pool([row], [fixtures.reference(row)])
        self.judge.annotations = [
            {'class': 'verb_particle', 'confidence': .9, 'usage': {'input_tokens': 600}},
            {'class': 'verb_preposition', 'confidence': .8, 'usage': {'input_tokens': 500}},
        ]
        self.execute('annotation')
        self.execute('annotation', annotation_mode='particle')
        for mode, label in [('full-construction', 'verb_particle'), ('particle', 'verb_preposition')]:
            report = materialize(self.work, annotation_mode=mode)
            self.assertEqual(report['accepted'], 1)
            self.assertEqual(report['annotation_mode'], mode)
            self.assertEqual(report['attempt_logs_sha256']['annotation'], file_hash(
                stage_directory(self.work, 'annotation', annotation_mode=mode) / 'attempts.jsonl'))
            self.assertEqual(report['source_pv_distribution']['classes'][label], 1)
            annotation = events(self.work / 'exports/accepted.jsonl')[0]['source_pv_annotation']
            self.assertEqual(annotation['class'], label)
            self.assertEqual(annotation['annotation_mode'], mode)
            self.assertEqual(report['costs']['saved_requests'], 2)
            groups = report['costs']['phases']
            self.assertEqual({g['annotation_mode'] for g in groups}, {'particle', 'full-construction'})
            projected_tokens = 600 if mode == 'full-construction' else 500
            self.assertAlmostEqual(report['costs']['full_workflow_forecast']['annotation_usd'],
                                   projected_tokens * .66 / 1e6)
        for mode in ('particle', 'full-construction'):
            annotation = events(self.work / 'exports/annotations' / mode / 'source-annotations.jsonl')[0]
            self.assertEqual(annotation['source_pv_annotation']['annotation_mode'], mode)

    def test_cross_mode_and_extra_payload_fields_are_rejected(self):
        self.execute('annotation', annotation_mode='particle')
        directory = stage_directory(self.work, 'annotation', annotation_mode='particle')
        log = events(directory / 'attempts.jsonl')
        config = configuration(self.work, 'annotation', annotation_mode='particle')
        sid = log[0]['source_id']
        for extra in (False, True):
            altered = copy.deepcopy(log)
            if extra:
                altered[0]['request_payload']['target_pv'] = 'sat down'
                altered[0]['request_payload_sha256'] = digest(altered[0]['request_payload'])
            else:
                altered[0]['annotation_mode'] = 'full-construction'
            with self.assertRaisesRegex(ValueError, 'annotation mode or request payload'):
                validate_events(altered, {sid}, config)


if __name__ == '__main__':
    unittest.main()
