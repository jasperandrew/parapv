from __future__ import annotations

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from parapv import clients
from parapv.annotation import annotation_spec
from parapv.clients import JEV_ENDPOINT, JEV_MODEL, JevClient, validate_annotation
from parapv.io import append, digest, events, file_hash, lock, read_json, write_bytes, write_json, write_jsonl
from parapv.batch_materialize import materialize
from parapv.prepare import build_sources, load_prepared, pilot_ids, prepare, source_id
from parapv.workflow import configuration, execute, stage_directory, validate_events


def judgment(meaning=True, usable=True, confidence=.9, handling='retained'):
    return {'meaning_preserved': {'value': meaning}, 'reference_usable': {'value': usable},
            'pv_handling': {'value': handling}, 'uncalibrated_confidence': confidence}


def source(rid='set:train:1', text='They sat down.', target='sat down', lemma='sit down'):
    return {'record_id': rid, 'source_sentence': text, 'target_pv': target, 'target_pv_lemma': lemma,
            'reference_sentence': 'Historical corpus paraphrase.', 'orientation_status': 'reversed'}


def reference(row, text='They took a seat.', confidence=.9, model='gpt-6.1-terra'):
    return {'parent_record_id': row['record_id'], 'source_sentence': row['source_sentence'],
            'target_pv': row['target_pv'], 'target_pv_lemma': row['target_pv_lemma'],
            'selected_reference_sentence': text, 'generation_model': model,
            'final_source': 'terra_repair', 'repair_attempt': 2,
            'generation_config': {'reasoning_effort': 'none'}, 'jev_judgment': judgment(confidence=confidence)}


class FakeJudge:
    model, endpoint = JEV_MODEL, JEV_ENDPOINT

    def __init__(self, judgments=None, annotations=None):
        self.judgments, self.annotations = list(judgments or []), list(annotations or [])
        self.judge_calls, self.annotation_calls = [], []

    def judge(self, row, *, idempotency_key):
        self.judge_calls.append((copy.deepcopy(row), idempotency_key))
        result = self.judgments.pop(0) if self.judgments else judgment()
        if isinstance(result, BaseException):
            raise result
        return result

    def annotate(self, row, *, idempotency_key):
        self.annotation_calls.append((copy.deepcopy(row), idempotency_key))
        result = self.annotations.pop(0) if self.annotations else {'class': 'verb_particle', 'confidence': .8}
        if isinstance(result, BaseException):
            raise result
        return result


class ImportTests(unittest.TestCase):
    def test_exact_dedup_stable_ids_all_provenance(self):
        a, b = source(), source('set:test:2')
        b['provenance'] = {'perplexity': 900, 'annotation': {'src_set': 'acl', 'src_split': 'test'}}
        rows, _ = build_sources({'paws': [a], 'parasci': [b, source('set:test:3', 'They sat down. ')]}, {})
        self.assertEqual(len(rows), 2)
        shared = next(s for s in rows if s['source_sentence'] == a['source_sentence'])
        self.assertEqual(shared['source_id'], source_id(a['source_sentence']))
        self.assertEqual(shared['datasets'], ['parasci', 'paws'])
        self.assertEqual(len(shared['contributions']), 2)
        self.assertEqual(shared['contributions'][0]['record']['provenance']['perplexity'], 900)
        self.assertIsNone(shared['imported_reference'])
        self.assertEqual(shared['contributions'][1]['record']['orientation_status'], 'reversed')
        self.assertEqual(shared['contributions'][0]['released_strata'], {'acl': 'test'})

    def test_all_sources_and_matching_references_are_retained(self):
        a, b = source(), source('set:train:2', 'We sat down.')
        rows, removed = build_sources({'paws': [a, b]}, {'paws': [reference(a), reference(b)]})
        self.assertEqual(len(rows), 2)
        self.assertEqual(removed, [])
        self.assertTrue(all(row['imported_reference'] for row in rows))

    def test_conflicting_targets_stop(self):
        a, b = source(), source('other:all:1', target='sat', lemma='sit')
        with self.assertRaisesRegex(ValueError, 'target conflict'):
            build_sources({'paws': [a], 'magpie': [b]}, {})

    def test_highest_saved_judgment_confidence_and_ties(self):
        a, b = source('set:train:2'), source('set:train:1')
        low, high = reference(a, 'Low.', .5), reference(b, 'High.', .95)
        low['uncalibrated_confidence'] = 1.0  # Outer convenience field cannot override Jev.
        rows, _ = build_sources({'paws': [a, b]}, {'paws': [low, high]})
        self.assertEqual(rows[0]['imported_reference']['reference_sentence'], 'High.')
        self.assertEqual(len(rows[0]['accepted_alternatives']), 2)
        rows, _ = build_sources({'paws': [a, b]}, {'paws': [reference(a), reference(b)]})
        self.assertEqual(rows[0]['imported_reference']['original_record_id'], b['record_id'])
        # Dataset and reference text complete the deterministic tie ordering.
        rows, _ = build_sources({'paws': [a], 'magpie': [a]},
                                {'paws': [reference(a, 'A.')], 'magpie': [reference(a, 'Z.'), reference(a, 'B.')]})
        self.assertEqual(rows[0]['imported_reference']['reference_sentence'], 'B.')
        self.assertEqual(rows[0]['imported_reference']['dataset'], 'magpie')

    def test_original_references_excluded_even_with_high_confidence(self):
        a = source()
        corpus = reference(a, confidence=1)
        corpus['final_source'] = 'original'
        corpus['generation_model'] = None
        rows, _ = build_sources({'paws': [a]}, {'paws': [corpus]})
        self.assertIsNone(rows[0]['imported_reference'])

    def test_reuse_requires_correspondence_gpt_and_both_decisions(self):
        a = source()
        for change in ({'target_pv': 'wrong'}, {'source_sentence': 'Wrong source'},
                       {'generation_model': None}, {'jev_judgment': judgment(usable=False)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_sources({'paws': [a]}, {'paws': [{**reference(a), **change}]})

    def test_pilot_round_robin_deterministic_and_globally_unique(self):
        rows, _ = build_sources({'paws': [source(f'a:{split}:{i}', f'{split} {i} sat down.')
                                        for split in ('train', 'test') for i in range(10)]}, {})
        selected = pilot_ids(rows, size=4)
        reversed_selection = pilot_ids(list(reversed(rows)), size=4)
        self.assertEqual(selected, reversed_selection)
        self.assertEqual(len(set(selected)), 4)
        selected_rows = [s for s in rows if s['source_id'] in selected]
        self.assertEqual(sum(s['source_sentence'].startswith('train') for s in selected_rows), 2)


def use_legacy_judgment_questions(test, folder):
    import shutil
    from unittest.mock import patch
    from parapv import rubric

    folder.mkdir()
    for name in ('paraphrase.txt', 'paraphrase.questions.json'):
        shutil.copyfile(rubric.PROMPT_DIRECTORY / name, folder / name)
    question_path = folder / 'paraphrase.questions.json'
    questions = read_json(question_path)
    questions['reference_usable'] = {
        'type': 'noul', 'instructions': 'Is the reference grammatical, intelligible English that is usable on its own?'}
    write_json(question_path, questions)
    override = patch.object(rubric, 'PROMPT_DIRECTORY', folder)
    override.start()
    test.addCleanup(override.stop)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        use_legacy_judgment_questions(self, self.root / 'legacy-judgment-prompts')
        self.work = self.root / 'work'
        self.generator = Mock(return_value=('They took a seat.', 'response-1', {'tokens': 4}))
        self.judge = FakeJudge()
        self.make_pool([source()])

    def make_pool(self, rows, refs=None, dataset='paws'):
        pool, ref = self.root / 'pool.jsonl', self.root / 'refs.jsonl'
        write_jsonl(pool, rows)
        write_jsonl(ref, refs or [])
        # Each test calls this before creating run state; a fresh directory also enables replacement fixtures.
        self.work = self.root / f'work-{len(list(self.root.glob("work-*")))}'
        return prepare(self.work, pools={dataset: pool}, references={dataset: ref},
                       verify_counts=False)

    def execute(self, stage='annotation', **kwargs):
        return execute(self.work, stage, run=True,
                       judge_factory=lambda config: self.judge, **kwargs)

    def log(self, stage='annotation'):
        return events(stage_directory(self.work, stage) / 'attempts.jsonl')

    def test_annotation_only_receives_target_and_source(self):
        self.execute('annotation')
        payload = self.judge.annotation_calls[0][0]
        self.assertEqual(payload, {'source_sentence': 'They sat down.', 'target_pv': 'sat down', 'target_pv_lemma': 'sit down'})
        self.generator.assert_not_called()
        self.assertFalse(self.judge.judge_calls)
        # The rendered state excludes extra supplied references, labels, and parser fields too.
        rendered = clients.annotation_state({**payload, 'reference_sentence': 'SECRET', 'provenance': {'label': 'SECRET'}})
        self.assertNotIn('SECRET', rendered)
        self.assertEqual(rendered, annotation_spec()['rubric'].format_map(payload))

    def test_all_annotation_classes_and_valid_unclear_terminal(self):
        for label, expected in [('verb_particle', True), ('verb_preposition', False), ('other', False), ('unclear', None)]:
            with self.subTest(label=label):
                self.assertIs(validate_annotation({'class': label})['is_true_pv'], expected)
        self.judge.annotations = [{'class': 'unclear', 'confidence': .4, 'raw': {'answer': 'unclear'}}]
        self.assertEqual(self.execute('annotation')['annotated'], 1)
        self.execute('annotation')
        self.assertEqual(len(self.judge.annotation_calls), 1)
        materialize(self.work)
        row = events(self.work / 'exports/source-annotations.jsonl')[0]
        self.assertIsNone(row['source_pv_annotation']['is_true_pv'])
        self.assertEqual(row['source_pv_annotation']['status'], 'completed')
        self.assertEqual(row['source_pv_annotation']['raw'], {'answer': 'unclear'})

    def test_annotation_errors_retry_same_request_and_preserve_failure(self):
        self.judge.annotations = [RuntimeError('down'), {'class': 'other'}]
        self.assertEqual(self.execute('annotation')['unresolved_errors'], 1)
        materialize(self.work)
        failed = events(self.work / 'exports/source-annotations.jsonl')[0]['source_pv_annotation']
        self.assertEqual(failed['status'], 'failed')
        self.assertEqual(self.execute('annotation')['annotated'], 1)
        self.assertEqual(self.judge.annotation_calls[0], self.judge.annotation_calls[1])

    def test_snapshots_preserved_and_preparation_idempotent(self):
        snap = self.work / 'prepared/snapshots/pool-paws.jsonl'
        self.assertEqual(snap.read_bytes(), (self.root / 'pool.jsonl').read_bytes())
        previous = file_hash(self.work / 'prepared/sources.jsonl')
        prepare(self.work, pools={'paws': self.root / 'pool.jsonl'}, references={'paws': self.root / 'refs.jsonl'},
                verify_counts=False)
        self.assertEqual(previous, file_hash(self.work / 'prepared/sources.jsonl'))

    def test_annotation_pilot_to_full_and_invalid_response_retry(self):
        self.make_pool([source(f's:train:{i}', f'Person {i} sat down.') for i in range(101)])
        self.judge.annotations = [{'class': 'invalid'}]
        first = self.execute('annotation', scope='pilot')
        self.assertEqual(first['annotated'], 99)
        self.assertEqual(first['unresolved_errors'], 1)
        second = self.execute('annotation', scope='all')
        self.assertEqual(second['annotated'], 101)
        self.assertEqual(second['unresolved_errors'], 0)
        self.assertEqual(len(self.judge.annotation_calls), 102)
        materialize(self.work)
        self.assertTrue(all(row['source_pv_annotation']['status'] == 'completed'
                            for row in events(self.work / 'exports/source-annotations.jsonl')))

    def test_target_conflict_diagnostics_and_unchanged_inputs(self):
        pool = self.root / 'conflict.jsonl'
        write_jsonl(pool, [source(), source('s:test:2', target='bad target')])
        old_hash = file_hash(pool)
        work = self.root / 'conflict-work'
        with self.assertRaisesRegex(ValueError, 'target conflict'):
            prepare(work, pools={'paws': pool}, references={}, verify_counts=False)
        self.assertIn('target conflict', read_json(work / 'prepared/diagnostics.json')['error'])
        self.assertFalse((work / 'prepared/sources.jsonl').exists())
        self.assertEqual(file_hash(pool), old_hash)


class PersistenceAndAdapterTests(unittest.TestCase):
    def test_torn_tail_is_archived_and_only_writer_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'events.jsonl'
            write_bytes(path, b'{"ok": true}\n{"tor')
            with self.assertRaisesRegex(ValueError, 'invalid log'):
                events(path)
            self.assertEqual(events(path, recover=True), [{'ok': True}])
            self.assertEqual(path.read_bytes(), b'{"ok": true}\n')
            self.assertEqual(next(Path(tmp).glob('*.interrupted-*')).read_bytes(), b'{"tor')
            write_bytes(path, b'{"ok": true}')
            events(path, recover=True)
            append(path, {'next': 1})
            self.assertEqual(len(events(path)), 2)

    def test_middle_corruption_not_repaired(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'events.jsonl'
            write_bytes(path, b'broken\n{"ok": true}\n')
            with self.assertRaises(ValueError):
                events(path, recover=True)

    def test_writer_lock_and_independent_shared_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            with lock(tmp):
                with self.assertRaisesRegex(ValueError, 'another process'):
                    with lock(tmp):
                        self.fail('second writer entered')
            with lock(tmp, shared=True), lock(tmp, shared=True):
                pass

    def test_generation_adapter_exact_source_only_input(self):
        response = SimpleNamespace(output_text=' A paraphrase. ', id='r', usage=None)
        fake_client = SimpleNamespace(responses=SimpleNamespace(create=Mock(return_value=response)))
        with patch.dict('sys.modules', {'openai': SimpleNamespace(OpenAI=lambda: fake_client)}), patch.object(clients, 'load_env'):
            result = clients.generate_candidate('gpt-6.1-terra', 'Exact source.\n', 'none')
        self.assertEqual(result, ('A paraphrase.', 'r', None))
        fake_client.responses.create.assert_called_once_with(
            model='gpt-6.1-terra', input=clients.PROMPT + '\n\nExact source.\n', reasoning={'effort': 'none'})

    def test_jev_choice_raw_usage_and_boolean_adapter(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        use_legacy_judgment_questions(self, Path(temp.name) / 'legacy-judgment-prompts')
        client = JevClient('fake')
        client.request = Mock(return_value={'answers': {'source_construction': {
            'choice': 'verb_preposition', 'probabilities': {'verb_preposition': .83, 'unclear': .17}}}, 'usage': {'tokens': 10}})
        annotation = client.annotate(source(), idempotency_key='key')
        self.assertFalse(annotation['is_true_pv'])
        self.assertIsNone(annotation['confidence'])
        self.assertEqual(annotation['selected_option_probability'], .83)
        self.assertEqual(annotation['usage'], {'tokens': 10})
        self.assertEqual(client.request.call_args.args[1], annotation_spec()['questions'])
        client.request = Mock(return_value={'answers': {
            'meaning_preserved': {'noul': .8}, 'reference_usable': {'noul': .95},
            'pv_handling': {'choice': 'retained', 'probabilities': {'retained': .7}}}})
        decision = client.judge({**source(), 'reference_sentence': 'Reference.'}, idempotency_key='key')
        self.assertEqual(decision['uncalibrated_confidence'], .7)
        self.assertTrue(decision['meaning_preserved']['value'])
        self.assertFalse(decision['task_eligible'])

    def test_cli_preview_default(self):
        from parapv.__main__ import main
        with patch('parapv.__main__.execute', return_value={'preview': True}) as run, patch('builtins.print'):
            self.assertEqual(main(['generate']), 0)
        self.assertFalse(run.call_args.kwargs['run'])
        self.assertEqual(run.call_args.kwargs['scope'], 'pilot')


if __name__ == '__main__':
    unittest.main()
