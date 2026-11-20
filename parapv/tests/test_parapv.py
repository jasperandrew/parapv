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
from parapv.materialize import materialize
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


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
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

    def execute(self, stage='primary', **kwargs):
        return execute(self.work, stage, run=True, generator=self.generator,
                       judge_factory=lambda config: self.judge, **kwargs)

    def log(self, stage='primary'):
        return events(stage_directory(self.work, stage) / 'attempts.jsonl')

    def test_preview_makes_no_calls_or_writes(self):
        before = sorted(str(p.relative_to(self.work)) for p in self.work.rglob('*'))
        result = execute(self.work, 'primary', generator=self.generator,
                         judge_factory=lambda c: self.fail('preview instantiated client'))
        self.assertTrue(result['preview'])
        self.assertEqual(result['network_calls'], 0)
        self.generator.assert_not_called()
        self.assertEqual(before, sorted(str(p.relative_to(self.work)) for p in self.work.rglob('*')))

    def test_source_only_generation_unchanged_acceptance_and_trace(self):
        self.judge.judgments = [judgment(confidence=.2, handling='head_only')]
        self.assertEqual(self.execute()['accepted'], 1)
        self.generator.assert_called_once_with('gpt-6.1-terra', 'They sat down.', 'none')
        payload = self.judge.judge_calls[0][0]
        self.assertEqual(set(payload), {'source_sentence', 'target_pv', 'target_pv_lemma', 'reference_sentence'})
        output = materialize(self.work)
        self.assertEqual(output['terra_acceptances'], 1)
        row = events(self.work / 'exports/accepted.jsonl')[0]
        self.assertTrue(row['review_flag'])
        self.assertEqual(row['generation_attempt'], 1)
        self.assertEqual(row['reference_trace']['response_id'], 'response-1')
        self.assertEqual(row['source_pv_annotation']['status'], 'missing')

    def test_imported_reference_skips_new_calls(self):
        a = source()
        self.make_pool([a], [reference(a, model='gpt-6.1-sol')])
        self.assertEqual(self.execute()['total'], 0)
        self.generator.assert_not_called()
        report = materialize(self.work)
        self.assertEqual(report['imported_references'], 1)
        row = events(self.work / 'exports/accepted.jsonl')[0]
        self.assertEqual(row['generation_stage'], 'imported')
        self.assertEqual(row['generation_model'], 'gpt-6.1-sol')
        self.assertEqual(row['generation_origin'], 'terra_repair')

    def test_independent_four_attempt_budgets_and_recovery_model(self):
        self.judge.judgments = [judgment(False)] * 8
        self.assertEqual(self.execute()['exhausted'], 1)
        self.assertEqual(self.execute('recovery')['exhausted'], 1)
        self.assertEqual(self.generator.call_count, 8)
        self.generator.assert_called_with('gpt-6.1-sol', 'They sat down.', 'medium')
        self.execute('recovery')
        self.assertEqual(self.generator.call_count, 8)
        for stage in ('primary', 'recovery'):
            self.assertEqual([e['attempt'] for e in self.log(stage) if e['status'] == 'completed'], [1, 2, 3, 4])
        report = materialize(self.work)
        self.assertEqual(report['remaining_failures'], 1)
        self.assertEqual(events(self.work / 'exports/unresolved.jsonl')[0]['resolution_status'], 'recovery_exhausted')

    def test_stop_at_first_acceptance_and_recovery_trace(self):
        self.judge.judgments = [judgment(False)] * 4 + [judgment(False), judgment()]
        self.execute()
        self.execute('recovery')
        self.assertEqual(self.generator.call_count, 6)
        report = materialize(self.work)
        self.assertEqual(report['sol_recoveries'], 1)
        row = events(self.work / 'exports/accepted.jsonl')[0]
        self.assertEqual(row['generation_stage'], 'recovery')
        self.assertEqual(row['generation_attempt'], 2)
        self.assertEqual(row['generation_config'], {'reasoning_effort': 'medium', 'prompt_style': 'normal'})

    def test_generation_errors_do_not_consume_attempts(self):
        self.generator.side_effect = [RuntimeError('outage'), ('Saved.', 'r', {})]
        first = self.execute()
        self.assertEqual(first['completed_attempts'], 0)
        self.assertEqual(first['unresolved_errors'], 1)
        self.assertEqual(self.execute()['accepted'], 1)
        self.assertEqual([e['attempt'] for e in self.log()], [1, 1, 1])

    def test_judge_retry_reuses_saved_candidate_and_idempotency_key(self):
        self.judge.judgments = [RuntimeError('outage'), judgment()]
        first = self.execute()
        self.assertEqual(first['completed_attempts'], 0)
        self.assertEqual(first['unresolved_errors'], 1)
        self.assertEqual(self.execute()['accepted'], 1)
        self.generator.assert_called_once()
        self.assertEqual(self.judge.judge_calls[0], self.judge.judge_calls[1])
        self.assertEqual([e['status'] for e in self.log()], ['generated', 'judge_error', 'completed'])

    def test_candidate_persisted_before_judge_and_interrupt_resume(self):
        original = self.judge.judge

        def interrupted(row, *, idempotency_key):
            self.assertEqual(self.log()[-1]['status'], 'generated')
            raise KeyboardInterrupt()

        self.judge.judge = interrupted
        with self.assertRaises(KeyboardInterrupt):
            self.execute()
        self.judge.judge = original
        self.execute()
        self.generator.assert_called_once()

    def test_recovery_requires_full_primary_including_service_errors(self):
        with self.assertRaisesRegex(ValueError, 'complete primary pool'):
            self.execute('recovery')
        self.judge.judgments = [RuntimeError('service error')]
        self.execute()
        with self.assertRaisesRegex(ValueError, 'service errors'):
            self.execute('recovery')
        self.assertFalse((self.work / 'recovery/queue.json').exists())

    def test_low_confidence_acceptance_never_triggers_recovery(self):
        self.judge.judgments = [judgment(confidence=.01)]
        self.execute()
        self.assertEqual(self.execute('recovery')['total'], 0)
        self.assertEqual(read_json(self.work / 'recovery/queue.json')['source_ids'], [])
        self.generator.assert_called_once()

    def test_frozen_recovery_queue_rejects_primary_changes(self):
        self.judge.judgments = [judgment(False)] * 4
        self.execute()
        self.execute('recovery')
        with (self.work / 'primary/attempts.jsonl').open('a') as f:
            f.write('\n')
        for action in (lambda: self.execute('recovery'), lambda: materialize(self.work), lambda: self.execute()):
            with self.assertRaisesRegex(ValueError, 'changed after recovery'):
                action()
        # The independent source-only annotation stage never reads primary decisions.
        self.assertEqual(self.execute('annotation')['annotated'], 1)

    def test_configuration_and_prepared_hash_protection(self):
        self.execute()
        with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
            self.execute(jev_model='another-model')
        path = self.work / 'prepared/sources.jsonl'
        with path.open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, 'prepared data changed'):
            self.execute()

    def test_log_without_manifest_and_conflicting_events_rejected(self):
        self.execute()
        config = read_json(self.work / 'primary/config.json')
        log = self.log()
        sid = log[0]['source_id']
        with self.assertRaisesRegex(ValueError, 'terminal state'):
            validate_events(log + [log[-1]], {sid}, config)
        altered = copy.deepcopy(log)
        altered[-1]['candidate_reference_sentence'] = 'Changed'
        with self.assertRaisesRegex(ValueError, 'saved candidate'):
            validate_events(altered, {sid}, config)
        (self.work / 'primary/config.json').unlink()
        with self.assertRaisesRegex(ValueError, 'without a configuration'):
            self.execute()

    def test_pilot_to_full_resume_shares_budget(self):
        self.make_pool([source(f's:train:{i}', f'Person {i} sat down.') for i in range(102)])
        first = self.execute(scope='pilot')
        self.assertEqual(first['accepted'], 100)
        self.assertEqual(first['selected_count'], 100)
        second = self.execute(scope='all')
        self.assertEqual(second['accepted'], 102)
        self.assertEqual(self.generator.call_count, 102)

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

    def test_annotation_independent_from_acceptance_recovery_rank_and_review(self):
        a = source()
        self.make_pool([a], [reference(a, confidence=.8)])
        self.judge.annotations = [{'class': 'other', 'confidence': .01}]
        self.execute('annotation')
        report = materialize(self.work)
        self.assertEqual(report['accepted'], 1)
        row = events(self.work / 'exports/accepted.jsonl')[0]
        self.assertEqual(row['uncalibrated_confidence'], .8)
        self.assertFalse(row['review_flag'])
        self.assertFalse(row['source_pv_annotation']['is_true_pv'])
        self.assertEqual(self.execute('recovery')['total'], 0)

    def test_annotate_exhausted_sources_and_full_pool_exports(self):
        self.judge.judgments = [judgment(False)] * 4
        self.execute()
        self.execute('annotation')
        report = materialize(self.work)
        self.assertEqual(report['accepted'], 0)
        self.assertEqual(report['annotation_coverage'], {'completed': 1})
        self.assertEqual(len(events(self.work / 'exports/source-annotations.jsonl')), 1)
        self.assertEqual(events(self.work / 'exports/unresolved.jsonl')[0]['source_pv_annotation']['class'], 'verb_particle')

    def test_unique_source_exports_provenance_and_historical_attempts_do_not_spend_budget(self):
        a, b = source(), source('s:test:2')
        a['provenance'] = {'historical_attempts': [{'accepted': False}] * 20}
        self.make_pool([a, b])
        self.judge.judgments = [judgment(False)] * 4
        self.execute()
        self.assertEqual(self.generator.call_count, 4)
        report = materialize(self.work)
        self.assertEqual(report['unique_sources'], 1)
        self.assertEqual(report['original_records'], 2)
        unresolved = events(self.work / 'exports/unresolved.jsonl')
        self.assertEqual(len(unresolved), 1)
        self.assertEqual(len(unresolved[0]['contributions']), 2)
        self.assertEqual(unresolved[0]['source_pv_annotation']['status'], 'missing')

    def test_snapshots_preserved_and_preparation_idempotent(self):
        snap = self.work / 'prepared/snapshots/pool-paws.jsonl'
        self.assertEqual(snap.read_bytes(), (self.root / 'pool.jsonl').read_bytes())
        previous = file_hash(self.work / 'prepared/sources.jsonl')
        prepare(self.work, pools={'paws': self.root / 'pool.jsonl'}, references={'paws': self.root / 'refs.jsonl'},
                verify_counts=False)
        self.assertEqual(previous, file_hash(self.work / 'prepared/sources.jsonl'))

    def test_annotation_configuration_separate_from_primary(self):
        self.execute()
        self.execute('annotation')
        with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
            self.execute('annotation', jev_model='changed')
        self.execute()
        self.generator.assert_called_once()

    def test_recovery_preview_does_not_freeze_queue(self):
        self.judge.judgments = [judgment(False)] * 4
        self.execute()
        preview = execute(self.work, 'recovery')
        self.assertEqual(preview['selected_count'], 1)
        self.assertFalse((self.work / 'recovery/queue.json').exists())

    def test_mixed_pool_recovery_eligibility_and_import_priority(self):
        a, b, c = source(), source('s:train:2', 'We sat down.'), source('s:train:3', 'He sat down.')
        self.make_pool([a, b, c], [reference(a)])
        self.judge.judge = lambda row, **kw: judgment(meaning=row['source_sentence'] == b['source_sentence'])
        self.assertEqual(self.execute(scope='all')['exhausted'], 1)
        self.judge.judge = lambda row, **kw: judgment()
        self.execute('recovery', scope='all')
        queue = read_json(self.work / 'recovery/queue.json')
        self.assertEqual(queue['source_ids'], [source_id(c['source_sentence'])])
        report = materialize(self.work)
        self.assertEqual((report['imported_references'], report['terra_acceptances'], report['sol_recoveries']), (1, 1, 1))
        self.assertEqual(self.generator.call_count, 6)

    def test_recovery_pilot_to_full_and_frozen_queue_tamper(self):
        self.make_pool([source(f's:train:{i}', f'Person {i} sat down.') for i in range(101)])
        self.judge.judge = lambda row, **kw: judgment(False)
        self.execute(scope='all')
        self.judge.judge = lambda row, **kw: judgment()
        self.assertEqual(self.execute('recovery', scope='pilot')['accepted'], 100)
        frozen = file_hash(self.work / 'recovery/queue.json')
        self.assertEqual(self.execute('recovery', scope='all')['accepted'], 101)
        self.assertEqual(file_hash(self.work / 'recovery/queue.json'), frozen)
        self.assertEqual(self.generator.call_count, 505)
        queue = read_json(self.work / 'recovery/queue.json')
        queue['source_ids'].pop()
        write_json(self.work / 'recovery/queue.json', queue)
        with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
            self.execute('recovery')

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
        self.assertEqual(materialize(self.work)['annotation_coverage'], {'completed': 101})

    def test_invalid_judgment_retries_same_candidate(self):
        self.judge.judgments = [{'meaning_preserved': {'value': 'yes'}}, judgment()]
        self.assertEqual(self.execute()['unresolved_errors'], 1)
        self.assertEqual(self.execute()['accepted'], 1)
        self.generator.assert_called_once()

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

    def test_changed_snapshot_rejected_even_if_sources_unchanged(self):
        snap = self.work / 'prepared/snapshots/pool-paws.jsonl'
        with snap.open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, 'prepared data changed'):
            materialize(self.work)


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
