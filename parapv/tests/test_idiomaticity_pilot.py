"""Offline human-review, persistence, accounting and diagnostic scoring checks."""
import copy
import csv
import itertools
import io
import re
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from parapv.experiments import idiomaticity as pilot
from parapv.clients import JEV_ENDPOINT, JEV_MODEL
from parapv.io import digest, events, file_hash, read_json, write_bytes, write_json, write_jsonl


class FakeJev:
    model, endpoint = JEV_MODEL, JEV_ENDPOINT

    def __init__(self, callback=None):
        self.calls = []
        self.callback = callback

    def request(self, state, questions, key):
        self.calls.append((state, copy.deepcopy(questions), key))
        if self.callback:
            return self.callback(state, questions, key)
        return response(.8)


def response(p, **overrides):
    return {'model': JEV_MODEL, 'answers': {pilot.QUESTION: {'noul': p}},
            'usage': {'input_tokens': 100, 'output_tokens': 2}, **overrides}


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.directory = self.work / 'jev-pilots/idiomaticity-v1'
        self.sources = []
        self.gold = {}
        forms = [('carried', 'carried'), ('holding', 'held'), ('put', 'put'), ('laid', 'laid'),
                 ('pulling', 'pulled'), ('pick', 'picked'), ('take', 'takes'), ('brings', 'brought'), ('bring', 'brought')]
        texts = []
        for (lemma, first, second), heads in zip(pilot.CANDIDATES, forms):
            texts.extend([(lemma, first, heads[0], True), (lemma, second, heads[1], False)])
        texts.extend((lemma, text, lemma.split()[0], False) for lemma, text in pilot.CONTROLS)
        for index, (lemma, text, head, gold) in enumerate(texts):
            particle = lemma.split()[1]
            h = re.search(r'\b' + head + r'\b', text, re.I).span()
            p = re.compile(r'\b' + particle + r'\b', re.I).search(text, h[1]).span()
            selection = {'head_span': list(h), 'particle_span': list(p), 'span_mapping_error': None}
            source = {'source_id': f'source-{index}', 'source_sentence': text, 'target_pv': head + ' ' + particle,
                      'target_pv_lemma': lemma, 'record_ids': [f'original-{index}'], 'datasets': ['fixture'],
                      'contributions': [{'record_id': f'original-{index}', 'dataset': 'fixture',
                                         'record': {'provenance': {'selection': selection}}}]}
            self.sources.append(source)
            self.gold[text] = gold
        prepared = self.work / 'prepared'
        write_jsonl(prepared / 'sources.jsonl', self.sources)
        write_json(prepared / 'manifest.json', {'files': {'sources.jsonl': file_hash(prepared / 'sources.jsonl')}, 'snapshots': {}})
        self.client = FakeJev()
        self.factory = Mock(side_effect=lambda c: self.client)
        self.ticks = itertools.count()

    def execute(self, **options):
        return pilot.execute_pilot(self.work, judge_factory=self.factory, clock=lambda: next(self.ticks), **options)

    def hashes(self, reports=True):
        return {str(p.relative_to(self.work)): file_hash(p) for p in self.work.rglob('*') if p.is_file()
                and (reports or 'reports' not in p.parts)}

    def reviewed(self):
        self.execute(prepare=True)
        base, items = pilot.load_candidates(self.directory)
        self.items = items
        rows = pilot.review_rows(items)
        for row in rows:
            row['meaning'] = 'idiomatic' if self.gold[row['source_sentence']] else 'compositional'
        self.save_review(rows)
        return rows

    def save_review(self, rows):
        write_bytes(self.directory / 'review.csv', pilot.csv_bytes(rows))

    def test_preview_and_prepare_are_unpaid_and_preview_has_no_writes(self):
        before = self.hashes()
        preview = self.execute()
        self.assertEqual(before, self.hashes())
        self.factory.assert_not_called()
        self.assertEqual(preview['successful_calls_after_review'], 60)
        self.assertEqual(preview['settings']['jev_model'], 'jev-1.13.0')
        self.assertEqual(preview['sample_request']['questions'][pilot.QUESTION]['type'], 'noul')
        self.execute(prepare=True)
        self.factory.assert_not_called()
        rows = list(csv.DictReader(io.StringIO((self.directory / 'review.csv').read_text())))
        self.assertEqual(list(rows[0]), pilot.REVIEW_FIELDS)
        self.assertNotIn('construction', rows[0])
        self.assertTrue(all(r['meaning'] == '' for r in rows))
        self.assertNotIn('Construction:', (self.directory / 'REVIEW.txt').read_text())
        base, items = pilot.load_candidates(self.directory)
        self.assertNotEqual([r['item_id'] for r in rows], [i['item_id'] for i in items])
        separated = next(i for i in items if i['source_sentence'].startswith('Robins'))
        request = pilot.request_for(base, separated)
        target = json.loads(request['state'].split('\n\n')[1])
        self.assertEqual(target['designated_words'], ['picked', 'up'])
        for hidden in ('group', 'pair_id', 'meaning', 'construction'):
            self.assertNotIn(hidden, target)
        self.assertEqual(items[0]['record_ids'], ['original-0'])
        self.assertEqual(items[0]['contributions'], self.sources[0]['contributions'])
        before = self.hashes()
        self.execute()
        self.execute(prepare=True)
        self.assertEqual(before, self.hashes())

    def test_unreviewed_run_and_invalid_reviews_never_create_client(self):
        with self.assertRaises(ValueError):
            self.execute(run=True)
        self.execute(prepare=True)
        with self.assertRaises(ValueError):
            self.execute(run=True)
        rows = self.reviewed()
        mutations = [lambda r: r.pop(), lambda r: r.append(r[0]),
                     lambda r: r[0].update(source_sentence='changed'),
                     lambda r: r[0].update(head_span='[0, 1]'),
                     lambda r: r[0].update(particle_span='[0, 1]'),
                     lambda r: r[0].update(meaning='unclear'),
                     lambda r: r[0].update(meaning='invalid')]
        for mutate in mutations:
            changed = copy.deepcopy(rows)
            mutate(changed)
            self.save_review(changed)
            with self.assertRaises(ValueError):
                self.execute(run=True)
        self.factory.assert_not_called()
        self.assertFalse((self.directory / 'manifest.json').exists())
        for row in rows:
            row['meaning'] = 'idiomatic'
        self.save_review(rows)
        with self.assertRaisesRegex(ValueError, 'semantic contrast'):
            self.execute(run=True)
        self.factory.assert_not_called()

    def test_full_run_keys_resume_frozen_labels_and_offline_reports(self):
        rows = self.reviewed()
        result = self.execute(run=True)
        self.assertEqual(result['successful_calls'], 60)
        keys = [call[2] for call in self.client.calls]
        self.assertEqual(len(set(keys)), 60)
        config, items = pilot.load_frozen(self.directory)
        self.assertEqual(config['order'], pilot.order_for(items))
        self.assertEqual(result['primary']['p_ge_0.5']['majority']['n'], 18)
        self.assertEqual(result['control']['p_ge_0.5']['majority']['n'], 2)
        self.assertEqual(result['primary']['p_ge_0.5']['majority']['accuracy'], .5)
        self.assertEqual(result['primary']['p_ge_0.5']['pairs']['both_correct'], 0)
        self.assertEqual(result['primary']['p_ge_0.5']['repeat_consistency']['fraction'], 1)
        self.assertEqual(result['accounting']['input_tokens_known'], 6000)
        self.assertAlmostEqual(result['accounting']['estimated_cost_usd'], 6000 * .66 / 1e6)
        self.execute(run=True)
        self.assertEqual(len(self.client.calls), 60)
        # Swapping both labels preserves a contrast, but must still fail the frozen-label check.
        pair = items[0]['pair_id']
        swapped_ids = {i['item_id'] for i in items if i['pair_id'] == pair}
        for row in rows:
            if row['item_id'] in swapped_ids:
                row['meaning'] = 'compositional' if row['meaning'] == 'idiomatic' else 'idiomatic'
        self.save_review(rows)
        with self.assertRaisesRegex(ValueError, 'frozen human labels'):
            self.execute(run=True)
        # Offline reporting trusts frozen labels, not the edited review or production inputs.
        before = self.hashes(reports=False)
        with patch.object(pilot, 'load_prepared', side_effect=AssertionError('offline')), patch.object(pilot, 'settings', side_effect=AssertionError('offline')):
            again = self.execute(report_only=True)
        self.assertEqual(result, again)
        self.assertEqual(before, self.hashes(reports=False))
        output = list(csv.DictReader(io.StringIO((self.directory / 'reports/items.csv').read_text())))
        self.assertEqual(len(output), 20)
        self.assertNotIn('construction', output[0])
        self.assertTrue(all(set(label) == {'meaning'} for label in config['labels'].values()))
        self.assertEqual(output[0]['p_yes_3'], '0.8')
        self.assertIn('Human–Jev disagreements', (self.directory / 'reports/report.md').read_text())

    def test_technical_retry_limits_reuse_keys_and_resume(self):
        self.reviewed()
        failed_key = []
        def fail_one(state, questions, key):
            if not failed_key:
                failed_key.append(key)
            if key == failed_key[0]:
                raise TimeoutError('technical error')
            return response(.4)
        self.client.callback = fail_one
        result = self.execute(run=True)
        self.assertEqual(result['successful_calls'], 59)
        self.assertEqual(len(self.client.calls), 62)
        self.assertEqual(sum(c[2] == failed_key[0] for c in self.client.calls), 3)
        self.assertEqual(result['accounting']['unpriced_responses'], 3)
        self.assertIsNone(result['accounting']['estimated_cost_usd'])
        self.client.callback = None
        result = self.execute(run=True)
        self.assertEqual(len(self.client.calls), 63)
        self.assertEqual(self.client.calls[-1][2], failed_key[0])
        self.assertEqual(result['successful_calls'], 60)
        log = events(self.directory / 'attempts.jsonl')
        self.assertEqual(log[-1]['attempt'], 4)

    def test_returned_usage_from_malformed_answer_is_accounted(self):
        self.reviewed()
        count = 0
        def once_bad(*args):
            nonlocal count
            count += 1
            return response('invalid' if count == 1 else .9)
        self.client.callback = once_bad
        result = self.execute(run=True)
        self.assertEqual(result['accounting']['input_tokens_known'], 6100)
        self.assertEqual(result['accounting']['unpriced_responses'], 0)
        self.assertEqual(self.client.calls[0][2], self.client.calls[1][2])
        self.assertEqual(result['accounting']['errors'], {'ValueError': 1})

    def test_interrupt_resume_and_torn_log(self):
        self.reviewed()
        self.client.callback = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            self.execute(run=True)
        first_key = self.client.calls[0][2]
        path = self.directory / 'attempts.jsonl'
        # Simulate a crash after a durable start and before saving its response.
        log = events(path)
        write_jsonl(path, log[:1])
        with path.open('ab') as handle:
            handle.write(b'{"torn')
        self.client.callback = None
        result = self.execute(run=True)
        self.assertEqual(result['accounting']['interrupted_requests'], 1)
        self.assertIsNone(result['accounting']['estimated_cost_usd'])
        self.assertEqual(self.client.calls[1][2], first_key)
        self.assertEqual(events(path)[1]['attempt'], 2)
        self.assertTrue(list(self.directory.glob('attempts.jsonl.interrupted-*')))

    def test_model_drift_stops_immediately_and_blocks_resume(self):
        self.reviewed()
        self.client.callback = lambda *a: response(.8, model='jev-1.14.0')
        with self.assertRaisesRegex(ValueError, 'model drift'):
            self.execute(run=True)
        self.assertEqual(len(self.client.calls), 1)
        with self.assertRaisesRegex(ValueError, 'saved model drift'):
            self.execute(run=True)
        self.assertEqual(len(self.client.calls), 1)
        result = self.execute(report_only=True)
        self.assertEqual(result['accounting']['input_tokens_known'], 100)
        self.assertEqual(result['successful_calls'], 0)

    def test_changed_settings_snapshots_and_logs_are_rejected(self):
        self.reviewed()
        with patch.object(pilot, 'PROMPT', 'changed prompt'):
            with self.assertRaisesRegex(ValueError, 'incompatible frozen settings'):
                self.execute(run=True)
        self.factory.assert_not_called()
        self.execute(run=True)
        config, items = pilot.load_frozen(self.directory)
        log = events(self.directory / 'attempts.jsonl')
        for field, value in [('idempotency_key', 'wrong'), ('request', {}), ('endpoint', 'wrong'),
                             ('attempt', 8), ('configuration_sha256', 'wrong')]:
            changed = copy.deepcopy(log)
            changed[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                pilot.replay(config, items, changed)
        for field, value in [('usage', {}), ('resolved_model', 'wrong'), ('probability_yes', .1), ('duration_seconds', -1)]:
            changed = copy.deepcopy(log)
            changed[1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                pilot.replay(config, items, changed)
        write_json(self.directory / 'config.json', {**config, 'labels': {}})
        with self.assertRaisesRegex(ValueError, 'frozen pilot changed'):
            self.execute(report_only=True)

    def test_unique_occurrences_and_replacement_review_workflow(self):
        rows = self.reviewed()
        preview = self.execute()
        specs = preview['candidate_spec']
        self.assertEqual(pilot.candidates(self.work, specs), self.items)
        changed = copy.deepcopy(specs)
        changed[0]['particle_span'] = [0, 1]
        with self.assertRaises(ValueError):
            self.execute(candidate_spec=changed)
        other = pilot.execute_pilot(self.work, name='replacement-v2', prepare=True, candidate_spec=specs)
        self.assertTrue(other['review_required'])
        self.assertTrue(all(r['meaning'] == '' for r in csv.DictReader(io.StringIO((self.work / 'jev-pilots/replacement-v2/review.csv').read_text()))))
        with self.assertRaises(ValueError):
            pilot.pilot_directory(self.work, '../escape')
        with self.assertRaises(ValueError):
            self.execute(run=True, prepare=True)


class AnalysisTests(unittest.TestCase):
    def test_threshold_edges_and_invalid_probabilities(self):
        self.assertTrue(pilot.decision(.5))
        self.assertFalse(pilot.decision(.4999))
        self.assertFalse(pilot.decision(.7, True))
        self.assertTrue(pilot.decision(.700001, True))
        for p in (True, '0.8', None, float('nan'), float('inf'), -.1, 1.1):
            with self.subTest(p=p), self.assertRaises(ValueError):
                pilot.parse_probability(response(p), {'model': JEV_MODEL})

    def test_control_separation_majority_consistency_pairs_and_disagreements(self):
        items = [dict(item_id=i, pair_id='pair' if i in ('a', 'b') else None, source_sentence=i)
                 for i in ('a', 'b', 'control')]
        labels = {'a': {'meaning': 'idiomatic'}, 'b': {'meaning': 'compositional'}, 'control': {'meaning': 'compositional'}}
        probabilities = {'a': [.5, .7, .9], 'b': [.1, .8, .2], 'control': [0., 0., 0.]}
        primary = pilot.analyze(items[:2], labels, probabilities)
        controls = pilot.analyze(items[2:], labels, probabilities)
        self.assertEqual(primary['majority'], {'n': 2, 'accuracy': 1., 'tp': 1, 'tn': 1, 'fp': 0, 'fn': 0})
        self.assertEqual(primary['per_repeat']['2']['accuracy'], .5)
        self.assertEqual(primary['repeat_consistency']['fraction'], .5)
        self.assertEqual(primary['pairs']['both_correct'], 1)
        self.assertEqual(primary['disagreements'][0]['disagreeing_repeats'], [2])
        self.assertFalse(primary['disagreements'][0]['majority_disagrees'])
        self.assertEqual(controls['majority']['n'], 1)
        self.assertEqual(controls['pairs']['total'], 0)
        secondary = pilot.analyze(items[:2], labels, probabilities, True)
        self.assertEqual(secondary['majority']['accuracy'], .5)
        probabilities['b'][2] = None
        partial = pilot.analyze(items[:2], labels, probabilities)
        self.assertEqual(partial['majority']['n'], 1)
        self.assertEqual(partial['pairs']['complete'], 0)
        self.assertEqual(partial['per_repeat']['3']['n'], 1)


if __name__ == '__main__':
    unittest.main()
