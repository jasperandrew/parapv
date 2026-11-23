"""Offline integration and statistical checks for the isolated batching pilot."""
import copy
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from parapv import batch
from parapv.experiments import jev_batching as pilot
from parapv.clients import JEV_ENDPOINT, JEV_MODEL
from parapv.io import append, digest, events, file_hash, read_json, write_json, write_jsonl
from parapv.prepare import DATASETS, load_prepared, prepare
from parapv.rubric import judgment_spec
from parapv.tests.test_parapv import source, use_legacy_judgment_questions


class FakeJev:
    model, endpoint = JEV_MODEL, JEV_ENDPOINT

    def __init__(self, meaning=.9, usability=.9, callback=None):
        self.meaning, self.usability, self.callback = meaning, usability, callback
        self.calls = []

    def request(self, state, questions, key):
        self.calls.append((state, copy.deepcopy(questions), key))
        if self.callback:
            value = self.callback(state, questions, key)
            if value is not None:
                return value
        answers = {}
        for name in questions:
            answers[name] = ({'choice': 'other_equivalent'} if name == pilot.HANDLING else
                             {'noul': self.meaning if name == pilot.MEANING else self.usability})
        tokens = {3: 100, 2: 70}.get(len(questions),
                  {pilot.MEANING: 50, pilot.USABILITY: 40, pilot.HANDLING: 30}[next(iter(questions))])
        return {'model': self.model, 'answers': answers, 'usage': {'input_tokens': tokens, 'output_tokens': 7}}


class JevPilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        use_legacy_judgment_questions(self, self.root / 'legacy-judgment-prompts')
        self.work = self.root / 'data'
        pools = {}
        for dataset in DATASETS:
            rows = [source(f'{dataset}:train:{i}', f'{dataset} person {i} sat down.') for i in range(6)]
            if dataset == 'paws':
                rows.append(source('paws:train:demo', "He put together The David Bendeth Band.", 'put together', 'put together'))
            pools[dataset] = self.root / f'{dataset}.jsonl'
            write_jsonl(pools[dataset], rows)
        prepare(self.work, pools=pools, verify_counts=False)
        batch.execute(self.work, 'generation', run=True, scope='all',
                      generator=lambda *a: ('A saved paraphrase.', 'saved-id', {'input_tokens': 3, 'output_tokens': 4}))
        self.client = FakeJev()
        self.factory = Mock(side_effect=lambda config: self.client)
        self.ticks = itertools.count()
        self.directory = self.work / 'jev-pilots/batching-v1'

    def execute(self, **options):
        return pilot.execute_pilot(self.work, source_count=5, repeats=1,
                                   judge_factory=self.factory, clock=lambda: next(self.ticks), **options)

    def production_hashes(self):
        return {str(p.relative_to(self.work)): file_hash(p) for p in self.work.rglob('*')
                if p.is_file() and 'jev-pilots' not in p.parts}

    def frozen(self):
        return pilot.load_frozen(self.directory)

    def test_preview_no_writes_no_client_and_defaults_make_balanced_900_call_design(self):
        before = self.production_hashes()
        files = sorted(str(p) for p in self.work.rglob('*'))
        preview = pilot.execute_pilot(self.work, judge_factory=self.factory)
        self.assertEqual(preview['maximum_successful_calls'], 900)
        self.assertEqual(preview['frozen_pairs'], 50)
        self.assertEqual(preview['network_calls'], 0)
        self.factory.assert_not_called()
        self.assertEqual(files, sorted(str(p) for p in self.work.rglob('*')))
        self.assertEqual(before, self.production_hashes())
        config = preview['configuration']
        self.assertEqual(len(config['order']), 150)
        orders = [tuple(row['workflows']) for row in config['order']]
        self.assertEqual(set(orders), set(itertools.permutations(pilot.WORKFLOWS)))
        self.assertEqual(set(orders.count(order) for order in orders), {25})
        again = pilot.execute_pilot(self.work)
        self.assertEqual(config, again['configuration'])
        self.assertNotEqual(config['order'], pilot.execute_pilot(self.work, seed=43)['configuration']['order'])

    def test_five_per_corpus_and_demonstrations_excluded(self):
        config, pairs = pilot.configuration(self.work)
        self.assertEqual(len({p['source_id'] for p in pairs}), 25)
        for dataset in DATASETS:
            self.assertEqual(sum(p['corpus'] == dataset for p in pairs), 10)
        self.assertFalse(any(p['source_sentence'] in config['demonstration_sources_excluded'] for p in pairs))
        self.assertEqual(set(p['prompt_mode'] for p in pairs), {'basic', 'pv-span'})
        for count in (0, 4, 26):
            with self.subTest(count=count), self.assertRaises(ValueError):
                pilot.configuration(self.work, source_count=count)
        with self.assertRaisesRegex(ValueError, '900'):
            pilot.configuration(self.work, repeats=4)
        with self.assertRaisesRegex(ValueError, 'pinned'):
            pilot.configuration(self.work, jev_model='jev-latest')

    def test_grouping_identical_state_and_questions_and_production_isolation(self):
        before = self.production_hashes()
        result = self.execute(run=True)
        config, pairs = self.frozen()
        self.assertEqual(len(self.client.calls), 60)
        requests = [e for e in events(self.directory / 'attempts.jsonl') if e['status'] == 'started']
        for pair in pairs:
            selected = [e for e in requests if e['pair_id'] == pair['pair_id']]
            self.assertEqual(len(selected), 6)
            self.assertEqual({e['request']['state'] for e in selected}, {pair['state']})
            self.assertEqual(pair['state'], config['rubric'].format_map(pair))
            for event in selected:
                for name, question in event['request']['questions'].items():
                    self.assertEqual(question, config['questions'][name])
        self.assertEqual(before, self.production_hashes())
        self.assertEqual(result['workflows']['bundled']['all_attempted_work']['input_tokens'], 1000)
        self.assertEqual(result['workflows']['two-stages']['all_attempted_work']['input_tokens'], 1200)
        self.assertEqual(result['workflows']['sequential']['all_attempted_work']['input_tokens'], 1200)
        # A later stage's prompt contains the same state, never the earlier answer.
        self.assertNotIn('probability_yes', json.dumps(requests))
        self.assertEqual(result['agreement']['sequential']['accepted']['agreement'], 1)
        self.assertTrue((self.directory / 'reports/requests.csv').exists())
        self.assertTrue((self.directory / 'reports/pairs.csv').exists())
        self.assertIn('meaningful increase', (self.directory / 'reports/report.md').read_text())

    def test_meaning_gating_boundaries_and_filtered_pairs_in_denominators(self):
        self.client.meaning = .499999
        result = self.execute(run=True)
        self.assertEqual(len(self.client.calls), 30)
        for workflow in pilot.WORKFLOWS:
            row = result['workflows'][workflow]
            self.assertEqual(row['complete_trials'], 10)
            self.assertEqual(row['all_attempted_work']['per_original_pair_repeat']['requests'], 1)
        self.assertEqual(result['workflows']['sequential']['stages'][2]['statuses'], {'filtered': 10})
        self.assertEqual(result['paired_savings']['two-stages']['estimated_usd']['estimates']['balanced']['saving_fraction'], .5)
        self.assertEqual(result['agreement']['sequential'][pilot.USABILITY]['compared'], 0)
        self.assertEqual(result['agreement']['sequential']['accepted']['compared'], 10)
        self.client.meaning = .5
        self.client.usability = .5
        self.execute(run=True, name='boundary')
        self.assertEqual(len(self.client.calls), 90)
        self.assertEqual(sum(e['status'] == 'filtered' for e in events(self.work / 'jev-pilots/boundary/attempts.jsonl')), 0)

    def test_usability_filters_only_last_sequential_stage(self):
        self.client.usability = .49
        result = self.execute(run=True)
        self.assertEqual(len(self.client.calls), 50)
        self.assertEqual(result['workflows']['two-stages']['stages'][1]['statuses'], {'completed': 10})
        self.assertEqual(result['workflows']['sequential']['stages'][2]['statuses'], {'filtered': 10})
        self.assertEqual(result['agreement']['sequential'][pilot.HANDLING]['compared'], 0)
        self.assertEqual(result['agreement']['sequential']['accepted']['agreement'], 1)

    def test_distinct_repeat_and_pilot_keys_resume_successes_without_calls(self):
        pilot.execute_pilot(self.work, source_count=5, repeats=2, run=True,
                            judge_factory=self.factory, clock=lambda: next(self.ticks))
        self.assertEqual(len(self.client.calls), 120)
        self.assertEqual(len({key for _, _, key in self.client.calls}), 120)
        prior_keys = {key for _, _, key in self.client.calls}
        self.factory.reset_mock()
        pilot.execute_pilot(self.work, source_count=5, repeats=2, run=True, judge_factory=self.factory)
        self.factory.assert_not_called()
        self.execute(run=True, name='independent')
        self.assertFalse(prior_keys & {key for _, _, key in self.client.calls[120:]})

    def test_failures_retry_same_key_and_resume_unfinished_stage(self):
        failed_key = []

        def fail(state, questions, key):
            if not failed_key:
                failed_key.append(key)
            if key == failed_key[0]:
                raise RuntimeError('offline')

        self.client.callback = fail
        first = self.execute(run=True)
        starts = [e for e in events(self.directory / 'attempts.jsonl') if e['status'] == 'started' and e['idempotency_key'] == failed_key[0]]
        self.assertEqual(len(starts), 3)
        self.assertEqual([e['attempt'] for e in starts], [1, 2, 3])
        requests, rows = pilot.rows_for(*self.frozen(), events(self.directory / 'attempts.jsonl'))
        failed = next(r for r in rows if r['failures'])
        self.assertFalse(failed['complete'])
        self.assertNotIn('filtered', failed['stage_statuses'])
        self.assertEqual(first['paired_savings'][failed['workflow'] if failed['workflow'] != 'bundled' else 'sequential']
                         ['request_seconds']['excluded_sources'], 1)
        self.client.callback = None
        previous_calls = len(self.client.calls)
        resumed = self.execute(run=True)
        extra = self.client.calls[previous_calls:]
        self.assertIn(failed_key[0], {key for _, _, key in extra})
        self.assertTrue(all(row['complete_trials'] == 10 for row in resumed['workflows'].values()))
        self.assertEqual(resumed['workflows'][failed['workflow']]['retry_overhead']['attempted_requests'], 3)
        log_before = (self.directory / 'attempts.jsonl').read_bytes()
        self.execute(run=True)
        self.assertEqual(log_before, (self.directory / 'attempts.jsonl').read_bytes())

    def test_keyboard_interrupt_records_duration_then_resumes_without_repeating_saved_stage(self):
        counter = []

        def interrupt(state, questions, key):
            counter.append(key)
            if len(counter) == 2:
                raise KeyboardInterrupt()

        self.client.callback = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.execute(run=True)
        log = events(self.directory / 'attempts.jsonl')
        self.assertEqual(log[-1]['status'], 'error')
        self.assertEqual(log[-1]['duration_seconds'], 1)
        saved_key = log[0]['idempotency_key']
        self.client.callback = None
        self.execute(run=True)
        self.assertEqual(sum(key == saved_key for _, _, key in self.client.calls), 1)
        self.assertEqual(sum(key == counter[1] for _, _, key in self.client.calls), 2)

    def test_unresolved_started_attempt_retries_and_is_unknown_overhead(self):
        self.execute(run=True)
        path = self.directory / 'attempts.jsonl'
        log = events(path)
        # Simulate process death after the final request was durably recorded.
        self.assertEqual(log[-1]['status'], 'completed')
        lost_key = log[-1]['idempotency_key']
        write_jsonl(path, log[:-1])
        self.client.calls.clear()
        result = self.execute(run=True)
        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(self.client.calls[0][2], lost_key)
        row = next(v for v in result['workflows'].values() if v['all_attempted_work']['interrupted_requests'])
        self.assertIsNone(row['all_attempted_work']['request_seconds'])
        self.assertEqual(row['retry_overhead']['attempted_requests'], 1)

    def test_network_timing_excludes_answer_parsing_and_local_work(self):
        now = [0.0]
        original_parser = pilot.parse_answers

        def advance_network(state, questions, key):
            now[0] += 2.5

        def slow_parser(raw, request):
            now[0] += 100
            return original_parser(raw, request)

        self.client.callback = advance_network
        with patch.object(pilot, 'parse_answers', side_effect=slow_parser):
            result = pilot.execute_pilot(self.work, source_count=5, repeats=1, run=True,
                                         judge_factory=self.factory, clock=lambda: now[0])
        for workflow, expected in [('bundled', 25), ('two-stages', 50), ('sequential', 75)]:
            work = result['workflows'][workflow]['all_attempted_work']
            self.assertEqual(work['request_seconds'], expected)
            self.assertEqual(work['latency_seconds']['p50'], 2.5)

    def test_downstream_is_blocked_by_stage_error_and_saved_meaning_is_reused(self):
        failed = []

        def fail_usability(state, questions, key):
            if list(questions) == [pilot.USABILITY] and not failed:
                failed.append(key)
            if failed and key == failed[0]:
                raise RuntimeError('temporary usability failure')

        self.client.callback = fail_usability
        self.execute(run=True)
        config, pairs = self.frozen()
        _, rows = pilot.rows_for(config, pairs, events(self.directory / 'attempts.jsonl'))
        row = next(r for r in rows if r['failures'])
        self.assertEqual(row['stage_statuses'], ['completed', 'error', 'blocked_error'])
        history = events(self.directory / 'attempts.jsonl')
        meaning_key = next(e['idempotency_key'] for e in history if e['pair_id'] == row['pair_id']
                           and e['workflow'] == 'sequential' and e['stage'] == 0)
        self.client.callback = None
        self.client.calls.clear()
        self.execute(run=True)
        self.assertEqual(len(self.client.calls), 2)
        self.assertNotIn(meaning_key, {key for _, _, key in self.client.calls})
        self.assertEqual(self.client.calls[0][2], failed[0])

    def test_missing_usage_is_unpriced_but_latency_analysis_still_works(self):
        def missing(state, questions, key):
            return {'model': JEV_MODEL, 'answers': {name: {'choice': 'retained'} if name == pilot.HANDLING else {'noul': .9}
                                                   for name in questions}}
        self.client.callback = missing
        result = self.execute(run=True)
        for row in result['workflows'].values():
            self.assertIsNone(row['all_attempted_work']['estimated_usd'])
            self.assertIsNone(row['all_attempted_work']['input_tokens'])
            self.assertGreater(row['all_attempted_work']['unpriced_requests'], 0)
        comparison = result['paired_savings']['sequential']
        self.assertIsNone(comparison['estimated_usd']['estimates']['balanced']['ci95'])
        self.assertIsNotNone(comparison['request_seconds']['estimates']['balanced']['ci95'])
        for invalid in (True, -1, float('inf'), '100'):
            self.assertEqual(pilot.usage({'input_tokens': invalid}, self.frozen()[0]), (None, None))

    def test_raw_invalid_answer_usage_is_counted_and_retries_reported_separately(self):
        def malformed(state, questions, key):
            return {'model': JEV_MODEL, 'answers': {}, 'usage': {'input_tokens': 17}}
        self.client.callback = malformed
        result = self.execute(run=True)
        for workflow in pilot.WORKFLOWS:
            row = result['workflows'][workflow]
            self.assertEqual(row['all_attempted_work']['attempted_requests'], 30)
            self.assertEqual(row['all_attempted_work']['input_tokens'], 510)
            self.assertEqual(row['retry_overhead']['input_tokens'], 340)
            self.assertEqual(row['all_attempted_work']['known_request_seconds'], 30)
            self.assertEqual(row['all_attempted_work']['failures'], 30)
            self.assertEqual(row['complete_trials'], 0)

    def test_resolved_model_drift_stops_and_is_saved_even_with_usage(self):
        self.client.callback = lambda *a: {'model': 'jev-9.0.0', 'answers': {}, 'usage': {'input_tokens': 9}}
        with self.assertRaisesRegex(ValueError, 'model drift'):
            self.execute(run=True)
        self.assertEqual(len(self.client.calls), 1)
        event = events(self.directory / 'attempts.jsonl')[-1]
        self.assertTrue(event['model_drift'])
        self.assertEqual(event['raw_response']['model'], 'jev-9.0.0')
        self.assertEqual(event['usage']['input_tokens'], 9)
        with self.assertRaisesRegex(ValueError, 'saved model drift'):
            self.execute(run=True)
        self.assertEqual(len(self.client.calls), 1)
        self.execute(report_only=True)

    def test_report_only_is_offline_and_only_writes_reports(self):
        self.execute(run=True)
        outside = {str(p): file_hash(p) for p in self.work.rglob('*') if p.is_file() and 'reports' not in p.parts}
        self.factory.reset_mock()
        with patch.object(pilot, 'configuration', side_effect=AssertionError('production loaded')), \
                patch.object(pilot, 'make_judge', side_effect=AssertionError('network')):
            result = self.execute(report_only=True)
        self.factory.assert_not_called()
        self.assertEqual(outside, {str(p): file_hash(p) for p in self.work.rglob('*') if p.is_file() and 'reports' not in p.parts})
        self.assertEqual(result, read_json(self.directory / 'reports/summary.json'))
        # Reports remain rebuildable when production data are no longer available.
        self.work.joinpath('prepared/sources.jsonl').unlink()
        self.execute(report_only=True)

    def test_changed_settings_prompts_inputs_and_snapshot_reject_resume(self):
        self.execute(run=True)
        before = len(self.client.calls)
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            self.execute(run=True, seed=43)
        spec = judgment_spec()
        spec['rubric'] += '\nChanged instruction.'
        with patch.object(pilot, 'judgment_spec', return_value=spec), self.assertRaisesRegex(ValueError, 'incompatible'):
            self.execute(run=True)
        path = batch.directory(self.work, 'generation') / 'attempts.jsonl'
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaises(ValueError):
            self.execute(run=True)
        self.assertEqual(len(self.client.calls), before)
        pairs = events(self.directory / 'pairs.jsonl')
        pairs[0]['reference_sentence'] = 'Changed.'
        write_jsonl(self.directory / 'pairs.jsonl', pairs)
        with self.assertRaisesRegex(ValueError, 'snapshot changed'):
            self.execute(report_only=True)

    def test_log_tampering_is_rejected(self):
        self.execute(run=True)
        config, pairs = self.frozen()
        log = events(self.directory / 'attempts.jsonl')
        for field, value in [('idempotency_key', 'wrong'), ('endpoint', 'https://wrong.example'),
                             ('request', {}), ('configuration_sha256', 'wrong'), ('stage', 99)]:
            changed = copy.deepcopy(log)
            changed[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                pilot.replay(config, pairs, changed)
        for field, value in [('usage', {'input_tokens': 999}), ('resolved_model', 'jev-9.0.0')]:
            changed = copy.deepcopy(log)
            changed[1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                pilot.replay(config, pairs, changed)
        changed = copy.deepcopy(log)
        changed[1]['answers'][pilot.MEANING]['value'] = False
        with self.assertRaises(ValueError):
            pilot.replay(config, pairs, changed)

    def test_cli_preview_and_action_validation(self):
        with patch.object(pilot, 'execute_pilot', return_value={'preview': True}) as execute, patch('builtins.print'):
            self.assertEqual(pilot.main(['--work-dir', str(self.work), '--source-count', '10', '--repeats', '2']), 0)
        self.assertEqual(execute.call_args.kwargs['source_count'], 10)
        self.assertEqual(execute.call_args.kwargs['repeats'], 2)
        with self.assertRaises(ValueError):
            self.execute(run=True, report_only=True)
        for name in ('../escape', '.', '..', '/tmp', 'a/b'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                pilot.pilot_directory(self.work, name)


class StatisticalTests(unittest.TestCase):
    def synthetic(self):
        pairs, rows = [], []
        config = {'source_count': 10, 'repeats': 3, 'seed': 42, 'bootstrap_draws': 500,
                  'production_corpus_counts': dict(zip(DATASETS, (80, 5, 5, 5, 5)))}
        for di, dataset in enumerate(DATASETS):
            for source_index in range(2):
                for mode in ('basic', 'pv-span'):
                    pid = f'{dataset}/{source_index}/{mode}'
                    pairs.append({'pair_id': pid, 'source_id': f'{dataset}/{source_index}', 'corpus': dataset, 'prompt_mode': mode})
                    for repeat in range(1, 4):
                        for workflow in pilot.WORKFLOWS:
                            rows.append({'pair_id': pid, 'repeat': repeat, 'workflow': workflow, 'complete': True,
                                         'retry_requests': 0, 'estimated_usd': 1 if workflow == 'bundled' else (.2 if di == 0 else .9),
                                         'request_seconds': 2 if workflow == 'bundled' else 1})
        return config, pairs, rows

    def test_production_weighting_is_ratio_of_paired_means(self):
        config, pairs, rows = self.synthetic()
        result = pilot.paired_statistics(config, pairs, rows, 'sequential', 'estimated_usd')
        self.assertEqual(result['matched_pair_repeats'], 60)
        self.assertAlmostEqual(result['estimates']['balanced']['saving_fraction'], .24)
        self.assertAlmostEqual(result['estimates']['production']['saving_fraction'], .66)
        self.assertEqual(result['estimates']['balanced']['assessment'], 'meaningful saving')
        for estimate in result['estimates'].values():
            self.assertAlmostEqual(estimate['ci95'][0], estimate['saving_fraction'])
            self.assertAlmostEqual(estimate['ci95'][1], estimate['saving_fraction'])

    def test_missing_mode_repeat_or_retry_excludes_whole_source_cluster(self):
        config, pairs, rows = self.synthetic()
        rows[1]['complete'] = False
        result = pilot.paired_statistics(config, pairs, rows, 'two-stages', 'estimated_usd')
        self.assertEqual(result['excluded_sources'], 1)
        self.assertEqual(result['matched_sources_by_corpus']['paws'], 1)
        rows[1]['complete'] = True
        rows[1]['retry_requests'] = 1
        again = pilot.paired_statistics(config, pairs, rows, 'two-stages', 'estimated_usd')
        self.assertEqual(result, again)
        for row in rows:
            if row['pair_id'].startswith('paws/'):
                row['complete'] = False
        missing = pilot.paired_statistics(config, pairs, rows, 'two-stages', 'estimated_usd')
        self.assertIsNone(missing['estimates']['production']['ci95'])
        self.assertEqual(missing['estimates']['production']['assessment'], 'insufficient matched data')

    def test_bootstrap_retains_correlated_modes_and_repeats(self):
        config, pairs, rows = self.synthetic()
        for row in rows:
            # Every source's six mode/repeat cells are perfectly correlated.
            row['estimated_usd'] = 1 if row['workflow'] == 'bundled' else (0 if '/0/' in row['pair_id'] else 1)
        actual = pilot.paired_statistics(config, pairs, rows, 'sequential', 'estimated_usd')
        self.assertAlmostEqual(actual['estimates']['balanced']['saving_fraction'], .5)
        interval = actual['estimates']['balanced']['ci95']
        self.assertLess(interval[0], .3)
        self.assertGreater(interval[1], .7)
        self.assertEqual(actual, pilot.paired_statistics(config, pairs, rows, 'sequential', 'estimated_usd'))

    def test_interpretation_thresholds_are_strict_for_meaningful_saving(self):
        self.assertEqual(pilot.assessment([.100001, .3]), 'meaningful saving')
        self.assertEqual(pilot.assessment([.1, .3]), 'uncertain')
        self.assertEqual(pilot.assessment([-.1, .1]), 'practical equivalence')
        self.assertEqual(pilot.assessment([-.2, .2]), 'uncertain')
        self.assertEqual(pilot.assessment([-.3, -.2]), 'meaningful increase')
        self.assertEqual(pilot.assessment(None), 'insufficient matched data')

    def test_break_even_uses_observed_stage_costs_and_conditional_pass_rates(self):
        config = {'workflows': {k: [list(g) for g in v] for k, v in pilot.WORKFLOWS.items()}}
        rows = [{'workflow': 'sequential', 'retry_requests': 0, pilot.MEANING: True, pilot.USABILITY: True},
                {'workflow': 'sequential', 'retry_requests': 0, pilot.MEANING: False, pilot.USABILITY: None}]
        requests = [{'workflow': w, 'stage': stage, 'status': 'completed', 'retry': False, 'estimated_usd': usd}
                    for w, stage, usd in [('bundled', 0, 10), ('two-stages', 0, 4), ('two-stages', 1, 8),
                                          ('sequential', 0, 4), ('sequential', 1, 3), ('sequential', 2, 5)]]
        two = pilot.break_even(config, rows, requests, 'two-stages', 'estimated_usd')
        sequential = pilot.break_even(config, rows, requests, 'sequential', 'estimated_usd')
        self.assertEqual(two['meaning_pass_rate_below'], .75)
        self.assertEqual(sequential['meaning_pass_rate_below'], .75)
        self.assertEqual(sequential['usability_pass_given_meaning_below'], 1.8)


if __name__ == '__main__':
    unittest.main()
