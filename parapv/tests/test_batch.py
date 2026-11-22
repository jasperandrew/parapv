"""Offline integration coverage for independent generation, and judging."""
import contextlib
import io
import unittest
from collections import Counter
from unittest.mock import Mock, patch

from parapv import __main__ as cli
from parapv import batch
from parapv.batch_materialize import materialize
from parapv.costs import usage_records
from parapv.io import events, file_hash, write_bytes, write_json
from parapv.prompt_layout import RELOCATION_HASHES
from parapv.tests import test_parapv as fixtures


class GenerationFirstTests(unittest.TestCase):
    setUp = fixtures.WorkflowTests.setUp
    make_pool = fixtures.WorkflowTests.make_pool

    def run_stage(self, stage='generation', **options):
        return batch.execute(self.work, stage, run=True, generator=self.generator, **options)

    def log(self, stage='generation', mode='basic'):
        return events(batch.directory(self.work, stage, mode) / 'attempts.jsonl')

    def test_preview_is_read_only_and_naturalistic_for_both(self):
        before = sorted(str(p.relative_to(self.work)) for p in self.work.rglob('*'))
        result = batch.execute(self.work, 'generation')
        self.assertEqual(result['network_calls'], 0)
        self.assertEqual(set(result['variants']), {'basic', 'pv-span'})
        for mode, preview in result['variants'].items():
            self.assertEqual(preview['prompt_style'], 'naturalistic')
            self.assertNotIn('jev_model', preview['configuration'])
            self.assertNotIn('rubric', preview['configuration'])
            self.assertIn('Another way to say', preview['sample_inputs'][0]['rendered_input'])
        self.assertEqual(before, sorted(str(p.relative_to(self.work)) for p in self.work.rglob('*')))

    def test_generate_never_loads_judgment_spec_or_client_and_saves_exact_input(self):
        result = self.run_stage()
        self.assertEqual(self.generator.call_count, 2)
        self.assertFalse(self.judge.judge_calls)
        for mode in ('basic', 'pv-span'):
            self.assertEqual(result['variants'][mode]['generated'], 1)
            event = self.log(mode=mode)[0]
            self.assertEqual(event['status'], 'generated')
            self.assertNotIn('jev_judgment', event)
            self.assertGreaterEqual(event['generation_finished_unix'], event['generation_started_unix'])
        self.assertEqual(self.generator.call_args_list[0].args,
                         ('gpt-6.1-terra', self.log()[0]['generation_input'], 'none'))
        self.run_stage()
        self.assertEqual(self.generator.call_count, 2)

    def test_generation_error_resumes_once_and_leaves_other_sources_available(self):
        self.make_pool([fixtures.source(), fixtures.source('x:2', 'We sat down.')])
        self.generator.side_effect = [RuntimeError('transport'), ('A seat.', 'r2', None), ('They took a seat.', 'r3', None)]
        result = self.run_stage(prompt_mode='basic')
        self.assertEqual((result['generated'], result['unresolved_errors']), (1, 1))
        result = self.run_stage(prompt_mode='basic')
        self.assertEqual((result['generated'], result['unresolved_errors']), (2, 0))
        self.assertEqual(self.generator.call_count, 3)

    def test_export_contains_generation_status_without_retired_judgments(self):
        self.run_stage()
        result = materialize(self.work)
        for mode in ('basic', 'pv-span'):
            self.assertEqual(result['variants'][mode]['references'], 1)
        row = events(self.work / 'exports/references.jsonl')[0]
        self.assertNotIn('jev_judgment', row)
        self.assertNotIn('review_flag', row)
        self.assertFalse((self.work / 'exports/accepted.jsonl').exists())
        comparison, = events(self.work / 'exports/prompt-comparison.jsonl')
        self.assertTrue(all(r['status'] == 'generated' for r in comparison['references'].values()))
        self.assertEqual(row['source_pv_annotation']['status'], 'missing')

    def test_imported_sources_generate_once_and_select_current_outputs(self):
        source = fixtures.source()
        self.make_pool([source], [fixtures.reference(source)])
        before = materialize(self.work)
        for mode in ('basic', 'pv-span'):
            self.assertEqual(before['variants'][mode]['references'], 0)
            self.assertEqual(before['variants'][mode]['remaining_failures'], 1)
        result = self.run_stage()
        self.run_stage()
        self.assertEqual(self.generator.call_count, 2)
        for mode in ('basic', 'pv-span'):
            self.assertEqual(result['variants'][mode]['generated'], 1)
            self.assertEqual(result['variants'][mode]['costs']['full_workflow_forecast']['variants'][mode]['eligible_sources'], 1)
        exported = materialize(self.work)
        for mode, folder in [('basic', 'exports'), ('pv-span', 'exports/pv-span')]:
            row = events(self.work / folder / 'references.jsonl')[0]
            self.assertEqual(row['reference_trace'], self.log(mode=mode)[0])
            self.assertIsNotNone(row['imported_reference'])  # Kept as source provenance.
        comparison = events(self.work / 'exports/prompt-comparison.jsonl')[0]
        self.assertTrue(all(not r['historical_reuse'] for r in comparison['references'].values()))
        forecasts = exported['costs']['full_workflow_forecast']['variants']
        self.assertAlmostEqual(forecasts['basic']['generation_once_usd'], .0002)
        self.assertAlmostEqual(forecasts['pv-span']['generation_once_usd'], .00026)
        self.assertFalse(self.judge.judge_calls)

    def test_imported_source_failure_remains_unresolved_and_resumes(self):
        source = fixtures.source()
        self.make_pool([source], [fixtures.reference(source)])
        self.generator.side_effect = [RuntimeError('transport'), ('Fresh output.', 'fresh', None)]
        self.assertEqual(self.run_stage(prompt_mode='basic')['unresolved_errors'], 1)
        exported = materialize(self.work, prompt_mode='basic')
        self.assertEqual((exported['references'], exported['remaining_failures']), (0, 1))
        self.assertEqual(events(self.work / 'exports/unresolved.jsonl')[0]['resolution_status'], 'generation_error')
        self.assertEqual(self.run_stage(prompt_mode='basic')['generated'], 1)
        self.run_stage(prompt_mode='basic')
        self.assertEqual(self.generator.call_count, 2)
        materialize(self.work, prompt_mode='basic')
        self.assertEqual(events(self.work / 'exports/references.jsonl')[0]['selected_reference_sentence'], 'Fresh output.')

    def test_existing_runs_extend_imported_pool_preserving_configurations_and_logs(self):
        source = fixtures.source()
        self.make_pool([source, fixtures.source('x:2', 'We sat down.')], [fixtures.reference(source)])

        def old_hash(path):
            return RELOCATION_HASHES[path.name][0] if path.name in ('batch.py', 'prompts.py') else file_hash(path)

        # Emulate the saved production runs: basic skipped imports; targeted did not.
        from parapv.prepare import load_prepared
        sources = load_prepared(self.work)
        with patch.object(batch, 'file_hash', side_effect=old_hash):
            with patch.object(batch, 'generation_cohort', return_value=([s for s in sources if not s['imported_reference']], None)):
                self.run_stage(prompt_mode='basic')
            self.run_stage(prompt_mode='pv-span')

        configs, logs = {}, {}
        for mode in ('basic', 'pv-span'):
            for stage in batch.STAGES:
                root = batch.directory(self.work, stage, mode)
                if (root / 'config.json').exists():
                    configs[root / 'config.json'] = (root / 'config.json').read_bytes()
                    logs[root / 'attempts.jsonl'] = (root / 'attempts.jsonl').read_bytes()
        self.generator.reset_mock()
        self.judge.judge_calls.clear()
        preview = batch.execute(self.work, 'generation', scope='all')
        self.assertEqual((preview['variants']['basic']['generated'], preview['variants']['basic']['pending']), (1, 1))
        self.assertEqual((preview['variants']['pv-span']['generated'], preview['variants']['pv-span']['pending']), (2, 0))
        materialize(self.work)
        self.run_stage(scope='all')
        self.run_stage(scope='all')
        self.generator.assert_called_once()
        self.assertFalse(self.judge.judge_calls)
        for path, content in configs.items():
            self.assertEqual(path.read_bytes(), content)
        for path, content in logs.items():
            if path == batch.directory(self.work, 'generation') / 'attempts.jsonl':
                self.assertTrue(path.read_bytes().startswith(content))
            else:
                self.assertEqual(path.read_bytes(), content)

        # Optional judging extends to the newly generated import.
        self.assertEqual(self.generator.call_count, 1)
        exported = materialize(self.work)
        self.assertEqual(exported['variants']['basic']['references'], 2)
        self.assertEqual(exported['variants']['pv-span']['references'], 2)
        self.assertTrue(all(v['imported_references'] == 0 for v in exported['variants'].values()))

    def test_eligibility_compatibility_still_rejects_changed_rendered_inputs(self):
        self.run_stage(prompt_mode='basic')
        path = batch.directory(self.work, 'generation') / 'attempts.jsonl'
        from parapv.io import digest, write_jsonl
        event = self.log()[0]
        event['generation_input'] += '\nChanged.'
        event['generation_input_sha256'] = digest(event['generation_input'])
        write_jsonl(path, [event])
        with self.assertRaisesRegex(ValueError, 'saved generation input or settings changed'):
            self.run_stage(prompt_mode='basic')
        self.generator.assert_called_once()

    def test_generation_resume_rejects_style_change_and_preserves_old_primary(self):
        old = self.work / 'primary/attempts.jsonl'
        write_bytes(old, b'{"old":true}\n')
        self.run_stage()
        with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
            self.run_stage(prompt_style='normal')
        self.assertEqual(old.read_bytes(), b'{"old":true}\n')
        materialize(self.work)
        self.assertEqual(old.read_bytes(), b'{"old":true}\n')

    def test_both_preflight_fails_before_charging_basic_if_targeted_config_changed(self):
        self.run_stage(prompt_mode='pv-span', prompt_style='normal')
        self.generator.reset_mock()
        with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
            self.run_stage(prompt_style='naturalistic')
        self.generator.assert_not_called()

    def test_cli_routes_generation_judgment(self):
        for command, stage in [('generate', 'generation')]:
            with patch.object(cli, 'execute_batch', return_value={'preview': True}) as run, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main([command]), 0)
            self.assertEqual(run.call_args.args[1], stage)
            self.assertEqual(run.call_args.kwargs['prompt_mode'], 'both')

    def test_cli_rejects_retired_commands(self):
        for command in ('judge', 'repair', 'recover'):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                cli.main([command])
            self.assertEqual(error.exception.code, 2)

    def test_source_selection_and_shared_annotations_are_reused(self):
        self.make_pool([fixtures.source(), fixtures.source('x:2', 'We sat down.')])
        from parapv.workflow import execute as annotate
        self.judge.annotations = [{'class': 'verb_particle', 'confidence': .9},
                                  {'class': 'verb_preposition', 'confidence': .9}]
        annotate(self.work, 'annotation', scope='all', run=True, judge_factory=lambda cfg: self.judge)
        write_json(self.work / 'generation-selection.json', {'enabled': True, 'pv_only': True, 'min_confidence': .7})
        self.run_stage()
        self.assertEqual(self.generator.call_count, 2)
        exported = materialize(self.work)
        self.assertEqual(exported['variants']['basic']['unique_sources'], 1)
        self.assertEqual(len(events(self.work / 'exports/generation-excluded.jsonl')), 1)
        rows = events(self.work / 'exports/references.jsonl')
        self.assertEqual(rows[0]['source_pv_annotation']['status'], 'completed')

    def test_export_before_any_generation_marks_sources_pending(self):
        result = materialize(self.work)
        self.assertEqual(result['variants']['basic']['references'], 0)
        self.assertEqual(result['variants']['basic']['remaining_failures'], 1)
        self.assertEqual(events(self.work / 'exports/unresolved.jsonl')[0]['resolution_status'], 'generation_pending')

    def test_torn_generation_tail_is_archived_on_resume(self):
        self.run_stage(prompt_mode='basic')
        path = batch.directory(self.work, 'generation') / 'attempts.jsonl'
        with path.open('ab') as handle:
            handle.write(b'{"interrupted":')
        with self.assertRaisesRegex(ValueError, 'invalid log'):
            batch.execute(self.work, 'generation', prompt_mode='basic')
        self.run_stage(prompt_mode='basic')
        self.assertEqual(len(list(path.parent.glob('attempts.jsonl.interrupted-*'))), 1)
        self.generator.assert_called_once()

if __name__ == '__main__':
    unittest.main()
