"""Runtime progress uses mocked calls and never changes scientific run bindings."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from parapv.__main__ import main
from parapv.progress import ProgressLogger
from parapv.tests import test_parapv as fixtures


class ProgressTests(unittest.TestCase):
    def test_percentage_elapsed_rate_and_eta(self):
        output, now = io.StringIO(), [0]
        logger = ProgressLogger({'stage': 'annotation', 'prompt_mode': 'shared', 'selected_count': 100},
                                stream=output, clock=lambda: now[0])
        logger.start()
        now[0] = 10
        logger({'stage': 'annotation', 'processed': 25, 'selected': 100})
        self.assertIn('0/100 (0.0%)', output.getvalue())
        self.assertIn('25/100 (25.0%) | elapsed 0:00:10 | 2.50 sources/s | ETA 0:00:30', output.getvalue())
        self.assertRegex(output.getvalue(), r'\[\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d\]')

    def test_both_variants_have_one_combined_percentage(self):
        output = io.StringIO()
        logger = ProgressLogger({'stage': 'primary', 'prompt_mode': 'both', 'variants': {
            'basic': {'selected_count': 3}, 'pv-span': {'selected_count': 2}}}, stream=output)
        logger.start()
        for processed, selected in ((1, 3), (3, 3), (1, 2), (2, 2)):
            logger({'stage': 'primary', 'processed': processed, 'selected': selected})
        self.assertIn('primary/basic | 3/5 (60.0%)', output.getvalue())
        self.assertIn('primary/pv-span | 4/5 (80.0%)', output.getvalue())
        self.assertIn('5/5 (100.0%)', output.getvalue())

    def test_empty_and_blocked_variants_need_no_callbacks(self):
        output = io.StringIO()
        report = {'stage': 'recovery', 'prompt_mode': 'both', 'variants': {
            'basic': {'selected_count': 0}, 'pv-span': {'blocked': True}}}
        logger = ProgressLogger(report, stream=output)
        logger.start()
        logger.finish(report)
        self.assertIn('0/0 (100.0%)', output.getvalue())
        self.assertIn('recovery/pv-span: blocked', output.getvalue())
        self.assertIn('Finished recovery', output.getvalue())

    def test_cli_keeps_progress_on_stderr_and_json_on_stdout(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        preview = {'stage': 'annotation', 'prompt_mode': 'shared', 'selected_count': 1}
        report = {**preview, 'annotated': 0, 'pending': 1, 'unresolved_errors': 1}

        def execute(work, stage, **options):
            if not options.get('run'):
                return preview
            options['on_progress']({'stage': stage, 'processed': 1, 'selected': 1})
            return report

        with patch('parapv.__main__.execute', side_effect=execute), patch('parapv.__main__.load_env'), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(main(['annotate', '--scope', 'all', '--run']), 2)
        self.assertEqual(json.loads(stdout.getvalue()), report)
        self.assertIn('1/1 (100.0%)', stderr.getvalue())
        self.assertIn('pending=1 | unresolved_errors=1', stderr.getvalue())

    def test_cli_interruption_exits_with_resume_message(self):
        stderr = io.StringIO()
        with patch('parapv.__main__.execute', side_effect=KeyboardInterrupt), \
                patch('parapv.__main__.load_env'), redirect_stderr(stderr):
            self.assertEqual(main(['annotate', '--run']), 130)
        self.assertIn('repeat the command to resume', stderr.getvalue())


class WorkflowProgressTests(unittest.TestCase):
    setUp = fixtures.WorkflowTests.setUp
    make_pool = fixtures.WorkflowTests.make_pool
    execute = fixtures.WorkflowTests.execute

    def test_saved_successes_errors_and_resume_still_reach_selected_total(self):
        self.make_pool([fixtures.source('s:train:1'), fixtures.source('s:train:2', 'We sat down.')])
        self.judge.annotations = [RuntimeError('outage'), {'class': 'verb_particle', 'confidence': .8}]
        for expected_errors in (1, 0):
            output = io.StringIO()
            preview = fixtures.execute(self.work, 'annotation', scope='all')
            progress = ProgressLogger(preview, stream=output)
            progress.start()
            result = self.execute('annotation', scope='all', on_progress=progress)
            progress.finish(result)
            self.assertIn('2/2 (100.0%)', output.getvalue())
            self.assertEqual(result['unresolved_errors'], expected_errors)
        self.assertEqual(len(self.judge.annotation_calls), 3)


if __name__ == '__main__':
    unittest.main()
