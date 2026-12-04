"""Focused offline checks for the standalone producer entry points."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from parapv import prepare
from parapv.dataset import prepare as grouped_prepare
from parapv.dataset.jev_meaning import run_directory
from parapv.sources import __main__ as sources_cli
from parapv.sources.integration_io import write_jsonl


class SourceBuildTests(unittest.TestCase):
    def test_source_command_help(self):
        for stage in sources_cli.STAGES:
            with self.subTest(stage=stage), contextlib.redirect_stdout(io.StringIO()) as stdout:
                with self.assertRaises(SystemExit) as exit_info:
                    sources_cli.main([stage, '--help'])
                self.assertEqual(exit_info.exception.code, 0)
                if stage.startswith('prepare-'):
                    help_text = ''.join(stdout.getvalue().split())
                    self.assertIn('(default:output/source-builds/', help_text)

    def test_local_bundle_and_flat_import(self):
        self.assertIs(prepare, grouped_prepare)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pools = prepare.default_pools(root)
            self.assertEqual(pools['paws'], root / 'parapv/data/prepared/paws.jsonl')
            self.assertEqual(set(pools), set(prepare.DATASETS))

    def test_missing_inputs_and_retired_commands(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for corpus in ('paws', 'magpie', 'tu-roth', 'paraamr', 'parasci'):
                with self.subTest(corpus=corpus), tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / 'output'
                    with self.assertRaises(SystemExit) as error:
                        sources_cli.main([f'prepare-{corpus}', str(Path(directory) / 'missing'),
                                          '--out-dir', str(output)])
                    self.assertNotEqual(error.exception.code, 0)
                    self.assertFalse(output.exists())
            for stage in ('curate-paws', 'curate-external', 'filter-source-pvs', 'prepare-external',
                          'validate-paws', 'repair-paws', 'generate-references', 'materialize-references'):
                with self.subTest(stage=stage), self.assertRaises(SystemExit) as error:
                    sources_cli.main([stage, '--help'])
                self.assertEqual(error.exception.code, 2)

    def test_external_preview_reports_raw_inputs_and_saved_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / 'ParaAMR_small.json'
            raw.touch()
            build = root / 'build'
            scan = build / 'curation'
            base = dict(src_id=1, source_line=1, pv='give up',
                        sentence1='They gave up.', sentence2='They quit.',
                        sentence1_vpcs=['give up'], sentence2_vpcs=[])
            selected = dict(base, src_set='paraamr_small', src_split='all',
                            perplexity=10, paraphrase_index=1)
            args = ['prepare-paraamr', str(raw), '--out-dir', str(build), '--preview']
            with contextlib.redirect_stdout(io.StringIO()) as output:
                sources_cli.main(args)
            self.assertEqual(json.loads(output.getvalue())['raw_inputs'], [str(raw)])
            self.assertFalse(build.exists())
            write_jsonl(scan / 'paraamr-pvs.jsonl', [selected, dict(selected, src_id=2)])
            write_jsonl(scan / 'lowest-perplexity/paraamr-pvs.jsonl', [selected])
            with contextlib.redirect_stdout(io.StringIO()) as output:
                sources_cli.main(args)
            report = json.loads(output.getvalue())
            self.assertEqual(report['scan_candidate_count'], 2)
            self.assertEqual(report['candidate_source_count'], 1)
            self.assertEqual(report['reversed_pairs'], 0)

    def test_full_meaning_run_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            current = root / 'meaning-runs/meaning-full-v1'
            legacy = root / 'jev-pilots/meaning-full-v1'
            self.assertEqual(run_directory(root, current.name), current)
            legacy.mkdir(parents=True)
            self.assertEqual(run_directory(root, current.name), current)
            with self.assertRaises(ValueError):
                run_directory(root, '../unsafe')
