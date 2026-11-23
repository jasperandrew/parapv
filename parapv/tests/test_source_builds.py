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
from parapv.sources.source_references import (
    materialize_run, run_configuration,
)


class SourceBuildTests(unittest.TestCase):
    def test_source_command_help(self):
        for stage in sources_cli.STAGES:
            with self.subTest(stage=stage), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as exit_info:
                    sources_cli.main([stage, '--help'])
                self.assertEqual(exit_info.exception.code, 0)

    def test_local_bundle_and_flat_import(self):
        self.assertIs(prepare, grouped_prepare)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pools = prepare.default_pools(root)
            self.assertEqual(pools['paws'], root / 'parapv/data/pools/paws.jsonl')
            self.assertEqual(set(pools), set(prepare.DATASETS))

    def test_external_previews_follow_the_two_candidate_chains(self):
        with tempfile.TemporaryDirectory() as directory:
            scan = Path(directory) / 'scan'
            selected = scan / 'source-only/lowest-perplexity'
            base = dict(src_id=1, source_line=1, pv='give up',
                        sentence1='They gave up.', sentence2='They quit.',
                        sentence1_vpcs=['give up'], sentence2_vpcs=[])
            write_jsonl(selected / 'paraamr-pvs.jsonl', [
                dict(base, src_set='paraamr_small', src_split='all',
                     perplexity=10, paraphrase_index=1),
            ])
            write_jsonl(scan / 'parasci-pvs.jsonl', [
                dict(base, src_set='parasci_acl', src_split='train',
                     sentence1='They quit.', sentence2='They gave up.',
                     sentence1_vpcs=[], sentence2_vpcs=['give up']),
            ])
            reports = []
            for corpus in ('paraamr', 'parasci'):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    sources_cli.main(['prepare-external', '--corpus', corpus,
                                      '--scan-dir', str(scan), '--preview'])
                reports.append(json.loads(output.getvalue()))
            self.assertEqual([report['reversed_pairs'] for report in reports], [0, 1])
            self.assertEqual(Path(reports[0]['input']).parent, selected)
            self.assertEqual(Path(reports[1]['input']).parent, scan)

    def test_reference_materialization_uses_frozen_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'pool.jsonl', root / 'final.jsonl'
            write_jsonl(source, [dict(record_id='magpie:all:1', dataset_source='magpie',
                                      source_sentence='They gave up.', target_pv='gave up',
                                      target_pv_lemma='give up')])
            run = root / 'run'
            run.mkdir()
            saved_path = run / 'run-config.json'
            current = run_configuration(source)
            saved = {**current, 'implementation_sha256': {'source_references.py': 'old'}}
            saved_path.write_text(json.dumps(saved))
            before = saved_path.read_bytes()
            result = materialize_run(source, run, output, root / 'pending.jsonl')
            self.assertEqual(result['unresolved'], 1)
            self.assertEqual(saved_path.read_bytes(), before)
            write_jsonl(source, [])
            with self.assertRaisesRegex(ValueError, 'does not match'):
                materialize_run(source, run, output, root / 'pending.jsonl')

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
