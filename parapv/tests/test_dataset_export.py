"""Final paired dataset contract, with no network calls or production writes."""
import csv
import json
import unittest
from unittest.mock import Mock, patch

from parapv import batch, meaning_full
from parapv.batch_materialize import materialize
from parapv.dataset_export import CSV_FIELDS, DATASET_FILES, dataset_rows
from parapv.io import events, file_hash, lock, read_json, write_json
from parapv.prepare import load_prepared
from parapv.tests import test_parapv as fixtures
from parapv.workflow import execute as annotate


class DatasetExportTests(unittest.TestCase):
    setUp = fixtures.WorkflowTests.setUp
    make_pool = fixtures.WorkflowTests.make_pool

    def generate(self, **kwargs):
        return batch.execute(self.work, 'generation', scope='all', run=True,
                             generator=self.generator, **kwargs)

    def annotate(self, **kwargs):
        self.judge.annotations = [
            {'class': 'verb_particle', 'confidence': .81,
             'selected_option_probability': .42,
             'probabilities': {'verb_particle': .42, 'verb_preposition': .31, 'other': .2, 'unclear': .07}}
            for _ in load_prepared(self.work)]
        annotate(self.work, 'annotation', scope='all', run=True,
                 judge_factory=lambda cfg: self.judge, **kwargs)

    def csv_rows(self):
        with (self.work / 'exports/parapv.csv').open(encoding='utf-8', newline='') as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, list(CSV_FIELDS))
            return list(reader)

    def test_schema_exact_text_alignment_records_and_native_rating(self):
        text = '  “They,” she said, "sat down."\r\nCafé {source_sentence}.  '
        rows = [fixtures.source('z:3', text), fixtures.source('a:1', text),
                fixtures.source('m:2', 'Others sat down.\n')]
        self.make_pool(rows, [fixtures.reference(rows[0], 'Historical output.')])
        self.annotate()
        self.generator.side_effect = [(f'  Fresh {i}, "é"\r\nnext.  ', f'r{i}', None) for i in range(4)]
        self.generate()
        sources = load_prepared(self.work)
        # Materialization cannot rewrite any run state or prepared snapshots.
        protected = {p: file_hash(p) for p in self.work.rglob('*')
                     if p.is_file() and p.suffix in ('.json', '.jsonl')}
        report = materialize(self.work)
        self.assertEqual(report['final_dataset']['status'], 'complete')
        self.assertEqual(report['final_dataset']['rows'], 2)
        data, metadata = self.csv_rows(), events(self.work / 'exports/parapv-metadata.jsonl')
        self.assertEqual([int(row['id']) for row in data], [row['id'] for row in metadata])
        self.assertEqual([row['id'] for row in metadata], [1, 2])
        for source, row, meta in zip(sources, data, metadata):
            self.assertEqual(row['source'], source['source_sentence'])
            self.assertEqual(row['target_pv'], source['target_pv'])
            self.assertEqual(set(meta), {'id', 'record_ids', 'jev_annotation'})
            self.assertEqual(meta['record_ids'], sorted({c['record_id'] for c in source['contributions']}))
            self.assertEqual(meta['jev_annotation']['verb_construction'], {'confidence': .81, 'probabilities': {
                'verb_particle': .42, 'verb_preposition': .31, 'other': .2, 'unclear': .07}})
            for mode, column in [('basic', 'basic_rephrase'), ('pv-span', 'pv_rephrase')]:
                generation = events(batch.directory(self.work, 'generation', mode) / 'attempts.jsonl')
                event = next(e for e in generation if e['source_id'] == source['source_id'])
                self.assertEqual(row[column], event['candidate_reference_sentence'])
        self.assertEqual(sum(len(r['record_ids']) for r in metadata), 3)
        self.assertTrue(all(file_hash(p) == sha for p, sha in protected.items()))
        hashes = report['final_dataset']['output_sha256']
        self.assertEqual(set(hashes), set(DATASET_FILES))
        self.assertEqual(materialize(self.work)['final_dataset']['output_sha256'], hashes)

    def test_completed_meaning_run_is_joined_and_validated_before_writes(self):
        self.make_pool([fixtures.source('a:1', 'They sat down.')], [])
        self.annotate()
        self.generate()
        original = materialize(self.work)['final_dataset']['output_sha256']
        client = Mock(model=meaning_full.MODEL, endpoint=meaning_full.JEV_ENDPOINT)
        scores = [{meaning_full.QUESTIONS[0]: .61, meaning_full.QUESTIONS[1]: .82},
                  {meaning_full.QUESTIONS[0]: .73, meaning_full.QUESTIONS[1]: .94}]
        client.request.side_effect = [
            {'model': client.model, 'answers': {k: {'noul': v} for k, v in score.items()}}
            for score in scores
        ]
        meaning_full.execute(self.work, run=True, judge_factory=lambda _: client)
        name = meaning_full.DEFAULT_NAME
        enriched = materialize(self.work, meaning_run=name)['final_dataset']['output_sha256']
        self.assertEqual(enriched['parapv.csv'], original['parapv.csv'])
        meta, = events(self.work / 'exports/parapv-metadata.jsonl')
        self.assertEqual(meta['jev_annotation']['meaning_retainment'],
                         dict(zip(('basic_probabilities', 'pv_probabilities'), scores)))
        self.assertEqual(materialize(self.work, meaning_run=name)['final_dataset']['output_sha256'], enriched)

        directory = self.work / 'jev-pilots' / name
        config, pairs, config_hash = meaning_full.load_snapshot(directory / 'snapshot.json')
        pairs[0]['reference_sentence'] += ' changed'
        with patch.object(meaning_full, 'load_snapshot', return_value=(config, pairs, config_hash)):
            with self.assertRaisesRegex(ValueError, 'do not match'):
                materialize(self.work, meaning_run=name)
        log = directory / 'attempts.jsonl'
        log.write_bytes(b''.join(log.read_bytes().splitlines(keepends=True)[:-1]))
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            materialize(self.work, meaning_run=name)
        for filename, sha in enriched.items():
            self.assertEqual(file_hash(self.work / 'exports' / filename), sha)

    def test_incomplete_modes_and_missing_annotations_do_not_publish(self):
        self.annotate()
        self.generate(prompt_mode='pv-span')
        result = materialize(self.work)['final_dataset']
        self.assertEqual(result['missing_references'], {'basic': 1, 'pv-span': 0})
        self.assertEqual(result['status'], 'pending')
        self.assertTrue(all(not (self.work / 'exports' / name).exists() for name in DATASET_FILES))
        self.generate(prompt_mode='basic')
        self.assertEqual(materialize(self.work)['final_dataset']['rows'], 1)
        # A different, missing annotation mode cannot silently reuse the first mode.
        result = materialize(self.work, annotation_mode='particle')['final_dataset']
        self.assertEqual(result['missing_annotations'], 1)
        self.assertEqual(result['status'], 'pending')
        self.assertTrue(all(not (self.work / 'exports' / name).exists() for name in DATASET_FILES))
        self.assertTrue((self.work / 'exports/references.jsonl').exists())

    def test_single_mode_keeps_audit_exports_without_publishing_pair(self):
        self.annotate()
        self.generate()
        materialize(self.work, prompt_mode='basic')
        self.assertTrue((self.work / 'exports/references.jsonl').exists())
        self.assertFalse((self.work / 'exports/parapv.csv').exists())
        self.assertEqual(materialize(self.work)['final_dataset']['rows'], 1)

    def test_generation_error_never_falls_back_to_import(self):
        source = fixtures.source()
        self.make_pool([source], [fixtures.reference(source, 'Historical output.')])
        self.annotate()
        self.generator.side_effect = [RuntimeError('offline'), ('Targeted output.', 'pv', None)]
        self.generate()
        self.assertEqual(materialize(self.work)['final_dataset']['missing_references'], {'basic': 1, 'pv-span': 0})
        self.assertFalse((self.work / 'exports/parapv.csv').exists())
        self.generator.side_effect = None
        self.generate()
        materialize(self.work)
        self.assertEqual(self.csv_rows()[0]['basic_rephrase'], 'They took a seat.')

    def test_fact_sheet_uses_bound_specs_and_retained_corpus_statistics(self):
        self.make_pool([fixtures.source(), fixtures.source('x:2', 'Others sat down.')])
        self.annotate()
        # Selection uses native confidence, independently of the lower probability.
        write_json(self.work / 'generation-selection.json', {'enabled': True, 'min_confidence': .8})
        self.generate()
        materialize(self.work)
        facts = (self.work / 'exports/parapv-factsheet.md').read_text()
        blocks = [json.loads(block.split('\n```', 1)[0]) for block in facts.split('```json\n')[1:]]
        statistics, spec = blocks
        self.assertEqual(statistics['selected_sources'], 2)
        self.assertEqual(statistics['original_records'], 2)
        self.assertEqual(statistics['corpora']['paws']['selected_sources'], 2)
        self.assertIn('PAWS', statistics['corpora']['paws']['description'])
        self.assertEqual(spec['metadata_annotation_mode'], 'full-construction')
        for mode in ('basic', 'pv-span'):
            self.assertEqual(spec['generation'][mode],
                             read_json(batch.directory(self.work, 'generation', mode) / 'config.json'))
        saved = read_json(self.work / 'annotation/full-construction/config.json')
        self.assertEqual(spec['source_annotation']['full-construction'], saved)
        self.assertEqual(spec['generation_selection']['policy']['min_confidence'], .8)

    def test_existing_writer_lock_preserves_exports(self):
        self.annotate()
        self.generate()
        materialize(self.work)
        before = {p: file_hash(p) for p in (self.work / 'exports').rglob('*') if p.is_file()}
        with lock(batch.directory(self.work, 'generation')):
            with self.assertRaisesRegex(ValueError, 'another process'):
                materialize(self.work)
        self.assertTrue(all(file_hash(p) == sha for p, sha in before.items()))


class DatasetContractTests(unittest.TestCase):
    def fixture(self, count=1):
        sources = [{'source_id': f's:{i:05}', 'source_sentence': f'Source {i}.', 'target_pv': 'sat down',
                    'record_ids': [f'r:{i}'], 'contributions': [{'record_id': f'r:{i}'}]}
                   for i in range(count)]
        results = {mode: ([{'source_id': s['source_id'], 'generation_stage': 'generation',
                           'selected_reference_sentence': f'{mode}: {s["source_sentence"]}'} for s in sources], [])
                   for mode in ('basic', 'pv-span')}
        annotations = {s['source_id']: {'status': 'completed', 'confidence': None,
                                      'probabilities': {'verb_particle': .1, 'verb_preposition': .2,
                                                        'other': .3, 'unclear': .4}} for s in sources}
        return sources, results, annotations

    def test_full_approved_cohort_size_and_deterministic_source_order(self):
        sources, results, annotations = self.fixture(12857)
        summary, data, metadata = dataset_rows(list(reversed(sources)), results, annotations)
        self.assertEqual(summary['rows'], 12857)
        self.assertEqual([r['id'] for r in data], list(range(1, 12858)))
        self.assertEqual([r['id'] for r in metadata], [r['id'] for r in data])
        self.assertEqual([r['source'] for r in data], [s['source_sentence'] for s in sources])
        for source, meta in zip(sources, metadata):
            self.assertEqual(meta['record_ids'], source['record_ids'])
            self.assertEqual(meta['jev_annotation']['verb_construction']['probabilities'], annotations[source['source_id']]['probabilities'])
            self.assertIsNone(meta['jev_annotation']['verb_construction']['confidence'])

    def test_incomplete_record_tracking_and_historical_selection_are_rejected(self):
        sources, results, annotations = self.fixture()
        sources[0]['record_ids'] = []
        with self.assertRaisesRegex(ValueError, 'record tracking'):
            dataset_rows(sources, results, annotations)
        sources[0]['record_ids'] = ['r:0']
        results['basic'][0][0]['generation_stage'] = 'imported'
        with self.assertRaisesRegex(ValueError, 'current-run'):
            dataset_rows(sources, results, annotations)


if __name__ == '__main__':
    unittest.main()
