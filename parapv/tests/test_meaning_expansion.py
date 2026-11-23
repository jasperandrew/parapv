import copy
from pathlib import Path
import unittest
from unittest.mock import patch
from parapv.experiments import meaning_expansion as expansion, meaning as pilot
from parapv.io import digest, events, file_hash, read_json, write_json
from parapv.tests import test_meaning_pilot as fixtures


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.MeaningTests(methodName='runTest')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.work=self.fixture.work
        self.fixture.execute(run=True)
        self.parent=self.work/'jev-pilots/meaning-v1'
        self.parent_hashes={f.name:file_hash(f) for f in self.parent.iterdir() if f.is_file()}
        self.additions=[]
        for i in range(50,250):
            item=copy.deepcopy(self.fixture.pairs[i%50])
            item.update(pair_id=str(i),source_id=str(i//2),source_sentence=f'New source {i//2}.',reference_sentence=f'New reference {i}.')
            self.additions.append(item)
        self.selection=patch.object(expansion,'select_additions',return_value=(self.additions,{'fixture':'hash'}))
        self.selection.start();self.addCleanup(self.selection.stop)
        self.fixture.client.request.reset_mock()
        self.directory=self.work/'jev-pilots/meaning-v2-250'
    def execute(self,**kwargs):
        return expansion.execute(self.work,judge_factory=self.fixture.factory,**kwargs)
    def test_retain_exact_results_only_charge_new_calls_and_resume(self):
        preview=self.execute()
        self.assertFalse(self.directory.exists())
        self.assertEqual(preview['new_calls'],600)
        result=self.execute(run=True)
        self.assertEqual(self.fixture.client.request.call_count,600)
        self.assertEqual(result['successful_calls'],750)
        self.assertEqual(result['new_successful_calls'],600)
        self.assertEqual(result['accounting']['attempts'],600)
        self.assertEqual(result['retained_accounting']['attempts'],150)
        self.assertEqual(result['groups']['retained']['items'],50)
        self.assertEqual(result['groups']['new']['items'],200)
        self.assertEqual(result['metrics'][pilot.FULL]['all']['cutoffs']['0.7']['baseline_comparison']['bundled']['compared_items'],50)
        self.assertEqual(events(self.directory/'pairs.jsonl')[:50],self.fixture.pairs)
        calls=self.fixture.client.request.call_args_list
        parent_sentences={p['source_sentence'] for p in self.fixture.pairs}
        self.assertTrue(all(not any(sentence in c.args[0] for sentence in parent_sentences) for c in calls))
        for field in ('prompt','questions','jev_model','jev_endpoint'):
            self.assertEqual(read_json(self.directory/'config.json')[field],read_json(self.parent/'config.json')[field])
        with patch.object(expansion,'configuration',side_effect=AssertionError('frozen')):
            self.execute(run=True)
            self.assertEqual(self.execute(report_only=True),result)
        self.assertEqual(self.fixture.client.request.call_count,600)
        self.assertEqual(self.parent_hashes,{f.name:file_hash(f) for f in self.parent.iterdir() if f.is_file()})
        csv=(self.directory/'reports/items.csv').read_text()
        self.assertIn('retained',csv);self.assertIn('new',csv)
        self.assertEqual((self.directory/'reports/paraphrase-review.md').read_text().count('## Full '),250)
    def test_errors_stop_retry_and_snapshot_corruption(self):
        self.fixture.client.request.side_effect=TimeoutError('technical')
        result=self.execute(run=True)
        self.assertEqual(self.fixture.client.request.call_count,3)
        keys=[c.args[2] for c in self.fixture.client.request.call_args_list]
        self.assertEqual(len(set(keys)),1)
        self.assertEqual(result['successful_calls'],150)
        self.fixture.client.request.side_effect=None
        result=self.execute(run=True)
        self.assertEqual(result['successful_calls'],750)
        bundle=read_json(self.directory/'inherited.json')
        bundle['attempts'][1]['probabilities'][pilot.FULL]=0.01
        write_json(self.directory/'inherited.json',bundle)
        with self.assertRaisesRegex(ValueError,'inherited snapshot'):
            self.execute(report_only=True)
    def test_preparation_rejects_incomplete_parent_and_same_name(self):
        c,pairs=pilot.load_frozen(self.parent)
        with self.assertRaises(ValueError):
            expansion.validate_parent({'config':c,'pairs':pairs,'attempts':[]})
        with self.assertRaises(ValueError):self.execute(name='meaning-v1')
        with self.assertRaises(ValueError):self.execute(run=True,report_only=True)

if __name__=='__main__':unittest.main()
