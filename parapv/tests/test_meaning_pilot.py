import copy
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from parapv.experiments import meaning as p
from parapv.io import events, read_json, file_hash, write_json

class MeaningTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work=Path(self.tmp.name)
        self.pairs=[{'pair_id':str(i),'source_id':str(i//2),'corpus':'fixture','prompt_mode':'basic' if i%2==0 else 'pv-span',
                     'source_sentence':f'He carried out task {i}.','reference_sentence':f'He performed task {i}.'} for i in range(50)]
        self.trials=[{'pair_id':v['pair_id'],'workflow':w,'repeat':r,'meaning_preserved_probability_yes':.8}
                     for v in self.pairs for w in ('bundled','two-stages','sequential') for r in (1,2,3)]
        self.baseline=patch.object(p,'load_baseline',return_value=({'jev_endpoint':'https://jevmodel.org/v1/systemone'},self.pairs))
        self.baseline.start();self.addCleanup(self.baseline.stop)
        m=patch.object(p,'rows_for',return_value=([],self.trials));m.start();self.addCleanup(m.stop)
        self.client=Mock(model='jev-1.13.0',endpoint='https://jevmodel.org/v1/systemone')
        self.client.request.return_value=self.raw()
        self.factory=Mock(return_value=self.client)
        self.clock=itertools.count()
        self.directory=self.work/'jev-pilots/meaning-v1'
    def raw(self,full=.7,core=.8,model='jev-1.13.0'):
        return {'model':model,'answers':{p.FULL:{'noul':full},p.CORE:{'noul':core}},'usage':{'input_tokens':100}}
    def execute(self,**kwargs):
        return p.execute_pilot(self.work,judge_factory=self.factory,clock=lambda:next(self.clock),**kwargs)
    def hashes(self, reports=True):
        return {str(f):file_hash(f) for f in self.work.rglob('*') if f.is_file() and (reports or 'reports' not in f.parts)}
    def test_preview_payload_exact_inputs_and_frozen_resume(self):
        before=self.hashes();preview=self.execute()
        self.assertEqual(before,self.hashes());self.factory.assert_not_called()
        self.assertEqual(set(preview['sample_request']['questions']),{p.FULL,p.CORE})
        self.assertNotIn('prompt_mode',preview['sample_request']['state'])
        s=self.execute(run=True)
        self.assertEqual(s['successful_calls'],150)
        self.assertEqual(events(self.directory/'pairs.jsonl'),self.pairs)
        self.assertEqual(len({call.args[2] for call in self.client.request.call_args_list}),150)
        self.execute(run=True);self.assertEqual(self.client.request.call_count,150)
        with patch.object(p,'PROMPT','changed'):
            with self.assertRaises(ValueError):self.execute(run=True)
        before=self.hashes(False)
        with patch.object(p,'configuration',side_effect=AssertionError('offline')):
            self.assertEqual(s,self.execute(report_only=True))
        self.assertEqual(before,self.hashes(False))
    def test_retry_keys_resume_and_missing_usage(self):
        first=[]
        def reply(state,questions,key):
            if not first:first.append(key)
            if first[0]==key:raise TimeoutError('retry')
            return self.raw()
        self.client.request.side_effect=reply
        s=self.execute(run=True)
        self.assertEqual(s['successful_calls'],149);self.assertEqual(self.client.request.call_count,152)
        self.assertIsNone(s['accounting']['estimated_cost_usd'])
        self.client.request.side_effect=None
        s=self.execute(run=True)
        self.assertEqual(s['successful_calls'],150);self.assertEqual(self.client.request.call_args.args[2],first[0])
        self.assertEqual(events(self.directory/'attempts.jsonl')[-1]['attempt'],4)
    def test_model_drift_and_corruption(self):
        self.client.request.return_value=self.raw(model='jev-2.0.0')
        with self.assertRaisesRegex(ValueError,'model drift'):self.execute(run=True)
        self.assertEqual(self.client.request.call_count,1)
        with self.assertRaises(ValueError):self.execute(run=True)
        self.assertEqual(self.execute(report_only=True)['accounting']['input_tokens_known'],100)
        c=read_json(self.directory/'config.json');c['prompt']='changed'
        write_json(self.directory/'config.json',c)
        with self.assertRaises(ValueError):self.execute(report_only=True)
    def test_metrics_review_sort_and_usage(self):
        s=self.execute(run=True)
        self.assertEqual(s['accounting']['input_tokens_known'],15000)
        self.assertAlmostEqual(s['accounting']['estimated_cost_usd'],.0099)
        full=s['metrics'][p.FULL]['all']['cutoffs']
        self.assertEqual(full['0.7']['yes'],50);self.assertEqual(full['0.8']['yes'],0)
        self.assertEqual(full['0.8']['baseline_comparison']['bundled']['switches'],50)
        self.assertEqual(len(s['core_yes_full_no']['0.8']),50)
        review=(self.directory/'reports/paraphrase-review.md').read_text()
        self.assertEqual(review.count('## Full 0.70'),50)
        self.assertNotIn('**Source:**',review)
        c,items=p.load_frozen(self.directory)
        log=events(self.directory/'attempts.jsonl')
        for field,value in [('probabilities',{}),('usage',{}),('duration_seconds',-1)]:
            changed=copy.deepcopy(log);changed[1][field]=value
            with self.assertRaises(ValueError):p.replay(c,items,changed)
    def test_invalid_probability_and_interrupt(self):
        for value in (True,None,float('nan'),1.01):
            with self.assertRaises(ValueError):p.parse_answers(self.raw(full=value),{'model':'jev-1.13.0','questions':p.QUESTIONS})
        self.client.request.side_effect=KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):self.execute(run=True)
        self.client.request.side_effect=None
        self.assertEqual(self.execute(run=True)['successful_calls'],150)

if __name__=='__main__':unittest.main()
