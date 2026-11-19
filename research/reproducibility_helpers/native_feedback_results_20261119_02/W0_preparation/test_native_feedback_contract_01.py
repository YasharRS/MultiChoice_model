"""Ensure the new coupled study cannot alter undeclared model components."""
from copy import deepcopy
from pathlib import Path
import sys,unittest
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R))
from tools import w0_native_feedback_contract as c
from tools import w0_native_feedback_gpu as gpu

def request():
    a,b=c.parameter_pair()
    x={k:'bound_elsewhere_by_context' for k in c.REQUEST_FIELDS}
    x.update(schema=c.REQUEST_SCHEMA,task='4class',phase='all',feedback_proposal_review_sha256=c.PROPOSAL_REVIEW_SHA256,
        trials=[dict(id='reference-selected-head',parameters=a,repeat_ids=[0],threshold_hz=25.,thresholds_hz=[25.],class_gain_spec=c.zero_gain_spec(4)),
                dict(id='candidate-native-feedback-NMDA-Cow',parameters=b,repeat_ids=[0],threshold_hz=25.,thresholds_hz=[25.],class_gain_spec=c.candidate_spec())])
    return x

class Scope(unittest.TestCase):
    def validate(self,x):return c.validate_trials(x,c.parameter_pair()[0],c.zero_gain_spec(4),c.RETAINED_REFERENCE)
    def test_exact_pair_admitted(self):self.assertEqual(self.validate(request()),[0])
    def test_extra_human_payload_rejected(self):
        x=request();x['human_rows']=[1]
        with self.assertRaises(ValueError):self.validate(x)
    def test_undeclared_circuit_change_rejected(self):
        x=request();x['trials'][1]['parameters']['gaba_decay_ms']=6.
        with self.assertRaises(ValueError):self.validate(x)
    def test_wrong_gain_rejected(self):
        x=request();x['trials'][1]['class_gain_spec']=c.gain_spec([0.,-.03,0.],4)
        with self.assertRaises(ValueError):self.validate(x)
    def test_changed_reference_rejected(self):
        x=request();x['trials'][0]['class_gain_spec']=c.candidate_spec()
        with self.assertRaises(ValueError):self.validate(x)
    def test_fake_primary_contract_rejected(self):
        x=request();x['schema']=c.parent.REQUEST_SCHEMA
        with self.assertRaises(ValueError):self.validate(x)
    def test_premature_R3_rejected(self):
        x=request()
        for t in x['trials']:t['repeat_ids']=[0,1,2]
        with self.assertRaises(ValueError):self.validate(x)
    def test_fresh_only_cache(self):
        self.assertEqual(gpu.no_cache(None,None,[],None,None,None),({'parents':[],'physical_prefixes':[]},[]))
        with self.assertRaises(ValueError):gpu.no_cache(None,None,['foreign'],None,None,None)
    def test_builder_and_collector_transformations_compile(self):
        a,s=gpu.prepare_function();b,t=gpu.collector_function()
        self.assertTrue(callable(a) and callable(b))
        self.assertIn('tools/w0_native_feedback_contract.py',s)
        self.assertIn('native.valid_trial(trial',t)

if __name__=='__main__':unittest.main()
