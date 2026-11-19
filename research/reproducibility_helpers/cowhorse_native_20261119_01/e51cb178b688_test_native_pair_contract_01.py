from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from tools import shared_K3_cowhorse_pair_native as native
from tools import prepare_shared_K3_cowhorse_pair as prepared
from tools import collect_shared_K3_cowhorse_pair as collected
from tools.shared_K3_cowhorse_pair_support import paired_support
from tools.prepare_shared_K3_half_R3 import support
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
D=B/'work/K3_CowHorse_feature_R1_03/yasharkhiabanian/t11-cowhorsefeat-a84be87b8581/deployment.json'
def request():return json.loads(D.read_bytes())['request']
def inputs():
    pair=json.loads((O/'K3_CowHorse_pair_input_export_01/export_manifest.json').read_bytes())
    return SimpleNamespace(request=request(),candidate=np.load(pair['payloads']['reference_evidence']['path']),
                           correction=np.load(pair['payloads']['candidate_evidence']['path']))
class NativePairContract(unittest.TestCase):
    def test_exact_request_uses_two_distinct_declared_heads(self):
        req=request();self.assertIs(native.validate_request(req),req)
        self.assertNotEqual(req['correction_input_identity']['roles']['reference'],req['correction_input_identity']['roles']['candidate'])
        self.assertEqual(req['parameters_by_role']['reference'],req['parameters_by_role']['candidate'])
        self.assertEqual(native.global_gains(),dict(reference=1.,candidate=1.))
    def test_nested_identity_cannot_mutate_registered_constant(self):
        req=request();req['correction_input_identity']=native.correction_identity()
        req['correction_input_identity']['roles']['candidate']['head_file_sha256']='0'*64
        with self.assertRaises(ValueError):native.validate_request(req)
        self.assertNotEqual(native.correction_identity()['roles']['candidate']['head_file_sha256'],'0'*64)
    def test_reject_changed_gain_parameter_or_unregistered_field(self):
        for field in ('gain','tau','extra'):
            req=request()
            if field=='gain':req['global_sensory_gain_by_role']['candidate']=.5
            elif field=='tau':req['parameters_by_role']['candidate']['excitatory_tau_ms']=25.
            else:req['foreign_model']=True
            with self.subTest(field=field),self.assertRaises(ValueError):native.validate_request(req)
    def test_actual_routing_uses_corrected_evidence_for_every_image(self):
        value=inputs();original=np.ones((30,3),dtype=np.float64)
        for role,expected in [('reference',value.candidate),('candidate',value.correction)]:
            actual=np.stack([native.route_evidence('data',original,i,role,value) for i in range(540)])
            np.testing.assert_array_equal(actual,expected)
    def test_original_anchor_including_zero_stays_exact(self):
        value=inputs();original=np.zeros((30,3),dtype=np.float64)
        np.testing.assert_array_equal(native.route_evidence('anchor',original,17,'technical-anchor',value),original)
        self.assertEqual(native.head_identity('0'*64,request(),'technical-anchor',mode='anchor'),'0'*64)
    def test_collector_rejects_corrupted_role_evidence(self):
        value=inputs();arrays=dict(candidate_evidence=value.candidate,correction_evidence=value.correction)
        for role in ('reference','candidate'):self.assertTrue(np.isfinite(native.effective_data_evidence(arrays,request(),role)).all())
        arrays['correction_evidence']=value.correction.copy();arrays['correction_evidence'][0,0,0]+=1e-7
        with self.assertRaises(ValueError):native.effective_data_evidence(arrays,request(),'candidate')
    def test_proofs_name_actual_head_and_original_control_scope(self):
        req=request()
        for role in ('reference','candidate'):
            proof=native.proof_metadata(req,role,'data');control=native.proof_metadata(req,role,'control')
            self.assertEqual(proof['effective_DATA_head_file_sha256'],req['correction_input_identity']['roles'][role]['head_file_sha256'])
            self.assertEqual(proof['global_sensory_gain_applied'],1.)
            self.assertIsNone(control['effective_DATA_head_file_sha256'])
        self.assertNotEqual(native.head_identity('0'*64,req,'reference'),native.head_identity('0'*64,req,'candidate'))
    def test_no_changed_readout_or_repeat_is_admitted(self):
        req=request();p=req['parameters_by_role']['candidate'];spec=req['class_gain_spec_by_role']['candidate']
        native.validate_stage(req,'candidate',spec,p,[0],'all',[25.])
        for reps,phase,hz in [([0,1],'all',[25.]),([0],'pilot',[25.]),([0],'all',[20.])]:
            with self.assertRaises(ValueError):native.validate_stage(req,'candidate',spec,p,reps,phase,hz)
    def test_builder_and_raw_reader_use_distinct_pair_and_all13_reference_arrays(self):
        half=paired_support(support(O.parent/'filtered_wang_fit_20261118_01_independent/half_rank_one_preparation_01/half_rank_one_support_01.py'),O/'K3_CowHorse_pair_input_export_01/export_manifest.json')
        fn,source=prepared.builder(half);ns,sources,raw,arm=collected.collector(half)
        self.assertIn('correction_input_identity=worker.correction_identity()',source)
        self.assertIn('overlays[worker.CORRECTION_ASSET_FILE]',source)
        self.assertIn('expected=native.effective_data_evidence(inputs,request,role)',raw)
        self.assertIn('effective_head_identity=',sources['collect'])
        self.assertTrue(callable(fn));self.assertTrue(callable(ns['collect']))
        fields=collected.previous.PHYSICAL_ARRAYS;self.assertEqual(len(fields),13)
        original={key:np.array([1.,2.]) for key in fields}
        for key in fields:
            changed={name:value.copy() for name,value in original.items()};changed[key][0]=3.
            with self.subTest(field=key),self.assertRaises(ValueError):collected.previous.exact_reference_arrays(original,changed)
if __name__=='__main__':unittest.main(verbosity=2)
