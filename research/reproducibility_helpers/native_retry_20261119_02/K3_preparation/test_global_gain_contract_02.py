"""Protect physical identity, no-input behavior, and independent replay boundaries."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from tools import shared_half_globalgain_native as native
from tools import prepare_shared_half_globalgain as prepared
from tools import collect_shared_half_globalgain as collected
from tools.prepare_shared_K3_half_R3 import support

B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')


def request():
    old=B/'work/K3_cowdog24p_R1_01/yasharkhiabanian/t11-cowdog24p-7186ccf48ed9/deployment.json'
    req=json.loads(old.read_bytes())['request']
    req.update(schema=native.REQUEST_SCHEMA, mode=native.MODE,
        correction_proposal_sha256=native.PROPOSAL_SHA256,
        class_gain_spec_by_role=native.class_gain_specs(),global_sensory_gain_by_role=native.global_gains())
    return req


class GlobalGainContract(unittest.TestCase):
    def test_exact_registered_request(self):
        req=request();self.assertIs(native.validate_request(req),req)
        self.assertEqual(req['parameters_by_role']['reference'],req['parameters_by_role']['candidate'])
        self.assertEqual(req['class_gain_spec_by_role']['reference'],req['class_gain_spec_by_role']['candidate'])

    def test_reject_unregistered_gain(self):
        for value in (0.,.6,-.5,1.,float('nan'),float('inf'),True):
            req=request();req['global_sensory_gain_by_role']['candidate']=value
            with self.subTest(value=value),self.assertRaises(ValueError):native.validate_request(req)

    def test_reject_reference_or_extra_or_boolean_factor(self):
        for gains in ({'reference':.5,'candidate':.5},{'reference':True,'candidate':.5},
                      {'reference':1.,'candidate':.5,'other':1.}):
            req=request();req['global_sensory_gain_by_role']=gains
            with self.assertRaises(ValueError):native.validate_request(req)

    def test_scalar_changes_DATA_only_and_does_not_mutate_input(self):
        req=request();e=np.arange(540*30*3,dtype=np.float64).reshape(540,30,3)/100000.
        saved=e.copy();original=np.ones((30,3),dtype=np.float64)
        inputs=native.parent.HeadInputs(req,e)
        for role,g in (('reference',1.),('candidate',.5)):
            result=native.route_evidence('data',original,27,role,inputs)
            np.testing.assert_array_equal(result,e[27]*g)
        np.testing.assert_array_equal(native.route_evidence('anchor',original,27,'technical-anchor',inputs),original)
        np.testing.assert_array_equal(e,saved)

    def test_reference_returns_same_bytes_and_zero_has_no_added_evidence(self):
        req=request();e=np.zeros((540,30,3),dtype=np.float64)
        self.assertIs(native.scaled_input_evidence(e,req,'reference'),e)
        for role in ('reference','candidate'):
            result=native.scaled_input_evidence(e,req,role)
            self.assertEqual(result.dtype,np.float64);self.assertFalse(result.any())

    def test_reject_invalid_evidence(self):
        for evidence in (np.ones((30,3),dtype=np.float32),np.ones((29,3),dtype=np.float64),
                         np.full((30,3),-1.,dtype=np.float64),np.full((30,3),np.nan,dtype=np.float64)):
            with self.assertRaises(ValueError):native.scaled_input_evidence(evidence,request(),'candidate')

    def test_proofs_distinguish_registered_and_applied_control_gain(self):
        req=request();data=native.proof_metadata(req,'candidate','data');control=native.proof_metadata(req,'candidate','control')
        self.assertEqual(data['registered_global_sensory_gain'],.5)
        self.assertEqual(data['global_sensory_gain_applied'],.5)
        self.assertEqual(control['registered_global_sensory_gain'],.5)
        self.assertEqual(control['global_sensory_gain_applied'],1.)
        self.assertNotIn('registered_global_sensory_gain',native.proof_metadata(req,'technical-anchor','anchor'))

    def test_model_identity_changes_and_original_anchors_stay_exact(self):
        req=request();base='0'*64
        self.assertNotEqual(native.head_identity(base,req,'candidate'),native.head_identity(base,req,'reference'))
        self.assertEqual(native.head_identity(base,req,'technical-anchor',mode='anchor'),base)

    def test_one_original_readout_and_R1_only(self):
        req=request();params=req['parameters_by_role']['candidate'];spec=req['class_gain_spec_by_role']['candidate']
        native.validate_stage(req,'candidate',spec,params,[0],'all',[25.])
        for repeats,phase,threshold in (([0,1],'all',[25.]),([0],'pilot',[25.]),([0],'all',[20.])):
            with self.assertRaises(ValueError):native.validate_stage(req,'candidate',spec,params,repeats,phase,threshold)

    def test_generated_builder_and_raw_collector_bind_gain(self):
        half=support(B/'output/filtered_wang_fit_20261118_01_independent/half_rank_one_preparation_01/half_rank_one_support_01.py')
        fn,source=prepared.builder(half)
        self.assertIn('global_sensory_gain_by_role=worker.global_gains()',source)
        ns,sources,raw,arm=collected.collector(half)
        self.assertIn('native.scaled_input_evidence(inputs["candidate_evidence"],request,role)',raw)
        self.assertIn('global_sensory_gain=ctx["request"]["global_sensory_gain_by_role"][role]',sources['collect'])
        keys=collected.previous.PHYSICAL_ARRAYS
        self.assertEqual(len(keys),13)
        original={k:np.array([1.,2.],dtype=np.float64) for k in keys}
        self.assertEqual(set(collected.previous.exact_reference_arrays(original,original)),keys)
        for key in keys:
            changed={k:v.copy() for k,v in original.items()};changed[key][1]=3.
            with self.subTest(physical_array=key),self.assertRaises(ValueError):
                collected.previous.exact_reference_arrays(original,changed)
        self.assertTrue(callable(fn));self.assertTrue(callable(ns['collect']))


if __name__=='__main__':unittest.main(verbosity=2)
