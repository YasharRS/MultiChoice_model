import copy,unittest
import numpy as np
from tools import w0_sensory_variance_contract as native
from decision.synaptic_precision import SynapticCircuit,mean_matched_schedule
from decision.config import WangConfig
from decision.inputs import RateSchedule


def request():
    reference,candidate=native.parameter_pair()
    result={key:'bound_immutable_identity' for key in native.REQUEST_FIELDS}
    result.update(schema=native.REQUEST_SCHEMA,task='4class',phase='all',
        sensory_variance_proposal_review_sha256=native.PROPOSAL_REVIEW_SHA256,
        trials=[dict(id=name,parameters=value,repeat_ids=[0],threshold_hz=25.,thresholds_hz=[25.],class_gain_spec=native.zero_gain_spec(4))
            for name,value in [('reference-selected-head',reference),('candidate-sensory-variance-a1p5',candidate)]])
    return result


class RegisteredVariance(unittest.TestCase):
    def validate(self,value):
        return native.validate_trials(value,native.parameter_pair()[0],native.zero_gain_spec(4),native.RETAINED_REFERENCE)
    def test_exact_pair(self):self.assertEqual(self.validate(request()),[0])
    def test_only_sensory_event_scale_differs(self):
        a,b=native.parameter_pair();self.assertEqual({k for k in a if a[k]!=b[k]},{'sensory_event_scale'})
        self.assertEqual((a['sensory_event_scale'],b['sensory_event_scale']),(1.,1.5))
    def test_unregistered_amplitudes_rejected(self):
        for value in (.5,1.,2.,2.5):
            r=request();r['trials'][1]['parameters']['sensory_event_scale']=value
            with self.assertRaises(ValueError):self.validate(r)
    def test_class_strength_and_NMDA_cannot_drift(self):
        for mode in ('strength','NMDA'):
            r=request()
            if mode=='strength':r['trials'][1]['class_gain_spec']['multipliers'][1]=1.01
            else:r['trials'][1]['parameters']['tau_nmda_ms']=100.
            with self.assertRaises(ValueError):self.validate(r)
    def test_wrong_reference_and_extra_field_rejected(self):
        for mode in ('reference','extra'):
            r=request()
            if mode=='reference':r['trials'][0]['parameters']['inhibition_scale']=1.1
            else:r['trials'][1]['free_DT_slope']=2.
            with self.assertRaises(ValueError):self.validate(r)
    def test_scope_readout_or_repeat_cannot_change(self):
        for mode in ('phase','threshold','repeats','review'):
            r=request()
            if mode=='phase':r['phase']='pilot'
            elif mode=='threshold':r['trials'][1]['thresholds_hz']=[20.]
            elif mode=='repeats':r['trials'][1]['repeat_ids']=[0,1,2]
            else:r['sensory_variance_proposal_review_sha256']='different'
            with self.assertRaises(ValueError):self.validate(r)
    def test_mean_and_zero_for_nonuniform_time_class_input(self):
        cfg=WangConfig(4,batch_size=2,total_neurons=4000,duration_ms=1.)
        rates=np.arange(80,dtype=np.float64).reshape(10,2,4)*7.
        ref=SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.)
        candidate=SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.,sensory_event_scale=1.5)
        physical=mean_matched_schedule(RateSchedule(rates,dt_ms=.1),cfg,[ref,candidate]).rates_hz
        self.assertTrue(np.array_equal(physical[:,0],rates[:,0]))
        self.assertTrue(np.allclose(physical*np.asarray([1.,1.5])[None,:,None],rates,rtol=8*np.finfo(float).eps,atol=0))
        self.assertTrue(np.array_equal(physical[rates==0],np.zeros_like(physical[rates==0])))


if __name__=='__main__':unittest.main()
