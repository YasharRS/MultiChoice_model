import json
from pathlib import Path
import numpy as np
import pytest
from bridge.data import sha256
from bridge.evidence import EvidenceModel
from bridge.schedule import construct_schedule
from decision.readout import causal_rates,threshold_readout
from tools.collect_bridge_comparison import verify_batch,comparison_diagnostics


class LocalInventory:
    def __init__(self,root):self.root=root
    def get(self,name):return self.root/name
    def json(self,name):return json.loads(self.get(name).read_text())
    def bound(self,name,entry):
        p=self.get(name);assert p.stat().st_size==entry["bytes"] and sha256(p)==entry["sha256"];return p


def test_saved_long_window_raw_readout_identity_and_padding(tmp_path):
    k=3;prefix=tmp_path/'comparison_outputs/batches/batch_0000';prefix.mkdir(parents=True)
    x=np.zeros((1,30,400),dtype=np.uint16);x[0,0,0]=2
    w=np.zeros((k,400));w[:,:3]=np.eye(3)
    model=EvidenceModel(('a','b','c'),'soft','global_sum',False,w,np.ones(400),1.,{})
    sample=dict(source_id='a/source',relative_path='a/image.png',label=0,class_name='a',noise_level=0.)
    data=dict(classes=['a','b','c'],samples={'test_clean':[sample]},arrays={'global_sum':{'test_clean':x}})
    item=dict(split='test_clean',index=0,repeat=0);items=[item]+[None]*19
    evidence=np.zeros((20,30,k));evidence[0]=model.transform(x)[0]
    gain=80.;schedule=construct_schedule(evidence,gain,offset_ms=1050)
    counts=np.zeros((20,k,30000),dtype=np.uint16);counts[0,0,600]=240;counts[0,0,620]=240
    time=np.arange(30000)*.1
    raw=dict(pool_counts=counts,time_ms=time,raster_indices=np.tile(np.arange(240),2),
             raster_times_ms=np.repeat([60.,62.],240),raster_trial_ids=np.zeros(480,dtype=int),raster_pool_ids=np.zeros(480,dtype=int),
             raster_i_indices=np.array([],dtype=int),raster_i_times_ms=np.array([]),raster_i_trial_ids=np.array([],dtype=int),raster_i_pool_ids=np.array([],dtype=int))
    np.savez_compressed(prefix/'activity.npz',**raw,input_evidence=evidence,gain_hz=gain)
    readout=threshold_readout(causal_rates(counts),time);np.savez_compressed(prefix/'readout.npz',**readout)
    cid='map|g2|w1000'
    row=dict(trial_uid=f'evaluating/{cid}/test_clean/0/r0',stage='evaluating',candidate=cid,batch=0,slot=0,split='test_clean',source_index=0,
             source_id=sample['source_id'],relative_path=sample['relative_path'],label=0,class_name='a',noise_level=0.,repeat=0,
             choice=0,choice_class='a',tie=False,timeout=False,crossing_time_ms=62.,neural_latency_ms=12.,rate_gap_hz=40.,
             input_mean_hz=schedule[500:10500].mean(axis=0)[0].tolist(),input_peak_hz=[160.,0.,0.],gain_multiplier=2.,gain_hz=80.,window_ms=1000.)
    (prefix/'trials.json').write_text(json.dumps([row]))
    meta=dict(items=items,stage='evaluating',candidate=cid,index=0,valid_slots=[0],padded_slots=list(range(1,20)),model_sha256='modelhash',
              native_seed=1729,window_ms=1000.,gain=2.,input_window_ms=[50.,1050.],raster_slot=0,
              bin_boundaries_ms=(np.rint(np.linspace(50,1050,31)/.1)*.1).tolist(),
              artifacts={name:dict(bytes=(prefix/name).stat().st_size,sha256=sha256(prefix/name)) for name in ('activity.npz','readout.npz','trials.json')})
    (prefix/'batch.json').write_text(json.dumps(meta))
    inv=LocalInventory(tmp_path)
    rows=verify_batch(inv,0,data,model,2.,1000.,'evaluating',cid,items,model_sha='modelhash')
    assert len(rows)==1 and rows[0]['choice']==0
    summary=comparison_diagnostics(rows,data['classes'])
    assert summary['input_window_ms']==[50.,1050.]
    assert '1000 ms' in summary['input_strength_units']
    np.testing.assert_allclose(summary['active_window_input_mean_hz_by_pool'],row['input_mean_hz'])
    with pytest.raises(ValueError,match='different evidence durations'):
        comparison_diagnostics(rows+[dict(rows[0],window_ms=500.)],data['classes'])
    meta['padded_slots']=[];(prefix/'batch.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='Padding'):verify_batch(inv,0,data,model,2.,1000.,'evaluating',cid,items,model_sha='modelhash')
