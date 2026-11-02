from pathlib import Path
from copy import deepcopy
import numpy as np
import pytest
from tools.native_gain_source import derive
from behavioral.research.native_gain_plan import make_plan,reconstruct_plan,dispatch,NATIVE_SEED,BACKEND
from bridge.native_gain_capsule import batch_input

ROOT=Path(__file__).resolve().parents[1]


def test_native_program_is_the_declared_qualified_derivation():
    for kind,parent,target in (('plan','behavioral/research/native_link_plan.py','behavioral/research/native_gain_plan.py'),
        ('gpu','behavioral/research/input_compression_gpu.py','behavioral/research/native_gain_gpu.py'),
        ('validation','behavioral/research/input_compression_validation.py','behavioral/research/native_gain_validation.py'),
        ('collector','tools/collect_native_link.py','tools/collect_native_gain.py')):
        assert derive((ROOT/parent).read_bytes(),kind)==(ROOT/target).read_bytes()


def test_disjoint_quarter_gain_shards_preserve_all7200_actual_R1_slots():
    from tests.test_shared_variability_native import inputs
    cap,candidate,_=inputs(4);cap.human_contexts={g+'_'+str(i):{} for g in ('source','subject') for i in range(5)}
    cap.cases.update({c:dict(mapping_sha256=c) for c in cap.human_contexts});seen=set()
    for group in ('source','subject'):
        plan=make_plan(cap,'4class',candidate,[c for c in cap.human_contexts if c.startswith(group+'_')]);assert len(plan['batches'])==183
        for b in plan['batches'][3:]:
            assert b['setting']['input_compression']==dict(gain_fraction=.25,contrast_fraction=1.)
            for slot,item in enumerate(b['items']):
                if item is None:continue
                key=b['setting']['evidence_case'],item['index'];assert key not in seen;seen.add(key);assert item['repeat']==0 and slot==item['expected_slot']
        job=dict(tasks=['4class'],native_execution=BACKEND,required_GPU_workers=2,native_seed=NATIVE_SEED,native_plan=plan,recurrent_fitting=False,snn_training=False,human_data_uploaded=False)
        assert reconstruct_plan(job,cap)==plan
        bad=deepcopy(plan);bad['batches'][3]['setting']['input_compression']['gain_fraction']=.5
        with pytest.raises(ValueError):dispatch(bad)
    assert len(seen)==7200


def test_quarter_gain_is_global_no_image_normalization_and_controls_keep_Hz():
    from tests.test_shared_variability_capsule import Capsule
    from behavioral.research.connector_gpu import batch_input as original
    from decision.config import WangConfig
    from decision.extended import ExtendedCircuit
    cap=Capsule();cap.task='4class';cap.classes=('car','cow','cup','pear');cap.human_contexts={'source_0':{}};cap.cases['source_0']=dict(mapping_sha256='fixed')
    cap.raw=np.tile([.2,.5,1.,.4],(30,1));cap.raw[5]=0
    setting=dict(evidence_case='source_0',window_ms=1000.,contrast=1.,gain=8.,circuit=ExtendedCircuit().to_dict(),input_compression=dict(gain_fraction=.25,contrast_fraction=1.))
    batch=dict(setting=setting,items=[dict(source_id='s'+str(i),label=i%4,noise_level=.8,repeat=0,split='test_noisy',index=i) for i in range(18)]+[None,None]);cfg=WangConfig(4,batch_size=20,stim_off_ms=1050.)
    old=original(cap,batch,cfg);new=batch_input(cap,batch,cfg)
    np.testing.assert_array_equal(new[0],old[0]*.25);np.testing.assert_array_equal(new[4],old[4]*.25)
    assert new[1:4]==old[1:4] and not new[-1]['image_normalization'] and not new[-1]['head_weights_changed']
    cap.raw[:]=0;assert not batch_input(cap,batch,cfg)[4].any()
    controls=deepcopy(batch);controls['setting'].update(evidence_case='causal-kernel',input_compression=dict(gain_fraction=1.,contrast_fraction=1.));controls['items']=[dict(control='equal') for i in range(20)]
    result=batch_input(cap,controls,cfg);np.testing.assert_array_equal(result[0]*result[1],np.full((20,30,4),40.))
    assert all(not a['input_compression_applied'] for a in result[-1]['trials'])
