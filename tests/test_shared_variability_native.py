"""Input/plan/source checks, not a claim of actual CUDA qualification."""
from copy import deepcopy
from pathlib import Path
import ast,inspect
import numpy as np
import pytest
from behavioral.pilot.common import fingerprint,read,sha
from behavioral.research import case_parallel_gpu as old
from behavioral.research import shared_variability_gpu as new
from behavioral.research.shared_variability_plan import make_plan,dispatch,reconstruct_plan,NATIVE_SEED,DATA_PHASE
from behavioral.research.current_noisy_r10 import make_plan as old_plan
from bridge.shared_variability_capsule import batch_input
from tests.test_repeated_wang_plan import Capsule
from tests.test_case_parallel_gpu import fixture
from tests.test_shared_variability_capsule import Capsule as InputCapsule
from decision.extended import ExtendedCircuit


def inputs(k=3):
    cap=Capsule(k);cap.task=f'{k}class';cap.classes=('cow','dog','horse') if k==3 else ('car','cow','cup','pear')
    cap.cases={'causal-kernel':dict(mapping_sha256='fixed')}
    candidate=dict(id='reference',evidence_case='causal-kernel',gain=16. if k==3 else 8.,
        contrast=1.,window_ms=1000.,mapping_sha256='fixed',circuit=ExtendedCircuit().to_dict())
    specs=[dict(condition=s,relative_sigma=1.,seed=20261102) for s in
           ('mean_matched','bounded_normal_per_bin','bounded_normal_per_trial')]
    return cap,candidate,specs


@pytest.mark.parametrize('k',[3,4])
def test_every_image_preserves_actual_reference_repeat0_slot_for_every_condition(k):
    cap,candidate,specs=inputs(k);plan=make_plan(cap,f'{k}class',candidate,specs)
    reference=old_plan(cap,f'{k}class',candidate,shard_index=0,shard_count=1)
    slots={i['index']:s for b in reference['batches'][2:] for s,i in enumerate(b['items']) if i is not None and i['repeat']==0}
    actual={}
    for b in plan['batches'][3:]:
        for s,i in enumerate(b['items']):
            if i is None:continue
            key=b['setting']['id'],i['index']
            assert key not in actual and s==i['expected_slot']==slots[i['index']] and i['repeat']==0
            actual[key]=True
    assert len(actual)==180*k*3==plan['coverage']['native_data_paths']
    assert not plan['coverage']['final_R10_confirmation']
    assert plan['batches'][2]['items']==reference['batches'][2]['items']
    allocation=dispatch(plan)
    assert allocation['replay_batch_index']==2 and allocation['replay_owner']==0
    assert sorted(sum(allocation['batches_by_gpu'].values(),[]))==list(range(len(plan['batches'])))
    job=dict(tasks=[f'{k}class'],native_execution=new.BACKEND,required_GPU_workers=2,recurrent_fitting=False,
        snn_training=False,human_data_uploaded=False,native_seed=NATIVE_SEED,native_plan=plan)
    assert reconstruct_plan(job,cap)==plan
    wrong=deepcopy(plan);wrong['batches'][-1]['setting']['gain']=32.
    wrong.pop('plan_sha256');wrong['plan_sha256']=fingerprint(wrong)
    with pytest.raises(ValueError,match='remain fixed'):dispatch(wrong)


def test_labels_and_outcomes_do_not_choose_setting_or_neural_slot():
    cap,candidate,specs=inputs();a=make_plan(cap,'3class',candidate,specs)
    for r in cap.samples['test_noisy']:r['label']=(r['label']+1)%3;r['human_choice']=0
    b=make_plan(cap,'3class',candidate,specs)
    assert a['candidates']==b['candidates']
    def slots(p):return [[None if i is None else (i['source_id'],i.get('index'),i['repeat'],i.get('expected_slot')) for i in q['items']] for q in p['batches']]
    assert slots(a)==slots(b)


def test_native_build_device_and_parallel_merge_code_remain_preserved():
    for name in ('worker_environment','validate_counts','merge_worker_results','physical_device'):
        assert ast.dump(ast.parse(inspect.getsource(getattr(old,name))))==ast.dump(ast.parse(inspect.getsource(getattr(new,name))))
    expected=inspect.getsource(old.child)
    expected=expected.replace('e,gain,valid,parameters,schedule=batch_input(capsule,batch,cfg)',
        'e,gain,valid,parameters,schedule,audit=batch_input(capsule,batch,cfg)')
    expected=expected.replace('save_batch(destination,batch,raw,e,gain,valid,parameters,capsule,cfg,job)',
        'save_batch(destination,batch,raw,e,gain,valid,parameters,capsule,cfg,job,audit)')
    expected=expected.replace("serial=evaluate(replay,folder/'replay_serial');write(folder/'replay_serial.json',serial)",
        "serial=evaluate(replay,folder/'replay_serial')\n            with np.load(folder/'replay_serial/activity.npz',allow_pickle=False) as archive:\n                proof=verify_old_anchor({n:archive[n] for n in archive.files},job)\n            write(folder/'baseline_anchor_verification.json',proof);write(folder/'replay_serial.json',serial)")
    assert ast.dump(ast.parse(expected))==ast.dump(ast.parse(inspect.getsource(new.child)))


def test_saved_spikes_readout_and_input_audit_are_bound_without_a_gpu(tmp_path):
    cfg,raw,batch,job=fixture();cap=InputCapsule();cap.cases={'causal-kernel':{'mapping_sha256':'unchanged-mapping'}}
    batch['setting'].update(gain=16.,sensory_variability=dict(condition='bounded_normal_per_bin',relative_sigma=1.,seed=20261102))
    e,g,v,p,s,audit=batch_input(cap,batch,cfg)
    meta=new.save_batch(tmp_path/'saved',batch,raw,e,g,v,p,cap,cfg,job,audit)
    with np.load(tmp_path/'saved/activity.npz') as a:np.testing.assert_array_equal(a['input_evidence'],e)
    assert meta['input_variability_sha256']==sha(tmp_path/'saved/sensory_variability.json')
    assert read(tmp_path/'saved/sensory_variability.json')==audit
    with pytest.raises(ValueError,match='Replayed'):new.save_batch(tmp_path/'bad',batch,raw,e*0,g,v,p,cap,cfg,job,audit)
    assert not (tmp_path/'bad').exists()
