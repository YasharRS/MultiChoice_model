from copy import deepcopy
from pathlib import Path
import shutil
import numpy as np
import pytest
from behavioral.research.class_shared_coupling_input import compare_fixed_parent
from behavioral.research.class_shared_coupling_gpu import merge_worker_results,validate_counts
from behavioral.research.class_shared_coupling_validation import validate_rows
from behavioral.research.class_shared_coupling_plan import dispatch,DATA_PHASE,NATIVE_SEED
from tools.class_shared_coupling_source import verify
from decision.runner import _array_payload
from behavioral.research.case_locked_readout import row_metadata
from test_class_shared_coupling_plan import setup


def raster():
    return dict(indices=np.array([1,2]),times_ms=np.array([.2,.1]),
                trial_ids=np.array([0,0]),pool_ids=np.array([0,1]))


def payload():
    raw=dict(pool_counts=np.zeros((2,3,4),dtype=np.int16),time_ms=np.arange(4)*.1,
             raster=raster(),raster_i=raster())
    e=np.arange(1800,dtype=float).reshape(20,30,3)/10000
    ref={n:a.copy() for n,a in _array_payload(raw).items()}
    ref.update(input_evidence=e.copy(),gain_hz=np.array(123.))
    return raw,e,ref


def test_nested_live_vs_flat_parent_rasters_are_compared_without_old_failure():
    raw,e,ref=payload()
    assert compare_fixed_parent(ref,raw,e,123.)['passed']
    assert compare_fixed_parent(ref,_array_payload(raw),e,123.)['passed']
    # Atomic raster ordering within a bin is not a neuronal trajectory change.
    reordered=deepcopy(raw)
    for group in ('raster','raster_i'):
        for field in reordered[group]:reordered[group][field]=reordered[group][field][::-1]
    assert compare_fixed_parent(ref,reordered,e,123.)['passed']


@pytest.mark.parametrize('change',['count','raster','input','gain'])
def test_actual_parent_mismatch_is_not_tolerated(change):
    raw,e,ref=payload();gain=123.
    if change=='count':raw['pool_counts'][0,0,0]=1
    if change=='raster':raw['raster']['times_ms'][0]+=.1
    if change=='input':e=e.copy();e[0,0,0]=1
    if change=='gain':gain+=1e-6
    with pytest.raises(ValueError):compare_fixed_parent(ref,raw,e,gain)


@pytest.mark.parametrize('k',[3,4])
def test_native_counts_allow_silence_but_preserve_full_geometry_and_pool_size(k):
    raw=dict(pool_counts=np.zeros((20,k,30000),dtype=np.int16),time_ms=np.arange(30000)*.1)
    validate_counts(raw,k)
    raw['pool_counts'][0,0,0]=241
    with pytest.raises(ValueError):validate_counts(raw,k)


def test_canonical_device_union_does_not_duplicate_or_invent_paths():
    _,_,plan,_=setup(3);allocation=dispatch(plan);workers=[]
    for gpu in (0,1):
        indices=allocation['batches_by_gpu'][str(gpu)]
        rows=[dict(index=i,candidate=plan['batches'][i]['setting']['id'],phase=plan['batches'][i]['phase'],
            n=sum(x is not None for x in plan['batches'][i]['items'])) for i in indices]
        workers.append(dict(gpu=gpu,assigned_batches=indices,batches=rows,status='complete'))
    assert len(merge_worker_results(plan,workers,complete=True))==len(plan['batches'])
    broken=deepcopy(workers);broken[1]['batches'].append(broken[0]['batches'][0])
    with pytest.raises(ValueError):merge_worker_results(plan,broken,complete=True)
    broken=deepcopy(workers);broken[1]['batches'].pop()
    with pytest.raises(ValueError):merge_worker_results(plan,broken,complete=True)


@pytest.mark.parametrize('k',[3,4])
def test_new_family_readout_verifier_keeps_original_full_coverage_seed_slot_rules(k):
    _,_,plan,_=setup(k)
    policy=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25 if k==3 else 0.)
    rows=[]
    for b in plan['batches']:
        if b['phase']!=DATA_PHASE:continue
        for slot,item in enumerate(b['items']):
            if item is None:continue
            rows.append(dict(task=plan['task'],candidate=b['setting']['id'],setting=b['setting'],phase=DATA_PHASE,
                batch=b['index'],slot=slot,**item,threshold_hz=20.,readout_gate_fraction=policy['gate_fraction'],
                **row_metadata(policy),native_seed=NATIVE_SEED,
                physical_native_path=dict(ref='owner/new-family-v1',version=1,batch=b['index'],slot=slot,seed=NATIVE_SEED)))
    assert validate_rows(rows,plan,policy)['native_data_paths']==180*k
    with pytest.raises(ValueError):validate_rows(rows[:-1],plan,policy)
    wrong=deepcopy(rows);wrong[0]['physical_native_path']['seed']+=1
    with pytest.raises(ValueError):validate_rows(wrong,plan,policy)


def test_new_hooks_have_no_unregistered_numerical_executor_or_physics_changes(tmp_path):
    root=Path(__file__).resolve().parents[1]
    assert verify(root)['native_child_AST']=='exact_unchanged'
    names=[
        'behavioral/research/protected_kinetic_image_gpu.py','behavioral/research/joint_intrinsic_image_gpu.py',
        'behavioral/research/protected_kinetic_image_validation.py','behavioral/research/joint_intrinsic_image_validation.py',
        'behavioral/research/class_shared_coupling_gpu.py','behavioral/research/class_shared_coupling_validation.py',
        'tools/collect_joint_intrinsic_images.py','tools/collect_class_shared_coupling.py']
    for name in names:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/name,p)
    assert verify(tmp_path)['native_child_AST']=='exact_unchanged'
    p=tmp_path/'behavioral/research/class_shared_coupling_gpu.py'
    p.write_text(p.read_text().replace('cfg.duration_ms','cfg.duration_ms+1'),encoding='utf-8')
    # If the chosen spelling did not exist, alter an actual stepping/clock literal.
    if p.read_bytes()==(root/'behavioral/research/class_shared_coupling_gpu.py').read_bytes():
        p.write_bytes(p.read_bytes().replace(b'30000',b'29999',1))
    with pytest.raises(ValueError):verify(tmp_path)
