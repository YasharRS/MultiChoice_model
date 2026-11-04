"""Image identities, paired streams and full native R1 ownership are acceptance gates."""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pytest

from behavioral.pilot.common import fingerprint
from behavioral.research.current_noisy_r10 import make_plan as reference_plan
from behavioral.research.joint_intrinsic_domain import key
from behavioral.research.joint_intrinsic_image_plan import make_plan,dispatch,DATA_PHASE,HEADS,NATIVE_SEED,reconstruct_plan
from behavioral.research.joint_intrinsic_image_validation import validate_rows
from behavioral.research.case_locked_readout import row_metadata
from decision.extended import ExtendedCircuit
from tools.joint_intrinsic_source import verify_retained_implementation
from tools.collect_joint_intrinsic_images import resolve_design
from tools.protected_kinetic_api import bind


class Capsule:
    def __init__(self,k):
        self.classes=tuple(str(i) for i in range(k))
        self.cases={'causal-kernel':dict(mapping_sha256=HEADS[f'{k}class'] if k==4 else 'visual3')}
        if k==3:self.cases['source_0']=dict(mapping_sha256=HEADS['3class'])
        clean=[dict(source_id=f'class{label}/source{source:02d}',label=label,noise_level=0.)
               for label in range(k) for source in range(36)]
        noisy=[dict(row,noise_level=level) for row in clean for level in (.68,.74,.8,.86,.92)]
        self.samples=dict(test_clean=clean,test_noisy=noisy)

    def gain_hz(self,name,gain):return float(40*gain)

    def evidence(self,name,item):return np.ones((30,len(self.classes)))*.01


def setup(k=3):
    cap=Capsule(k);task=f'{k}class'
    ref=dict(id=f'old-visual-{k}',gain=16. if k==3 else 8.,contrast=1.,window_ms=1000.,
        evidence_case='causal-kernel',mapping_sha256=cap.cases['causal-kernel']['mapping_sha256'],
        circuit=ExtendedCircuit().to_dict())
    base=reference_plan(cap,task,ref,shard_index=0,shard_count=1)
    anchors=deepcopy(base['batches'][:3]);anchors[2]['phase']='baseline_anchor'
    unit=[.5]*6
    spec=dict(task=task,context='source_0',unit_point=unit,parameter_key=key(task,'source_0',unit),
        method='reference',reference_candidate=ref,anchor_batches=anchors)
    return cap,spec,make_plan(cap,task,spec)


def policy(k):
    return dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25 if k==3 else 0.)


def rows_for(plan):
    p=policy(int(plan['task'][0]));rows=[]
    for batch in plan['batches']:
        if batch['phase']!=DATA_PHASE:continue
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            rows.append(dict(task=plan['task'],candidate=batch['setting']['id'],setting=batch['setting'],
                phase=DATA_PHASE,batch=batch['index'],slot=slot,**item,threshold_hz=p['threshold_hz'],
                readout_gate_fraction=p['gate_fraction'],**row_metadata(p),native_seed=NATIVE_SEED,
                physical_native_path=dict(ref='owner/exact-run',version=1,batch=batch['index'],slot=slot,seed=NATIVE_SEED)))
    return rows


def refresh(plan):
    plan.pop('plan_sha256');plan['plan_sha256']=fingerprint(plan);return plan


@pytest.mark.parametrize('k',[3,4])
def test_every_presented_noisy_image_is_one_original_paired_path(k):
    cap,spec,plan=setup(k);allocation=dispatch(plan)
    rows=rows_for(plan);proof=validate_rows(rows,plan,policy(k))
    assert proof['native_data_paths']==180*k
    assert proof['native_repeats_per_image']==1 and proof['full_presented_stimulus_coverage']
    assert not proof['final_R10_confirmation']
    assert {r['repeat'] for r in rows}=={0}
    assert {r['index'] for r in rows}==set(range(180*k))
    assert len({r['source_id'] for r in rows})==36*k
    assert set(allocation['batches_by_gpu']['0']).isdisjoint(allocation['batches_by_gpu']['1'])
    original=reference_plan(cap,plan['task'],spec['reference_candidate'],shard_index=0,shard_count=1)
    old={item['index']:slot for b in original['batches'][2:] for slot,item in enumerate(b['items'])
         if item is not None and item['repeat']==0}
    assert all(r['slot']==old[r['index']] for r in rows)


def test_partial_or_repeated_or_wrong_slot_path_cannot_be_called_fullcoverage():
    _,_,plan=setup();rows=rows_for(plan)
    with pytest.raises(ValueError):validate_rows(rows[:-1],plan,policy(3))
    with pytest.raises(ValueError):validate_rows(rows+[deepcopy(rows[0])],plan,policy(3))
    wrong=deepcopy(rows);wrong[0]['expected_slot']=(wrong[0]['slot']+1)%20
    with pytest.raises(ValueError):validate_rows(wrong,plan,policy(3))
    wrong=deepcopy(rows);wrong[0]['physical_native_path']['seed']+=1
    with pytest.raises(ValueError):validate_rows(wrong,plan,policy(3))


def test_declared_keys_input_parameters_and_coverage_are_independently_guarded():
    _,_,base=setup()
    for edit in (
        lambda p:p['point'].update(parameter_key='foreign'),
        lambda p:p['candidates'][0].update(gain=8.),
        lambda p:p['coverage'].update(native_repeats_per_image=3),
        lambda p:p['coverage'].update(full_presented_stimulus_coverage=False),
        lambda p:p.update(human_supervised_connector=False),
        lambda p:p['batches'][0]['setting']['circuit'].update(gaba_decay_ms=6.),
    ):
        p=deepcopy(base);edit(p)
        with pytest.raises(ValueError):dispatch(refresh(p))


def test_reconstruction_rejects_another_capsule_or_foreign_image_identity():
    cap,spec,plan=setup()
    job=dict(current_joint_intrinsic_v30=True,snn_training=False,human_data_uploaded=False,
        required_GPU_workers=2,native_execution=plan['native_execution'],native_seed=NATIVE_SEED,
        human_supervised_connector=True,tasks=['3class'],joint_intrinsic_design=spec,native_plan=plan)
    assert reconstruct_plan(job,cap)==plan
    foreign=deepcopy(cap);foreign.cases['source_0']['mapping_sha256']='other-head'
    with pytest.raises(ValueError):reconstruct_plan(job,foreign)
    changed=deepcopy(cap);changed.samples['test_noisy'][0]['source_id']='changed-source'
    with pytest.raises(ValueError):reconstruct_plan(job,changed)


def test_raw_device_and_physics_verification_is_retained():
    root=Path(__file__).resolve().parents[1]
    proof=verify_retained_implementation(root)
    assert proof['native_worker']=='byte_exact_derived' and proof['retained_device_proofs']=='AST_exact'


def test_per_batch_registration_must_match_its_bound_bytes(tmp_path):
    path=tmp_path/'design.json';path.write_text(json.dumps(dict(jobs={'one':{'task':'3class'}})))
    manifest=dict(native_measurement_design=bind(path))
    resolved,d=resolve_design(manifest)
    assert resolved==path and set(d['jobs'])=={'one'}
    path.write_text(json.dumps(dict(jobs={'foreign':{'task':'4class'}})))
    with pytest.raises(ValueError):resolve_design(manifest)
