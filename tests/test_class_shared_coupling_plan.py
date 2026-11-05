from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from behavioral.pilot.common import fingerprint
from behavioral.research.current_noisy_r10 import make_plan as reference_plan
from behavioral.research.joint_intrinsic_image_plan import make_plan as old_plan
from behavioral.research.joint_intrinsic_domain import key as old_key
from behavioral.research.class_shared_coupling_plan import make_plan, dispatch, key, DATA_PHASE, reconstruct_plan, NATIVE_SEED
from bridge.class_shared_coupling_capsule import CASE, HEADS
from decision.extended import ExtendedCircuit
from decision.synaptic_precision import SynapticCircuit


class Parent:
    def __init__(self,k):
        self.classes=tuple(str(i) for i in range(k))
        self.cases={'causal-kernel':dict(mapping_sha256=HEADS[f'{k}class'] if k==4 else 'visual3')}
        if k==3:self.cases['source_0']=dict(mapping_sha256=HEADS['3class'])
        clean=[dict(source_id=f'c{label}/s{source}',label=label,noise_level=0.)
               for label in range(k) for source in range(36)]
        noisy=[dict(row,noise_level=noise) for row in clean for noise in (.68,.74,.8,.86,.92)]
        self.samples=dict(test_clean=clean,test_noisy=noisy)
    def gain_hz(self,name,gain):return 40.*gain
    def evidence(self,name,item):return np.ones((30,len(self.classes)))*.01


def setup(k):
    task=f'{k}class';base=Parent(k)
    ref=dict(id='visual',gain=16. if k==3 else 8.,contrast=1.,window_ms=1000.,evidence_case='causal-kernel',
             mapping_sha256=base.cases['causal-kernel']['mapping_sha256'],circuit=ExtendedCircuit().to_dict())
    raw=reference_plan(base,task,ref,shard_index=0,shard_count=1)
    anchors=deepcopy(raw['batches'][:3]);anchors[2]['phase']='baseline_anchor'
    oldspec=dict(task=task,context='source_0',unit_point=[.5]*6,parameter_key=old_key(task,'source_0',[.5]*6),
        method='test',reference_candidate=ref,anchor_batches=anchors)
    previous=old_plan(base,task,oldspec)
    settings=dict(mix=.4,gain=.9,temporal_tilt=.2)
    m=dict(task=task,context='source_0',mapping_sha256=fingerprint(settings),parameters=settings,
        TRAIN_signature='a'*64,identity=dict(checkpoint_sha256='b'*64),
        parent=dict(circuit=SynapticCircuit().to_dict(),contrast=.25 if k==3 else 1.,
            case='source_0' if k==3 else 'causal-kernel',mapping_sha256=HEADS[task]))
    cap=SimpleNamespace(base=base,task=task,manifest=m,settings=settings,classes=base.classes,samples=base.samples)
    spec=dict(task=task,context='source_0',parameters=settings,parameter_key=key(cap),method='registered_test',
        reference_candidate=ref,anchor_batches=anchors,parent_anchor_batch=previous['batches'][5],
        parent_anchor=dict(relative_path='parent_anchor.npz',sha256='c'*64,ref='owner/parent',version=1,batch=5))
    return cap,spec,make_plan(cap,task,spec),previous


@pytest.mark.parametrize('k',[3,4])
def test_original_images_slots_seed_and_full_R1_separate_from_anchors(k):
    _,_,plan,old=setup(k);a=dispatch(plan)
    actual={i['index']:(slot,i) for b in plan['batches'] if b['phase']==DATA_PHASE
            for slot,i in enumerate(b['items']) if i is not None}
    previous={i['index']:(slot,i) for b in old['batches'][5:]
              for slot,i in enumerate(b['items']) if i is not None}
    assert set(actual)==set(previous)==set(range(180*k))
    for index,(slot,item) in actual.items():
        oldslot,olditem=previous[index]
        assert slot==oldslot==item['expected_slot'] and item['repeat']==olditem['repeat']==0
        assert all(item[n]==olditem[n] for n in ('source_id','label','noise_level'))
    assert a['parent_anchor_batch_index']==3 and a['replay_batch_index']==2
    assert set(a['batches_by_gpu']['0']).isdisjoint(a['batches_by_gpu']['1'])
    assert plan['coverage']['native_data_paths']==180*k and not plan['coverage']['final_R10_confirmation']
    assert plan['human_supervised_connector'] and not plan['intrinsic_parameters_fitted_in_this_block']


def refresh(plan):
    p=deepcopy(plan);p.pop('plan_sha256');p['plan_sha256']=fingerprint(p);return p


def test_foreign_head_old_training_scope_wrong_clock_or_duplicate_coverage_rejected():
    _,_,base,_=setup(3)
    for change in (
        lambda p:p.update(human_supervised_connector=False),
        lambda p:p.update(connector_weights_changed=False),
        lambda p:p.update(intrinsic_parameters_fitted_in_this_block=True),
        lambda p:p['candidates'][0].update(mapping_sha256='old-head'),
        lambda p:p['candidates'][0].update(contrast=.25),
        lambda p:p['candidates'][0]['circuit'].update(tau_nmda_ms=120),
        lambda p:p['coverage'].update(native_repeats_per_image=10),
        lambda p:p['batches'][6]['items'][0].update(expected_slot=1),
        lambda p:p['batches'].pop(),
    ):
        p=deepcopy(base);change(p)
        with pytest.raises(ValueError):dispatch(refresh(p))


def test_constructor_and_reconstructor_bind_three_parameter_effective_mapping():
    cap,spec,plan,_=setup(4)
    job=dict(class_shared_coupling_v33=True,coupling_fitting=True,recurrent_fitting=False,
        snn_training=False,human_data_uploaded=False,required_GPU_workers=2,human_supervised_connector=True,
        native_execution=plan['native_execution'],native_seed=NATIVE_SEED,tasks=['4class'],
        class_shared_coupling_design=spec,native_plan=plan)
    assert reconstruct_plan(job,cap)==plan
    wrong=deepcopy(spec);wrong['parameters']['gain']=.6
    # settings/spec share a dict in this fixture; changed identity must still fail.
    with pytest.raises(ValueError):make_plan(cap,'4class',wrong)
    wrong=deepcopy(job);wrong['recurrent_fitting']=True
    with pytest.raises(ValueError):reconstruct_plan(wrong,cap)
