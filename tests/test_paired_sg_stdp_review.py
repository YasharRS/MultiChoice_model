"""Independent matched-input/scope checks without scientific training/preparation."""
import copy
from collections import Counter
import numpy as np
from PIL import Image
import pytest
import torch
from vision import paired_sg_stdp_training as pilot
from vision.research_training import split_sources,Inputs
from tools import prepare_paired_sg_stdp_pilot as builder


def job():
    return dict(tasks=['3class'],family='paired_sg_stdp',preprocessing='gray_background',seed=0,max_epochs=2,
        training_initial_model_settings=dict(conv1_t=5.,conv2_t=5.,conv3_t=10.),noise_levels=list(pilot.LEVELS),
        noise_seed=42,learning_rate=.0004,kwta=8,inhibition_radius=1,stdp_use_stabilizer=False,
        save_reserve_seconds=300,wall_seconds=3600,frozen_layers=[1,2],human_data_uploaded=False,test_selection=False)


def test_fixed_source_holdout_has_no_source_overlap_and_every_noise_variant_stays_with_source():
    rows=[dict(source_id=f'{c}/{i}',label=c) for c in range(3) for i in range(23)]
    fit,held=split_sources(rows,3,0)
    assert {r['source_id'] for r in fit}.isdisjoint({r['source_id'] for r in held})
    assert len(held)==15 and len(fit)==54
    for epoch in (0,1):
        plan=pilot.epoch_plan(fit,epoch);assert plan==pilot.epoch_plan(fit,epoch)
        assert len(plan)==len(fit)==len({r['source_id'] for r in plan})
        assert {r['source_id'] for r in plan}=={r['source_id'] for r in fit}
        for c in range(3):
            counts=Counter(z['noise_level'] for z in plan if z['label']==c)
            assert set(counts)==set(pilot.LEVELS) and max(counts.values())-min(counts.values())<=1
        assert [r['position'] for r in plan]==list(range(len(fit)))
    with pytest.raises(ValueError):pilot.epoch_plan(fit,2)


@pytest.mark.parametrize('field,value',[
    ('tasks',['4class']),('preprocessing','v31_reference'),('max_epochs',3),('frozen_layers',[1]),
    ('wall_seconds',3601),('save_reserve_seconds',0),('human_data_uploaded',True),('test_selection',True),
    ('noise_seed',43),('noise_levels',[0.,.68]),('stdp_use_stabilizer',True)])
def test_pilot_does_not_expand_registered_scope_or_onehour_save_budget(field,value):
    original=job();pilot.contract(original);changed=copy.deepcopy(original);changed[field]=value
    with pytest.raises(ValueError):pilot.contract(changed)


def test_audited_inputs_reproduce_preserved_pixels_and_record_same_noise_for_both_arms(tmp_path):
    source=tmp_path/'source.png';mask=tmp_path/'mask.png'
    rgb=np.arange(16*16*3,dtype=np.uint16).reshape(16,16,3).astype(np.uint8)
    m=np.zeros((16,16),dtype=np.uint8);m[2:14,2:14]=255
    Image.fromarray(rgb).save(source);Image.fromarray(m).save(mask)
    row=dict(source_id='cow/stable-source',label=0,path=str(source),mask=str(mask),original_manifest_path=str(source))
    to_pixels=lambda im:torch.from_numpy(np.asarray(im.convert('L')).copy())
    audited=pilot.AuditedInputs('gray_background',42);audited.transform=to_pixels
    old=Inputs('gray_background',42);old.transform=to_pixels
    for epoch in (0,1):
        for noise in pilot.LEVELS:
            old_pixels,label,old_audit=old(row,noise,epoch)
            left,c,audit=audited(row,noise,epoch);right,d,repeated=audited(row,noise,epoch)
            assert torch.equal(left,old_pixels) and torch.equal(left,right) and label==c==d==0
            assert audit==repeated
            assert {k:audit[k] for k in old_audit}==old_audit
            assert audit['selected_pixels']==int(144*noise)
            for name in ('encoded_sha256','selected_mask_sha256','spike_input_sha256'):assert len(audit[name])==64
    assert len(audited.audit_records)==12


def test_recovery_only_states_do_not_claim_exact_resume_before_baseline_or_midpair():
    cursor=dict(in_flight=None)
    report=dict(status='partial_budget',arms={a:dict(best_validation_key=None) for a in pilot.ARMS})
    assert not pilot.exact_resume_eligible(cursor,report)
    report['baseline_diagnostic']={}
    for a in pilot.ARMS:report['arms'][a]['best_validation_key']=[.5]
    assert pilot.exact_resume_eligible(cursor,report)
    cursor['in_flight']=dict(next_arm=1)
    assert not pilot.exact_resume_eligible(cursor,report)
    cursor['in_flight']=None;report['status']='failed'
    assert not pilot.exact_resume_eligible(cursor,report)


def test_notebook_wrapper_keeps_paired_stop_and_atomic_save_interval_without_submitting():
    code=builder.execution()
    assert 'from vision.paired_sg_stdp_training import run as run' in code
    assert "JOB['wall_seconds']-30" in code and "JOB['wall_seconds']-295" not in code
    assert 'from vision.balanced_retraining import run as run' not in code
    assert builder.DRIVER=='vision/paired_sg_stdp_training.py'
    assert builder.SURROGATE=='vision/surrogate_conv3.py'
