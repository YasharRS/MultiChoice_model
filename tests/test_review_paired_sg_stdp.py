"""Reject incomplete, leaked and misnominated paired Conv3 artifacts."""
import hashlib
from copy import deepcopy
import numpy as np
import pytest
import torch
from types import SimpleNamespace
from vision.paired_sg_stdp_training import epoch_plan
from tools.review_paired_sg_stdp import checked_split,nomination,checked_pairs,checked_sg_state


def protocol():
    ids=[f'{name}/image{i:03d}' for name in ('cow','dog','horse') for i in range(374)]
    rank=lambda x:hashlib.sha256(('0|'+x).encode()).hexdigest();fit=[];val=[];probe=[]
    for name in ('cow','dog','horse'):
        group=sorted([s for s in ids if s.startswith(name+'/')],key=rank)
        fit+=group[75:];val+=group[:75];probe+=group[75:125]
    rows=[dict(source_id=s,label=('cow','dog','horse').index(s.split('/')[0])) for s in fit]
    return dict(source_hashes=[{'source_id':s} for s in ids],training_sources=fit,validation_sources=val,probe_sources=probe,
        epochs=[epoch_plan(rows,e) for e in range(2)],levels=[0.,.68,.74,.8,.86,.92],noise_seed=42,
        human_outcomes_used=False,test_used=False)


def test_all_source_groups_stay_disjoint_and_each_arm_has_same_paired_schedule():
    p=protocol();rows=checked_split(p)
    assert len(rows)==897 and len(p['validation_sources'])==225
    for e in p['epochs']:
        assert len(e)==len({r['source_id'] for r in e})==897
        assert set(r['source_id'] for r in e).isdisjoint(p['validation_sources'])


@pytest.mark.parametrize('fault',['heldout_leak','probe_leak','order','missing_source','human','test'])
def test_invalid_split_or_schedule_does_not_validate(fault):
    p=protocol()
    if fault=='heldout_leak':p['training_sources'][0]=p['validation_sources'][0]
    elif fault=='probe_leak':p['probe_sources'][0]=p['validation_sources'][0]
    elif fault=='order':p['epochs'][0][0],p['epochs'][0][1]=p['epochs'][0][1],p['epochs'][0][0]
    elif fault=='missing_source':p['source_hashes'].pop()
    elif fault=='human':p['human_outcomes_used']=True
    else:p['test_used']=True
    with pytest.raises(ValueError):checked_split(p)


def diagnostic(correct):
    recall=[correct/75]*3
    return dict(score=correct/75,records=[dict(noise=n,n=225,recall=recall.copy(),balanced_accuracy=correct/75,zero_activity=0)
        for n in [0.,.68,.74,.8,.86,.92]])


def test_nomination_can_keep_initial_weight_or_earlier_epoch_without_claiming_last_is_best():
    base=diagnostic(40);first=diagnostic(45);last=diagnostic(41)
    report=dict(baseline_diagnostic=base,arms={'sg':dict(epochs=[dict(epoch=1,diagnostic=first),dict(epoch=2,diagnostic=last)],best_validation_key=[.6,.6])})
    best=dict(epoch=1,diagnostic=first,trained=True)
    value=nomination(report,'sg',best)
    assert value['epoch']==1 and value['trained'] and not value['diagnostic_scores_independently_recomputed']
    report['arms']['sg']['epochs'][0]['diagnostic']=base;report['arms']['sg']['epochs'][1]['diagnostic']=base
    report['arms']['sg']['best_validation_key']=[40/75,40/75]
    value=nomination(report,'sg',dict(epoch=0,diagnostic=base,trained=False))
    assert value['epoch']==0 and not value['trained']


def test_worse_last_checkpoint_cannot_be_reported_as_nominated():
    report=dict(baseline_diagnostic=diagnostic(40),arms={'sg':dict(epochs=[dict(epoch=1,diagnostic=diagnostic(45)),
        dict(epoch=2,diagnostic=diagnostic(41))],best_validation_key=[.6,.6])})
    with pytest.raises(ValueError):nomination(report,'sg',dict(epoch=2,diagnostic=diagnostic(41),trained=True))


def pair_fixture():
    p=protocol();records=[];audits={};counts={a:{} for a in ('sg','stdp')};label_counts={a:{} for a in counts}
    for i,item in enumerate([r for epoch in p['epochs'] for r in epoch]):
        audit=dict(source_id=item['source_id'],spec=dict(mode='cumulative',level=item['noise_level'],seed=42+item['epoch']),
            encoded_sha256='0'*64,selected_mask_sha256='1'*64,spike_input_sha256='2'*64)
        audits[f"{item['source_id']}|{item['noise_level']:g}|{item['epoch']}"]=audit
        record=dict(item,input=audit,arm_order=['sg','stdp'] if i%2==0 else ['stdp','sg'],
            metrics=dict(sg=dict(updated=True,events=1,step=i+1,conv3_gradient_norm_before_clip=1.),
                         stdp=dict(updated=True,silence=False,winner_updates=8)))
        records.append(record)
        for a in counts:
            c=counts[a];c['updates']=i+1;c['silence']=0
            for key in [f'class_{item["label"]}',f'class_{item["label"]}_noise_{item["noise_level"]:g}']:c[key]=c.get(key,0)+1
    report=dict(arms={a:dict(completed_presentations=1794,counts=c) for a,c in counts.items()})
    return p,records,report,audits


def test_saved_per_class_noise_counts_are_reconstructed_from_actual_paired_log():
    p,r,report,audits=pair_fixture();counts=checked_pairs(p,r,report,audits)
    assert counts['sg']==counts['stdp']
    assert [counts['sg'][f'class_{c}'] for c in range(3)]==[598]*3


@pytest.mark.parametrize('fault',['incomplete','swapped_arms','source','label','noise','seed','updates','no_gradient'])
def test_changed_pair_or_fabricated_updates_are_rejected(fault):
    p,r,report,audits=pair_fixture()
    if fault=='incomplete':r.pop()
    elif fault=='swapped_arms':r[0]['arm_order'].reverse()
    elif fault in ('source','label','noise'):
        key={'source':'source_id','label':'label','noise':'noise_level'}[fault];r[0][key]={'source':'cow/other','label':2,'noise':.92}[fault]
    elif fault=='seed':r[0]['input']['spec']['seed']=43
    elif fault=='updates':report['arms']['sg']['counts']['updates']=0
    else:
        for record in r:record['metrics']['sg']['conv3_gradient_norm_before_clip']=0.
    with pytest.raises(ValueError):checked_pairs(p,r,report,audits)


def optimizer_fixture():
    weight=torch.ones(2,2);model=SimpleNamespace(conv3=SimpleNamespace(weight=weight),state_dict=lambda:{'conv3.weight':weight})
    job=dict(initial_identity={'sha':'original'},fixed_channel_thresholds={'sha256':'fixed'})
    meta=dict(step_count=1,zero_input_skips=0,optimizer='Adam',learning_rate=.0004,weight_decay=0.,seed=0,
        classes=['cow','dog','horse'],geometry=[30,400,15,15],parent_identity=job['initial_identity'],
        channel_thresholds=job['fixed_channel_thresholds'],TEST_used=False,human_data_used=False)
    group=dict(lr=.0004,betas=(.9,.999),eps=1e-8,weight_decay=0.,amsgrad=False,maximize=False,foreach=None,
        capturable=False,differentiable=False,fused=None,decoupled_weight_decay=False,params=[0,1])
    state={i:dict(step=torch.tensor(1.),exp_avg=torch.zeros(shape),exp_avg_sq=torch.zeros(shape))
           for i,shape in [(0,(2,2)),(1,(3,3600))]}
    payload=dict(schema='conv3_surrogate_pilot_resume_v1',metadata=meta,model_state={'conv3.weight':weight.clone()},
        head_state={'weight':torch.zeros(3,3600)},optimizer_state=dict(param_groups=[group],state=state))
    return payload,model,job


def test_recorded_optimizer_can_be_audited_without_cross_version_restore():
    payload,model,job=optimizer_fixture();result=checked_sg_state(payload,model,job,1,0)
    assert result['all_model_and_moment_tensors_verified'] and not result['cross_version_optimizer_restore_performed']


@pytest.mark.parametrize('fault',['decoupled','eps','unknown_option','negative_second_moment','step','weight','head_bias'])
def test_cross_version_audit_keeps_pinned_optimizer_and_physical_semantics(fault):
    p,model,job=optimizer_fixture();group=p['optimizer_state']['param_groups'][0]
    if fault=='decoupled':group['decoupled_weight_decay']=True
    elif fault=='eps':group['eps']=1e-6
    elif fault=='unknown_option':group['future_unknown_behavior']=False
    elif fault=='negative_second_moment':p['optimizer_state']['state'][0]['exp_avg_sq'][0,0]=-1
    elif fault=='step':p['optimizer_state']['state'][0]['step']=torch.tensor(2.)
    elif fault=='weight':p['model_state']['conv3.weight'][0,0]=0
    else:p['head_state']['bias']=torch.zeros(3)
    with pytest.raises(ValueError):checked_sg_state(p,model,job,1,0)
