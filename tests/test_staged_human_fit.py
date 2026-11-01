from copy import deepcopy
import time
import numpy as np
import pytest
from behavioral.research.pooled_protocol import bootstrap_margins,training_signature
from behavioral.research.staged_human_fit import evaluate_outer
from tools.fit_staged_pooled_human import reservations
from tools.summarize_staged_pooled_fit import replay_case,replay_selection


def setup():
    noises=(.68,.74,.8,.86,.92)
    rows=[dict(task='3class',subject_id='s'+str(s),source_id=f'c{c}/{i}',noise_level=n,true_label_vision=c,
        choice_vision=c if s%2==0 else (c+1)%3,decision_time_s=.4+.005*s,reaction_time_s=.8+.01*s,
        confidence_0_100=45.+s,valid_choice=True,valid_DT=True,valid_RT=True,valid_C=True,
        trial_id=f'{s}|{c}|{i}|{n}') for s in range(4) for c in range(3) for i in range(10) for n in noises]
    def context(data,fold):
        train=[r for r in data if int(r['source_id'].split('/')[1])%5!=fold]
        held=[r for r in data if int(r['source_id'].split('/')[1])%5==fold]
        boot=bootstrap_margins(train,3,subject_draws=4,source_draws=[2]*3,iterations=200,seed=fold)
        return dict(validation_fold=fold,train_ids=sorted({r['source_id'] for r in train}),
            validation_ids=sorted({r['source_id'] for r in held}),train_rows=len(train),validation_rows=len(held),
            train_signature=training_signature(train),**boot)
    outer=context(rows,0);outer_train=[r for r in rows if r['source_id'] in outer['train_ids']]
    outer['inner']=[context(outer_train,f) for f in range(1,5)]
    points={}
    for name in ('staged-reference','staged-wp155'):
        points[name]=[dict(source_id=f'c{c}/{i}',label=c,noise_level=n,
            choice=2 if name=='staged-reference' else c if i%2==0 else (c+1)%3,
            tie=False,timeout=False,L_s=.1+.01*i+.02*n,gap_hz=2.+.3*i+n,
            setting={'id':name},physical_native_path={'ref':'test/'+name,'version':1,'batch':i,'slot':c,'seed':1})
            for c in range(3) for i in range(10) for n in noises]
    return rows,outer,points


def test_outer_outcomes_cannot_change_point_or_observation_parameters(tmp_path):
    rows,context,points=setup();order=list(points);limits={'histogram':10.,'parametric':10.}
    first=evaluate_outer(rows,context,'source',points,order,3,tmp_path/'first',deadline=time.monotonic()+60,limits=limits)
    changed=deepcopy(rows)
    for row in changed:
        if row['source_id'] in context['validation_ids']:
            row.update(choice_vision=(row['choice_vision']+1)%3,decision_time_s=2.,reaction_time_s=4.,confidence_0_100=99.)
    second=evaluate_outer(changed,context,'source',points,order,3,tmp_path/'second',deadline=time.monotonic()+60,limits=limits)
    assert first['status']==second['status']=='complete'
    assert first['selection']==second['selection']
    assert first['selection']['selected']=='staged-wp155'
    for a,b in zip(first['calibrations'],second['calibrations']):
        assert a['status']==b['status']=='converged'
        np.testing.assert_array_equal(a['calibration']['theta'],b['calibration']['theta'])
        assert a['calibration']['confidence']==b['calibration']['confidence']
    assert first['calibrations'][0]['validation']!=second['calibrations'][0]['validation']


def test_retained_budget_is_carried_and_bounded_plan_fits_the_remaining_time():
    prior={'all_40_fits_converged':True,'observed_fit_costs':{t:{'retained_after_outer_process_charges':s}
        for t,s in [('3class',218.98466509998616),('4class',240.58253270002024)]}}
    remaining,limits,reserved=reservations(prior)
    assert reserved=={'3class':100.,'4class':160.} and remaining['3class']==218.98466509998616


def test_independent_mean_and_inner_choice_replay_detects_a_changed_report(tmp_path):
    rows,context,points=setup();train=[r for r in rows if r['source_id'] in context['train_ids']]
    held=[r for r in rows if r['source_id'] in context['validation_ids']]
    value=evaluate_outer(rows,context,'source',points,list(points),3,tmp_path/'fit',
                         deadline=time.monotonic()+60,limits={'histogram':10.,'parametric':10.})
    replay_selection(train,context,'source',dict(points=points,ordered_points=list(points)),3,value['selection'])
    for case in value['calibrations']:
        nf=[r for r in points[case['point']] if r['source_id'] in context['train_ids']]
        nv=[r for r in points[case['point']] if r['source_id'] in context['validation_ids']]
        assert replay_case(train,held,nf,nv,case,3)['max_absolute_mean_error']<1e-9
    changed=deepcopy(value['calibrations'][0]);changed['validation']['curves'][0]['model']['RT']+=.2
    nf=[r for r in points[changed['point']] if r['source_id'] in context['train_ids']]
    nv=[r for r in points[changed['point']] if r['source_id'] in context['validation_ids']]
    with pytest.raises(AssertionError):replay_case(train,held,nf,nv,changed,3)
