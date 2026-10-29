import copy
from collections import defaultdict
import numpy as np
import pytest
from behavioral.pilot.protocol import contrast,bank,repeat_packs
from behavioral.pilot.gpu import validate_plan
from behavioral.pilot.common import fingerprint
from behavioral.pilot.observation import make_native,make_target,predict,loss,moments,BOUNDS

def test_symmetric_contrast_is_causal_zero_preserving_and_label_free():
    x=np.zeros((2,30,4));x[0,3]=[4,2,1,1]
    np.testing.assert_array_equal(contrast(x,1),x)
    np.testing.assert_array_equal(contrast(x,2)[0,3],[6,2,0,0])
    changed=x.copy();changed[:,20:]=8
    np.testing.assert_array_equal(contrast(x,2)[:,:20],contrast(changed,2)[:,:20])
    assert not contrast(np.zeros_like(x),2).any()
    permutation=[3,1,0,2]
    np.testing.assert_array_equal(contrast(x[:,:,permutation],2),contrast(x,2)[:,:,permutation])
    with pytest.raises(ValueError):contrast(-np.ones_like(x),2)

@pytest.mark.parametrize('n,seen,expected',[(24,15,4),(32,20,5),(12,12,2),(16,16,3)])
def test_confirmation_has_distinct_new_slots_and_minimum_batches(n,seen,expected):
    items=[dict(source_id=str(i)) for i in range(n)];forbidden={str(i):[i%20] for i in range(seen)}
    packs=repeat_packs(items,3,forbidden);assert len(packs)==expected
    slots=defaultdict(list)
    for p in packs:
        assert len(p)==20
        for slot,it in enumerate(p):
            if it:slots[it['source_id']].append(slot)
    for key,value in slots.items():assert len(value)==len(set(value))==3 and not set(value)&set(forbidden.get(key,[]))
    assert packs==repeat_packs(items,3,forbidden)

def test_banks_contain_only_preregistered_inputs_and_reference():
    for task,window in [('3class',1000),('4class',500)]:
        b=bank(task);assert len(b)==len({r['id'] for r in b})==9
        assert b[-1]['gain']==16 and b[-1]['window_ms']==window and b[-1]['contrast']==1

def test_changed_native_plan_or_uploaded_human_outcomes_are_rejected():
    plan=dict(human_outcomes_included=False,batch_size=20,seed=1729,batches=[dict(index=0,items=[None]*20)])
    plan['plan_sha256']=fingerprint(plan);validate_plan(plan)
    changed=copy.deepcopy(plan);changed['batches'][0]['items'].pop()
    with pytest.raises(ValueError):validate_plan(changed)
    changed=copy.deepcopy(plan);changed['human_outcomes_included']=True;changed.pop('plan_sha256');changed['plan_sha256']=fingerprint(changed)
    with pytest.raises(ValueError):validate_plan(changed)

def synthetic_observations():
    native=[]
    for noise in [.68,.74,.8,.86,.92]:
        for c in range(3):
            for image in range(2):
                native.append(dict(noise_level=noise,label=c,source_id=f'{c}-{image}',choice=(c+image)%3,tie=False,timeout=False,
                    L_s=.2+noise+image*.1,gap_hz=2+30*(1-noise)+image))
    view=make_native(native,3);theta=np.array([np.log(.7),.2,np.log(.8),.3,-1.,.7,.2]);p=predict(theta,view)
    human=[]
    for i,row in enumerate(native):
        for j in range(64):
            human.append(dict(noise_level=row['noise_level'],true_label_vision=row['label'],source_id=row['source_id'],subject_id=str(j%8),
                choice_vision=row['choice'],correct=row['choice']==row['label'],decision_time_s=float(np.exp(p['DT'][i,j])),reaction_time_s=float(np.exp(p['RT'][i,j])),confidence_0_100=float(p['C'][i,j])))
    return native,human,theta

def test_joint_observation_distribution_and_loss_recover_true_prediction():
    native,human,theta=synthetic_observations();n=make_native(native,3);h=make_target(human,3)
    p=predict(theta,n)
    assert np.all(np.exp(p['RT'])>=np.exp(p['DT'])) and np.all((p['C']>=0)&(p['C']<=100))
    score=loss(h,n,theta,True)
    assert score['total']<1e-10 and score['native_paths']==30 and score['observation_integration_points']==64
    changed=theta.copy();changed[4]+=3
    assert loss(h,n,changed)>score['total']+.01
    initial=moments(h,n);assert np.all(initial>=BOUNDS[:,0]) and np.all(initial<=BOUNDS[:,1])

def test_confidence_predictor_never_receives_ground_truth_labels():
    native,human,theta=synthetic_observations();before=predict(theta,make_native(native,3))
    changed=[dict(r,label=(r['label']+1)%3) for r in native];after=predict(theta,make_native(changed,3))
    for key in before:np.testing.assert_array_equal(before[key],after[key])

def test_missing_native_decisions_are_penalized_without_fabricating_reports():
    native,human,theta=synthetic_observations();n=make_native([dict(r,choice=-1,timeout=True,L_s=None,gap_hz=None) for r in native],3)
    score=loss(make_target(human,3),n,theta,True)
    assert score['unique_native_responses']==0 and score['DT_quantile']==score['RT_quantile']==score['confidence_quantile']==1
    assert predict(theta,n)['C'].shape==(0,64)

def test_human_holdout_changes_cannot_enter_fit_rows(tmp_path):
    import csv,json
    from behavioral.pilot.cohort import permitted_rows
    from behavioral.pilot.common import sha
    rows=[]
    for role in ['inner_fit','final_holdout']:
        rows.append(dict(task='3class',pilot_role=role,pilot_valid='True',correct='True',true_label_vision=0,choice_vision=0,
            decision_time_s=.5,reaction_time_s=1.,confidence_0_100=50.,noise_level=.68,subject_id=role,source_id=role,evaluation_partition='fit_candidate' if role=='inner_fit' else 'holdout_subject_and_source'))
    def save():
        with (tmp_path/'trials.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        (tmp_path/'cohort.json').write_text(json.dumps(dict(trials_sha256=sha(tmp_path/'trials.csv'))))
    save();before=permitted_rows(tmp_path,'3class','inner_fit')
    rows[1].update(decision_time_s=12,reaction_time_s=20,confidence_0_100=99,choice_vision=2,correct='False');save()
    assert permitted_rows(tmp_path,'3class','inner_fit')==before

def test_time_quantile_errors_do_not_create_capped_flat_plateaus():
    native,human,theta=synthetic_observations();target=make_target(human,3)
    changed=theta.copy();changed[0]=BOUNDS[0,0]
    score=loss(target,make_native(native,3),changed,True)
    assert score['DT_quantile']>1 and score['time_error_cap'] is None

def test_noise_only_null_has_same_choice_distribution_for_every_true_class():
    from behavioral.pilot.comparison import fit_null,null_summaries,null_loss
    native,human,theta=synthetic_observations();target=make_target(human,3);model=fit_null(human)
    matrix,continuous=null_summaries(model,target.groups,3)
    for start in range(0,len(matrix),3):
        np.testing.assert_allclose(matrix[start:start+3],np.tile(matrix[start],(3,1)))
    assert set(model['conditioning'])=={'noise_level'} and not model['image_information']
    assert null_loss(target,model)['choice_jsd']>0
    assert all(v['RT'][2]>=v['DT'][2] for v in continuous.values())

def test_crossed_uncertainty_does_not_refit_or_use_quadrature_as_trials():
    from behavioral.pilot.comparison import fit_null,crossed_bootstrap
    native,human,theta=synthetic_observations();target=make_target(human,3)
    original=theta.copy()
    r=crossed_bootstrap(human,{'selected':(native,theta),'reference':(native,theta)},target.norms,3,fit_null(human),repetitions=4)
    assert r['status']=='complete' and r['completed']==4
    np.testing.assert_array_equal(theta,original)
    assert r['paired_total_difference']['reference']['low']==0
    assert r['paired_total_difference']['reference']['high']==0

def test_missing_final_lock_blocks_holdout_reads(tmp_path,monkeypatch):
    from behavioral.pilot import finalize
    from behavioral.pilot.common import write
    monkeypatch.setattr(finalize,'inputs',lambda root,task:dict(bindings={}))
    monkeypatch.setattr(finalize,'permitted_rows',lambda *a,**k:pytest.fail('Held-out outcomes were loaded before calibration lock'))
    write(tmp_path/'final/3class/calibration.json',dict(status='incomplete',bindings={}))
    with pytest.raises(ValueError,match='locked calibrations'):finalize.evaluate_locked(tmp_path,'3class',1)

def test_powell_success_that_worsens_its_start_is_not_an_accepted_fit(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from behavioral.pilot import fit_worker
    from behavioral.pilot.common import write,sha
    native,human,theta=synthetic_observations()
    rows=[dict(r,candidate='fixed',threshold_hz=25.,phase='confirm') for r in native]
    endpoints=tmp_path/'endpoints.jsonl';endpoints.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write(tmp_path/'cohort.json',{})
    monkeypatch.setattr(fit_worker,'permitted_rows',lambda *a,**k:human)
    monkeypatch.setattr(fit_worker,'minimize',lambda *a,**k:SimpleNamespace(success=True,message='success',nfev=10,fun=1.,x=theta))
    write(tmp_path/'request.json',dict(output=str(tmp_path/'out.json'),cohort_root=str(tmp_path),cohort_sha256=sha(tmp_path/'cohort.json'),
          endpoints=str(endpoints),endpoints_sha256=sha(endpoints),observation_sha256=sha(fit_worker.__file__.replace('fit_worker.py','observation.py')),
          worker_sha256=sha(fit_worker.__file__),task='3class',k=3,training_role='inner_fit',sources=sorted({r['source_id'] for r in human}),
          candidate='fixed',threshold_hz=25.,norms=make_target(human,3).norms,start=theta.tolist(),seconds=120))
    result=fit_worker.run(tmp_path/'request.json')
    assert result['optimizer_success'] and not result['converged'] and result['status']=='rejected_regression'
    assert 'theta' not in result and 'training_score' not in result

def test_locked_final_evaluation_retains_all_three_tracks_and_repeat_coverage(tmp_path,monkeypatch):
    from behavioral.pilot import finalize
    from behavioral.pilot.comparison import fit_null
    from behavioral.pilot.common import write
    native,human,theta=synthetic_observations()
    noisy=[dict(r,phase='evaluate',input_mean_hz=[4.,2.,1.]) for r in native]
    clean=[dict(r,noise_level=0.,phase='evaluate',input_mean_hz=[40.,20.,10.]) for r in native[:6]]
    repeated=[]
    for c in range(3):
        for source in range(4):
            for level in [0.,.92]:
                for slot in range(5):repeated.append(dict(source_id=f'{c}-repeat-{source}',label=c,noise_level=level,
                    phase='repeat_check',slot=slot,choice=c,tie=False,timeout=False,L_s=.4,gap_hz=10.,input_mean_hz=[4.,2.,1.]))
    monkeypatch.setattr(finalize,'inputs',lambda *a:dict(bindings={},chosen=noisy+clean+repeated,reference=noisy))
    monkeypatch.setattr(finalize,'permitted_rows',lambda root,task,role:human)
    target=make_target(human,3)
    locked=dict(status='locked',bindings={},norms=target.norms,models={name:dict(theta=theta.tolist()) for name in ['selected','reference']},empirical_null=fit_null(human))
    locked['lock_sha256']=fingerprint(locked)
    write(tmp_path/'final/3class/calibration.json',locked)
    result=finalize.evaluate_locked(tmp_path,'3class',bootstrap=2)
    assert result['status']=='complete' and set(result['tracks'])==set(finalize.TRACKS)
    assert len(result['repeat_checks'])==24 and len(result['native'])==6
    for track in result['tracks'].values():
        assert track['selected']['score']['total']<1e-10
        assert track['uncertainty']['completed']==2
    with pytest.raises(FileExistsError):finalize.evaluate_locked(tmp_path,'3class',bootstrap=2)
