import time
import pytest
from behavioral.research.study import folds
from behavioral.research import fast_observation
from tools.fit_sustained_readout_humans import partition
from tools.fit_coupling_humans import best_record,physical_shortlist,choose_inner


def candidate(physical,score,*,confidence='parametric',gain=8.,status='moment_screen_only',suffix='a'):
    view=dict(id=physical+'__'+suffix,physical_candidate=physical,dwell_ms=50.,margin_hz=0.,threshold_hz=20.,
        setting=dict(gain=gain,window_ms=1000.,evidence_case='reference-global-temporal'))
    return dict(id=view['id']+'::'+confidence,view_spec=view,confidence=confidence,aggregate=dict(total=score),status=status)


def test_confirmation_compares_distinct_native_models_not_two_readouts_of_one_model():
    a=candidate('a',.1);second_a=candidate('a',.101,suffix='b');b=candidate('b',.15)
    assert [r['view_spec']['physical_candidate'] for r in physical_shortlist([a,second_a,b])]==['a','b']
    invalid=candidate('bad',0.,status='no_converged_fit')
    assert best_record([a,invalid])==a
    with pytest.raises(ValueError):best_record([invalid])


def test_epsilon_ties_do_not_select_a_larger_gain_on_numerical_noise():
    low=candidate('low',.101,gain=2.);high=candidate('high',.1005,gain=16.)
    assert best_record([low,high])==low
    high['aggregate']['total']=.09
    assert best_record([low,high])==high


def test_frozen_causal_mapping_suffixes_and_global_shared_keep_feature_complexity_order():
    a=candidate('regional',.1);b=candidate('global',.1)
    a['view_spec']['setting']['evidence_case']='regional-temporal__instant__b1__p0'
    b['view_spec']['setting']['evidence_case']='global-shared__signed_integrated__b0__p2'
    assert best_record([a,b])==b
    b['view_spec']['setting']['evidence_case']='reference-global-temporal__signed_integrated__b0.5__p2'
    assert best_record([a,b])==b
    b['view_spec']['setting']['evidence_case']='unknown-new-architecture'
    with pytest.raises(KeyError):best_record([b])


def test_inner_confirmation_is_invariant_to_outer_heldout_human_changes(monkeypatch):
    human=[];native=[]
    for label in range(3):
        for image in range(10):
            for noise in (.68,.74,.8,.86,.92):
                source=f'{label}/{image}'
                native.append(dict(source_id=source,noise_level=noise,label=label,choice=label,tie=False,timeout=False,L_s=.5,gap_hz=10.))
                for subject in range(20):human.append(dict(source_id=source,subject_id=str(subject),noise_level=noise,
                    true_label_vision=label,choice_vision=label,correct=True,decision_time_s=1.,reaction_time_s=2.,confidence_0_100=70.))
    mapping=folds(human,'source');train,nf=partition(human,native,'source',mapping,0,False)
    held,_=partition(human,native,'source',mapping,0,True)
    views=[candidate(name,.1)['view_spec'] for name in ('a','b')]
    wrong=[dict(r,choice=(r['choice']+1)%3) for r in nf]
    original=fast_observation.fit
    def calibration(target,native,kind,**kwargs):
        value=original(target,native,kind,refine=False)
        if kwargs.get('refine'):value['status']='converged'
        return value
    monkeypatch.setattr(fast_observation,'fit',calibration)
    kwargs=dict(grouping='source',views=views,eligible=[0,1],k=3,deadline=time.monotonic()+60,
        stamp=lambda *args,**kw:None,save=lambda *args:None)
    first=choose_inner(train,{0:nf,1:wrong},**kwargs)
    for row in held:
        row['choice_vision']=(row['choice_vision']+1)%3;row['correct']=False
        row['confidence_0_100']=0.;row['reaction_time_s']=100.
    second=choose_inner(train,{0:nf,1:wrong},**kwargs)
    assert first==second and first['selected_view']==0
    assert {r['source_id'] for r in train}.isdisjoint({r['source_id'] for r in held})
