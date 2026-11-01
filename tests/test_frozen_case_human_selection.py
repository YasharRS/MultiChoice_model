import time
import numpy as np
import pytest
from behavioral.research import fast_observation
from behavioral.research.study import folds
from tools.fit_sustained_readout_humans import partition
from tools.fit_frozen_case_humans import best_record,physical_shortlist,choose_inner
from tools.frozen_case_human_bank_data import check_arrays,check_human_alignment


def candidate(name,loss,gate=0.,suffix='a'):
    view=dict(id=name+'__'+suffix,physical_candidate=name,dwell_ms=50.,margin_hz=0.,threshold_hz=20.,
        gate_fraction=gate,setting=dict(gain=8.,window_ms=1000.,evidence_case='causal-kernel'))
    return dict(id=view['id']+'::parametric',view_spec=view,confidence='parametric',
                aggregate=dict(total=loss),status='moment_screen_only')


def test_tie_uses_registered_delay_order_and_refinement_keeps_distinct_physical_models():
    delayed=candidate('trained',.1,.5);earlier=candidate('trained',.1005,0.,'b');original=candidate('original',.12)
    assert best_record([delayed,earlier])==earlier
    assert [r['view_spec']['physical_candidate'] for r in physical_shortlist([delayed,earlier,original])]==['trained','original']
    delayed['status']='no_converged_fit'
    assert best_record([delayed,earlier])==earlier
    with pytest.raises(ValueError):best_record([delayed])


def test_r1_views_require_disjoint_valid_outcomes_and_physical_neural_values():
    a=dict(choice=np.array([[0,-1,1]],dtype=np.int16),tie=np.array([[False,True,False]]),
           timeout=np.array([[False,False,False]]),neural_latency_ms=np.array([[300.,300.,500.]]),
           confidence_rate_gap_hz=np.array([[4.,0.,10.]]))
    check_arrays(a,1,3,3)
    with pytest.raises(ValueError,match='columns'):check_arrays(a,2,3,3)
    bad={k:v.copy() for k,v in a.items()};bad['timeout'][0,1]=True
    with pytest.raises(ValueError,match='disjoint'):check_arrays(bad,1,3,3)
    bad={k:v.copy() for k,v in a.items()};bad['choice'][0,1]=2
    with pytest.raises(ValueError,match='disjoint'):check_arrays(bad,1,3,3)
    bad={k:v.copy() for k,v in a.items()};bad['neural_latency_ms'][0,0]=np.nan
    with pytest.raises(ValueError,match='neural'):check_arrays(bad,1,3,3)


def test_outer_heldout_human_changes_cannot_change_inner_snn_wang_selection(monkeypatch):
    human=[];native=[]
    for label in range(3):
        for image in range(10):
            for noise in (.68,.74,.8,.86,.92):
                source=f'{label}/{image}'
                native.append(dict(source_id=source,noise_level=noise,label=label,choice=label,
                    tie=False,timeout=False,L_s=.4,gap_hz=10.,repeat=0,slot=image%20))
                for subject in range(20):
                    human.append(dict(source_id=source,subject_id=str(subject),noise_level=noise,
                        true_label_vision=label,choice_vision=label,correct=True,decision_time_s=1.,
                        reaction_time_s=2.,confidence_0_100=70.))
    mapping=folds(human,'source');train,nf=partition(human,native,'source',mapping,0,False)
    held,_=partition(human,native,'source',mapping,0,True)
    wrong=[dict(r,choice=(r['choice']+1)%3) for r in nf]
    views=[candidate(name,.1)['view_spec'] for name in ('trained','original')]
    original=fast_observation.fit
    def calibration(target,native,kind,**kwargs):
        value=original(target,native,kind,refine=False)
        if kwargs.get('refine'):value['status']='converged'
        return value
    monkeypatch.setattr(fast_observation,'fit',calibration)
    kwargs=dict(grouping='source',views=views,eligible=[0,1],k=3,deadline=time.monotonic()+120,
                stamp=lambda *a,**kw:None,save=lambda *a:None)
    first=choose_inner(train,{0:nf,1:wrong},**kwargs)
    for row in held:
        row.update(choice_vision=(row['choice_vision']+1)%3,correct=False,confidence_0_100=0.,reaction_time_s=100.)
    second=choose_inner(train,{0:nf,1:wrong},**kwargs)
    assert first==second and first['selected_view']==0
    assert {r['source_id'] for r in train}.isdisjoint({r['source_id'] for r in held})
    assert len(nf)==len({(r['source_id'],r['noise_level']) for r in nf})


def test_every_subject_image_noise_is_unique_and_every_human_label_matches_vision():
    native=[dict(source_id=f'{c}/{s}',label=c,noise_level=n) for c in range(3) for s in range(10) for n in (.68,.74,.8,.86,.92)]
    human=[dict(subject_id=str(s),source_id=r['source_id'],noise_level=r['noise_level'],true_label_vision=r['label']) for r in native for s in range(20)]
    check_human_alignment(human,native,3)
    # Preserve total row count,20subjects and20observations/image: duplicate a
    # subject on one image must not be mistaken for balanced human coverage.
    repeated=[dict(r) for r in human];repeated[0]=dict(repeated[1])
    with pytest.raises(ValueError,match='duplicated'):check_human_alignment(repeated,native,3)
    wrong=[dict(r) for r in human];wrong[0]['true_label_vision']=2
    with pytest.raises(ValueError,match='class order'):check_human_alignment(wrong,native,3)
