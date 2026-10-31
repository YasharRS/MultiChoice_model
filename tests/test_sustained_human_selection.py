import time
import numpy as np
from tools.fit_sustained_readout_humans import derived_rows,partition,shortlist_inner
from behavioral.research.study import folds


def fixture():
    human=[];native=[]
    for c in range(3):
        for s in range(10):
            for noise in (.68,.74,.8,.86,.92):
                row=dict(source_id=f'{c}/{s}',noise_level=noise,label=c,choice=c,
                    tie=False,timeout=False,L_s=.5+.1*noise,gap_hz=10.)
                native.append(row)
                for subject in range(20):
                    human.append(dict(source_id=row['source_id'],subject_id=str(subject),noise_level=noise,
                        true_label_vision=c,choice_vision=c,correct=True,
                        decision_time_s=1.,reaction_time_s=2.,confidence_0_100=70.))
    return human,native


def test_outer_held_out_responses_cannot_enter_inner_selection():
    human,native=fixture();mapping=folds(human,'source')
    train,nf=partition(human,native,'source',mapping,0,False)
    held,_=partition(human,native,'source',mapping,0,True)
    views=[{},dict(dwell_ms=50.,threshold_hz=20.,margin_hz=5.),dict(dwell_ms=100.,threshold_hz=20.,margin_hz=5.)]
    bad=[dict(r,choice=(r['choice']+1)%3) for r in nf]
    kwargs=dict(grouping='source',views=views,eligible=[1,2],k=3,deadline=time.monotonic()+60,progress=lambda **_:None)
    a=shortlist_inner(train,{1:nf,2:bad},**kwargs)
    for row in held:row['choice_vision']=(row['choice_vision']+1)%3;row['confidence_0_100']=0.
    b=shortlist_inner(train,{1:nf,2:bad},**kwargs)
    assert a==b and a['selected_view']==1
    assert {r['source_id'] for r in train}.isdisjoint({r['source_id'] for r in held})


def test_subject_split_does_not_invent_subject_specific_neural_repetitions():
    human,native=fixture();mapping=folds(human,'subject')
    h,n=partition(human,native,'subject',mapping,0,True)
    assert len({r['subject_id'] for r in h})==4 and n is native


def test_missing_neural_choices_keep_no_time_or_confidence_and_preserve_identity():
    _,native=fixture();row=native[:2]
    arrays=dict(choice=np.array([[0,-1]]),tie=np.array([[False,False]]),timeout=np.array([[False,True]]),
        neural_latency_ms=np.array([[500.,np.nan]]),confidence_rate_gap_hz=np.array([[10.,np.nan]]))
    actual=derived_rows(row,arrays,0)
    assert actual[0]['L_s']==.5 and actual[1]['L_s'] is None and actual[1]['gap_hz'] is None
    assert actual[1]['timeout'] and actual[1]['source_id']==row[1]['source_id']
    assert row[1]['choice']>=0


def test_legacy_tie_crossing_clock_is_preserved_but_never_becomes_behavioral_time():
    from behavioral.pilot.observation import make_native
    _,native=fixture();rows=native[:2]
    arrays=dict(choice=np.array([[0,-1]]),tie=np.array([[False,True]]),timeout=np.array([[False,False]]),
        neural_latency_ms=np.array([[500.,750.]]),confidence_rate_gap_hz=np.array([[10.,np.nan]]))
    actual=derived_rows(rows,arrays,0)
    assert actual[1]['L_s']==.75 and actual[1]['gap_hz'] is None
    np.testing.assert_equal(make_native(actual,3).valid_indices,[0])
