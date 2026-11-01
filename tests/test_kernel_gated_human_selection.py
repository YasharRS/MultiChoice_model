import time
import pytest
from behavioral.research import fast_observation
from behavioral.research.study import folds
from tools.fit_sustained_readout_humans import partition
from tools.fit_kernel_gated_humans import best_record,physical_shortlist,choose_inner


def candidate(name,loss,gate=0.,suffix='a'):
    view=dict(id=name+'__'+suffix,physical_candidate=name,dwell_ms=50.,margin_hz=0.,threshold_hz=20.,
        gate_fraction=gate,setting=dict(gain=16.,window_ms=1000.,evidence_case='causal-kernel'))
    return dict(id=view['id']+'::parametric',view_spec=view,confidence='parametric',
                aggregate=dict(total=loss),status='moment_screen_only')


def test_ties_prefer_less_imposed_delay_and_confirmation_retains_both_physical_models():
    a=candidate('kernel',.1,.5);b=candidate('kernel',.1005,0.,'b');reference=candidate('reference',.12)
    assert best_record([a,b])==b
    assert [r['view_spec']['physical_candidate'] for r in physical_shortlist([a,b,reference])]==['kernel','reference']
    a['status']='no_converged_fit'
    assert best_record([a,b])==b
    with pytest.raises(ValueError):best_record([a])


def test_repeated_native_paths_do_not_let_outer_heldout_human_changes_affect_inner_selection(monkeypatch):
    human=[];native=[]
    for label in range(4):
        for image in range(10):
            for noise in (.68,.74,.8,.86,.92):
                source=f'{label}/{image}'
                for repeat in range(10):
                    native.append(dict(source_id=source,noise_level=noise,label=label,choice=label,
                        tie=False,timeout=False,L_s=.4+.01*repeat,gap_hz=10.+repeat,repeat=repeat,slot=repeat))
                for subject in range(20):
                    human.append(dict(source_id=source,subject_id=str(subject),noise_level=noise,
                        true_label_vision=label,choice_vision=label,correct=True,decision_time_s=1.,
                        reaction_time_s=2.,confidence_0_100=70.))
    mapping=folds(human,'source');train,nf=partition(human,native,'source',mapping,0,False)
    held,_=partition(human,native,'source',mapping,0,True)
    wrong=[dict(r,choice=(r['choice']+1)%4) for r in nf]
    views=[candidate(name,.1)['view_spec'] for name in ('kernel','reference')]
    original=fast_observation.fit
    def calibration(target,native,kind,**kwargs):
        value=original(target,native,kind,refine=False)
        if kwargs.get('refine'):value['status']='converged'
        return value
    monkeypatch.setattr(fast_observation,'fit',calibration)
    kwargs=dict(grouping='source',views=views,eligible=[0,1],k=4,deadline=time.monotonic()+120,
                stamp=lambda *a,**kw:None,save=lambda *a:None)
    first=choose_inner(train,{0:nf,1:wrong},**kwargs)
    for row in held:
        row.update(choice_vision=(row['choice_vision']+1)%4,correct=False,confidence_0_100=0.,reaction_time_s=100.)
    second=choose_inner(train,{0:nf,1:wrong},**kwargs)
    assert first==second and first['selected_view']==0
    assert {r['source_id'] for r in train}.isdisjoint({r['source_id'] for r in held})
    assert len(nf)==len({(r['source_id'],r['noise_level']) for r in nf})*10
