import copy
import numpy as np
from behavioral.research.study import folds,human_ceiling
from behavioral.research.calibration import fit_histogram,fit,score
from behavioral.pilot.observation import make_target,make_native,predict

def observations():
    native=[]
    for level in [.68,.74,.8,.86,.92]:
        for label in range(3):
            for source in range(5):
                choice=(label+(source==4))%3
                native.append(dict(source_id=f'{label}-{source}',label=label,noise_level=level,choice=choice,tie=False,timeout=False,L_s=.3+source*.1+level,gap_hz=2+source*4+10*(1-level)))
    n=make_native(native,3);theta=np.array([np.log(.7),.2,np.log(.8),.3,-1,.7,.2]);prediction=predict(theta,n)
    human=[]
    for i,r in enumerate(native):
        for j in range(20):human.append(dict(source_id=r['source_id'],subject_id=str(j),true_label_vision=r['label'],noise_level=r['noise_level'],
            choice_vision=r['choice'],correct=r['choice']==r['label'],decision_time_s=float(np.exp(prediction['DT'][i,j])),
            reaction_time_s=float(np.exp(prediction['RT'][i,j])),confidence_0_100=float(prediction['C'][i,j])))
    return native,human

def test_folds_keep_all_corruptions_of_a_source_and_balance_classes():
    native,human=observations();mapping=folds(human,'source');subjects=folds(human,'subject')
    assert len(mapping)==15 and len(subjects)==20
    for fold in range(5):
        assert sum(v==fold for v in subjects.values())==4
        assert {r['true_label_vision'] for r in human if mapping[r['source_id']]==fold}=={0,1,2}
    altered=copy.deepcopy(human)
    for r in altered:r['confidence_0_100']=0;r['choice_vision']=2
    assert folds(altered,'source')==mapping and folds(altered,'subject')==subjects

def test_histogram_mapping_is_monotone_and_cannot_fabricate_ranks_for_ties():
    native,human=observations();target=make_target(human,3)
    mapping=fit_histogram(target,make_native(native,3))
    assert np.all(np.diff(mapping['x'])>0) and np.all(np.diff(mapping['y'])>=0)
    tied=make_native([dict(r,gap_hz=5.) for r in native],3);mapping=fit_histogram(target,tied)
    assert len(mapping['x'])==len(mapping['y'])==1 and 0<=mapping['y'][0]<=100

def test_both_calibration_families_use_the_same_time_and_choice_objective():
    native,human=observations();target=make_target(human,3);view=make_native(native,3)
    a=fit(target,view,'parametric');b=fit(target,view,'histogram')
    assert a['status']==b['status']=='moment_coarse_only'
    sa,sb=score(target,view,a),score(target,view,b)
    for key in ('choice_jsd','DT_quantile','RT_quantile'):assert sa[key]==sb[key]
    assert not b['confidence']['labels_or_noise_in_mapping']

def test_human_benchmark_is_registered_before_model_search(tmp_path):
    native,human=observations();path=tmp_path/'benchmark.json'
    result=human_ceiling(human,3,path,repetitions=4)
    assert result['subjects']==20 and len(result['records'])==4 and not result['independent_final_test']
    assert all(np.isfinite(v) and v>=0 for v in result['thresholds_95'].values())
