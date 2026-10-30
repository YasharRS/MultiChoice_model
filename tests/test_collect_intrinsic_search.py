"""Cross-stage winners need all converged source/subject folds and real scores."""
import pytest
from behavioral.pilot.common import read,write,sha
from tools import collect_intrinsic_search as collector


def fixture(tmp_path,monkeypatch):
    root=tmp_path/'repo';monkeypatch.setattr(collector,'ROOT',root)
    proof=tmp_path/'work/kaggle_parallel_vision/round-s1/verified/comparison.json';write(proof,dict(status='verified'))
    score=dict(total=.2,choice_jsd=.1,DT_quantile=.3,RT_quantile=.3,time_quantile=.3,confidence_quantile=.2)
    case=dict(setting=dict(id='circuit',circuit=dict(w_plus=1.6,inhibition_scale=1.,tau_nmda_ms=100.,background_scale=1.)),
        threshold_hz=25.,confidence='parametric',aggregate=score,status='converged',
        folds=[dict(grouping=kind,fold=i,status='converged',validation=score) for kind in ('source','subject') for i in range(5)])
    for task in ('3class','4class'):
        path=tmp_path/'work/iterative_human_fit/round/cpu'/task/'s1'
        write(path/'result.json',dict(status='complete',bank_sha256=sha(proof),original=case,noise_only_null=dict(aggregate=score),registered_human_bounds=score))
        write(path/'refined/comparison.json',dict(cases=[case],binding={key:'fixed' for key in ('cohort_sha256','trials_sha256','folds','observation_sha256','calibration_sha256')}))
    return tmp_path/'work/iterative_human_fit/round/cpu/3class/s1/refined/comparison.json'


def test_comparison_does_not_call_search_subset_final_success(tmp_path,monkeypatch):
    fixture(tmp_path,monkeypatch);r=collector.collect('round',['s1'],tmp_path/'out')
    assert not r['goal_complete'] and r['tasks']['3class']['status']=='search_subset_only'
    assert (tmp_path/'out/candidates.csv').is_file()


@pytest.mark.parametrize('corruption',['missing_fold','invalid_status','changed_score'])
def test_incomplete_nonconverged_or_inconsistent_scores_cannot_rank(tmp_path,monkeypatch,corruption):
    path=fixture(tmp_path,monkeypatch);r=read(path);case=r['cases'][0]
    if corruption=='missing_fold':case['folds'].pop()
    elif corruption=='invalid_status':case['folds'][0]['status']='nonconverged'
    else:case['aggregate']['total']=.01
    write(path,r)
    with pytest.raises(ValueError):collector.collect('round',['s1'],tmp_path/'out')
