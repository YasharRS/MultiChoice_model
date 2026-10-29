"""Figure metrics must retain no decisions and exclude calibration/repeat stages."""
import copy
import pytest
from tools.plot_connected_wang_results import _summaries,repeat_subset_summary


def job_fixture():
    a=dict(stage='evaluating',label=0,choice=0,tie=False,timeout=False,noise_level=0.,
           input_mean_hz=[1.,2.,3.],neural_latency_ms=300.,rate_gap_hz=2.)
    b=dict(stage='evaluating',label=1,choice=-1,tie=False,timeout=True,noise_level=0.,
           input_mean_hz=[0.,0.,0.],neural_latency_ms=None,rate_gap_hz=None)
    matrix=[[1,0,0,0,0],[0,0,0,0,1],[0,0,0,0,0]]
    summary=dict(n=2,classes=['cow','dog','horse'],confusion_matrix=matrix,response_counts=[1,0,0,0,1],accuracy=.5,
                 neural_latency_ms_quantiles=[300.]*3,rate_gap_hz_quantiles=[2.]*3,active_window_input_mean_hz_by_pool=[.5,1.,1.5])
    return dict(task='3class',n_choices=3,trials=[a,b,{**a,'stage':'calibrating'},{**a,'stage':'repeating'}],evaluation_by_noise={'0.0':summary})


def test_primary_figure_denominators_include_timeout_and_only_evaluating_rows():
    classes,groups=_summaries(job_fixture())
    assert classes==['cow','dog','horse']
    assert len(groups)==1 and len(groups[0]['rows'])==2
    assert groups[0]['summary']['accuracy']==.5
    assert groups[0]['matrix'][1,-1]==1


def test_accuracy_cannot_silently_drop_missing_decisions():
    job=job_fixture();job['evaluation_by_noise']['0.0']['accuracy']=1.
    with pytest.raises(ValueError,match='Accuracy omits'):_summaries(job)


def test_no_decision_has_no_invented_neural_latency():
    job=job_fixture();job['evaluation_by_noise']['0.0']['neural_latency_ms_quantiles']=[150.]*3
    with pytest.raises(ValueError,match='quantiles differ'):_summaries(job)


def test_five_repeat_summary_preserves_wrong_and_no_decision_outcomes_and_slot_pairing():
    rows=[]
    for split,noise,choices in (('test_clean',0.,[0,0,0,1,-1]),('test_noisy',.92,[0,1,1,1,-1])):
        for repeat,choice in enumerate(choices):
            rows.append(dict(stage='repeating',source_id='cow/cow1-000-000',split=split,noise_level=noise,
                class_name='cow',choice_class=['cow','dog','horse'][choice] if choice>=0 else None,
                label=0,choice=choice,tie=False,timeout=choice<0,repeat=repeat,batch=int(noise>0),slot=repeat))
    summary=repeat_subset_summary(dict(task='3class',trials=rows))
    assert summary['source_noise_groups']==2 and summary['complete_five_repeat_groups']==2
    assert summary['groups'][0]['distinct_outcomes']==3
    assert summary['groups'][0]['modal_outcome_agreement_fraction']==.6
    assert summary['groups'][0]['no_decisions']==1
    assert len(summary['paired_clean_high_noise_repeats'])==5
    assert all(pair['same_native_slot'] for pair in summary['paired_clean_high_noise_repeats'])
    assert summary['paired_outcome_agreement_fraction']==.6
