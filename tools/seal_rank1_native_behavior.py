"""Seal the negative paired native probe, retained costs and descriptive plots."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read
from tools.native_residual_behavior_inputs import bind,bound
from tools.kaggle_parallel_vision import write_json

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
RUN=ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-rank1-native-20261103t041511z'


def run(output):
    output=Path(output).resolve();cpu,tick=time.process_time(),time.monotonic()
    if output.exists():raise FileExistsError('Preserve every sealed result')
    review_path=BASE/'native_residual_observers_TRAIN_review_03/TRAIN_verification.json'
    review=read(review_path);ledger=bound(review['observer_ledger'])
    native=read(RUN/'verified_01/comparison.json');gpu=read(BASE/'account_costs_after_rank1_native_01.json')
    diag=read(BASE/'rank1_transfer_localization_01/report.json')
    if (review['status']!='verified_available_invalid_preserved' or len(review['invalid'])!=10
            or review['checked'] or len(review['exact_reference_reuses'])!=10
            or any(r['status']!='choice_guard_failed' or not r['native_eligible'] for r in review['invalid'])
            or native['status']!='verified' or native['native_data_paths']!=5040
            or gpu['independent_published_rehash']['files']!=2052):
        raise ValueError('Complete independent proof and all ten negative choice gates required')
    results={}
    for task in ('3class','4class'):
        rows=[r for r in review['choice_recounts'] if r['task']==task]
        if len(rows)!=5:raise ValueError('Exactly five original source contexts/task required')
        fields={}
        for arm in ('reference','candidate'):
            fields[arm]={f:float(np.mean([r['raw'][arm][f] for r in rows]))
                for f in ('choice_jsd','accuracy_mae','human_balanced_accuracy','native_expected_balanced_accuracy','timeout_fraction')}
        counter=[r for r in diag['paired_simpler_counter_records'] if r['task']==task]
        results[task]=dict(qualified_native_controls=5,choice_guards_passed=0,source_contexts=5,
            descriptive_overlapping_fold_mean=fields,JSD_worsened_contexts=sum(r['raw']['candidate']['choice_jsd']>r['raw']['reference']['choice_jsd'] for r in rows),
            new_DT_RT_confidence_calibrations=0,
            simpler_counter_head_change=dict(views=40,all_relative_choice_guards_nonworse=sum(max(r['guard_differences'].values())<=1e-12 for r in counter),
                JSD_improved=sum(r['guard_differences']['choice_jsd']<-1e-12 for r in counter),
                JSD_worsened=sum(r['guard_differences']['choice_jsd']>1e-12 for r in counter)))
    output.mkdir();import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey='col')
    for row,task in enumerate(('3class','4class')):
        records=sorted([r for r in review['choice_recounts'] if r['task']==task],key=lambda r:r['context'])
        for col,(field,label) in enumerate((('choice_jsd','Response-distribution error (JSD)'),('accuracy_mae','Accuracy error by class/noise (MAE)'))):
            ax=axes[row,col]
            for i,r in enumerate(records):
                a,b=(r['raw'][arm][field] for arm in ('reference','candidate'))
                ax.plot([i-.09,i+.09],[a,b],color='.65',linewidth=1,zorder=1)
                ax.scatter(i-.09,a,color='#2874A6',label='Frozen reference' if i==0 else None,zorder=2)
                ax.scatter(i+.09,b,color='#CA6F1E',marker='s',label='Rank-1 correction' if i==0 else None,zorder=2)
            ax.set_title(f'{task[0]} choices: {label}');ax.set_xticks(range(5),[str(i+1) for i in range(5)])
            upper=max(r['raw'][arm][field] for r in review['choice_recounts'] for arm in ('reference','candidate'))
            ax.grid(axis='y',alpha=.25);ax.set_ylim(0,max(upper*1.18,.01));ax.set_ylabel('Lower is better')
            if row==1:ax.set_xlabel('OwnTRAIN source context')
    axes[0,0].legend(loc='upper left',frameon=False)
    fig.suptitle('Actual full-Wang paired R3: the new connector is not promoted',fontsize=14)
    fig.text(.5,.015,'TRAIN diagnostic; overlapping folds, not independent replicates. 0/5 choice gates passed per task; no new DT/RT/confidence fit.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.045,1,.95])
    for ext in ('png','svg'):fig.savefig(output/('paired_native_choice_errors.'+ext),dpi=180)
    plt.close(fig)
    repaired=next(a for a in ledger['attempts'] if a['task']=='4class')
    reused=next(a for a in ledger['attempts'] if a['task']=='3class')
    if not reused.get('terminal_task_reused_exactly') or repaired.get('terminal_task_reused_exactly'):
        raise ValueError('Repaired K4 and exact reused K3 cost origins differ')
    failure2=read(BASE/'native_residual_observers_TRAIN_review_02/failure.json')
    closure=dict(schema='native_residual_behavioral_negative_stage_closure_v29',recorded_at=datetime.now(timezone.utc).isoformat(),
        prior_local_ledger=bind(BASE/'native_residual_observer_policy_failure_01/failure.json'),
        prior_GPU_ledger=bind(BASE/'account_costs_after_rank1_native_01.json'),
        actual_process_charges=dict(repaired_four_class_task=bound(repaired['result'])['actual_process_seconds'],
            failed_second_review=failure2['actual_process_seconds'],successful_third_review=review['actual_process_seconds'],
            saved_data_localization=diag['actual_process_seconds']),
        cached_three_class_task_new_fit_charge=0.,all_prior_costs_retained=True,
        cost_note='K3 is copied byte-exactly from the earlier terminal task, already charged there. Both failed reviews remain charged. Collector/API/startup/test/I/O CPU not measured and not claimed zero.')
    closure['actual_process_charges']['sealing_and_plotting']=time.process_time()-cpu
    closure['actual_measured_process_seconds']=sum(closure['actual_process_charges'].values())
    write_json(output/'cost_closure.json',closure)
    report=dict(schema='sealed_rank1_native_behavioral_failure_review_v29',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='scientific_negative_preserved',goal=bind(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json'),
        native_bank=bind(RUN/'verified_01/comparison.json'),independent_TRAIN_review=bind(review_path),
        failed_policy_review=bind(BASE/'native_residual_observer_policy_failure_01/failure.json'),
        failed_second_review=bind(BASE/'native_residual_observers_TRAIN_review_02/failure.json'),
        reviewer_repair=bind(ROOT/'research/NATIVE_RESIDUAL_RANK1_REVIEW_REPAIR_20261103_v29.json'),
        localization=bind(BASE/'rank1_transfer_localization_01/report.json'),GPU_costs_and_rehash=bind(BASE/'account_costs_after_rank1_native_01.json'),
        cost_closure=bind(output/'cost_closure.json'),tasks=results,
        conclusion='A valid residual-regression proxy is not a valid native human-choice improvement. All10full-Wang source transfers passed technical controls but failed choice-first acceptance; all10JSDerrors increased. DT/RT/confidence calibration was correctly skipped. Frozen best reviewed versions remain unchanged.',
        interpretation='Cosine alignment is positive but is not a behavioral improvement or proof of overshoot. Effects depend on the nonlinear evidence-to-choice link; simpler counter changes are mixed. No isolated SNN bottleneck or recurrence necessity has been established.',
        next_question='A bounded native amplitude intervention can distinguish an excessive correction from a scientifically unhelpful direction. Only an actual ownTRAIN neural-choice objective may qualify it; no proxy or probability interpolation is a measured Wang result.',
        source=bind(__file__),figures=[bind(output/('paired_native_choice_errors.'+ext)) for ext in ('png','svg')],
        held_evaluation_performed=False,full_presented_stimulus_coverage=False,final_R10_confirmation=False,
        Wang_added_value_established=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'report.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.output)
    print(json.dumps(dict(status=r['status'],new_human_report_fits=0,accepted_tasks=0)))
