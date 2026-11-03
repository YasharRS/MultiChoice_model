"""Seal independently verified ownTRAIN amplitude results, never select on held data."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read
from tools.native_step_behavior_inputs import bind,bound,check_sources
from tools.kaggle_parallel_vision import write_json

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
RUN=ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-rank1-step-20261103t052301z'
TASKS=('3class','4class')
CONTEXTS=tuple('source_'+str(i) for i in range(5))


def trajectory(current,previous):
    """Require exact source ownership and identical cached reference observations."""
    for review in (current,previous):
        if (review['status'] not in ('verified','verified_available_invalid_preserved')
                or review.get('held_evaluation_performed') is not False or review.get('new_fits') is not False):
            raise ValueError('Independent ownTRAIN review required; no held result or producer-only score')
    now={(r['task'],r['context'],r['gamma']):r for r in current['choice_recounts']}
    old={(r['task'],r['context']):r for r in previous['choice_recounts']}
    expected={(t,c,g) for t in TASKS for c in CONTEXTS for g in (.25,.5)}
    if len(current['choice_recounts'])!=20 or set(now)!=expected or len(previous['choice_recounts'])!=10 or set(old)!={(t,c) for t in TASKS for c in CONTEXTS}:
        raise ValueError('Complete original twenty amplitude views and ten old views required')
    result=[]
    for task in TASKS:
        k=int(task[0])
        for context in CONTEXTS:
            prior=old[task,context]
            reference=prior['raw']['reference']
            for gamma in (0.,.25,.5,1.):
                item=prior if gamma in (0.,1.) else now[task,context,gamma]
                for field in ('choice_jsd','accuracy_mae','human_balanced_accuracy','native_expected_balanced_accuracy',
                              'human_matrix','model_matrix','groups','unique_fraction','tie_fraction','timeout_fraction'):
                    np.testing.assert_allclose(item['raw']['reference'][field],reference[field],rtol=0,atol=1e-12,
                        err_msg='Cached reference scope or outcomes differ between amplitude experiments')
                raw=reference if gamma==0. else item['raw']['candidate']
                h,m=np.asarray(raw['human_matrix']),np.asarray(raw['model_matrix'])
                if h.shape!=m.shape or h.shape!=(5*k,k+2) or not np.isfinite(m).all() or (m<0).any():
                    raise ValueError('All original class/noise response groups and unresolved responses required')
                np.testing.assert_allclose(h,reference['human_matrix'],rtol=0,atol=1e-12,
                    err_msg='The actual human comparison target changed across amplitudes')
                np.testing.assert_allclose(raw['groups'],reference['groups'],rtol=0,atol=1e-12)
                np.testing.assert_allclose(m.sum(axis=1),1.,rtol=0,atol=1e-12)
                result.append(dict(task=task,context=context,gamma=gamma,native_eligible=True if gamma==0. else item['native_eligible'],
                    choice_gate_passed=True if gamma==0. else item['choice_gate_passed'],
                    choice_jsd=raw['choice_jsd'],accuracy_mae=raw['accuracy_mae'],
                    max_response_bias=float(np.max(abs(m[:,:k].mean(axis=0)-h[:,:k].mean(axis=0)))),
                    native_expected_balanced_accuracy=raw['native_expected_balanced_accuracy'],
                    human_balanced_accuracy=raw['human_balanced_accuracy'],tie_fraction=raw['tie_fraction'],
                    timeout_fraction=raw['timeout_fraction'],scope='overlapping_source_ownTRAIN_pilot_R3_not_held'))
    return result


def make_figure(rows,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fields=(('choice_jsd','Choice-distribution error (JSD)'),('accuracy_mae','Class/noise accuracy error (MAE)'),
            ('max_response_bias','Maximum response-frequency bias'))
    fig,axes=plt.subplots(2,3,figsize=(12.8,7.4),sharex=True,sharey='col')
    palette=plt.get_cmap('tab10')
    for ti,task in enumerate(TASKS):
        for fi,(field,title) in enumerate(fields):
            ax=axes[ti,fi]
            for ci,context in enumerate(CONTEXTS):
                records=sorted((r for r in rows if r['task']==task and r['context']==context),key=lambda r:r['gamma'])
                ax.plot([r['gamma'] for r in records],[r[field] for r in records],'-o',color=palette(ci),
                        linewidth=1.4,markersize=4,label='Context '+str(ci+1))
                for record in records:
                    if record['gamma']>0 and not record['choice_gate_passed']:
                        ax.scatter(record['gamma'],record[field],marker='x',s=52,color=palette(ci),zorder=4)
            ax.set_title(f'{task[0]} choices: {title}',fontsize=10)
            upper=max(r[field] for r in rows)
            ax.set_ylim(0,max(.01,1.15*upper));ax.set_xticks([0,.25,.5,1.]);ax.grid(alpha=.2)
            if ti==1:ax.set_xlabel('Fixed-direction correction amplitude gamma')
            if fi==0:ax.set_ylabel('Error: lower is better')
    axes[0,0].legend(fontsize=8,frameon=False,ncol=2)
    fig.suptitle('Actual full-Wang paired R3: original and smaller connector steps',fontsize=14)
    fig.text(.5,.02,'OwnTRAIN diagnostic; folds overlap. Cross marks fail at least one unchanged choice guard. No held evaluation or final R10.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.95))
    for ext in ('png','svg'):fig.savefig(output/('native_amplitude_choice_trajectory.'+ext),dpi=180)
    plt.close(fig)


def run(output):
    output=Path(output).resolve();cpu,tick=time.process_time(),time.monotonic()
    if output.exists():raise FileExistsError('Preserve every result-sealing attempt')
    post=read(RUN/'behavioral_stage_controller.json')
    if post['status']!='TRAIN_behavioral_review_complete':raise ValueError('Existing finite behavioral continuation must finish first')
    review_path=BASE/'native_step_observers_TRAIN_review_01/TRAIN_verification.json';review=read(review_path)
    ledger=bound(review['observer_ledger']);reg=bound(ledger['registration']);check_sources(reg)
    plan=bound(ledger['plan']);native=bound(plan['candidate_bank']);gpu=bound(plan['current_GPU_ledger'])
    if (native['status']!='verified' or native['native_data_paths']!=10080 or len(native['jobs'])!=6
            or gpu['new_native_bank']!=plan['candidate_bank'] or not gpu['all_prior_charges_retained']
            or len(gpu['additional_deduplicated_terminal_attempts'])!=6):
        raise ValueError('Full native provenance/coverage and all six cost records required')
    prior_path=BASE/'native_residual_observers_TRAIN_review_03/TRAIN_verification.json';prior=read(prior_path)
    old_seal=read(ROOT/'research/NATIVE_RESIDUAL_RANK1_NATIVE_REVIEW_20261103_v29.json')
    if bind(prior_path)!=old_seal['independent_TRAIN_review']:raise ValueError('Closed gamma-one comparison changed')
    rows=trajectory(review,prior);results={};new_calibrations=0
    selections=review['ownTRAIN_selection']
    if len(selections)!=10 or {(r['task'],r['context']) for r in selections}!={(t,c) for t in TASKS for c in CONTEXTS}:
        raise ValueError('Every original source-context selection must be independently locked')
    for attempt in ledger['attempts']:
        saved=bound(attempt['result']);task=attempt['task']
        if attempt['returncode']!=0 or saved['status']!='TRAIN_attempts_terminal':raise ValueError('Incomplete task cannot receive a scientific result')
        arms=[]
        for context in saved['contexts']:
            for arm in ('native-step-g025','native-step-g050'):
                model=context['models'][arm];new_calibrations+=int(model['calibration_performed'])
                arms.append(dict(context=context['name'],arm=arm,status=model['status'],
                    objective=model['v29_objective'],adapter_penalized_J=model['adapter_penalized_J']))
        results[task]=dict(source_contexts=5,amplitude_views=10,
            guards_passed={str(g):sum(r['choice_gate_passed'] and r['native_eligible'] for r in rows if r['task']==task and r['gamma']==g) for g in (.25,.5)},
            new_reporter_attempts=sum(c['models'][a]['calibration_performed'] for c in saved['contexts'] for a in ('native-step-g025','native-step-g050')),
            converged_reporter_views=sum(a['status']=='TRAIN_calibration_locked' for a in arms),
            selected_new_contexts=sum(s['selected_arm']!='reference' for s in selections if s['task']==task),
            reporter_views=arms,selections=[s for s in selections if s['task']==task])
    promoted=sum(r['selected_new_contexts'] for r in results.values())
    invalid_reporting=sum(r['new_reporter_attempts']-r['converged_reporter_views'] for r in results.values())
    output.mkdir();make_figure(rows,output)
    with (output/'choice_trajectory.csv').open('x',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    preflight=BASE/'native_step_observer_reference_preflight_01.json'
    charges=dict(reference_support_preflight=read(preflight)['actual_process_seconds'],
        **{a['task']+'_reporting_worker':bound(a['result'])['actual_process_seconds'] for a in ledger['attempts']},
        independent_reporting_review=review['actual_process_seconds'],sealing_and_plotting=time.process_time()-cpu)
    closure=dict(schema='native_step_behavioral_stage_cost_closure_v29',recorded_at=datetime.now(timezone.utc).isoformat(),
        prior_local_ledger=ledger['prior_local_ledger'],prior_GPU_ledger=plan['current_GPU_ledger'],
        actual_process_charges=charges,actual_measured_process_seconds=sum(charges.values()),
        preflight_receipt=bind(preflight),all_prior_costs_retained=True,
        note='Worker charges include attempted reporters and negative guards. Collector/API/startup/test/I/O CPU is unmeasured, not claimed zero. Prior preparation charged in linked ledger; no double charge.')
    write_json(output/'cost_closure.json',closure)
    value=dict(schema='sealed_native_step_ownTRAIN_behavioral_review_v29',recorded_at=datetime.now(timezone.utc).isoformat(),
        status=('ownTRAIN_candidate_benefit_requires_further_validation' if promoted else
            'no_admitted_benefit_invalid_reporting_preserved' if invalid_reporting else 'scientific_negative_fixed_direction_closed'),
        native_bank=plan['candidate_bank'],independent_TRAIN_review=bind(review_path),prior_gamma1_review=bind(prior_path),
        GPU_costs_and_rehash=plan['current_GPU_ledger'],cost_closure=bind(output/'cost_closure.json'),tasks=results,
        actual_new_native_paths=10080,cached_gamma0_gamma1_rerun_paths=0,new_reporting_attempts=new_calibrations,
        invalid_reporting_attempts=invalid_reporting,fixed_direction_family_closed=not promoted and not invalid_reporting,
        ownTRAIN_choice_trajectory=rows,source=bind(__file__),
        figures=[bind(output/('native_amplitude_choice_trajectory.'+ext)) for ext in ('png','svg')],
        CSV=bind(output/'choice_trajectory.csv'),
        conclusion=('At least one ownTRAIN context selects a new amplitude under the registered guards/penalty. This is not a final single identity or held human fit.' if promoted else
            'No new amplitude is admitted; invalid reporting attempts are preserved and cannot establish a complete scientific comparison.' if invalid_reporting else
            'Neither preregistered smaller amplitude is selected over its matching reference. Close this fixed-direction family without denser amplitude retries; preserve all failed choices/reporters.'),
        interpretation='Overlapping ownTRAIN source contexts are descriptive, not independent neural repetitions. Choice acceptance, observer convergence and penalized selection are separate. No isolated visual-information bottleneck, Wang necessity or final-fit claim follows.',
        held_evaluation_performed=False,full_presented_stimulus_coverage=False,final_R10_confirmation=False,
        Wang_added_value_established=False,human_fit_accepted=False,goal_complete=False,wall_seconds=time.monotonic()-tick)
    write_json(output/'report.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.output)
    print(json.dumps(dict(status=r['status'],new_reporting_attempts=r['new_reporting_attempts'],accepted_tasks=0)))
