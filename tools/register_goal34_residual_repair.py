"""Seal completed measurements and preregister one graph-directed repair block."""
from pathlib import Path
from datetime import datetime,timezone
import json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.score_goal33_native_point import read,bind,bound
from tools.kaggle_parallel_vision import write_json


def run():
    base=ROOT.parent/'work/pooled_human_fit_20261105_v34'
    work=ROOT.parent/'work/kaggle_parallel_vision/goal33-coupling-native-20261105t060000z'
    review=read(base/'adaptive_coupling_actual_review_01.json')
    native=read(work/'verified_native_01/comparison.json')
    feedback=read(base/'adaptive_Ax_feedback_audit_01.json')
    confidence=read(base/'incumbent_strength_fit_TRAIN_review_01.json')
    information=read(base/'strength_contrast_information_gate_01/report.json')
    shared=read(ROOT/'research/GOAL33_SHARED_COUPLING_OBJECTIVE_20261105.json')
    if review['status']!='verified' or native['status']!='verified' or confidence['status']!='verified':
        raise ValueError('Independent reviews must finish before advancing')
    if feedback['exact_actual_metric_values']!=84:raise ValueError('Actual Ax feedback must be complete')
    inventory=[]
    for entry in native['jobs']:
        value=bound(entry['inventory'])
        if not value['backup_complete']:raise ValueError('Every published payload must be safe')
        inventory.append(dict(inventory=entry['inventory'],files=len(value['files'])))
    sealed=ROOT/'research/GOAL34_ADAPTIVE_RESULTS_AND_ALLCLASS_DIAGNOSIS_20261105.json'
    proposal=ROOT/'research/GOAL34_INCUMBENT_PRECISION_INTERACTION_20261105.json'
    if sealed.exists() or proposal.exists():raise FileExistsError('Preserve each scientific registration')
    record=dict(schema='sealed_goal34_allclass_residual_priority',recorded_at=datetime.now(timezone.utc).isoformat(),
        goal=bind(ROOT/'research/HUMAN_FIT_GOAL_20261105_v34.json'),
        actual_native_review=bind(base/'adaptive_coupling_actual_review_01.json'),native_bank=bind(work/'verified_native_01/comparison.json'),
        terminal=bind(work/'terminal_deployment_01.json'),published_inventories=inventory,
        published_files=sum(r['files'] for r in inventory),actual_native_paths=native['native_data_paths'],
        original_costs=bind(work/'account_and_local_costs_after_Ax_batch_01.json'),
        Ax_feedback=bind(base/'adaptive_Ax_feedback_audit_01.json'),
        allclass_input_diagnosis=bind(base/'class_noise_current_localization_01.json'),
        locked_timeout_diagnosis=bind(base/'adaptive_coupling_failure_localization_01.json'),
        activity_information_gate=bind(base/'strength_contrast_information_gate_01/report.json'),
        confidence_TRAIN_review=bind(base/'incumbent_strength_fit_TRAIN_review_01.json'),
        remaining_quota=bind(base/'quota_after_native_wave_01.json'),
        observations=[dict(task=r['task'],trial=r['trial_index'],J=r['J'],status=r['status'],
                           relative_gain=r['relative_J_improvement_vs_fixed_parent'],failed_choice_guards=r['failed_choice_guards']) for r in review['records']],
        K3_unchanged_transfer_family='Closed after two valid waves without choice-feasible gain over the fixed t11 incumbent; no third unchanged ask.',
        K4_current_candidate='t5 qualifies on source0 TRAIN/R1, J .980585 versus1.048922; .06515 relative joint gain. This is not accepted human fit or protected-best promotion.',
        input_finding='High-noise overprecision already occurs before Wang in several classes, particularly K4cup/pear/cow; no evidence of absent visual class information.',
        strength_contrast_gate='Both conditional innerCV gates failed; no activity-dependent contrast GPU model is launched.',
        confidence_finding={n:dict(inner_C_MAE=v['inner_mean_C_MAE'],selected=v['selected']) for n,v in confidence['arms'].items()},
        confidence_limitation='Conditional source0 innerCV on a frozen head; no outerheld/fullpipeline prediction claim. Native choices and DT/RT unchanged.',
        protected_best_changed=False,held_human_outcomes_read=False,human_fit_accepted=False,goal_complete=False)
    write_json(sealed,record)
    k3parent=bound(shared['families']['3class']['parent_measurement'])
    parents={'3class':shared['families']['3class']['parent_measurement'],
             '4class':next(r['result'] for r in review['records'] if r['task']=='4class' and r['trial_index']==5)}
    current=read(ROOT/'dist/kaggle_parallel_vision/goal33-coupling-native-20261105t060000z/jobs_manifest.json')
    # K3: identity transfer retains t11 exactly. K4: freeze the qualified t5 input.
    tasks={}
    for task in ('3class','4class'):
        template=bound(shared['families'][task]['template_manifest'])
        tasks[task]=dict(parent_measurement=parents[task],circuit=template['parent']['circuit'],
            template_manifest=shared['families'][task]['template_manifest'],
            frozen_input_parameters=dict(mix=0.,gain=1.,temporal_tilt=0.) if task=='3class' else next(
                r['parameters'] for r in review['records'] if r['task']==task and r['trial_index']==5),
            accounts=['yasharrs','aahm18766'] if task=='3class' else ['ibrainbytes','barekati77'])
    source=['tools/prepare_incumbent_precision_physics.py','tools/incumbent_precision_sources.py',
        'behavioral/research/incumbent_precision_plan.py','behavioral/research/incumbent_precision_input.py',
        'behavioral/research/incumbent_precision_gpu.py','behavioral/research/incumbent_precision_validation.py',
        'behavioral/research/incumbent_precision_contract.py','tools/collect_incumbent_precision.py']
    registration=dict(schema='goal34_registered_fixed_incumbent_precision_interaction',
        status='registered_before_new_physics_or_GPU',recorded_at=datetime.now(timezone.utc).isoformat(),
        goal=record['goal'],trigger=bind(sealed),tasks=tasks,amplitudes=[1.5,2.5],
        shared_objective=bind(ROOT/'research/GOAL33_SHARED_COUPLING_OBJECTIVE_20261105.json'),
        source_templates=bind(ROOT/'dist/kaggle_parallel_vision/goal33-coupling-native-20261105t060000z/jobs_manifest.json'),
        previous_precision_review=bind(ROOT/'research/NATIVE_IMAGE_RESULT_REVIEW_20261104_v30.json'),
        distinct_question='Interaction of mean-matched native event variance with the CURRENT K3t11 intrinsic point/head and K4newt5 learned class mixing. Previous K3head80dac and K4unmixed center negatives are retained, not overwritten or re-labelled.',
        rationale='OwnTRAIN allclass curves show already overprecise highnoise evidence. Test stochastic input conversion while preserving its mean, rather than another mean-drive reduction that can create timeouts.',
        transformation='Multiply additional sensory AMPA event by a, divide its Poisson rate by a. Mean impulse conductance unchanged; nominal Poisson shot variance scales by a. Recurrent/input saturation can still change neural means, so this is an empirical intervention, not guaranteed softmax sampling.',
        fixed=['SNN/checkpoint/threshold/preprocessing','class-shared connector','30ordered bins/q95/window','all intrinsic parameters','native readout20Hz/50ms/50msdwell/taskgate'],
        protocol='Original source0 ownTRAIN, all420/560 corresponding images scored after actual full540/720R1 noisy runs. Held outcomes remain unread; same original repeat0/seed/slots. No R10/final acceptance from this pilot.',
        original_J_and_five_choice_guards_unchanged=True,
        escalation='No automatic new grid. Only independently verified useful/uncertain choice-feasible cases get paired actual repeat confirmation and matched time/confidence calibration.',
        native_requirements='Exact new physical CPU mixedslot/dense/isolated fixtures and per-device CUDA replay, original image anchor, old parent anchor plus CURRENT effective-input a1 count/raster replay, physical arguments and concurrent isolation.',
        source_sha256={n:bind(ROOT/n)['sha256'] for n in source},
        no_added_Gaussian_noise=True,raw_evidence_unchanged=True,raw_human_upload=False,
        protected_best_changed=False,human_fit_accepted=False,goal_complete=False)
    write_json(proposal,registration)
    runtime=read(ROOT/'research/GOAL_EXECUTION_20261105_v34.json')
    runtime.update(recorded_at=datetime.now(timezone.utc).isoformat(),stage='allclass_residual_repair_registered_exact_physics_preparation',
        next_action='Complete exact-incumbent mean-matched sensory-variance CPU/isolated/dense gates, then prospective paired native pilot on useful ready accounts; no unchanged K3 mixing grid.',
        last_completed_review=bind(sealed),next_repair=bind(proposal),current_pending_requests=None,
        unique_native_controller=dict(pid=4704,session_id=35430,status='terminal_exit0',new_process_active=False),
        all_six_previous_GPU_jobs_terminal=True,actual_Ax_feedback_complete=True)
    runtime['parallel_confidence']=dict(status='terminal_independently_verified_conditional_TRAIN',
        review=record['confidence_TRAIN_review'],choices_DT_RT_unchanged=True,protected_best_changed=False)
    write_json(ROOT/'research/GOAL_EXECUTION_20261105_v34.json',runtime)
    return dict(status='sealed_and_registered',record=bind(sealed),proposal=bind(proposal))


if __name__=='__main__':print(json.dumps(run()))
