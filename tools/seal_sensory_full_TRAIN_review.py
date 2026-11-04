"""Seal complete native coverage and original bias rejection, never acceptance."""
from datetime import datetime,timezone
from tools.synaptic_fulltrain_api import ROOT,BASE,read,bind
from tools.kaggle_parallel_vision import write_json


def seal():
    run=ROOT.parent/'work/kaggle_parallel_vision/goal30-sensory-fulltrain-20261104t124600z'
    out=ROOT/'research/SENSORY_FULL_TRAIN_RESULT_20261104_v30.json'
    if out.exists():raise FileExistsError('Preserve every full-TRAIN result seal')
    bank=read(run/'full_TRAIN_verified_01/comparison.json');controller=read(run/'sensory_fulltrain_controller.json')
    choices=read(BASE/'sensory_fulltrain_choices_01.json');proof=read(BASE/'sensory_fulltrain_choices_review_01.json')
    costs=read(BASE/'account_costs_after_sensory_fulltrain_01.json');no_fit=read(BASE/'sensory_fulltrain_no_fit_decision_01.json')
    noimage=read(BASE/'sensory_fulltrain_noimage_review_01.json');plots=read(BASE/'sensory_fulltrain_plots_02/manifest.json')
    if (bank['status']!='verified' or bank['native_data_paths']!=1260 or bank['new_actual_paths']!=810 or bank['reused_cached_paths']!=450
            or controller['status']!='full_TRAIN_native_bank_verified' or proof['status']!='verified'
            or proof['producer']!=bind(BASE/'sensory_fulltrain_choices_01.json')
            or proof['choice_guards']!={'choice_jsd':True,'accuracy_mae':True,'max_response_bias':False,'tie_fraction':True,'timeout_fraction':True}
            or no_fit['new_DT_RT_confidence_fits']!=0 or no_fit['choice_review']!=bind(BASE/'sensory_fulltrain_choices_review_01.json')
            or costs['independent_published_rehash']['files']!=2165 or len(costs['additional_deduplicated_terminal_attempts'])!=3
            or noimage['status']!='verified' or plots['choice_review']!=no_fit['choice_review']):
        raise ValueError('Exact independent native/choice/control/preservation evidence required')
    for spec in plots['files']:
        if bind(spec['path'])!=spec:raise ValueError('Scientific figure changed')
    write_json(BASE/'sensory_fulltrain_plots_02/visual_QA.json',dict(status='passed',numerical_data_changed=False,
        inspected=['K3_full_TRAIN_by_class.png','K3_full_TRAIN_confusions.png'],checks=['Zero-based0--100percent axes','Threeclasses horizontally aligned','Shared0--100responsecolorbar outside labels','Explicit ownTRAIN/R3/no-new-report limitation'],
        preserved_first_export='sensory_fulltrain_plots_01',first_layout_issue='Single-column export had excessive whitespace from long legend; corrected without changing any data.'))
    candidate,reference=proof['all_cells']['candidate'],proof['all_cells']['reference']
    value=dict(schema='sealed_locked_sensory_full_original_ownTRAIN_confirmation_v30',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='choice_errors_lower_class_bias_guard_failed_no_promotion',
        execution=bind(ROOT/'research/SENSORY_FULL_TRAIN_EXECUTION_20261104_v30.json'),native_bank=bind(run/'full_TRAIN_verified_01/comparison.json'),
        independent_choice_review=bind(BASE/'sensory_fulltrain_choices_review_01.json'),choices=bind(BASE/'sensory_fulltrain_choices_01.json'),
        no_new_observer_decision=bind(BASE/'sensory_fulltrain_no_fit_decision_01.json'),no_image_control=bind(BASE/'sensory_fulltrain_noimage_review_01.json'),
        account_costs=bind(BASE/'account_costs_after_sensory_fulltrain_01.json'),plots=bind(BASE/'sensory_fulltrain_plots_02/manifest.json'),
        plot_visual_QA=bind(BASE/'sensory_fulltrain_plots_02/visual_QA.json'),
        task='3class',context='source_0',human_rows=8400,people=20,noisy_images=420,sources=84,actual_native_repeats=3,
        new_actual_paths=810,reused_cached_paths=450,confirmed_candidate_paths=1260,published_files=2165,
        published_bytes=costs['independent_published_rehash']['bytes'],reference=reference,candidate=candidate,
        choice_guards=proof['choice_guards'],relative_JSD_improvement=1-candidate['choice_jsd']/reference['choice_jsd'],
        relative_accuracy_pattern_improvement=1-candidate['accuracy_mae']/reference['accuracy_mae'],
        no_new_DT_RT_confidence_fits=True,no_new_joint_score=True,conditional_strength_confidence_control_not_started=True,
        interpretation='The initial choice benefit survives the larger original420-image support, but horse response over-bias increases4.1746->4.5714pp. Keep original rejection; no observer rescue, best promotion, unchanged retry or finalR10 claim.',
        scope='Same-cohort adaptive source0TRAIN confirmation, not originalheld outcomes or whole5source+5subject validation. Different support from150-image pilot: never treat the twoJ values as comparable optimization rounds.',
        protected_best=bind(ROOT/'research/CURRENT_BEST_FIT_DISPLAY_20261103.json'),protected_best_changed=False,
        latest_confidence_information=bind(ROOT/'research/CAUSAL_INPUT_CONFIDENCE_REVIEW_20261104_v30.json'),
        next_action='Audit the exact-head remaining class-bias bottleneck before ONE small native-scored connector/competition correction; first reuse closed controls. No broader unchanged sensory-amplitude orNMDA grid, SNN retraining, M2reporter rescue or held tuning.',
        human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(out,value)
    phase=ROOT/'research/GOAL_EXECUTION_20261104_v30.json';state=read(phase)
    state.update(updated_at=value['recorded_at'],stage='full_K3_confirmation_reviewed_choice_gain_bias_failure_preserved',current_finite_controllers=[],current_fitting_processes=[],
        current_wait=None,latest_full_TRAIN_confirmation=bind(out),latest_GPU_cost_ledger=value['account_costs'],new_native_paths=3960,
        next_actions=[value['next_action'],'K3causal-inputstrength diagnostic qualifies for a future matched confidence model only on an independently choice-qualified identity. K4information screen negative; do not add that coefficient there.',
            'All25200observations,originalfolds/margins,faircontrolcomparisons and actual finalidentityR10 remain outstanding.'])
    for job in state['current_new_GPU_jobs']:job['latest_exact_status']='COMPLETE'
    write_json(phase,state)
    now=value['recorded_at']
    for name in ('research/EXPERIMENT_LOG.txt','research/CODE_CHANGELOG.txt'):
        with (ROOT/name).open('ab') as f:f.write(('\n'+now+' | Goal30 K3locked sensorya2.5 fullsource0TRAIN CLOSED:3privateexactv1 COMPLETE,2165publishedfiles+frozencheckpoint preserved/rehashed;810new+450cached=1260actualR3paths/420images/84sources/8400humanrows. Independent original5guard review: JSD.02644112->.02408086,accuracyMAE.11686508->.10559524,omissions8->5/1260,horsemaxbias.04174603->.04571429 FAIL. No newDT/RT/Cfit,jointscore,M2rescue,heldscore,bestpromotion or finalR10. Original matched no-image control independently replayed; all priorGPU/localcosts kept. Six newfull-TRAIN PNG/PDF/SVG exports visuallyverified, firstlayout preserved; controllerterminal, oldrecurringschedulerPAUSED. Goalactive/unachieved; nextsinglefailure-directed bias/connector/competition study requires exact-head prioraudit, not unchangednoise/NMDAretries.\n').encode('utf-8'))
    return value


if __name__=='__main__':
    import json
    r=seal();print(json.dumps(dict(status=r['status'],files=r['published_files'],goal_complete=False)))
