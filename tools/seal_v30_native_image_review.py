"""Close the six-job pilot without promoting it to a final human fit."""
from pathlib import Path
from datetime import datetime,timezone
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.nmda_charge_image_api import read,bind
from tools.kaggle_parallel_vision import write_json


def seal():
    base=ROOT.parent/'work/pooled_human_fit_20261104_v30'
    work=ROOT.parent/'work/kaggle_parallel_vision/goal30-native-images-20261104t111745z'
    output=ROOT/'research/NATIVE_IMAGE_RESULT_REVIEW_20261104_v30.json'
    if output.exists():raise FileExistsError('Preserve every scientific result closure')
    controller=read(work/'v30_image_controller.json')
    if controller['status']!='v30_native_banks_verified' or controller['new_native_image_paths']!=3150:
        raise ValueError('Both complete independently verified native banks are required')
    choices_path=base/'native_image_choices_01.json';choices=read(choices_path)
    choice_review_path=base/'native_image_choices_review_01.json';choice_review=read(choice_review_path)
    observer_path=base/'native_image_observers_review_01.json';observers=read(observer_path)
    noimage_path=base/'native_image_noimage_review_01.json';noimage=read(noimage_path)
    costs_path=base/'account_costs_after_native_images_01.json';costs=read(costs_path)
    plots_path=base/'native_image_plots_02/manifest.json';plots=read(plots_path)
    if (choice_review['status']!='verified' or choice_review['producer']!=bind(choices_path)
            or observers['choice_review']!=bind(choice_review_path)
            or noimage['status']!='verified' or noimage['choices']!=bind(choices_path)
            or plots['choices']!=bind(choices_path) or plots['observer_review']!=bind(observer_path)
            or costs['independent_published_rehash']['files']!=4977
            or len(costs['additional_deduplicated_terminal_attempts'])!=6):
        raise ValueError('Exact independent native/choice/report/control/preservation evidence required')
    for spec in plots['files']:
        if bind(spec['path'])!=spec:raise ValueError('Exported scientific figure bytes changed')
    qualified=choices['qualified_precision_cells'];comparisons=[]
    for c in observers['comparisons']:
        if c['status']!='verified':continue
        a,b=c['candidate'],c['reference']
        margins=choices['scopes'][c['task']]['original_human_human_margins']
        names={'choice_jsd':'choice_jsd','accuracy_mae':'accuracy','DT_mean_mae_s':'DT','RT_mean_mae_s':'RT','C_mean_mae':'C'}
        ratios={n:a['raw'][n]/margins[m] for n,m in names.items()}
        comparisons.append(dict(cell=c['cell'],reference_cell=c['reference_cell'],kind=c['kind'],
            candidate=a,reference=b,candidate_minus_reference=c['candidate_minus_reference'],
            original_endpoint_margin_ratios=ratios,separate_endpoint_acceptance={n:v<=1. for n,v in ratios.items()},
            joint_relative_improvement=(b['components']['total']-a['components']['total'])/b['components']['total'],
            global_context_or_final_identity_selection=False))
    precision=read(work/'verified_precision_01/comparison.json');recurrence=read(work/'verified_recurrence_01/comparison.json')
    result=dict(schema='sealed_six_account_actual_native_pilot_review_v30',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='reviewed_K3_partial_choice_gain_K4_failed_guards_recurrence_control_limit',
        execution=bind(ROOT/'research/NATIVE_IMAGE_STAGE_EXECUTION_20261104_v30_r02.json'),
        policy=choices['registration'],native_banks=choices['native_banks'],choices=bind(choices_path),choice_review=bind(choice_review_path),
        matched_observer_review=bind(observer_path),independent_noise_only_control=bind(noimage_path),costs=bind(costs_path),plots=bind(plots_path),
        published_files=4977,published_bytes=costs['independent_published_rehash']['bytes'],new_actual_image_paths=3150,
        cached_ON_actual_paths_reused=1050,qualified_precision_cells=qualified,comparisons=comparisons,
        precision_controls=[dict(task=c['task'],amplitude=c['sensory_event_scale'],eligible=c['readout_eligible'],background_crossings=c['background_crossings']) for c in precision['candidates']],
        recurrence_controls=[dict(task=c['task'],readout_eligible=c['readout_eligible'],background_crossings=c['background_crossings'],
            preferred_control=c['preferred_control']) for c in recurrence['candidates']],
        limitations=[
            'Source0 ownTRAIN pilot only: K3 150images/3000human rows, K4 200images/4000rows; R3, not all5source+5subject folds or a final identityR10.',
            'K3a2.5 passed original choice guards; mean-confidence error increased. Lower joint loss is not full human-fit acceptance.',
            'K4a1.5/a2.5 failed original separate choice guards; no new reporting fit rescues them.',
            'Both OFF35 controls were quiet in background but failed minimal40Hz preferred-response gates. Descriptive image choices do not establish Wang necessity or a fair fully tuned model comparison.',
            'Original label-free multi-gain calibration and the new minimal40Hz operating-point issue must remain distinct; no retrospective eligibility relaxation.',
            'Same-cohort adaptive internal study; different task SNN histories; all prior costs and failures retained.'],
        new_SNN_training=False,new_connector_weights=False,held_human_outcomes_read=False,
        protected_best_changed=False,full_Goal_acceptance=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        visual_QA=dict(checked_representative_native_byclass_and_confusion_exports=True,
            preserved_first_plot_export='native_image_plots_01',correction='Shared colorbar moved outside response tick labels; scientific values unchanged.'),
        next_priority='Register bounded K3a2.5 full original ownTRAIN confirmation with cached450paths plus810new complementary paths; separately audit K4 temporal-transfer and OFF operating-point evidence before one justified new control.')
    write_json(output,result)
    runtime_path=ROOT/'research/GOAL_EXECUTION_20261104_v30.json';runtime=read(runtime_path)
    runtime.update(updated_at=result['recorded_at'],stage='six_native_pilots_preserved_and_reviewed_K3_partial_gain_only',
        current_finite_controllers=[],current_fitting_processes=[],current_wait=None,new_native_paths=3150,
        latest_GPU_cost_ledger=bind(costs_path),latest_native_image_review=bind(output),
        next_actions=[result['next_priority'],'Keep separate task/context/support GP histories; no reuse of pilot scores as full-TRAIN or held scores.',
            'Original five guards, all25200observations, final single-identityR10 and human/no-image/recurrence comparisons remain required.'])
    for job in runtime['current_new_GPU_jobs']:job['latest_exact_status']='COMPLETE'
    write_json(runtime_path,runtime)
    print(json.dumps(dict(status=result['status'],qualified=qualified,published_files=4977,goal_complete=False)))
    return result


if __name__=='__main__':seal()
