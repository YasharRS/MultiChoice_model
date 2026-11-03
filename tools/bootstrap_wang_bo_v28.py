"""Create the user-authorized revision28 authority; no remote submissions."""
from pathlib import Path
from datetime import datetime,timezone
import copy,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json
from tools.vision_artifacts import sha256_file

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha256_file(p))

def bootstrap():
    target=ROOT/'research/HUMAN_FIT_GOAL_20261103_v28.json'
    if target.exists():raise FileExistsError('Preserve registered Goal; never bootstrap twice')
    now=datetime.now(timezone.utc);base=ROOT.parent/'work/pooled_human_fit_20261103_v28';base.mkdir(exist_ok=False)
    backup=base/'before_revision28';backup.mkdir()
    names=['HUMAN_FIT_GOAL_20261101.json','HUMAN_FIT_GOAL_FINAL_FA.txt','HUMAN_FIT_PRIORITY_QUEUE_20261102_v27.json',
        'GOAL_EXECUTION_20261101.json','HUMAN_BRIDGE_EXECUTION_20261102.json','DRIVE_TIME_BRIDGE_EXECUTION_20261102.json','NATIVE_COVERAGE_EXECUTION_20261103.json']
    for name in names:shutil.copyfile(ROOT/'research'/name,backup/name)
    old=read(backup/'HUMAN_FIT_GOAL_20261101.json');assert old['status']=='paused'
    source=ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/verified_01/comparison.json'
    bank=read(source);assert bank['status']=='verified'
    tasks={}
    for j in bank['jobs']:
        task=j['task'];cap=source.parents[1]/(task+'_portable/evidence_inputs');m=read(cap/'manifest.json')
        assert m['human_data_included'] is False and m['identity']==j['snn_case_identity']
        tasks[task]=dict(identity=j['snn_case_identity'],visual_connector=m['cases']['causal-kernel'],capsule_manifest=bind(cap/'manifest.json'),
            reference_candidate=j['locked_candidate'],readout=j['decision_readout'],clean_images=36*int(task[0]),noisy_images=180*int(task[0]))
    allocation=[dict(account=a,profile=p,task=t,shard_index=s,shard_count=3) for t,rows in (
        ('3class',[('yasharrs','yasharrs'),('yshahir','yshahir'),('aahm18766','aahm18766')]),
        ('4class',[('yasharrshahir','personal'),('ibrainbytes','ibrainbytes'),('barekati77','barekati77')])) for s,(a,p) in enumerate(rows)]
    value=dict(schema='scientific_native_Wang_human_fit_goal_v28',version=28,revision=28,status='active',recorded_at=now.isoformat(),
        prior_goal_snapshot=bind(backup/'HUMAN_FIT_GOAL_20261101.json'),readable_definition=bind(ROOT/'research/HUMAN_FIT_GOAL_20261103_v28_FA.txt'),
        current_stage=1,total_stages=5,stages=['registered_model_and_fitting_contract','initial_native_points_and_context_specific_Bayesian_search',
            'independent_TRAIN_selection_and_held_behavioral_comparison','single_identity_full_R10_and_recovery','all20_group_refit_and_verified_delivery'],
        tasks=tasks,original_protocol=bind(ROOT.parent/'work/pooled_human_fit_20261101/protocol_01.json'),
        original_observations=25200,subjects_per_task=20,primary_input_training='visual_TRAIN_only_frozen_causal_regional_RFF',
        previous_human_bridge_is_independent_comparator=True,
        initial_parameter_order=['log2_gain_multiplier','contrast','w_plus','inhibition_scale'],
        initial_bounds=[[-2.,1.],[.0625,1.],[1.4,1.9],[.75,1.25]],
        initial_points=dict(method='scrambled_Sobol',seed=0,count=8,neural_repeats=3,visual_sources_per_class=12),
        expansion_order=[['tau_nmda_ms','excitatory_tau_ms'],['background_scale','selective_recurrence_scale'],['evidence_duration_or_cached_readout_only_if_residual_supports']],
        expansion_rule='Additional scientifically motivated parameters allowed only when validation benefit and identifiability support them; do not free every dimension at once.',
        objective=dict(choice='mean(JSD/original_TRAIN_margin,accuracyMAE/original_TRAIN_margin)',
            time='mean(arithmeticDT_MAE/original_TRAIN_margin,arithmeticRT_MAE/original_TRAIN_margin)',
            confidence='arithmeticConfidence_MAE/original_TRAIN_margin',joint='(choice+time+confidence)/3',
            weights_frozen_before_new_outcomes=True,old_joint_scores_not_comparable=True,acceptance_of_all_five_endpoints_unchanged=True),
        validation=dict(outer_source_folds=5,outer_subject_folds=5,all_noises_of_source_grouped=True,
            ownTRAIN_history_per_context=True,cross_context_human_loss_pooling_for_proposals=False,
            candidate_selection_inside_ownTRAIN=True,original_200_human_human_bootstraps_retained=True,
            conditional_adaptive_internal_validation=True,independent_new_population_test=False),
        allocation=allocation,compute=dict(max_local_fit_processes=2,threads_per_process=1,software_total_cap_seconds=None,
            Kaggle_actual_quota_required=True,watchdogs_and_save_reserve_required=True,all_prior_costs_retained=True),
        prior_GPU_costs=bind(ROOT.parent/'work/pooled_human_fit_20261101/account_costs_after_native_precision_01.json'),
        prior_local_ledger=bind(ROOT.parent/'work/pooled_human_fit_20261101/K4_evidence_native_diagnosis_01.json'),
        closed_approach_register=bind(ROOT/'research/GOAL_APPROACH_COVERAGE_20261102_v27.json'),
        prior_fixed13725path_plan_preserved_not_submitted=True,
        prior_goal_not_marked_complete=True,user_asked_new_goal_and_start_six_parallel_accounts=True,
        automatic_cause_verified_technical_retry=True,raw_human_uploaded=False,recurring_scheduler_status='PAUSED',
        bibliography=[dict(title='Random Features for Large-Scale Kernel Machines',url='https://proceedings.neurips.cc/paper_files/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html',
            scope='Kernel feature approximation; our cumulative zero-anchor/evidence-rate link is explicitly our modeling hypothesis.'),
            dict(title='Practical Bayesian Optimization of Machine Learning Algorithms',url='https://proceedings.neurips.cc/paper/2012/hash/05311655a15b75fab86956663e1819cd-Abstract.html'),
            dict(title='Ten simple rules for computational modeling of behavioral data',url='https://elifesciences.org/articles/49547')],
        next_action='Prepare/test immutable full-Wang initial-point plans and collector; fresh six-profile quota/source/storage checks; submit each exactv1 once, then preserve and independently score ownTRAIN before GP proposals.',
        human_fit_accepted=False,final_R10_confirmation=False,goal_complete=False)
    write_json(target,value)
    proxy=copy.deepcopy(old);proxy.update(version=28,revision=28,status='active',updated_at=now.isoformat(),current_stage=1,
        authoritative_revision28=bind(target),readable_definition_sha256=sha256_file(ROOT/'research/HUMAN_FIT_GOAL_20261103_v28_FA.txt'),
        next_action=value['next_action'],current_next_action=value['next_action'],user_pause_superseded_by_new_goal=True,
        automatic_next_step_allowed=True,current_execution=bind(target),recurring_scheduler_status='PAUSED')
    for key in ['user_requested_pause','finite_stage_controller']:proxy.pop(key,None)
    write_json(ROOT/'research/HUMAN_FIT_GOAL_20261101.json',proxy)
    (ROOT/'research/HUMAN_FIT_GOAL_FINAL_FA.txt').write_text((ROOT/'research/HUMAN_FIT_GOAL_20261103_v28_FA.txt').read_text(encoding='utf-8'),encoding='utf-8')
    runtime=dict(schema='native_Wang_BO_execution_v28',status='preparing_initial_points',revision=28,goal=bind(target),
        updated_at=now.isoformat(),active_jobs=[],active_fitting_processes=[],current_stage=1,total_stages=5,
        recurring_scheduler_status='PAUSED',next_action=value['next_action'],human_fit_accepted=False,goal_complete=False)
    write_json(ROOT/'research/WANG_BO_EXECUTION_20261103_v28.json',runtime)
    for name in ['GOAL_EXECUTION_20261101.json','HUMAN_BRIDGE_EXECUTION_20261102.json','DRIVE_TIME_BRIDGE_EXECUTION_20261102.json']:
        prior=read(ROOT/'research'/name);prior.update(status='active_revision28_initial_native_preparation',revision=28,goal_revision=28,
            updated_at=now.isoformat(),current_execution=bind(ROOT/'research/WANG_BO_EXECUTION_20261103_v28.json'),next_action=value['next_action'],
            current_goal=bind(target),current_stage=1,
            current_next_action=value['next_action'],user_pause_superseded_by_new_goal=True,automatic_next_step_allowed=True,
            active_jobs=[],active_finalization_controller=None,active_fitting_processes=[],recurring_scheduler_status='PAUSED')
        prior.pop('user_requested_pause',None);write_json(ROOT/'research'/name,prior)
    write_json(base/'bootstrap.json',dict(status='registered',goal=bind(target),runtime=bind(ROOT/'research/WANG_BO_EXECUTION_20261103_v28.json'),
        parent_snapshots={n:bind(backup/n) for n in names},created_at=now.isoformat(),new_remote_jobs=0))
    return value

if __name__=='__main__':
    r=bootstrap();print(dict(status=r['status'],version=r['version'],accounts=len(r['allocation']),new_jobs=0))
