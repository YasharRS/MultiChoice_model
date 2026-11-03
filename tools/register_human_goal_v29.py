"""Register the requested revised definition without resuming paused research."""
from pathlib import Path
from datetime import datetime, timezone
import copy, json, shutil, sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import write_json
from tools.vision_artifacts import sha256_file

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def bind(path): return dict(path=str(Path(path).resolve()), sha256=sha256_file(path))

def register():
    research=ROOT/'research'; target=research/'HUMAN_FIT_GOAL_20261103_v29.json'
    base=ROOT.parent/'work/pooled_human_fit_20261103_v29'
    if target.exists() or base.exists(): raise FileExistsError('Never overwrite a registered definition/snapshot')
    parent=research/'HUMAN_FIT_GOAL_20261103_v28.json'; old=read(parent)
    if old['status'] != 'paused' or not old['user_requested_pause']:
        raise ValueError('Definition-only update expects the explicit current pause')
    now=datetime.now(timezone.utc).isoformat(); snapshot=base/'before_revision29'; snapshot.mkdir(parents=True)
    names=['HUMAN_FIT_GOAL_20261101.json','HUMAN_FIT_GOAL_20261103_v28.json',
           'HUMAN_FIT_GOAL_FINAL_FA.txt','WANG_BO_EXECUTION_20261103_v28.json',
           'GOAL_EXECUTION_20261101.json','HUMAN_BRIDGE_EXECUTION_20261102.json','DRIVE_TIME_BRIDGE_EXECUTION_20261102.json']
    for name in names: shutil.copyfile(research/name,snapshot/name)
    bestpath=research/'CURRENT_BEST_FIT_DISPLAY_20261103.json'; best=read(bestpath)
    manifest=best['manifest']
    if sha256_file(manifest['path']) != manifest['sha256']:
        raise ValueError('Reviewed incumbent display provenance changed')
    incumbent=base/'incumbent_registry_01.json'
    write_json(incumbent,dict(schema='protected_reviewed_incumbent_registry_v29',
        recorded_at=now, source_review=bind(bestpath), source_display_manifest=manifest,
        selected=copy.deepcopy(best['selected']),
        interpretation='Retrospective reviewed display baselines, not accepted final models or future held-out selection rules.',
        task_identity_notes={'3class':'Fold-specific human-supervised connector pipeline with reference fallback; not one final full-R10 identity.',
                             '4class':'Frozen visual-TRAIN connector with current-reference actual R10; human choice acceptance still fails.'},
        replacement_rule='Independent validity and ownTRAIN nested selection first; registered held evaluation after locking. Do not replace incumbents by the lowest repeatedly inspected held loss.',
        preserve_unique_payloads=True, new_fits=0, new_neural_paths=0, human_fit_accepted=False))
    evidence=research/'WANG_ADDED_VALUE_DESIGN_20261103_v29.json'
    write_json(evidence,dict(schema='mandatory_Wang_incremental_value_design_v29',
        status='registered_not_executed', recorded_at=now,
        question='What predictive and mechanistic contribution does Wang make beyond the identical sensory evidence and empirical reporting map?',
        four_factorial_arms=['reference_connector/reference_Wang','reference_connector/optimized_Wang',
                             'updated_connector/reference_Wang','updated_connector/optimized_Wang'],
        additional_controls=['reference_connector/fairly_fitted_simple_temporal_accumulator',
                             'updated_connector/fairly_fitted_simple_temporal_accumulator'],
        first_diagnostics=['unfitted_width_weighted_evidence_winner','unfitted_evidence_fraction_decoder'],
        diagnostics_not_sufficient_for_full_claim=True,
        fairness=['same_original_ownTRAIN/inner/outer_groups','same_stimuli_and_endpoint_masks',
                  'matched_observer_family_and_calibration_freedom','fair_native_and_simpler_model_tuning',
                  'reported_complexity_and_search_cost','fixed_original_human_human_margins'],
        endpoints=['response_distributions','accuracy_by_class_noise','arithmetic_mean_DT','arithmetic_mean_RT','arithmetic_mean_confidence'],
        metric='Paired difference in each endpoint error between matched models, with subject/source and actual neural-stream uncertainty distinguished; no hiding choices behind calibrated means.',
        confidence='Compare evidence-only and neural-dynamics predictors under matched reporter freedom; histogram matching alone is insufficient.',
        recurrence_claim_requires='Separately validated recurrence-disabled or simplified-component model, with unchanged other inputs/numerics. A nonzero lower selective-recurrence coefficient is not a deletion.',
        interpretation='Predictive fit and incremental Wang support are distinct endpoints. No demonstrated advantage over tuned simpler controls means no claim of recurrent necessity.',
        paused_draft_sources={n:dict(**bind(ROOT/n),status='unexecuted_unvalidated_draft_not_an_audit_result')
                              for n in ('behavioral/research/wang_added_value.py','tools/audit_wang_added_value.py')},
        new_audit_run=False, new_fits=0, new_GPU_jobs=0, Wang_added_value_established=False))
    value=copy.deepcopy(old)
    value.update(schema='scientific_joint_bridge_Wang_human_fit_goal_v29',version=29,revision=29,
        recorded_at=now,updated_at=now,status='paused',user_requested_pause=True,
        automatic_next_step_allowed=False,request_scope='Define/register revised Goal only; do not resume simulations/fitting.',
        prior_goal_snapshot=bind(snapshot/parent.name),readable_definition=bind(research/'HUMAN_FIT_GOAL_20261103_v29_FA.txt'),
        current_stage=1,total_stages=5,
        stages=['protect_incumbents_and_register_joint_fit_plus_Wang_added_value',
                'fixed_connector_native_Wang_BO_with_parallel_simpler_controls',
                'conditional_regularized_connector_Wang_alternation_and_independent_comparison',
                'single_identity_full_R10_parameter_model_recovery_and_robustness',
                'same20_group_refit_reproducible_verified_delivery'],
        joint_algorithm=bind(research/'JOINT_BRIDGE_WANG_ALGORITHM_20261103_v28.json'),
        mandatory_Wang_added_value=bind(evidence), protected_incumbents=bind(incumbent),
        priority_queue=[dict(rank=0,work='Protect reviewed incumbents and freeze same-objective comparison contract',status='definition_registered'),
                        dict(rank=1,work='Native Wang BO with fixed visual-TRAIN connector',status='pending_resume'),
                        dict(rank=2,work='Matched no-Wang/recurrence/reporting ablations alongside native fitting',status='pending_resume_parallel'),
                        dict(rank=3,work='Restricted regularized connector updates and alternating joint fitting if TRAIN-supported',status='conditional'),
                        dict(rank=4,work='Evidence-directed visual/circuit/temporal repairs, no unchanged negative reruns',status='conditional'),
                        dict(rank=5,work='Single identity/task actual fullR10, recovery, same20 refit and verified delivery',status='pending')],
        incumbent_lane=dict(parallel_to_candidate_lane=True,source_review=bind(bestpath),
            accepted_human_fit=False,never_discard_best_verified_payloads=True,
            promotion='Independent source/numerical validity and nested ownTRAIN selection; locked held confirmation, no retrospective repeated-held winner selection.',
            endpoint_nonregression='Preregister noninferiority/margins within TRAIN; original separate acceptance remains.'),
        publication_quality=dict(user_intent='A fitted model and defensible reproducible scientific evidence suitable for consideration in a good journal.',
            manuscript_preparation=False,journal_acceptance_guaranteed=False,
            required=['held_internal_prediction','component_ablation','matched_fair_controls',
                      'parameter_model_recovery','human_neural_uncertainty','biological_supervision_scope_disclosure',
                      'same_cohort_adaptive_limitations','complete_source_result_cost_provenance']),
        new_Wang_added_value_established=False,acceptance_requires_full_Wang_added_value_review=True,
        next_action='On explicit resume: validate/register the draft same-input TRAIN audit without fitting; prepare prospective native Wang initial points and matched simpler-model scoring; then dispatch independently qualified points across the six accounts.',
        new_remote_submissions=0,new_human_fits=0,human_fit_accepted=False,final_R10_confirmation=False,goal_complete=False,
        recurring_scheduler_status='PAUSED',pause_reason='The user requested a revised definition while the Goal is paused. No resume instruction received.')
    value['objective']['joint_with_adapter_penalty']='BaseJ+preregistered complexity penalty only while the adapter block is active; never mix penalized and unpenalized GP histories.'
    write_json(target,value)
    runtime=research/'GOAL_EXECUTION_20261103_v29.json'
    execution=dict(schema='joint_bridge_native_Wang_execution_v29',revision=29,status='paused',
        goal=bind(target),updated_at=now,user_requested_pause=True,automatic_next_step_allowed=False,
        current_stage=1,total_stages=5,active_jobs=[],active_fitting_processes=[],
        protected_incumbents=bind(incumbent),mandatory_Wang_added_value=bind(evidence),
        current_app_Goal_status='paused',current_app_Goal_objective_revision=28,
        app_tool_can_edit_objective_or_resume=False,project_definition_revision=29,
        next_action=value['next_action'],human_fit_accepted=False,Wang_added_value_established=False,
        goal_complete=False,recurring_scheduler_status='PAUSED',new_remote_submissions=0)
    write_json(runtime,execution)
    proxy=read(research/'HUMAN_FIT_GOAL_20261101.json')
    proxy.update(version=29,revision=29,status='paused',user_requested_pause=True,automatic_next_step_allowed=False,
        updated_at=now,authoritative_revision29=bind(target),current_execution=bind(runtime),
        readable_definition_sha256=value['readable_definition']['sha256'],current_stage=1,
        next_action=value['next_action'],current_next_action=value['next_action'],
        mandatory_Wang_added_value=bind(evidence),protected_incumbents=bind(incumbent),goal_complete=False)
    write_json(research/'HUMAN_FIT_GOAL_20261101.json',proxy)
    shutil.copyfile(research/'HUMAN_FIT_GOAL_20261103_v29_FA.txt',research/'HUMAN_FIT_GOAL_FINAL_FA.txt')
    for name in ('GOAL_EXECUTION_20261101.json','HUMAN_BRIDGE_EXECUTION_20261102.json','DRIVE_TIME_BRIDGE_EXECUTION_20261102.json'):
        p=research/name;d=read(p);d.update(status='paused',revision=29,goal_revision=29,current_stage=1,
            current_goal=bind(target),current_execution=bind(runtime),updated_at=now,
            user_requested_pause=True,automatic_next_step_allowed=False,active_jobs=[],active_fitting_processes=[],
            next_action=value['next_action'],current_next_action=value['next_action'],
            definition_update_only=True,new_remote_submissions=0,goal_complete=False)
        write_json(p,d)
    receipt=dict(status='registered_definition_paused',goal=bind(target),runtime=bind(runtime),
        snapshots={n:bind(snapshot/n) for n in names},incumbent_registry=bind(incumbent),
        added_value_design=bind(evidence),registered_at=now,
        app_Goal_status_unchanged='paused',app_Goal_objective_not_replaced=True,
        no_numerical_fit=True,no_native_audit_run=True,no_remote_submission=True)
    write_json(base/'registration_01.json',receipt)
    return receipt

if __name__=='__main__':
    r=register();print(json.dumps({k:r[k] for k in ('status','goal','no_numerical_fit','no_native_audit_run','no_remote_submission')}))
