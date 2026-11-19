"""Seal the closed W0 control and independently checked prospective K3 weights."""
import hashlib,json,re
from pathlib import Path
from datetime import datetime,timezone
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=B/'work/K3_CowHorse_feature_01'
W=B/'work/W0_sensory_variance_fix_01'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
A=R/'research/reviews/var_dir_20261119_01'
H=R/'research/reproducibility_helpers/var_dir_20261119_01'
def pin(path):
    path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def read(path):return json.loads(Path(path).read_bytes())
def save(path,value,exclusive=True):
    with Path(path).open('x' if exclusive else 'w',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')

def main():
    assert not A.exists() and not H.exists(),'Reconcile prior archive attempts'
    now=datetime.now(timezone.utc).isoformat();A.mkdir(parents=True);H.mkdir(parents=True);copies=[]
    def preserve(path,helper=False):
        path=Path(path).resolve();raw=path.read_bytes();receipt=pin(path)
        assert not re.search(rb'KGAT_[A-Za-z0-9]{16,}',raw),'Credential-shaped bytes; archive stopped'
        dest=(H if helper else A)/(f'{len(copies):03}_{receipt["sha256"][:8]}_'+path.stem[:40]+path.suffix)
        assert len(str(dest))<245
        dest.write_bytes(raw);assert dest.read_bytes()==raw
        copies.append(dict(original=receipt,preserved=pin(dest)));return pin(dest)
    authority=['FILTERED_NATIVE_CONTINUATION_20261118.json','FILTERED_NATIVE_WANG_EXECUTION_20261118.json',
        'FILTERED_NATIVE_PORTAL_FEEDBACK_20261119.json','W0_SENSORY_VARIANCE_RETRY_EXECUTION_20261119.json',
        'CURRENT_NATIVE_R1_R3_ROUTING_20261119.json']
    for name in authority:preserve(R/'research'/name)
    wpath=O/'W0_sensory_variance_fixed_independent_native_review_02/report.json';wr=read(wpath)
    wbank=read(wr['verified_bank']['path']);inventory=read(wbank['inventory']['path'])
    assert wr['status']=='passed' and wr['files_rehashed']==442 and wr['DATA_paths']==1440 and not wr['accepted']
    assert inventory['backup_complete'] and inventory['session_status']=='COMPLETE' and not inventory['errors']
    wlocal=read(O/'W0_variance_change_localization_01/report.json')
    kpath=O/'K3_CowHorse_shared_direction_independent_review_01/report.json';kr=read(kpath)
    fit=read(kr['fit_report']['path']);export=read(O/'K3_CowHorse_pair_input_export_01/export_manifest.json')
    assert kr['status']=='passed' and kr['normal_equations_replayed']==6 and not kr['native_improvement_verified']
    assert fit['grouped_proxy_qualified'] and fit['new_fits']==6 and fit['candidate']['head']==kr['candidate_head']
    costs=dict(schema='measured_W0_variance_and_K3_direction_stage_costs_v1',recorded_at=now,
        W0_current_native_ledger=wr['cost_ledger'],W0_native_device_seconds=wr['native_device_seconds'],
        W0_failed_GPU_attempt_ledger=pin(O/'W0_sensory_variance_failure_01/cost_ledger.json'),
        W0_independent_review_CPU_seconds=wr['process_CPU_seconds'],
        W0_failed_review_metadata_failure=pin(W/'independent_review_metadata_failure_01.json'),
        W0_failed_review_CPU_seconds=None,W0_unknown_failed_review_CPU_not_claimed_zero=True,
        W0_localization_CPU_seconds=wlocal['process_CPU_seconds'],
        W0_plot_CPU_seconds=read(O/'W0_variance_R1_figures_01/report.json')['process_CPU_seconds'],
        K3_prior_costs=fit['all_prior_costs'],K3_new_Ridge_systems=6,K3_fit_CPU_seconds=fit['process_CPU_seconds'],
        K3_independent_review_CPU_seconds=kr['process_CPU_seconds'],
        K3_export_CPU_seconds=read(O/'K3_CowHorse_pair_input_export_01/report.json')['process_CPU_seconds'],
        historical_costs_kept_without_reset=True,overlapping_ledger_ancestry_not_double_summed=True,
        new_GPU_runs_for_local_fit_or_review_repair=0,billed_wall_seconds_not_identified=True,accepted=False)
    costpath=A/'measured_costs.json';save(costpath,costs)
    wresult=dict(schema='W0_sensory_variance_native_result_v1',recorded_at=now,
        ref='yasharkhiabanian/w0-sensory-varfix-fe47294e7cb8',version=1,
        status='COMPLETE_independently_reviewed_negative',independent_review=pin(wpath),
        localization=pin(O/'W0_variance_change_localization_01/report.json'),
        figures=pin(O/'W0_variance_R1_figures_01/report.json'),
        confirmation_route=pin(B/'work/current_R1_routing_01/W0_route_01.json'),
        reference=wr['independent_scores']['reference'],candidate=wr['independent_scores']['candidate'],
        J_reduction_percent=wr['J_reduction_percent'],five_guard_deltas=wr['five_guard_deltas'],
        all_files_preserved=442,preserved_bytes=wr['inventory_bytes'],images_per_arm=720,DATA_paths=1440,
        actual_repeats=[0],reference_array_comparisons=468,
        changed_outcomes=wlocal['changed_outcomes'],human_image_agreement=wlocal['human_image_agreement'],
        latency_shift=wlocal['unique_in_both_latency_shift'],signed_class_response_bias=wlocal['signed_class_response_bias'],
        native_device_seconds=wr['native_device_seconds'],cost_ledger=wr['cost_ledger'],stage_costs=pin(costpath),
        reviewer_metadata_repair_only=pin(W/'independent_review_metadata_failure_01.json'),
        unchanged_acceptance_and_reviewer_source=True,poor_fit_is_not_technical_failure=True,
        R3_promotion=False,accepted=False,final_identity_locked=False,goal_achieved=False)
    wpublic=R/'research/W0_SENSORY_VARIANCE_NATIVE_RESULT_20261119.json';save(wpublic,wresult)
    kresult=dict(schema='reviewed_K3_feature_dependent_CowHorse_direction_v1',recorded_at=now,
        status='CPU_weights_verified_native_packet_preparation_required',
        prospective_proposal=pin(R/'research/K3_COW_HORSE_FEATURE_DIRECTION_PROPOSAL_20261119.json'),
        independent_fit_review=pin(kpath),producer_report=kr['fit_report'],
        native_pair_input_export=pin(O/'K3_CowHorse_pair_input_export_01/export_manifest.json'),
        fixed_class_contrast=[-1,0,1],shared_head=kr['candidate_head'],evidence=kr['candidate_evidence'],
        conditional_grouped_MSE_gain_vs_intercept=kr['relative_MSE_gain_vs_intercept'],
        MSE_is_not_native_behavioral_cost=True,normal_equations_replayed=6,actual_new_native_paths=0,
        new_fits=6,stage_costs=pin(costpath),
        next='Implement a new explicitly two-head native request/capsule, paired all540 at tau24 and globalDATAgain1; independent source/input/CPU-CUDA/quota/storage preflight before one submission.',
        SNN_RFF_and_clean_scale_fixed=True,no_per_image_weights=True,base_head_still_unqualified=True,
        old_source_and_parameter_measurements_not_relabelled=True,accepted=False,final_identity_locked=False)
    kpublic=R/'research/K3_COW_HORSE_FEATURE_DIRECTION_REVIEW_20261119.json';save(kpublic,kresult)
    study=dict(schema='prospective_K3_CowHorse_two_head_full_native_study_v1',registered_at=now,
        scope='Same DT3+C1 full-cohort descriptive fit; raw Wang choices and fixed additive DT clock.',
        candidate_registration=pin(kpublic),input_manifest=kresult['native_pair_input_export'],
        role_input_identities=export['identity']['roles'],
        parameters_by_role={role:export['identity']['intrinsic_parameters'] for role in ('reference','candidate')},
        class_log_gains=[0.,.05,-.05],global_DATA_multiplier=1.,repeat_ids=[0],masterseed=2026110201,
        images_per_role=540,DATA_paths=1080,DATA_batches=54,nominal_controls=4,
        full_neurons_per_circuit=3000,independent_circuits_per_device=20,required_distinct_T4_devices=2,
        primary_cost='max(accuracyMAE/.08143798657944765,meanDTMAE_s/.156621185006139)',
        fixed_DT_slope=1.,fixed_DT_offset_s=.59814051609296,
        before_submission=['New truthful model/physical identities must distinguish the two head/evidence hashes while preserving the old half-head as canonical base only.',
            'Keep original full/masked raster anchors and nominal controls unchanged; retain six tau24 CPU/CUDA cases, isolation and real two-device overlap checks.',
            'Independently replay all540x30x3 intended DATA values and actual dose-adjusted Hz, zero/causality/staticq95/class-scaling once.',
            'Require all351 archived reference physical-array comparisons, full version1 output backup, independent raw/scalar review and allfive separate guards.',
            'Fresh exact account quota/occupancy, source/privacy/CPU-CUDA and disk forecast; never duplicate active or ambiguous jobs or upload human rows/residuals/counts.'],
        confirmation='Only actual useful/ambiguous R1 may proceed to preregistered real pairedR3, then one locked all-imageR10 identity, zeroDATA and post-lockC1 confidence.',
        new_native_submissions=0,accepted=False)
    save(P/'native_study_01.json',study)
    wexec=R/'research/W0_SENSORY_VARIANCE_RETRY_EXECUTION_20261119.json';doc=read(wexec)
    doc.update(status='COMPLETE_independently_reviewed_negative',result=pin(wpublic),
        all_controllers_terminal=True,all_files_preserved=442,recorded_result_at=now,accepted=False)
    save(wexec,doc,False)
    routing=R/'research/CURRENT_NATIVE_R1_R3_ROUTING_20261119.json';doc=read(routing)
    doc.update(metadata_recovery_registration=pin(B/'work/current_R1_routing_01/routing_registration_03.json'),
        W0_review_metadata_failure=pin(W/'independent_review_metadata_failure_01.json'),
        current_W0_route=pin(B/'work/current_R1_routing_01/W0_route_01.json'),
        rule_source_and_final_acceptance_unchanged=True)
    save(routing,doc,False)
    stage=('Both latest native points independently negative: K3 globalgain.5 J+43.2056%; W0 eventscale1.5 J+11.4791%,442files/1440paths fully preserved. '
        'New K3 shared feature-dependent Cow-Horse direction:6Ridge systems and all evidence independently replayed; conditional residual MSE6.4167% better, not a native result. '
        'Next: one truthful two-head full native packet at existing tau24/gain1 after preflight. No new GPU job yet; Goal active/unachieved.')
    for name in authority[:2]:
        path=R/'research'/name;doc=read(path)
        doc['previous_stage_before_variance_and_new_direction']=doc.get('current_stage',doc.get('stage'))
        doc.update(updated_at=now,current_stage=stage,stage=stage,current_W0_variance_result=pin(wpublic),
            current_W0_variance_retry=pin(wexec),current_K3_CowHorse_feature_direction=pin(kpublic),
            current_K3_CowHorse_native_study=pin(P/'native_study_01.json'),project_active=True,accepted=False)
        old=doc.get('active_controllers',[])
        for entry in old:entry.update(terminal=True,state_receipt=pin(entry['state']))
        doc.setdefault('terminal_controllers',[]).extend(old)
        doc['active_controllers']=[]
        doc['terminal_controllers'].append(dict(role='metadata_corrected_W0_review',
            state=pin(O/'W0_sensory_variance_fixed_independent_controller_02/runtime.json'),terminal=True))
        for key in ('remote_running_jobs','current_remote_jobs'):
            if key in doc:doc['previous_'+key+'_before_variance_result']=doc[key];doc[key]=[]
        if 'next_actions' in doc:
            doc['previous_next_actions_before_new_CowHorse_direction']=doc['next_actions']
            doc['next_actions']=[
                'Priority1: implement/preflight the registered K3 two-distinct-head CowHorse native comparison; current local weights are not a demonstrated Wang improvement. Bind full new head/evidence hashes and actual tau24/gain1. Preserve original anchors/controls and require full raw reference replay.',
                'Reuse existing private owned capsule only after fresh owner quota/occupancy/storage/source checks. One exact immutable submission, unique backup/collector/independent reviewer. No raw human targets or private residuals uploaded.',
                'W0 variance1.5 is closed negative:442files and all1440paths verified, J/accuracy/JSD/bias worsen. No unchanged R3, scientific retry or broad beta grid. Use its measured shifts to justify a separate next hypothesis only when supported.',
                'Retain both measured-negative results, previous failed W0 GPU/metadata attempts, all cost ancestry and scoped Git records. Never replace the preserved best version with the new CPU-only proposal.',
                'All separate HH accuracy/DT limits, five raw-decision guards, real pairedR3, one locked identity/task with actual all-imageR10, zeroDATA and post-lockC1 confidence remain required.']
        save(path,doc,False)
    portalpath=R/'research/FILTERED_NATIVE_PORTAL_FEEDBACK_20261119.json';doc=read(portalpath)
    proof=read(W/'portal_09_HTTP_verification_01.json')
    doc.update(recorded_at=now,pid=proof['pid'],session=proof['session'],source=pin(I/'serve_reviewed_native_portal_09.py'),
        configuration=pin(O/'local_observer_portal_configuration_11.json'),HTTP_verification=pin(W/'portal_09_HTTP_verification_01.json'),
        current_W0_reviewed_result=pin(wpublic),current_K3_CPU_direction=pin(kpublic),
        previous_portal_pid=13784,previous_portal_confirmed_stopped=True,extra_remote_polls=0)
    save(portalpath,doc,False)
    files=[wpath,Path(wr['verified_bank']['path']),Path(wbank['inventory']['path']),Path(wr['cost_ledger']['path']),
        O/'W0_sensory_variance_fixed_finalizer_01/completion_record.json',O/'W0_sensory_variance_fixed_finalizer_01/runtime.json',
        O/'W0_sensory_variance_fixed_observer_01/controller.json',O/'W0_sensory_variance_fixed_independent_controller_01/runtime.json',
        O/'W0_sensory_variance_fixed_independent_controller_02/runtime.json',
        O/'W0_variance_change_localization_01/report.json',O/'W0_variance_R1_figures_01/report.json',O/'W0_variance_R1_figures_01/numeric.json',
        kpath,Path(kr['fit_report']['path']),Path(kr['candidate_head']['path']),Path(kr['candidate_evidence']['path']),
        O/'K3_CowHorse_pair_input_export_01/report.json',O/'K3_CowHorse_pair_input_export_01/export_manifest.json',
        B/'work/current_R1_routing_01/routing_registration_03.json',B/'work/current_R1_routing_01/W0_route_01.json']
    for folder in ['W0_sensory_variance_fixed_independent_native_review_01_operational_01',
        'W0_sensory_variance_fixed_independent_native_review_02_operational_01',
        'W0_variance_change_localization_01_operational_01','W0_variance_R1_figures_01_operational_01',
        'K3_CowHorse_shared_direction_fit_01_operational_01','K3_CowHorse_shared_direction_independent_review_01_operational_01',
        'K3_CowHorse_pair_input_export_01_operational_01']:
        files.extend(p for p in (O/folder).rglob('*') if p.is_file() and p.suffix in ('.json','.log','.py'))
    for folder in [P,W]:
        names=['fit_registration_01.json','independent_review_registration_01.json','export_registration_01.json',
            'scope_review_01.json','residual_tests_01.log','native_study_01.json'] if folder==P else [
            'actual_result_review_registration_01.json','actual_result_review_registration_02.json',
            'independent_review_metadata_failure_01.json','metadata_registration_AST_verification_01.json',
            'variance_localization_registration_01.json','variance_figures_registration_01.json',
            'portal_09_preparation_01.json','portal_09_offline_verification_01.json','portal_09_HTTP_verification_01.json']
        files.extend(folder/name for name in names)
    files.extend((O/'W0_variance_R1_figures_01').glob('*.png'))
    files.append(O/'local_observer_portal_configuration_11.json')
    for file in files:preserve(file)
    for file in [R/'tools/fit_shared_K3_cowhorse_native_residual.py',P/'run_registered_shared_direction_fit_01.py',
        P/'test_CowHorse_residual_01.py',I/'review_K3_CowHorse_native_residual_fit_01.py',
        I/'export_K3_CowHorse_pair_inputs_01.py',W/'register_actual_result_review_01.py',W/'register_actual_result_review_02.py',
        I/'review_actual_W0_sensory_variance_fixed_R1_01.py',I/'localize_actual_W0_variance_R1_01.py',
        I/'plot_reviewed_W0_variance_R1_01.py',I/'serve_reviewed_native_portal_09.py',Path(__file__)]:preserve(file,True)
    for file in [wpublic,kpublic,R/'research/K3_COW_HORSE_FEATURE_DIRECTION_PROPOSAL_20261119.json']+[R/'research'/name for name in authority]:preserve(file)
    save(A/'preservation_manifest.json',dict(schema='W0_variance_result_and_K3_shared_direction_preservation_v1',recorded_at=now,
        copies=copies,all_copied_streams_byte_verified=True,original_442_published_files_remain_preserved_locally=True,
        private_human_rows_residuals_predictions_or_credentials_copied=False,source_inputs_and_old_results_unchanged=True,accepted=False))
    with (R/'research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt').open('a',encoding='utf8',newline='\n') as f:
        f.write('\n'+now+' | W0 variance1.5 COMPLETE,442files/44,789,874B preserved;1440DATApaths and468 reference arrays independently replayed. J1.5014816763->1.6738386297(+11.4791%), accuracyMAE9.2162->10.2741pp, DTMAE43.9049->51.8998ms. Accuracy/JSD/bias guards fail.72changed outcomes:2better/67worse/3equal image-human agreement; all718 common unique responses faster(mean35.1585ms), Cow over-response increases. No unchangedR3 or accepted fit. Actual4184.663631183003native device-s plus prior failed2096.005115399device-s retained, billedwall unknown.\n')
        f.write(now+' | Independent W0 review01 stopped on missing approved_repo registration field; failed source/log/runtime preserved. Metadata-only registration02 adds exact original approved repo; all reviewer/scoring/gates unchanged. All required reg AST keys verified; source-pinned RAM raw review02 completes. No GPU rerun. Registered R1 router unchanged; recovery-registration03 binds only new terminal proof.\n')
        f.write(now+' | K3 one new shared feature-dependent Cow-Horse rank-one direction on exact half-head/tau24 reference; bounded metadata audit891files, no recorded matching feature axis in that scope. Source-grouped5fold Ridge at first6bins, lambda trace(Gram)/256, nointercept/column-span component, 5% early/full preactivation cap.6new systems0.4375CPU-s, independent6 normal-equations/all540x30x3 evidence replay0.375CPU-s. Conditional residual MSE0.6992057428->0.6543400854(6.4167%); this is NOT native cost/improvement. New head02da0eab732e/evidence1ef6aa3933bb and true two-head export frozen; native packet/source/CPU-CUDA/quota/storage preflight and full measurement still required.6join/undefined-response tests pass; no SNN/RFF/per-image weights/decoder/DT mapping change.\n')
        f.write(now+' | Portal09 shows both independently reviewed completed negatives and pending K3 input study, HTTP page/SVG checks pass; no extra Kaggle polling. Old controllers terminal; no new GPU submitted yet. Goal active/unachieved with fullHH/R3/R10/zeroDATA/C1 criteria retained.\n')
    attributes=R/'.gitattributes';text=attributes.read_text(encoding='utf8')
    lines=[A.relative_to(R).as_posix()+'/** -text -whitespace',H.relative_to(R).as_posix()+'/** -text -whitespace',
        'tools/research_portal_assets/w0_variance_r1_by_class.svg -text -whitespace',
        'tools/research_portal_assets/w0_variance_r1_pooled.svg -text -whitespace']
    with attributes.open('a',encoding='utf8',newline='\n') as f:
        for line in lines:
            if line not in text:f.write('\n'+line+'\n')
    print(json.dumps(dict(archive=pin(A/'preservation_manifest.json'),copies=len(copies),W0_result=pin(wpublic),K3_direction_review=pin(kpublic),accepted=False)))

if __name__=='__main__':main()
