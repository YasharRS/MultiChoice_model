"""Preserve local repair proofs, exact submission and live controller ownership."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil,urllib.request

B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def pin(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def put(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    return pin(path)
def replace(path,value):
    p=Path(str(path)+'.pending');p.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8');p.replace(path)

def main():
    now=datetime.now(timezone.utc).isoformat()
    D=Path(read(O/'K3_CowHorse_feature_native_preparation_03/report.json')['deployment']['path']);doc=read(D)
    assert doc['status']=='exact_private_v1' and doc['submission']['version_number']==1
    controllers=[];snapshot=read(P/'live_OS_process_snapshot_01.json');by_pid={row['ProcessId']:row for row in snapshot}
    for role,rel,session,fragment in [
        ('backup','K3_CowHorse_feature_observer_01/controller.json',14598,'watch_shared_K3_cowhorse_pair.py'),
        ('terminal_collector','K3_CowHorse_feature_finalizer_01/runtime.json',32081,'finalize_shared_K3_cowhorse_pair.py'),
        ('independent_reviewer','K3_CowHorse_feature_independent_controller_01/runtime.json',51750,'finish_independent_actual_CowHorse_review_01.py')]:
        runtime=read(O/rel);process=by_pid[runtime['pid']];assert fragment in process['CommandLine']
        controllers.append(dict(role=role,pid=runtime['pid'],session=session,runtime=str(O/rel),
            command=process['CommandLine'],status_at_seal=runtime['status'],actual_OS_command_revalidated_at=now))
    portal=[row for row in snapshot if 'serve_reviewed_native_portal_10.py' in row['CommandLine']];assert len(portal)==1
    http=[]
    for route in ['/?view=live','/api/status']:
        with urllib.request.urlopen('http://127.0.0.1:8766'+route,timeout=10) as response:
            raw=response.read();assert response.status==200
            http.append(dict(route=route,status=response.status,bytes=len(raw)))
            if route=='/api/status':state=json.loads(raw)
    payload=state.get('data',state.get('snapshot',state))
    if 'accounts' not in payload:
        payload=next(value for value in state.values() if isinstance(value,dict) and 'accounts' in value)
    rows=[row for account in payload['accounts'] for row in account.get('jobs',[]) if row['ref']==doc['job']['kernel_slug']]
    assert len(rows)==1 and rows[0]['version']==1
    http_receipt=put(P/'portal_10_HTTP_verification_01.json',dict(checked_at=now,checks=http,exact_row=rows[0],
        stage=payload['current_scientific_stage'],portal_extra_Kaggle_requests=0,accepted=False))
    ownership=put(P/'current_live_controller_ownership_01.json',dict(recorded_at=now,controllers=controllers,
        API_observer_count=1,collector_count=1,independent_waiter_count=1,
        numerical_virtualenv_parent_and_child_are_one_process_tree=True,
        portal=dict(pid=portal[0]['ProcessId'],session=61241,url='http://127.0.0.1:8766/?view=live',
                    command=portal[0]['CommandLine'],previous_PID19544_confirmed_stopped=True),accepted=False))
    roots=[R/'research/reviews/cowhorse_native_20261119_01',R/'research/reproducibility_helpers/cowhorse_native_20261119_01']
    for root in roots:root.mkdir(exist_ok=False)
    files=[P/'native_source_bindings_03.json',P/'native_execution_study_03.json',P/'native_study_01.json',
        P/'native_preparation_registration_03.json',P/'native_preparation_receipt_03.json',
        P/'native_packet_review_registration_01.json',P/'uploaded_physics_parameter_guard_equivalence_01.json',
        P/'native_pair_contract_tests_01.log',P/'notebook_size_failure_review_01.json',P/'reflection_failure_review_02.json',
        P/'post_submission_metadata_AST_validation_01.json',P/'prospective_independent_review_plan_01.json',
        P/'independent_review_controller_registration_01.json',Path(http_receipt['path']),Path(ownership['path']),
        P/'live_OS_process_snapshot_01.json',
        O/'K3_CowHorse_feature_native_preparation_03/report.json',O/'K3_CowHorse_feature_native_packet_review_01/report.json',
        O/'K3_CowHorse_lossless_codec_review_02/report.json',O/'K3_CowHorse_feature_finalization_plan_01.json',
        O/'K3_CowHorse_feature_expected_request_01.json',O/'K3_CowHorse_feature_dispatch_01/runtime.json',
        D,D.with_name('local_preparation.json'),D.with_name('official_start_attestation.json'),
        D.with_name('fresh_feedback_admission_01.json'),D.with_name('prepared_deployment_before_submission_01.json'),
        D.with_name('paired_plan.json'),D.with_name('fit.ipynb'),
        O/'local_observer_portal_configuration_12.json']
    codes=[Path(v['path']) for v in read(P/'native_source_bindings_03.json')['sources']]
    codes += [Path(__file__),I/'serve_reviewed_native_portal_10.py']
    copies=[]
    for kind,paths,root in [('proof',files,roots[0]),('source',codes,roots[1])]:
        for path in dict.fromkeys(paths):
            value=pin(path);target=root/(value['sha256'][:12]+'_'+path.name)
            if not target.exists():shutil.copyfile(path,target)
            assert target.read_bytes()==path.read_bytes()
            copies.append(dict(kind=kind,original=value,archived=pin(target)))
    archive=put(roots[0]/'byte_exact_archive_manifest.json',dict(schema='K3_CowHorse_pair_frozen_submission_archive_v1',
        recorded_at=now,files=copies,all_complete_byte_streams_compared=True,
        private_human_targets_and_residuals_excluded=True,failed_local_attempts_retained_at_original_paths=True,accepted=False))
    execution=dict(schema='K3_CowHorse_feature_full_native_execution_v1',recorded_at=now,
        ref=doc['job']['kernel_slug'],version=1,deployment=pin(D),official_attestation=pin(D.with_name('official_start_attestation.json')),
        scientific_study=pin(P/'native_study_01.json'),execution_study=pin(P/'native_execution_study_03.json'),
        packet_review=pin(O/'K3_CowHorse_feature_native_packet_review_01/report.json'),
        source_bindings=pin(P/'native_source_bindings_03.json'),lossless_notebook_repair_review=pin(O/'K3_CowHorse_lossless_codec_review_02/report.json'),
        current_status=rows[0]['status'],technical_or_DATA_phase_at_seal=rows[0].get('phase'),
        exact_GPU_samples_at_seal=rows[0].get('gpu'),DATA_progress_at_seal=rows[0].get('batches'),
        authoritative_live_observation=str(D.with_name('watch.json')),
        all540_images_per_role=True,actual_new_DATA_paths_planned=1080,repeats=[0],
        roles_have_different_declared_human_supervised_heads=True,
        both_roles_tauE_ms=24.,both_roles_global_DATA_gain=1.,SNN_RFF_q95_physics_readout_DT_offset_unchanged=True,
        original_technical_anchors_and_nominal_controls_unchanged=True,
        live_controller_ownership=ownership,controllers=controllers,
        finalization=pin(O/'K3_CowHorse_feature_finalization_plan_01.json'),
        independent_waiter_registration=pin(P/'independent_review_controller_registration_01.json'),
        final_new_cost_not_yet_available=True,prior_measured_costs=pin(R/'research/reviews/var_dir_20261119_01/measured_costs.json'),
        compile_fixture_overlap_and_billed_wall_are_not_invented_native_charges=True,
        submitted_once=True,ambiguous_or_duplicate_submission=False,
        two_prior_local_packaging_failures_preserved_no_GPU_submission=True,
        full_new_GPU_controls_and_reference_replay_still_required=True,
        model_and_parameters_not_changed_to_resolve_notebook_size_or_reflection_errors=True,
        archive=archive,portal_HTTP=http_receipt,
        no_native_improvement_or_final_acceptance_claimed=True,final_identity_locked=False,accepted=False)
    current=put(R/'research/K3_COW_HORSE_FEATURE_NATIVE_EXECUTION_20261119.json',execution)
    portal_file=R/'research/FILTERED_NATIVE_WANG_PORTAL_20261118.json';portal_doc=read(portal_file)
    portal_doc.update(updated_at=now,portal_pid=portal[0]['ProcessId'],portal_session=61241,
        current_source=pin(I/'serve_reviewed_native_portal_10.py'),
        current_configuration=pin(O/'local_observer_portal_configuration_12.json'),
        current_baseline=pin(O/'portal_baseline_CowHorse_09.json'),
        current_cache=str(O/'portal_observer_12/portal_live.json'),
        portal_extra_Kaggle_API_calls=0,current_CowHorse_native_execution=current,
        current_live_controllers=ownership,display_HTTP_verification=http_receipt)
    replace(portal_file,portal_doc)
    stage='One new K3 shared feature-dependent Cow-Horse head is submitted private exact-v1 on yasharkhiabanian; official RUNNING and fresh worker technical gates observed. Both roles tauE24/globalDATAgain1; all540/arm R1 planned. Unique backup, terminal collector and prospective independent reviewer live. Native cost and actual both-GPU gate success still pending. Prior K3/W0 negatives remain closed; Goal active/unachieved.'
    actions=[
        'Monitor only the existing three bound CowHorse controllers; do not duplicate GPU submissions/downloads/fits or edit bound source. Poll the same handles after observation timeouts.',
        'Preserve every exact-v1 output; on COMPLETE use the existing collector and preregistered independent reviewer for all1080paths,351reference arrays, original cohort/scalars, separate five guards and true head identities.',
        'Use the unchanged primary cost and all five guards to route a genuinely useful/ambiguous R1 toward pairedR3. No R1 SEM is borrowed; no new head is qualified/final from CPU residual MSE or RUNNING alone.',
        'W0 eventscale1.5 and K3 globalgain.5 are scientifically negative and closed; do not repeat unchanged settings or launch broad uninformed grids. Use the current new measured head result for the next one failure-directed decision.',
        'Retain separate HH accuracy/DT limits, matched controls, actual pairedR3, one locked identity/task, all-image actualR10, true zeroDATA and post-lockC1 confidence. Goal remains active/unachieved.'
    ]
    for name in ['FILTERED_NATIVE_CONTINUATION_20261118.json','FILTERED_NATIVE_WANG_EXECUTION_20261118.json']:
        path=R/'research'/name;x=read(path)
        x.update(updated_at=now,current_stage=stage,stage=stage,accepted=False,project_active=True,
            current_K3_CowHorse_native_execution=current,active_controllers=controllers,
            remote_running_jobs=[dict(ref=doc['job']['kernel_slug'],version=1,status=rows[0]['status'],deployment=pin(D))],
            current_remote_jobs=[dict(ref=doc['job']['kernel_slug'],version=1,status=rows[0]['status'],deployment=pin(D))],
            next_actions=actions,local_portal=pin(portal_file))
        replace(path,x)
    with (R/'research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt').open('a',encoding='utf8',newline='\n') as f:
        f.write('\n'+now+' | K3 shared feature-dependent Cow-Horse two-head full540/arm R1 submitted once: yasharkhiabanian/t11-cowhorsefeat-a84be87b8581 private exact-v1, original capsule readback verified, real unreserved quota89039.869s and883949568B storage quote covered. Notebook size/reflection local failures retained; lossless LZMA/Base85 integration, full input/Hz/source replay and9contracttests passed; no model/physics change to resolve packaging. Fresh source/privacy/T4 metadata and worker technical-gate phase observed; full actual two-GPU/nativeDATA cost still pending. Unique backup13972/session14598, collector19280/session32081 and independent waiter21384/session51750 validated/live; no CPU refit. Portal10 PID14600/session61241 shows exact run with zero extraAPI polls. All earlier negatives/costs and fullR3/R10/zeroDATA/C1 requirements retained; Goal active/unachieved.\n')
    print(json.dumps(dict(status='sealed_exact_submission_and_live_ownership',execution=current,archive=archive,
        copies=len(copies),bytes=sum(x['archived']['bytes'] for x in copies),portal='http://127.0.0.1:8766/?view=live',accepted=False)))
if __name__=='__main__':main()
