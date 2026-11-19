"""Seal already measured results and the existing exact native run; no fitting or submission."""
from datetime import datetime, timezone
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O = B / 'output/filtered_wang_fit_20261118_01'
I = B / 'output/filtered_wang_fit_20261118_01_independent'
P = Path(__file__).resolve().parent
K = B / 'work/K3_CowHorse_feature_01'
D = B / 'work/W0_CowRest_feature_R1_02/yasharkhiabanian/w0-cowrest-533dfceaa9c9/deployment.json'
STAMP = datetime.now(timezone.utc).isoformat()
SCOPE = 'cowrest_20261119_01'
REV = R / 'research/reviews' / SCOPE
HELP = R / 'research/reproducibility_helpers' / SCOPE


def read(path):
    return json.loads(Path(path).read_bytes())


def receipt(path, raw=None):
    path = Path(path).resolve()
    raw = path.read_bytes() if raw is None else raw
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def write(path, value):
    path = Path(path)
    with path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return receipt(path)


def update_json_preserving_equal_lines(path, value):
    """Keep the old exact line bytes wherever the JSON text has not changed."""
    path = Path(path)
    old = path.read_bytes().splitlines(keepends=True)
    fresh = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf8').splitlines(keepends=True)
    old_text = [line.rstrip(b'\r\n') for line in old]
    new_text = [line.rstrip(b'\r\n') for line in fresh]
    for block in SequenceMatcher(None, old_text, new_text, autojunk=False).get_matching_blocks():
        fresh[block.b:block.b + block.size] = old[block.a:block.a + block.size]
    path.write_bytes(b''.join(fresh))
    assert read(path) == value


def archive(path, folder, rows):
    path = Path(path).resolve()
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    dest = folder / (digest[:12] + '_' + path.stem[:48] + path.suffix)
    assert len(str(dest)) < 245
    if dest.exists():
        assert dest.read_bytes() == raw
    else:
        with dest.open('xb') as stream:
            stream.write(raw)
    assert dest.read_bytes() == raw
    row = dict(source_at_copy=receipt(path, raw), repository_copy=receipt(dest), byte_exact=True)
    rows.append(row)
    return row['repository_copy']


def main():
    assert not REV.exists() and not HELP.exists(), 'Use a fresh seal scope; never overwrite an earlier receipt'
    REV.mkdir(parents=True)
    HELP.mkdir(parents=True)
    rows = []
    k3_path = O / 'K3_CowHorse_feature_independent_review_01/report.json'
    k3 = read(k3_path)
    fit = read(O / 'W0_CowRest_shared_direction_fit_01/report.json')
    review = read(O / 'W0_CowRest_shared_direction_independent_review_01/report.json')
    action = read(O / 'W0_CowRest_input_action_review_01/report.json')
    assert k3['status'] == 'passed' and k3['accepted'] is False and k3['DATA_paths'] == 1080
    assert k3['files_rehashed'] == 370 and k3['independent_reference_array_comparison']['array_comparisons'] == 351
    assert k3['reduction_J_percent'] < 0 and not k3['all_registered_reference_R1_point_screens_passed']
    assert fit['new_fits'] == 6 and review['normal_equations_replayed'] == 6
    assert review['status'] == 'passed' and review['qualified_folds'] == 5
    assert not review['raw_Wang_J_or_guard_improvement_measured']
    assert fit['candidate_head'] == review['candidate_head']
    assert review['candidate_head']['sha256'] == '915688549b70ada95e277d6b35e91a380e6facc83040961466565007b66c16b8'
    assert receipt(D)['sha256'] == '0149044fd3a58e26b438530faeb42609c2f0db4635082b368341849b7451956e'
    for pin in read(P / 'native_source_bindings_02.json')['sources']:
        assert receipt(pin['path'])['sha256'] == pin['sha256'], 'A source bound to the live run changed'

    ps = "$ids=@(25724,17476,8420,14784,13972,19280,21384); @(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -in $ids } | Select-Object ProcessId,ParentProcessId,CommandLine) | ConvertTo-Json -Depth 3 -Compress"
    processes = json.loads(subprocess.check_output(['powershell', '-NoProfile', '-Command', ps], encoding='utf8'))
    by_pid = {row['ProcessId']: row for row in processes}
    expected = {25724: 'watch_shared_W0_CowRest_wang.py', 17476: 'finalize_shared_W0_CowRest_wang.py', 8420: 'finish_independent_actual_W0_CowRest_review_01.py', 14784: 'serve_reviewed_native_portal_11.py'}
    assert all(pid in by_pid and name in by_pid[pid]['CommandLine'] for pid, name in expected.items())
    assert not {13972, 19280, 21384}.intersection(by_pid)
    process_pin = write(P / 'current_controller_ownership_02.json', dict(
        schema='one_W0_CowRest_actual_controller_ownership_v1', checked_at=STAMP,
        actual_processes=processes, completed_K3_controller_PIDs_absent=[13972,19280,21384],
        numerical_workers_started=0, submissions=0, portal_extra_remote_calls=0))
    controller_rows = []
    controller_specs = [
        ('backup',25724,7077,O/'W0_CowRest_observer_01/controller.json'),
        ('terminal_collector',17476,19456,O/'W0_CowRest_finalizer_01/runtime.json'),
        ('independent_reviewer',8420,69577,O/'W0_CowRest_independent_controller_01/runtime.json')]
    for role,pid,session,state in controller_specs:
        doc=read(state)
        assert doc['pid']==pid
        controller_rows.append(dict(role=role,pid=pid,session=session,runtime=str(state),
            command=by_pid[pid]['CommandLine'],status_at_seal=doc['status'],actual_OS_command_revalidated_at=STAMP))

    http_rows=[]
    for endpoint in ['/?view=live','/api/status','/k3_cowhorse_review.html','/k3_cowhorse_r1_pooled.svg','/k3_cowhorse_r1_by_class.svg']:
        url='http://127.0.0.1:8766'+endpoint
        with urllib.request.urlopen(url,timeout=10) as response:
            raw=response.read()
            assert response.status==200
            http_rows.append(dict(url=url,status=response.status,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    http_pin=write(P/'portal_HTTP_verification_02.json',dict(schema='readonly_existing_local_portal_HTTP_check_v1',checked_at=STAMP,
        responses=http_rows,portal_pid=14784,session=17933,new_submissions=0,remote_API_calls=0))
    write(P/'unbound_generation_draft_erratum_01.json',dict(schema='preserved_local_W0_CowRest_generation_draft_erratum_v1',
        recorded_at=STAMP,draft=receipt(P/'unbound_finalizer_generation_draft_01.py'),old_record=receipt(P/'terminal_pipeline_sources_01.json'),
        current_bindings=receipt(P/'native_source_bindings_02.json'),
        change='Before binding or launching, the terminal bank schema was corrected to shared_W0_CowRest_verified_native_bank_v1 and the prospective raw reviewer inventory field to size_bytes.',
        bound_sources_were_not_edited_after_launch=True,new_fits=0,new_GPU_runs=0,accepted=False))

    safe_reports=[
        'K3_CowHorse_feature_independent_review_01/report.json',
        'K3_CowHorse_feature_finalizer_01/completion_record.json',
        'K3_CowHorse_feature_finalizer_01/native_review_01/verified_bank.json',
        'K3_CowHorse_feature_finalizer_01/native_review_01/cost_ledger.json',
        'K3_CowHorse_feature_change_localization_01/report.json',
        'K3_CowHorse_feature_figures_01/report.json',
        'K3_CowHorse_feature_figures_01/numeric.json',
        'K3_CowHorse_feature_figures_01/K3_CowHorse_feature_R1_pooled.png',
        'K3_CowHorse_feature_figures_01/K3_CowHorse_feature_R1_by_class.png',
        'W0_CowRest_shared_direction_fit_01/report.json',
        'W0_CowRest_shared_direction_independent_review_01/report.json',
        'W0_CowRest_input_action_review_01/report.json',
        'W0_CowRest_native_input_export_01/report.json',
        'W0_CowRest_native_input_export_01/export_manifest.json',
        'W0_CowRest_native_preparation_02/report.json',
        'W0_CowRest_native_packet_review_01/report.json',
        'W0_CowRest_dispatch_01/runtime.json',
        'W0_CowRest_dispatch_02/runtime.json',
        'W0_CowRest_expected_request_01.json',
        'W0_CowRest_finalization_plan_01.json',
        'local_observer_portal_configuration_13.json',
        'portal_baseline_CowRest_10.json']
    for rel in safe_reports:
        archive(O/rel,REV,rows)
    for path in [D,D.with_name('fit.ipynb'),D.with_name('kernel-metadata.json'),D.with_name('paired_plan.json'),
                 D.with_name('local_preparation.json'),D.with_name('official_start_attestation.json'),D.with_name('fresh_feedback_admission_01.json')]:
        archive(path,REV,rows)
    for field in ['candidate_head','candidate_evidence']:
        p=Path(fit[field]['path'])
        assert receipt(p)==fit[field]
        archive(p,REV,rows)
    # These explicitly selected files contain source, registrations and aggregate receipts only.
    # The local private_fit_replay.npz and private_changed_images.json are deliberately absent.
    p_names=[path.name for path in P.iterdir() if path.is_file() and path.suffix in {'.py','.json','.log'}]
    for name in sorted(p_names):
        archive(P/name,HELP,rows)
    for name in ['review_W0_CowRest_fit_01.py','review_W0_CowRest_input_action_01.py','export_W0_CowRest_native_input_01.py',
                 'review_W0_CowRest_native_packet_01.py','review_actual_W0_CowRest_native_R1_01.py',
                 'localize_actual_K3_CowHorse_feature_R1_01.py','plot_reviewed_K3_CowHorse_feature_R1_01.py',
                 'serve_reviewed_native_portal_11.py']:
        archive(I/name,HELP,rows)
    for name in ['localization_registration_01.json','figures_registration_01.json']:
        archive(K/name,HELP,rows)
    archive_pin=write(REV/'byte_exact_manifest.json',dict(schema='byte_exact_reviewed_stage_archive_v1',created_at=STAMP,
        copies=rows,all_copies_byte_verified=True,raw_human_rows_and_private_residual_arrays_copied=False,
        model_only_learned_weights_and_evidence_included=True,accepted=False))

    prior=R/'research/reviews/var_dir_20261119_01/measured_costs.json'
    costs=write(REV/'measured_costs.json',dict(schema='reviewed_CowHorse_native_and_CowRest_local_stage_measured_costs_v1',recorded_at=STAMP,
        previous_costs=receipt(prior),K3_current_native_cost_ledger=receipt(O/'K3_CowHorse_feature_finalizer_01/native_review_01/cost_ledger.json'),
        K3_new_native_device_seconds=k3['native_device_seconds'],K3_independent_review_process_seconds=k3['process_CPU_seconds'],
        K3_localization_process_seconds=read(O/'K3_CowHorse_feature_change_localization_01/report.json')['process_CPU_seconds'],
        K3_figures_process_seconds=read(O/'K3_CowHorse_feature_figures_01/report.json')['process_CPU_seconds'],
        W0_new_Ridge_systems=fit['new_fits'],W0_fit_process_seconds=fit['CPU_process_seconds'],
        W0_independent_review_process_seconds=review['CPU_process_seconds'],W0_input_action_review_process_seconds=action['CPU_process_seconds'],
        W0_export_process_seconds=read(O/'W0_CowRest_native_input_export_01/report.json').get('CPU_process_seconds'),
        W0_current_GPU_device_seconds=None,W0_GPU_cost_pending_terminal_native_ledger=True,
        billed_remote_wall_seconds=None,unknown_costs_not_claimed_zero=True,
        all_historical_and_failed_attempt_costs_retained=True,overlapping_cost_ancestry_not_double_summed=True,accepted=False))

    k3_record=write(R/'research/K3_COW_HORSE_FEATURE_NATIVE_RESULT_20261119.json',dict(
        schema='K3_CowHorse_feature_native_R1_closed_result_v1',recorded_at=STAMP,task='3class',
        exact_ref='yasharkhiabanian/t11-cowhorsefeat-a84be87b8581',version=1,status='independently_reviewed_scientifically_negative',
        independent_review=receipt(k3_path),images_per_arm=540,DATA_paths=1080,files_rehashed=370,
        reference_array_comparisons=351,reference=k3['reference'],candidate=k3['candidate'],
        reduction_J_percent=k3['reduction_J_percent'],all_five_R1_point_screens_passed=False,
        CPU_residual_association_did_not_transfer_to_native_fit=True,
        localization=receipt(O/'K3_CowHorse_feature_change_localization_01/report.json'),
        figures=receipt(O/'K3_CowHorse_feature_figures_01/report.json'),costs=costs,archive=archive_pin,
        previous_best_reference_kept=True,no_unchanged_R3_or_negative_fit_retry=True,
        parent_half_head_R3_tie_uncertainty_not_resolved=True,accepted=False,final_identity_locked=False))
    w0_record=write(R/'research/W0_COW_REST_FEATURE_DIRECTION_REVIEW_20261119.json',dict(
        schema='W0_CowRest_feature_direction_CPU_qualification_v1',recorded_at=STAMP,
        proposal=receipt(R/'research/W0_COW_REST_FEATURE_DIRECTION_PROPOSAL_20261119.json'),
        producer=receipt(O/'W0_CowRest_shared_direction_fit_01/report.json'),independent_review=receipt(O/'W0_CowRest_shared_direction_independent_review_01/report.json'),
        qualified_source_folds=5,total_source_folds=5,independent_normal_equations_replayed=6,
        MSE_direction=review['MSE_direction'],MSE_zero=review['MSE_zero'],MSE_trainmean=review['MSE_trainmean'],
        conditional_association_only=True,all_human_rows=14324,images=720,people=20,
        shared_class_contrast=[-1,3,-1,-1],model='W_new = W_visual + a[:,None] * contrast[None,:]',
        same_weights_all_images_and_noise_levels=True,human_full_cohort_supervision_declared=True,
        mixed_action_diagnostic=receipt(O/'W0_CowRest_input_action_review_01/report.json'),
        candidate_head=review['candidate_head'],candidate_evidence=review['candidate_evidence'],
        no_native_cost_or_guard_improvement_inferred=True,archive=archive_pin,costs=costs,accepted=False))
    observer=read(O/'W0_CowRest_observer_01/controller.json')
    native_record=write(R/'research/W0_COW_REST_NATIVE_EXECUTION_20261119.json',dict(
        schema='one_exact_W0_CowRest_native_R1_execution_v1',recorded_at=STAMP,
        ref='yasharkhiabanian/w0-cowrest-533dfceaa9c9',version=1,owner='yasharkhiabanian',deployment=receipt(D),
        server_attestation=receipt(D.with_name('official_start_attestation.json')),
        official_last_requested_status=receipt(sorted(P.glob('requested_status_*.json'))[-1]),
        packet_preflight=receipt(O/'W0_CowRest_native_packet_review_01/report.json'),current_source_bindings=receipt(P/'native_source_bindings_02.json'),
        registered_model_review=w0_record,all_images_per_role=720,roles=2,DATA_paths=1440,canonical_DATA_batches=72,
        neurons_per_circuit=4000,independent_circuits_per_device=20,requested_T4_devices=2,dt_ms=.1,
        reference_evidence_is_exact_original_capsule=True,
        model_only_new_head_explicitly_human_full_cohort_supervised=True,new_raw_humans_or_residual_targets_uploaded=False,
        original_capsule_legacy_aggregate_members_not_claimed_absent=True,
        observer_status_at_seal=observer,controllers=controller_rows,controller_ownership=process_pin,
        terminal_native_review='Full original raw audit and468 reference arrays, independently rebuilt human scalars and five guards. No next submission is automatic.',
        fresh_main_GPU_samples_required_for_utilization_claim=True,all_outputs_backed_up_when_published=True,
        no_duplicate_run=True,no_completed_fitter_restarted=True,archive=archive_pin,accepted=False))

    portal_path=R/'research/FILTERED_NATIVE_WANG_PORTAL_20261118.json'
    portal=read(portal_path)
    portal.update(updated_at=STAMP,portal_pid=14784,portal_session=17933,
        current_source=receipt(I/'serve_reviewed_native_portal_11.py'),
        current_configuration=receipt(O/'local_observer_portal_configuration_13.json'),
        current_baseline=receipt(O/'portal_baseline_CowRest_10.json'),
        current_cache=str(O/'portal_observer_13/portal_live.json'),
        current_live_controllers=process_pin,display_HTTP_verification=http_pin,
        current_W0_CowRest_native_execution=native_record,current_K3_CowHorse_result=k3_record,
        portal_extra_Kaggle_API_calls=0)
    update_json_preserving_equal_lines(portal_path,portal)
    next_actions=[
        'Monitor only the existing W0 CowRest backup, collector and independent reviewer; no duplicate GPU submission/download/fitter, no edits to bound sources. Poll the same live handles after observation timeouts.',
        'After full terminal preservation, replay every original raw control and468 reference arrays, rebuild all14324 human rows/720 images and score separate accuracy/DT/choice-bias/tie/timeout endpoints using the registered independent reviewer.',
        'K3 CowHorse shared feature direction is closed negative: J increased5.0922%, accuracyMAE increased0.5pp and ties increased. Preserve all370files/1080paths, retain the previous reference, and do not repeat this point unchanged or promote it to R3.',
        'Use the measured W0 output to choose the next single failure-directed step. A conditional CPU residual MSE gain does not establish improved native choices. For K3, assess credit-assignment timing against actual threshold times before another weight fit; that new diagnostic is not yet registered or executed.',
        'Keep original separate HH accuracy/DT limits, all five guards, useful/ambiguous real pairedR3, one locked identity per task, actual full-stimulusR10, true zeroDATA and post-lockC1 confidence. Goal remains active and unachieved.'
    ]
    stage=('K3 CowHorse native R1 completed, all370files/1080paths and351 reference arrays independently reviewed: J1.2056937777->1.2670901876,5.0922%worse; no unchanged R3. '
           'One distinct shared W0 CowRest head passed5/5source CPU residual gates and independent six-system replay. Its private exact-v1 run on yasharkhiabanian is active and has entered native DATA on twoT4; actual native candidate cost pending. Three unique W0 controllers own backup/collection/independent review. Goal active/unachieved.')
    for name in ['FILTERED_NATIVE_CONTINUATION_20261118.json','FILTERED_NATIVE_WANG_EXECUTION_20261118.json']:
        path=R/'research'/name;doc=read(path)
        doc['stage_before_CowHorse_terminal_and_CowRest_launch']={key:doc.get(key) for key in ['stage','current_stage','active_controllers','remote_running_jobs','next_actions','next_priorities']}
        for old in doc.get('active_controllers',[]):
            if old.get('pid') in [13972,19280,21384]:
                terminal=dict(old,terminal=True,exit_code=0,outcome='Full exact K3 CowHorse native bank preserved and independently negative; do not restart.')
                doc.setdefault('terminal_controllers',[]).append(terminal)
        remotes=[dict(ref='yasharkhiabanian/w0-cowrest-533dfceaa9c9',version=1,status=observer['task_status'],deployment=receipt(D))]
        doc.update(updated_at=STAMP,current_stage=stage,stage=stage,project_active=True,accepted=False,
            active_controllers=controller_rows,remote_running_jobs=remotes,current_remote_jobs=remotes,
            next_actions=next_actions,next_priorities=next_actions,
            current_K3_CowHorse_native_result=k3_record,current_W0_CowRest_feature_direction=w0_record,
            current_W0_CowRest_native_execution=native_record,current_stage_measured_costs=costs,
            local_portal=receipt(portal_path))
        if 'portal' in doc:doc['portal']=receipt(portal_path)
        update_json_preserving_equal_lines(path,doc)
    changelog=R/'research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt'
    with changelog.open('ab') as stream:
        stream.write(('\n'+STAMP+' | Independently closed K3 CowHorse native R1 as negative: all370files/1080DATApaths/351referencearrays, J+5.0922%, accuracyMAE+0.5pp, ties8->10. Prior reference preserved; no unchangedR3. Published raw pooled/perclass humanSEM plots.\n'
            +STAMP+' | W0 distinct shared Cow-vs-rest rank-one residual fit:6Ridge systems once,5/5source gates, independent normal-equation/input replay. CPU association and mixed input action are not native fit acceptance. Model-only private exact-v1 yasharkhiabanian/w0-cowrest-533dfceaa9c9 submitted once; three unique existing controllers, no new rawhuman/residual upload. Local bootstrap/dispatch draft failures preserved and fixed before submission without refitting.\n'
            +STAMP+' | Portal11 now shows the reviewed K3 negative result and the actual W0 observer; HTTP200 checked, no extra remote polling. Byte-exact source/model/review/cost archive retained. Goal remains active and unachieved.\n').encode('utf8'))
    attr=R/'.gitattributes'
    additions=[f'research/reviews/{SCOPE}/** -text -whitespace',f'research/reproducibility_helpers/{SCOPE}/** -text -whitespace',
        'tools/*W0_CowRest*.py -text','tools/fit_shared_W0_cow_native_residual.py -text',
        'tools/research_portal_assets/k3_cowhorse_*.svg -text -whitespace',
        'research/W0_COW_REST_*.json -text','research/K3_COW_HORSE_FEATURE_NATIVE_RESULT_20261119.json -text']
    content=attr.read_bytes()
    with attr.open('ab') as stream:
        for line in additions:
            if line.encode() not in content:stream.write(('\n'+line+'\n').encode())
    summary=dict(status='sealed_already_completed_results_and_existing_run',archive_files=len(rows),archive=archive_pin,
        K3_result=k3_record,W0_local_review=w0_record,W0_native_execution=native_record,costs=costs,
        source_binding_pins_unchanged=True,new_submissions=0,new_fits=0,new_native_runs=0,accepted=False)
    write(P/'stage_seal_receipt_01.json',summary)
    print(json.dumps({key:summary[key] for key in ['status','archive_files','new_submissions','new_fits','new_native_runs','accepted']}))


if __name__=='__main__':
    main()
