"""Save reviewed negatives, exact corrective execution and reproducible sources."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O = B / 'output/filtered_wang_fit_20261118_01'
I = B / 'output/filtered_wang_fit_20261118_01_independent'
P = Path(__file__).resolve().parent
D = B / 'work/W0_native_feedback_R1_owner04/yasharkhiabanian/w0-feedback-49a5b95f7961/deployment.json'

def read(path):
    return json.loads(Path(path).read_bytes())

def pin(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))

def put(path, value, fresh=False):
    path = Path(path)
    if fresh:
        with path.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    else:
        temp = path.with_suffix('.record-pending.json')
        with temp.open('w', encoding='utf8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        temp.replace(path)
    return pin(path)

def main():
    now = datetime.now(timezone.utc).isoformat()
    kp = O / 'K3_gain24_independent_review_01/report.json'
    cp = O / 'W0_conserved_CupPear_independent_review_01/report.json'
    fp = O / 'W0_native_feedback_failed_owner_review_01/report.json'
    lp = O / 'W0_native_feedback_independent_review_01/report.json'
    kr, cr, failure, dual = map(read, [kp, cp, fp, lp])
    assert kr['status'] == cr['status'] == dual['status'] == 'passed'
    assert kr['DATA_paths'] == 1080 and kr['files_rehashed'] == 370
    assert kr['reduction_J_percent'] < 0 and not kr['both_dual_reference_R1_point_screens_passed']
    assert not cr['opportunity_screen_passed'] and cr['full_images'] == 720
    assert failure['actual_terminal_status'] == 'ERROR' and failure['fresh_native_DATA_paths'] == 0
    assert failure['all_available_published_logs_preserved']
    doc = read(D)
    observer_path = O / 'W0_native_feedback_observer_02/controller.json'
    finalizer_path = O / 'W0_native_feedback_finalizer_02/runtime.json'
    observer, finalizer = read(observer_path), read(finalizer_path)
    ref = doc['job']['kernel_slug']
    assert ref == 'yasharkhiabanian/w0-feedback-49a5b95f7961'
    assert doc['submission']['version_number'] == 1 and observer['ref'] == ref
    assert observer['pid'] == 26152 and finalizer['pid'] == 25224
    inv_path = D.parent / 'artifact_inventory' / (doc['job']['job'] + '.json')
    inventory = read(inv_path)
    manifest_path = Path(inventory['live_log_backup']['manifest_path'])
    logs = read(manifest_path)
    assert logs['ref'] == ref and logs['version_number'] == 1
    progress, gpu = [], []
    for event in logs.get('events', []):
        for line in event.get('data', '').splitlines():
            for prefix, output in [('WANG_PROGRESS ', progress), ('VISION_GPU ', gpu)]:
                if line.startswith(prefix):
                    record = json.loads(line[len(prefix):])
                    assert record['ref'] == ref and record['version_number'] == 1
                    output.append(record)
    live_log = manifest_path.with_name('live-kernel.log')
    assert 'CUDA_TOOLCHAIN_PROBE_OK' in live_log.read_text(encoding='utf8')
    evidence = put(O / 'YPK_W0_actual_runtime_retest_01.json', dict(
        schema='exact_YPK_W0_corrective_runtime_observation_v1', checked_at=now,
        deployment=pin(D), observer=pin(observer_path), observed_exact_status=observer['task_status'],
        official_start_attestation=pin(D.with_name('official_start_attestation.json')),
        retained_log=pin(live_log), retained_event_manifest=pin(manifest_path),
        CUDA_toolchain_probe_passed_both_distinct_T4=True,
        latest_native_progress=progress[-1] if progress else None,
        latest_actual_nvidia_smi=gpu[-1] if gpu else None,
        utilization_claim_requires_timestamped_active_sample=True,
        Running_or_hardware_assignment_is_not_native_progress=True,
        scientific_improvement_not_yet_independently_established=True, accepted=False), fresh=True)

    review_dir = R / 'research/reviews/native_feedback_20261119'
    helper_dir = R / 'research/reproducibility_helpers/native_feedback_20261119'
    review_dir.mkdir(exist_ok=False)
    helper_dir.mkdir(exist_ok=False)
    copied = []

    def copy(source, target):
        source, target = Path(source), Path(target)
        raw = source.read_bytes()
        assert len(raw) < 250000, source
        assert not re.search(rb'KGA' + rb'T_[a-fA-F0-9]{24,}', raw), 'Credential-like string must remain outside Git'
        assert not source.name.startswith('private_'), 'Human-conditioned private arrays stay local'
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(raw)
        assert target.read_bytes() == raw
        copied.append(dict(source=pin(source), archived=pin(target)))

    for directory in [P, B / 'work/W0_conserved_CupPear_01']:
        for source in sorted(directory.iterdir()):
            if source.is_file() and source.suffix in ('.py', '.json'):
                copy(source, helper_dir / directory.name / source.name)
    for name in [
        'review_W0_native_feedback_01.py', 'review_W0_feedback_packet_01.py',
        'review_W0_feedback_new_owner_packet_02.py', 'review_W0_feedback_YPK_packet_03.py',
        'review_W0_conserved_CupPear_01.py', 'collect_K3_gain24_bootstrap_recovery_01.py',
        'review_actual_K3_gain24_R1_01.py', 'localize_actual_K3_gain24_R1_01.py']:
        copy(I / name, helper_dir / 'independent' / name)
    gp = B / 'work/K3_gain24_native_preparation_01'
    for name in ['diagnose_bootstrap_failure_01.py', 'prepare_independent_gain24_review_01.py',
                 'prepare_gain24_localization_01.py']:
        copy(gp / name, helper_dir / 'K3_gain24' / name)
    small_reports = [kp, cp, fp, lp,
        O / 'W0_conserved_CupPear_control_01/report.json',
        O / 'W0_native_feedback_proposal_01/report.json',
        O / 'W0_native_feedback_packet_review_01/report.json',
        O / 'W0_native_feedback_new_owner_packet_review_02/report.json',
        O / 'W0_native_feedback_YPK_packet_review_03/report.json',
        O / 'K3_gain24_collector_recovery_01/report.json',
        O / 'K3_gain24_collector_recovery_01/recovery_scope.json',
        O / 'K3_gain24_collector_recovery_01/native_review_01/verified_bank.json',
        O / 'K3_gain24_change_localization_01/report.json',
        O / 'K3_gain24_observer_01/terminal_inventory.json',
        O / 'K3_gain24_finalizer_01/runtime.json',
        O / 'K3_gain24_finalizer_01/collect.log',
        gp / 'bootstrap_failure_diagnosis_01.json', gp / 'bootstrap_diff_01.txt',
        gp / 'bootstrap_recovery_registration_01.json',
        gp / 'independent_review_registration_01.json', gp / 'change_localization_registration_01.json',
        O / 'W0_native_feedback_finalization_plan_01.json',
        O / 'W0_native_feedback_finalization_plan_02.json', Path(evidence['path'])]
    for source in small_reports:
        relative = source.relative_to(O) if source.is_relative_to(O) else Path('K3_preparation') / source.name
        copy(source, review_dir / relative)
    for number in range(1, 5):
        source = O / f'W0_native_feedback_dispatch_{number:02d}/runtime.json'
        copy(source, review_dir / f'dispatch{number:02d}_runtime.json')
    for tag, path in [('corrective_owner04', D)]:
        for name in ['deployment.json', 'local_preparation.json', 'official_start_attestation.json',
                     'fresh_feedback_admission_01.json']:
            copy(path.with_name(name), review_dir / tag / name)
    # The immutable failure report indexes every original failure artifact. Copy
    # the published log explicitly; its original remains in the terminal backup.
    failed_logs = list((B / 'work/W0_native_feedback_R1_owner03').rglob('published-kernel.log'))
    assert len(failed_logs) == 1
    copy(failed_logs[0], review_dir / 'failed_owner03/published-kernel.log')
    sources = [R / 'tools' / name for name in [
        'w0_native_feedback_contract.py', 'w0_native_feedback_hosted_entry.py',
        'w0_native_feedback_gpu.py', 'collect_w0_native_feedback.py',
        'watch_w0_native_feedback.py', 'watch_w0_native_feedback_free_owner03.py',
        'watch_w0_native_feedback_free_owner04.py', 'finalize_w0_native_feedback.py']]
    manifest = put(review_dir / 'preservation_manifest.json', dict(
        schema='reviewed_feedback_sources_results_preservation_v1', recorded_at=now,
        files=copied, current_bound_sources=[pin(path) for path in sources],
        private_human_sensitivity_and_changed_image_payloads_remain_local=True,
        unique_payloads_deleted=False, original_failure_sources_and_outputs_unchanged=True), fresh=True)
    kregistry = put(R / 'research/K3_SHARED_GAIN24_NATIVE_REVIEW_20261119.json', dict(
        schema='independently_reviewed_K3_gain24_native_result_v1', updated_at=now,
        status='completed_scientific_negative', review=pin(kp), preservation=manifest,
        raw_localization=pin(O / 'K3_gain24_change_localization_01/report.json'),
        images_per_arm=540, actual_repeats=1, DATA_paths=1080, preserved_files=370,
        J_reduction_percent=kr['reduction_J_percent'], reference=kr['reference'],
        candidate=kr['candidate'], comparisons=kr['comparisons'],
        unchanged_negative_vector_will_not_be_retried=True, promoted_to_R3=False,
        native_device_seconds=kr['native_device_seconds'], cost_ledger=kr['cost_ledger'],
        accepted=False, final_identity_locked=False), fresh=True)
    cregistry = put(R / 'research/W0_CONSERVED_CUPPEAR_REVIEW_20261119.json', dict(
        schema='independently_reviewed_W0_conserved_evidence_control_v1', updated_at=now,
        review=pin(cp), producer=pin(O / 'W0_conserved_CupPear_control_01/report.json'),
        preservation=manifest, opportunity_screen_passed=False, promoted_to_GPU=False,
        total_input_mass_preservation_does_not_prevent_Cow_overtaking=True,
        full_images=720, human_rows=14324, control_and_review_CPU_seconds=3.515625,
        no_claim_about_unmeasured_native_accuracy=True, accepted=False), fresh=True)
    controllers = [
        dict(pid=26152, session=50685, state=str(observer_path), role='unique_exact_v1_backup_observer'),
        dict(pid=25224, launcher_pid=23156, session=57846, state=str(finalizer_path),
             registration=pin(O / 'W0_native_feedback_finalization_plan_02.json'),
             role='unique_terminal_collector_waiting_without_numerical_slot')]
    wregistry = put(R / 'research/W0_NATIVE_FEEDBACK_EXECUTION_20261119.json', dict(
        schema='W0_measured_sensitivity_feedback_corrective_execution_v1', updated_at=now,
        ref=ref, version=1, deployment=pin(D), study=pin(P / 'native_study_registration_04.json'),
        proposal_review=pin(lp), packet_review=pin(O / 'W0_native_feedback_YPK_packet_review_03/report.json'),
        preservation=manifest, runtime_evidence=evidence, active_controllers=controllers,
        failed_owner_review=pin(fp), failed_owner_waiters_stopped_after_command_verification=True,
        scientific_point_unchanged_across_technical_owner_retry=True,
        proposal_method='One bounded finite-difference constrained LP from five actual class-gain points; not a measured new native gain or a GP optimum.',
        predicted_J_not_actual=dual['predicted_J_not_actual'],
        actual_native_improvement=None, costs_not_reset=True, actual_billed_wall_seconds=None,
        accepted=False, final_identity_locked=False), fresh=True)
    health = put(R / 'research/NATIVE_GPU_ACCOUNT_HEALTH_20261119.json', dict(
        schema='project_specific_evidence_based_GPU_account_health_v1', updated_at=now,
        mehrdaddolatabadi=dict(status='exclude_until_actual_runtime_repaired',
            two_runs_missing_nvidia_smi=True, failure=pin(fp),
            quota_and_requested_GPU_metadata_did_not_establish_actual_GPU=True),
        yasharkhiabanian=dict(status='actual_two_T4_probe_passed', current_ref=ref,
            evidence=evidence, actual_primary_DATA_score_pending=True),
        shared_credentials_changed=False, unrelated_jobs_stopped=False), fresh=True)

    configuration_path = O / 'local_observer_portal_configuration_07.json'
    baseline_path = O / 'portal_baseline_timing_migration_06.json'
    config, baseline = read(configuration_path), read(baseline_path)
    shutil.copyfile(configuration_path, review_dir / 'portal_configuration_before_feedback.json')
    shutil.copyfile(baseline_path, review_dir / 'portal_baseline_before_feedback.json')
    assert ref not in [row['ref'] for row in config['jobs']]
    config['jobs'].append(dict(ref=ref, version=1, deployment=pin(D)))
    account = next(row for row in baseline['accounts'] if row['account'] == 'yasharkhiabanian')
    assert ref not in [row['ref'] for row in account['jobs']]
    account['jobs'].append(dict(id=doc['job']['job'], ref=ref, version=1,
        status=observer['task_status'], checked_at=observer['checked_at'], latest_only=False,
        url='https://www.kaggle.com/code/' + ref, source='Retained exact-version official status and worker log',
        phase=progress[-1]['phase'] if progress else None,
        stage='Both T4 CUDA probes passed; native measurement and cost pending.',
        batches=dict(done=0, total=72, percent=0., source='exact_worker_log'),
        gpu=dict(fresh=False, measured_at=None, devices=[]),
        artifacts=dict(verified_files=0, backup_complete=False), logs=[], error='', cli=None))
    gain_ref = 'yasharkhiabanian/t11-gain24-7f6d2b8da15b'
    gain_row = next(row for row in account['jobs'] if row['ref'] == gain_ref)
    gain_row['scientific_review'] = dict(review=pin(kp), accepted=False,
        J_reduction_percent=kr['reduction_J_percent'], all_five_choice_guards_passed=False)
    baseline.update(updated_at=now, current_scientific_stage='K3 shared-gain correction independently negative; W0 measured-sensitivity proposal running on actual two-T4 owner. Both tasks unaccepted.')
    put(configuration_path, config)
    put(baseline_path, baseline)
    stage = ('K3 gain24 full native R1 independently reviewed: J worsened12.7626%, accuracy and bias worse; no promotion. '
        'W0 conserved Cup/Pear input control independently negative. One measured-sensitivity W0 NMDA/shared-gain proposal '
        'is RUNNING on yasharkhiabanian private exact-v1 after preserving the prior owner missing-GPU failure. '
        'Actual distinct two-T4 CUDA probes passed; primary DATA and new cost pending. Neither task accepted.')
    actions = [
        'Monitor only YPK w0-feedback-49a5b95f7961 exact-v1 through existing PID26152/session50685; never duplicate it. Preserve all published outputs and logs.',
        'Existing PID25224/session57846 waits for COMPLETE and full backup, then collects exactly once with frozen plan02. Independently review raw coverage, original reference replay, actual cost and all five guards before any promotion.',
        'Do not repeat the negative K3 marginal-bias gain vector or the negative W0 conservative Cup/Pear control. K3 next step requires measured circuit sensitivity or a demonstrated conditional input bottleneck.',
        'The W0 LP is a proposal from actual old sensitivities; no predicted gain counts as measured improvement. Keep true R3, final single identity/R10, zero-DATA controls and postlock C1 requirements.',
        'Do not reuse the failed mehrdad GPU runtime merely because quota or T4 metadata is available. All historical charges and scientific failures remain preserved.']
    for name in ['FILTERED_NATIVE_CONTINUATION_20261118.json', 'FILTERED_NATIVE_WANG_EXECUTION_20261118.json']:
        path = R / 'research' / name
        current = read(path)
        current['stage_before_reviewed_feedback'] = {key:current.get(key) for key in
            ['updated_at', 'current_stage', 'stage', 'active_controllers', 'remote_running_jobs', 'next_actions']}
        current.update(updated_at=now, stage=stage, current_stage=stage, active_controllers=controllers,
            remote_running_jobs=[dict(ref=ref, version=1, status=observer['task_status'], checked_at=observer['checked_at'], observer=str(observer_path))],
            current_K3_gain24_result=kregistry, W0_conserved_CupPear_result=cregistry,
            current_W0_measured_sensitivity_execution=wregistry, GPU_account_health=health,
            next_actions=actions, project_active=True, accepted=False)
        put(path, current)
    with (R / 'research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt').open('a', encoding='utf8', newline='\n') as stream:
        stream.write('\n' + now + ' | K3 gain24 COMPLETE:370 files/1080 DATA paths independently audited; J1.2056938 to1.3595717, accuracyMAE9.8189 to11.0721pp and maxbias worse. No R3/promotion. Bootstrap intake failed only on report[recommended] versus report.get(recommended); exact single-accessor recovery retained all numerical/source guards and original failure. W0 mass-conserving Cup/Pear control independently negative, no GPU promotion. New one-point W0 NMDA/shared-gain proposal from five actual sensitivities certified by independent dual KKT replay (predicted gain is not a result). Admission failures and mehrdad missing-nvidia-smi terminal failure preserved. Unchanged scientific point submitted once on yasharkhiabanian/w0-feedback-49a5b95f7961 private exact-v1; actual CUDA12.8.93 probes passed on both distinct T4. Unique watcher26152/session50685 and terminal collector25224/session57846 validated/live. Portal hot reload added exact run with zero extra API calls. All previous costs retained; both tasks unaccepted.\n')
    attrs = R / '.gitattributes'
    with attrs.open('a', encoding='utf8', newline='\n') as stream:
        stream.write('\n# Preserve exact reviewed native-feedback source and report fingerprints.\n')
        stream.write('research/reviews/native_feedback_20261119/** -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n')
        stream.write('research/reproducibility_helpers/native_feedback_20261119/** -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n')
        for source in sources:
            stream.write(source.relative_to(R).as_posix() + ' -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n')
    print(json.dumps(dict(status='preserved_and_recorded', archived_files=len(copied),
        preservation=manifest, W0_execution=wregistry, K3_result=kregistry,
        portal_API_calls=0, submissions=0, actual_primary_DATA_cost_pending=True)))

if __name__ == '__main__':
    main()
