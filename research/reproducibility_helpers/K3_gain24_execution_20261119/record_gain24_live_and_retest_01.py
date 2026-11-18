"""Preserve the submitted intervention, unique controllers and read-only retest."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O = B / 'output/filtered_wang_fit_20261118_01'
I = B / 'output/filtered_wang_fit_20261118_01_independent'
P = Path(__file__).resolve().parent
D = B / 'work/K3_gain24_R1_01/yasharkhiabanian/t11-gain24-7f6d2b8da15b/deployment.json'


def read(p):
    return json.loads(Path(p).read_bytes())


def pin(p):
    p = Path(p).resolve()
    raw = p.read_bytes()
    return dict(path=str(p), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def put(p, value):
    p = Path(p)
    with p.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return pin(p)


def replace(p, value):
    p = Path(p)
    tmp = p.with_name(p.name + '.gain24.pending')
    with tmp.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(tmp, p)


def main():
    now = datetime.now(timezone.utc).isoformat()
    doc = read(D)
    ref = doc['job']['kernel_slug']
    assert ref == 'yasharkhiabanian/t11-gain24-7f6d2b8da15b'
    assert doc['submission']['version_number'] == 1
    retest_path = O / 'YPK_read_only_retest_20261118_01.json'
    retest = read(retest_path)
    assert retest['status'] == 'read_only_retest_succeeded'
    assert retest['ref'] == ref and retest['exact_run']['status'] == 'RUNNING'
    observer_path = O / 'K3_gain24_observer_01/controller.json'
    finalizer_path = O / 'K3_gain24_finalizer_01/runtime.json'
    observer, finalizer = read(observer_path), read(finalizer_path)
    assert observer['pid'] == 23248 and observer['ref'] == ref
    assert finalizer['pid'] == 12824
    assert finalizer['status'] == 'waiting_for_preserved_exact_backup'
    controllers = [
        dict(pid=23248, session=36076, state=str(observer_path), role='unique_exact_v1_backup_observer'),
        dict(pid=12824, session=5827, state=str(finalizer_path),
             role='unique_terminal_CPU_collector_no_nested_numerical_slot',
             registration=pin(O / 'K3_gain24_finalization_plan_02.json'))]

    configuration_path = O / 'local_observer_portal_configuration_07.json'
    baseline_path = O / 'portal_baseline_timing_migration_06.json'
    for source, name in [(configuration_path, 'portal_configuration_before_gain24_01.json'),
                         (baseline_path, 'portal_baseline_before_gain24_01.json')]:
        target = P / name
        assert not target.exists()
        shutil.copyfile(source, target)
    configuration, baseline = read(configuration_path), read(baseline_path)
    assert ref not in [x['ref'] for x in configuration['jobs']]
    configuration['jobs'].append(dict(ref=ref, version=1, deployment=pin(D)))
    account = next(a for a in baseline['accounts'] if a['account'] == 'yasharkhiabanian')
    assert ref not in [x['ref'] for x in account['jobs']]
    quota = retest['quota_seconds']
    account['quota'] = dict(status='available', checked_at=retest['checked_at'],
                            total_hours=quota['total']/3600., used_hours=quota['used']/3600.,
                            remaining_hours=(quota['total']-quota['used'])/3600.,
                            reserved_hours=quota['reserved']/3600.,
                            source='official_Kaggle_account_API_readonly_retest', error='')
    account['jobs'].append(dict(id=doc['job']['job'], ref=ref, version=1,
        status='RUNNING', checked_at=retest['exact_run']['checked_at'], latest_only=False,
        url='https://www.kaggle.com/code/' + ref, source='Official exact-v1 API and retained worker log',
        phase='fresh_technical_gates', stage='CUDA probe passed on two T4; technical gates; no DATA cost yet',
        batches=dict(done=0, total=54, percent=0., source='retained_exact_worker_log'),
        gpu=dict(fresh=False, measured_at=None, age_seconds=None, devices=[]),
        artifacts=dict(verified_files=0, bytes=0, backup_complete=False), logs=[], error='', cli=None))
    baseline['updated_at'] = now
    baseline['current_scientific_stage'] = 'K3 shared gain correction running; native result pending. Neither task accepted.'
    replace(configuration_path, configuration)
    replace(baseline_path, baseline)

    review_dir = R / 'research/reviews/K3_gain24_execution_20261119'
    helper_dir = R / 'research/reproducibility_helpers/K3_gain24_execution_20261119'
    review_dir.mkdir(exist_ok=False)
    helper_dir.mkdir(exist_ok=False)
    copied = []
    def copy(source, target):
        source, target = Path(source), Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        assert source.read_bytes() == target.read_bytes()
        copied.append(dict(source=pin(source), archived=pin(target)))
    for source in sorted(P.rglob('*')):
        if source.is_file() and source.suffix in ('.py', '.json') and not source.name.startswith('portal_'):
            copy(source, helper_dir / source.relative_to(P))
    for source in [I/'review_K3_gain24_packet_01.py']:
        copy(source, helper_dir/source.name)
    receipts = [
        I/'K3_gain24_packet_review_01.json',
        O/'K3_gain24_CPU_fixture_01/technical_receipt.json',
        O/'K3_gain24_CPU_fixture_01_operational_01/runtime.json',
        O/'K3_gain24_finalization_plan_01.json',
        O/'K3_gain24_finalization_plan_02.json',
        O/'K3_gain24_expected_request_01.json',
        retest_path,
        D, D.with_name('local_preparation.json'),
        D.with_name('gain24_preparation_proof.json'),
        D.with_name('official_start_attestation.json'),
        D.with_name('fresh_gain24_admission_01.json')]
    for source in receipts:
        name = 'CPU_fixture_runtime.json' if source.name == 'runtime.json' else source.name
        copy(source, review_dir/name)
    copy(O/'K3_gain24_CPU_fixture_01/report.json', review_dir/'CPU_fixture_report.json')
    immutable = [pin(R/'tools'/name) for name in [
        'shared_half_gain24_native.py','shared_half_gain24_hosted_entry.py',
        'shared_half_gain24_fixture.py','prepare_shared_half_gain24.py',
        'collect_shared_half_gain24.py','watch_shared_half_gain24.py','finalize_shared_half_gain24.py']]
    manifest = put(review_dir/'preservation_manifest.json', dict(
        schema='gain24_source_and_execution_preservation_v1', recorded_at=now,
        files=copied, live_bound_sources=immutable, unique_human_or_weight_payloads_deleted=False))
    registry_path = R/'research/K3_SHARED_GAIN24_NATIVE_EXECUTION_20261119.json'
    registry = dict(schema='registered_K3_shared_gain24_native_execution_v1', updated_at=now,
        accepted=False, ref=ref, version=1, url='https://www.kaggle.com/code/'+ref,
        deployment=pin(D), official_start_attestation=pin(D.with_name('official_start_attestation.json')),
        independent_local_packet=pin(I/'K3_gain24_packet_review_01.json'),
        CPU_fixture_receipt=pin(O/'K3_gain24_CPU_fixture_01/technical_receipt.json'),
        retest=pin(retest_path), preservation=manifest, active_controllers=controllers,
        intervention=dict(same_base_half_head_in_both_DATA_arms=True,
            same_tauE_ms=24., full_images_per_arm=540, actual_repeats=1, DATA_batches=54,
            nominal_control_batches=4, per_role_shared_log_gains=doc['request']['class_gain_spec_by_role'],
            effective_input_weights_changed=True, original_technical_anchors_unchanged=True,
            no_per_image_weights_or_classifier_probability_input=True,
            method='One bounded zero-sum feedback correction from independently reviewed signed native choice biases; not a measured gradient or GP optimum.'),
        current_evidence=dict(official_status=retest['exact_run'], CUDA_toolchain_probe_both_T4_passed=True,
            full_native_fixture_gates_pending=True, DATA_cost_not_yet_published=True,
            runtime_GPU_utilization_not_established_by_Running_or_assignment=True),
        finalizer_schema_intake_failure_preserved=pin(P/'finalizer_schema_intake_failure_01.json'),
        corrected_finalization_registration=pin(O/'K3_gain24_finalization_plan_02.json'),
        submissions_performed_for_this_registered_intervention=1, automatic_next_submissions=0,
        previous_tau24_failed_guards_preserved=True,
        GPU_actual_cost_pending=True, prior_costs_not_reset=True,
        W0_conservative_control_status='Producer screen negative; independent review pending; no GPU promotion.',
        portal=dict(url='http://127.0.0.1:8766/?view=live',pid=14072,session=46234,
                    exact_job_added_to_hot_reload_configuration=True, additional_portal_API_calls=0))
    put(registry_path, registry)
    stage = 'K3 bounded shared-gain correction private exact-v1 RUNNING on yasharkhiabanian; CUDA12.8.93 probe passed on both T4, fresh technical gates, no DATA score yet. Unique backup and terminal collection active. W0 conserved Cup/Pear producer control negative, independent review pending. Both tasks unaccepted.'
    actions = [
        'Observe only existing YPK exact-v1 job through PID23248/session36076; preserve every published output. Do not submit a duplicate.',
        'PID12824/session5827 waits for COMPLETE and full preserved backup, then collects once using corrected registration02. Preserve schema01 preexecution failure; no source/physics changes.',
        'After the full native bank, independently replay raw identities, six CPU/CUDA cases, all540 paths/arm, prior tau24 reference arrays, costs and all separate guards before any R3 decision.',
        'Independently review the negative W0 conserved Cup/Pear control before inference; no unchanged negative rerun or grid. Audit exact-current W0 parameter scope for one justified next action.',
        'Neither lower R1 cost nor Running proves acceptance. Preserve separate HHaccuracy/DT, five choice guards, matched R3, full actualR10/zero-DATA/postlock C1 requirements and all historical costs.']
    for name in ['FILTERED_NATIVE_CONTINUATION_20261118.json','FILTERED_NATIVE_WANG_EXECUTION_20261118.json']:
        path = R/'research'/name
        current = read(path)
        current['stage_before_gain24_submission'] = {k:current.get(k) for k in
            ['updated_at','current_stage','stage','active_controllers','remote_running_jobs','next_actions']}
        current.update(updated_at=now, current_stage=stage, active_controllers=controllers,
                       remote_running_jobs=[dict(ref=ref,version=1,status='RUNNING',
                           checked_at=retest['exact_run']['checked_at'],observer=str(observer_path))],
                       current_K3_gain24_execution=pin(registry_path), next_actions=actions, accepted=False)
        if name.endswith('EXECUTION_20261118.json'):
            current['stage'] = stage
        replace(path,current)
    with (R/'research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt').open('a',encoding='utf8',newline='\n') as stream:
        stream.write('\n'+now+' | New bounded K3 shared class-strength correction submitted once on yasharkhiabanian/t11-gain24-7f6d2b8da15b private exact-v1. Same half-head and tauE24 in both DATA arms; only declared shared zero-sum log gains differ. 18 focused tests, six CPU fixture cases/eight isolated replicas, independent concrete packet/source/rate review passed. Official source/privacy/GPU/T4 verified. Read-only retest passed: RUNNING, CUDA12.8.93 probe on both T4; technical gates, no DATA cost yet. Backup PID23248/session36076; terminal collector PID12824/session5827. Registration01 schema typo preserved; registration02 validated before unique startup, no model change or numerical retry. Portal hot reload includes exact job. All prior costs/failed guards retained; neither task accepted.\n')
    print(json.dumps(dict(status='recorded', registry=pin(registry_path), preservation=manifest,
                          archived_files=len(copied), submissions=0, portal_API_calls=0)))


if __name__ == '__main__':
    main()
