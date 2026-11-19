"""Preserve the exact retest, repaired execution and independent W0 result."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.util
import json
import re

B = Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R = Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O = B / 'output/filtered_wang_fit_20261118_01'
I = B / 'output/filtered_wang_fit_20261118_01_independent'
Q = B / 'work/K3_CowDog24_probe_preparation_01'
W = B / 'work/W0_trust_feedback_01'
REV = R / 'research/reviews/native_feedback_results_20261119_02'
HELP = R / 'research/reproducibility_helpers/native_feedback_results_20261119_02'


def pin(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main():
    assert not REV.exists() and not HELP.exists(), 'Preserve and reconcile existing seal'
    now = datetime.now(timezone.utc).isoformat()
    dpath = B / 'work/K3_cowdog24p_R1_01/yasharkhiabanian/t11-cowdog24p-7186ccf48ed9/deployment.json'
    deployment = read(dpath)
    ref = deployment['job']['kernel_slug']
    assert ref == 'yasharkhiabanian/t11-cowdog24p-7186ccf48ed9'
    assert deployment['submission']['version_number'] == 1
    watch_path = dpath.with_name('watch.json')
    watch = read(watch_path)
    assert watch['ref'] == ref and watch['version'] == 1
    inventory = read(Path(watch['inventory']))
    logpin = inventory['live_log_backup']['manifest_path']
    log = read(logpin)
    assert log['ref'] == ref and log['version_number'] == 1
    events = [line for event in log['events'] for line in event.get('data', '').splitlines()]
    progress = [json.loads(line[len('WANG_PROGRESS '):]) for line in events if line.startswith('WANG_PROGRESS ')]
    samples = [json.loads(line[len('VISION_GPU '):]) for line in events if line.startswith('VISION_GPU ')]
    assert progress and samples
    assert all(x['ref'] == ref and x['version_number'] == 1 for x in progress + samples)
    probe = any('CUDA_TOOLCHAIN_PROBE_OK' in line for line in events)
    simultaneous = [x for x in samples if len(x['gpus']) == 2 and all(g['utilization_percent'] > 0 for g in x['gpus'])]
    assert probe and simultaneous, 'Actual both-device runtime evidence required'
    w0report = O / 'W0_native_feedback_independent_native_review_01/report.json'
    report = read(w0report)
    assert report['status'] == 'passed' and report['files_rehashed'] == 402
    assert report['actual_R1_screen_qualified_for_paired_confirmation'] is False
    assert report['five_guards']['max_response_bias'] is False
    REV.mkdir(parents=True)
    HELP.mkdir(parents=True)
    manifest = []

    def copy(source, relative):
        source = Path(source)
        data = source.read_bytes()
        assert len(data) <= 350000, ('Compact records only', source)
        assert not re.search(rb'KGAT_[A-Za-z0-9]{16,}', data), 'Credential must never enter Git'
        target = R / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(data)
        assert pin(target)['sha256'] == pin(source)['sha256']
        manifest.append(dict(source=pin(source), repository_path=target.relative_to(R).as_posix(), sha256=pin(target)['sha256']))
        return pin(target)

    for root, prefix in [(Q, 'K3_preparation'), (W, 'W0_preparation')]:
        for source in sorted(root.iterdir()):
            if source.is_file() and source.suffix in ('.py', '.json', '.log', '.txt') and source.stat().st_size <= 350000:
                destination = HELP if source.suffix == '.py' else REV
                copy(source, destination.relative_to(R) / prefix / source.name)
    for source in [
        I/'review_actual_W0_feedback_R1_01.py', I/'review_actual_W0_feedback_R1_02.py',
        I/'review_K3_cowdog24_packet_01.py', I/'review_K3_cowdog24p_packet_01.py',
        I/'review_K3_cowdog24p_packet_02.py', I/'serve_reviewed_native_portal_06.py',
        Path(__file__),
    ]:
        if source.exists():
            copy(source, HELP.relative_to(R) / source.name)
    for source in [
        w0report, I/'K3_cowdog24_packet_review_01.json', I/'K3_cowdog24p_packet_review_02.json',
        O/'W0_native_feedback_finalizer_02/completion_record.json',
        O/'W0_native_feedback_finalizer_02/native_review_01/verified_bank.json',
        O/'W0_native_feedback_finalizer_02/native_review_01/cost_ledger.json',
        O/'W0_native_feedback_finalizer_02/native_review_01/feedback_collection_scope.json',
        O/'K3_cowdog24p_finalization_plan_01.json', O/'K3_cowdog24p_expected_request_01.json',
        O/'K3_cowdog24_finalizer_01/runtime.json',
    ]:
        if source.exists():
            relative = source.relative_to(O) if source.is_relative_to(O) else Path('independent')/source.name
            copy(source, REV.relative_to(R) / relative)
    for directory in ['exact_environment_diagnostic_01', 'exact_environment_diagnostic_02']:
        for source in sorted((Q/directory).glob('*.json')):
            copy(source, REV.relative_to(R) / directory / source.name)
        for invpath in sorted((Q/directory/'artifact_inventory').glob('*.json')):
            inv = read(invpath)
            assert inv['backup_complete'] and inv['session_status'] == 'COMPLETE'
            copy(invpath, REV.relative_to(R) / directory / 'inventory.json')
            for item in inv['files']:
                source = Path(item['local_path'])
                assert pin(source)['sha256'] == item['sha256']
                if source.stat().st_size <= 350000:
                    copy(source, REV.relative_to(R) / directory / 'published' / item['name'])
    failed = O/'K3_cowdog24_observer_01/terminal_inventory.json'
    failed_inventory = read(failed)
    assert failed_inventory['session_status'] == 'ERROR' and failed_inventory['backup_complete']
    assert failed_inventory['available_files'] == failed_inventory['downloaded_files'] == 5
    copy(failed, REV.relative_to(R) / 'K3_first_failed_run/inventory.json')
    for item in failed_inventory['files']:
        source = Path(item['local_path'])
        assert pin(source)['sha256'] == item['sha256']
        copy(source, REV.relative_to(R) / 'K3_first_failed_run/published' / item['name'])
    for source in [dpath, dpath.with_name('official_start_attestation.json'), watch_path,
                   O/'K3_cowdog24p_observer_01/controller.json',
                   O/'K3_cowdog24p_finalizer_01/runtime.json']:
        copy(source, REV.relative_to(R) / 'current_K3_runtime_snapshot' / source.name)
    evidence = dict(schema='K3_exact_v1_runtime_retest_20261119_v1', checked_at=now,
        deployment=pin(dpath), ref=ref, version=1, official_status=watch['status'],
        CUDA_12_8_93_two_distinct_T4_probe_passed=probe,
        last_native_progress=progress[-1], last_GPU_sample=samples[-1],
        simultaneous_nonzero_sample=simultaneous[-1],
        GPU_sample_is_timestamped_historical_measurement=True,
        DATA_started=any(x['phase']=='native_measurement' and x['batches_done']>0 for x in progress),
        source_log=pin(logpin), accepted=False, source_only_fix_no_numeric_model_change=True,
        snapshot_not_live_gpu_claim=True, no_new_submission_in_this_retest=True)
    save(REV/'K3_runtime_retest.json', evidence)

    baseline = read(O/'portal_baseline_timing_migration_06.json')
    config = read(O/'local_observer_portal_configuration_07.json')
    account = next(a for a in baseline['accounts'] if a['account'] == 'yasharkhiabanian')
    assert not any(row['ref'] == ref for row in account['jobs'])
    account['jobs'].append(dict(id=ref.split('/')[1], ref=ref, version=1,
        status=watch['status'], checked_at=watch['checked_at'], latest_only=False,
        url='https://www.kaggle.com/code/'+ref, source='Unique exact-v1 retained worker observer',
        phase=progress[-1]['phase'], stage='کنترل‌های اولیه مدار؛ CUDA روی هر دو T4 تأیید شد.',
        batches=dict(done=progress[-1]['batches_done'], total=54, percent=100*progress[-1]['batches_done']/54),
        gpu=dict(fresh=False, measured_at=samples[-1]['measured_at'], devices=samples[-1]['gpus']),
        artifacts=dict(verified_files=watch['downloaded_files'], backup_complete=watch['backup_complete']),
        logs=[], error='', cli=None))
    config['jobs'].append(dict(ref=ref, version=1, deployment=pin(dpath)))
    config['independently_reviewed_feedback_R1_jobs'] = [dict(ref='yasharkhiabanian/w0-feedback-49a5b95f7961', review=pin(w0report))]
    baseline['current_scientific_stage'] = 'K3 Cow/Dog identification retry entered real dual-T4 technical gates. W0 feedback fully reviewed, failed bias guard; neither task accepted.'
    baseline['updated_at'] = now
    save(O/'portal_baseline_cowdog24p_07.json', baseline)
    save(O/'local_observer_portal_configuration_08.json', config)
    spec = importlib.util.spec_from_file_location('_portal06_retest', I/'serve_reviewed_native_portal_06.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    refreshed = module.refresh(baseline, config, O/'API_coordination/gate.json')
    jobs = [row for a in refreshed['accounts'] for row in a.get('jobs', [])]
    current = next(row for row in jobs if row['ref'] == ref)
    completed = next(row for row in jobs if row['ref'] == 'yasharkhiabanian/w0-feedback-49a5b95f7961')
    assert current['status'] in ('RUNNING', 'COMPLETE') and current['batches']['total'] == 54
    assert completed['status'] == 'COMPLETE' and completed['batches']['done'] == 72
    assert completed['scientific_review']['failed_guards'] == ['max_response_bias']
    assert refreshed['feeds']['native_observer_transport']['portal_API_calls'] == 0
    save(REV/'portal_preflight.json', dict(checked_at=now, status='passed',
        K3_exact_job=current['ref'], K3_phase=current['phase'], K3_done=current['batches']['done'],
        W0_actual_full_coverage=True, W0_unqualified=True, extra_Kaggle_polls=0,
        source=pin(I/'serve_reviewed_native_portal_06.py'), accepted=False))
    save(REV/'preservation_manifest.json', dict(schema='compact_native_feedback_preservation_v1',
        generated_at=now, files=manifest, raw_human_rows_included=False,
        credentials_included=False, notebooks_and_large_arrays_remain_private_local=True,
        failed_attempts_preserved=True, exact_source_bytes=True, accepted=False))
    print(json.dumps(dict(status='sealed_and_portal_preflight_passed', compact_files=len(manifest),
        archive=str(REV), K3_phase=current['phase'], K3_done=current['batches']['done'])))


if __name__ == '__main__':
    main()
