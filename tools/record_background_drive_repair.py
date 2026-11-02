"""Record a verified technical repair; never submit, fit, pause or complete a goal."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, sha
from tools.kaggle_parallel_vision import write_json


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def main(failure_review, preparation):
    failure_review, preparation = Path(failure_review).resolve(), Path(preparation).resolve()
    review, prep = read(failure_review), read(preparation)
    output = ROOT/'research/BACKGROUND_DRIVE_REPAIR_20261102.json'
    if output.exists():
        raise FileExistsError('Do not repeat a sealed operational transition')
    assert review['status'] == 'reviewed_technical_failure_repair_verified_not_resubmitted'
    assert prep['status'] == 'prepared_awaiting_explicit_retry_approval'
    assert review['published_payloads_rehashed'] and review['published_files'] == 524
    assert review['new_fits'] == prep['new_human_fits'] == 0
    work = preparation.parent
    header = read(work/'pre_submission_review_01.json')
    assert header['status'] == 'passed_exact_repaired_headers_and_immutable_sources'
    assert header['jobs_manifest_sha256'] == sha(prep['jobs'])
    assert all(j['retry_approval_required'] for j in header['jobs'])
    state = read(prep['state']); jobs = read(prep['jobs'])['jobs']
    assert len(jobs) == 2 and all(j['preflight']['ok'] for j in state['jobs'].values())
    assert not any(j.get('version_number') or j.get('submitted_at') for j in state['jobs'].values())
    old_run = Path(review['terminal_state']['path']).parent.parent
    for item in review['jobs']:
        assert item['real_saved_payload_repair_verified'] and not item['complete_bank']
    now = datetime.now(timezone.utc).isoformat()
    next_action = ('Await explicit user approval for exactly the two prepared corrected notebooks. '
        'No automatic retry. On approval recheck live quota, submit once, preserve all outputs and '
        'independently verify the complete native bank before the already bounded ownTRAIN selector. '
        'Keep failed partial paths out of the comparison; never count repeated old streams as extra neural repeats.')
    record = dict(schema='prepared_native_background_serialization_repair_v1', status='ready_awaiting_explicit_user_retry_approval',
        recorded_at=now, failure_review=binding(failure_review), preparation=binding(preparation),
        jobs_manifest=binding(prep['jobs']), pre_submission_review=binding(work/'pre_submission_review_01.json'),
        local_preflight=binding(ROOT.parent/'work/pooled_human_fit_20261101/background_drive_repaired_preflight_01.json'),
        state_path=prep['state'], retry_approval_granted=False, new_remote_jobs=0, new_fits=0,
        repair='Use the existing numeric serializer before comparing nested Brian raster output with the flat saved reference.',
        numerical_and_sensory_code_changed=False, full_neurons_per_replica=2000,
        fixed_SNN_connector_seed_slots_and_native_plan=True, actual_parameter_values=[.975, 1.025],
        tasks=[dict(task=j['tasks'][0], account=j['account'], profile=j['profile'], ref=j['kernel_slug'],
                    source_sha256=j['bundle_sha256'], batches=len(j['native_plan']['batches']),
                    noisy_images_per_condition=j['native_plan']['coverage']['noisy_images'],
                    changed_source_files=j['technical_repair']['changed_source_files']) for j in jobs],
        prior_costs_retained=review['retained_cost_snapshot'],
        retained_local_fit_seconds=review['retained_local_fit_seconds'], local_final_reserve_seconds_per_task=35.,
        tests=dict(passed=25, failed=0, observed_output='25 passed in 4.43s',
                   folder=str(ROOT.parent/'work/pooled_human_fit_20261101/background_drive_repair_tests_02')),
        old_partial_paths_preserved_but_not_included_in_complete_bank=True,
        next_action=next_action, human_fit_accepted=False, goal_complete=False,
        source_sha256=sha(__file__))
    write_json(output, record)
    for name in ('GOAL_EXECUTION_20261101.json', 'HUMAN_FIT_GOAL_20261101.json',
                 'BACKGROUND_DRIVE_EXECUTION_20261102.json', 'GOAL_APPROACH_COVERAGE_20261101.json'):
        (old_run/'failure_review_01'/('before_repair_'+name)).write_bytes((ROOT/'research'/name).read_bytes())
    execution = read(ROOT/'research/BACKGROUND_DRIVE_EXECUTION_20261102.json')
    terminal = read(review['terminal_state']['path'])
    for item in execution['jobs']:
        actual = next(v for v in terminal['jobs'].values() if v['ref'] == item['ref'])
        item.update(status=actual['status'], checked_at=actual['checked_at'])
    execution.update(status='failed_preserved_serialization_repair_prepared_not_submitted', updated_at=now,
        terminal_deployment=review['terminal_state'], failure_review=binding(failure_review),
        published_files=review['published_files'], actual_new_image_paths_available={j['task']:j['available_completed_image_paths'] for j in review['jobs']},
        complete_native_bank=False, local_fit_started=False, active_jobs=0,
        retained_cost_snapshot=review['retained_cost_snapshot'], repair=binding(output),
        new_human_fits=0, human_fit_accepted=False, goal_complete=False)
    write_json(old_run/'execution_02.json', execution)
    write_json(ROOT/'research/BACKGROUND_DRIVE_EXECUTION_20261102.json', execution)
    goal = read(ROOT/'research/HUMAN_FIT_GOAL_20261101.json')
    goal.update(schema='pooled_human_fit_goal_v19', revision=19, revision_date=now, updated_at=now,
        revision_summary='Native jobs ended on an output-container comparison error. All524published files rehashed; actual CUDA fixtures/replays/control responses verified and minimal repair prepared. No automatic retry or acceptance change.',
        background_drive_execution=binding(old_run/'execution_02.json'), background_drive_repair=binding(output),
        current_stage=3, next_action=next_action)
    goal['stages'][2]['status'] = 'native_technical_repair_ready_awaiting_explicit_retry_approval'
    goal['budgets'].update(latest_retained_gpu_costs=review['retained_cost_snapshot'],
        latest_local_retained_seconds=review['retained_local_fit_seconds'],
        execution_status='Two scientific background jobs terminal ERROR and preserved; no native or numerical process active; corrected notebooks not submitted.')
    goal['goal_api']['display_note'] = 'Goal ACTIVE; revision19 preserves all25200original observations, endpoint acceptance, carried charges and finalR10 requirements. Technical retry not authorized.'
    readable = ROOT/'research/HUMAN_FIT_GOAL_FINAL_FA.txt'
    with readable.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write('\n\nبازبینی۱۹ — '+now+'\n')
        stream.write('دو اجرای زمینه به‌دلیل تفاوت قالب خروجی اسپایک در کنترل اثر پارامتر متوقف شدند؛ این خطای مقایسه بود، نه شاهد شکست مدار یا بهبود برازش. همهٔ۵۲۴فایل دوباره هش‌سنجی شدند. کنترل‌های CPU/CUDA، بازپخش واقعی و کنترل‌های موجودِ ضریب۰٫۹۷۵ بررسی شدند. فقط۲۰مسیر تصویری چهارکلاسه موجود است و بانک کامل یا برازش تازه محسوب نمی‌شود.\n')
        stream.write('اصلاح فقط تبدیل قالب عددی پیش از مقایسه است؛ معادلات،۲۰۰۰نورون،SNN،اتصال،برنامهٔ ورودی و seed/slot عوض نشده‌اند. دو نوت‌بوک اصلاح‌شده آماده و پیش‌بررسی شدند؛ طبق قید عدم retry خودکار، ارسالشان منتظر تأیید صریح کاربر است. هزینهٔ دو شکست حفظ شده و بودجهٔ محلی/ذخیرهٔ۳۵ثانیه‌ای هر مسئله تغییر نکرده است. همهٔمعیارهای پذیرش و تأیید R10 هدف باقی‌اند.\n')
    goal['readable_definition_sha256'] = sha(readable)
    write_json(ROOT/'research/HUMAN_FIT_GOAL_20261101.json', goal)
    active = read(ROOT/'research/GOAL_EXECUTION_20261101.json')
    active.update(updated_at=now, status='native_failure_repaired_awaiting_explicit_retry_approval',
        current_execution=binding(old_run/'execution_02.json'), jobs=execution['jobs'], active_jobs=0,
        local_fit_started=False, held_outcomes_evaluated=False, active_fitting_processes=0,
        active_finalization_controller=None,
        completed_finalization_controller=dict(pid=7520, exec_session_id=23473, process_live=False, exit_code=1,
            status='stopped_with_issue_preservation_complete', path=str(old_run/'parameter_controller.json'), checked_at=now),
        retained_gpu_costs=review['retained_cost_snapshot'], background_drive_repair=binding(output),
        prepared_retry_jobs_manifest=binding(prep['jobs']), next_action=next_action,
        progress_audit=dict(previous_goal_turn='Progress: reviewed best plots and verified both exact-v1 jobs had ended ERROR; no new fit claimed.',
            current_goal_turn='Progress: independently rehashed524payloads, replayed actual CPU/CUDA and device proofs, reproduced and fixed the real raster-container failure, verified controls/effect and25tests, preserved failed charges, prepared two corrected notebooks without submission.'))
    write_json(ROOT/'research/GOAL_EXECUTION_20261101.json', active)
    coverage = read(ROOT/'research/GOAL_APPROACH_COVERAGE_20261101.json')
    coverage.update(updated_at=now, target_goal_revision=19, background_drive_repair=binding(output),
        scheduling='No tracked native/fitting worker active; two corrected notebooks prepared, explicit retry approval pending.',
        execution_summary='Technical native background failure independently reviewed; human fit criteria still unmet.')
    write_json(ROOT/'research/GOAL_APPROACH_COVERAGE_20261101.json', coverage)
    continuation = ROOT.parent/'work/iterative_human_fit/20261031t201300z/continuation.json'
    data = read(continuation); section = data['current_pooled_human_fit_goal_20261101']
    section.update(status='active_technical_repair_ready_waiting_retry_approval', updated_at=now, last_checked_at=now,
        revision=19, goal_revision=19, active_jobs=0, active_cpu_fit_session=None,
        next_action=next_action, current_goal_turn_classification='progress', previous_goal_turn_classification='progress',
        current_goal_turn_progress=active['progress_audit']['current_goal_turn'],
        retained_gpu_costs=review['retained_cost_snapshot'], local_remaining_seconds=review['retained_local_fit_seconds'],
        retained_local_fit_seconds=review['retained_local_fit_seconds'],
        goal_definition=binding(ROOT/'research/HUMAN_FIT_GOAL_20261101.json'),
        goal_execution=binding(ROOT/'research/GOAL_EXECUTION_20261101.json'),
        definition_sha256=sha(ROOT/'research/HUMAN_FIT_GOAL_20261101.json'),
        goal_definition_sha256=sha(ROOT/'research/HUMAN_FIT_GOAL_20261101.json'),
        approach_coverage_sha256=sha(ROOT/'research/GOAL_APPROACH_COVERAGE_20261101.json'),
        readable_definition_sha256=sha(readable))
    section.setdefault('background_drive', {}).update(status=active['status'], active_jobs=0, controller_process_live=False,
        failure_review=binding(failure_review), repair=binding(output), repaired_jobs_manifest=binding(prep['jobs']),
        repaired_deployment=prep['state'], retry_approval_granted=False, next_action=next_action)
    write_json(continuation, data)
    print(__import__('json').dumps(dict(status=record['status'], review=str(output), new_remote_jobs=0,
                                      goal_status=goal['status'], goal_complete=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--failure-review', type=Path, required=True)
    parser.add_argument('--preparation', type=Path, required=True)
    args = parser.parse_args(); main(args.failure_review, args.preparation)
