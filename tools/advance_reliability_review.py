"""Advance live project records to the sealed completed scientific review."""
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.record_input_reliability_review import BASE,WORK,binding,read,sha,native


def write(path,value):
    path=Path(path)
    temp=path.with_name(path.name+'.review-update.tmp')
    with open(native(temp),'w',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    temp.replace(path)


def main():
    report=ROOT/'research/INPUT_RELIABILITY_REVIEW_20261102.json';review=read(report)
    assert review['status']=='reviewed_not_accepted_branch_closed'
    assert review['all_published_payload_hashes_rechecked'] and review['published_files']==1562
    now=datetime.now(timezone.utc).isoformat()
    names=['HUMAN_FIT_GOAL_20261101.json','GOAL_EXECUTION_20261101.json',
           'INPUT_RELIABILITY_EXECUTION_20261102.json','GOAL_APPROACH_COVERAGE_20261101.json']
    for name in names:
        original=ROOT/'research'/name;backup=WORK/('before_completed_review_'+name)
        if backup.exists():raise FileExistsError('Never repeat this state transition: '+str(backup))
        backup.write_bytes(original.read_bytes())
    execution=read(ROOT/'research/INPUT_RELIABILITY_EXECUTION_20261102.json')
    for job in execution['jobs']:job['status']='COMPLETE'
    execution.update(updated_at=now,status='complete_preserved_reviewed_not_accepted',
        terminal_deployment=binding(WORK/'terminal_deployment_01.json'),scientific_review=binding(report),
        native_bank=binding(WORK/'verified_01/comparison.json'),
        local_fit=binding(BASE/'input_reliability_fit_01/outer_ledger.json'),
        human_comparison=binding(BASE/'input_reliability_comparison_01/comparison.json'),
        retained_local_fit_seconds=review['retained_local_fit_seconds'],new_human_fits=2,
        reused_observer_mappings=40,actual_native_proofs_still_required=False,
        files_preserved=1562,actual_new_native_paths=2520,human_fit_accepted=False,
        all_available_outputs_preserved=True,branch_expansion=False)
    write(WORK/'execution_02.json',execution)
    write(ROOT/'research/INPUT_RELIABILITY_EXECUTION_20261102.json',execution)
    next_action=('Close the weak temporal/absolute-noise branch. Audit current-identity intrinsic parameter coverage and '
        'implement one hypothesis-driven background-drive sensitivity/control block before any further model search. '
        'Reuse existing finite-native-sampling forecast; do not repeat bootstraps, earlier grids or completed fits. '
        'Preserve 35s/task final calibration reserve and all charged costs.')
    goal=read(ROOT/'research/HUMAN_FIT_GOAL_20261101.json')
    goal.update(schema='pooled_human_fit_goal_v17',revision=17,revision_date=now,updated_at=now,
        revision_summary='All four sensory-reliability conditions completed and preserved; sparse ownTRAIN fits independently replayed. Limited improvement closes this branch; current-model intrinsic coverage audit precedes one new controlled block.',
        current_input_reliability_execution=binding(WORK/'execution_02.json'),input_reliability_review=binding(report),
        retained_local_fit_seconds=review['retained_local_fit_seconds'],current_stage=3,next_action=next_action)
    goal['stages'][2]['status']='completed_input_reliability_review_next_intrinsic_coverage'
    goal['stages'][2]['latest_review']=binding(report)
    goal['budgets'].update(latest_local_retained_seconds=review['retained_local_fit_seconds'],
        latest_retained_gpu_costs=review['retained_cost_snapshot'],execution_status='All tracked exact-v1 jobs terminal and preserved; no active fitting process.')
    goal['goal_api']['display_note']='Goal ACTIVE; revision17 retains original success requirements, actual costs and user removal of old GPU caps. No accepted human fit.'
    readable=ROOT/'research/HUMAN_FIT_GOAL_FINAL_FA.txt'
    with readable.open('a',encoding='utf-8',newline='\n') as f:
        f.write('\n\nبازبینی۱۷ — '+now+'\n')
        f.write('هر۴اجرای ورودی تمام و۱۵۶۲فایل با خواندن دوبارهٔ محتوا هش‌سنجی شدند؛۲۵۲۰مسیر واقعی تازه و وزن‌های ثابت تأیید شدند. ۴۲نگاشت گزارش شامل۴۰نگاشت مرجعِ بازاستفاده‌شده و۲برازش تازه، با انتخاب مستقل TRAIN بررسی شدند.\n')
        f.write('سه‌کلاسه فقط در۱fold منبع تصویر ramp را انتخاب کرد؛ بهبود خطای مشترک نسبت به مرجع همانR1 حدود۱٫۳۱درصد است. چهارکلاسه بهبود ندارد؛ بهترین نتایج قبلی عوض نشدند. این شاخهٔ ورودی گسترش نمی‌یابد و معیار پذیرش انتخاب‌ها هنوز رد است.\n')
        f.write('گام بعد: ممیزی پوشش پارامترهای واقعی همان هویت فعلی و سپس یک کنترل محدودِ شدت زمینهٔ ونگ، بدون بازآموزی SNN/اتصال یا تکرار جست‌وجوی پیشین. بررسی دقت R1از فایل برنامه‌ریزی قبلی بازاستفاده شود. بودجه محلی سه‌کلاسه۹۶٫۵۶۳ وچهارکلاسه۴۹٫۸۴۹ثانیه است؛۳۵ثانیهٔ هرمسئله برای کالیبراسیون نهایی محفوظ می‌ماند. هدف و۲۵٬۲۰۰مشاهده و معیارهای پذیرش تغییر نکرده‌اند.\n')
    goal['readable_definition_sha256']=sha(readable)
    write(ROOT/'research/HUMAN_FIT_GOAL_20261101.json',goal)
    active=read(ROOT/'research/GOAL_EXECUTION_20261101.json')
    active.update(updated_at=now,status='input_reliability_reviewed_next_intrinsic_coverage',
        current_execution=binding(WORK/'execution_02.json'),jobs=execution['jobs'],active_jobs=0,
        local_fit_started=True,held_outcomes_evaluated=True,active_fitting_processes=0,
        retained_local_fit_seconds=review['retained_local_fit_seconds'],
        local_fitting_output=str(BASE/'input_reliability_fit_01'),local_comparison=str(BASE/'input_reliability_comparison_01'),
        scientific_review=binding(report),retained_gpu_costs=review['retained_cost_snapshot'],next_action=next_action,
        active_finalization_controller=None,
        completed_finalization_controller=dict(pid=17296,exec_session_id=6663,process_live=False,
            status='exited_successfully_report_independently_reviewed',path=str(WORK/'parameter_controller.json'),checked_at=now))
    active['progress_audit']={'previous_goal_turn':'No new numerical work: best saved results and plots inspected for the user.',
        'current_goal_turn':'Progress: all1562payload/weight hashes independently rechecked, four native conditions and20ownTRAIN contexts reviewed; scientific decision, carried costs and terminal state persisted; sparse dashboard counts fixed.'}
    write(ROOT/'research/GOAL_EXECUTION_20261101.json',active)
    coverage=read(ROOT/'research/GOAL_APPROACH_COVERAGE_20261101.json')
    coverage.update(updated_at=now,target_goal_revision=17,
        execution_summary='Current R10 and four sensory-reliability R1 tests fully preserved/reviewed, no accepted fit. Weak input branch closed; intrinsic coverage audit next.',
        scheduling='All tracked GPU jobs and numerical workers terminal; no new remote job submitted by this transition.',
        input_reliability_review=binding(report))
    coverage['ordered_priorities'][2]['status']='active_failure_driven_intrinsic_coverage_audit'
    write(ROOT/'research/GOAL_APPROACH_COVERAGE_20261101.json',coverage)
    continuation=ROOT.parent/'work/iterative_human_fit/20261031t201300z/continuation.json'
    data=read(continuation);section=data['current_pooled_human_fit_goal_20261101']
    section.update(status='active_after_completed_input_reliability_review',updated_at=now,last_checked_at=now,
        goal_revision=17,revision=17,active_jobs=0,active_cpu_fit_session=None,
        retained_local_fit_seconds=review['retained_local_fit_seconds'],local_remaining_seconds=review['retained_local_fit_seconds'],
        retained_gpu_costs=review['retained_cost_snapshot'],next_action=next_action,
        goal_definition=binding(ROOT/'research/HUMAN_FIT_GOAL_20261101.json'),
        goal_execution=binding(ROOT/'research/GOAL_EXECUTION_20261101.json'),
        definition_sha256=sha(ROOT/'research/HUMAN_FIT_GOAL_20261101.json'),
        readable_definition_sha256=sha(readable),goal_definition_sha256=sha(ROOT/'research/HUMAN_FIT_GOAL_20261101.json'),
        approach_coverage_sha256=sha(ROOT/'research/GOAL_APPROACH_COVERAGE_20261101.json'),
        current_goal_turn_classification='progress',previous_goal_turn_classification='no_progress_display_only',
        current_goal_turn_progress=active['progress_audit']['current_goal_turn'])
    link=section['input_reliability']
    link.update(execution=binding(WORK/'execution_02.json'),all_outputs_preserved=True,native_bank_verified=True,
        CPU_fit_not_started=False,scientific_review=binding(report),controller_process_live=False,
        controller_terminal_status='report_ready_and_scientifically_reviewed',held_outcomes_evaluated=True,
        published_files=1562,native_paths=2520)
    link.pop('controller_live_verified_at',None)
    section['last_remote_statuses']={j['ref']:'COMPLETE' for j in execution['jobs']}
    write(continuation,data)
    print(json.dumps(dict(status='authoritative_state_advanced',revision=17,active_jobs=0,next_action=next_action)))


if __name__=='__main__':main()
