"""OwnTRAIN reporting for independently choice-qualified native time constants.

Reuse the exact same positive-head R3 reference calibration, without refitting.
Only measured, control-eligible new native candidates are fitted. An observation
timeout leaves the worker intact and prevents new workers from being dispatched.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.bounded_native_reporting import calibrate
from behavioral.research.pooled_protocol import training_signature
from tools.screen_time_scale_choices import bind,bound,context_inputs,stream_map,load_rows
from tools.kaggle_parallel_vision import write_json


def prepared_inputs(policy_path,choices_path,review_path):
    policy_path,choices_path,review_path=map(Path,(policy_path,choices_path,review_path))
    policy,choices,proof=read(policy_path),read(choices_path),read(review_path)
    for name,digest in policy['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Prospective reporter source changed')
    if (proof['status']!='verified' or proof['producer_report']!=bind(choices_path)
            or choices['registration']!=policy['choice_registration']
            or proof['registration']!=policy['choice_registration']):
        raise ValueError('Independently verified ownTRAIN choice gates must precede fitting')
    reg,jobs,fold,train,reference,ref,streams=context_inputs(policy['choice_registration']['path'])
    if policy['primary_confidence']!='M1' or policy['confidence_fit_scale']!=100.:
        raise ValueError('Preselected primary family/scale cannot change')
    family=bound(policy['original_M1_family_selection'])
    if family['selected']!='M1' or family['training_signature']!=fold['train_signature']:
        raise ValueError('Original ownTRAIN M1 selection is required')
    if bound(policy['original_M1_TRAIN_review'])['status']!='verified':
        raise ValueError('Original family selection lacks independent proof')
    cached=policy['reference_positive_reporter']
    cached_result=bound(cached['result']);cached_review=bound(cached['independent_TRAIN_review'])
    old_ledger=bound(cached_review['ledger']);old_reg=bound(old_ledger['registration'])
    old_choice=bound(old_reg['choice_screen'])
    old_case=next(c for c in old_choice['cases'] if c['candidate']['id']==reg['reference_candidate_id'])
    selected=next(c for c in cached_review['checked'] if c['arm']=='candidate')
    for name in ('time_histogram','M0','M1'):bound(cached[name])
    if (cached_review['status']!='verified' or selected['status']!='verified'
            or selected['result']!=cached['result'] or cached_result['status']!='TRAIN_calibration_locked'
            or old_case['candidate_endpoint']!=bind(reference['endpoint_path'])
            or old_case['pilot_TRAIN_signature']!=training_signature(train)
            or old_reg['original_M1_family_selection']!=policy['original_M1_family_selection']
            or cached_result['native_paths']!=405 or cached_result['human_TRAIN_rows']!=2700):
        raise ValueError('Cached reference reporter must have byte-exact same native/TRAIN/family support')
    expected=set(reg['candidate_ids'])
    if {c['candidate']['id'] for c in choices['cases']}!=expected or len(choices['cases'])!=4:
        raise ValueError('All registered scientific outcomes must be preserved')
    eligible=[];native={}
    for case in choices['cases']:
        name=case['candidate']['id']
        reviewed=next(v for v in proof['checked'] if v['candidate_id']==name)
        passed=bool(case['eligible_for_matched_TRAIN_observer_calibration'])
        if passed!=reviewed['eligible_for_matched_TRAIN_observer_calibration']:
            raise ValueError('Independent eligibility differs')
        if not passed:continue
        if not case['native_controls_eligible'] or not all(case['choice_guards'].values()):
            raise ValueError('A reporter cannot rescue failed native choice/control gates')
        rows=load_rows(dict(endpoint_path=case['candidate_endpoint']['path'],endpoint_sha256=case['candidate_endpoint']['sha256']))
        if (case['reference_endpoint']!=bind(reference['endpoint_path'])
                or case['pilot_TRAIN_signature']!=training_signature(train)
                or stream_map(rows,reference['image_indices'])!=streams):
            raise ValueError('Native/model/seed/slot/stimulus support changed')
        eligible.append(name);native[name]=rows
    return policy,choices,proof,fold,train,reference,ref,eligible,native


def worker(plan_path,candidate):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path)
    for name,digest in plan['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Bound fitting/review source changed')
    policy,_,_,fold,train,_,_,eligible,native=prepared_inputs(
        plan['policy']['path'],plan['choices']['path'],plan['choice_TRAIN_review']['path'])
    if candidate not in eligible or candidate not in plan['eligible_ids']:
        raise ValueError('Only independently qualified ownTRAIN points may be fitted')
    root=Path(plan['output']);start=time.monotonic()
    def progress(value):
        if time.monotonic()-start>policy['worker_watchdog_seconds']:
            raise TimeoutError('Reporter operational watchdog; preserve attempt')
        record=dict(value,candidate=candidate,pid=os.getpid(),elapsed_seconds=time.monotonic()-start)
        write_json(root/(candidate+'_progress.json'),record)
        print('TIME_SCALE_OBSERVER '+json.dumps(record),flush=True)
    progress(dict(phase='worker_started'))
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        result=calibrate(train,native[candidate],fold,root/candidate,
                         policy['attempt_watchdogs_seconds'],progress)
    progress(dict(phase='TRAIN_attempt_terminal',status=result['status']))
    return result


def checked_cost_chain(path,ancestor):
    current=bind(path);seen=set()
    for _ in range(256):
        if current==ancestor:return bind(path)
        key=current['path'],current['sha256']
        if key in seen:raise ValueError('Cost-ledger cycle')
        seen.add(key);value=bound(current)
        current=value.get('previous') or value.get('prior_costs')
        if not current:break
    raise ValueError('Latest cost ledger must retain the prospective policy cost chain')


def run(policy_path,choices_path,review_path,output,prior_costs):
    policy_path,choices_path,review_path,output=map(lambda p:Path(p).resolve(),
                                                (policy_path,choices_path,review_path,output))
    if output.exists():raise FileExistsError('Inspect an existing live/terminal fitter; never duplicate it')
    policy,choices,proof,fold,train,reference,ref,eligible,_=prepared_inputs(policy_path,choices_path,review_path)
    charged_previous=checked_cost_chain(prior_costs,policy['prior_costs'])
    if shutil.disk_usage(ROOT).free<50*1024**2+512*1024**2:
        raise OSError('Scientific output and save reserve take priority')
    output.mkdir(parents=True)
    source_names=('tools/fit_time_scale_observers.py','tools/review_time_scale_observers.py',
        'behavioral/research/bounded_native_reporting.py','tools/screen_time_scale_choices.py',
        'tools/review_time_scale_choices.py','tools/review_bounded_native_observers.py')
    plan=dict(schema='prospective_measured_time_scale_observer_attempts_v29',policy=bind(policy_path),
        choices=bind(choices_path),choice_TRAIN_review=bind(review_path),output=str(output),
        eligible_ids=eligible,reference_reporter=policy['reference_positive_reporter'],
        reference_native_endpoint=bind(reference['endpoint_path']),
        pilot_TRAIN_signature=training_signature(train),maximum_fit_processes=2,threads_per_process=1,
        source_sha256={n:sha(ROOT/n) for n in source_names},reference_refitted=False,
        charged_previous_costs=charged_previous,held_evaluation_performed=False)
    write_json(output/'plan.json',plan)
    controller=dict(status='running_TRAIN_only',pid=os.getpid(),plan=bind(output/'plan.json'),
        started_at=datetime.now(timezone.utc).isoformat(),goal_complete=False)
    attempts=[];running={};queue=list(eligible);blocked=False
    def save():
        controller.update(remaining_ids=queue,active_workers=[dict(candidate=n,pid=x['process'].pid,
            started_at=x['started_at']) for n,x in running.items()],completed_attempts=len(attempts))
        write_json(output/'controller.json',controller)
    save()
    while queue or running:
        while queue and len(running)<2 and not blocked:
            name=queue.pop(0);log=output/(name+'.log');stream=log.open('x',encoding='utf-8')
            command=[sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--candidate',name]
            child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            item=dict(process=child,stream=stream,log=log,start=time.monotonic(),
                started_at=datetime.now(timezone.utc).isoformat(),command=command)
            running[name]=item
            write_json(output/(name+'_process.json'),dict(pid=child.pid,command=command,started_at=item['started_at']))
            save()
        for name,item in list(running.items()):
            code=item['process'].poll()
            if code is None:
                if time.monotonic()-item['start']>policy['worker_watchdog_seconds']+60:
                    # A timeout is not termination. Keep the exact worker alive,
                    # stop dispatch and expose handles for subsequent observation.
                    blocked=True
                    controller.update(status='worker_status_unresolved_do_not_duplicate',
                        unresolved_candidate=name,unresolved_pid=item['process'].pid)
                continue
            item['stream'].close();path=output/name/'TRAIN_result.json'
            result=read(path) if path.is_file() else {}
            attempts.append(dict(candidate=name,returncode=code,result=bind(path) if path.is_file() else None,
                status=result.get('status','failed_before_result'),actual_process_seconds=result.get('actual_process_seconds'),
                charged_wall_seconds=time.monotonic()-item['start'],log=bind(item['log'])))
            running.pop(name);save()
        if blocked:
            save()
            # No assumption about children follows parent return; the controller
            # explicitly records every untouched live handle and unscheduled point.
            break
        if running:time.sleep(.25)
    status=('worker_status_unresolved_do_not_duplicate' if blocked else
            'TRAIN_attempts_terminal' if eligible else 'TRAIN_no_choice_qualified_points')
    ledger=dict(schema='measured_time_scale_M1_TRAIN_attempt_ledger_v29',status=status,
        plan=bind(output/'plan.json'),policy=bind(policy_path),attempts=attempts,eligible_ids=eligible,
        reference_reporter_reused=policy['reference_positive_reporter'],reference_refitted=False,
        unfinished_workers=[dict(candidate=n,pid=x['process'].pid,log=str(x['log'])) for n,x in running.items()],
        unscheduled_ids=queue,prior_costs=charged_previous,all_prior_costs_retained=True,
        actual_process_seconds_lower_bound=sum(a['actual_process_seconds'] or 0 for a in attempts),
        missing_process_costs_not_zero=[a['candidate'] for a in attempts if a['actual_process_seconds'] is None],
        independent_TRAIN_review_required=True,held_evaluation_performed=False,
        human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',ledger)
    controller.update(status=status,ledger=bind(output/'outer_ledger.json'));save()
    return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy',type=Path);p.add_argument('--choices',type=Path)
    p.add_argument('--TRAIN-review',type=Path,dest='review');p.add_argument('--output',type=Path)
    p.add_argument('--prior-costs',type=Path)
    p.add_argument('--worker-plan',type=Path);p.add_argument('--candidate')
    a=p.parse_args()
    if not a.worker_plan and any(v is None for v in (a.policy,a.choices,a.review,a.output,a.prior_costs)):
        p.error('A new attempt requires policy, choices, TRAIN-review, output and latest prior-costs')
    r=worker(a.worker_plan,a.candidate) if a.worker_plan else run(a.policy,a.choices,a.review,a.output,a.prior_costs)
    print(json.dumps(dict(status=r['status'])))
    raise SystemExit(0 if r['status'] in ('TRAIN_calibration_locked','TRAIN_attempts_terminal','TRAIN_no_choice_qualified_points') else 2)
