"""Equal-freedom task-specific ownTRAIN reports after independent native review.

Precision candidates require the original choice guards. Eligible recurrence
ablations receive descriptive matched reports even with inferior choices; that
never qualifies them for promotion or masks their choice failures.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.v30_native_behavior_inputs import read,bind,sha,bound,inputs,fit_cells
from behavioral.research.nmda_charge_reporting import calibrate
from tools.kaggle_parallel_vision import write_json


def prepared(policy_path,choices_path,review_path):
    policy,choices,proof=map(read,(policy_path,choices_path,review_path))
    if (proof['status']!='verified' or proof['producer']!=bind(choices_path)
            or choices['registration']!=bind(policy_path) or proof['registration']!=bind(policy_path)
            or choices['native_banks']!=proof['native_banks']):
        raise ValueError('Complete independent actual native choice review required first')
    if policy['primary_confidence']!='M1' or policy['max_fit_processes']!=2:
        raise ValueError('Same preselected reporting freedom is required')
    reg,banks,cells,rows,contexts=inputs(policy_path,choices['bank_root'])
    qualified,needed=fit_cells(choices['cases'],cells)
    if (qualified!=proof['qualified_precision_cells'] or qualified!=choices['qualified_precision_cells']
            or needed!=proof['needed_matched_reporter_cells'] or needed!=choices['needed_matched_reporter_cells']):
        raise ValueError('Promotion and descriptive ablation policies changed after choice outcomes')
    return policy,choices,proof,cells,rows,contexts,qualified,needed


def worker(plan_path,cell):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path)
    for name,digest in plan['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Bound worker/reviewer source changed')
    policy,_,_,cells,rows,contexts,_,needed=prepared(plan['policy']['path'],plan['choices']['path'],plan['choice_review']['path'])
    if cell not in needed or cell not in plan['fit_cells']:raise ValueError('Unregistered observer attempt')
    task=cells[cell]['task'];context=contexts[task];out=Path(plan['output']);tick=time.monotonic()
    def progress(value):
        if time.monotonic()-tick>policy['worker_watchdog_seconds']:raise TimeoutError('Operational observer watchdog')
        data=dict(value,cell=cell,task=task,pid=os.getpid(),elapsed_seconds=time.monotonic()-tick)
        write_json(out/(cell+'_progress.json'),data);print('GOAL30_OBSERVER '+json.dumps(data),flush=True)
    progress(dict(phase='worker_started'))
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        result=calibrate(context['train'],rows[cell],int(task[0]),context['fold'],out/cell,policy['attempt_watchdogs_seconds'],progress)
    progress(dict(phase='attempt_terminal',status=result['status']));return result


def run(policy_path,choices_path,review_path,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Inspect live/missing/terminal attempts before a fresh process; never duplicate')
    policy,choices,proof,cells,rows,contexts,qualified,needed=prepared(policy_path,choices_path,review_path)
    for spec in policy['prior_cost_ledgers']:bound(spec)
    output.mkdir(parents=True)
    plan=dict(schema='matched_precision_recurrence_ownTRAIN_observers_v30',policy=bind(policy_path),choices=bind(choices_path),
        choice_review=bind(review_path),output=str(output),fit_cells=needed,qualified_precision_cells=qualified,
        source_sha256=policy['source_sha256'],previous_cost_ledgers=policy['prior_cost_ledgers'],
        no_old_different_support_observer_reuse=True,maximum_fit_processes=2,threads_per_process=1,
        held_human_outcomes_read=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'plan.json',plan)
    status=dict(schema='finite_v30_ownTRAIN_observer_controller',status='running_TRAIN_only',pid=os.getpid(),
        command=sys.argv,plan=bind(output/'plan.json'),recurring_scheduler=False,goal_complete=False)
    queue=list(needed);running={};attempts=[];unresolved=False
    def save():
        status.update(remaining_cells=queue,completed_attempts=len(attempts),
            active_workers=[dict(cell=n,pid=x['process'].pid) for n,x in running.items()])
        write_json(output/'controller.json',status)
    save()
    while queue or running:
        while queue and len(running)<2 and not unresolved:
            name=queue.pop(0);log=output/(name+'.log');stream=log.open('x',encoding='utf-8')
            command=[sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--cell',name]
            process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            running[name]=dict(process=process,stream=stream,log=log,start=time.monotonic())
            write_json(output/(name+'_process.json'),dict(pid=process.pid,command=command));save()
        for name,item in list(running.items()):
            code=item['process'].poll()
            if code is None:
                if time.monotonic()-item['start']>policy['worker_watchdog_seconds']+60:
                    unresolved=True;status.update(status='worker_status_unresolved_do_not_duplicate',unresolved_pid=item['process'].pid)
                continue
            item['stream'].close();path=output/name/'TRAIN_result.json';result=read(path) if path.exists() else {}
            attempts.append(dict(cell=name,returncode=code,result=bind(path) if path.exists() else None,status=result.get('status','failed_before_result'),
                actual_process_seconds=result.get('actual_process_seconds'),charged_wall_seconds=time.monotonic()-item['start'],log=bind(item['log'])))
            del running[name];save()
        if unresolved:break
        if running:time.sleep(.25)
    terminal='worker_status_unresolved_do_not_duplicate' if unresolved else 'TRAIN_attempts_terminal'
    ledger=dict(schema='matched_precision_recurrence_reporting_ledger_v30',status=terminal,plan=bind(output/'plan.json'),attempts=attempts,
        unfinished_workers=[dict(cell=n,pid=x['process'].pid) for n,x in running.items()],unscheduled_cells=queue,
        previous_cost_ledgers=policy['prior_cost_ledgers'],all_prior_costs_retained=True,
        actual_process_seconds_lower_bound=sum(a['actual_process_seconds'] or 0 for a in attempts),
        missing_process_costs_not_zero=[a['cell'] for a in attempts if a['actual_process_seconds'] is None],
        numerical_ceiling=None,held_human_outcomes_read=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',ledger);status.update(status=terminal,ledger=bind(output/'outer_ledger.json'));save();return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker-plan',type=Path);p.add_argument('--cell')
    for n in ('policy','choices','review','output'):p.add_argument('--'+n,type=Path)
    a=p.parse_args();r=worker(a.worker_plan,a.cell) if a.worker_plan else run(a.policy,a.choices,a.review,a.output)
    print(json.dumps(dict(status=r['status'])))
