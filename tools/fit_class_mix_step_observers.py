"""At most two matched TRAIN-only reporters after independent native choice gates."""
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
from tools.nmda_charge_image_api import read,bind,sha
from tools.screen_class_mix_step_native import inputs,bound
from behavioral.research.nmda_charge_reporting import calibrate
from tools.kaggle_parallel_vision import write_json


def prepared(policy_path,choices_path,review_path):
    policy=read(policy_path);choices=read(choices_path);proof=read(review_path)
    if (proof['status']!='verified' or proof['producer']!=bind(choices_path)
            or proof['registration']!=policy['choice_policy'] or choices['registration']!=policy['choice_policy']
            or proof['native_bank']!=choices['native_bank']):
        raise ValueError('Independent exact native-step choice review required')
    if (policy['primary_confidence']!='M1' or policy['max_fit_processes']!=2
            or bind(policy['choice_policy']['path'])!=policy['choice_policy']):
        raise ValueError('Original reporting freedom/choice policy changed')
    for name,digest in policy['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered observer source changed: '+name)
    producers={c['id']:c for c in choices['cases']}
    reviews={c['id']:c for c in proof['cases']}
    expected={'K4-native-mix-step-p'+str(i) for i in range(3)}
    if (set(producers)!=expected or set(reviews)!=expected or len(choices['cases'])!=3
            or len(proof['cases'])!=3 or choices['scope']!=proof['scope']):
        raise ValueError('Every registered native point must be preserved and reviewed')
    qualified=[]
    for name in sorted(producers):
        p,r=producers[name],reviews[name]
        guards=p.get('choice_guards',{})
        if (set(guards)!=set(('choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction'))
                or any(type(v) is not bool for v in guards.values()) or guards!=r['choice_guards']):
            raise ValueError('Original five independently reviewed choice guards required')
        if (type(p['native_controls_eligible']) is not bool
                or p['native_controls_eligible'] is not choices['scope']['native_controls_eligible'][name]):
            raise ValueError('Native control eligibility differs from verified scope')
        eligible=p['native_controls_eligible'] is True and all(guards.values())
        if (p['eligible_for_matched_TRAIN_observer_calibration'] is not eligible
                or r['eligible_for_matched_TRAIN_observer_calibration'] is not eligible):
            raise ValueError('Native choice feasibility changed after review')
        if eligible:qualified.append(name)
    if not qualified:
        raise ValueError('No choice-qualified point: no observer rescue or human target reconstruction')
    reg,bank,fold,train,native,entries,scope=inputs(policy['choice_policy']['path'],choices['native_bank']['path'])
    if scope!=choices['scope']:
        raise ValueError('Exact source0 TRAIN support, streams or scope changed')
    wrapped=dict(choices,cases=[])
    cells={'K4_W100':dict(task='4class')};rows={'K4_W100':native['reference']};eligible=[]
    for name in sorted(producers):
        cell='K4_STEP'+name.rsplit('p',1)[1]
        cells[cell]=dict(task='4class');rows[cell]=native[name]
        accepted=name in qualified
        if accepted:eligible.append(cell)
        wrapped['cases'].append(dict(cell=cell,reference_cell='K4_W100',
            eligible_for_matched_TRAIN_observer_calibration=accepted,
            native_controls_eligible=producers[name]['native_controls_eligible'],
            choice_guards=producers[name]['choice_guards']))
    needed=['K4_W100',*eligible]
    contexts={'4class':dict(fold=fold,train=train,pilot_TRAIN_signature=scope['pilot_TRAIN_signature'])}
    return policy,wrapped,proof,cells,rows,contexts,eligible,needed


def verify_cached_positive(policy,rows,contexts):
    from tools.review_time_scale_observers import verify_one
    old_policy=read(ROOT/'research/WANG_TIME_SCALE_OBSERVER_POLICY_20261103_v29.json')
    cached=old_policy['reference_positive_reporter']
    for name in ('result','time_histogram','M0','M1','independent_TRAIN_review'):bound(cached[name])
    c=contexts['3class']
    proof=verify_one(cached['folder'],cached['result'],c['train'],rows['K3_H100'],c['fold'])
    return cached,proof


def worker(plan_path,cell):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path)
    for name,h in plan['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Bound observer/reviewer source changed')
    policy,_,_,cells,rows,contexts,eligible,needed=prepared(plan['policy']['path'],plan['choices']['path'],plan['choice_review']['path'])
    if cell not in plan['fit_cells'] or cell not in needed:raise ValueError('Only registered qualified or matched-reference cells may fit')
    task=cells[cell]['task'];context=contexts[task];output=Path(plan['output']);tick=time.monotonic()
    def progress(value):
        if time.monotonic()-tick>policy['worker_watchdog_seconds']:raise TimeoutError('Operational reporter watchdog')
        record=dict(value,cell=cell,task=task,pid=os.getpid(),elapsed_seconds=time.monotonic()-tick)
        write_json(output/(cell+'_progress.json'),record);print('CLASS_MIX_STEP_OBSERVER '+json.dumps(record),flush=True)
    progress(dict(phase='worker_started'))
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        result=calibrate(context['train'],rows[cell],int(task[0]),context['fold'],output/cell,policy['attempt_watchdogs_seconds'],progress)
    progress(dict(phase='attempt_terminal',status=result['status']));return result


def run(policy_path,choices_path,review_path,output,prior_costs):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Inspect an existing live/terminal fit; never duplicate')
    policy,choices,proof,cells,rows,contexts,eligible,needed=prepared(policy_path,choices_path,review_path)
    from tools.fit_time_scale_observers import checked_cost_chain
    charged_previous=checked_cost_chain(prior_costs,policy['prior_local_costs'])
    output.mkdir(parents=True);cached=None
    if 'K3_H100' in needed:
        cached,replay=verify_cached_positive(policy,rows,contexts)
        write_json(output/'cached_K3_H100_TRAIN_verification.json',replay)
    fit_cells=[c for c in needed if c!='K3_H100']
    names=('tools/fit_class_mix_step_observers.py','tools/review_class_mix_step_observers.py',
        'tools/screen_class_mix_step_native.py','tools/review_class_mix_step_native.py',
        'behavioral/research/nmda_charge_reporting.py','tools/review_time_scale_observers.py',
        'tools/review_wang_bo_observers.py','tools/review_mean_confidence_transfer.py')
    plan=dict(schema='matched_native_mix_step_R3_TRAIN_reporter_attempts_v29',policy=bind(policy_path),choices=bind(choices_path),
        choice_review=bind(review_path),output=str(output),eligible_candidate_cells=eligible,needed_cells=needed,fit_cells=fit_cells,
        cached_K3_H100=cached,maximum_fit_processes=2,threads_per_process=1,
        source_sha256={n:sha(ROOT/n) for n in names},prior_costs=charged_previous,held_human_outcomes_used=False)
    write_json(output/'plan.json',plan)
    status=dict(status='running_TRAIN_only',pid=os.getpid(),plan=bind(output/'plan.json'),active_workers=[],goal_complete=False)
    queue=list(fit_cells);running={};attempts=[];unresolved=False
    def save():
        status.update(remaining_cells=queue,completed_attempts=len(attempts),active_workers=[dict(cell=n,pid=x['process'].pid) for n,x in running.items()])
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
            attempts.append(dict(cell=name,returncode=code,result=bind(path) if path.exists() else None,
                status=result.get('status','failed_before_result'),actual_process_seconds=result.get('actual_process_seconds'),
                charged_wall_seconds=time.monotonic()-item['start'],log=bind(item['log'])))
            del running[name];save()
        if unresolved:break
        if running:time.sleep(.25)
    terminal='worker_status_unresolved_do_not_duplicate' if unresolved else ('TRAIN_attempts_terminal' if fit_cells else 'TRAIN_no_choice_qualified_candidates')
    ledger=dict(schema='matched_native_mix_step_TRAIN_reporting_ledger_v29',status=terminal,plan=bind(output/'plan.json'),attempts=attempts,
        unfinished_workers=[dict(cell=n,pid=x['process'].pid) for n,x in running.items()],unscheduled_cells=queue,
        cached_K3_H100_reused=cached,all_prior_costs_retained=True,previous=charged_previous,
        actual_process_seconds_lower_bound=sum(a['actual_process_seconds'] or 0 for a in attempts),
        missing_process_costs_not_zero=[a['cell'] for a in attempts if a['actual_process_seconds'] is None],
        held_human_outcomes_used=False,human_fit_accepted=False,best_replaced=False,goal_complete=False)
    write_json(output/'outer_ledger.json',ledger);status.update(status=terminal,ledger=bind(output/'outer_ledger.json'));save()
    return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker-plan',type=Path);p.add_argument('--cell')
    for name in ('policy','choices','review','output','prior-costs'):p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    if a.worker_plan:r=worker(a.worker_plan,a.cell)
    else:r=run(a.policy,a.choices,a.review,a.output,a.prior_costs)
    print(json.dumps(dict(status=r['status'])))
