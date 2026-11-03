"""Two matched own-TRAIN R3 observers, with no held outcomes or native rerun."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_n]='1'
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.bounded_native_reporting import calibrate
from tools.screen_native_aware_choices_repair01 import bind,bound,context_inputs,stream_map
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def inputs(reg):
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:
            raise ValueError('Registered observer source changed')
    report=bound(reg['choice_screen']);review=bound(reg['choice_TRAIN_review'])
    if review['status']!='verified' or review['producer_report']!=reg['choice_screen']:
        raise ValueError('Independent choice verification must precede calibration')
    eligible=[c for c in report['cases'] if c['eligible_for_matched_TRAIN_observer_calibration']]
    if len(eligible)!=1 or eligible[0]['candidate']['id']!=reg['candidate_id']:
        raise ValueError('Only the independently qualified ownTRAIN point may be calibrated')
    case=eligible[0]
    if not next(c for c in review['checked'] if c['candidate_id']==reg['candidate_id'])['eligible_for_matched_TRAIN_observer_calibration']:
        raise ValueError('Candidate not independently qualified')
    if report['registration']!=reg['choice_registration']:
        raise ValueError('Different original TRAIN scope')
    _,_,fold,train,reference,ref,physical=context_inputs(reg['choice_registration']['path'])
    if training_signature(train)!=case['pilot_TRAIN_signature']:
        raise ValueError('Original pilot membership changed')
    family=bound(reg['original_M1_family_selection'])
    if family['selected']!='M1' or family['training_signature']!=fold['train_signature']:
        raise ValueError('Use the previously ownTRAIN-selected M1 family, not held model selection')
    old_review=bound(reg['original_M1_TRAIN_review'])
    if old_review['status']!='verified':
        raise ValueError('Original confidence family needs an independent TRAIN review')
    if bind(reference['endpoint_path'])!=case['reference_endpoint']:
        raise ValueError('The exact measured H-R3 reference must be retained')
    candidate=case['candidate_endpoint']
    if sha(candidate['path'])!=candidate['sha256']:
        raise ValueError('Verified candidate paths changed')
    rows=read_native(candidate['path'])
    if stream_map(rows,case['image_indices'])!=physical:
        raise ValueError('Actual native seeds/slots or stimulus alignment changed')
    return case,fold,train,dict(reference=ref,candidate=rows)


def worker(plan_path,arm):
    from tools.cpu_fit_slots import reserve
    plan=read(plan_path);reg=bound(plan['registration']);case,fold,train,rows=inputs(reg)
    base=Path(plan['output']);folder=base/arm
    start=time.monotonic()
    def progress(value):
        if time.monotonic()-start>reg['worker_watchdog_seconds']:
            raise TimeoutError('Operational reporter watchdog; retain failed attempt')
        value=dict(value,arm=arm,pid=os.getpid(),elapsed_seconds=time.monotonic()-start)
        write_json(base/(arm+'_progress.json'),value)
        print('MATCHED_R3_OBSERVER '+json.dumps(value),flush=True)
    progress(dict(phase='matched_R3_observer_started'))
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        result=calibrate(train,rows[arm],fold,folder,reg['attempt_watchdogs_seconds'],progress)
    progress(dict(phase='TRAIN_calibration_terminal',status=result['status']))
    return result


def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():
        raise FileExistsError('Revalidate an existing attempt; never duplicate it')
    reg=read(registration);inputs(reg)
    if shutil.disk_usage(ROOT).free<reg['output_forecast_bytes']+reg['save_reserve_bytes']:
        raise OSError('Native outputs and save reserve take priority')
    output.mkdir(parents=True)
    plan=dict(registration=bind(registration),output=str(output),arms=['reference','candidate'],
              source_sha256=reg['source_sha256'],maximum_fit_processes=2,threads_per_process=1,
              held_evaluation_performed=False)
    write_json(output/'plan.json',plan)
    controller=dict(status='running_TRAIN_only',pid=os.getpid(),plan=bind(output/'plan.json'),
                    started_at=datetime.now(timezone.utc).isoformat(),goal_complete=False)
    write_json(output/'controller.json',controller)
    def one(arm):
        tick=time.monotonic();log=output/(arm+'.log')
        command=[sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--arm',arm]
        with log.open('x',encoding='utf-8') as stream:
            process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            write_json(output/(arm+'_process.json'),dict(pid=process.pid,command=command,started_at=datetime.now(timezone.utc).isoformat()))
            try:
                code=process.wait(timeout=reg['worker_watchdog_seconds']+60)
            except subprocess.TimeoutExpired:
                process.kill();process.wait();code=-1
        path=output/arm/'TRAIN_result.json';record=read(path) if path.is_file() else {}
        return dict(arm=arm,returncode=code,result=bind(path) if path.is_file() else None,
                    status=record.get('status','failed_before_result'),actual_process_seconds=record.get('actual_process_seconds'),
                    charged_wall_seconds=time.monotonic()-tick,log=bind(log))
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts=list(pool.map(one,plan['arms']))
    result=dict(schema='matched_bounded_native_M1_TRAIN_attempts_v29',status='TRAIN_attempts_terminal',
                plan=bind(output/'plan.json'),registration=bind(registration),attempts=attempts,
                prior_costs=reg['prior_costs'],all_prior_costs_retained=True,
                primary_family_preselected='M1',independent_TRAIN_review_required=True,
                held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',result)
    controller.update(status='TRAIN_attempts_terminal',ledger=bind(output/'outer_ledger.json'))
    write_json(output/'controller.json',controller)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--worker-plan',type=Path);p.add_argument('--arm',choices=('reference','candidate'))
    args=p.parse_args()
    result=worker(args.worker_plan,args.arm) if args.worker_plan else run(args.registration,args.output)
    print(json.dumps(dict(status=result['status'])))
