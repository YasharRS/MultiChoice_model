"""One finite native-preservation and ownTRAIN-choice controller; never submits."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.monitor_class_mix_step_images import monitor
from tools.kaggle_parallel_vision import write_json,state_lock

ROOT=Path(__file__).resolve().parents[1]


def run(jobs,state,registration):
    jobs,state,registration=map(lambda x:Path(x).resolve(),(jobs,state,registration))
    result=monitor(jobs,state,registration)
    if result['status']!='class_mix_step_bank_verified':return result
    reg=json.loads(registration.read_text());work=state.parent
    record=work/'class_mix_step_controller.json';value=json.loads(record.read_text())
    logs=work/'class_mix_step_controller_logs';numerical=ROOT.parent/'work/vision_runtime/Scripts/python.exe'
    def save(**fields):
        value.update(fields,updated_at=datetime.now(timezone.utc).isoformat())
        write_json(record,value)
    def invoke(module,args,label):
        path=logs/(label+'.log')
        if path.exists():raise FileExistsError('Preserve every behavioral stage attempt')
        with path.open('x',encoding='utf-8') as stream:
            child=subprocess.Popen([str(numerical),'-X','utf8','-u','-m',module,*map(str,args)],
                cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1'))
            save(status='running',child_pid=child.pid,child_script=module,child_log=str(path))
            began=time.monotonic()
            while child.poll() is None:
                save(child_observation_seconds=time.monotonic()-began,child_watchdog_notice=time.monotonic()-began>1200)
                time.sleep(2)
        save(child_pid=None,child_script=None,last_child_exit=child.returncode)
        if child.returncode:raise RuntimeError('Preserved choice stage requires cause review')
    with state_lock(record):
        try:
            produced=work/'ownTRAIN_choices_01.json';reviewed=work/'ownTRAIN_choice_review_01.json'
            save(phase='actual_native_ownTRAIN_choice_screen')
            invoke('tools.screen_class_mix_step_native',['--registration',reg['choice_policy']['path'],
                '--bank',work/'verified_01/comparison.json','--output',produced],'ownTRAIN-choice-screen-01')
            save(phase='independent_scalar_ownTRAIN_choice_review')
            invoke('tools.review_class_mix_step_native',['--producer',produced,'--output',reviewed],'ownTRAIN-choice-review-01')
            proof=json.loads(reviewed.read_text())
            if proof['status']!='verified':raise ValueError('Independent choice verification required')
            qualified=[c['id'] for c in proof['cases'] if c['eligible_for_matched_TRAIN_observer_calibration']]
            save(status='native_step_choices_reviewed',phase='awaiting_matched_reporting_for_qualified_points' if qualified else 'all_initial_points_failed_original_choice_guards_no_new_reporters',
                ownTRAIN_choice_review=str(reviewed),qualified_points=qualified,observer_fits=0,
                human_fit_accepted=False,best_replaced=False,goal_complete=False)
            return value
        except Exception as exc:
            save(status='needs_cause_review',error=type(exc).__name__+': '+str(exc))
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('jobs','state','registration'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();r=run(a.jobs,a.state,a.registration)
    print(json.dumps(dict(status=r['status'])))
