"""Follow the single submitted balanced-memory comparison, with no remote writes.

Wait on the owned backup monitor's OS process handle. Verify the native paths,
test the historical replay anchor, and compare only the two NEW same-run models
in a bounded nested human fit. No historical paths are merged into this fit.
"""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.follow_causal_wang import wait_existing_monitor,terminal_preserved
from tools.kaggle_parallel_vision import state_lock


def run(a):
    if a.study.exists():raise FileExistsError('One immutable memory follower per stage')
    job=read(a.jobs)['jobs'][0]
    if (job['tasks']!=['3class'] or not job.get('controlled_coupling') or
            {c['id'] for c in job['native_plan']['candidates']}!={'coupling-0','coupling-3'}):
        raise ValueError('Expected the submitted two-model K3 balanced memory study')
    a.study.mkdir(parents=True);started=time.monotonic();deadline=started+9000
    files={p for folder in ('behavioral','bridge','decision') for p in (ROOT/folder).rglob('*.py')}
    for name in ('collect_robust_wang','build_coupling_readout_bank','fit_coupling_humans','review_coupling_humans',
                 'fit_sustained_readout_humans','fit_repeated_wang_humans','audit_memory_native_anchor',
                 'audit_native_control_repeatability','follow_memory_wang'):
        files.add(ROOT/'tools'/(name+'.py'))
    bindings={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}
    for relative in bindings:
        target=a.study/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    write(a.study/'source_bindings.json',bindings)
    inputs={str(p):sha(p) for p in (a.jobs,a.human_root/'cohort.json',a.human_root/'trials.csv',a.benchmark)}
    write(a.study/'input_bindings.json',inputs)
    def stamp(phase,**details):
        value=dict(phase=phase,status='running',task='3class',elapsed_seconds=time.monotonic()-started,goal_complete=False)
        value.update(details);write(a.study/'controller.json',value);print('MEMORY_FOLLOWUP '+json.dumps(value),flush=True)
    def check():
        if time.monotonic()>=deadline:raise TimeoutError('Observation/calibration deadline, no remote retry')
        if any(sha(ROOT/p)!=digest for p,digest in bindings.items()):raise ValueError('Scientific source changed')
        if any(sha(p)!=digest for p,digest in inputs.items()):raise ValueError('Frozen input changed')
    def command(name,*parts,seconds=900):
        check();logs=a.study/'logs';logs.mkdir(exist_ok=True)
        with (logs/(name+'_'+str(time.time_ns())+'.log')).open('w',encoding='utf-8') as stream:
            r=subprocess.run([str(a.science_python),str(ROOT/'tools'/name),*[str(p) for p in parts]],cwd=ROOT,
                             stdout=stream,stderr=subprocess.STDOUT,timeout=seconds)
        if r.returncode:raise RuntimeError('Stopped without retry: '+name)
    try:
        stamp('wait_owned_native_monitor',monitor_pid=a.monitor_pid)
        wait_existing_monitor(a.monitor_pid,deadline,lambda phase,**details:stamp('wait_owned_native_monitor',monitor_pid=a.monitor_pid,**details))
        terminal_preserved(job,a.state);check();state=read(a.state)
        if state['jobs'][job['job']]['status']!='COMPLETE':raise ValueError('Native stage did not finish successfully')
        frozen=a.state.parent/'deployment_memory_frozen.json';write(frozen,state)
        stamp('independent_native_verification');proof=a.state.parent/'verified_memory'
        command('collect_robust_wang.py','--jobs',a.jobs,'--state',frozen,'--output',proof)
        if read(proof/'comparison.json')['status']!='verified':raise ValueError('Native verification rejected')
        parent=job['historical_anchor'];old=read(parent['jobs']);old_state=ROOT.parent/'work/kaggle_parallel_vision'/old['run_id']/'deployment.json'
        stamp('verify_exact_historical_anchor')
        command('audit_memory_native_anchor.py','--left-jobs',parent['jobs'],'--left-state',old_state,'--left-proof',parent['proof'],
                '--right-jobs',a.jobs,'--right-state',frozen,'--right-proof',proof/'comparison.json','--output',a.study/'anchor_replay.json')
        # Replay failure forbids historical pooling; the same-run two-model comparison remains valid.
        stamp('derive_same_run_readouts');bank=a.study/'bank_3class'
        command('build_coupling_readout_bank.py','--jobs-path',a.jobs,'--state-path',frozen,'--proof-path',proof/'comparison.json',
                '--task','3class','--output',bank)
        stamp('nested_local_human_calibration');fit=a.study/'fit_3class'
        command('fit_coupling_humans.py','--bank-path',bank/'manifest.json','--human-root',a.human_root,'--benchmark',a.benchmark,
                '--output',fit,'--seconds','2700',seconds=2760)
        stamp('independent_human_review');review=a.study/'review_3class'
        command('review_coupling_humans.py','--fit',fit,'--output',review)
        check()
        if read(review/'comparison.json')['status']!='verified':raise ValueError('Human review rejected')
        write(a.study/'completion.json',dict(status='verified_requires_scientific_review',review=str(review/'comparison.json'),
            review_sha256=sha(review/'comparison.json'),historical_paths_merged=0,native_repeats_per_image=1,
            full_stimulus_evaluation=False,no_remote_writes=True,goal_complete=False))
        stamp('complete_requires_scientific_review',status='needs_scientific_review');return 0
    except Exception as exc:
        stamp('stopped_without_retry',status='needs_review',error=type(exc).__name__+': '+str(exc));return 2


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','study','human-root','benchmark','science-python'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--monitor-pid',type=int,required=True);a=p.parse_args()
    with state_lock(a.study.with_suffix('.controller')):raise SystemExit(run(a))
