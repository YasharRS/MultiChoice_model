"""Wait for one owned native monitor, then verify and fit locally, without retries.

Never submits/cancels a notebook. It preserves all prior source snapshots,
checks exact v1 publication, then performs bounded nested human calibration.
"""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.follow_causal_wang import wait_existing_monitor,terminal_preserved
from tools.kaggle_parallel_vision import state_lock


def run(a):
    if a.study.exists():raise FileExistsError('One immutable follower per native stage')
    a.study.mkdir(parents=True);started=time.monotonic();deadline=started+9000;job=read(a.jobs)['jobs'][0]
    if not job.get('controlled_intrinsic') or job['tasks']!=['4class']:raise ValueError('Expected single matched K4 intrinsic experiment')
    files=set()
    for folder in ('behavioral','bridge','decision'):
        files.update(p for p in (ROOT/folder).rglob('*.py') if '__pycache__' not in p.parts)
    for name in ('collect_robust_wang','build_intrinsic_readout_bank','build_coupling_readout_bank','fit_coupling_humans','review_coupling_humans','fit_sustained_readout_humans','fit_repeated_wang_humans','follow_targeted_wang'):
        files.add(ROOT/'tools'/(name+'.py'))
    bindings={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(files)}
    for relative in bindings:
        dest=a.study/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,dest)
    write(a.study/'source_bindings.json',bindings)
    input_bindings={str(p):sha(p) for p in (a.jobs,a.human_root/'trials.csv',a.human_root/'cohort.json',a.benchmark)}
    write(a.study/'input_bindings.json',input_bindings)
    def stamp(phase,**kw):
        value=dict(phase=phase,task='4class',elapsed_seconds=time.monotonic()-started,goal_complete=False,**kw)
        value.setdefault('status','running')
        write(a.study/'controller.json',value);print('TARGETED_FOLLOWUP '+json.dumps(value),flush=True)
    def check():
        if time.monotonic()>=deadline:raise TimeoutError('Bounded followup deadline; no remote changes')
        for relative,digest in bindings.items():
            if sha(ROOT/relative)!=digest:raise ValueError('Scientific source changed during followup: '+relative)
        if any(sha(path)!=digest for path,digest in input_bindings.items()):raise ValueError('Frozen study input changed')
    def command(python,name,*parts,seconds=900):
        check();logs=a.study/'logs';logs.mkdir(exist_ok=True);path=logs/(name+'_'+str(time.time_ns())+'.log')
        with path.open('w',encoding='utf-8') as stream:
            result=subprocess.run([str(python),str(ROOT/'tools'/name),*[str(p) for p in parts]],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=seconds)
        if result.returncode:raise RuntimeError('Stopped without retry: '+name+'; see '+str(path))
    try:
        stamp('wait_owned_native_monitor',monitor_pid=a.monitor_pid)
        wait_existing_monitor(a.monitor_pid,deadline,lambda phase,**details:stamp('wait_owned_native_monitor',monitor_pid=a.monitor_pid,**details))
        terminal_preserved(job,a.state);check()
        state=read(a.state)
        if state['jobs'][job['job']]['status']!='COMPLETE':raise ValueError('Native worker failed or incomplete; no human score generated')
        frozen=a.state.parent/'deployment_intrinsic_frozen.json';write(frozen,state)
        stamp('independent_native_verification')
        proof=a.state.parent/'verified_intrinsic'
        command(a.science_python,'collect_robust_wang.py','--jobs',a.jobs,'--state',frozen,'--output',proof,seconds=900)
        if read(proof/'comparison.json')['status']!='verified':raise ValueError('Native proof rejected')
        stamp('derive_all_seven_thresholds_and_causal_dwell')
        bank=a.study/'bank_4class'
        command(a.science_python,'build_intrinsic_readout_bank.py','--jobs-path',a.jobs,'--state-path',frozen,'--proof-path',proof/'comparison.json','--task','4class','--output',bank,seconds=660)
        stamp('nested_local_human_calibration')
        fit=a.study/'fit_4class'
        command(a.science_python,'fit_coupling_humans.py','--bank-path',bank/'manifest.json','--human-root',a.human_root,'--benchmark',a.benchmark,'--output',fit,'--seconds','2700',seconds=2760)
        stamp('independent_human_review')
        review=a.study/'review_4class'
        command(a.science_python,'review_coupling_humans.py','--fit',fit/'result.json','--output',review,seconds=900)
        check();result=read(review/'comparison.json')
        if result['status']!='verified':raise ValueError('Human score reconstruction rejected')
        write(a.study/'completion.json',dict(status='verified_requires_scientific_review',review=str(review/'comparison.json'),review_sha256=sha(review/'comparison.json'),
            reference_scope=job['reference_scope'],historical_comparison_not_replaced=True,native_repeats_per_image=1,full_stimulus_evaluation=False,
            no_other_jobs_submitted=True,goal_complete=False))
        archive=a.study/'targeted_intrinsic_delivery.zip';payload={p.relative_to(a.study).as_posix():sha(p) for p in a.study.rglob('*') if p.is_file() and p!=archive and p.name!='controller.json'}
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
            for relative in payload:z.write(a.study/relative,relative)
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:raise ValueError('Delivery CRC failed')
            import hashlib
            if any(hashlib.sha256(z.read(relative)).hexdigest()!=digest for relative,digest in payload.items()):raise ValueError('Delivery payload hash mismatch')
        write(a.study/'delivery_receipt.json',dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),payload_files=len(payload),
            payload_sha256_verified=True,crc_verified=True,raw_native_backup=str(a.state.parent/'artifact_backups'),raw_human_included=False))
        stamp('complete_requires_scientific_review',status='needs_scientific_review');return 0
    except Exception as exc:
        stamp('stopped_without_retry',status='needs_review',error=type(exc).__name__+': '+str(exc));return 2


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','study','human-root','benchmark','science-python'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--monitor-pid',type=int,required=True);a=p.parse_args()
    with state_lock(a.study.with_suffix('.controller')):raise SystemExit(run(a))
