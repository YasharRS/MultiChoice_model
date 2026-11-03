"""Bounded local continuation; wait for the sole native controller, fit once.

No API polling, new submission, remote stopping, held score or duplicate fitter.
The existing native stage alone owns downloads and physical verification.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.vision_artifacts import sha256_file

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def process(pid):
    r=subprocess.run(['powershell','-NoProfile','-Command',f"Get-CimInstance Win32_Process -Filter 'ProcessId = {int(pid)}' | Select-Object ProcessId,CommandLine,CreationDate | ConvertTo-Json -Compress"],capture_output=True,text=True,timeout=15)
    if r.returncode:raise RuntimeError('Existing native parent liveness unresolved; never duplicate it')
    return json.loads(r.stdout) if r.stdout.strip() else None

def native_ready(root):
    try:
        parent=read(root/'stage_controller.json');native=read(root/'native_controller.json');bank=read(root/'verified_01/comparison.json')
        return (parent['status']==native['status']=='native_bank_verified' and bank['status']=='verified'
            and bank['schema']=='native_Wang_context_GP_bank_v29' and bank['native_data_paths']==9000
            and len(bank['physical_candidates'])==14 and len(bank['logical_context_views'])==20)
    except (OSError,ValueError,KeyError,TypeError):return False

def run(state,science,native_parent_pid):
    state,science=Path(state).resolve(),Path(science).resolve();root=state.parent;record=root/'behavioral_stage_controller.json'
    if record.exists():raise FileExistsError('Revalidate existing post-native controller/fits instead of duplicating')
    original=process(native_parent_pid)
    if original and 'run_wang_bo_adaptive_stage.py' not in original['CommandLine']:raise ValueError('Native parent PID belongs to another process')
    if read(root/'stage_controller.json')['pid']!=native_parent_pid:raise ValueError('Exact existing native controller record required')
    base=ROOT.parent/'work/pooled_human_fit_20261103_v29';fits=base/'Wang_BO_adaptive_observers_01';review=base/'Wang_BO_adaptive_observers_TRAIN_review_01';proposals=base/'Wang_BO_ownTRAIN_GP_after_f1_01'
    if any(p.exists() for p in (fits,review,proposals)):raise FileExistsError('Observe an existing scientific attempt; never reset/restart it')
    regs=('research/WANG_BO_ADAPTIVE_OBSERVERS_20261103_v29.json','research/WANG_BO_AFTER_NATIVE_GP_20261103_v29.json','research/WANG_BO_ADAPTIVE_OBSERVER_POLICY_20261103_v29.json')
    names={'tools/run_wang_bo_post_native.py',*regs}
    for name in regs:
        r=read(ROOT/name);names.update(r.get('source_sha256',{}));names.update(r.get('native_source_sha256',{}))
    hashes={n:sha256_file(ROOT/n) for n in sorted(names)};tick=time.monotonic();logs=root/'behavioral_stage_logs'
    value=dict(schema='finite_owned_adaptive_Wang_behavioral_stage_v29',pid=os.getpid(),status='running',phase='waiting_existing_native_parent',
        native_parent_pid=native_parent_pid,native_parent_identity=original,started_at=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashes,steps=[],remote_API_requests=False,remote_submissions=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    def save(**fields):value.update(fields,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-tick);write_json(record,value)
    with state_lock(record):
        save();print(json.dumps(dict(post_native_controller_pid=os.getpid(),record=str(record))),flush=True)
        try:
            while original:
                parent=read(root/'stage_controller.json')
                if parent['status'] not in ('running','native_bank_verified'):raise ValueError('Existing native stage needs cause review; no fitting partial paths')
                if time.monotonic()-tick>45000:raise TimeoutError('Read-only parent observation watchdog; original processes remain untouched')
                time.sleep(10);current=process(native_parent_pid)
                if current and current['CreationDate']!=original['CreationDate']:raise ValueError('Native parent PID reused; cannot infer stage completion')
                original=current
            if not native_ready(root):raise ValueError('Full native paths/files and terminal independent proofs required before reporting fit')
            logs.mkdir();commands=[('owned_ownTRAIN_report_fit','tools/fit_wang_bo_adaptive_observers.py',['--bank',root/'verified_01/comparison.json','--output',fits]),
                ('independent_owned_TRAIN_review','tools/review_wang_bo_adaptive_observers.py',['--fits',fits,'--output',review]),
                ('update_own_context_GP','tools/propose_wang_bo_after_native.py',['--fits',fits,'--TRAIN-review',review/'TRAIN_verification.json','--output',proposals])]
            for phase,script,args in commands:
                if any(sha256_file(ROOT/n)!=h for n,h in hashes.items()):raise ValueError('Bound prospective local-stage source changed')
                log=logs/(phase+'.log');start=time.monotonic();save(phase=phase)
                with log.open('x',encoding='utf-8') as f:
                    child=subprocess.Popen([str(science),'-X','utf8','-u',str(ROOT/script),*map(str,args)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT);save(child_pid=child.pid)
                    try:code=child.wait(timeout=45000)
                    except subprocess.TimeoutExpired:
                        save(status='needs_review',phase='child_watchdog_liveness_unresolved');raise RuntimeError('Observe the same unresolved child; no replacement fitter')
                value['steps'].append(dict(phase=phase,returncode=code,wall_seconds=time.monotonic()-start,log=str(log),log_sha256=sha256_file(log)));save(child_pid=None)
                print(json.dumps(dict(phase=phase,returncode=code)),flush=True)
                if code:raise ValueError('Local phase failed; preserve/diagnose before any repair')
            save(status='ownTRAIN_proposals_ready_native_measurement_required',phase='next_physical_wave_requires_scope_and_quota_storage_preflight',
                observer_ledger=str(fits/'outer_ledger.json'),TRAIN_review=str(review/'TRAIN_verification.json'),proposals=str(proposals/'proposals.json'))
        except Exception as exc:save(status='needs_review',error=type(exc).__name__+': '+str(exc))
    return value

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--science-python',type=Path,required=True);p.add_argument('--native-parent-pid',type=int,required=True);a=p.parse_args();r=run(a.state,a.science_python,a.native_parent_pid);print(json.dumps(dict(status=r['status'])));raise SystemExit(0 if r['status']=='ownTRAIN_proposals_ready_native_measurement_required' else 2)
