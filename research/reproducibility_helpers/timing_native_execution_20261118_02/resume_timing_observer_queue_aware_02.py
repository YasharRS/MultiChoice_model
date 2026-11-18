"""Resume the same observer state; avoid output/log requests while QUEUED.

No GPU restart, submission, cancellation or change to the numerical collector.
The original terminal backup verification and both exclusive locks remain.
"""
import argparse,ctypes,hashlib,importlib.util,inspect,json,os,time
from pathlib import Path
from types import SimpleNamespace
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')

def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def read(p):return json.loads(Path(p).read_bytes())
def pid_alive(pid):
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong]
    kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)]
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:return False
    try:
        result=ctypes.c_ulong();ok=kernel.GetExitCodeProcess(handle,ctypes.byref(result))
        return bool(ok and result.value==259)
    finally:kernel.CloseHandle(handle)

def queue_aware_observe(deploy,deployment):
    doc=read(deployment);job=doc['job'];version=deploy.exact_version(doc)
    with deploy.kaggle.account_client(job,timeout=(10,30)) as client:status=deploy.kaggle.status_request(client,job,version)
    if status['status']!='QUEUED':return deploy.observe(deployment)
    path=Path(deployment).with_name('watch.json');previous=read(path) if path.exists() else {}
    if previous:assert previous['ref']==job['kernel_slug'] and previous['version']==version
    watch=dict(previous,ref=job['kernel_slug'],version=version,task=doc['task'],status='QUEUED',checked_at=status['checked_at'],
        inventory=previous.get('inventory',str(Path(deployment).parent/'artifact_inventory'/(job['job']+'.json'))),
        available_files=previous.get('available_files'),downloaded_files=previous.get('downloaded_files'),backup_complete=False,
        observation_mode='exact_status_only_while_queued',last_published_inventory_retained=True,
        publication_note='No new publication/log query in this QUEUED poll; prior inventory counts are retained, not evidence of no worker output.')
    deploy.kaggle.write_json(path,watch)
    return watch

def recovery_state(controller,expected_previous_pid,initial,job,version):
    previous=read(controller)
    assert previous['pid']==expected_previous_pid and not pid_alive(expected_previous_pid),'Previous observer must actually be terminal'
    assert previous['deployment']==initial and previous['ref']==job['kernel_slug'] and previous['version']==version
    assert previous['status']!='terminal_backup_ready_for_independent_review','Use the terminal bank instead of restarting observation'
    saved=controller.with_name('controller_before_queue_aware_recovery_02.json')
    with saved.open('xb') as f:f.write(controller.read_bytes())
    return previous,pin(saved)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deployment',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--previous-pid',type=int,required=True)
    parser.add_argument('--validate-only',action='store_true');args=parser.parse_args()
    path=R/'tools/watch_fixed_half_head_timing.py'
    plan=read(Path(args.output).parent/'K3_half_tau24_finalization_plan_01.json')
    expected=next(x for x in plan['bindings'] if Path(x['path']).resolve()==path.resolve())
    assert pin(path)==expected,'Original bound observer source changed'
    spec=importlib.util.spec_from_file_location('_pinned_original_timing_observer',path);original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    source=inspect.getsource(original.observe_until_terminal)
    def replace(old,new):
        nonlocal source
        assert source.count(old)==1,(old,source.count(old));source=source.replace(old,new,1)
    replace('''        if controller.exists():
            raise FileExistsError("Preserve the prior exact watcher before recovery")
''','''        assert controller.exists(), "This is an admitted recovery, not a new controller"
        previous,previous_pin=recovery_state(controller,EXPECTED_PREVIOUS_PID,initial,job,version)
''')
    replace('started_at=deploy.kaggle.now(), submissions_performed=0, status="observing")',
        'started_at=previous["started_at"], submissions_performed=0, status="observing",\n'
        '            recovered_previous_controller=previous_pin,replacement_source=pin(Path(__file__)),\n'
        '            original_observer_source=pin(ORIGINAL_PATH),queued_poll_seconds=180,queued_log_and_output_queries_skipped=True)')
    replace('deadline = time.monotonic() + 43200',
        'deadline = time.monotonic() + max(0.,43200-(datetime.now(timezone.utc).timestamp()-datetime.fromisoformat(previous["started_at"]).timestamp()))')
    replace('            time.sleep(60)\n        state.update(status="operational_wait_ended"',
        '            time.sleep(180 if watch["status"]=="QUEUED" else 60)\n        state.update(status="operational_wait_ended"')
    deploy=original.deploy;proxy=SimpleNamespace(**dict(vars(deploy),observe=lambda p:queue_aware_observe(deploy,p)))
    from datetime import datetime,timezone
    namespace=dict(vars(original),__file__=__file__,deploy=proxy,recovery_state=recovery_state,
        EXPECTED_PREVIOUS_PID=args.previous_pid,ORIGINAL_PATH=path,datetime=datetime,timezone=timezone)
    exec(compile(source,__file__+':queue_aware_resume','exec'),namespace)
    if args.validate_only:
        print(json.dumps(dict(status='validated_without_observing_or_replacing',
            original_source=pin(path),replacement_source=pin(__file__),
            generated_observer_sha256=hashlib.sha256(source.encode()).hexdigest(),
            queued_status_poll_seconds=180,model_or_GPU_changes=False)))
        return
    namespace['observe_until_terminal'](args.deployment,args.output)

if __name__=='__main__':main()
