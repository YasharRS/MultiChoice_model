"""One authorized four-class GPU transfer, then independent native/human review.

No proposals, training, cancellation, notebook retries or automatic next round.
The original monitor owns original downloads; its actual OS handle must exit
before frozen inventories are consumed. The sole new submission is the exact
four-class transfer explicitly approved by the user.
"""
from __future__ import annotations
import argparse,ctypes,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.kaggle_parallel_vision import state_lock


TERMINAL={'COMPLETE','ERROR','CANCEL_ACKNOWLEDGED','CANCELLED'}


def validate_transfer(original,transfer):
    three=next(j for j in original['jobs'] if j['tasks']==['3class'])
    four=next(j for j in original['jobs'] if j['tasks']==['4class'])
    if len(transfer['jobs'])!=1:raise ValueError('Exactly one approved transfer')
    new=transfer['jobs'][0];authorization=new.get('source_transfer_review',{})
    fixed=('n_choices','seed','native_plan','bundle_sha256','original_reference_sha256','expected_checkpoint_sha256',
        'evidence_capsule','evidence_origin_manifest_sha256','sensory_family','snn_training','recurrent_fitting',
        'controlled_coupling_design','offline_environment','packages','circuit_variant','stimulus_envelope_ms','joint_reference')
    if (new['tasks']!=['4class'] or new['account']!=three['account'] or new['account']==four['account']
            or new['round_id']!=four['round_id'] or new['native_plan']!=four['native_plan']
            or any(new.get(field)!=four.get(field) for field in fixed) or not new.get('gpu_required')
            or new['bundle_sha256']!=four['bundle_sha256'] or sha(new['bundle_path'])!=four['bundle_sha256']
            or new['requested_machine_shape']!='NvidiaTeslaT4' or new['wall_seconds']>3600
            or authorization.get('user_authorized') is not True
            or authorization.get('source_ref')!=four['kernel_slug'] or authorization.get('source_version')!=1
            or new['round_account_budget_seconds']!=14400):
        raise ValueError('Transfer differs from exact authorization, frozen source or existing budget')
    return three,new


def terminal_preserved(job,state_path):
    state=read(state_path);saved=state.get('jobs',{}).get(job['job'],{})
    if state.get('run_id')!=job['run_id'] or saved.get('ref')!=job['kernel_slug'] or saved.get('version_number')!=1 or saved.get('status') not in TERMINAL:
        raise ValueError('Exact source version has not ended')
    inventory=read(Path(state_path).parent/'artifact_inventory'/(job['job']+'.json'))
    if (inventory.get('ref')!=job['kernel_slug'] or inventory.get('version_number')!=1
            or not inventory.get('backup_complete')):raise ValueError('Terminal outputs not fully preserved')
    return saved


def wait_existing_monitor(pid,deadline,stamp):
    """Hold the original Windows process handle; do not mistake a lock for liveness."""
    if os.name!='nt':raise RuntimeError('This launcher expects the reviewed Windows monitor handle')
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:return
    try:
        while True:
            code=wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)):raise OSError('Cannot query original monitor')
            if code.value!=259:return
            if time.monotonic()>=deadline:raise TimeoutError('Original monitor still live; nothing restarted')
            stamp('waiting_for_existing_stage',existing_monitor_pid=pid,os_process_handle_live=True)
            time.sleep(30)
    finally:kernel.CloseHandle(handle)


def run(args):
    original,transfer=read(args.original_jobs),read(args.transfer_jobs);three,four=validate_transfer(original,transfer)
    study=args.study.resolve();study.mkdir(exist_ok=False);logs=study/'logs';logs.mkdir()
    code_files=[p for folder in ('behavioral','bridge','decision') for p in (ROOT/folder).rglob('*.py')]
    code_files += [ROOT/'tools'/name for name in ('follow_causal_wang.py','collect_robust_wang.py','collect_kaggle_wang_results.py',
        'build_coupling_readout_bank.py','fit_coupling_humans.py','review_coupling_humans.py','summarize_coupling_human_study.py',
        'fit_sustained_readout_humans.py','fit_repeated_wang_humans.py','plot_current_human_fit.py','cpu_fit_slots.py')]
    code_hashes={str(p.relative_to(ROOT)):sha(p) for p in code_files}
    for p in code_files:
        destination=study/'source_snapshot'/p.relative_to(ROOT);destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,destination)
    write(study/'local_code_bindings.json',code_hashes)
    bank=read(three['evidence_origin_manifest']);bank_root=Path(three['evidence_origin_manifest']).parent;models={}
    if sha(three['evidence_origin_manifest'])!=three['evidence_origin_manifest_sha256']:raise ValueError('Frozen model bank changed')
    for task,spec in bank['tasks'].items():
        for name,case in spec['cases'].items():
            p=bank_root/case['mapping_relative_path']
            for source,digest in ((p,case['mapping_sha256']),(p.with_suffix('.json'),case['mapping_metadata_sha256'])):
                if sha(source)!=digest:raise ValueError('Frozen connector changed before snapshot')
                target=study/'mapper_snapshots'/task/(name+source.suffix);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
                models[str(target.relative_to(study))]=dict(sha256=digest,source=str(source))
    write(study/'mapper_bindings.json',models)
    control=study/'controller.json';mirror=ROOT.parent/'work/iterative_human_fit'/three['round_id']/'causal_followup_controller.json'
    start=time.monotonic();deadline=start+10000
    def stamp(phase,status='running',**details):
        value=dict(schema='causal_native_followup_v1',round_id=three['round_id'],phase=phase,status=status,
            elapsed_seconds=time.monotonic()-start,goal_complete=False,**details)
        write(control,value);write(mirror,value);print('CAUSAL_FOLLOWUP '+json.dumps(value),flush=True)
    def command(runtime,tool,*parameters,seconds=600,required=True):
        if any(sha(ROOT/name)!=digest for name,digest in code_hashes.items()):
            raise ValueError('Local scientific analysis source changed during the frozen follow-up')
        path=logs/(tool.removesuffix('.py')+'_'+str(time.time_ns())+'.log')
        with path.open('w',encoding='utf-8') as stream:
            result=subprocess.run([str(runtime),str(ROOT/'tools'/tool),*map(str,parameters)],cwd=ROOT,
                stdout=stream,stderr=subprocess.STDOUT,timeout=seconds)
        if required and result.returncode:raise RuntimeError(tool+' failed; exact log: '+str(path))
        return result.returncode
    def local_review(task,jobs,state):
        frozen=state.with_name('deployment_causal_frozen.json')
        if frozen.exists():raise FileExistsError('Keep frozen final states immutable')
        write(frozen,read(state));out=state.parent/'verified_causal'
        stamp('independent_actual_input_and_spike_verification',task=task)
        if command(args.science_python,'collect_robust_wang.py','--jobs',jobs,'--state',frozen,'--output',out,required=False):
            return dict(status='native_invalid',proof=str(out/'comparison.json'))
        bank=study/('bank_'+task)
        command(args.science_python,'build_coupling_readout_bank.py','--jobs-path',jobs,'--state-path',frozen,
            '--proof-path',out/'comparison.json','--task',task,'--output',bank,seconds=900)
        stamp('local_all20_subject_and_source_validation',task=task)
        command(args.science_python,'fit_coupling_humans.py','--bank-path',bank/'manifest.json','--human-root',args.human_root,
            '--benchmark',args.benchmark_root/'cpu'/task/'refined/human_benchmark.json','--output',study/('fit_'+task),seconds=3000)
        command(args.science_python,'review_coupling_humans.py','--fit',study/('fit_'+task),'--output',study/('review_'+task),seconds=900)
        return dict(status='human_reviewed_R1_only',proof=str(study/('review_'+task)/'comparison.json'))
    try:
        wait_existing_monitor(args.existing_monitor_pid,min(deadline,time.monotonic()+5400),stamp)
        # Refresh from the official exact-version API after that monitor exits.
        command(args.api_python,'kaggle_parallel_vision.py','--jobs',args.three_jobs,'--state',args.original_state,'--action','status')
        terminal_preserved(three,args.original_state)
        from tools.build_wang_intrinsic_jobs import previous_costs
        used,attempts=previous_costs(three['round_id'],four['account'])
        if used+four['wall_seconds']>14400:raise ValueError('Approved transfer exceeds original account cap')
        upload=read(args.transfer_state.parent/'source_uploads'/(four['job']+'.json'))
        if upload.get('status')!='ready_private_v1' or upload.get('bundle_sha256')!=four['bundle_sha256']:
            raise ValueError('Approved private source not ready; do not restart an uploader')
        write(study/'budget_before_transfer.json',dict(used_seconds=used,attempts=attempts,
            reserved_seconds=four['wall_seconds'],phase_cap_seconds=14400,source_plan_unchanged=True))
        stamp('submitting_once',task='4class',user_authorized=True,threeclass_terminal=True)
        command(args.api_python,'kaggle_parallel_vision.py','--jobs',args.transfer_jobs,'--state',args.transfer_state,'--action','preflight')
        command(args.api_python,'kaggle_parallel_vision.py','--jobs',args.transfer_jobs,'--state',args.transfer_state,'--action','submit')
        monitor_log=(logs/'fourclass_monitor.log').open('w',encoding='utf-8')
        monitor=subprocess.Popen([str(args.api_python),str(ROOT/'tools/monitor_bridge_comparison.py'),
            '--jobs',str(args.transfer_jobs),'--state',str(args.transfer_state),'--interval','30','--max-seconds','4500'],
            cwd=ROOT,stdout=monitor_log,stderr=subprocess.STDOUT)
        write(study/'fourclass_monitor.json',dict(pid=monitor.pid,jobs=str(args.transfer_jobs),state=str(args.transfer_state),
            exact_version=1,log=str(logs/'fourclass_monitor.log')))
        stamp('monitoring_exact_versions_and_all_backups',fourclass_monitor_pid=monitor.pid)
        outcomes={}
        # Local CPU work overlaps the new GPU job; each fit uses its global
        # one-thread slot and its own bounded45-minute budget.
        outcomes['3class']=local_review('3class',args.three_jobs,args.original_state)
        while monitor.poll() is None:
            if time.monotonic()>=deadline:raise TimeoutError('Owned GPU monitor still live; remote job unchanged')
            stamp('monitoring_exact_versions_and_all_backups',fourclass_monitor_pid=monitor.pid,local=outcomes)
            time.sleep(30)
        monitor_log.close()
        if monitor.returncode:raise RuntimeError('Four-class preservation monitor needs review; no retry')
        command(args.api_python,'kaggle_parallel_vision.py','--jobs',args.transfer_jobs,'--state',args.transfer_state,'--action','status')
        terminal_preserved(four,args.transfer_state)
        outcomes['4class']=local_review('4class',args.transfer_jobs,args.transfer_state)
        if all(r['status']=='human_reviewed_R1_only' for r in outcomes.values()):
            command(args.science_python,'summarize_coupling_human_study.py','--study',study,'--output',study/'comparison','--archive',seconds=600)
        write(study/'completion.json',dict(status='finished_requires_scientific_review',outcomes=outcomes,
            snn_training=False,goal_complete=False,no_other_notebooks_submitted=True))
        stamp('joint_stage_complete_requires_scientific_review',status='needs_scientific_review',outcomes=outcomes)
        return 0
    except Exception as exc:
        stamp('stopped_without_retry',status='needs_review',error=type(exc).__name__+': '+str(exc));return 2


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('original-jobs','three-jobs','original-state','transfer-jobs','transfer-state','study','api-python','science-python','human-root','benchmark-root'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--existing-monitor-pid',type=int,required=True);args=parser.parse_args()
    # This OS-held lock is not interpreted as progress or process liveness.
    lock=args.study.with_suffix('.controller')
    with state_lock(lock):raise SystemExit(run(args))
