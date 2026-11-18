"""Separate CPU terminal finalization; never resumes or edits the old controller.

Requires a prospective exact-proof registration and a fully preserved COMPLETE
inventory. Runs unchanged local collector and ingest once, with shared slots,
single-thread workers, actual PIDs and bounded watchdogs. No remote operation.
"""
import argparse,ast,ctypes,datetime,hashlib,json,os,secrets,signal,subprocess,sys,time
from contextlib import contextmanager,ExitStack
from pathlib import Path
sys.dont_write_bytecode=True
WORK=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
BASE=REPO.with_name('Multichoice_goal38_approved_c119e37')
OUT=WORK/'output/filtered_wang_fit_20261118_01'
PLAN=OUT/'K3jR3_monitor_plan_01.json'
CONTROLLER=OUT/'K3n3h/controller.json'
ROUND=OUT/'K3n3h/3class'
ATTEMPT=ROUND/'cpu_terminal_finalization_01'
BANK=ROUND/'intrinsic_native_review_01/verified_bank.json'
ADVANCE=ROUND/'intrinsic_advance_01/advance.json'
REF='hmohammadi03/t11-explore-primary-2cafae5533da'
FINGERPRINT='e560000e6c2d8cc75950afccc99f8ce7d9b1fcaed1e892cd7074e3ade097a391'
PLAN_SHA='8fd90227cc34f8e130f282ede3d919f7408a823b5fea7f2ee0f58bfd68bdad3e'
DEPLOYMENT_SHA='1677e1ebddb2182b4e39da126119bde76327b6de03602b7b642dc3c0541d56a4'
ADMISSION_SHA='9ca4a4361add7483c02d3e3487cc0b75b12c1ff077e0391fbd25bac5635e0636'
OLD_TERMINAL=OUT/'recorded_COMPLETE_preservation_01/recorded_terminal_inventory.json'
OLD_TERMINAL_SHA='21efbfd87792162c8a90ccd4a14a467125c0b44556aba220480b8ffc48ba9ba0'
TERMINAL_TIME='2026-11-18T10:45:31.469936+00:00'
SOURCES={str(REPO/'tools/exploratory_filtered_wang_gpu.py'):'f0259ef1fa32938b48b77e42b6b39e83982055a2345e17bb993f559cb16c848d',
 str(REPO/'tools/exploratory_intrinsic_wang.py'):'632e4e36bfe82553a5fc9306d16c56c992c3a664f0d8905f23dc0b8acd43f7de',
 str(BASE/'tools/kaggle_parallel_vision.py'):'1b0fc724d1523efcff62abef6ec1ed1fffd754ef147dfaa8eed1b51fdf2fec9a'}
THREADS=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','TORCH_NUM_THREADS')
PROOF_FIELDS=('ref','version_number','session_status','is_private','source_fingerprint','inventory_sha256','backup_complete','listing_stale','available_files','downloaded_files','downloaded_bytes','recorded_terminal_inventory_sha256','terminal_status_checked_at','exact_private_v1_current_source_verified','exact_private_v1_parent_sources_verified','all_published_files_rehashed')

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def raw(path):
    path=Path(path).resolve()
    return Path('\\\\?\\'+str(path)).read_bytes() if os.name=='nt' else path.read_bytes()
def read(path):return json.loads(raw(path))
def pin(path):
    value=raw(path);return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(value).hexdigest(),bytes=len(value))
def checked(value):
    assert pin(value['path'])['sha256']==value['sha256'],('Changed pin',value['path'])
    return read(value['path'])
def same_pin(left,right):return left['sha256']==right['sha256'] and Path(left['path']).resolve()==Path(right['path']).resolve()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
def write_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8',newline='\n') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
def save_state(path,value):
    temporary=path.with_suffix('.pending.json')
    with temporary.open('w',encoding='utf8',newline='\n') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    os.replace(temporary,path)
def flags(value):
    assert value['mode']=='exploratory_verified_R3_fixed_head' and value['head_noninferiority_qualified'] is False and value['admitted_for_exploration_only'] is True
    assert value.get('accepted',False) is False and value.get('final_identity_locked',False) is False and value.get('final_fit_accepted',False) is False
def instant(value):
    assert isinstance(value,str)
    parsed=datetime.datetime.fromisoformat(value.replace('Z','+00:00'))
    assert parsed.tzinfo is not None and parsed.utcoffset() is not None,'Terminal timestamp must carry an explicit UTC offset'
    return parsed.astimezone(datetime.timezone.utc)

def pid_alive(pid):
    assert type(pid) is int and pid>0
    if os.name=='nt':
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32];kernel.OpenProcess.restype=ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint32)];kernel.CloseHandle.argtypes=[ctypes.c_void_p]
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:
            error=ctypes.get_last_error()
            if error==87:return False
            raise OSError(error,'Cannot establish actual process liveness')
        try:
            code=ctypes.c_uint32()
            if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)):raise ctypes.WinError(ctypes.get_last_error())
            return code.value==259
        finally:kernel.CloseHandle(handle)
    try:os.kill(pid,0)
    except ProcessLookupError:return False
    return True

def _lock_factory():
    """Compile only the approved stdlib state_lock function; no API import."""
    path=BASE/'tools/kaggle_parallel_vision.py';assert pin(path)['sha256']==SOURCES[str(path)]
    module=ast.parse(raw(path));function=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='state_lock')
    namespace=dict(Path=Path,sys=sys,contextmanager=contextmanager)
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(path)+':isolated_state_lock','exec'),namespace)
    return namespace['state_lock']

@contextmanager
def numerical_slot(factory,coordination,state,state_path):
    acquired=None
    for index in (0,1):
        candidate=factory(Path(coordination)/f'single_thread_CPU_slot_{index}')
        try:candidate.__enter__();acquired=candidate;break
        except RuntimeError as error:
            if 'Another process' not in str(error):raise
    assert acquired is not None,'Both shared numerical slots occupied; preserve this attempt, no automatic retry'
    state['shared_numerical_slot']=dict(index=index,coordination_root=str(coordination),maximum_global_workers=2,threads_per_worker=1,acquired_at=now());save_state(state_path,state)
    try:yield
    finally:acquired.__exit__(*sys.exc_info())

def field(value,path):
    for component in path.split('.'):
        value=value[int(component)] if isinstance(value,list) else value[component]
    return value

def inventory_check(path,rehash=True):
    receipt=pin(path);value=read(path)
    assert value['schema']=='vision_artifact_inventory_v1' and value['ref']==REF and type(value['version_number']) is int and value['version_number']==1
    assert value['job']==REF.split('/')[1] and value['account']=='hmohammadi03' and value['session_status']=='COMPLETE'
    assert value['status']=='backed_up' and value['backup_complete'] is True and value['listing_stale'] is False and value['errors']==[]
    assert instant(value['terminal_status_checked_at'])==instant(TERMINAL_TIME)
    assert value['available_files']==value['downloaded_files']==value['currently_published_files']==len(value['files'])==1248
    assert len({r['name'] for r in value['files']})==1248
    total=0
    for row in value['files']:
        assert row['currently_published'] is True and row['backup_status'] in ('verified','downloaded') and row['downloaded_bytes']==row['size_bytes'] and len(row['sha256'])==64
        if rehash:
            actual=pin(row['local_path']);assert actual['sha256']==row['sha256'] and actual['bytes']==row['size_bytes'],row['name']
        total+=row['size_bytes']
    assert value['available_bytes']==value['downloaded_bytes']==total
    return receipt,value,total

def validate_inputs(registration_path,inventory_path,proof_path,rehash=True):
    registration_pin=pin(registration_path);registration=read(registration_path)
    assert registration['schema']=='K3_joint_R3_cpu_terminal_finalization_registration_v1' and registration['ref']==REF and registration['version_number']==1
    assert same_pin(registration['finalizer'],pin(__file__)) and registration['approved_to_run_after_full_terminal_backup'] is True
    assert same_pin(registration['inventory'],pin(inventory_path)) and same_pin(registration['backup_proof'],pin(proof_path))
    assert registration['backup_proof_schema'] and registration['old_controller_pid']==16568
    assert pin(PLAN)['sha256']==PLAN_SHA and pin(OLD_TERMINAL)['sha256']==OLD_TERMINAL_SHA
    old=read(OLD_TERMINAL);assert old['session_status']=='COMPLETE' and instant(old['terminal_status_checked_at'])==instant(TERMINAL_TIME) and old['downloaded_files']==1030 and old['available_files']==1248
    controller=read(CONTROLLER);assert controller['pid']==16568 and controller['plan']['sha256']==PLAN_SHA
    assert controller['tasks']['3class']['ref']==REF and controller['tasks']['3class']['version']==1
    admission_pin=controller['tasks']['3class']['admission'];assert admission_pin['sha256']==ADMISSION_SHA
    admission=checked(admission_pin);flags(admission)
    assert admission['working_reference_and_failed_screen_recomputed'] is True and admission['actual_history_recomputed'] is True and admission['remote_submissions']==0
    plan=read(PLAN);job=plan['jobs'][0];deployment=checked(job['deployment']);assert job['deployment']['sha256']==DEPLOYMENT_SHA
    assert deployment['job']['kernel_slug']==REF and deployment['source_fingerprint']==deployment['submission']['source_fingerprint']==FINGERPRINT
    assert deployment['submission']['version_number']==1 and deployment['submission']['machine_shape']=='NvidiaTeslaT4' and deployment['dataset']['is_private'] is True and deployment['dataset']['version']==1
    for name in ('working_reference','prior_history','expected_request'):assert same_pin(admission[name],job[name]);checked(job[name])
    assert same_pin(admission['prepared'],plan['prepared']);checked(plan['prepared'])
    assert deployment['request']==checked(job['expected_request'])['native_request'] and admission['native_request_sha256']==deployment['request_content_sha256']
    for path,expected in SOURCES.items():assert pin(path)['sha256']==expected,path
    code_bindings={path:sha for path,sha in controller['bindings'].items() if Path(path).suffix.lower() in ('.py','.cu','.cuh','.cpp','.h')}
    for path,expected in code_bindings.items():assert pin(path)['sha256']==expected,path
    receipt,inventory,total=inventory_check(inventory_path,rehash)
    proof=checked(registration['backup_proof']);assert proof['schema']==registration['backup_proof_schema']
    assert same_pin(registration['backup_adapter'],pin(registration['backup_adapter']['path']))
    assert set(registration['proof_field_paths'])==set(PROOF_FIELDS)
    expected=dict(ref=REF,version_number=1,session_status='COMPLETE',is_private=True,source_fingerprint=FINGERPRINT,inventory_sha256=receipt['sha256'],backup_complete=True,listing_stale=False,available_files=1248,downloaded_files=1248,downloaded_bytes=total,recorded_terminal_inventory_sha256=OLD_TERMINAL_SHA,terminal_status_checked_at=TERMINAL_TIME,exact_private_v1_current_source_verified=True,exact_private_v1_parent_sources_verified=True,all_published_files_rehashed=True)
    for name,wanted in expected.items():
        actual=field(proof,registration['proof_field_paths'][name]);assert type(actual) is type(wanted),('Backup proof field type differs',name)
        assert (instant(actual)==instant(wanted) if name=='terminal_status_checked_at' else actual==wanted),('Backup proof field differs',name)
    return dict(registration=registration_pin,inventory=receipt,backup_proof=pin(proof_path),backup_adapter=registration['backup_adapter'],original_controller=pin(CONTROLLER),original_admission=admission_pin,recorded_terminal_proof=pin(OLD_TERMINAL),plan=pin(PLAN),deployment=job['deployment'],code_bindings=code_bindings,verified_bytes=total),controller,job

def commands(controller,job,inventory):
    python=controller['runtime']['numerical_python']
    return dict(collect=[python,'-B',str(REPO/'tools/exploratory_filtered_wang_gpu.py'),'--base-repo',str(BASE),'--collect',job['deployment']['path'],'--inventory',inventory['path'],'--output',str(BANK.parent)],
      ingest=[python,'-B',str(REPO/'tools/exploratory_intrinsic_wang.py'),'ingest','--working-reference',job['working_reference']['path'],'--bank',str(BANK),'--history',job['prior_history']['path'],'--expected-request',job['expected_request']['path'],'--output',str(ADVANCE.parent)])

def _process_api():
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32];kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    kernel.TerminateProcess.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint32];kernel.WaitForSingleObject.restype=ctypes.c_uint32
    kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint32)]
    return kernel

class WorkerProcess:
    """Keep an OS handle to the exact worker so PID reuse cannot change cleanup."""
    def __init__(self,pid):
        self.pid=pid;self.kernel=_process_api() if os.name=='nt' else None;self.handle=None;self.already_exited=False
        if self.kernel:
            self.handle=self.kernel.OpenProcess(0x101001,False,pid)
            if not self.handle:
                error=ctypes.get_last_error()
                if error==87:self.already_exited=True
                else:raise OSError(error,'Cannot retain actual numerical worker handle')
    def alive(self):
        if self.already_exited:return False
        if self.handle:
            result=self.kernel.WaitForSingleObject(self.handle,0)
            if result==0:return False
            if result==258:return True
            raise ctypes.WinError(ctypes.get_last_error())
        return pid_alive(self.pid)
    def terminate(self):
        if not self.alive():return
        if self.handle:
            if not self.kernel.TerminateProcess(self.handle,1):raise ctypes.WinError(ctypes.get_last_error())
        else:os.kill(self.pid,signal.SIGTERM)
    def exit_code(self):
        if self.alive():return None
        if self.handle:
            code=ctypes.c_uint32()
            if not self.kernel.GetExitCodeProcess(self.handle,ctypes.byref(code)):raise ctypes.WinError(ctypes.get_last_error())
            return code.value
        return None
    def close(self):
        if self.handle:self.kernel.CloseHandle(self.handle);self.handle=None

def launcher_descendants(pid,extra_roots=()):
    """Discover Windows worker children even if startup never wrote its receipt."""
    if os.name!='nt':return []
    from ctypes import wintypes
    class Entry(ctypes.Structure):
        _fields_=[('dwSize',wintypes.DWORD),('cntUsage',wintypes.DWORD),('th32ProcessID',wintypes.DWORD),('th32DefaultHeapID',ctypes.c_size_t),('th32ModuleID',wintypes.DWORD),('cntThreads',wintypes.DWORD),('th32ParentProcessID',wintypes.DWORD),('pcPriClassBase',wintypes.LONG),('dwFlags',wintypes.DWORD),('szExeFile',wintypes.WCHAR*260)]
    kernel=_process_api();kernel.CreateToolhelp32Snapshot.argtypes=[wintypes.DWORD,wintypes.DWORD];kernel.CreateToolhelp32Snapshot.restype=wintypes.HANDLE
    kernel.Process32FirstW.argtypes=[wintypes.HANDLE,ctypes.POINTER(Entry)];kernel.Process32NextW.argtypes=[wintypes.HANDLE,ctypes.POINTER(Entry)]
    snapshot=kernel.CreateToolhelp32Snapshot(2,0)
    if snapshot==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    parents={}
    try:
        row=Entry();row.dwSize=ctypes.sizeof(row);more=kernel.Process32FirstW(snapshot,ctypes.byref(row))
        while more:parents[int(row.th32ProcessID)]=int(row.th32ParentProcessID);more=kernel.Process32NextW(snapshot,ctypes.byref(row))
    finally:kernel.CloseHandle(snapshot)
    roots={pid,*extra_roots};found=set()
    while True:
        extra={child for child,parent in parents.items() if parent in found|roots}-found-roots
        if not extra:break
        found.update(extra)
    return sorted(found)

def network_bootstrap_source():
    return "import json,os,sys\ndef guard(event,args):\n if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','socket.bind'):raise RuntimeError('CPU terminal finalizer forbids network operations')\nsys.addaudithook(guard)\npath=os.environ['K3_CPU_NETWORK_GUARD_RECEIPT'];temporary=path+'.pending'\nwith open(temporary,'x',encoding='utf8') as s:json.dump({'pid':os.getpid(),'parent_pid':os.getppid(),'stage_nonce':os.environ['K3_CPU_STAGE_NONCE'],'network_disabled':True},s)\nos.replace(temporary,path)\n"

def verify_stage_process(event):
    guard=checked(event['network_guard']);nonce=event['stage_nonce'];launcher=event['launcher_pid'];worker=event['worker_pid'];parent=event['worker_parent_pid']
    assert type(launcher) is int and launcher>0 and event['child_pid']==launcher
    assert type(worker) is int and worker>0 and type(parent) is int and parent>0
    assert isinstance(nonce,str) and len(nonce)==48 and guard['stage_nonce']==nonce
    assert guard['pid']==worker and guard['parent_pid']==parent and guard['network_disabled'] is True
    relation='direct' if worker==launcher else 'direct_child_of_launcher'
    assert worker==launcher or parent==launcher,'Guard is not from the direct process or its venv worker child'
    assert event['worker_relation']==relation and event['launcher_confirmed_exited'] is True and event['worker_confirmed_exited'] is True
    assert event['exit_code']==event['launcher_exit_code']==0 and event['worker_exit_code'] in (0,None)
    return guard

def run_child(name,command,timeout,deadline,state,state_path):
    remaining=min(timeout,deadline-time.monotonic());assert remaining>0,'CPU finalization watchdog reached before another stage'
    log=ATTEMPT/(name+'.log');guard=ATTEMPT/(name+'_network_guard.json');nonce=secrets.token_hex(24)
    environment=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',K3_CPU_NETWORK_GUARD_RECEIPT=str(guard),K3_CPU_STAGE_NONCE=nonce)
    environment.update({key:'1' for key in THREADS});environment['PYTHONPATH']=str(ATTEMPT/'no_network_bootstrap')+os.pathsep+str(REPO)
    event=dict(stage=name,command=command,started_at=now(),watchdog_seconds=remaining,stage_nonce=nonce,log=str(log),exit_code=None,child_pid=None,launcher_pid=None,worker_pid=None)
    state['stages'].append(event);save_state(state_path,state);worker=None;process=None;start=time.monotonic()
    try:
        with log.open('x',encoding='utf8',newline='\n') as stream:
            process=subprocess.Popen(command,cwd=REPO,stdout=stream,stderr=subprocess.STDOUT,env=environment)
            event.update(child_pid=process.pid,launcher_pid=process.pid,handle_observed=True);save_state(state_path,state)
            handshake_end=min(start+remaining,start+30.)
            while not guard.exists():
                if time.monotonic()>=handshake_end or process.poll() is not None:raise RuntimeError('No matching actual-worker startup receipt; preserve attempt, no retry')
                time.sleep(.05)
            proof=read(guard)
            assert proof['stage_nonce']==nonce and proof['network_disabled'] is True
            assert type(proof['pid']) is int and type(proof['parent_pid']) is int and proof['pid']>0 and proof['parent_pid']>0
            assert proof['pid']==process.pid or proof['parent_pid']==process.pid,'Unrelated startup receipt'
            worker=WorkerProcess(proof['pid'])
            event.update(worker_pid=proof['pid'],worker_parent_pid=proof['parent_pid'],worker_relation='direct' if proof['pid']==process.pid else 'direct_child_of_launcher',worker_handle_observed=bool(worker.handle) if os.name=='nt' else True,worker_already_exited_before_handle_capture=worker.already_exited,network_guard=pin(guard));save_state(state_path,state)
            while process.poll() is None or worker.alive():
                if time.monotonic()>=start+remaining:raise subprocess.TimeoutExpired(command,remaining)
                time.sleep(.1)
            code=process.wait(timeout=1)
        event.update(exit_code=code,launcher_exit_code=code,worker_exit_code=worker.exit_code(),confirmed_exited=True,launcher_confirmed_exited=True,worker_confirmed_exited=True,finished_at=now(),log=pin(log));save_state(state_path,state)
        assert code==0,(name,'failed; log and partial output preserved; no rerun')
        verify_stage_process(event);return event
    except BaseException as error:
        event.update(status='timeout_preserved_no_retry' if isinstance(error,subprocess.TimeoutExpired) else 'child_failure_or_handle_failure_preserved_no_retry',watchdog_expired=isinstance(error,subprocess.TimeoutExpired),error=repr(error));save_state(state_path,state)
        cleanup=[]
        try:
            # Retain real process handles before stopping the launcher. A Windows
            # venv launcher can exit while its cached-python worker keeps running.
            if worker is not None:cleanup.append(worker)
            if process is not None:
                for pid in launcher_descendants(process.pid):
                    if pid not in {w.pid for w in cleanup}:cleanup.append(WorkerProcess(pid))
            event['cleanup_worker_pids']=[w.pid for w in cleanup];save_state(state_path,state)
            for observed in cleanup:
                if observed.alive():observed.terminate()
            if process is not None and process.poll() is None:process.terminate()
            stop_deadline=time.monotonic()+30.
            while True:
                # Re-scan after launcher termination too: the venv launcher
                # could have created its worker between the first snapshot
                # and its termination. Known worker roots retain descendants
                # whose already-stopped parent disappeared from the snapshot.
                if process is not None:
                    for pid in launcher_descendants(process.pid,[w.pid for w in cleanup]):
                        if pid not in {w.pid for w in cleanup}:cleanup.append(WorkerProcess(pid))
                for observed in cleanup:
                    if observed.alive():observed.terminate()
                event['cleanup_worker_pids']=[w.pid for w in cleanup];save_state(state_path,state)
                if (process is None or process.poll() is not None) and all(not w.alive() for w in cleanup):break
                if time.monotonic()>=stop_deadline:
                    event['status']='worker_liveness_unresolved_holding_shared_slot';save_state(state_path,state)
                time.sleep(.1 if time.monotonic()<stop_deadline else 10.)
            if process is not None:
                event.update(launcher_exit_code=process.wait(timeout=1),launcher_confirmed_exited=True)
            event.update(worker_confirmed_exited=all(not w.alive() for w in cleanup),confirmed_exited=True,finished_at=now(),log=pin(log));save_state(state_path,state)
        except BaseException as cleanup_error:
            event.update(status='cleanup_handle_failure_holding_shared_slot',cleanup_error=repr(cleanup_error));save_state(state_path,state)
            # A missing handle never authorizes releasing a numerical slot while
            # a recorded worker or launcher may still run. Parent can reconcile.
            while any(pid_alive(pid) for pid in {event.get('launcher_pid'),event.get('worker_pid'),*event.get('cleanup_worker_pids',[])} if pid):time.sleep(10.)
            event.update(confirmed_exited=True,launcher_confirmed_exited=True,worker_confirmed_exited=True,finished_at=now());save_state(state_path,state)
        finally:
            for observed in cleanup:
                if observed is not worker:observed.close()
        raise
    finally:
        if worker is not None:worker.close()

def verify_completion_record(path,rehash=True):
    completion=read(path);assert completion['schema']=='independent_K3_joint_R3_cpu_terminal_completion_v1'
    assert completion['status']=='complete_native_bank_and_ingest' and completion['stage']=='cpu_terminal_finalization_ingested'
    assert completion['no_controller_mutation'] is True and completion['no_remote_operation'] is True and completion['no_new_native_run'] is True
    inputs,controller,job=validate_inputs(completion['inputs']['registration']['path'],completion['inputs']['inventory']['path'],completion['inputs']['backup_proof']['path'],rehash)
    assert inputs==completion['inputs'] and completion['old_process_reconciliation']['pid']==16568 and completion['old_process_reconciliation']['running'] is False
    assert same_pin(completion['finalizer'],pin(__file__)) and completion['ref']==REF and completion['version_number']==1
    assert completion['maximum_single_thread_numerical_workers']==2 and completion['threads_per_worker']==1 and completion['accepted'] is False
    assert completion['shared_numerical_slot']['index'] in (0,1) and completion['shared_numerical_slot']['coordination_root']==controller['runtime']['coordination_root']
    assert completion['shared_numerical_slot']['maximum_global_workers']==2 and completion['shared_numerical_slot']['threads_per_worker']==1
    expected=commands(controller,job,completion['terminal_inventory']);assert len(completion['stages'])==2
    for event,name in zip(completion['stages'],('collect','ingest'),strict=True):
        assert event['stage']==name and event['command']==expected[name] and event['exit_code']==0 and event['confirmed_exited'] is True and not event.get('watchdog_expired',False)
        assert type(event['child_pid']) is int and event['child_pid']>0
        assert same_pin(event['log'],pin(event['log']['path']))
        verify_stage_process(event)
    actual_terminal,_,_=inventory_check(completion['terminal_inventory']['path'],rehash)
    assert same_pin(completion['terminal_inventory'],actual_terminal)
    assert completion['terminal_inventory']['sha256']==inputs['inventory']['sha256']
    assert same_pin(completion['native_review'],pin(BANK)) and same_pin(completion['actual_advance'],pin(ADVANCE))
    bank=checked(completion['native_review']);advance=checked(completion['actual_advance']);flags(bank);flags(advance)
    assert bank['inventory']['sha256']==completion['terminal_inventory']['sha256'] and bank['deployment']['sha256']==DEPLOYMENT_SHA
    assert advance['native_bank']['sha256']==completion['native_review']['sha256'] and advance['parent_history']['sha256']==job['prior_history']['sha256']
    return completion

def run(args):
    # An attempt directory is a one-shot admission. Missing handles, failures,
    # timeouts and partial producer output are never silently resumed or rerun.
    assert not ATTEMPT.exists() and not BANK.parent.exists() and not ADVANCE.parent.exists(),'Existing attempt/stage preserved; review it before any new run'
    ATTEMPT.mkdir(parents=True,exist_ok=False);state_path=ATTEMPT/'runtime.json'
    state=dict(schema='K3_joint_R3_separate_cpu_finalizer_runtime_v1',pid=os.getpid(),started_at=now(),status='checking_fully_preserved_terminal_input',stages=[],accepted=False)
    save_state(state_path,state)
    try:
        inputs,controller,job=validate_inputs(args.registration,args.inventory,args.backup_proof)
        assert not pid_alive(16568),'Original K3 observer is still alive; stop/reconcile it before CPU finalization'
        state['inputs']=inputs;state['old_process_reconciliation']=dict(pid=16568,running=False,checked_at=now());save_state(state_path,state)
        factory=_lock_factory();coordination=Path(controller['runtime']['coordination_root'])
        with ExitStack() as stack:
            for lockpath in (OUT/'K3n3h/controller',Path(job['deployment']['path']).parent/'adaptive_observer_controller',coordination/('exact_job_'+digest(dict(ref=REF,version=1)))):stack.enter_context(factory(lockpath))
            assert same_pin(inputs['original_controller'],pin(CONTROLLER)) and not pid_alive(16568)
            frozen=ATTEMPT/'terminal_inventory'/(inputs['inventory']['sha256']+'.json');frozen.parent.mkdir();frozen.write_bytes(raw(args.inventory));terminal=pin(frozen)
            bootstrap=ATTEMPT/'no_network_bootstrap';bootstrap.mkdir()
            (bootstrap/'sitecustomize.py').write_text(network_bootstrap_source(),encoding='utf8',newline='\n')
            deadline=time.monotonic()+args.max_seconds;state.update(status='running_separate_CPU_finalization',terminal_inventory=terminal,watchdog_seconds=args.max_seconds);save_state(state_path,state)
            with numerical_slot(factory,coordination,state,state_path):
                expected=commands(controller,job,terminal)
                run_child('collect',expected['collect'],args.collect_timeout,deadline,state,state_path)
                assert BANK.is_file();bank=read(BANK);flags(bank);assert bank['inventory']['sha256']==terminal['sha256'] and bank['deployment']['sha256']==DEPLOYMENT_SHA
                run_child('ingest',expected['ingest'],args.ingest_timeout,deadline,state,state_path)
                assert ADVANCE.is_file() and same_pin(inputs['original_controller'],pin(CONTROLLER))
                state.update(native_review=pin(BANK),actual_advance=pin(ADVANCE),status='complete_native_bank_and_ingest',finished_at=now());save_state(state_path,state)
                completion=dict(schema='independent_K3_joint_R3_cpu_terminal_completion_v1',status=state['status'],stage='cpu_terminal_finalization_ingested',ref=REF,version_number=1,finalizer=pin(__file__),pid=os.getpid(),started_at=state['started_at'],finished_at=state['finished_at'],inputs=inputs,terminal_inventory=terminal,native_review=pin(BANK),actual_advance=pin(ADVANCE),old_process_reconciliation=state['old_process_reconciliation'],stages=state['stages'],shared_numerical_slot=state['shared_numerical_slot'],maximum_single_thread_numerical_workers=2,threads_per_worker=1,no_controller_mutation=True,no_remote_operation=True,no_new_native_run=True,accepted=False)
                path=ATTEMPT/'completion_record.json';write_new(path,completion);verify_completion_record(path)
        print(json.dumps(dict(completion_record=pin(path)),allow_nan=False));return 0
    except BaseException as error:
        state.update(status='failure_preserved_no_retry',error=repr(error),finished_at=now());save_state(state_path,state);raise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('registration','inventory','backup-proof'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--max-seconds',type=float,default=3600.)
    parser.add_argument('--collect-timeout',type=float,default=1800.)
    parser.add_argument('--ingest-timeout',type=float,default=1200.)
    args=parser.parse_args();assert 0<args.max_seconds<=7200 and 0<args.collect_timeout<=3600 and 0<args.ingest_timeout<=3600
    raise SystemExit(run(args))
if __name__=='__main__':main()
