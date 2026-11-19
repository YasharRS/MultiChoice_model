"""Pinned CPU child lifecycle with immutable per-process startup receipts.

Reuses the unchanged lifecycle01 OS handle, lock and watchdog implementation.
Every Python process gets its own nonce-bound PID receipt. No studies run on import.
"""
import hashlib,importlib.util,inspect,json,os,sys,time
from pathlib import Path
sys.dont_write_bytecode=True
OLD=Path(__file__).with_name('finalize_actual_K3_jointLP02_terminal_cpu_01.py')
OLD_SHA256='4829c6a1b58ad833f9d708d2e08837b89384067dd7b3688454b12d1e66b8e839'
assert hashlib.sha256(OLD.read_bytes()).hexdigest()==OLD_SHA256,'Pinned lifecycle01 changed'
_spec=importlib.util.spec_from_file_location('_pinned_K3_cpu_lifecycle01',OLD)
old=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(old)
ATTEMPT=old.ATTEMPT
REPO=old.REPO
THREADS=old.THREADS
WorkerProcess=old.WorkerProcess
launcher_descendants=old.launcher_descendants
numerical_slot=old.numerical_slot
_lock_factory=old._lock_factory
pid_alive=old.pid_alive
now=old.now
pin=old.pin
read=old.read
checked=old.checked
save_state=old.save_state
same_pin=old.same_pin

def network_bootstrap_source():
    return ("import json,os,sys\n"
      "def guard(event,args):\n"
      " if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','socket.bind'):raise RuntimeError('CPU terminal finalizer forbids network operations')\n"
      "sys.addaudithook(guard)\n"
      "directory=os.environ['K3_CPU_NETWORK_GUARD_RECEIPT'];pid=os.getpid()\n"
      "path=os.path.join(directory,str(pid)+'.json');temporary=path+'.pending'\n"
      "with open(temporary,'x',encoding='utf8') as s:json.dump({'pid':pid,'parent_pid':os.getppid(),'stage_nonce':os.environ['K3_CPU_STAGE_NONCE'],'network_disabled':True},s)\n"
      "os.link(temporary,path);os.unlink(temporary)\n")

def _startup_guard(directory,launcher,nonce):
    candidates=[]
    for path in Path(directory).glob('*.json'):
        try:proof=read(path)
        except (OSError,json.JSONDecodeError):continue
        pid,parent=proof.get('pid'),proof.get('parent_pid')
        if not(type(pid) is int and pid>0 and type(parent) is int and parent>0):continue
        if proof.get('stage_nonce')!=nonce or proof.get('network_disabled') is not True:continue
        if path.name!=str(pid)+'.json':continue
        if pid==launcher or parent==launcher:candidates.append((pid!=launcher,pid,path,proof))
    if not candidates:return None,None
    candidates.sort(key=lambda row:(row[0],row[1]))
    _,_,path,proof=candidates[0]
    return path,proof

def verify_stage_process(event):
    proof=old.verify_stage_process(event)
    path=Path(event['network_guard']['path'])
    assert path.name==str(event['worker_pid'])+'.json'
    assert path.parent.resolve()==Path(event['network_guard_directory']).resolve()
    assert event['process_receipts_immutable'] is True
    return proof

# Adapt only receipt storage and startup selection in the pinned old watchdog.
_source=inspect.getsource(old.run_child)
_before="log=ATTEMPT/(name+'.log');guard=ATTEMPT/(name+'_network_guard.json');nonce=secrets.token_hex(24)"
_after="log=ATTEMPT/(name+'.log');guard_directory=ATTEMPT/(name+'_network_guards');guard_directory.mkdir(exist_ok=False);guard=None;nonce=secrets.token_hex(24)"
assert _source.count(_before)==1
_source=_source.replace(_before,_after)
assert _source.count('K3_CPU_NETWORK_GUARD_RECEIPT=str(guard),')==1
_source=_source.replace('K3_CPU_NETWORK_GUARD_RECEIPT=str(guard),','K3_CPU_NETWORK_GUARD_RECEIPT=str(guard_directory),')
_before="""            while not guard.exists():
                if time.monotonic()>=handshake_end or process.poll() is not None:raise RuntimeError('No matching actual-worker startup receipt; preserve attempt, no retry')
                time.sleep(.05)
            proof=read(guard)
"""
_after="""            proof=None
            while proof is None:
                guard,proof=_startup_guard(guard_directory,process.pid,nonce)
                if proof is not None:break
                if time.monotonic()>=handshake_end or process.poll() is not None:raise RuntimeError('No matching actual-worker startup receipt; preserve attempt, no retry')
                time.sleep(.05)
"""
assert _source.count(_before)==1
_source=_source.replace(_before,_after)
_before="event.update(worker_pid=proof['pid'],worker_parent_pid=proof['parent_pid'],"
_after="event.update(network_guard_directory=str(guard_directory),process_receipts_immutable=True,worker_pid=proof['pid'],worker_parent_pid=proof['parent_pid'],"
assert _source.count(_before)==1
_source=_source.replace(_before,_after)
_namespace=dict(vars(old),_startup_guard=_startup_guard,verify_stage_process=verify_stage_process)
exec(compile(_source,str(Path(__file__))+':pinned_receipt_adapter','exec'),_namespace)
_adapted_run_child=_namespace['run_child']

def run_child(name,command,timeout,deadline,state,state_path):
    _namespace.update(ATTEMPT=Path(ATTEMPT),REPO=Path(REPO),THREADS=THREADS)
    return _adapted_run_child(name,command,timeout,deadline,state,state_path)
