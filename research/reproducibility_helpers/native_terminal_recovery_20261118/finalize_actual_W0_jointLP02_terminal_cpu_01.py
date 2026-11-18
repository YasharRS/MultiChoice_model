"""Prepared W0-only terminal CPU finalizer. No API, native run or controller edits.

Execution requires a new approved registration pinning a complete 1042-file
official COMPLETE inventory and its independent preservation attestation.
"""
import argparse,datetime,hashlib,importlib.util,json,os,sys,time
from contextlib import ExitStack
from pathlib import Path
sys.dont_write_bytecode=True
IND=Path(__file__).resolve().parent
WORK=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
BASE=REPO.with_name('Multichoice_goal38_approved_c119e37')
OUT=WORK/'output/filtered_wang_fit_20261118_01'
PLAN=OUT/'W0jR3_monitor_plan_01.json';CONTROLLER=OUT/'W0n3h/controller.json';ROUND=OUT/'W0n3h/4class'
ATTEMPT=ROUND/'cpu_terminal_finalization_01';BANK=ROUND/'intrinsic_native_review_01/verified_bank.json';ADVANCE=ROUND/'intrinsic_advance_01/advance.json'
REF='aahm18766/w0-intrinsic-667fe46cd669'
FINGERPRINT='2d622865c4b0d7fdd2ef6050ac80280d409f9c4527706e1a84430b1ce97eea2d'
PLAN_SHA='144ff17642bd1d91bbad88e65817048e9730bb4d396b8369817df2bec347e3c9'
DEPLOYMENT_SHA='7a5316104ba179873578ea63c16823443390c6045225f7017672e0f0a2015694'
ADMISSION_SHA='6edb678637b6ef0292f9cacf838a3aaf860187b47f976c2ed5ae84ea5591c407'
COMMON=IND/'cpu_terminal_stage_lifecycle_02.py'
COMMON_SHA='a86f3ae150e32691ea41200c6982294d3549063fddec2742ea43a7a85524598b'
PROOF_FIELDS=('ref','version_number','session_status','source_fingerprint','inventory_sha256','backup_complete','listing_stale','available_files','downloaded_files','downloaded_bytes','terminal_status_checked_at','all_published_files_rehashed')


def raw(path):
    path=Path(path).resolve();return Path('\\\\?\\'+str(path)).read_bytes() if os.name=='nt' else path.read_bytes()
def read(path):return json.loads(raw(path))
def pin(path):
    data=raw(path);return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256'],('Changed pin',receipt['path'])
    return read(receipt['path'])
def same(left,right):return left['sha256']==right['sha256'] and Path(left['path']).resolve()==Path(right['path']).resolve()
def lifecycle():
    assert pin(COMMON)['sha256']==COMMON_SHA,'Reviewed shared worker lifecycle changed'
    spec=importlib.util.spec_from_file_location('_W0_pinned_CPU_lifecycle',COMMON)
    common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common);common.ATTEMPT=ATTEMPT
    for name in ('instant','field','digest','write_new'):setattr(common,name,getattr(common.old,name))
    return common


def inventory_check(path,terminal_time,rehash=True):
    common=lifecycle();receipt=pin(path);value=read(path)
    assert value['schema']=='vision_artifact_inventory_v1' and value['ref']==REF and value['account']=='aahm18766' and value['job']==REF.split('/')[1]
    assert type(value['version_number']) is int and value['version_number']==1 and value['session_status']=='COMPLETE'
    assert value['status']=='backed_up' and value['backup_complete'] is True and value['listing_stale'] is False and value['errors']==[]
    assert common.instant(value['terminal_status_checked_at'])==common.instant(terminal_time)
    assert value['available_files']==value['downloaded_files']==value['currently_published_files']==len(value['files'])==1042
    assert len({r['name'] for r in value['files']})==1042
    total=0
    for row in value['files']:
        assert row['currently_published'] is True and row['backup_status'] in ('verified','downloaded') and row['downloaded_bytes']==row['size_bytes'] and len(row['sha256'])==64
        if rehash:
            actual=pin(row['local_path']);assert actual['sha256']==row['sha256'] and actual['bytes']==row['size_bytes'],row['name']
        total+=row['size_bytes']
    assert value['downloaded_bytes']==value['available_bytes']==total
    return receipt,value,total


def validate_inputs(registration_path,inventory_path,proof_path,rehash=True):
    common=lifecycle();registration_pin=pin(registration_path);reg=read(registration_path)
    assert reg['schema']=='W0_joint_R3_cpu_terminal_finalization_registration_v1' and reg['ref']==REF and reg['version_number']==1
    assert reg['approved_to_run_after_full_terminal_backup'] is True and reg['old_controller_pid']==26352
    assert same(reg['finalizer'],pin(__file__)) and same(reg['common_worker_lifecycle'],pin(COMMON))
    assert same(reg['inventory'],pin(inventory_path)) and same(reg['backup_proof'],pin(proof_path))
    assert reg['backup_proof_schema'] and reg['terminal_status_checked_at']
    controller=read(CONTROLLER);assert controller['pid']==26352 and controller['plan']['sha256']==PLAN_SHA==pin(PLAN)['sha256']
    state=controller['tasks']['4class'];assert state['ref']==REF and state['version']==1
    admission_pin=state['admission'];assert admission_pin['sha256']==ADMISSION_SHA
    admission=checked(admission_pin);assert admission['schema']=='intrinsic_monitor_local_admission_v1' and admission['task']=='4class'
    assert admission['qualification_recomputed'] is True and admission['actual_history_recomputed'] is True and admission['remote_submissions']==0 and admission['accepted'] is False
    plan=read(PLAN);assert len(plan['jobs'])==1;job=plan['jobs'][0];deployment=checked(job['deployment'])
    assert job['deployment']['sha256']==DEPLOYMENT_SHA and deployment['job']['kernel_slug']==REF
    assert deployment['task']=='4class' and deployment['job']['account']=='aahm18766' and deployment['job']['expected_version_number']==1
    assert deployment['status']=='exact_private_v1' and deployment['submission']['version_number']==1 and deployment['source_fingerprint']==deployment['submission']['source_fingerprint']==FINGERPRINT
    for name in ('bridge_lock','prior_history','expected_request'):
        assert same(admission[name],job[name]);checked(job[name])
    assert same(admission['prepared'],plan['prepared']);checked(plan['prepared'])
    assert deployment['request']==checked(job['expected_request'])['native_request'] and admission['native_request_sha256']==deployment['request_content_sha256']
    lock=checked(job['bridge_lock']);assert lock['mode']=='retained_reference_after_bounded_no_gain' and lock['DT_offset_s']==0.40484409904298024 and lock['DT_slope']==1.
    assert lock['selected_class_gain_spec']['class_log_gains']==[0.,0.,0.,-0.] and lock['geometry']['total_neurons']==4000
    assert len(deployment['request']['trials'])==2 and all(t['repeat_ids']==[0,1,2] for t in deployment['request']['trials'])
    code_bindings={p:h for p,h in controller['bindings'].items() if Path(p).suffix.lower() in ('.py','.cu','.cuh','.cpp','.h')}
    for path,expected in code_bindings.items():assert pin(path)['sha256']==expected,path
    official=checked(reg['official_start_attestation']);assert Path(reg['official_start_attestation']['path']).resolve()==Path(job['deployment']['path']).with_name('official_start_attestation.json').resolve()
    assert official['ref']==REF and official['version_number']==1 and official['is_private'] is True and official['source_fingerprint']==FINGERPRINT
    assert official['machine_shape']=='NvidiaTeslaT4' and official['enable_gpu'] is True and official['enable_tpu'] is False and official['parent_sources']==[]
    watch=checked(reg['terminal_watch']);assert Path(watch['inventory']).name==deployment['job']['job']+'.json'
    assert watch['ref']==REF and watch['version']==1 and watch['status']=='COMPLETE' and watch['backup_complete'] is True
    assert watch['available_files']==watch['downloaded_files']==1042
    terminal_time=reg['terminal_status_checked_at'];assert common.instant(watch['checked_at'])==common.instant(terminal_time)
    receipt,inventory,total=inventory_check(inventory_path,terminal_time,rehash)
    proof=checked(reg['backup_proof']);assert proof['schema']==reg['backup_proof_schema'] and set(reg['proof_field_paths'])==set(PROOF_FIELDS)
    expected=dict(ref=REF,version_number=1,session_status='COMPLETE',source_fingerprint=FINGERPRINT,inventory_sha256=receipt['sha256'],backup_complete=True,listing_stale=False,available_files=1042,downloaded_files=1042,downloaded_bytes=total,terminal_status_checked_at=terminal_time,all_published_files_rehashed=True)
    for name,wanted in expected.items():
        actual=common.field(proof,reg['proof_field_paths'][name]);assert type(actual) is type(wanted),(name,'proof field type')
        assert (common.instant(actual)==common.instant(wanted) if name=='terminal_status_checked_at' else actual==wanted),(name,'proof field changed')
    return dict(registration=registration_pin,inventory=receipt,backup_proof=pin(proof_path),official_start_attestation=reg['official_start_attestation'],terminal_watch=reg['terminal_watch'],original_controller=pin(CONTROLLER),original_admission=admission_pin,plan=pin(PLAN),deployment=job['deployment'],code_bindings=code_bindings,verified_bytes=total,terminal_status_checked_at=terminal_time),controller,job


def commands(controller,job,inventory):
    python=controller['runtime']['numerical_python']
    assert Path(python).resolve()==Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/work/vision_runtime/Scripts/python.exe').resolve()
    return dict(collect=[python,'-B',str(REPO/'tools/intrinsic_filtered_wang_gpu.py'),'--base-repo',str(BASE),'--collect',job['deployment']['path'],'--inventory',inventory['path'],'--output',str(BANK.parent)],
      ingest=[python,'-B',str(REPO/'tools/advance_intrinsic_filtered_wang.py'),'ingest','--bridge-lock',job['bridge_lock']['path'],'--bank',str(BANK),'--history',job['prior_history']['path'],'--expected-request',job['expected_request']['path'],'--output',str(ADVANCE.parent)])


def verify_completion_record(path,rehash=True):
    common=lifecycle();completion=read(path)
    assert completion['schema']=='independent_W0_joint_R3_cpu_terminal_completion_v1' and completion['status']=='complete_native_bank_and_ingest' and completion['stage']=='cpu_terminal_finalization_ingested'
    inputs,controller,job=validate_inputs(completion['inputs']['registration']['path'],completion['inputs']['inventory']['path'],completion['inputs']['backup_proof']['path'],rehash)
    assert completion['inputs']==inputs and same(completion['finalizer'],pin(__file__)) and completion['ref']==REF and completion['version_number']==1
    assert completion['old_process_reconciliation']['pid']==26352 and completion['old_process_reconciliation']['running'] is False
    assert completion['no_controller_mutation'] is True and completion['no_remote_operation'] is True and completion['no_new_native_run'] is True and completion['accepted'] is False
    assert completion['maximum_single_thread_numerical_workers']==2 and completion['threads_per_worker']==1
    assert completion['shared_numerical_slot']['index'] in (0,1) and completion['shared_numerical_slot']['coordination_root']==controller['runtime']['coordination_root']
    assert completion['shared_numerical_slot']['maximum_global_workers']==2 and completion['shared_numerical_slot']['threads_per_worker']==1
    assert same(completion['common_worker_lifecycle'],pin(COMMON))
    expected=commands(controller,job,completion['terminal_inventory']);assert len(completion['stages'])==2
    for event,name in zip(completion['stages'],('collect','ingest'),strict=True):
        assert event['stage']==name and event['command']==expected[name] and event['confirmed_exited'] is True and not event.get('watchdog_expired',False)
        assert same(event['log'],pin(event['log']['path']));common.verify_stage_process(event)
    assert same(completion['native_review'],pin(BANK)) and same(completion['actual_advance'],pin(ADVANCE))
    actual_terminal,_,_=inventory_check(completion['terminal_inventory']['path'],inputs['terminal_status_checked_at'],rehash)
    assert same(completion['terminal_inventory'],actual_terminal) and actual_terminal['sha256']==inputs['inventory']['sha256']
    bank=checked(completion['native_review']);advance=checked(completion['actual_advance'])
    assert bank['schema']=='filtered_wang_verified_intrinsic_bank_v1' and bank['status']=='independently_verified_native_bank'
    assert bank['inventory']['sha256']==inputs['inventory']['sha256'] and bank['deployment']['sha256']==DEPLOYMENT_SHA
    assert advance['native_bank']['sha256']==completion['native_review']['sha256'] and advance['parent_history']['sha256']==job['prior_history']['sha256']
    assert advance['accepted'] is False and advance['final_identity_locked'] is False
    return completion


def run(args):
    common=lifecycle()
    assert not ATTEMPT.exists() and not BANK.parent.exists() and not ADVANCE.parent.exists(),'Preserve any prior attempt or stage; no implicit resume'
    ATTEMPT.mkdir(parents=True);state_path=ATTEMPT/'runtime.json'
    state=dict(schema='W0_joint_R3_separate_cpu_finalizer_runtime_v1',pid=os.getpid(),started_at=common.now(),status='checking_fully_preserved_terminal_input',stages=[],accepted=False)
    common.save_state(state_path,state)
    try:
        inputs,controller,job=validate_inputs(args.registration,args.inventory,args.backup_proof)
        assert not common.pid_alive(26352),'Original W0 observer is alive; stop/reconcile before separate finalization'
        state.update(inputs=inputs,old_process_reconciliation=dict(pid=26352,running=False,checked_at=common.now()));common.save_state(state_path,state)
        factory=common._lock_factory();coordination=Path(controller['runtime']['coordination_root'])
        with ExitStack() as stack:
            for path in (OUT/'W0n3h/controller',Path(job['deployment']['path']).parent/'adaptive_observer_controller',coordination/('exact_job_'+common.digest(dict(ref=REF,version=1)))):stack.enter_context(factory(path))
            assert same(inputs['original_controller'],pin(CONTROLLER)) and not common.pid_alive(26352)
            frozen=ATTEMPT/'terminal_inventory'/(inputs['inventory']['sha256']+'.json');frozen.parent.mkdir();frozen.write_bytes(raw(args.inventory));terminal=pin(frozen)
            bootstrap=ATTEMPT/'no_network_bootstrap';bootstrap.mkdir();(bootstrap/'sitecustomize.py').write_text(common.network_bootstrap_source(),encoding='utf8',newline='\n')
            deadline=time.monotonic()+args.max_seconds;state.update(status='running_separate_CPU_finalization',terminal_inventory=terminal,watchdog_seconds=args.max_seconds);common.save_state(state_path,state)
            with common.numerical_slot(factory,coordination,state,state_path):
                expected=commands(controller,job,terminal)
                common.run_child('collect',expected['collect'],args.collect_timeout,deadline,state,state_path)
                assert BANK.is_file() and read(BANK)['schema']=='filtered_wang_verified_intrinsic_bank_v1'
                common.run_child('ingest',expected['ingest'],args.ingest_timeout,deadline,state,state_path)
                assert ADVANCE.is_file() and same(inputs['original_controller'],pin(CONTROLLER))
                state.update(native_review=pin(BANK),actual_advance=pin(ADVANCE),status='complete_native_bank_and_ingest',finished_at=common.now());common.save_state(state_path,state)
                completion=dict(schema='independent_W0_joint_R3_cpu_terminal_completion_v1',status=state['status'],stage='cpu_terminal_finalization_ingested',ref=REF,version_number=1,finalizer=pin(__file__),common_worker_lifecycle=pin(COMMON),pid=os.getpid(),inputs=inputs,terminal_inventory=terminal,native_review=pin(BANK),actual_advance=pin(ADVANCE),old_process_reconciliation=state['old_process_reconciliation'],stages=state['stages'],shared_numerical_slot=state['shared_numerical_slot'],maximum_single_thread_numerical_workers=2,threads_per_worker=1,no_controller_mutation=True,no_remote_operation=True,no_new_native_run=True,accepted=False)
                path=ATTEMPT/'completion_record.json';common.write_new(path,completion);verify_completion_record(path)
        print(json.dumps(dict(completion_record=pin(path))));return 0
    except BaseException as error:
        state.update(status='failure_preserved_no_retry',error=repr(error),finished_at=common.now());common.save_state(state_path,state);raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('registration','inventory','backup-proof'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--max-seconds',type=float,default=3600.);parser.add_argument('--collect-timeout',type=float,default=1800.);parser.add_argument('--ingest-timeout',type=float,default=1200.)
    args=parser.parse_args();assert 0<args.max_seconds<=7200 and 0<args.collect_timeout<=3600 and 0<args.ingest_timeout<=3600
    raise SystemExit(run(args))
if __name__=='__main__':main()
