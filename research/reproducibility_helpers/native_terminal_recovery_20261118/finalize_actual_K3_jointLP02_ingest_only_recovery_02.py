"""One-shot ingest-only recovery after successful collection and failed guard bookkeeping.

Never invokes the producer collector. The failed runtime and overwritten guard
remain evidence; only independent raw/scalar review can admit the science.
"""
import argparse,datetime,hashlib,importlib.util,json,os,sys,time
from contextlib import ExitStack
from pathlib import Path
sys.dont_write_bytecode=True
IND=Path(__file__).resolve().parent
OLD=IND/'finalize_actual_K3_jointLP02_terminal_cpu_01.py'
OLD_SHA='4829c6a1b58ad833f9d708d2e08837b89384067dd7b3688454b12d1e66b8e839'
LIFECYCLE=IND/'cpu_terminal_stage_lifecycle_02.py'
LIFECYCLE_SHA='a86f3ae150e32691ea41200c6982294d3549063fddec2742ea43a7a85524598b'
def load(path,sha,name):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha,('Changed source',str(path))
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
old=load(OLD,OLD_SHA,'_preserved_K3_CPU_finalizer_01')
OUT=old.OUT;ROUND=old.ROUND;BANK=old.BANK;ADVANCE=old.ADVANCE
FAILED=ROUND/'cpu_terminal_finalization_01/runtime.json'
ATTEMPT=ROUND/'cpu_ingest_only_recovery_02'
NOTE='Original collector exited 0 and wrote the complete pinned bank. Its stage-level post-exit check failed because nested Python overwrote the shared startup receipt. That missing original guard is not recreated or treated as passed. This recovery runs ingest only; independent raw/scalar replay is still required.'

def lc():return load(LIFECYCLE,LIFECYCLE_SHA,'_K3_per_process_cpu_lifecycle_02')
def validate(registration_path,rehash=True):
    registration=old.read(registration_path)
    assert registration['schema']=='K3_joint_R3_ingest_only_recovery_registration_v2' and registration['approved_to_ingest_existing_bank_once'] is True
    assert old.same_pin(registration['recovery_helper'],old.pin(__file__)) and old.same_pin(registration['lifecycle'],old.pin(LIFECYCLE))
    failed=old.checked(registration['failed_runtime']);assert Path(registration['failed_runtime']['path']).resolve()==FAILED.resolve()
    assert failed['status']=='failure_preserved_no_retry' and len(failed['stages'])==1
    stage=failed['stages'][0]
    assert stage['stage']=='collect' and stage['exit_code']==stage['launcher_exit_code']==stage['worker_exit_code']==0
    assert stage['confirmed_exited'] is True and stage['launcher_confirmed_exited'] is True and stage['worker_confirmed_exited'] is True
    assert stage['watchdog_expired'] is False and 'Changed pin' in stage['error'] and 'collect_network_guard.json' in stage['error']
    assert old.same_pin(registration['collect_log'],old.pin(stage['log']['path'])) and old.same_pin(stage['log'],registration['collect_log'])
    assert old.same_pin(registration['overwritten_guard_evidence'],old.pin(stage['network_guard']['path']))
    overwritten=old.checked(registration['overwritten_guard_evidence']);assert overwritten['stage_nonce']==stage['stage_nonce'] and overwritten['network_disabled'] is True and overwritten['pid']!=stage['worker_pid']
    assert registration['overwritten_guard_evidence']['sha256']!=stage['network_guard']['sha256']
    inputs,controller,job=old.validate_inputs(failed['inputs']['registration']['path'],failed['inputs']['inventory']['path'],failed['inputs']['backup_proof']['path'],rehash)
    assert inputs==failed['inputs']
    assert stage['command']==old.commands(controller,job,failed['terminal_inventory'])['collect']
    actual_terminal,_,_=old.inventory_check(failed['terminal_inventory']['path'],rehash);assert old.same_pin(actual_terminal,failed['terminal_inventory'])
    assert old.same_pin(registration['existing_native_bank'],old.pin(BANK))
    bank=old.checked(registration['existing_native_bank']);old.flags(bank)
    assert bank['schema']=='filtered_wang_verified_exploratory_intrinsic_bank_v1' and bank['status']=='independently_verified_native_bank' and bank['baseline_working_replay_passed'] is True
    assert bank['raw_human_outcomes_used'] is False and bank['inventory']['sha256']==actual_terminal['sha256'] and bank['deployment']['sha256']==old.DEPLOYMENT_SHA
    assert len(bank['records'])==2 and all(r['repeat_ids']==[0,1,2] and r['native_controls_eligible'] is True for r in bank['records'])
    for record in bank['records']:
        rows=old.checked(record['endpoints']);old.checked(record['native_validation'])
        assert len(rows)==1620 and {(r['repeat'],r['index']) for r in rows}=={(r,i) for r in range(3) for i in range(540)}
    assert old.same_pin(registration['existing_cost_ledger'],bank['cost_ledger']);old.checked(bank['cost_ledger'])
    evidence=dict(failed_runtime=registration['failed_runtime'],completed_collect_stage=stage,collect_log=registration['collect_log'],overwritten_guard_evidence=registration['overwritten_guard_evidence'],existing_native_bank=registration['existing_native_bank'],existing_cost_ledger=registration['existing_cost_ledger'],original_collect_guard_preserved_as_failed=True,collector_reexecuted=False,explanation=NOTE)
    return inputs,controller,job,failed,evidence

def verify_completion_record(path,rehash=True):
    completed=old.read(path)
    assert completed['schema']=='independent_K3_joint_R3_cpu_ingest_recovery_completion_v2' and completed['status']=='complete_native_bank_and_ingest' and completed['stage']=='cpu_ingest_only_recovery_ingested'
    inputs,controller,job,failed,evidence=validate(completed['recovery_registration']['path'],rehash)
    assert completed['inputs']==inputs and completed['reused_collect_evidence']==evidence
    assert old.same_pin(completed['finalizer'],old.pin(__file__)) and old.same_pin(completed['lifecycle'],old.pin(LIFECYCLE))
    assert completed['ref']==old.REF and completed['version_number']==1 and completed['collector_reexecuted'] is False and completed['no_controller_mutation'] is True and completed['no_remote_operation'] is True and completed['no_new_native_run'] is True and completed['accepted'] is False
    assert len(completed['stages'])==1
    event=completed['stages'][0];assert event['stage']=='ingest' and event['command']==old.commands(controller,job,failed['terminal_inventory'])['ingest'] and event['exit_code']==0 and not event.get('watchdog_expired',False)
    assert old.same_pin(event['log'],old.pin(event['log']['path']));lc().verify_stage_process(event)
    assert old.same_pin(completed['native_review'],old.pin(BANK)) and old.same_pin(completed['actual_advance'],old.pin(ADVANCE))
    assert completed['terminal_inventory']==failed['terminal_inventory']
    advanced=old.checked(completed['actual_advance']);old.flags(advanced)
    assert advanced['native_bank']['sha256']==completed['native_review']['sha256'] and advanced['parent_history']['sha256']==job['prior_history']['sha256'] and advanced['remote_submissions']==0 and advanced['final_identity_locked'] is False
    return completed

def run(args):
    assert not ATTEMPT.exists() and not ADVANCE.parent.exists(),'Preserve prior recovery or ingest output; do not retry automatically'
    inputs,controller,job,failed,evidence=validate(args.registration)
    assert all(not old.pid_alive(pid) for pid in (16568,failed['pid'])),'Earlier observer/finalizer must be stopped'
    lifecycle=lc();lifecycle.ATTEMPT=ATTEMPT
    ATTEMPT.mkdir();state_path=ATTEMPT/'runtime.json'
    state=dict(schema='K3_joint_R3_ingest_only_recovery_runtime_v2',pid=os.getpid(),status='validating_existing_bank_without_recollecting',started_at=old.now(),stages=[],recovery_registration=old.pin(args.registration),inputs=inputs,reused_collect_evidence=evidence,accepted=False);old.save_state(state_path,state)
    try:
        coordination=Path(controller['runtime']['coordination_root']);factory=old._lock_factory()
        with ExitStack() as stack:
            for lockpath in (OUT/'K3n3h/controller',Path(job['deployment']['path']).parent/'adaptive_observer_controller',coordination/('exact_job_'+old.digest(dict(ref=old.REF,version=1)))):stack.enter_context(factory(lockpath))
            assert old.same_pin(inputs['original_controller'],old.pin(old.CONTROLLER))
            bootstrap=ATTEMPT/'no_network_bootstrap';bootstrap.mkdir();(bootstrap/'sitecustomize.py').write_text(lifecycle.network_bootstrap_source(),encoding='utf8',newline='\n')
            with lifecycle.numerical_slot(factory,coordination,state,state_path):
                state['status']='ingesting_existing_completed_native_bank';old.save_state(state_path,state)
                command=old.commands(controller,job,failed['terminal_inventory'])['ingest']
                lifecycle.run_child('ingest',command,args.timeout,time.monotonic()+args.timeout,state,state_path)
                assert ADVANCE.is_file() and old.same_pin(evidence['existing_native_bank'],old.pin(BANK))
                state.update(status='complete_native_bank_and_ingest',finished_at=old.now(),actual_advance=old.pin(ADVANCE));old.save_state(state_path,state)
                completed=dict(schema='independent_K3_joint_R3_cpu_ingest_recovery_completion_v2',status=state['status'],stage='cpu_ingest_only_recovery_ingested',ref=old.REF,version_number=1,pid=os.getpid(),finalizer=old.pin(__file__),lifecycle=old.pin(LIFECYCLE),recovery_registration=old.pin(args.registration),inputs=inputs,reused_collect_evidence=evidence,terminal_inventory=failed['terminal_inventory'],native_review=old.pin(BANK),actual_advance=old.pin(ADVANCE),stages=state['stages'],shared_numerical_slot=state['shared_numerical_slot'],old_process_reconciliation=failed['old_process_reconciliation'],collector_reexecuted=False,no_controller_mutation=True,no_remote_operation=True,no_new_native_run=True,accepted=False,provenance_note=NOTE)
                path=ATTEMPT/'completion_record.json';old.write_new(path,completed);verify_completion_record(path)
        print(json.dumps(dict(completion_record=old.pin(path)),allow_nan=False));return 0
    except BaseException as error:
        state.update(status='failure_preserved_no_retry',error=repr(error),finished_at=old.now());old.save_state(state_path,state);raise

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--registration',type=Path,required=True);parser.add_argument('--timeout',type=float,default=1200.);args=parser.parse_args();assert 0<args.timeout<=3600
    raise SystemExit(run(args))
if __name__=='__main__':main()
