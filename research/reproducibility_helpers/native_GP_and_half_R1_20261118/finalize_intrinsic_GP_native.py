"""Collect and ingest one fully preserved intrinsic GPU result, without submitting.

The verified CPU lifecycle supplies real Windows worker handles, immutable PID
receipts, single-thread slots, network isolation and operational watchdogs.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,os,time
from pathlib import Path

def pin(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def read(path):return json.loads(Path(path).read_bytes())
def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256'],'Bound source/input changed'
    return read(receipt['path'])
def save(path,value):
    path=Path(path);temporary=path.with_suffix('.pending.json')
    with temporary.open('w',encoding='utf8') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    os.replace(temporary,path)
def lifecycle(path):
    assert pin(path)['sha256']=='a86f3ae150e32691ea41200c6982294d3549063fddec2742ea43a7a85524598b'
    spec=importlib.util.spec_from_file_location('_verified_GP_CPU_lifecycle02',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def validate(registration):
    reg=read(registration)
    assert reg['schema']=='exact_intrinsic_GP_postprocessing_registration_v1' and reg['accepted'] is False
    assert pin(__file__)['sha256']==reg['finalizer']['sha256']
    for receipt in reg['bindings']:checked(receipt) if Path(receipt['path']).suffix=='.json' else assert_pin(receipt)
    doc=checked(reg['deployment']);request=checked(reg['expected_request'])
    assert doc['job']['kernel_slug']==reg['ref'] and doc['submission']['version_number']==1
    assert doc['request']==request['native_request'] and doc['parents']==[]
    assert reg['maximum_local_numerical_workers']==2 and reg['threads_per_worker']==1
    return reg,doc
def assert_pin(receipt):assert pin(receipt['path'])['sha256']==receipt['sha256']

def run(args):
    reg,doc=validate(args.registration);life=lifecycle(reg['lifecycle']['path'])
    output=Path(reg['output']).resolve();output.mkdir(parents=True,exist_ok=False)
    state_path=output/'runtime.json'
    state=dict(schema='intrinsic_GP_terminal_CPU_runtime_v1',pid=os.getpid(),status='waiting_for_preserved_exact_backup',started_at=life.now(),registration=pin(args.registration),deployment=reg['deployment'],stages=[],accepted=False,submissions=0)
    save(state_path,state);end=time.monotonic()+43200
    try:
        while time.monotonic()<end:
            validate(args.registration)
            observer=read(reg['observer']) if Path(reg['observer']).exists() else {}
            if observer:
                assert observer['ref']==reg['ref'] and observer['version']==1
                state.update(checked_at=life.now(),native_status=observer.get('task_status'),observer_status=observer['status']);save(state_path,state)
                if observer['status']=='terminal_backup_ready_for_independent_review':
                    if observer['task_status']!='COMPLETE':
                        state.update(status='terminal_failure_preserved_no_collection',finished_at=life.now());save(state_path,state);return 1
                    if not life.pid_alive(observer['pid']):break
            time.sleep(30)
        else:
            state.update(status='operational_wait_ended_no_collection',finished_at=life.now());save(state_path,state);return 2
        inventory=observer['terminal_inventory'];value=checked(inventory)
        assert value['session_status']=='COMPLETE' and value['ref']==reg['ref'] and value['version_number']==1
        assert value['status']=='backed_up' and value['backup_complete'] is True and value['listing_stale'] is False
        assert value['available_files']==value['downloaded_files']==len(value['files']) and not value['errors']
        frozen=output/'terminal_inventory.json'
        with frozen.open('xb') as stream:stream.write(Path(inventory['path']).read_bytes())
        life.ATTEMPT=output;life.REPO=Path(reg['repo'])
        bootstrap=output/'no_network_bootstrap';bootstrap.mkdir()
        (bootstrap/'sitecustomize.py').write_text(life.network_bootstrap_source(),encoding='utf8')
        factory=life._lock_factory();coordination=Path(reg['coordination_root'])
        bank=output/'native_review_01/verified_bank.json';advance=output/'advance_01/advance.json'
        collect=[reg['numerical_python'],'-B',str(Path(reg['repo'])/'tools/intrinsic_filtered_wang_gpu.py'),'--base-repo',reg['approved_repo'],'--collect',reg['deployment']['path'],'--inventory',str(frozen),'--output',str(bank.parent)]
        ingest=[reg['numerical_python'],'-B',str(Path(reg['repo'])/'tools/advance_intrinsic_filtered_wang.py'),'ingest','--bridge-lock',reg['bridge_lock']['path'],'--bank',str(bank),'--history',reg['history']['path'],'--expected-request',reg['expected_request']['path'],'--output',str(advance.parent),'--seed','20261118']
        with factory(Path(reg['deployment']['path']).parent/'GP_CPU_finalizer'),life.numerical_slot(factory,coordination,state,state_path):
            validate(args.registration);deadline=time.monotonic()+2400
            state.update(status='collecting_preserved_native_output',terminal_inventory=pin(frozen));save(state_path,state)
            life.run_child('collect',collect,1800,deadline,state,state_path)
            result=read(bank);assert result['schema']=='filtered_wang_verified_intrinsic_bank_v1'
            assert result['deployment']['sha256']==reg['deployment']['sha256'] and result['inventory']['sha256']==pin(frozen)['sha256']
            state.update(status='ingesting_actual_behavioral_cost',native_bank=pin(bank));save(state_path,state)
            life.run_child('ingest',ingest,600,deadline,state,state_path)
            state.update(status='native_bank_verified_actual_cost_ingested',advance=pin(advance),finished_at=life.now(),automatic_next_submission=False);save(state_path,state)
            record=dict(schema='exact_intrinsic_GP_terminal_completion_v1',status=state['status'],registration=pin(args.registration),deployment=reg['deployment'],native_bank=pin(bank),advance=pin(advance),cost_ledger=read(bank)['cost_ledger'],stages=state['stages'],shared_numerical_slot=state['shared_numerical_slot'],accepted=False,automatic_next_submission=False)
            with (output/'completion_record.json').open('x',encoding='utf8') as stream:json.dump(record,stream,indent=2);stream.write('\n')
        return 0
    except BaseException as error:
        state.update(status='failure_preserved_no_retry',error=repr(error),finished_at=life.now());save(state_path,state);raise

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--validate-only',action='store_true');a=p.parse_args()
    if a.validate_only:
        reg,doc=validate(a.registration);lifecycle(reg['lifecycle']['path']);print(json.dumps(dict(status='validated_no_collection',ref=reg['ref'],submissions=0)));return
    raise SystemExit(run(a))
if __name__=='__main__':main()
