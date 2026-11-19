"""Collect one fully preserved two-head paired R1 GPU result, without submitting.

The verified CPU lifecycle supplies real Windows worker handles, immutable PID
receipts, network isolation and operational watchdogs. The unchanged original
collector owns the shared numerical slot; this parent never takes a nested slot.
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
    assert reg['schema']=='exact_shared_W0_CowRest_wang_postprocessing_registration_v1' and reg['accepted'] is False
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
    state=dict(schema='shared_W0_CowRest_terminal_CPU_runtime_v1',pid=os.getpid(),status='waiting_for_preserved_exact_backup',started_at=life.now(),registration=pin(args.registration),deployment=reg['deployment'],stages=[],accepted=False,submissions=0)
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
        collect=[reg['numerical_python'],'-B',str(Path(reg['repo'])/'tools/collect_shared_W0_CowRest_wang.py'),'--base-repo',reg['approved_repo'],'--deployment',reg['deployment']['path'],'--inventory',str(frozen),'--output',str(bank.parent)]
        with factory(Path(reg['deployment']['path']).parent/'timing_CPU_finalizer'):
            validate(args.registration);deadline=time.monotonic()+2400
            state.update(status='collecting_preserved_native_output',terminal_inventory=pin(frozen));save(state_path,state)
            life.run_child('collect',collect,1800,deadline,state,state_path)
            result=read(bank);assert result['schema']=='shared_W0_CowRest_wang_verified_native_bank_v1'
            assert result['deployment']['sha256']==reg['deployment']['sha256'] and result['inventory']['sha256']==pin(frozen)['sha256']
            scope_review=output/'collection_scope.json'
            scores={r['role']:read(r['score']['path']) for r in result['records']}
            save(scope_review,dict(schema='W0_CowRest_native_collection_scope_v1',status='full_native_bank_scored_pending_independent_review',
                native_bank=pin(bank),J_reference=scores['reference']['objective']['J'],J_candidate=scores['candidate']['objective']['J'],
                five_guard_deltas=result['five_guard_deltas'],all_five_point_guards_nonworse=result['all_five_point_guards_nonworse'],
                full_images_per_role=720,repeats=[0],input_head_only_change=True,accepted=False))
            state.update(status='native_R1_bank_verified_pending_independent_review',scope_review=pin(scope_review),finished_at=life.now(),automatic_next_submission=False);save(state_path,state)
            record=dict(schema='exact_shared_W0_CowRest_wang_terminal_completion_v1',status=state['status'],registration=pin(args.registration),deployment=reg['deployment'],native_bank=pin(bank),scope_review=pin(scope_review),cost_ledger=read(bank)['cost_ledger'],stages=state['stages'],maximum_local_numerical_workers=2,threads_per_worker=1,shared_numerical_slot_owned_by_original_collector=True,parent_does_not_acquire_nested_slot=True,accepted=False,automatic_next_submission=False)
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
