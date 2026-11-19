"""Bind independently checked terminal files to the preregistered reviewer."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json

B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
Q=Path(__file__).resolve().parent


def pin(p):
    p=Path(p).resolve();data=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))


def read(p):return json.loads(Path(p).read_bytes())


def main():
    plan=read(Q/'prospective_independent_review_plan_01.json')
    for receipt in [plan['source'],plan['collector'],plan['registered_gain_registry'],*plan['pins']]:
        assert pin(receipt['path'])['sha256']==receipt['sha256']
    final=O/'K3_global_gain_finalizer_01'
    runtime=read(final/'runtime.json')
    assert runtime['status']=='native_R1_bank_verified_pending_independent_review'
    spec=importlib.util.spec_from_file_location('_terminal_K3_lifecycle',plan['lifecycle']['path'])
    life=importlib.util.module_from_spec(spec);spec.loader.exec_module(life)
    assert not life.pid_alive(runtime['pid']), 'Wait for the original finalizer, never duplicate it'
    completion=read(final/'completion_record.json')
    for stage in completion['stages']:
        assert stage['exit_code']==stage['launcher_exit_code']==stage['worker_exit_code']==0
        assert stage['worker_confirmed_exited'] and stage['launcher_confirmed_exited']
        assert stage['process_receipts_immutable']
    bank=read(completion['native_bank']['path'])
    assert pin(completion['native_bank']['path'])['sha256']==completion['native_bank']['sha256']
    assert bank['schema']=='fixed_half_K3_global_gain_verified_native_bank_v1'
    inventory=read(bank['inventory']['path'])
    assert inventory['session_status']=='COMPLETE' and inventory['backup_complete']
    assert inventory['available_files']==inventory['downloaded_files']==len(inventory['files'])
    assert inventory['ref']=='yasharkhiabanian/t11-globalgain-0ae1e35a2d17' and inventory['version_number']==1
    assert not inventory['errors'] and inventory['listing_stale'] is False
    additional=[pin(final/'completion_record.json'),completion['native_bank'],completion['scope_review'],
        bank['inventory'],pin(final/'runtime.json')]
    additional += [record['endpoints'] for record in bank['records']]
    plan.update(schema='terminal_K3_global_gain_independent_native_R1_review_v1',
        bound_at=datetime.now(timezone.utc).isoformat(),prospective_plan=pin(Q/'prospective_independent_review_plan_01.json'))
    plan['pins']=list({p['path']:p for p in [*plan['pins'],*additional]}.values())
    path=Q/'terminal_independent_review_registration_01.json'
    with path.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(plan,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status='terminal_inputs_bound_once',registration=pin(path))))


if __name__=='__main__':main()
