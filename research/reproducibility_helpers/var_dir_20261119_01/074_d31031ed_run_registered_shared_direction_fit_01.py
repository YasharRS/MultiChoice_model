"""Fit one source-pinned shared direction once, with the existing CPU watchdog."""
import argparse,hashlib,importlib.util,json,os,time
from pathlib import Path

def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))

def main():
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);a=p.parse_args()
    reg=json.loads(a.registration.read_bytes())
    assert reg['local_shared_direction_fit_only'] is True and reg['worker_acquires_numerical_slot'] is True
    assert reg['maximum_global_single_thread_workers']==2 and reg['threads_per_worker']==1
    for receipt in (reg['source'],reg['launcher'],reg['lifecycle'],*reg['pins']):
        assert pin(receipt['path'])['sha256']==receipt['sha256'],receipt['path']
    assert pin(__file__)['sha256']==reg['launcher']['sha256']
    assert reg['lifecycle']['sha256']=='a86f3ae150e32691ea41200c6982294d3549063fddec2742ea43a7a85524598b'
    assert 0<reg['worker_watchdog_seconds']<=180
    destination=Path(reg['output']);attempt=Path(str(destination)+'_operational_01')
    assert not destination.exists() and not attempt.exists(),'Preserve and reconcile prior attempts'
    attempt.mkdir()
    spec=importlib.util.spec_from_file_location('_registered_readonly_lifecycle',reg['lifecycle']['path'])
    life=importlib.util.module_from_spec(spec);spec.loader.exec_module(life);life.ATTEMPT=attempt
    boot=attempt/'no_network_bootstrap';boot.mkdir()
    (boot/'sitecustomize.py').write_text(life.network_bootstrap_source(),encoding='utf8',newline='\n')
    sp=attempt/'runtime.json';state=dict(pid=os.getpid(),status='running_one_shared_direction_fit',registration=pin(a.registration),
        started_at=life.now(),stages=[],parent_holds_no_numerical_slot=True,accepted=False)
    life.save_state(sp,state)
    try:
        command=[reg['numerical_python'],'-B',reg['source']['path'],'--registration',str(a.registration.resolve())]
        life.run_child('shared_direction_fit',command,reg['worker_watchdog_seconds'],time.monotonic()+reg['worker_watchdog_seconds'],state,sp)
        result=destination/'report.json';value=json.loads(result.read_bytes())
        assert value['new_fits'] in (5,6) and value['no_API'] and value['new_native_runs']==0 and not value['accepted']
        assert value['registration']['sha256']==pin(a.registration)['sha256']
        state.update(status='shared_direction_fit_complete',report=pin(result),finished_at=life.now());life.save_state(sp,state)
        print(json.dumps(dict(report=pin(result),runtime=pin(sp))));return 0
    except BaseException as error:
        state.update(status='failure_preserved_no_retry',error=repr(error),finished_at=life.now());life.save_state(sp,state);raise

if __name__=='__main__':raise SystemExit(main())
