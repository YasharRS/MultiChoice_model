"""One-shot shared-slot/watchdog launcher for registered W0 local diagnostic."""
import argparse,hashlib,importlib.util,json,os,sys,time
from pathlib import Path
sys.dont_write_bytecode=True
IND=Path(__file__).resolve().parent
COMMON=IND/'cpu_terminal_stage_lifecycle_02.py'
COMMON_SHA='a86f3ae150e32691ea41200c6982294d3549063fddec2742ea43a7a85524598b'
NUM=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/work/vision_runtime/Scripts/python.exe')
COORD=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/work/native_intrinsic_observer_coordination')
def pin(path):
    p=Path(path).resolve();b=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--registration',type=Path,required=True);args=parser.parse_args()
    reg_path=args.registration.resolve();reg=json.loads(reg_path.read_text(encoding='utf-8-sig'))
    assert reg['schema']=='W0_CupPear_rank_one_local_diagnostic_registration_v1' and reg['authorized_local_diagnostic_only'] is True
    assert pin(__file__)['sha256']==reg['launcher']['sha256'] and pin(COMMON)['sha256']==COMMON_SHA==reg['common_lifecycle']['sha256']
    assert 0<reg['watchdog_seconds']<=120 and Path(reg['numerical_python']).resolve()==NUM.resolve() and Path(reg['coordination_root']).resolve()==COORD.resolve()
    for receipt in [reg['algorithm'],*reg['source_pins']]:assert pin(receipt['path'])['sha256']==receipt['sha256'],receipt['path']
    output=Path(reg['output']).resolve();assert not output.exists(),'Prior local diagnostic attempt preserved; no rerun'
    output.mkdir();attempt=output/'local_CPU_attempt_01';attempt.mkdir()
    spec=importlib.util.spec_from_file_location('_W0_local_rank_one_watchdog',COMMON);common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common);common.ATTEMPT=attempt
    bootstrap=attempt/'no_network_bootstrap';bootstrap.mkdir();(bootstrap/'sitecustomize.py').write_text(common.network_bootstrap_source(),encoding='utf8',newline='\n')
    (output/'prospective_registration.json').write_bytes(reg_path.read_bytes())
    state_path=attempt/'runtime.json';state=dict(schema='W0_registered_local_rank_one_runtime_v1',pid=os.getpid(),started_at=common.now(),status='waiting_for_shared_slot',registration=pin(reg_path),stages=[],maximum_numerical_workers=2,threads_per_worker=1,accepted=False)
    common.save_state(state_path,state)
    try:
        with common.numerical_slot(common._lock_factory(),COORD,state,state_path):
            command=[str(NUM),'-B',reg['algorithm']['path'],'--registration',str(reg_path)]
            common.run_child('one_registered_local_diagnostic',command,reg['watchdog_seconds'],time.monotonic()+reg['watchdog_seconds'],state,state_path)
            result=output/'diagnostic.json';assert result.is_file();report=json.loads(result.read_text());assert report['registration']['sha256']==pin(reg_path)['sha256']
            assert report['cost']['threads']==1 and report['new_native_runs']==0 and report['no_API'] is True and report['accepted'] is False
            state.update(status='registered_diagnostic_complete',diagnostic=pin(result),qualification=report['diagnostic']['qualified'],finished_at=common.now());common.save_state(state_path,state)
        print(json.dumps(dict(diagnostic=pin(result),qualified=report['diagnostic']['qualified'],runtime=pin(state_path))));return 0
    except BaseException as error:
        state.update(status='failure_preserved_no_retry',error=repr(error),finished_at=common.now());common.save_state(state_path,state);raise
if __name__=='__main__':raise SystemExit(main())
