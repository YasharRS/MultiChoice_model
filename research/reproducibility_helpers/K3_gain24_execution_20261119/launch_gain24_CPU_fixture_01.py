"""Source-pinned one-shot CPU technical check with the existing OS watchdog."""
import argparse,hashlib,importlib.util,json,os,time
from pathlib import Path
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);a=p.parse_args();reg=json.loads(a.registration.read_bytes())
    assert reg['technical_CPU_fixture_only'] and pin(__file__)==reg['launcher']
    assert all(pin(x['path'])==x for x in reg['pins'])
    path=Path(str(reg['output'])+'_operational_01');assert not path.exists() and not Path(reg['output']).exists();path.mkdir()
    spec=importlib.util.spec_from_file_location('_tau24_CPU_lifecycle',reg['lifecycle']['path']);life=importlib.util.module_from_spec(spec);spec.loader.exec_module(life)
    life.ATTEMPT=path;boot=path/'no_network_bootstrap';boot.mkdir();(boot/'sitecustomize.py').write_text(life.network_bootstrap_source(),encoding='utf8',newline='\n')
    state=dict(pid=os.getpid(),status='one_technical_CPU_fixture_running',started_at=life.now(),registration=pin(a.registration),
        stages=[],parent_holds_no_numerical_slot=True,new_DATA_paths=0,remote_submissions=0,accepted=False);sp=path/'runtime.json';life.save_state(sp,state)
    try:
        life.run_child('technical_CPU_fixture',[reg['python'],'-B',reg['worker']['path'],'--registration',str(a.registration.resolve())],
            reg['watchdog_seconds'],time.monotonic()+reg['watchdog_seconds'],state,sp)
        receipt=Path(reg['output'])/'technical_receipt.json';assert json.loads(receipt.read_bytes())['CPU_fixture_passed']
        state.update(status='technical_CPU_fixture_complete',technical_receipt=pin(receipt),finished_at=life.now());life.save_state(sp,state)
        print(json.dumps(dict(runtime=pin(sp),technical_receipt=pin(receipt))))
    except BaseException as error:
        state.update(status='failure_preserved',error=repr(error),finished_at=life.now());life.save_state(sp,state);raise
if __name__=='__main__':main()
