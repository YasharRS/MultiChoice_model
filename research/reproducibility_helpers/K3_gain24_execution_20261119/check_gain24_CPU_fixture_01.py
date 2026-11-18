"""Execute only the deterministic12ms physical CPU validation, with no DATA fit."""
import argparse,hashlib,importlib.util,json,os,sys,time
from pathlib import Path
CPU_START=time.process_time();WALL_START=time.monotonic()
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True

def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))

def main():
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);a=p.parse_args();reg=json.loads(a.registration.read_bytes())
    assert reg['technical_CPU_fixture_only'] and pin(__file__)==reg['worker']
    for r in reg['pins']:assert pin(r['path'])==r
    sys.path.insert(0,reg['repo'])
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    path=Path(reg['fixture']['path']);out=Path(reg['output']);assert not out.exists()
    spec=importlib.util.spec_from_file_location('decision._prospective_tau24_fixture',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with numerical_slot(state_lock,Path(reg['repo']).parent/'work/native_intrinsic_observer_coordination'):
        result=module.run(out,3,3000,cpu_only=True)
    assert result['passed'] and not result['cpu_cuda_validated']
    assert set(result['cases'])=={'default','mixed_ab','mixed_ba','target_tau24_ab','target_tau24_ba','target_tau24_pair'}
    assert all(result['cases'][c][f'isolated_slot_{i}']['passed'] for c in ('mixed_ab','target_tau24_ab','target_tau24_ba','target_tau24_pair') for i in range(2))
    receipt=dict(schema='gain24_six_case_technical_CPU_fixture_receipt_v1',registration=pin(a.registration),worker=pin(__file__),
        fixture_report=pin(out/'report.json'),CPU_fixture_passed=True,GPU_validation_still_required=True,
        new_human_DATA_paths=0,remote_submissions=0,behavioral_fit=False,accepted=False,
        process_CPU_seconds=time.process_time()-CPU_START,wall_seconds=time.monotonic()-WALL_START,threads=1)
    with (out/'technical_receipt.json').open('x',encoding='utf8',newline='\n') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps(receipt))
if __name__=='__main__':main()
