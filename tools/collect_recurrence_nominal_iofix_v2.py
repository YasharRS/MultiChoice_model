"""Original neural replay plus independent actual-argument payload verification."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.collect_recurrence_nominal import collect as collect_original
from tools.review_standalone_readback_v2 import verify_receipt
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.seal_nmda_charge_image_review import read,meta
from tools.kaggle_parallel_vision import write_json


def arrays(path):
    with np.load(path,allow_pickle=False) as a:return {n:a[n] for n in a.files}


def collect(jobs,state,output):
    cpu,tick=time.process_time(),time.monotonic();jobs,state,output=map(Path,(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent corrective collection')
    base=state.parent/'verified_01/original_physics_review.json'
    physical=read(base)
    if (physical['status']!='verified' or physical['jobs_manifest']!=meta(jobs)
            or physical['terminal_state']!=meta(state)):
        raise ValueError('Exact already completed independent physics review required')
    original_registration=read(ROOT/'research/TRUE_RECURRENCE_IO_CONTROLLER_20261103_v29.json')
    if meta(ROOT/'tools/collect_recurrence_nominal.py')['sha256']!=original_registration['source_sha256']['tools/collect_recurrence_nominal.py']:
        raise ValueError('Original physical-review interpretation changed')
    for entry in physical['jobs']:
        if meta(entry['inventory']['path'])!=entry['inventory']:
            raise ValueError('Previously reviewed exact terminal inventory changed')
    manifest,deployment=read(jobs),read(state);checks=[]
    for job in manifest['jobs']:
        k=job['n_choices'];inv=WindowsArtifactInventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,
            deployment['jobs'][job['job']],state.parent)
        source='wang_code/'+job['bundle_sha256'][:16]+'/validation_evidence/recurrence/'
        reference=inv.json(source+'report.json');old=inv.json(source+'retained/report.json')
        fixture=arrays(inv.get(source+'retained/'+old['cases'][str(k)]['files']['fixture.npz']['path']))
        case_checks=[]
        for gpu in (0,1):
            folder=f'human_outputs/K{k}/gpu{gpu}/'
            for name,parameters in reference['parameter_cases'].items():
                case_checks.append(verify_receipt(inv,folder+'gate/'+name+'_arguments.json',parameters,fixture['rates']))
            default=np.zeros((30000,20,k))
            for slot in range(20):
                default[500:10500,slot,:]=40*(1-.256/(k-1))
                default[500:10500,slot,slot%k]=40*(1+.256)
            for phase in ('sequential','parallel'):
                case_checks.append(verify_receipt(inv,folder+phase+'_arguments.json',
                    [job['recurrence_points'][0]]*20,default))
            for phase in ('background_control','rotating_g1','rotating_g4','rotating_g16','rotating_g64'):
                prefix=folder+'nominal/'+phase+'/';raw=arrays(inv.get(prefix+'activity.npz'))
                tape=np.zeros((30000,20,k));tape[500:10500]=raw['stimulus_rates_hz']
                case_checks.append(verify_receipt(inv,prefix+'arguments.json',
                    [job['recurrence_points'][gpu]]*20,tape))
        if len(case_checks)!=42:raise ValueError('Every gate, replay and nominal argument load must be verified')
        checks.append(dict(task=f'{k}class',ref=job['kernel_slug'],verified_receipts=len(case_checks),checks=case_checks))
    result=dict(physical,schema='independently_verified_recurrence_case_safe_bank_v29',
        original_neural_physics_review=meta(base),runtime_argument_readback=checks,
        all84argument_receipts_independently_verified=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','state','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],native_control_paths=r['new_native_control_paths'])))
