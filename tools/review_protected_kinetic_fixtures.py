"""Review saved CPU arrays and physical parameter vectors without rerunning."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from decision.config import WangConfig
from decision.validation import compare_snapshots,_trial_snapshot
from decision.synaptic_precision_validation import source_hashes
from tools.log_gain_native_api import read,bind,sha
from tools.kaggle_parallel_vision import write_json


def arrays(spec):
    if bind(spec['path'])!=spec:raise ValueError('Saved CPU fixture changed')
    with np.load(spec['path'],allow_pickle=False) as z:return {n:z[n].copy() for n in z.files}


def review(fixture,output):
    fixture,output=Path(fixture).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent CPU review')
    cpu,tick=time.process_time(),time.monotonic();saved=read(fixture/'report.json');regspec=saved['registration'];reg=read(regspec['path'])
    if bind(regspec['path'])!=regspec or source_hashes()!=saved['source_hashes']:raise ValueError('Registered model orprogram changed')
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered CPU checker changed')
    if len(saved['cases'])!=8 or set(saved['tasks'])!={'3class','4class'}:raise ValueError('All fournewvalues inbothslotorders required')
    tasks={};checks=[]
    for task,spec in saved['tasks'].items():
        cfg=WangConfig(**spec['config']);original=arrays(spec['original']);default=arrays(spec['default']);arrays(spec['fixture'])
        if cfg.n_e!=1600 or cfg.n_i!=400 or cfg.batch_size!=2 or cfg.dt_ms!=.1:raise ValueError('CPUtestcircuitwasreduced')
        if not compare_snapshots(original,default)['passed']:raise ValueError('Original/default parity failed')
        tasks[task]=(cfg,default)
    expected={(p['id']+'_'+order) for p in reg['points'] for order in ('ab','ba')}
    if {c['id'] for c in saved['cases']}!=expected:raise ValueError('Physicalpointcoverage changed')
    for c in saved['cases']:
        cfg,default=tasks[c['task']];actual=arrays(c['snapshot']);slot=1 if c['id'].endswith('_ab') else 0
        for i in (0,1):
            if not compare_snapshots(arrays(c['isolated'][str(i)]),_trial_snapshot(actual,i,cfg))['passed']:raise ValueError('Replica isolation failed')
        if c['dense'] and not compare_snapshots(arrays(c['dense']),_trial_snapshot(actual,slot,cfg))['passed']:raise ValueError('Independent denseparity failed')
        field=c['sensitivity_field']
        if np.allclose(_trial_snapshot(actual,slot,cfg)[field],_trial_snapshot(default,slot,cfg)[field],rtol=1e-9,atol=1e-12):raise ValueError('Newparameterdoesnotenterexecutedstate')
        values=arrays(c['parameter_vectors'])
        for name,changed in c['point']['changed'].items():
            key=name
            if name=='gaba_decay_ms':key+='_'+('e')
            expected_values=np.repeat([p[name] for p in c['parameters']],cfg.n_i if name=='inhibitory_tau_ms' else cfg.n_e)
            np.testing.assert_array_equal(values[key],expected_values)
        checks.append(dict(case=c['id'],dense_parity_checked=c['dense'] is not None,replica_isolation=True,physical_state_sensitive=True,parameter_vectors=True))
    result=dict(schema='independently_reviewed_protected_kinetic_CPU_fixtures_v30',status='verified_CPU_only_CUDA_and_native_images_pending',fixture=bind(fixture/'report.json'),
        registration=regspec,checked=checks,full_neurons_per_replica=2000,replicas=2,dt_ms=.1,new_neural_human_data=0,
        GPU_execution_verified=False,human_fit_evaluated=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fixtures',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=review(a.fixtures,a.output);print(json.dumps(dict(status=r['status'],cases=len(r['checked']))))
