"""Full-size deterministic CPU fixtures for the exact incumbent variance block."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from dataclasses import asdict
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from decision.synaptic_precision import SynapticCircuit
from decision.synaptic_precision_validation import fixture,single_inputs,snapshot,source_hashes
from decision.validation import compare_snapshots,_trial_snapshot
from decision.protected_kinetic_validation import load_index
from tools.kaggle_parallel_vision import write_json


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def bind(path):
    with Path(path).open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(Path(path).resolve()),sha256=digest)


def run(registration,output):
    output=Path(output).resolve();reg=read(registration)
    if output.exists():raise FileExistsError('Preserve each full-neuron physics attempt')
    for n,h in reg['source_sha256'].items():
        if bind(ROOT/n)['sha256']!=h:raise ValueError('Preregistered source changed: '+n)
    output.mkdir(parents=True);cpu,tick=time.process_time(),time.monotonic();tasks={};cases=[]
    for task,spec in reg['tasks'].items():
        cfg,schedule,replay,e,i=fixture(int(task[0]));folder=output/task;folder.mkdir()
        arrays=dict(initial_e=e,initial_i=i,rates=schedule.rates_hz)
        for n,v in replay.items():
            if v is not None:arrays[n+'_indices'],arrays[n+'_times_ms']=v
        fixturepath=folder/'fixture.npz';np.savez_compressed(fixturepath,**arrays)
        original=snapshot(cfg,schedule,replay,e,i,reference=True)
        default=snapshot(cfg,schedule,replay,e,i,[SynapticCircuit()]*2)
        equality=compare_snapshots(original,default)
        if not equality['passed']:raise ValueError('Default full2000 neuron circuit differs')
        path=folder/'default.npz';np.savez_compressed(path,**default)
        tasks[task]=dict(config=asdict(cfg),fixture=bind(fixturepath),default=bind(path),default_vs_original=equality)
        values=[SynapticCircuit.from_dict(dict(spec['circuit'],sensory_event_scale=a)) for a in reg['amplitudes']]
        for order,parameters in (('ab',values),('ba',values[::-1])):
            name=task+'_'+order;print('INCUMBENT_PRECISION_CPU '+name,flush=True)
            actual=snapshot(cfg,schedule,replay,e,i,parameters)
            path=folder/(name+'.npz');np.savez_compressed(path,**actual);checks={}
            for slot in (0,1):
                args=single_inputs(cfg,schedule,replay,e,i,slot)
                isolated=snapshot(*args,[parameters[slot]])
                dense=snapshot(*args,[parameters[slot]],dense=True)
                checks[str(slot)]=dict(isolated=compare_snapshots(isolated,_trial_snapshot(actual,slot,cfg)),
                    dense=compare_snapshots(dense,_trial_snapshot(actual,slot,cfg)))
                if not all(v['passed'] for v in checks[str(slot)].values()):raise ValueError('Full-size dense/replica isolation differs')
            cases.append(dict(id=name,task=task,parameters=[p.to_dict() for p in parameters],snapshot=bind(path),checks=checks))
    report=dict(schema='goal34_exact_incumbent_variance_CPU_physics',status='verified',passed=True,
        registration=bind(registration),source_hashes=source_hashes(),tasks=tasks,cases=cases,
        full_neurons_per_replica=2000,independent_replicas=2,technical_pulses_not_behavioral_data=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'report.json',report)
    def relative(spec):return dict(relative_path=Path(spec['path']).relative_to(output).as_posix(),sha256=spec['sha256'])
    index=dict(original_report=relative(bind(output/'report.json')),source_hashes=source_hashes(),tasks={})
    for task,spec in tasks.items():
        rows={'default':dict(parameters=[SynapticCircuit().to_dict()]*2,snapshot=relative(spec['default']))}
        rows.update({r['id']:dict(parameters=r['parameters'],snapshot=relative(r['snapshot'])) for r in cases if r['task']==task})
        index['tasks'][task[0]]=dict(config=spec['config'],fixture=relative(spec['fixture']),cases=rows)
    write_json(output/'index.json',index)
    for k in (3,4):load_index(output,k)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=run(a.registration,a.output);print(json.dumps(dict(status=r['status'],process_seconds=r['actual_process_seconds'])))
