"""Full-neuron deterministic CPU fixtures for the preregistered time constants.

This prepares future CPU/CUDA checks; it neither evaluates human fit nor runs
new Kaggle jobs. Original neuronal equations, clocks and comparison tolerances
are used unchanged. NMDA decay changes effective charge as well as persistence.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
import argparse,json,hashlib,time
from dataclasses import asdict
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from decision.extended import ExtendedCircuit
from decision.extended_validation import fixture,cpu_snapshot,single_inputs,source_hashes
from decision.validation import compare_snapshots,_trial_snapshot


def bind(path):
    p=Path(path).resolve()
    with p.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(p),sha256=h)


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')


def run(proposal,output):
    proposal,output=Path(proposal).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every physical validation attempt')
    reg=json.loads(proposal.read_text(encoding='utf-8-sig'));start,cpu=time.monotonic(),time.process_time()
    cfg,schedule,replay,e,i=fixture(3)
    if cfg.batch_size!=2 or cfg.n_e+cfg.n_i!=2000 or cfg.dt_ms!=.1:raise ValueError('Full reference circuit/clock required')
    output.mkdir(parents=True)
    arrays=dict(initial_e=e,initial_i=i,rates=schedule.rates_hz)
    for name,value in replay.items():
        if value is not None:arrays[name+'_indices'],arrays[name+'_times_ms']=value
    np.savez_compressed(output/'fixture.npz',**arrays)
    default=ExtendedCircuit();baseline=cpu_snapshot(cfg,schedule,replay,e,i,[default,default])
    original=cpu_snapshot(cfg,schedule,replay,e,i,reference=True)
    baseline_check=compare_snapshots(original,baseline)
    if not baseline_check['passed']:raise ValueError('Default runtime network differs from original Wang')
    np.savez_compressed(output/'default.npz',**baseline)
    cases=[]
    for point in reg['points']:
        parameters=ExtendedCircuit(excitatory_tau_ms=point['excitatory_tau_ms'],tau_nmda_ms=point['tau_nmda_ms'])
        for order,values in [('ab',[default,parameters]),('ba',[parameters,default])]:
            name=point['id']+'_'+order
            print('TIME_SCALE_CPU '+json.dumps(dict(case=name,full_neurons_per_replica=2000)),flush=True)
            snapshot=cpu_snapshot(cfg,schedule,replay,e,i,values)
            checks={}
            for slot in (0,1):
                isolated=cpu_snapshot(*single_inputs(cfg,schedule,replay,e,i,slot),[values[slot]])
                checks[str(slot)]=compare_snapshots(isolated,_trial_snapshot(snapshot,slot,cfg))
            changed_slot=1 if order=='ab' else 0
            changed=_trial_snapshot(snapshot,changed_slot,cfg)
            same_slot=_trial_snapshot(baseline,changed_slot,cfg)
            observable=not np.allclose(changed['e_state_V_mV'],same_slot['e_state_V_mV'],rtol=1e-9,atol=1e-12)
            if not all(c['passed'] for c in checks.values()) or not observable:
                raise ValueError('Runtime time constant must enter voltage and preserve replica isolation')
            path=output/(name+'.npz');np.savez_compressed(path,**snapshot)
            cases.append(dict(id=name,parameters=[p.to_dict() for p in values],snapshot=bind(path),relative_path=path.name,
                              isolated_replica_checks=checks,changed_parameter_enters_voltage=bool(observable),passed=True))
            write(output/'progress.json',dict(status='running',case=name,cases_done=len(cases),cases_total=8,pid=os.getpid()))
    report=dict(schema='bounded_time_scale_full_neuron_CPU_fixtures_v29',passed=True,proposal=bind(proposal),
        generator=bind(__file__),source_hashes=source_hashes(),config=asdict(cfg),
        full_neurons_per_replica=2000,replicas=2,dt_ms=.1,dtype='float64',default_vs_original=baseline_check,
        fixture=dict(bind(output/'fixture.npz'),relative_path='fixture.npz'),default=dict(bind(output/'default.npz'),relative_path='default.npz'),cases=cases,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,
        CUDA_execution_pending=True,new_Kaggle_submissions=0,human_fit_evaluated=False,goal_complete=False)
    write(output/'report.json',report);write(output/'progress.json',dict(status='CPU_fixture_terminal_CUDA_pending',cases_done=8,cases_total=8,pid=os.getpid()))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--proposal',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=run(a.proposal,a.output);print(json.dumps(dict(passed=v['passed'],cases=len(v['cases']))))
