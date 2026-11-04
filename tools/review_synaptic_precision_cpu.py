"""Review the new physical coordinates using the untouched original dense graph.

No new-graph builder or producer snapshot/replica comparison is called. The
original explicit graph receives literal physical constants before codegen.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from dataclasses import replace
from pathlib import Path
import argparse
import gc
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.model import build_network
from decision.validation import _snapshot
from tools.review_recurrence_ablation_cpu import compare,part,load
from tools.kaggle_parallel_vision import write_json
from tools.synaptic_precision_graph_source import verify


def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def original_dense(cfg,rates,replay,e,i,p):
    import brian2 as br
    model=build_network(cfg,stimulus_rates_hz=rates,replay=replay,monitor_state=True,implementation='dense')
    for group in (model.E,model.I):
        group.namespace['tau_AMPA']=p['ampa_decay_ms']*br.ms
        group.namespace['tau_GABA']=p['gaba_decay_ms']*br.ms
    model.I.tau=p['inhibitory_tau_ms']*br.ms
    pathway=model.objects['stimulus_e_connection'].pre
    old='gea_post += (2.1/25)*int(t >= stim_on)*int(t < stim_off)'
    if pathway.code!=old:raise ValueError('Original external sensory event changed')
    pathway.code='gea_post += (2.1/25)*'+repr(p['sensory_event_scale'])+'*int(t >= stim_on)*int(t < stim_off)'
    model.E.V=e*br.mV;model.I.V=i*br.mV;model.run()
    result=_snapshot(model);del model;gc.collect()
    return result


def review(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve completed and failed independent reviews')
    output.mkdir(parents=True);started=time.monotonic();cpu=time.process_time()
    reg=json.loads(registration.read_text(encoding='utf-8-sig'))
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Bound independent review source changed')
    path=Path(reg['CPU_reference']['path'])
    if bind(path)!=reg['CPU_reference']:raise ValueError('CPU proof bytes changed')
    report=json.loads(path.read_text());folder=path.parent
    if not report['passed'] or set(report['cases'])!={'3','4'}:raise ValueError('Both-task complete CPU proof required')
    for name,digest in report['source_hashes'].items():
        if sha(ROOT/'decision'/name)!=digest:raise ValueError('Producer source changed')
    verify(ROOT);checks={}
    impulses=report['isolated_impulse'];tau=np.asarray(impulses['tau_ms']);area=np.asarray(impulses['executed_area_ms'])
    expected=tau*(1.-np.power(1.-.1/tau,5000))
    if not impulses['passed'] or not np.allclose(area,expected,rtol=1e-12,atol=1e-13):
        raise ValueError('Independent impulse area identity failed')
    for k in (3,4):
        case=report['cases'][str(k)];cfg=WangConfig(**case['config'])
        if not case['passed'] or cfg.n_e+cfg.n_i!=2000 or cfg.batch_size!=2 or cfg.dt_ms!=.1:
            raise ValueError('Full-size physical fixture required')
        for spec in case['files'].values():
            if sha(folder/spec['path'])!=spec['sha256']:raise ValueError('Raw physical snapshot changed')
        default=load(folder/case['files']['default.npz']['path'])
        golden=reg['historical_defaults'][str(k)]
        if bind(golden['path'])!=golden:raise ValueError('Historical original default changed')
        default_check=compare(load(golden['path']),default,.1)
        if not default_check['passed']:raise ValueError('Default differs from historical physical reference')
        arrays=load(folder/case['files']['fixture.npz']['path']);data=load(folder/case['files']['mixed_ab.npz']['path'])
        replays=[]
        for slot,p in enumerate(report['parameter_cases']['mixed_ab']):
            single=replace(cfg,batch_size=1);replay={}
            for label,size in (('background_e',cfg.n_e),('background_i',cfg.n_i)):
                idx=arrays[label+'_indices'];keep=(idx>=slot*size)&(idx<(slot+1)*size)
                replay[label]=(idx[keep]-slot*size,arrays[label+'_times_ms'][keep])
            replay['stimulus_e']=None
            rate=RateSchedule(arrays['rates'][:,slot:slot+1]);e=arrays['initial_e'][slot*cfg.n_e:(slot+1)*cfg.n_e]
            i=arrays['initial_i'][slot*cfg.n_i:(slot+1)*cfg.n_i]
            print('SYNAPTIC_INDEPENDENT_DENSE '+json.dumps(dict(task=k,slot=slot)),flush=True)
            dense=original_dense(single,rate,replay,e,i,p)
            target=output/f'original_dense_K{k}_slot{slot}.npz';np.savez_compressed(target,**dense)
            comparison=compare(dense,part(data,cfg,slot),.1)
            if not comparison['passed']:raise ValueError('Original explicit dense physical control differs')
            replays.append(dict(slot=slot,parameters=p,arrays=bind(target),comparison=comparison))
        checks[str(k)]=dict(historical_default=default_check,original_dense_replays=replays,
            producer_isolation_and_sensitivity=case['checks'])
    result=dict(schema='independent_synaptic_precision_full_neuron_CPU_v30',status='verified',
        registration=bind(registration),CPU_reference=reg['CPU_reference'],checks=checks,
        graph_reversible=True,independent_dense_runs=4,new_human_fits=0,new_GPU_submissions=0,
        actual_CUDA_not_yet_verified=True,mean_matching_not_tested_as_a_human_fit=True,
        human_fit_accepted=False,protected_best_changed=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-started)
    write_json(output/'review.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=review(args.registration,args.output)
    print(json.dumps(dict(status=value['status'])),flush=True)
