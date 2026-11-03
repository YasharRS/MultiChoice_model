"""Short full-neuron CPU proof for a separate true recurrence-off control."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
from dataclasses import fields
from datetime import datetime,timezone
import argparse,gc,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from decision.extended_validation import fixture,single_inputs
from decision.validation import _snapshot,_trial_snapshot,compare_snapshots
from decision.recurrence_ablation import RecurrenceCircuit,build_recurrence_network
from decision.nmda_charge import charge_matched_scale
from tools.nmda_charge_image_api import read,bind,sha
from tools.kaggle_parallel_vision import write_json


def snapshot(cfg,schedule,replay,e,i,parameters,dense=False):
    import brian2 as br
    model=build_recurrence_network(cfg,parameters=parameters[0] if dense else RecurrenceCircuit(),
        stimulus_rates_hz=schedule,replay=replay,monitor_state=True,
        implementation='dense' if dense else 'population_exact')
    if not dense:model.set_parameters(parameters)
    model.E.V=e*br.mV;model.I.V=i*br.mV
    dense_zero=None
    if dense and parameters[0].recurrent_E_switch==0.:
        dense_zero={name:int(np.count_nonzero(np.asarray(model.objects[name].w[:])))
                    for name in ('ampa_ee','ampa_ei','nmda_ee','nmda_ei')}
        if any(dense_zero.values()):raise ValueError('Dense reference has nonzero recurrent excitatory weights')
    model.run();value=_snapshot(model)
    del model;gc.collect()
    return value,dense_zero


def run(registration):
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration)
    for name,h in reg['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Registered ablation source changed')
    original=read(reg['retained_CPU_reference']['path'])
    if bind(reg['retained_CPU_reference']['path'])!=reg['retained_CPU_reference'] or not original['passed']:
        raise ValueError('Original verified CPU fixtures changed')
    for name,h in original['source_hashes'].items():
        if sha(ROOT/'decision'/name)!=h:raise ValueError('Retained physics source changed')
    root=Path(reg['output'])
    if root.exists():raise FileExistsError('Preserve every CPU technical attempt')
    root.mkdir(parents=True)
    cases={}
    base_names={f.name for f in fields(RecurrenceCircuit)}
    for name,parameters in original['parameter_cases'].items():
        cases['retained_'+name]=[RecurrenceCircuit(**{k:v for k,v in p.items() if k in base_names}) for p in parameters]
    on=RecurrenceCircuit();off=RecurrenceCircuit(recurrent_E_switch=0.,recurrent_I_switch=0.)
    area=charge_matched_scale(75.)
    off75=RecurrenceCircuit(tau_nmda_ms=75.,nmda_conductance_scale=area,recurrent_E_switch=0.,recurrent_I_switch=0.)
    cases.update(off100=[off,off],off75=[off75,off75],mixed_on_off=[on,off],mixed_off_on=[off,on],
        E_only_cut=[RecurrenceCircuit(recurrent_E_switch=0.),RecurrenceCircuit(recurrent_E_switch=0.)],
        I_only_cut=[RecurrenceCircuit(recurrent_I_switch=0.),RecurrenceCircuit(recurrent_I_switch=0.)])
    result=dict(schema='full2000_neuron_true_recurrence_ablation_CPU_proof_v29',status='running',passed=True,
        registered_at=reg['registered_at'],registration=bind(registration),retained_CPU_reference=reg['retained_CPU_reference'],
        source_hashes=reg['source_sha256'],parameter_cases={n:[p.to_dict() for p in rows] for n,rows in cases.items()},
        cases={},human_outcomes_used=False,new_human_fits=0,new_GPU_jobs=0,
        behavioral_responsiveness_or_Wang_necessity_established=False)
    for k in (3,4):
        cfg,schedule,replay,e,i=fixture(k);folder=root/('K'+str(k));folder.mkdir();values={};checks={}
        for name,parameters in cases.items():
            if time.monotonic()-tick>reg['operational_watchdog_seconds']:
                raise TimeoutError('CPU technical-check watchdog; retain all partial files')
            print('ABLATION_CPU '+json.dumps(dict(task=k,case=name)),flush=True)
            value,_=snapshot(cfg,schedule,replay,e,i,parameters);values[name]=value
            np.savez_compressed(folder/(name+'.npz'),**value)
            if name.startswith('retained_'):
                oldname=name.removeprefix('retained_')
                spec=original['cases'][str(k)]['files'][oldname+'.npz']
                path=Path(reg['retained_CPU_reference']['path']).parent/spec['path']
                if sha(path)!=spec['sha256']:raise ValueError('Original saved CPU transient changed')
                with np.load(path,allow_pickle=False) as a:old={n:a[n] for n in a.files}
                checks[name+'_equivalence']=compare_snapshots(old,value)
        for name in ('off100','mixed_on_off','mixed_off_on'):
            for slot in range(2):
                args=single_inputs(cfg,schedule,replay,e,i,slot)
                independent,_=snapshot(*args,[cases[name][slot]])
                checks[name+f'_slot{slot}_isolated']=compare_snapshots(independent,_trial_snapshot(values[name],slot,cfg))
        for name in ('retained_default','off100','off75'):
            args=single_inputs(cfg,schedule,replay,e,i,0)
            dense,zero=snapshot(*args,[cases[name][0]],dense=True)
            checks[name+'_dense']=compare_snapshots(dense,_trial_snapshot(values[name],0,cfg))
            if name!='retained_default':
                checks[name+'_dense_zero_E_weights']=dict(passed=not any(zero.values()),nonzero_synapses=zero)
        for name in ('off100','off75','E_only_cut'):
            checks[name+'_zero_recurrent_NMDA']=dict(passed=all(np.count_nonzero(values[name][n])==0 for n in ('e_state_gen','i_state_gen')))
        for name in ('off100','off75','I_only_cut'):
            checks[name+'_zero_recurrent_GABA']=dict(passed=all(np.count_nonzero(values[name][n])==0 for n in ('e_state_gi','i_state_gi')))
        checks['external_AMPA_remains']=dict(passed=all(np.count_nonzero(values['off100'][n])>0 for n in ('e_state_gea','i_state_gea')))
        # Latent spre can differ with tau but must have no voltage/spike influence.
        left={n:v for n,v in values['off100'].items() if not n.endswith('_spre')}
        right={n:v for n,v in values['off75'].items() if not n.endswith('_spre')}
        checks['off_NMDA_parameters_cannot_change_voltage_or_spikes']=compare_snapshots(left,right)
        result['cases'][str(k)]=dict(config=cfg.to_dict(),full_neurons_per_replica=2000,replicas=2,
            checks=checks,passed=all(v['passed'] for v in checks.values()),
            files={p.name:dict(path=p.relative_to(root).as_posix(),sha256=sha(p)) for p in folder.glob('*.npz')})
        result['passed'] &= result['cases'][str(k)]['passed']
        write_json(root/'report.json',dict(result,status='verified_CPU_only' if result['passed'] else 'failed_CPU_checks',
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick))
    result.update(status='verified_CPU_only' if result['passed'] else 'failed_CPU_checks',
                  actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(root/'report.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True)
    a=p.parse_args();r=run(a.registration);print(json.dumps(dict(status=r['status'],passed=r['passed'])))
    raise SystemExit(0 if r['passed'] else 2)
