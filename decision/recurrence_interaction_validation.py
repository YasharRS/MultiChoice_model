"""Exact new-point deterministic full-neuron CPU fixtures; no human inputs."""
from dataclasses import asdict
from pathlib import Path
import json
import shutil
import time
import numpy as np
from .config import WangConfig
from .inputs import RateSchedule
from .extended_validation import single_inputs
from .synaptic_precision import SynapticCircuit
from .synaptic_precision_validation import snapshot, source_hashes
from .protected_kinetic_validation import load_index
from .validation import compare_snapshots, _trial_snapshot


def sha(path):
    import hashlib
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def prepare(parent,task,points,output,anchor):
    """Retain deterministic pulses; prove each new point dense and isolated.

    The existing generic GPU fixture executor independently replays these exact
    saved arrays on both physical devices before native controls or images.
    """
    parent,output=Path(parent),Path(output)
    if output.exists():raise FileExistsError('Preserve all CPU fixture attempts')
    output.mkdir(parents=True)
    started,cpu=time.monotonic(),time.process_time();k=int(task[0])
    index,old=load_index(parent,k);cfg=WangConfig(**old['config'])
    if cfg.batch_size!=2 or cfg.n_e!=1600 or cfg.n_i!=400 or cfg.dt_ms!=.1 or cfg.duration_ms!=10:
        raise ValueError('Original full-neuron deterministic technical fixture required')
    if not points:raise ValueError('At least one prospectively registered point required')
    fixture=parent/old['fixture']['relative_path']
    shutil.copyfile(fixture,output/'fixture.npz')
    with np.load(fixture,allow_pickle=False) as a:
        schedule=RateSchedule(a['rates'].copy());e=a['initial_e'].copy();i=a['initial_i'].copy()
        replay={name:(a[name+'_indices'].copy(),a[name+'_times_ms'].copy()) for name in ('background_e','background_i')}
        replay['stimulus_e']=None
    default=parent/old['cases']['default']['snapshot']['relative_path']
    shutil.copyfile(default,output/'default.npz')
    anchor=SynapticCircuit.from_dict(anchor)
    cases={};checks={};records=[]
    for ordinal,p in enumerate(points):
        physical=SynapticCircuit.from_dict(p)
        for order,parameters in (('ab',[physical,anchor]),('ba',[anchor,physical])):
            name='point'+str(ordinal)+'_'+order
            print('RECURRENCE_CPU '+json.dumps(dict(task=task,case=name)),flush=True)
            actual=snapshot(cfg,schedule,replay,e,i,parameters)
            for slot,param in enumerate(parameters):
                args=single_inputs(cfg,schedule,replay,e,i,slot)
                isolated=snapshot(*args,[param])
                checks[name+'_slot'+str(slot)+'_isolated']=compare_snapshots(isolated,_trial_snapshot(actual,slot,cfg))
                if param==physical:
                    dense=snapshot(*args,[param],dense=True)
                    checks[name+'_slot'+str(slot)+'_dense']=compare_snapshots(dense,_trial_snapshot(actual,slot,cfg))
            target=output/(name+'.npz');np.savez_compressed(target,**actual)
            ps=[q.to_dict() for q in parameters]
            cases[name]=dict(parameters=ps,snapshot=dict(relative_path=target.name,sha256=sha(target)))
            records.append(dict(id=name,task=task,parameters=ps,snapshot=cases[name]['snapshot']))
            write(output/'progress.json',dict(task=task,case=name,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-started,checks_passed=all(v['passed'] for v in checks.values())))
            if not all(v['passed'] for v in checks.values()):raise ValueError('Exact new-point CPU dense or replica parity failed')
    # The anchor is always present in every candidate pair, and the original
    # default remains a separately preserved regression case.
    cases['default']=dict(parameters=[SynapticCircuit().to_dict()]*2,snapshot=dict(relative_path='default.npz',sha256=sha(output/'default.npz')))
    fixture_spec=dict(relative_path='fixture.npz',sha256=sha(output/'fixture.npz'))
    report=dict(schema='goal37_recurrence_exact_CPU_v1',passed=True,source_hashes=source_hashes(),
        cases=records,tasks={task:dict(config=asdict(cfg),default=dict(sha256=sha(output/'default.npz')),fixture=fixture_spec)},
        checks=checks,full_neurons_per_replica=2000,independent_replicas=2,
        no_human_inputs=True,no_behavioral_fitting=True,parent_index_sha256=sha(parent/'index.json'),
        exact_candidate_parameters=points,anchor_parameters=anchor.to_dict(),
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-started)
    write(output/'report.json',report)
    portable=dict(schema='protected_kinetic_portable_CPU_v1',source_hashes=source_hashes(),
        original_report=dict(relative_path='report.json',sha256=sha(output/'report.json')),
        tasks={str(k):dict(config=asdict(cfg),fixture=fixture_spec,cases=cases)})
    write(output/'index.json',portable)
    load_index(output,k)
    return dict(report=dict(path=str((output/'report.json').resolve()),sha256=sha(output/'report.json')),
                index=dict(path=str((output/'index.json').resolve()),sha256=sha(output/'index.json')),
                actual_process_seconds=report['actual_process_seconds'],wall_seconds=report['wall_seconds'])
