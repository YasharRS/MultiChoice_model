"""New-value CPU fixtures before native refinement of exact protected heads.

Four one-at-a-time, 20-percent kinetic perturbations. This is a technical
full-neuron test, not a human fit, operating-point qualification or GPU claim.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
from dataclasses import asdict
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from decision.synaptic_precision import SynapticCircuit,parameter_vectors
from decision.synaptic_precision_validation import fixture,single_inputs,snapshot,source_hashes
from decision.validation import compare_snapshots,_trial_snapshot
from tools.log_gain_native_api import BASE,read,bind,sha
from tools.kaggle_parallel_vision import write_json,state_lock

REG=ROOT/'research/PROTECTED_KINETIC_SENSITIVITY_20261104_v30.json'
POINTS=(dict(id='K3_E24',task='3class',changed={'excitatory_tau_ms':24.}),
        dict(id='K3_N120',task='3class',changed={'tau_nmda_ms':120.}),
        dict(id='K4_I12',task='4class',changed={'inhibitory_tau_ms':12.}),
        dict(id='K4_G6',task='4class',changed={'gaba_decay_ms':6.}))


def register():
    if REG.exists():raise FileExistsError('Preserve every prospective point design')
    coverage=BASE/'protected_parameter_coverage_02.json';c=read(coverage)
    if c['status']!='verified_metadata_coverage_only' or c['unresolved_human_capsule_references']:raise ValueError('Resolve exact protectedhead aliases before proposing newpoints')
    for point in POINTS:
        p=SynapticCircuit(**point['changed'])
        for old in c['points']:
            s=old['setting'];v=s['circuit']
            if old['task']==point['task'] and all(v.get(n, getattr(SynapticCircuit(),n))==getattr(p,n) for n in point['changed']):
                raise ValueError('A nominally new kinetic point already has protected-head native image coverage')
    value=dict(schema='prospective_exact_protected_head_kinetic_sensitivity_v30',status='registered_before_new_CPU_or_GPU_measurements',recorded_at=datetime.now(timezone.utc).isoformat(),
        goal=bind(ROOT/'research/HUMAN_FIT_GOAL_20261104_v30.json'),best_priority=bind(ROOT/'research/BEST_FIT_REFINEMENT_PRIORITY_20261104_v30.json'),
        protected_best=bind(ROOT/'research/CURRENT_BEST_FIT_DISPLAY_20261103.json'),actual_parameter_coverage=bind(coverage),
        previous_alternate_K3_head_time_scale_closure=bind(ROOT/'research/WANG_TIME_SCALE_RESULT_20261103_v29.json'),
        exact_heads={'3class':'9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591','4class':'03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c'},
        frozen_inputs={'3class':dict(gain=16.,contrast=.25,q95=1.0730018794008156,gate_fraction=.25),
                       '4class':dict(gain=8.,contrast=1.,q95=1.1304641207245285,gate_fraction=0.)},
        points=list(POINTS),question='Measure a small local kinetic sensitivity of the exact reviewed bests, not a rerun or relabeling of the closed K3head80dac time-scale bank. K4 inhibitorytau/GABAdecay were only jointly varied in a failed nominal point, not independently imaged at these values.',
        physics='All2000neurons,1600E400I,dt.1ms,Euler,float64. CPU two-replica short deterministic fixtures are technicaltests, not behavioraldata. FutureGPU remains20isolatedcircuits/device. Defaults must reproduce original; mixedslot parameters must match isolated and dense implementations.',
        interpretation='NMDA120 andGABA6 retain conductance amplitudes, so change both persistence and integrated synaptic area; no pure-memory claim. E/I membrane tau changes voltage dynamics. No neuroncount,delay,refractory,physicalthreshold,SNN,head ornoise change.',
        native_policy='Original20Hz,50mscausal,50msdwell andtaskgate;background/rotatingpreferred controls beforedata. No retrospective thresholdrelaxation. CPUfixtures do not qualify humanimages orfit.',
        future_native_scope='One original source0 ownTRAIN pilot/task,pairedexistingR3reference streams/slots/support whenavailable. Four small actualpoints onusefulaccounts plusnecessarycontrols; no13725pathrestart orjobsubmittedbythisregistration.',
        future_optimizer='Separate task/context/head/input/support/objective history. Initialactual fullcircuit measurements thennoise-aware constrainedMatérnGP if usefulsensitivity/eligibility. No surrogate/fantasy scores or mixing alternatehead measurements.',
        source_sha256={n:sha(ROOT/n) for n in ['tools/prepare_protected_kinetic_fixtures.py','tools/review_protected_kinetic_fixtures.py']},
        prior_costs=bind(BASE/'log_gain_local_costs_03.json'),new_native_jobs=0,new_human_fits=0,human_fit_accepted=False,goal_complete=False)
    write_json(REG,value);return value


def run(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every fixture generation attempt')
    reg=read(REG)
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Prospective fixture source changed')
    output.mkdir(parents=True);cpu,tick=time.process_time(),time.monotonic();cases=[];tasks={}
    default=SynapticCircuit()
    with state_lock(output/'report.json'):
        for task in ('3class','4class'):
            folder=output/task;folder.mkdir();cfg,schedule,replay,e,i=fixture(int(task[0]))
            if cfg.n_e+cfg.n_i!=2000 or cfg.batch_size!=2 or cfg.dt_ms!=.1:raise ValueError('Full reference circuit and integration clock required')
            arrays=dict(initial_e=e,initial_i=i,rates=schedule.rates_hz)
            for n,v in replay.items():
                if v is not None:arrays[n+'_indices'],arrays[n+'_times_ms']=v
            path=folder/'fixture.npz';np.savez_compressed(path,**arrays)
            original=snapshot(cfg,schedule,replay,e,i,reference=True)
            base=snapshot(cfg,schedule,replay,e,i,[default,default]);check=compare_snapshots(original,base)
            if not check['passed']:raise ValueError('Synaptic defaults differ from original2000-neuron Wang')
            original_path=folder/'original.npz';np.savez_compressed(original_path,**original)
            base_path=folder/'default.npz';np.savez_compressed(base_path,**base)
            tasks[task]=dict(config=asdict(cfg),fixture=bind(path),original=bind(original_path),default=bind(base_path),default_vs_original=check)
            for point in reg['points']:
                if point['task']!=task:continue
                changed=SynapticCircuit(**point['changed'])
                for order,values in [('ab',[default,changed]),('ba',[changed,default])]:
                    name=point['id']+'_'+order;print('PROTECTED_KINETICS '+json.dumps(dict(case=name,full_neurons_per_replica=2000)),flush=True)
                    actual=snapshot(cfg,schedule,replay,e,i,values);p=folder/(name+'.npz');np.savez_compressed(p,**actual)
                    checks={};isolated_files={}
                    for slot in (0,1):
                        single=single_inputs(cfg,schedule,replay,e,i,slot)
                        isolated=snapshot(*single,[values[slot]])
                        pi=folder/(name+f'_slot{slot}.npz');np.savez_compressed(pi,**isolated);isolated_files[str(slot)]=bind(pi)
                        checks[str(slot)]=compare_snapshots(isolated,_trial_snapshot(actual,slot,cfg))
                    slot=1 if order=='ab' else 0
                    field=('i_state_V_mV' if 'inhibitory_tau_ms' in point['changed'] else 'e_state_gi' if 'gaba_decay_ms' in point['changed'] else 'e_state_gen' if 'tau_nmda_ms' in point['changed'] else 'e_state_V_mV')
                    changed_observable=not np.allclose(_trial_snapshot(actual,slot,cfg)[field],_trial_snapshot(base,slot,cfg)[field],rtol=1e-9,atol=1e-12)
                    if not all(v['passed'] for v in checks.values()) or not changed_observable:raise ValueError('Parameter must enter correctstate andpreserve replica independence')
                    # One dense implementation per parameter, before any CUDA run.
                    dense_file=None;dense_check=None
                    if order=='ab':
                        dense=snapshot(*single_inputs(cfg,schedule,replay,e,i,slot),[changed],dense=True)
                        pd=folder/(name+'_dense.npz');np.savez_compressed(pd,**dense);dense_file=bind(pd)
                        dense_check=compare_snapshots(dense,_trial_snapshot(actual,slot,cfg))
                        if not dense_check['passed']:raise ValueError('Dense reference differs for newparameter')
                    vectors=parameter_vectors(cfg,values)
                    actual_vectors=folder/(name+'_parameter_vectors.npz');np.savez_compressed(actual_vectors,**{n:v for n,v in vectors.items() if isinstance(v,np.ndarray)})
                    cases.append(dict(id=name,task=task,point=point,parameters=[p.to_dict() for p in values],snapshot=bind(p),
                        isolated=isolated_files,parameter_vectors=bind(actual_vectors),dense=dense_file,dense_check=dense_check,
                        isolated_checks=checks,sensitivity_field=field,changed_parameter_enters_state=bool(changed_observable),passed=True))
                    write_json(output/'progress.json',dict(status='running',pid=os.getpid(),cases_done=len(cases),cases_total=8,current_case=name))
        result=dict(schema='exact_protected_head_new_kinetic_CPU_fixtures_v30',status='CPU_fixtures_ready_independent_review_and_CUDA_pending',registration=bind(REG),
            source_hashes=source_hashes(),tasks=tasks,cases=cases,full_neurons_per_replica=2000,replicas=2,dt_ms=.1,dtype='float64',
            technical_replays_not_behavioral_data=True,new_Kaggle_jobs=0,human_fit_evaluated=False,goal_complete=False,
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
        write_json(output/'report.json',result);write_json(output/'progress.json',dict(status='CPU_terminal_CUDA_pending',pid=os.getpid(),cases_done=8,cases_total=8))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    r=register() if a.register else run(a.output);print(json.dumps(dict(status=r['status'],cases=len(r.get('cases',[])))))
