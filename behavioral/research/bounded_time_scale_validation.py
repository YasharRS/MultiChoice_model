"""One CUDA validation binary for all retained and new-value CPU fixtures.

Original five full-neuron CPU/CUDA gates are retained unchanged. Eight explicit
AB/BA cases add the prospective membrane/NMDA values. No stepping tolerances,
neuronal equations, random input or circuit size are changed by this driver.
"""
from pathlib import Path
from dataclasses import asdict
import json
import time
import numpy as np
from decision.extended import ExtendedCircuit,build_extended_network
from decision.extended_validation import CASES,source_hashes
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.validation import _claim_output,_hash,_json,_snapshot,compare_snapshots
from behavioral.research.bounded_time_scale_plan import POINTS


def parameter_cases():
    result=dict(CASES)
    default=ExtendedCircuit()
    for name,(tau,nmda) in POINTS.items():
        p=ExtendedCircuit(excitatory_tau_ms=tau,tau_nmda_ms=nmda)
        result[name+'_ab']=[default,p]
        result[name+'_ba']=[p,default]
    return result


def checked_reference(reference_dir,k):
    reference_dir=Path(reference_dir)
    reference=json.loads((reference_dir/'report.json').read_text())
    cases=parameter_cases()
    if (k!=3 or reference['schema']!='combined_original_and_registered_time_scale_CPU_v29'
            or not reference['passed'] or reference['source_hashes']!=source_hashes()
            or reference['parameter_cases']!={n:[p.to_dict() for p in v] for n,v in cases.items()}):
        raise ValueError('Original plus exact registered full-neuron CPU proof required')
    case=reference['cases'][str(k)]
    if set(case['files'])!={'fixture.npz',*(n+'.npz' for n in cases)}:
        raise ValueError('Missing or extra physical validation case')
    for spec in case['files'].values():
        target=(reference_dir/spec['path']).resolve()
        if not target.is_relative_to(reference_dir.resolve()) or _hash(target)!=spec['sha256']:
            raise ValueError('CPU fixture hash or path mismatch')
    cfg=WangConfig(**case['config'])
    if cfg.batch_size!=2 or cfg.n_e+cfg.n_i!=2000 or cfg.dt_ms!=.1 or cfg.duration_ms!=10:
        raise ValueError('Full reference graph and clock required')
    return reference,case,cases,cfg


def run_gpu(output,reference_dir,k,deadline_seconds=600):
    import brian2 as br
    root=_claim_output(output)
    reference_dir=Path(reference_dir)
    reference,case,cases,cfg=checked_reference(reference_dir,k)
    started=time.monotonic()
    with np.load(reference_dir/case['files']['fixture.npz']['path'],allow_pickle=False) as a:
        schedule=RateSchedule(a['rates']);e=a['initial_e'].copy();i=a['initial_i'].copy()
        replay={name:(a[name+'_indices'].copy(),a[name+'_times_ms'].copy()) for name in ('background_e','background_i')}
        replay['stimulus_e']=None
    build=root/'cuda_build'
    model=build_extended_network(cfg,backend='cuda_standalone',stimulus_rates_hz=schedule,
                                 replay=replay,monitor_state=True,build_directory=build)
    br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc=[s for s in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc if s not in ('-use_fast_math','--use_fast_math')]
    model.E.V=e*br.mV;model.I.V=i*br.mV;model.run()
    br.device.build(directory=str(build),run=False)
    report=dict(schema='registered_time_scale_full_neuron_gpu_v29',passed=True,source_hashes=source_hashes(),
        cases={},full_neurons_per_replica=2000,batch_size=2,runtime_parameter_replacement=True,
        validation_driver_sha256=_hash(__file__),CPU_reference_sha256=_hash(reference_dir/'report.json'),
        parameter_cases={n:[p.to_dict() for p in v] for n,v in cases.items()},config=asdict(cfg))
    for name,parameters in cases.items():
        if time.monotonic()-started>deadline_seconds:raise TimeoutError('New-value GPU validation watchdog')
        br.device.run(run_args=model.run_args(schedule,parameters),results_directory='run_'+name,with_output=False)
        snapshot=_snapshot(model)
        with np.load(reference_dir/case['files'][name+'.npz']['path'],allow_pickle=False) as a:
            expected={key:a[key] for key in a.files}
        check=compare_snapshots(expected,snapshot)
        np.savez_compressed(root/(name+'.npz'),**snapshot)
        report['cases'][name]=check;report['passed'] &= check['passed']
        print('TIME_SCALE_GPU '+json.dumps(dict(case=name,passed=check['passed'])),flush=True)
    report['wall_seconds']=time.monotonic()-started
    _json(root/'report.json',report)
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--k',type=int,choices=(3,),required=True)
    a=p.parse_args();r=run_gpu(a.output,a.reference,a.k)
    print(json.dumps(dict(passed=r['passed'])))
    raise SystemExit(0 if r['passed'] else 1)
