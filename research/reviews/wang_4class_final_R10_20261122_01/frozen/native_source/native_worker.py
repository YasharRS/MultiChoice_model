"""All-image fixed-candidate Wang runs, with actual independent runtime seeds.

The only generated-code modification replaces the literal CUDA RNG seed with
an explicitly recorded environment seed. Neural equations/templates unchanged.
Both generated sources and executable hashes are preserved.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import numpy as np


def sha(p):
    with Path(p).open('rb') as f:return file_digest(f,'sha256').hexdigest()


def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)


def main():
    ap=ArgumentParser();ap.add_argument('--task',required=True);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    source=a.source.resolve();folder=a.output/a.task;folder.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(source));started=time.monotonic()
    reg=json.loads((source/'run_registration.json').read_text());spec=reg['tasks'][a.task]
    for name,value in reg['source_members_sha256'].items():assert sha(source/name)==value,name
    import brian2 as br
    import brian2cuda
    from decision.config import WangConfig
    from decision.inputs import RateSchedule
    from decision.synaptic_precision import SynapticCircuit,build_synaptic_network
    from unit_causal_generator import load_capsule,materialize_schedule,OUTPUT_TICK_EDGES
    TICK_EDGES=OUTPUT_TICK_EDGES
    assert br.__version__=='2.10.1';br.prefs.devices.cuda_standalone.cuda_backend.gpu_id=0;br.prefs.devices.cpp_standalone.extra_make_args_unix=['-j2']
    cap=load_capsule(source/'inputs'/(a.task+'.npz'));k=len(cap['classes']);base_seed=spec['seed_base']
    assert bool(cap['all_neuron_coefficients_one']) and bool(cap['bias_is_zero']) and float(cap['softmax_temperature'])==1.
    assert float(cap['default_sigma_hz'])==0. and int(cap['native_total_neurons'])==k*1000 and int(cap['native_pool_size'])==k*120
    cfg=WangConfig(k,batch_size=spec['batch_size'],dt_ms=.1,duration_ms=3000,stim_on_ms=50,stim_off_ms=566.7,seed=base_seed,total_neurons=k*1000)
    p=SynapticCircuit.from_dict(spec['candidates'][0]['parameters']);first=np.asarray(spec['batches'][0]['image_indices'],int)
    initial=RateSchedule(materialize_schedule(cap,first,dose_scale=spec['candidates'][0]['mu0']),dt_ms=.1)
    scratch=Path('/kaggle/temp/unit_causal_Wang_fit_v1').resolve();scratch.mkdir(exist_ok=True);build=scratch/('build_'+a.task)
    model=build_synaptic_network(cfg,parameters=p,backend='cuda_standalone',stimulus_rates_hz=initial,build_directory=build,monitor_state=False,implementation='population_exact')
    model.run();br.device.build(directory=str(build),compile=False,run=False)
    main=build/'main.cu';before=main.read_text();pattern=r'random_number_buffer\.set_seed\(\s*(\d+)ULL\s*\)\s*;'
    assert re.findall(pattern,before)==[str(base_seed)]
    expression='std::strtoull(std::getenv("WANG_NATIVE_SEED") ? std::getenv("WANG_NATIVE_SEED") : "'+str(base_seed)+'", nullptr, 10)'
    replacement='{ const unsigned long long research_runtime_seed = '+expression+'; random_number_buffer.set_seed(research_runtime_seed); std::cout << "NATIVE_RNG_SEED " << research_runtime_seed << std::endl; }'
    after,number=re.subn(pattern,replacement,before);assert number==1
    after='#include <cstdlib>\n#include <iostream>\n'+after
    assert after!=before and after.count('WANG_NATIVE_SEED')==2
    (folder/'generated_main_original.cu').write_text(before);(folder/'generated_main_runtime_seed.cu').write_text(after);main.write_text(after)
    print(json.dumps(dict(task=a.task,stage='compiling',batch=cfg.batch_size,independent_seed_wrapper=True)),flush=True)
    with (folder/'compile.log').open('w') as f:subprocess.run(['make','-j2'],cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
    binary=build/'main';assert binary.is_file();exe=sha(binary)
    write(folder/'compile_receipt.json',dict(config=cfg.to_dict(),elapsed_s=time.monotonic()-started,executable_sha256=exe,
        original_main_sha256=sha(folder/'generated_main_original.cu'),runtime_seed_main_sha256=sha(folder/'generated_main_runtime_seed.cu'),
        rng_seed_replacement_count=1,neural_equations_templates_unchanged=True,source_manifest_sha256=sha(source/'run_registration.json')))
    receipts=[];actual=0;coverage={}
    for candidate in spec['candidates']:
        p=SynapticCircuit.from_dict(candidate['parameters']);assert p.to_dict()==candidate['parameters']
        for repeat in spec['repeat_ids']:
            coverage[candidate['id'],repeat]=[]
            for b,batch in enumerate(spec['batches']):
                tick=time.monotonic();ids=np.array(batch['image_indices'],int);phases=np.array(batch['phase']);values=materialize_schedule(cap,ids,dose_scale=candidate['mu0'])
                preferred=np.flatnonzero(phases=='preferred')
                if len(preferred):
                    values[TICK_EDGES[0]:TICK_EDGES[-1],preferred]=40.
                    for j,slot in enumerate(preferred):values[TICK_EDGES[0]:TICK_EDGES[-1],slot,j%k]=240.
                schedule=RateSchedule(values,dt_ms=.1);seed=int(base_seed+repeat*100003+b*101)
                os.environ['WANG_NATIVE_SEED']=str(seed);name=candidate['id']+'_r'+str(repeat).zfill(2)+'_b'+str(b).zfill(2);relative='results_'+name;run_dir=build/relative
                br.device.run(directory=str(build),results_directory=relative,run_args=model.run_args(schedule,p),with_output=False)
                stdout=(run_dir/'stdout.txt').read_text()
                assert re.findall(r'NATIVE_RNG_SEED (\d+)',stdout)==[str(seed)]
                result=model.collect();counts=np.asarray(result['pool_counts']);times=np.asarray(result['time_ms'])
                assert counts.shape==(cfg.batch_size,k,30000) and counts.min()>=0 and counts.max()<=cfg.pool_size
                np.testing.assert_allclose(times,np.arange(30000)*.1,rtol=0,atol=1e-9)
                bins=np.stack([schedule.rates_hz[start] for start in TICK_EDGES[:-1]],axis=1)
                path=folder/(name+'.npz')
                np.savez_compressed(path,pool_counts=counts.astype(np.uint16),time_ms=times,image_indices_0=ids,phase=phases,
                    input_bin_rates_hz=bins,input_schedule_sha256=np.array(schedule.sha256),seed=np.array(seed),repeat=np.array(repeat),
                    pool_size=np.array(cfg.pool_size),parameters_json=np.array(json.dumps(p.to_dict(),sort_keys=True)),mu0=np.array(candidate['mu0']),executable_sha256=np.array(exe),
                    input_rate_tick_edges=TICK_EDGES,causal_input_adapter=np.array(cap['rate_adapter']))
                receipt=dict(name=name,candidate=candidate['id'],repeat=repeat,batch=b,seed=seed,raw_sha256=sha(path),input_sha256=schedule.sha256,
                    data_images=int((ids>=0).sum()),runtime_s=time.monotonic()-tick,compiled_executable_reported_seed=seed);receipts.append(receipt);actual+=1
                coverage[candidate['id'],repeat].extend(ids[ids>=0].tolist())
                assert run_dir.resolve().is_relative_to(scratch) and run_dir!=scratch;shutil.rmtree(run_dir)
                write(folder/'progress.json',dict(status='running',processed_images=sum(r['data_images'] for r in receipts),actual_executable_runs=actual,
                    candidate=candidate['id'],repeat=repeat,batch=b,elapsed_s=time.monotonic()-started))
                print('NATIVE_PROGRESS '+json.dumps(dict(task=a.task,candidate=candidate['id'],repeat=repeat,batch=b,done=actual,total=len(spec['candidates'])*len(spec['repeat_ids'])*len(spec['batches']),seconds=round(receipt['runtime_s'],2))),flush=True)
            assert sorted(coverage[candidate['id'],repeat])==sorted(spec['expected_image_indices'])
    write(folder/'native_results.json',dict(status='complete_verified',config=cfg.to_dict(),candidates=spec['candidates'],repeat_ids=spec['repeat_ids'],
        batches=receipts,actual_native_executable_runs=actual,source_manifest_sha256=sha(source/'run_registration.json'),executable_sha256=exe,
        elapsed_s=time.monotonic()-started,all_registered_stage_images_covered=True,
        all_image_coverage_verified=(sorted(spec['expected_image_indices'])==list(range(len(cap['source_id'])))),independent_seeds_across_repeats_and_batches=True,
        seed_policy='Explicit runtime CUDA RNG seed; unique per task/repeat/batch, paired across candidates in the same batch. No bootstrap or redecoding counted as a native repetition.'))
    print('NATIVE_TASK_COMPLETE '+json.dumps(dict(task=a.task,runs=actual,elapsed_s=time.monotonic()-started)),flush=True)


if __name__=='__main__':main()
