"""Additional fixed-start worker; at most three of six CPU cores are used."""
from run_unit_selection import HERE,OUT,read,write,sha,pin,safe,data,seeds
from unit_optimizer_v2 import optimize
from cached_lookup import CachedCandidateLookup
import unit_optimizer as base
import json


def main():
    reg=read(HERE/'registration_v2.json')
    assert reg['optimizer']['sha256']==sha(HERE/'unit_optimizer_v2.py')
    assert reg['exact_cache']['sha256']==sha(HERE/'cached_lookup.py')
    first,meta,ref,human,cache,old,eligible,cells,weighted=data('4class')
    initial=seeds(first,cache,old,eligible);folder=OUT/'4class'
    base.candidate_losses=CachedCandidateLookup(first,eligible,cells,base.candidate_losses)
    write(OUT/'execution_resource_amendment.json',dict(
        execution='An additional independent deterministic worker visits fixed starts2 and3.',
        maximum_local_selection_processes=3,available_CPU_cores=6,threads_per_process=1,
        previous_resource_budget=2,helper=pin(__file__),optimizer=pin(HERE/'unit_optimizer_v2.py'),
        objective_or_algorithm_changed=False,new_Wang_runs=0,parent_files_or_jobs_modified=False))
    for index in (2,3):
        target=folder/f'interleaved_start_{index}.json'
        if target.exists():continue
        name,supports=initial[index]
        def callback(record):
            progress=dict(task='4class',start=index,start_name=name,**record)
            write(HERE/f'4class_v2_extra_start{index}_progress.json',progress)
            print(json.dumps(progress),flush=True)
        result=optimize(first,eligible,cells,supports,start_id=index,callback=callback)
        result.update(name=name,start_id=index,optimizer_sha256=sha(HERE/'unit_optimizer_v2.py'))
        temporary=folder/f'extra_interleaved_start_{index}.json';write(temporary,safe(result))
        if target.exists():
            existing=read(target)
            assert existing['supports']==result['supports'] and abs(existing['MSE']-result['MSE'])<1e-16
        else:
            try:temporary.rename(target)
            except FileExistsError:
                existing=read(target)
                assert existing['supports']==result['supports'] and abs(existing['MSE']-result['MSE'])<1e-16
        print(json.dumps(dict(task='4class',start=index,status='completed',MAE_pp=result['MAE_pp'],counts=result['counts'])),flush=True)


if __name__=='__main__':main()
