"""One extra single-thread worker for independent amended fixed starts."""
from run_unit_selection import HERE,OUT,read,write,sha,pin,safe,data,seeds
from unit_optimizer_v2 import optimize
from cached_lookup import CachedCandidateLookup
import unit_optimizer as base
import json


def main():
    reg=read(HERE/'registration_v2.json')
    assert reg['optimizer']['sha256']==sha(HERE/'unit_optimizer_v2.py')
    assert reg['exact_cache']['sha256']==sha(HERE/'cached_lookup.py')
    task='4class';folder=OUT/task
    first,meta,ref,human,cache,old,eligible,cells,weighted=data(task)
    initial=seeds(first,cache,old,eligible)
    base.candidate_losses=CachedCandidateLookup(first,eligible,cells,base.candidate_losses)
    write(OUT/'parallel_v2_execution.json',dict(
        execution='Independent fixed starts in reverse order; exact amended search.',helper=pin(__file__),
        optimizer=pin(HERE/'unit_optimizer_v2.py'),maximum_local_selection_processes=2,threads_per_process=1,
        start_ids=[5,4,3,2],objective_changed=False,all_coefficients_one=True,new_Wang_runs=0,parent_files_or_jobs_modified=False))
    for index in (5,4,3,2):
        target=folder/f'interleaved_start_{index}.json'
        if target.exists():continue
        name,supports=initial[index]
        def callback(record):
            progress=dict(task=task,start=index,start_name=name,**record)
            write(HERE/f'4class_v2_parallel_start{index}_progress.json',progress)
            print(json.dumps(progress),flush=True)
        result=optimize(first,eligible,cells,supports,start_id=index,callback=callback)
        result.update(name=name,start_id=index,optimizer_sha256=sha(HERE/'unit_optimizer_v2.py'))
        temporary=folder/f'parallel_interleaved_start_{index}.json';write(temporary,safe(result))
        if target.exists():
            existing=read(target)
            assert existing['supports']==result['supports'] and abs(existing['MSE']-result['MSE'])<1e-16
        else:
            try:temporary.rename(target)
            except FileExistsError:
                existing=read(target)
                assert existing['supports']==result['supports'] and abs(existing['MSE']-result['MSE'])<1e-16
        print(json.dumps(dict(task=task,start=index,status='completed',MAE_pp=result['MAE_pp'],counts=result['counts'])),flush=True)


if __name__=='__main__':main()
