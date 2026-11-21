"""Compute independent registered starts, with the exact frozen optimizer.

One extra single-thread CPU process; no agents or parent-thread interactions.
Starts are visited in reverse order so the sequential runner normally reuses
completed checkpoints. Any occasional overlap is checked for identical pools.
"""
import json
from run_unit_selection import HERE,OUT,read,write,sha,pin,safe,data,seeds
from unit_optimizer import optimize


def main():
    reg=read(HERE/'registration.json')
    assert reg['optimizer']['sha256']==sha(HERE/'unit_optimizer.py')
    assert reg['runner']['sha256']==sha(HERE/'run_unit_selection.py')
    task='4class';folder=OUT/task
    first,meta,ref,human,cache,old,eligible,cells,weighted=data(task)
    initial=seeds(first,cache,old,eligible)
    write(OUT/'parallel_execution.json',dict(
        execution='Independent registered fixed starts in reverse order.',
        helper=pin(__file__),optimizer=pin(HERE/'unit_optimizer.py'),
        maximum_local_selection_processes=2,threads_per_process=1,
        start_ids=[5,4,3,2],algorithm_or_objective_changed=False,
        new_Wang_runs=0,parent_files_or_jobs_modified=False))
    for index in (5,4,3,2):
        target=folder/f'start_{index}.json'
        if target.exists():continue
        name,supports=initial[index]
        def callback(record):
            progress=dict(task=task,start=index,start_name=name,**record)
            write(HERE/f'4class_parallel_start{index}_progress.json',progress)
            print(json.dumps(progress),flush=True)
        result=optimize(first,eligible,cells,supports,start_id=index,callback=callback)
        result.update(name=name,start_id=index,optimizer_sha256=sha(HERE/'unit_optimizer.py'))
        temporary=folder/f'parallel_start_{index}.json'
        write(temporary,safe(result))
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
