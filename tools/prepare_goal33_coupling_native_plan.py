"""Prepare replay-bound identity native plans; no submission or simulation.

Identity plans are technical fixtures, not instructions to repeat cached center
simulations. A new worker/collector/objective and fresh nonduplicate search must
be verified before the next native dispatch.
"""
from pathlib import Path
import argparse, json, shutil, sys, time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.score_goal33_native_point import read,bind,bound
from tools.kaggle_parallel_vision import write_json
from behavioral.research.class_shared_coupling_plan import load_capsule,make_plan,key,dispatch


def prepare(input_review,output):
    cpu,tick=time.process_time(),time.monotonic();review=read(input_review);output=Path(output)
    if output.exists():raise FileExistsError('Preserve native plan preparations')
    if review['status']!='verified_identity_and_sensory_domain_not_native_fit':
        raise ValueError('Full independently verified parent identity inputs required')
    prep=bound(review['preparation']);reg=bound(prep['registration'])
    directions=bound(bound(reg['direction_review'])['manifest'])
    if shutil.disk_usage(output.parent).free<512*1024**2+8*1024**2:
        raise OSError('Keep a save reserve before plan preparation')
    output.mkdir(parents=True);tasks={}
    for task,row in prep['tasks'].items():
        if review['tasks'][task]['capsule_manifest']!=row['manifest']:
            raise ValueError('Independent review belongs to a different capsule')
        proposal=bound(directions['tasks'][task]);score=bound(proposal['parent_measurement'])
        bank=bound(score['native_bank']);manifest=bound(bank['jobs_manifest'])
        entry=next(e for e in bank['candidates'] if e['task']==task and e['parameter_key']==score['parameter_key'])
        job=next(j for j in manifest['jobs'] if j['job']==entry['job']);run=Path(bank['terminal_state']['path']).parent
        inventory=read(run/'artifact_inventory'/(job['job']+'.json'))
        batch=next(b for b in job['native_plan']['batches'] if b['phase']=='six_intrinsic_full_noisy_native_objective_R1')
        name=f"human_outputs/batches/batch_{batch['index']:04d}/activity.npz"
        fixture=next(f for f in inventory['files'] if f['name']==name)
        fixture_binding=bind(fixture['local_path'])
        if fixture_binding['sha256']!=fixture['sha256'] or fixture['backup_status'] not in ('downloaded','verified'):
            raise ValueError('Actual fixed-parent input/count/raster fixture changed')
        cap=load_capsule(Path(row['manifest']['path']).parent,row['manifest']['sha256'],task,row['original_checkpoint_sha256'])
        spec=dict(task=task,context='source_0',parameters=cap.settings,parameter_key=key(cap),
            method='identity_replay_fixture_not_a_new_native_request',
            reference_candidate=job['native_plan']['reference_candidate'],
            anchor_batches=job['native_plan']['batches'][:3],parent_anchor_batch=batch,
            parent_anchor=dict(relative_path=f'validation_evidence/shared_coupling/{task}_parent.npz',
                sha256=fixture['sha256'],ref=job['kernel_slug'],version=1,batch=batch['index']))
        plan=make_plan(cap,task,spec);folder=output/task;folder.mkdir()
        write_json(folder/'design.json',spec);write_json(folder/'native_plan.json',plan)
        tasks[task]=dict(design=bind(folder/'design.json'),plan=bind(folder/'native_plan.json'),
            actual_parent_fixture=fixture_binding,readout=job['decision_readout'],
            allocation=dispatch(plan),native_data_paths_planned=plan['coverage']['native_data_paths'],
            new_native_paths_executed=0,cached_identity_must_not_be_submitted_as_a_new_center=True)
    result=dict(schema='shared_coupling_native_identity_plan_preparation_v33',
        status='identity_plans_validated_not_execution_ready',input_review=bind(input_review),
        source={n:bind(ROOT/n)['sha256'] for n in ('behavioral/research/class_shared_coupling_plan.py',
            'tools/prepare_goal33_coupling_native_plan.py')},tasks=tasks,
        remaining_before_dispatch=['separate native input/worker and fixed-parent raster replay gate',
            'collector and ownTRAIN objective adapter with unchanged acceptance',
            'fresh three-dimensional Ax identity/history and nonduplicate initial requests',
            'independent source/privacy/CPU-CUDA/Hz/storage/quota preflight'],
        new_remote_submissions=0,new_native_paths=0,new_fits=0,held_human_outcomes_read=False,
        human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-review',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=prepare(a.input_review,a.output);print(json.dumps(dict(status=r['status'],new_remote_submissions=0)))
