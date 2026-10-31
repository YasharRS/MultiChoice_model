"""Derive matched readout views for a verified actual intrinsic Wang experiment.

The earlier coupling-bank producer is retained unchanged for historical replay.
This producer explicitly verifies which recurrent parameters varied and keeps
all seven registered thresholds. Readout views are not neural repetitions.
"""
from pathlib import Path
import argparse,json,os,sys,time
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.gated_readout import gated_readout
from behavioral.research.sustained_readout import evaluate
from behavioral.research.dominance_readout import population_order
from decision.extended import ExtendedCircuit
from decision.readout import causal_rates,threshold_readout
from tools.build_coupling_readout_bank import assert_matched,matched_views,FIELDS
from tools.collect_kaggle_wang_results import Inventory


def scope(job):
    rows=job['native_plan']['candidates'];parameters=('w_plus','inhibition_scale','tau_nmda_ms','background_scale','selective_recurrence_scale','excitatory_tau_ms')
    if not job.get('controlled_intrinsic') or not job.get('recurrent_fitting') or job.get('controlled_coupling'):
        raise ValueError('Actual matched intrinsic experiment required')
    if len({tuple(row[key] for key in ('evidence_case','gain','contrast','window_ms')) for row in rows})!=1:
        raise ValueError('Input differs; cannot interpret a matched intrinsic contrast')
    actual=[key for key in parameters if len({ExtendedCircuit.from_dict(row['circuit']).to_dict()[key] for row in rows})>1]
    if actual!=job['varied_intrinsic_dimensions'] or ExtendedCircuit.from_dict(rows[0]['circuit'])!=ExtendedCircuit():
        raise ValueError('Actual changed parameters or original-circuit reference differ')
    return dict(intrinsic_optimization_performed=True,varied_intrinsic_dimensions=actual,original_recurrent_parameters_fixed=False,
        connector_and_input_fixed=True,source_code_reused=True,readout_views_are_not_neural_repetitions=True)


def specs(task):
    h=20. if task=='3class' else 30.
    return [dict(id='legacy-gate075',rule='legacy_threshold_gate',threshold_hz=h,margin_hz=None,dwell_ms=0.,gate_fraction=.75),
        *[dict(id=f'h{threshold:g}-m{margin:g}-d{dwell:g}',rule='sustained_same_winner',threshold_hz=threshold,
            margin_hz=margin,dwell_ms=dwell,gate_fraction=0.) for threshold in (10.,15.,20.,25.,30.,35.,40.) for margin in (0.,5.) for dwell in (50.,100.)]]


def build(jobs_path,state_path,proof_path,task,output,seconds=600):
    jobs_path,state_path,proof_path,output=(Path(p).resolve() for p in (jobs_path,state_path,proof_path,output))
    if output.exists():raise FileExistsError('Keep every native derivation immutable')
    started=time.monotonic();manifest,proof,state=read(jobs_path),read(proof_path),read(state_path)
    job=next(j for j in manifest['jobs'] if j['tasks']==[task]);entry=next(e for e in proof['jobs'] if e['task']==task);scientific_scope=scope(job)
    if (proof['status']!='verified' or proof['jobs_manifest_sha256']!=sha(jobs_path) or proof['deployment_sha256']!=sha(state_path)
            or manifest['run_id']!=state['run_id'] or entry['status']!='verified' or entry['ref']!=job['kernel_slug'] or entry['version']!=1
            or sha(entry['endpoint_path'])!=entry['endpoint_sha256']):raise ValueError('Exact completed intrinsic source has not independently verified')
    inv=Inventory(state_path.parent/'artifact_inventory'/(job['job']+'.json'),job,state['jobs'][job['job']],state_path.parent)
    if not inv.value['backup_complete'] or sha(inv.path)!=entry['inventory_sha256']:raise ValueError('All published source files must be preserved first')
    configs=specs(task);models=[c['id'] for c in job['native_plan']['candidates']];h=configs[0]['threshold_hz']
    canonical=[r for r in read_endpoints(entry['endpoint_path']) if r['threshold_hz']==h]
    rows={name:[r for r in canonical if r['candidate']==name] for name in models};assert_matched(rows)
    columns={(name,r['batch'],r['slot']):i for name,rs in rows.items() for i,r in enumerate(rs)}
    n=len(rows[models[0]]);views=matched_views(models,rows,configs);shape=(len(views),n)
    values={key:np.full(shape,np.nan) for key in ('neural_latency_ms','confidence_rate_gap_hz')}
    values.update(choice=np.full(shape,-1,np.int16),tie=np.zeros(shape,bool),timeout=np.ones(shape,bool));filled={name:np.zeros(n,bool) for name in models}
    output.mkdir(parents=True)
    for batch in job['native_plan']['batches']:
        if time.monotonic()-started>=seconds:raise TimeoutError('Incomplete intrinsic readout derivation retained')
        name=batch['setting']['id'];offset=models.index(name)*len(configs);prefix=f"human_outputs/batches/batch_{batch['index']:04d}/"
        meta=inv.json(prefix+'batch.json');inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
        with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as a:rates=causal_rates(a['pool_counts']);clock=a['time_ms']
        if rates.shape!=(20,int(task[0]),30000) or not np.allclose(clock,np.arange(30000)*.1,atol=1e-8,rtol=0):raise ValueError('Full native geometry or dt changed')
        old=gated_readout(rates,clock,threshold_hz=h,window_ms=batch['setting']['window_ms'],gate_fraction=.75)
        source_readout=threshold_readout(rates,clock,threshold_hz=h);new=evaluate(population_order(rates),clock,configs[1:])
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            col=columns[name,batch['index'],slot];row=rows[name][col]
            if filled[name][col]:raise ValueError('Duplicate native path')
            if any(row[key]!=source_readout[key][slot] for key in ('choice','tie','timeout')):raise ValueError('Canonical unique/tied/timeout readout differs')
            for field,key,factor in [('L_s','neural_latency_ms',.001),('gap_hz','confidence_rate_gap_hz',1.)]:
                value=float(source_readout[key][slot])*factor
                if (row[field] is None)!=(not np.isfinite(value)) or row[field] is not None and not np.isclose(row[field],value,rtol=1e-10,atol=1e-12):raise ValueError('Canonical neural time/gap differs')
            for key in FIELDS:values[key][offset,col]=old[key][slot];values[key][offset+1:offset+len(configs),col]=new[key][:,slot]
            row.update(native_seed=job['seed'],physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=batch['index'],slot=slot,seed=job['seed']));filled[name][col]=True
        if batch['index']%5==0:
            progress=dict(status='running',task=task,phase='derive_intrinsic_readout_views',batches_done=batch['index']+1,batches_total=len(job['native_plan']['batches']))
            write(output/'progress.json',progress);print('INTRINSIC_VIEWS '+json.dumps(progress),flush=True)
    if not all(a.all() for a in filled.values()):raise ValueError('Incomplete native paths')
    rows_path=output/'physical_rows.json';write(rows_path,rows);arrays=output/'views.npz';np.savez_compressed(arrays,**values)
    result=dict(schema='verified_matched_coupling_views_v1',status='derived',task=task,producer_tool='tools/build_intrinsic_readout_bank.py',
        views=views,models=models,rows_per_model=n,physical_native_paths=n*len(models),views_are_not_neural_repetitions=True,native_seed=job['seed'],
        source_jobs=str(jobs_path),source_jobs_sha256=sha(jobs_path),source_proof=str(proof_path),source_proof_sha256=sha(proof_path),source_inventory=str(inv.path),source_inventory_sha256=sha(inv.path),
        cohort_sha256=job['cohort_sha256'],physical_rows=str(rows_path),physical_rows_sha256=sha(rows_path),outcomes=str(arrays),outcomes_sha256=sha(arrays),
        code_sha256=sha(__file__),sustained_algorithm_sha256=sha(ROOT/'behavioral/research/sustained_readout.py'),scope=scientific_scope,human_outcomes_used=False,
        neural_repeats_per_noisy_image=1,full_stimulus_evaluation=False,new_neural_trials=0,goal_complete=False,wall_seconds=time.monotonic()-started)
    write(output/'manifest.json',result);write(output/'progress.json',dict(status='derived',task=task,phase='intrinsic_views_complete'));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs-path','state-path','proof-path','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);a=p.parse_args();r=build(a.jobs_path,a.state_path,a.proof_path,a.task,a.output)
    print(json.dumps(dict(task=a.task,status=r['status'],native_paths=r['physical_native_paths'],views=len(r['views']))))
