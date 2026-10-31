"""Separate kernel comparison adapter; original producer stays immutable.
Copied build_coupling_readout_bank.py SHA256 fa9eafb8489ba666c35e3512f63b000dd6b800213d2b537603005bff3571b65a.
Uses the same neuronal readout and human observation/scoring equations.
"""
"""Compact matched views of independently verified full-Wang coupling trials.

Every physical candidate has its own native paths. The columns align identical
image/control, noise and random-slot identities across candidates; readout views
are never additional neural repetitions. No human outcomes enter derivation.
"""
from pathlib import Path
import argparse,json,os,sys,time
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.gated_readout import gated_readout
from behavioral.research.sustained_readout import evaluate,configurations
from behavioral.research.dominance_readout import population_order
from tools.collect_kaggle_wang_results import Inventory
from tools.collect_kernel_wang import controlled_coupling_scope
from decision.readout import causal_rates,threshold_readout

FIELDS=('choice','tie','timeout','neural_latency_ms','confidence_rate_gap_hz')


def stimulus_key(row):
    return (row['phase'],row.get('control'),row.get('preferred'),row['source_id'],
            float(row['noise_level']),row['repeat'],row['slot'])


def assert_matched(rows_by_model):
    first=None
    for name,rows in rows_by_model.items():
        keys=[stimulus_key(r) for r in rows]
        if len(set(keys))!=len(keys):raise ValueError('Duplicate physical image/control slot in a candidate')
        labelled=[(key,r['label']) for key,r in zip(keys,rows)]
        if first is None:first=labelled
        elif labelled!=first:raise ValueError('Candidate image/noise/label/slot order differs')
    if not first:raise ValueError('No native candidate paths')
    return first


def readout_specs(task):
    h=20. if task=='3class' else 30.
    old=dict(id='legacy-gate075',rule='legacy_threshold_gate',threshold_hz=h,
             margin_hz=None,dwell_ms=0.,gate_fraction=.75)
    # Same prespecified family as the completed R10 comparison, retained here
    # to test whether its failure depends on connector/input time scale.
    return [old,*[c for c in configurations() if c['dwell_ms']>0]]


def matched_views(models,rows,specs):
    result=[]
    for name in models:
        settings={json.dumps(r['setting'],sort_keys=True) for r in rows[name]}
        if len(settings)!=1:raise ValueError('A physical candidate changes its actual input or circuit')
        setting=rows[name][0]['setting']
        result.extend(dict(spec,id=name+'__'+spec['id'],readout_id=spec['id'],
            physical_candidate=name,setting=setting) for spec in specs)
    if len({v['id'] for v in result})!=len(result):raise ValueError('Distinct physical/readout identities required')
    return result


def build(jobs_path,state_path,proof_path,task,output,*,seconds=600):
    jobs_path,state_path,proof_path,output=(Path(p).resolve() for p in (jobs_path,state_path,proof_path,output))
    if output.exists():raise FileExistsError('Preserve each compact derivation')
    started=time.monotonic();manifest=read(jobs_path);proof=read(proof_path);state=read(state_path)
    job=next(j for j in manifest['jobs'] if j['tasks']==[task]);entry=next(e for e in proof['jobs'] if e['task']==task)
    scope=controlled_coupling_scope(job)
    if (scope is None or proof['status']!='verified' or proof['jobs_manifest_sha256']!=sha(jobs_path)
            or proof['deployment_sha256']!=sha(state_path) or manifest['run_id']!=state['run_id']
            or entry['status']!='verified' or entry['ref']!=job['kernel_slug'] or entry['version']!=1
            or sha(entry['endpoint_path'])!=entry['endpoint_sha256']):
        raise ValueError('Exact completed coupling study must independently verify first')
    inv=Inventory(state_path.parent/'artifact_inventory'/(job['job']+'.json'),job,state['jobs'][job['job']],state_path.parent)
    if not inv.value['backup_complete'] or sha(inv.path)!=entry['inventory_sha256']:raise ValueError('All published files must be preserved')
    specs=readout_specs(task);models=[c['id'] for c in job['native_plan']['candidates']]
    h=specs[0]['threshold_hz'];canonical=[r for r in read_endpoints(entry['endpoint_path']) if r['threshold_hz']==h]
    rows={name:[r for r in canonical if r['candidate']==name] for name in models};assert_matched(rows)
    columns={(name,r['batch'],r['slot']):i for name,rs in rows.items() for i,r in enumerate(rs)}
    n=len(rows[models[0]]);views=matched_views(models,rows,specs)
    shape=(len(views),n);values={key:np.full(shape,np.nan) for key in ('neural_latency_ms','confidence_rate_gap_hz')}
    values.update(choice=np.full(shape,-1,np.int16),tie=np.zeros(shape,bool),timeout=np.ones(shape,bool))
    filled={name:np.zeros(n,bool) for name in models};output.mkdir(parents=True)
    for batch in job['native_plan']['batches']:
        if time.monotonic()-started>=seconds:raise TimeoutError('Incomplete coupling derivation retained')
        name=batch['setting']['id'];offset=models.index(name)*len(specs)
        prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
        inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
        with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as a:
            rates=causal_rates(a['pool_counts']);clock=a['time_ms']
        if rates.shape!=(20,int(task[0]),30000) or not np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8):
            raise ValueError('Actual full-Wang population/clock dimensions differ')
        old=gated_readout(rates,clock,threshold_hz=h,window_ms=batch['setting']['window_ms'],gate_fraction=.75)
        canonical_values=threshold_readout(rates,clock,threshold_hz=h)
        new=evaluate(population_order(rates),clock,specs[1:])
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            col=columns[name,batch['index'],slot];row=rows[name][col]
            if filled[name][col]:raise ValueError('Native path duplicated in compact bank')
            if any(row[key]!=canonical_values[key][slot] for key in ('choice','tie','timeout')):
                raise ValueError('Canonical source readout no longer reproduces')
            for field,key,factor in [('L_s','neural_latency_ms',.001),('gap_hz','confidence_rate_gap_hz',1.)]:
                val=float(canonical_values[key][slot])*factor
                if (row[field] is None)!=(not np.isfinite(val)) or row[field] is not None and not np.isclose(row[field],val,rtol=1e-10,atol=1e-12):
                    raise ValueError('Canonical source time/gap changed')
            for key in FIELDS:
                values[key][offset,col]=old[key][slot]
                values[key][offset+1:offset+len(specs),col]=new[key][:,slot]
            path=dict(ref=job['kernel_slug'],version=1,batch=batch['index'],slot=slot,seed=job['seed'])
            row.update(native_seed=job['seed'],physical_native_path=path)
            filled[name][col]=True
        if batch['index']%5==0:
            progress=dict(status='running',task=task,phase='derive_matched_readout_views',batches_done=batch['index']+1,
                batches_total=len(job['native_plan']['batches']),new_neural_trials=0,elapsed_seconds=time.monotonic()-started)
            write(output/'progress.json',progress);print('COUPLING_VIEWS '+json.dumps(progress),flush=True)
    if not all(a.all() for a in filled.values()):raise ValueError('Some native paths omitted')
    rows_path=output/'physical_rows.json';write(rows_path,rows)
    arrays=output/'views.npz';np.savez_compressed(arrays,**values)
    result=dict(producer_tool='tools/build_kernel_readout_bank.py',schema='verified_matched_coupling_views_v1',status='derived',task=task,views=views,
        models=models,rows_per_model=n,physical_native_paths=n*len(models),views_are_not_neural_repetitions=True,
        native_seed=job['seed'],source_jobs=str(jobs_path),source_jobs_sha256=sha(jobs_path),source_proof=str(proof_path),
        source_proof_sha256=sha(proof_path),source_inventory=str(inv.path),source_inventory_sha256=sha(inv.path),
        cohort_sha256=job['cohort_sha256'],physical_rows=str(rows_path),physical_rows_sha256=sha(rows_path),
        outcomes=str(arrays),outcomes_sha256=sha(arrays),code_sha256=sha(__file__),
        sustained_algorithm_sha256=sha(ROOT/'behavioral/research/sustained_readout.py'),scope=scope,
        human_outcomes_used=False,neural_repeats_per_noisy_image=1,full_stimulus_evaluation=False,
        new_neural_trials=0,goal_complete=False,wall_seconds=time.monotonic()-started)
    write(output/'manifest.json',result);write(output/'progress.json',dict(status='derived',task=task,phase='matched_views_complete'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs-path','state-path','proof-path','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--seconds',type=float,default=600);a=p.parse_args()
    r=build(a.jobs_path,a.state_path,a.proof_path,a.task,a.output,seconds=a.seconds)
    print(json.dumps(dict(task=a.task,status=r['status'],native_paths=r['physical_native_paths'],views=len(r['views']))))
