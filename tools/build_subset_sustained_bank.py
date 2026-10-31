"""Replay the registered dwell family on complete, preserved R10 subset paths.

The family is bound to the earlier full-reference derivation. No family is
chosen by human outcomes, and repeated same-stream controls are counted once.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.sustained_readout import evaluate,configurations
from behavioral.research.dominance_readout import population_order
from behavioral.research.gated_readout import gated_readout
from decision.readout import causal_rates
from tools.collect_kaggle_wang_results import Inventory
from tools.fit_paired_wang_subset import checked_subset
from tools.build_sustained_readout_bank import native_key,legacy_matches,FLOAT_FIELDS,BOOL_FIELDS


class Controls:
    def __init__(self):self.values={}

    def keep(self,row,values,trace):
        allowed={'background_control':('background',),'rotating_control':('equal','preferred')}
        if row.get('control') not in allowed.get(row['phase'],()):
            raise ValueError('Only registered background/rotating controls may be deduplicated')
        key=(row['phase'],row['native_seed'],row['slot'],row['repeat'],row.get('preferred'),row['label'])
        digest=hashlib.sha256(np.ascontiguousarray(trace).tobytes()).hexdigest()
        if key in self.values:
            old,old_values=self.values[key]
            if old!=digest:raise ValueError('Repeated same-stream control has different native spike counts')
            for field in values:np.testing.assert_equal(old_values[field],values[field])
            return False
        self.values[key]=(digest,{key:value.copy() for key,value in values.items()});return True


def derive(bank_path,family_path,task,output,*,seconds=600):
    bank_path,family_path,output=map(lambda p:Path(p).resolve(),(bank_path,family_path,output))
    if output.exists():raise FileExistsError('Keep each subset derivation immutable')
    if not 0<seconds<=2700:raise ValueError('At most45minutes per local stage')
    start=time.monotonic();proof,entry,canonical=checked_subset(bank_path,task)
    old=read(family_path);policy=entry['decision_readout']
    views=[dict(id='legacy-gate075',**policy),*configurations()]
    if (policy['rule']!='legacy_threshold_gate' or policy['gate_fraction']!=.75
            or old['schema']!='verified_full_R10_sustained_views_v1' or old['status']!='derived'
            or old['views']!=views or old['code_sha256']!=sha(ROOT/'behavioral/research/sustained_readout.py')):
        raise ValueError('Exactly the previously registered legacy/dwell family is required')
    expected={native_key(r):r for r in canonical};found={};control=Controls();controls=[];sources=[]
    if len(expected)!=len(canonical):raise ValueError('Duplicate original native path')
    output.mkdir(parents=True)
    write(output/'protocol.json',dict(source_bank=str(bank_path),source_bank_sha256=sha(bank_path),
        prior_reference_family=str(family_path),prior_reference_family_sha256=sha(family_path),views=views,
        code_sha256=sha(__file__),readout_sha256=old['code_sha256'],new_neural_trials=0,human_outcomes_loaded=False))
    for index,source in enumerate(proof['inputs']):
        raw_path=Path(source['proof']);raw=read(raw_path);base=raw_path.parent.parent
        jobs_path=ROOT/'dist/kaggle_parallel_vision'/raw['run_id']/'jobs_manifest.json'
        job=next(j for j in read(jobs_path)['jobs'] if j['kernel_slug']==source['ref'])
        saved=next(e for e in raw['jobs'] if e['ref']==source['ref']);state_path=base/'deployment.json'
        inv=Inventory(base/'artifact_inventory'/(job['job']+'.json'),job,read(state_path)['jobs'][job['job']],base)
        if not inv.value['backup_complete'] or sha(inv.path)!=saved['inventory_sha256']:raise ValueError('Every published file must be preserved')
        lookup={(r['batch'],r['slot']):r for r in read_endpoints(saved['endpoint_path'])}
        for batch in job['native_plan']['batches']:
            if time.monotonic()-start>seconds:raise TimeoutError('Incomplete native readout derivation retained')
            prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
            inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
            with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as a:
                counts=a['pool_counts'];clock=a['time_ms'];rates=causal_rates(counts)
            if rates.shape!=(20,int(task[0]),30000) or not np.allclose(clock,np.arange(30000)*.1,atol=1e-8,rtol=0):
                raise ValueError('Actual2000-neuron population clock changed')
            legacy=gated_readout(rates,clock,threshold_hz=policy['threshold_hz'],
                window_ms=batch['setting']['window_ms'],gate_fraction=.75)
            newer=evaluate(population_order(rates),clock,views[1:])
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                row=lookup[batch['index'],slot];legacy_matches(row,legacy,slot)
                values={key:np.r_[legacy[key][slot] if key in legacy else np.nan,newer[key][:,slot]]
                        for key in (*FLOAT_FIELDS,*BOOL_FIELDS,'choice')}
                if row['noise_level']==0:
                    if control.keep(row,values,counts[slot]):controls.append((row,values))
                else:
                    key=native_key(row)
                    if key not in expected or row!=expected[key] or key in found:raise ValueError('A noisy path is missing, duplicated or changed')
                    found[key]=values
            if batch['index']%5==0:
                progress=dict(status='running',task=task,phase='replay_subset_R10_readouts',
                    shard=index+1,shards=len(proof['inputs']),batches_done=batch['index']+1,
                    batches_total=len(job['native_plan']['batches']),new_neural_trials=0)
                write(output/'progress.json',progress);print('SUBSET_READOUT '+json.dumps(progress),flush=True)
        sources.append(dict(proof=str(raw_path),proof_sha256=sha(raw_path),inventory=str(inv.path),inventory_sha256=sha(inv.path),jobs=str(jobs_path),jobs_sha256=sha(jobs_path)))
    if set(found)!=set(expected):raise ValueError('Not all original R10 paths were replayed')
    if sum(r.get('control')=='background' for r,_ in controls)!=20 or len(controls)!=40:
        raise ValueError('Exactly20unique background and20rotating control streams required')
    rows=[r for r,_ in controls]+canonical;values=[v for _,v in controls]+[found[native_key(r)] for r in canonical]
    rows_path=output/'native_rows.jsonl'
    with rows_path.open('x') as stream:
        for r in rows:stream.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    arrays=output/'views.npz';np.savez_compressed(arrays,**{key:np.stack([v[key] for v in values],axis=1) for key in values[0]})
    result=dict(schema='verified_subset_R10_sustained_views_v1',status='derived',task=task,
        source_bank=str(bank_path),source_bank_sha256=sha(bank_path),sources=sources,
        native_rows=str(rows_path),native_rows_sha256=sha(rows_path),outcomes=str(arrays),outcomes_sha256=sha(arrays),
        views=views,setting=entry['locked_candidate'],legacy_policy=policy,subset_coverage=entry['subset_repeated_coverage'],
        prior_reference_family=str(family_path),prior_reference_family_sha256=sha(family_path),
        code_sha256=sha(__file__),sustained_sha256=sha(ROOT/'behavioral/research/sustained_readout.py'),
        gate_sha256=sha(ROOT/'behavioral/research/gated_readout.py'),rates_sha256=sha(ROOT/'decision/readout.py'),
        data_paths=len(canonical),unique_background_controls=20,unique_rotating_controls=20,
        controls_repeated_across_shards_are_not_extra_repetitions=True,legacy_exactly_reproduced=True,
        new_neural_trials=0,new_human_fits=0,goal_complete=False,wall_seconds=time.monotonic()-start)
    write(output/'manifest.json',result);write(output/'progress.json',dict(status='derived',task=task,phase='subset_R10_readouts_complete'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bank-path','family-path','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--seconds',type=float,default=600);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=a.seconds):r=derive(a.bank_path,a.family_path,a.task,a.output,seconds=a.seconds)
    print(json.dumps({k:r[k] for k in ('status','task','data_paths','unique_background_controls','wall_seconds')}))
