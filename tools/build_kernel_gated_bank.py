"""Derive a registered gate/dwell family from preserved full-Wang R10 spikes.

No neural simulation, SNN update or human outcome is used. Repeated controls
must have identical actual spike counts and outcomes before deduplication.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.gated_sustained_readout import evaluate_gated,configurations
from behavioral.research.dominance_readout import population_order
from behavioral.research.locked_readout import apply_policy
from decision.readout import causal_rates
from tools.kernel_sampling_data import checked_subset
from tools.build_sustained_readout_bank import native_key,legacy_matches,FLOAT_FIELDS,BOOL_FIELDS
from tools.build_subset_sustained_bank import Controls
from tools.build_coupling_readout_bank import assert_matched,stimulus_key
from tools.collect_kaggle_wang_results import Inventory


def policy_equal(left,right):
    return all(left.get(k)==right.get(k) for k in ('threshold_hz','margin_hz','dwell_ms','gate_fraction'))


def derive(reference,selected,protocol,output,seconds=900):
    paths={name:Path(path).resolve() for name,path in [('reference',reference),('kernel',selected)]}
    protocol,output=Path(protocol).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Keep every raw R10 derivation immutable')
    registered=read(protocol)
    if (registered['status']!='registered_hypothesis_no_human_fit_started' or registered['configs']!=configurations()
            or registered['code_sha256']!=sha(ROOT/'behavioral/research/gated_sustained_readout.py')):
        raise ValueError('Unchanged prior gate/dwell hypothesis required')
    started=time.monotonic();output.mkdir(parents=True);parts={};all_views=[];rows_by_model={};arrays_by_model={}
    fields=(*FLOAT_FIELDS,*BOOL_FIELDS,'choice')
    for component,path in paths.items():
        raw_bank=read(path);task=raw_bank['jobs'][0]['task']
        proof,entry,canonical=checked_subset(path,task)
        if task!='4class' or len(canonical)!=2000:raise ValueError('Registered four-choice 200image x10paths required')
        policy=entry['decision_readout'];specs=[dict(policy,id='locked',baseline_component=component)]
        if component=='kernel':specs += [c for c in configurations() if not policy_equal(c,policy)]
        views=[dict(s,id=component+'__'+s['id'],readout_id=s['id'],physical_candidate=component,
                    setting=entry['locked_candidate']) for s in specs]
        expected={native_key(r):r for r in canonical};found={};control=Controls();kept=[];sources=[]
        for number,source in enumerate(proof['inputs']):
            raw=read(source['proof']);jobs=ROOT/'dist/kaggle_parallel_vision'/raw['run_id']/'jobs_manifest.json'
            job=next(j for j in read(jobs)['jobs'] if j['kernel_slug']==source['ref'])
            base=ROOT.parent/'work/kaggle_parallel_vision'/raw['run_id'];state=read(base/'deployment.json')
            inv=Inventory(base/'artifact_inventory'/(job['job']+'.json'),job,state['jobs'][job['job']],base)
            saved=next(e for e in raw['jobs'] if e['ref']==source['ref'])
            if sha(inv.path)!=saved['inventory_sha256'] or not inv.value['backup_complete']:
                raise ValueError('Published raw native source/inventory changed')
            lookup={(r['batch'],r['slot']):r for r in read_endpoints(saved['endpoint_path'])}
            for batch in job['native_plan']['batches']:
                if time.monotonic()-started>=seconds:raise TimeoutError('Readout derivation budget; no native retry')
                prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
                path_array=inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
                with np.load(path_array,allow_pickle=False) as a:
                    counts=a['pool_counts'];clock=a['time_ms'];rates=causal_rates(counts)
                if rates.shape!=(20,4,30000) or not np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8):
                    raise ValueError('Actual full-neuron trajectory or clock changed')
                locked=apply_policy(rates,clock,policy,window_ms=batch['setting']['window_ms'])
                newer=evaluate_gated(population_order(rates),clock,specs[1:],window_ms=batch['setting']['window_ms']) if len(specs)>1 else {}
                for slot,item in enumerate(batch['items']):
                    if item is None:continue
                    row=lookup[batch['index'],slot];legacy_matches(row,locked,slot)
                    values={}
                    for field in fields:
                        head=np.asarray([locked[field][slot] if field in locked else np.nan])
                        tail=newer[field][:,slot] if field in newer else np.empty(0,dtype=head.dtype)
                        values[field]=np.concatenate([head,tail])
                    if row.get('control'):
                        if control.keep(row,values,counts[slot]):kept.append((row,values))
                    else:
                        key=native_key(row)
                        if key not in expected or row!=expected[key] or key in found:raise ValueError('Data path duplicated/changed')
                        found[key]=values
                if batch['index']%5==0:
                    progress=dict(status='running',task=task,phase='derive_causal_gated_R10_views',component=component,
                        shard=number+1,batches_done=batch['index']+1,batches_total=len(job['native_plan']['batches']),new_neural_paths=0)
                    write(output/'progress.json',progress);print('KERNEL_GATED_VIEWS '+json.dumps(progress),flush=True)
            sources.append(dict(proof=source['proof'],proof_sha256=sha(source['proof']),inventory=str(inv.path),inventory_sha256=sha(inv.path)))
        if set(found)!=set(expected) or len(kept)!=40 or sum(r.get('control')=='background' for r,_ in kept)!=20:
            raise ValueError('All data and exactly20 unique background +20rotating streams required')
        pairs=kept+[(row,found[native_key(row)]) for row in canonical]
        pairs.sort(key=lambda p:stimulus_key(p[0]));rows_by_model[component]=[r for r,v in pairs]
        arrays_by_model[component]={key:np.stack([v[key] for r,v in pairs],axis=1) for key in fields}
        all_views.extend(views)
        parts[component]=dict(source_bank=str(path),source_bank_sha256=sha(path),sources=sources,
            setting=entry['locked_candidate'],locked_policy=policy,coverage=entry['subset_repeated_coverage'],
            cohort_sha256=proof['cohort_sha256'],views=len(views))
    assert_matched(rows_by_model)
    if len({v['cohort_sha256'] for v in parts.values()})!=1:raise ValueError('Different human cohorts')
    rows_path=output/'physical_rows.json';write(rows_path,rows_by_model)
    arrays=output/'views.npz';np.savez_compressed(arrays,**{key:np.concatenate([arrays_by_model[name][key] for name in paths],axis=0) for key in fields})
    result=dict(schema='kernel_R10_gated_readout_bank_v1',status='derived',task='4class',components=parts,
        models=list(paths),views=all_views,rows_per_model=2040,physical_data_paths=4000,neural_repeats_per_image=10,
        physical_rows=str(rows_path),physical_rows_sha256=sha(rows_path),outcomes=str(arrays),outcomes_sha256=sha(arrays),
        cohort_sha256=next(iter(parts.values()))['cohort_sha256'],code_sha256=sha(__file__),
        hypothesis=str(protocol),hypothesis_sha256=sha(protocol),gated_algorithm_sha256=registered['code_sha256'],
        native_readout_sha256=sha(ROOT/'decision/readout.py'),locked_policy_sha256=sha(ROOT/'behavioral/research/locked_readout.py'),
        controls_repeated_across_shards_are_not_extra_repetitions=True,views_are_not_neural_repetitions=True,
        human_outcomes_used=False,new_neural_trials=0,human_fit_accepted=False,goal_complete=False,wall_seconds=time.monotonic()-started)
    write(output/'manifest.json',result);write(output/'progress.json',dict(status='derived',task='4class',phase='gated_R10_bank_complete'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('reference','selected','protocol','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=900);a=p.parse_args()
    r=derive(a.reference,a.selected,a.protocol,a.output,a.seconds)
    print(json.dumps(dict(status=r['status'],views=len(r['views']),paths=r['physical_data_paths'])))
