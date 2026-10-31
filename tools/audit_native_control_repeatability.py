"""Compare preserved actual native control spikes across submitted jobs.

Matching seeds/source claims are insufficient: compare every saved numeric
array for matching circuits, control schedules and physical replica slots.
No native paths are added, relabeled or counted as new repetitions here.
"""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from decision.extended import ExtendedCircuit
from tools.collect_kaggle_wang_results import Inventory


def array_comparison(left,right):
    if set(left)!=set(right):return dict(exact=False,reason='array names differ',left_keys=sorted(left),right_keys=sorted(right))
    records={}
    for name in sorted(left):
        a,b=left[name],right[name]
        same_shape=a.shape==b.shape;numeric=a.dtype.kind in 'biufc' and b.dtype.kind in 'biufc'
        exact=same_shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
        records[name]=dict(exact=exact,left_shape=list(a.shape),right_shape=list(b.shape),
                           left_dtype=str(a.dtype),right_dtype=str(b.dtype))
        if numeric and same_shape and a.size:
            records[name]['different_elements']=int(np.count_nonzero(a!=b))
            records[name]['max_absolute_difference']=float(np.max(np.abs(a.astype(float)-b.astype(float))))
    return dict(exact=all(v['exact'] for v in records.values()),arrays=records)


def canonical_events(arrays):
    """Keep spike tuples together; only buffer order of simultaneous events is irrelevant."""
    result={key:np.asarray(value).copy() for key,value in arrays.items()}
    for prefix in ('raster_','raster_i_'):
        names=[prefix+suffix for suffix in ('times_ms','indices','trial_ids','pool_ids')]
        if any(name not in result for name in names):raise ValueError('All spike event tuple columns required')
        t,index,trial,pool=(result[name] for name in names)
        if any(a.ndim!=1 or a.shape!=t.shape for a in (t,index,trial,pool)):
            raise ValueError('Spike tuple column shapes differ')
        order=np.lexsort((pool,index,t,trial))
        for name in names:result[name]=result[name][order]
    return result


def control_key(batch):
    p=ExtendedCircuit.from_dict(batch['setting']['circuit']).to_dict()
    items=batch['items']
    if len(items)!=20 or any(i is None or i.get('control') not in ('background','equal','preferred') for i in items):
        raise ValueError('Exactly twenty actual control replicas required')
    return fingerprint(dict(circuit=p,phase=batch['phase'],
        window_ms=batch['setting']['window_ms'],gain=batch['setting']['gain'],contrast=batch['setting']['contrast'],
        slots=[{key:i.get(key) for key in ('control','preferred','repeat')} for i in items]))


def image_key(batch):
    """Exact physical slot alignment matters even with the same bag of images."""
    if batch['phase']!='intrinsic_r3_search' or len(batch['items'])!=20:
        raise ValueError('Only actual internal R3 sensory batches supported')
    slots=[]
    for slot,item in enumerate(batch['items']):
        if item is None:slots.append(None);continue
        if ('control' in item or item.get('split')!='test_noisy' or item.get('expected_slot')!=slot):
            raise ValueError('Actual noisy-image/replica alignment required')
        slots.append({key:item[key] for key in ('source_id','label','split','index','noise_level','repeat','expected_slot')})
    s=batch['setting']
    return fingerprint(dict(circuit=ExtendedCircuit.from_dict(s['circuit']).to_dict(),phase=batch['phase'],
        evidence_case=s['evidence_case'],mapping_sha256=s['mapping_sha256'],
        gain=s['gain'],contrast=s['contrast'],window_ms=s['window_ms'],slots=slots))


def preserved(jobs_path,state_path,proof_path):
    jobs_path,state_path,proof_path=map(lambda p:Path(p).resolve(),(jobs_path,state_path,proof_path))
    manifest,state,proof=map(read,(jobs_path,state_path,proof_path))
    if (len(manifest['jobs'])!=1 or proof.get('schema')!='robust_wang_verified_bank_v1'
            or proof['status']!='verified' or proof['jobs_manifest_sha256']!=sha(jobs_path) or len(proof['jobs'])!=1):
        raise ValueError('One independently verified native job required')
    job=manifest['jobs'][0];entry=proof['jobs'][0];saved=state['jobs'][job['job']]
    if entry['ref']!=job['kernel_slug'] or entry['status']!='verified' or saved['version_number']!=1:
        raise ValueError('Exact submitted native identity changed')
    inv=Inventory(state_path.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state_path.parent)
    if not inv.value['backup_complete'] or sha(inv.path)!=entry['inventory_sha256']:
        raise ValueError('All native source artifacts must remain preserved')
    if sha(job['bundle_path'])!=job['bundle_sha256']:raise ValueError('Submitted full native source changed')
    return job,inv,dict(jobs=str(jobs_path),jobs_sha256=sha(jobs_path),state=str(state_path),
        proof=str(proof_path),proof_sha256=sha(proof_path),inventory_sha256=sha(inv.path),ref=job['kernel_slug'],version=1)


def audit(left_paths,right_paths,output,include_images=False):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Keep each measured repeatability audit immutable')
    left,li,lb=preserved(*left_paths);right,ri,rb=preserved(*right_paths)
    if (left['tasks']!=right['tasks'] or left['bundle_sha256']!=right['bundle_sha256']
            or left.get('native_seed',1729)!=right.get('native_seed',1729)):
        raise ValueError('Same task, actual full-source bundle and native seed required')
    def controls(job):
        result={}
        for b in job['native_plan']['batches']:
            if b['phase'] in ('background_control','rotating_control'):key=control_key(b)
            elif include_images and b['phase']=='intrinsic_r3_search':key=image_key(b)
            else:continue
            if key in result:raise ValueError('Control batch repeated within a submitted source job')
            result[key]=b
        return result
    left_controls,right_controls=controls(left),controls(right);keys=sorted(left_controls.keys()&right_controls.keys())
    if not keys:raise ValueError('No identical actual circuit/control schedules to compare')
    comparisons=[]
    for key in keys:
        a,b=left_controls[key],right_controls[key]
        ap=f"human_outputs/batches/batch_{a['index']:04d}/";bp=f"human_outputs/batches/batch_{b['index']:04d}/"
        am,bm=li.json(ap+'batch.json'),ri.json(bp+'batch.json')
        if am['native_seed']!=bm['native_seed'] or am['input_window_ms']!=bm['input_window_ms']:
            raise ValueError('Actual native seed or evidence window differs')
        af=li.bound(ap+'activity.npz',am['artifacts']['activity.npz']);bf=ri.bound(bp+'activity.npz',bm['artifacts']['activity.npz'])
        with np.load(af,allow_pickle=False) as aa,np.load(bf,allow_pickle=False) as bb:
            raw_comparison=array_comparison(aa,bb)
            comparison=array_comparison(canonical_events(aa),canonical_events(bb))
        comparisons.append(dict(batch_signature=key,circuit=a['setting']['circuit'],phase=a['phase'],
            actual_paths=sum(i is not None for i in a['items']),
            left_batch=a['index'],right_batch=b['index'],left_activity_sha256=sha(af),right_activity_sha256=sha(bf),
            raw_buffer_comparison=raw_comparison,**comparison))
    exact=all(c['exact'] for c in comparisons)
    result=dict(schema='native_control_repeatability_v2',status='exact_spike_event_reproduction' if exact else 'native_events_differ',
        task=left['tasks'][0],left=lb,right=rb,shared_source_bundle_sha256=left['bundle_sha256'],
        comparisons=comparisons,control_batches=sum(c['phase']!='intrinsic_r3_search' for c in comparisons),
        image_batches=sum(c['phase']=='intrinsic_r3_search' for c in comparisons),
        compared_actual_paths=sum(c['actual_paths'] for c in comparisons),
        compared_image_paths=sum(c['actual_paths'] for c in comparisons if c['phase']=='intrinsic_r3_search'),
        scope='matching_actual_R3_images_and_controls' if include_images else 'matching_controls_only',
        new_neural_trials=0,results_reused_for_new_human_fit=False,
        raster_tuple_order='Canonical sort by trial,time,neuron,pool; spike tuple columns remain aligned. Original array order and hashes retained separately. No temporal rounding/tolerance or pooling of distinct spikes.',
        interpretation='Exact replay evidence is specific to the matched saved batches/source/seed/slots; it is not a human-fit score or proof of unmeasured circuits/inputs.')
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for side in ('left','right'):
        for key in ('jobs','state','proof'):p.add_argument('--'+side+'-'+key,type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--include-images',action='store_true');a=p.parse_args()
    r=audit((a.left_jobs,a.left_state,a.left_proof),(a.right_jobs,a.right_state,a.right_proof),a.output,a.include_images)
    print(json.dumps(dict(task=r['task'],status=r['status'],control_batches=r['control_batches'],image_paths=r['compared_image_paths'],actual_paths=r['compared_actual_paths'])))
