"""Append actual control-qualified intrinsic Wang paths to the frozen880 bank.

No human observations, new simulation or fitting enter this derivation. The
historical880 policies are numerically replayed and preserved bit-for-bit.
Each new physical setting has its own recorded paths and all57 old/area rules.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.gated_sustained_readout import evaluate_gated
from behavioral.research.gap_integral_readout import configurations as area_configs,evaluate_integral
from behavioral.research.dominance_readout import population_order
from behavioral.research.locked_readout import apply_policy
from decision.readout import causal_rates,threshold_readout
from tools.build_frozen_case_human_bank import checked_source,policies,FIELDS
from tools.build_gap_integral_human_bank import derive as derive_base,compare_arrays,lossless_cast
from tools.build_coupling_readout_bank import assert_matched,stimulus_key
from tools.collect_case_control_images import scope,parent_lineage,reconstruct_plan,KERNEL_SHA256
from tools.collect_case_intrinsic_controls import budget_scope

SCHEMA='control_qualified_intrinsic_image_human_bank_v1'
BASE_COUNT=880
NEW_COUNT=456
TOTAL_COUNT=1336


def policy_specs(task,component,case,setting):
    configs=policies(task,True)+area_configs()
    if len(configs)!=57 or len({c['id'] for c in configs})!=57:
        raise ValueError('All57 distinct previously registered rules required')
    return [dict(c,id=component+'__'+c['id'],readout_id=c['id'],physical_candidate=component,
                 snn_case=case,setting=setting) for c in configs]


def runtime_setting(job,candidate):
    """Separate proposal annotations from the executed mapping-bound settings."""
    batches=[b for b in job['native_plan']['batches'] if b['setting']['id']==candidate['id']]
    if len(batches)!=12 or any(b['setting']!=batches[0]['setting'] for b in batches):
        raise ValueError('Exactly12 consistent native batches per physical setting required')
    setting=batches[0]['setting'];physical=('id','evidence_case','gain','contrast','window_ms','circuit')
    if set(setting)!=set(physical)|{'mapping_sha256'} or any(setting[k]!=candidate[k] for k in physical):
        raise ValueError('Executed physical parameters differ from the registered coordinate/gain')
    origin=Path(job['evidence_origin_manifest'])
    if (sha(origin)!=job['evidence_origin_manifest_sha256']
            or setting['mapping_sha256']!=read(origin)['cases']['causal-kernel']['mapping_sha256']):
        raise ValueError('Executed native setting substituted a different frozen connector')
    return setting


def checked_new_source(path,task,base):
    proof=read(path)
    if (proof.get('schema')!='case_control_feasible_images_verified_bank_v1'
            or proof.get('status')!='verified' or len(proof.get('jobs',[]))!=1
            or proof.get('collector_sha256')!=sha(ROOT/'tools/collect_case_control_images.py')
            or proof.get('verification_kernel_sha256')!=KERNEL_SHA256):
        raise ValueError('Complete independently verified control-qualified image source required')
    job,entry,inv,binding=checked_source(path,task)
    scope(job);budget_scope(job);lineage=parent_lineage(job)
    if (job['snn_case'] not in ('original','trained') or len(job['native_plan']['candidates'])!=4
            or entry.get('control_qualified_image_coverage')!=job['native_plan']['coverage']
            or entry.get('native_parent_lineage')!=lineage
            or entry['native_trials']!=4*(50*int(task[0])+40)
            or job['native_plan']['seed']!=1729 or job['cohort_sha256']!=base['cohort_sha256']):
        raise ValueError('New physical scope, native coverage, seed or cohort changed')
    parent=base['components'][job['snn_case']+'__case-baseline']
    if (job['snn_case_identity']!=parent['snn_case_identity']
            or job['native_parent_ref']!=parent['ref']
            or job['native_parent_proof_sha256']!=parent['proof_sha256']):
        raise ValueError('The new case replaced its frozen SNN/mapping parent')
    # Independently reconstruct the declared image/slot/control plan as well.
    from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
    origin=Path(job['evidence_origin_manifest'])
    if sha(origin)!=job['evidence_origin_manifest_sha256']:
        raise ValueError('Frozen case evidence source changed')
    capsule=FrozenCaseEvidenceCapsule(origin.parent,sha(origin),task,job['expected_checkpoint_sha256'][task])
    if reconstruct_plan(job,capsule)!=job['native_plan']:
        raise ValueError('New image/slot/input plan did not reconstruct')
    return job,entry,inv,binding


def replay_base(base_path,output,seconds):
    base=read(base_path)
    if (base.get('schema')!='gap_integral_extended_human_bank_v1' or base.get('status')!='derived'
            or len(base['views'])!=880 or len(base['models'])!=16
            or sha(base['outcomes'])!=base['outcomes_sha256']
            or sha(base['physical_rows'])!=base['physical_rows_sha256']):
        raise ValueError('Unchanged complete880-view parent required')
    folder=Path(output).with_name(Path(output).name+'_base_replay')
    if folder.exists():raise FileExistsError('Preserve existing original880 replay')
    rebuilt=derive_base(base['base_bank'],base['hypothesis'],folder,seconds=seconds)
    fields=('schema','status','task','models','views','components','rows_per_model','cohort_sha256',
            'base_bank_sha256','hypothesis_sha256','code_sha256','readout_code_sha256')
    if any(base[f]!=rebuilt[f] for f in fields) or read(base['physical_rows'])!=read(rebuilt['physical_rows']):
        raise ValueError('Original880 source/model/row metadata changed')
    errors=compare_arrays(base['outcomes'],rebuilt['outcomes'])
    return base,dict(manifest=str((folder/'manifest.json').resolve()),manifest_sha256=sha(folder/'manifest.json'),
        original_models_replayed=16,original_views_replayed=880,max_absolute_errors=errors,
        physical_rows_exact=True,new_simulations_during_replay=0)


def batch_values(counts,clock,task,component,case,setting):
    k=int(task[0])
    if (counts.shape!=(20,k,30000) or counts.dtype.kind not in 'iu' or np.any(counts>240)
            or not np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8)):
        raise ValueError('Full native count/clock shape changed')
    specs=policy_specs(task,component,case,setting);rates=causal_rates(counts);order=population_order(rates)
    legacy=apply_policy(rates,clock,specs[0],window_ms=setting['window_ms'])
    gated=evaluate_gated(order,clock,specs[1:33],window_ms=setting['window_ms'])
    area=evaluate_integral(order,clock,specs[33:],stimulus_on_ms=50.)
    values={f:np.concatenate([np.asarray(legacy[f])[None],gated[f],area[f]],axis=0) for f in FIELDS}
    if any(a.shape!=(57,20) for a in values.values()):raise ValueError('57rules/20slots required')
    canonical=threshold_readout(rates,clock,threshold_hz=25.,stimulus_on_ms=50.)
    return specs,values,canonical


def check_canonical(row,item,batch,stored,slot,ref,task):
    if (row['task']!=task or row['setting']!=batch['setting'] or row['phase']!=batch['phase']
            or row['batch']!=batch['index'] or row['slot']!=slot
            or any(row.get(k)!=v for k,v in item.items())):
        raise ValueError('Canonical native source/image/noise/label/slot differs')
    for field in ('choice','tie','timeout'):
        if row[field]!=stored[field][slot]:raise ValueError('Canonical endpoint differs from native counts')
    for field,source,scale in [('L_s','neural_latency_ms',1000),('gap_hz','confidence_rate_gap_hz',1)]:
        actual=stored[source][slot]/scale
        if ((row[field] is None)!=bool(not np.isfinite(actual))
                or row[field] is not None and not np.isclose(row[field],actual,rtol=1e-10,atol=1e-12)):
            raise ValueError('Canonical neural time/gap differs from native counts')
    return dict(row,physical_native_path=dict(ref=ref,version=1,batch=batch['index'],slot=slot,seed=1729))


def append_arrays(base_arrays,added,models,nrows):
    result={}
    for field in FIELDS:
        old=base_arrays[field]
        result[field]=np.concatenate([old,*[lossless_cast(field,added[c][field],old.dtype) for c in models]],axis=0)
        if (result[field].shape!=(TOTAL_COUNT,nrows) or result[field].dtype!=old.dtype
                or result[field][:BASE_COUNT].tobytes()!=old.tobytes()):
            raise ValueError('Original880 array prefix changed or new coverage incomplete')
    return result


def derive(base_bank,native_proofs,output,seconds=900):
    base_bank,output=Path(base_bank).resolve(),Path(output).resolve();started=time.monotonic()
    if output.exists():raise FileExistsError('Preserve every intrinsic-image derivation')
    if len(native_proofs)!=2 or not 0<seconds<=900:raise ValueError('Two actual cases and bounded derivation required')
    base,replay=replay_base(base_bank,output,seconds);task=base['task'];k=int(task[0])
    sources={}
    for path in native_proofs:
        source=checked_new_source(path,task,base);case=source[0]['snn_case']
        if case in sources:raise ValueError('Duplicate SNN case proof')
        sources[case]=source
    if set(sources)!={'original','trained'}:raise ValueError('Both original and trained SNN cases required')
    output.mkdir(parents=True);physical=read(base['physical_rows']);components=dict(base['components']);views=list(base['views']);added={};new_models=[]
    for case in ('original','trained'):
        job,entry,inv,binding=sources[case];canonical=[r for r in read_endpoints(entry['endpoint_path']) if r['threshold_hz']==25.]
        lookup={(r['batch'],r['slot']):r for r in canonical}
        if len(lookup)!=len(canonical) or len(canonical)!=4*(50*k+40):raise ValueError('Missing/duplicated canonical paths')
        for candidate in job['native_plan']['candidates']:
            setting=runtime_setting(job,candidate)
            component=case+'__'+setting['id'];rows=[];data=[];specs=policy_specs(task,component,case,setting)
            if component in components:raise ValueError('A new physical candidate overwrites an old one')
            for batch in job['native_plan']['batches']:
                if batch['setting']!=setting:continue
                if time.monotonic()-started>=seconds:raise TimeoutError('Intrinsic-image derivation budget; partial files preserved')
                prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
                if any(meta[f]!=batch[f] for f in ('index','items','setting','phase')):raise ValueError('Published batch changed')
                with np.load(inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz']),allow_pickle=False) as a:
                    actual,values,stored=batch_values(a['pool_counts'],a['time_ms'],task,component,case,setting)
                if actual!=specs:raise ValueError('A readout policy changed within one physical setting')
                for slot,item in enumerate(batch['items']):
                    if item is None:continue
                    row=check_canonical(lookup[batch['index'],slot],item,batch,stored,slot,job['kernel_slug'],task)
                    rows.append(row);data.append({f:values[f][:,slot].copy() for f in FIELDS})
            order=sorted(range(len(rows)),key=lambda i:stimulus_key(rows[i]));physical[component]=[rows[i] for i in order]
            if len(rows)!=50*k+40:raise ValueError('Each new physical candidate requires all noisy/control paths')
            added[component]={f:np.stack([data[i][f] for i in order],axis=1) for f in FIELDS}
            components[component]=dict(binding,setting=setting,registered_candidate=candidate,
                snn_case=case,snn_case_identity=job['snn_case_identity'],views=57)
            new_models.append(component);views.extend(specs)
            progress=dict(status='running',task=task,phase='derive_intrinsic_image_views',models_done=len(new_models),models_total=8,
                new_simulations_during_derivation=0,remaining_seconds=max(0,seconds-(time.monotonic()-started)))
            write(output/'progress.json',progress);print('CONTROL_IMAGE_VIEWS '+json.dumps(progress),flush=True)
    assert_matched(physical)
    if len(new_models)!=8 or len(physical)!=24 or len(views)!=TOTAL_COUNT:raise ValueError('All24models/1336views required')
    with np.load(base['outcomes'],allow_pickle=False) as a:combined=append_arrays(a,added,new_models,base['rows_per_model'])
    arrays=output/'views.npz';np.savez_compressed(arrays,**combined);rows_path=output/'physical_rows.json';write(rows_path,physical)
    result=dict(schema=SCHEMA,status='derived',task=task,base_bank=str(base_bank),base_bank_sha256=sha(base_bank),
        base_view_count=880,added_view_count=456,added_views_per_model=57,base_replay=replay,
        models=base['models']+new_models,new_models=new_models,components=components,views=views,
        rows_per_model=base['rows_per_model'],physical_rows=str(rows_path),physical_rows_sha256=sha(rows_path),
        outcomes=str(arrays),outcomes_sha256=sha(arrays),cohort_sha256=base['cohort_sha256'],
        code_sha256=sha(__file__),base_loader_sha256=sha(ROOT/'tools/gap_integral_human_bank_data.py'),
        readout_code_sha256=base['readout_code_sha256'],hypothesis=base['hypothesis'],hypothesis_sha256=base['hypothesis_sha256'],
        native_readout_sha256=sha(ROOT/'decision/readout.py'),collector_sha256=sha(ROOT/'tools/collect_case_control_images.py'),
        new_neural_trials=0,new_simulations_during_derivation=0,additional_verified_native_paths=8*(50*k+40),
        neural_repeats_per_image=1,views_are_not_neural_repetitions=True,human_outcomes_used=False,
        human_fit_accepted=False,goal_complete=False,wall_seconds=time.monotonic()-started)
    write(output/'manifest.json',result);write(output/'progress.json',dict(status='derived',task=task,phase='intrinsic_image_views_complete'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-bank',type=Path,required=True);p.add_argument('--native-proofs',type=Path,nargs=2,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=900);a=p.parse_args()
    r=derive(a.base_bank,a.native_proofs,a.output,a.seconds)
    print(json.dumps(dict(task=r['task'],views=len(r['views']),additional_verified_native_paths=r['additional_verified_native_paths'])))
