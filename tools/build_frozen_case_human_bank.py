"""Derive matched readout views from full, verified SNN/Wang case screens.

The historical linear reference is retained as one fixed physical/readout
baseline. All three new SNN cases have the same five input/circuit settings
and causal readout family. This stage reads no human observations and performs
no neural simulation. Every view remains bound to its actual native paths.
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
from behavioral.research.gated_sustained_readout import configurations,evaluate_gated
from behavioral.research.dominance_readout import population_order
from behavioral.research.locked_readout import apply_policy
from decision.readout import causal_rates,threshold_readout
from tools.build_coupling_readout_bank import assert_matched,stimulus_key
from behavioral.research.frozen_case_protocol import candidates
from tools.collect_kaggle_wang_results import Inventory

FIELDS=('choice','tie','timeout','neural_latency_ms','confidence_rate_gap_hz')


def policies(task,expanded):
    baseline=dict(id='legacy-gate075',rule='legacy_threshold_gate',threshold_hz=20. if task=='3class' else 30.,
                  margin_hz=None,dwell_ms=0.,gate_fraction=.75)
    return [baseline,*configurations()] if expanded else [baseline]


def checked_source(proof_path,task):
    proof_path=Path(proof_path).resolve();proof=read(proof_path)
    if proof['status']!='verified':raise ValueError('Independently verified completed native source required')
    jobs=ROOT/'dist/kaggle_parallel_vision'/proof['run_id']/'jobs_manifest.json'
    if sha(jobs)!=proof['jobs_manifest_sha256']:raise ValueError('Native source manifest changed')
    job=next(j for j in read(jobs)['jobs'] if j['tasks']==[task])
    root=ROOT.parent/'work/kaggle_parallel_vision'/proof['run_id'];state_path=root/'deployment.json';state=read(state_path)
    if sha(state_path)!=proof['deployment_sha256']:raise ValueError('Reviewed deployment changed; finish its monitor before collection')
    entry=next(e for e in proof['jobs'] if e['ref']==job['kernel_slug'])
    if (entry['status']!='verified' or entry.get('errors')!=[] or entry['verified_batches']!=len(job['native_plan']['batches'])
            or entry['source_bundle_sha256']!=job['bundle_sha256'] or sha(entry['endpoint_path'])!=entry['endpoint_sha256']):
        raise ValueError('Incomplete native verification or changed endpoints')
    inv=Inventory(root/'artifact_inventory'/(job['job']+'.json'),job,state['jobs'][job['job']],root)
    if not inv.value['backup_complete'] or sha(inv.path)!=entry['inventory_sha256']:
        raise ValueError('All exact-version native outputs must be backed up and unchanged')
    return job,entry,inv,dict(proof=str(proof_path),proof_sha256=sha(proof_path),
        jobs_manifest=str(jobs),jobs_manifest_sha256=sha(jobs),inventory=str(inv.path),inventory_sha256=sha(inv.path),
        ref=job['kernel_slug'],version=1,endpoint_path=entry['endpoint_path'],endpoint_sha256=entry['endpoint_sha256'])


def verify_historical_reference(task,rows,arrays,binding):
    """Bind the historical baseline to its independently reviewed old bank."""
    root=ROOT.parent/'work/iterative_human_fit/20261031t201300z/kernel_human_comparison'
    bank_path=root/('bank_'+task)/'manifest.json'
    review_path=root/('review_3class_02' if task=='3class' else 'review_4class')/'comparison.json'
    bank,review=read(bank_path),read(review_path)
    if (review['status']!='verified' or review['task']!=task or review['proof']['bank_sha256']!=sha(bank_path)
            or bank['source_proof_sha256']!=binding['proof_sha256'] or bank['human_outcomes_used']
            or sha(bank['physical_rows'])!=bank['physical_rows_sha256'] or sha(bank['outcomes'])!=bank['outcomes_sha256']
            or bank['code_sha256']!=sha(ROOT/bank['producer_tool'])):
        raise ValueError('Independently reviewed historical baseline changed')
    spec=bank['views'][0];baseline=policies(task,False)[0]
    if any(spec[key]!=baseline[key] for key in ('rule','threshold_hz','margin_hz','dwell_ms','gate_fraction')):
        raise ValueError('Historical policy changed')
    canonical=read(bank['physical_rows'])[spec['physical_candidate']]
    old_order=sorted(range(len(canonical)),key=lambda i:stimulus_key(canonical[i]))
    old_rows=[canonical[i] for i in old_order]
    assert_matched({'historical':old_rows,'regenerated':rows})
    if any(a['setting']!=b['setting'] for a,b in zip(old_rows,rows)):
        raise ValueError('Historical physical input/circuit changed')
    with np.load(bank['outcomes'],allow_pickle=False) as a:
        for field in FIELDS:
            if not np.allclose(a[field][0,old_order],arrays[field][0],rtol=1e-10,atol=1e-10,equal_nan=True):
                raise ValueError('Historical baseline outcome differs from reviewed source: '+field)
    return dict(bank=str(bank_path),bank_sha256=sha(bank_path),review=str(review_path),review_sha256=sha(review_path),
                all_original_baseline_outcomes_reproduced=True)


def derive(reference_proof,native_proofs,task,protocol,output,seconds=900):
    output,protocol=Path(output).resolve(),Path(protocol).resolve()
    if output.exists():raise FileExistsError('Preserve every readout derivation')
    registered=read(protocol)
    if registered['schema']!='registered_matched_SNN_case_Wang_screen_v1' or registered['native_settings']!=candidates():
        raise ValueError('Unchanged prior physical-control registration required')
    hypothesis=ROOT.parent/'work/iterative_human_fit/20261031t201300z/kernel_R10/gated_readout_hypothesis.json'
    gate=read(hypothesis)
    if gate['configs']!=configurations() or gate['code_sha256']!=sha(ROOT/'behavioral/research/gated_sustained_readout.py'):
        raise ValueError('Prior causal gate/dwell hypothesis changed')
    if task not in ('3class','4class') or len(native_proofs)!=3:raise ValueError('Three exact SNN cases per task required')
    native={}
    for path in native_proofs:
        job,entry,inv,binding=checked_source(path,task)
        case=job['snn_case']
        if (case in native or not job.get('frozen_case_comparison') or job['native_plan']['candidates']!=candidates()
                or job['native_plan']['sources_per_class']!=10):raise ValueError('Duplicate or changed matched SNN/circuit screen')
        native[case]=(job,entry,inv,binding)
    if set(native)!={'original','physical_initial','trained'}:raise ValueError('Original, threshold-only AND trained required')
    historical=checked_source(reference_proof,task)
    if historical[0].get('kernel_comparison') is not True:raise ValueError('Historical linear/kernel parent required')
    started=time.monotonic();output.mkdir(parents=True);components={};rows_by_model={};arrays_by_model={};views=[]
    source_specs=[('reference',historical,False)]+[(case,native[case],True) for case in ('original','physical_initial','trained')]
    cohorts=set();k=int(task[0])
    for case,(job,entry,inv,binding),expanded in source_specs:
        cohorts.add(job['cohort_sha256']);rows=read_endpoints(entry['endpoint_path'])
        lookup={(r['batch'],r['slot']):r for r in rows if r['threshold_hz']==25.}
        model_rows={};model_values={};model_views={}
        for batch in job['native_plan']['batches']:
            if time.monotonic()-started>=seconds:raise TimeoutError('Readout derivation budget; no native retry')
            setting=batch['setting']
            if not expanded and setting['id']!='coupling-0':continue
            if not expanded and setting['evidence_case']!='reference-global-temporal':raise ValueError('Historical baseline mapping changed')
            component='reference' if not expanded else case+'__'+setting['id']
            specs=policies(task,expanded)
            if component not in model_rows:
                model_rows[component]=[];model_values[component]=[]
                model_views[component]=[dict(p,id=component+'__'+p['id'],readout_id=p['id'],physical_candidate=component,
                    snn_case='historical_reference' if not expanded else case,setting=setting,
                    **({'baseline_component':'reference'} if not expanded else {})) for p in specs]
            path=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(path+'batch.json')
            with np.load(inv.bound(path+'activity.npz',meta['artifacts']['activity.npz']),allow_pickle=False) as a:
                counts=a['pool_counts'];clock=a['time_ms'];rates=causal_rates(counts)
            if counts.shape!=(20,k,30000) or not np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8):
                raise ValueError('Full neuron/replica clock shape changed')
            stored=threshold_readout(rates,clock,threshold_hz=25.,stimulus_on_ms=50.)
            legacy=apply_policy(rates,clock,specs[0],window_ms=setting['window_ms'])
            gated=evaluate_gated(population_order(rates),clock,specs[1:],window_ms=setting['window_ms']) if expanded else {}
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                row=lookup[batch['index'],slot]
                if row['setting']!=setting or row['source_id']!=item['source_id'] or row['label']!=item['label']:
                    raise ValueError('Canonical native/image identity changed')
                for field in ('choice','tie','timeout'):
                    if row[field]!=stored[field][slot]:raise ValueError('Stored canonical decision differs from raw native spikes')
                for field,outcome in [('L_s','neural_latency_ms'),('gap_hz','confidence_rate_gap_hz')]:
                    actual=stored[outcome][slot]/(1000 if field=='L_s' else 1)
                    if (row[field] is None)!=bool(not np.isfinite(actual)) or row[field] is not None and not np.isclose(row[field],actual,rtol=1e-10,atol=1e-12):
                        raise ValueError('Stored canonical time/gap differs from raw native spikes')
                values={field:np.concatenate([np.atleast_1d(legacy[field][slot]),gated[field][:,slot] if expanded else np.empty(0,dtype=np.asarray(legacy[field]).dtype)]) for field in FIELDS}
                row=dict(row,physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=batch['index'],slot=slot,seed=1729))
                model_rows[component].append(row);model_values[component].append(values)
            if batch['index']%5==0:
                p=dict(status='running',task=task,phase='derive_matched_SNN_Wang_views',case=case,batches_done=batch['index']+1,
                       batches_total=len(job['native_plan']['batches']),new_neural_trials=0)
                write(output/'progress.json',p);print('MATCHED_CASE_VIEWS '+json.dumps(p),flush=True)
        for component,rows in model_rows.items():
            order=sorted(range(len(rows)),key=lambda i:stimulus_key(rows[i]));rows_by_model[component]=[rows[i] for i in order]
            arrays_by_model[component]={field:np.stack([model_values[component][i][field] for i in order],axis=1) for field in FIELDS}
            views.extend(model_views[component]);components[component]=dict(binding,setting=model_views[component][0]['setting'],
                snn_case=case,snn_case_identity=job.get('snn_case_identity'),views=len(model_views[component]))
    if len(cohorts)!=1 or len(components)!=16:raise ValueError('Matched cohorts and all16 physical models required')
    assert_matched(rows_by_model);expected=50*k+40
    if any(len(rows)!=expected or sum(r.get('control')=='background' for r in rows)!=20 for rows in rows_by_model.values()):
        raise ValueError('Expected all noisy stimuli plus20 background and20rotating controls per model')
    components['reference']['reviewed_baseline']=verify_historical_reference(task,rows_by_model['reference'],arrays_by_model['reference'],historical[3])
    rows_path=output/'physical_rows.json';write(rows_path,rows_by_model)
    arrays=output/'views.npz';np.savez_compressed(arrays,**{field:np.concatenate([arrays_by_model[name][field] for name in components],axis=0) for field in FIELDS})
    result=dict(schema='matched_frozen_SNN_Wang_human_bank_v1',status='derived',task=task,components=components,models=list(components),views=views,
        rows_per_model=expected,physical_rows=str(rows_path),physical_rows_sha256=sha(rows_path),outcomes=str(arrays),outcomes_sha256=sha(arrays),
        cohort_sha256=next(iter(cohorts)),code_sha256=sha(__file__),protocol=str(protocol),protocol_sha256=sha(protocol),
        gated_hypothesis=str(hypothesis),gated_hypothesis_sha256=sha(hypothesis),
        gated_algorithm_sha256=sha(ROOT/'behavioral/research/gated_sustained_readout.py'),
        legacy_readout_sha256=sha(ROOT/'behavioral/research/locked_readout.py'),native_readout_sha256=sha(ROOT/'decision/readout.py'),
        new_neural_trials=0,neural_repeats_per_image=1,views_are_not_neural_repetitions=True,
        human_outcomes_used=False,human_fit_accepted=False,goal_complete=False,wall_seconds=time.monotonic()-started)
    write(output/'manifest.json',result);write(output/'progress.json',dict(status='derived',task=task,phase='matched_case_bank_complete'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-proof',type=Path,required=True);p.add_argument('--native-proofs',type=Path,nargs=3,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True)
    for name in ('protocol','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=900);a=p.parse_args()
    r=derive(a.reference_proof,a.native_proofs,a.task,a.protocol,a.output,a.seconds)
    print(json.dumps(dict(task=r['task'],models=len(r['models']),views=len(r['views']),new_neural_trials=0)))
