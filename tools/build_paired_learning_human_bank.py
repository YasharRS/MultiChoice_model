"""Append SG/class-modulated-STDP native paths to the reviewed1336 bank.

This is an adaptive K3/R1 development screen, not a new independent test.
The original24 physical models and1336 policies remain bit-for-bit unchanged.
Only the six newly simulated full-Wang settings receive new derived policies.
No simulation, behavioral fitting or new human observations enter derivation.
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
from bridge.paired_learning_capsule import PairedLearningEvidenceCapsule
from tools.build_frozen_case_human_bank import checked_source,FIELDS
from tools.build_control_image_human_bank import policy_specs,runtime_setting,batch_values,check_canonical
from tools.control_image_human_bank_data import validate_header as validate_parent
from tools.build_gap_integral_human_bank import compare_arrays,lossless_cast
from tools.build_coupling_readout_bank import assert_matched,stimulus_key
from tools.build_paired_learning_wang import candidates
from tools.collect_paired_learning_wang import controlled_coupling_scope,reconstruct_plan

SCHEMA='paired_learning_extended_human_bank_v1'
CASES=('sg','class_stdp')
BASE_COUNT=1336
NEW_COUNT=342
TOTAL_COUNT=1678
BASE_MODELS=24
NEW_MODELS=6


def checked_parent(path,review_path):
    """Reuse the bound, already independently raw-replayed historical bank."""
    path,review_path=Path(path).resolve(),Path(review_path).resolve()
    base=read(path);validate_parent(base);review=read(review_path)
    if (base['task']!='3class' or len(base['models'])!=BASE_MODELS or len(base['views'])!=BASE_COUNT
            or review.get('schema')!='verified_nested_control_qualified_intrinsic_human_review_v1'
            or review.get('status')!='verified' or review.get('task')!=base['task']
            or review['proof']['bank_sha256']!=sha(path)
            or review['proof']['code_sha256']!=sha(ROOT/'tools/review_control_image_humans.py')):
        raise ValueError('Unchanged independently reviewed K3/1336-policy parent required')
    raw=review['proof']['raw_readout_bank_replay'];rebuilt=read(raw['manifest'])
    if (sha(raw['manifest'])!=raw['manifest_sha256'] or raw['policy_views_replayed']!=BASE_COUNT
            or raw['physical_models_replayed']!=BASE_MODELS or raw['physical_rows_exact'] is not True
            or raw['new_simulations_during_review']!=0 or raw['new_optimized_calibrations']!=0
            or raw['max_absolute_errors']!={f:0. for f in FIELDS}
            or rebuilt['models']!=base['models'] or rebuilt['views']!=base['views']
            or sha(rebuilt['outcomes'])!=rebuilt['outcomes_sha256']
            or sha(rebuilt['physical_rows'])!=rebuilt['physical_rows_sha256']
            or read(rebuilt['physical_rows'])!=read(base['physical_rows'])
            or compare_arrays(base['outcomes'],rebuilt['outcomes'])!={f:0. for f in FIELDS}):
        raise ValueError('Historical1336 raw-replay evidence changed')
    return base,dict(review=str(review_path),review_sha256=sha(review_path),
        reviewed_bank_sha256=sha(path),raw_replay_manifest=raw['manifest'],
        raw_replay_manifest_sha256=raw['manifest_sha256'],preserved_policy_views=BASE_COUNT,
        preserved_physical_models=BASE_MODELS,original_values_exact=True,
        old_native_simulations_or_calibrations_rerun=0)


def checked_new_source(path,task,base):
    proof=read(path)
    if (task!='3class' or proof.get('schema')!='paired_learning_SNN_wang_verified_bank_v1'
            or proof.get('status')!='verified' or len(proof.get('jobs',[]))!=1
            or proof.get('collector_sha256')!=sha(ROOT/'tools/collect_paired_learning_wang.py')
            or proof.get('parallel_verifier_sha256')!=sha(ROOT/'tools/verify_paired_parallel_native.py')):
        raise ValueError('Complete independently verified paired-learning native source required')
    job,entry,inv,binding=checked_source(path,task);controlled_coupling_scope(job)
    case=job['snn_case'];parallel=entry['parallel_native_verification'];coverage=parallel['coverage']
    if (case not in CASES or job['native_plan']['candidates']!=candidates()
            or job.get('native_seed')!=1729 or job['cohort_sha256']!=base['cohort_sha256']
            or entry['native_trials']!=570 or entry['verified_batches']!=36
            or parallel.get('status')!='verified' or parallel.get('schema')!='two_gpu_paired_learning_R1_v1'
            or parallel['extra_replays_not_used_as_data'] is not True
            or coverage['canonical_trials']!=570 or coverage['canonical_batches']!=36
            or coverage['extra_replay_paths_used_as_observations']!=0
            or len(set(coverage['physical_devices']))!=2
            or set(parallel['physical_device_CPU_CUDA'])!={'0','1'}
            or set(parallel['actual_input_replay'])!={'0','1'}
            or parallel['measured_replay_overlap_seconds']<=0
            or entry['snn_case_identity']!=job['snn_case_identity']
            or job['snn_case_identity']['learning_arm']!=('stdp' if case=='class_stdp' else 'sg')):
        raise ValueError('Actual paired SNN identity/device/slot/replay/coverage differs')
    origin=Path(job['evidence_origin_manifest'])
    if sha(origin)!=job['evidence_origin_manifest_sha256']:
        raise ValueError('Paired spike-evidence capsule changed')
    capsule=PairedLearningEvidenceCapsule(origin.parent,sha(origin),task,job['expected_checkpoint_sha256'][task])
    if (capsule.manifest['identity']!=job['snn_case_identity']
            or reconstruct_plan(job,capsule)!=job['native_plan']):
        raise ValueError('Actual paired source/noise/input/slot plan did not reconstruct')
    sensory=entry['sensory_reconstruction']
    if (sensory['case']!=case or sensory['identity']!=job['snn_case_identity']
            or sensory['regenerated_from_verified_spike_caches'] is not True
            or {s:v['images'] for s,v in sensory['splits'].items()}!={'test_clean':108,'test_noisy':540}):
        raise ValueError('Frozen spike-derived sensory reconstruction missing')
    return job,entry,inv,binding


def append_arrays(base_arrays,added,models,nrows):
    result={}
    for field in FIELDS:
        old=base_arrays[field]
        result[field]=np.concatenate([old,*[lossless_cast(field,added[c][field],old.dtype) for c in models]],axis=0)
        if (result[field].shape!=(TOTAL_COUNT,nrows) or result[field].dtype!=old.dtype
                or result[field][:BASE_COUNT].tobytes()!=old.tobytes()):
            raise ValueError('Historical1336 prefix changed or paired coverage incomplete')
    return result


def derive(base_bank,base_review,native_proofs,output,seconds=900):
    base_bank,output=Path(base_bank).resolve(),Path(output).resolve();started=time.monotonic()
    if output.exists():raise FileExistsError('Preserve every paired-learning derivation')
    if len(native_proofs)!=2 or not 0<seconds<=900:
        raise ValueError('Two completed paired-learning sources and bounded derivation required')
    base,parent=checked_parent(base_bank,base_review);task=base['task'];sources={}
    for path in native_proofs:
        source=checked_new_source(path,task,base);case=source[0]['snn_case']
        if case in sources:raise ValueError('Duplicate paired-learning source')
        sources[case]=source
    if set(sources)!=set(CASES):raise ValueError('Both actual SG and class-modulated STDP required')
    output.mkdir(parents=True);physical=read(base['physical_rows']);components=dict(base['components'])
    views=list(base['views']);added={};new_models=[]
    for case in CASES:
        job,entry,inv,binding=sources[case]
        canonical=[r for r in read_endpoints(entry['endpoint_path']) if r['threshold_hz']==25.]
        lookup={(r['batch'],r['slot']):r for r in canonical}
        if len(canonical)!=570 or len(lookup)!=570:raise ValueError('Missing/duplicated paired native paths')
        for candidate in job['native_plan']['candidates']:
            setting=runtime_setting(job,candidate);component=case+'__'+setting['id']
            if component in components:raise ValueError('A paired candidate overwrites historical data')
            specs=policy_specs(task,component,case,setting);rows=[];data=[]
            for batch in job['native_plan']['batches']:
                if batch['setting']!=setting:continue
                if time.monotonic()-started>=seconds:
                    raise TimeoutError('Paired derivation time limit; partial files retained')
                prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
                if any(meta[f]!=batch[f] for f in ('index','items','setting','phase')):
                    raise ValueError('Published paired batch identity changed')
                with np.load(inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz']),allow_pickle=False) as a:
                    actual,values,stored=batch_values(a['pool_counts'],a['time_ms'],task,component,case,setting)
                if actual!=specs:raise ValueError('A paired readout changed within one physical model')
                for slot,item in enumerate(batch['items']):
                    if item is None:continue
                    row=check_canonical(lookup[batch['index'],slot],item,batch,stored,slot,job['kernel_slug'],task)
                    rows.append(row);data.append({f:values[f][:,slot].copy() for f in FIELDS})
            order=sorted(range(len(rows)),key=lambda i:stimulus_key(rows[i]))
            if len(rows)!=190:raise ValueError('Each paired model requires150 noisy and40 control paths')
            physical[component]=[rows[i] for i in order]
            added[component]={f:np.stack([data[i][f] for i in order],axis=1) for f in FIELDS}
            components[component]=dict(binding,setting=setting,registered_candidate=candidate,
                snn_case=case,snn_case_identity=job['snn_case_identity'],views=57)
            new_models.append(component);views.extend(specs)
            progress=dict(status='running',task=task,phase='derive_paired_learning_views',models_done=len(new_models),
                models_total=NEW_MODELS,new_simulations_during_derivation=0,
                remaining_seconds=max(0,seconds-(time.monotonic()-started)))
            write(output/'progress.json',progress);print('PAIRED_LEARNING_VIEWS '+json.dumps(progress),flush=True)
    assert_matched(physical)
    if len(new_models)!=NEW_MODELS or len(physical)!=30 or len(views)!=TOTAL_COUNT:
        raise ValueError('Complete30model/1678policy family required')
    with np.load(base['outcomes'],allow_pickle=False) as a:
        combined=append_arrays(a,added,new_models,base['rows_per_model'])
    arrays=output/'views.npz';np.savez_compressed(arrays,**combined)
    rows_path=output/'physical_rows.json';write(rows_path,physical)
    result=dict(schema=SCHEMA,status='derived',task=task,base_bank=str(base_bank),base_bank_sha256=sha(base_bank),
        base_review=parent['review'],base_review_sha256=parent['review_sha256'],parent_review=parent,
        base_view_count=BASE_COUNT,added_view_count=NEW_COUNT,added_views_per_model=57,
        models=base['models']+new_models,new_models=new_models,components=components,views=views,
        rows_per_model=base['rows_per_model'],physical_rows=str(rows_path),physical_rows_sha256=sha(rows_path),
        outcomes=str(arrays),outcomes_sha256=sha(arrays),cohort_sha256=base['cohort_sha256'],
        code_sha256=sha(__file__),base_loader_sha256=sha(ROOT/'tools/control_image_human_bank_data.py'),
        readout_code_sha256=base['readout_code_sha256'],hypothesis=base['hypothesis'],hypothesis_sha256=base['hypothesis_sha256'],
        native_readout_sha256=sha(ROOT/'decision/readout.py'),collector_sha256=sha(ROOT/'tools/collect_paired_learning_wang.py'),
        parallel_verifier_sha256=sha(ROOT/'tools/verify_paired_parallel_native.py'),
        parent_reviewer_sha256=sha(ROOT/'tools/review_control_image_humans.py'),
        new_neural_trials=0,new_simulations_during_derivation=0,additional_verified_native_paths=1140,
        neural_repeats_per_image=1,views_are_not_neural_repetitions=True,human_outcomes_used=False,
        human_fit_accepted=False,goal_complete=False,wall_seconds=time.monotonic()-started)
    write(output/'manifest.json',result)
    write(output/'progress.json',dict(status='derived',task=task,phase='paired_learning_views_complete'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base-bank','base-review','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--native-proofs',type=Path,nargs=2,required=True)
    p.add_argument('--seconds',type=float,default=900);a=p.parse_args()
    r=derive(a.base_bank,a.base_review,a.native_proofs,a.output,a.seconds)
    print(json.dumps(dict(task=r['task'],views=len(r['views']),additional_verified_native_paths=r['additional_verified_native_paths'])))
