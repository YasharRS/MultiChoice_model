"""Reuse a physically equivalent full R10 reference on a locked internal subset.

Keep original path IDs, seeds and source labels. Evidence arrays, class order,
neural equations and actual readout endpoints must match; names alone do not.
The resulting frozen-observer score is pooled reproduction, not new human CV.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
from collections import Counter,defaultdict
import argparse,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.observation import make_target,make_native
from behavioral.pilot.comparison import neural_summary
from behavioral.research.fast_observation import score
from behavioral.research.selected_report import descriptive
from behavioral.research.native_resampling import NativeResamplingLayout
from behavioral.research.locked_readout import apply_policy,validate_policy
from bridge.evidence_capsule import EvidenceCapsule
from decision.extended import ExtendedCircuit
from decision.readout import causal_rates
from tools.fit_repeated_wang_humans import checked_inputs,METRICS
from tools.fit_coupling_humans import load_bank
from tools.collect_kaggle_wang_results import Inventory

CORE=('decision/config.py','decision/model.py','decision/inputs.py','decision/tunable.py','decision/extended.py','decision/readout.py')


def policy(spec):
    value=dict(rule=spec.get('rule','legacy_threshold_gate'),threshold_hz=float(spec['threshold_hz']),
               gate_fraction=float(spec['gate_fraction']),margin_hz=spec.get('margin_hz'),dwell_ms=float(spec.get('dwell_ms',0.)))
    if value['rule']=='threshold_gate':value['rule']='legacy_threshold_gate'
    validate_policy(value);return value


def same_physical(a,b):
    return (all(a[key]==b[key] for key in ('gain','contrast','window_ms','mapping_sha256'))
            and ExtendedCircuit.from_dict(a['circuit'])==ExtendedCircuit.from_dict(b['circuit']))


def capsule(job,task):
    origin=Path(job['evidence_origin_manifest'])
    if sha(origin)!=job['evidence_origin_manifest_sha256']:raise ValueError('Sensory origin changed')
    return EvidenceCapsule(origin.parent,sha(origin),task,job['expected_checkpoint_sha256'][task])


def source_files(job):
    if sha(job['bundle_path'])!=job['bundle_sha256']:raise ValueError('Native source bundle changed')
    with zipfile.ZipFile(job['bundle_path']) as z:return json.loads(z.read('source_manifest.json'))['files']


def prepare(full_reference,lock_path,human_root,output):
    full_reference,lock_path,human_root,output=map(lambda p:Path(p).resolve(),(full_reference,lock_path,human_root,output))
    if output.exists():raise FileExistsError('Preserve every equivalence/reuse audit')
    lock=read(lock_path);verification=read(lock_path.parent/'lock_verification.json');task=lock['task'];k=int(task[0])
    if verification['status']!='verified_without_refitting' or verification['deployment_lock_sha256']!=sha(lock_path):
        raise ValueError('Verified immutable target lock required')
    full,entry,all_human,all_rows=checked_inputs(human_root,full_reference,task)
    part=lock['calibrations']['reference'];target_setting=part['view']['setting'];actual=entry['locked_candidate']
    target_policy=policy(part['view']);native_policy=policy(entry['decision_readout'])
    if not same_physical(actual,target_setting) or native_policy!=target_policy or entry['allowed_confidence']!=[part['confidence']]:
        raise ValueError('Reference differs physically or in its observation/readout family')
    if ExtendedCircuit.from_dict(actual['circuit'])!=ExtendedCircuit():raise ValueError('Original circuit reference required')
    if not entry['threshold_eligibility'][actual['id']][str(native_policy['threshold_hz'])]:raise ValueError('Reference fails registered controls')
    if sha(lock['source_jobs'])!=lock['source_jobs_sha256']:raise ValueError('Target native source changed')
    parent=next(j for j in read(lock['source_jobs'])['jobs'] if j['tasks']==[task]);target_capsule=capsule(parent,task);parent_files=source_files(parent)
    sources=set(lock['source_ids']);human=[r for r in all_human if r['source_id'] in sources];rows=[r for r in all_rows if r['source_id'] in sources]
    if (fingerprint(human)!=lock['training_rows_sha256'] or sha(human_root/'trials.csv')!=lock['trials_sha256']
            or sha(human_root/'cohort.json')!=lock['cohort_sha256'] or len(human)!=1000*k):raise ValueError('Locked human scope changed')
    if Counter((r['source_id'],r['noise_level']) for r in rows)!=Counter({(r['source_id'],r['noise_level']):10 for r in human}):
        raise ValueError('Exactly ten native paths on each covered image/noise required')
    layout=NativeResamplingLayout(rows,k);proofs=[];replayed=0
    for source in full['inputs']:
        raw=read(source['proof']);jobs_path=ROOT/'dist/kaggle_parallel_vision'/raw['run_id']/'jobs_manifest.json'
        if sha(jobs_path)!=raw['jobs_manifest_sha256']:raise ValueError('Original full reference manifest changed')
        job=next(j for j in read(jobs_path)['jobs'] if j['kernel_slug']==source['ref']);native_capsule=capsule(job,task)
        files=source_files(job)
        if any(files.get(name)!=parent_files.get(name) for name in CORE):raise ValueError('Reference neuron/clock equations differ')
        case,desired=actual['evidence_case'],target_setting['evidence_case']
        if (native_capsule.classes!=target_capsule.classes
                or native_capsule.cases[case]['positive_scale95']!=target_capsule.cases[desired]['positive_scale95']):raise ValueError('Classes or TRAIN rate scale differ')
        for split in ('test_clean','test_noisy'):
            if (native_capsule.samples[split]!=target_capsule.samples[split]
                    or not np.array_equal(native_capsule.arrays[case][split],target_capsule.arrays[desired][split])):raise ValueError('Actual sensory evidence is not exactly equivalent')
        selected=[r for r in rows if r['physical_native_path']['ref']==source['ref']]
        state_path=ROOT.parent/'work/kaggle_parallel_vision'/raw['run_id']/'deployment.json';saved=read(state_path)['jobs'][job['job']]
        inv=Inventory(state_path.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state_path.parent)
        original=next(j for j in raw['jobs'] if j['task']==task)
        if not inv.value['backup_complete'] or sha(inv.path)!=original['inventory_sha256']:raise ValueError('Reference raw artifact inventory changed')
        by_batch=defaultdict(list)
        for row in selected:by_batch[row['batch']].append(row)
        for index,values in sorted(by_batch.items()):
            prefix=f'human_outputs/batches/batch_{index:04d}/';meta=inv.json(prefix+'batch.json');inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
            with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as a:
                result=apply_policy(causal_rates(a['pool_counts']),a['time_ms'],target_policy,window_ms=target_setting['window_ms'])
            for row in values:
                slot=row['slot']
                if any(row[key]!=result[key][slot] for key in ('choice','tie','timeout')):raise ValueError('Actual reference choice does not reproduce with target rule')
                for field,key,factor in [('L_s','neural_latency_ms',.001),('gap_hz','confidence_rate_gap_hz',1.)]:
                    value=float(result[key][slot])*factor
                    if (row[field] is None)!=(not np.isfinite(value)) or row[field] is not None and not np.isclose(row[field],value,atol=1e-12,rtol=1e-10):raise ValueError('Actual reference time/gap differs')
                replayed+=1
        proofs.append(dict(ref=source['ref'],version=1,source_proof=source['proof'],source_proof_sha256=sha(source['proof']),
                           jobs_manifest_sha256=sha(jobs_path),equivalent_source_equations=list(CORE),identical_sensory_arrays=True,paths=len(selected)))
    if replayed!=len(rows):raise ValueError('Not every reused path was independently replayed')
    bank,old_human,old_native,controls,coverage=load_bank(lock['bank'],human_root)
    if old_human!=human:raise ValueError('Reference calibration rows differ')
    v=bank['views'].index(part['view']);target=make_target(human,k);baseline=score(target,make_native(old_native[v],k),part['calibration'])
    if any(abs(baseline[m]-part['calibration']['training'][m])>1e-9 for m in METRICS):raise ValueError('Locked original R1 observer no longer reproduces')
    native=make_native(rows,k);fresh=score(target,native,part['calibration']);details,_=descriptive(human,native,part['calibration'])
    output.mkdir(parents=True);payload=output/'reference_endpoints.jsonl'
    with payload.open('x') as f:
        for row in rows:f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
    write(output/'descriptive.json',details)
    result=dict(schema='physically_equivalent_reference_subset_v1',status='verified_without_refitting',task=task,
        full_reference=str(full_reference),full_reference_sha256=sha(full_reference),deployment_lock=str(lock_path),deployment_lock_sha256=sha(lock_path),
        inputs=proofs,endpoint_path=str(payload),endpoint_sha256=sha(payload),actual_setting=actual,target_reference_setting=target_setting,
        decision_readout=target_policy,observation=part,original_R1_score=baseline,frozen_R10_score=fresh,
        neural_by_noise=neural_summary(rows,k),source_ids=sorted(sources),covered_human_rows=len(human),subjects=20,
        native_paths=len(rows),neural_repeats_per_image=layout.repetitions,native_seed=entry['native_seed'],native_streams=layout.streams,
        actual_readout_paths_independently_replayed=replayed,raw_path_ids_and_metadata_preserved=True,
        future_comparison_must_check_stream_pairing=True,independent_human_validation=False,
        human_scope='Same pooled20 calibration observations on locked internal sources; no held-out predictive claim',
        new_optimized_fits=0,new_neural_paths=0,formal_human_fit_acceptance=False,goal_complete=False,code_sha256=sha(__file__))
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('full-reference','lock','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=prepare(a.full_reference,a.lock,a.human_root,a.output)
    print(json.dumps({k:r[k] for k in ('status','task','native_paths','actual_readout_paths_independently_replayed','frozen_R10_score')}))
