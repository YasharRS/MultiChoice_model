"""Bind frozen features and ownTRAIN actual-native residuals before fitting.

This stage creates only local CPU inputs. No human table, counts or targets
are eligible for a Kaggle bundle. Old full-head fits are never loaded.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from datetime import datetime, timezone
from pathlib import Path
import json, shutil, sys, time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.human_spike_bridge import human_counts, inner_assignment
from behavioral.research.pooled_protocol import read_rows, training_signature
from behavioral.research.wang_bo_observation import own_pilot_rows
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from bridge.cumulative_kernel import CumulativeKernelEvidenceModel
from tools.check_native_precision_metrics import frequencies
from tools.fit_wang_bo_observers import checked_inputs
from tools.kaggle_parallel_vision import write_json

BASE = ROOT.parent/'work/pooled_human_fit_20261103_v29'
REG = ROOT/'research/NATIVE_RESIDUAL_RANK1_CPU_20261103_v29_02.json'


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def bound(value):
    if bind(value['path']) != value:raise ValueError('Immutable registered input changed')
    return read(value['path'])


def check_sources(reg):
    for name, digest in reg['source_sha256'].items():
        if sha(ROOT/name) != digest:raise ValueError('Registered prospective source changed: '+name)


def original_clean_q95(evidence):
    """Original mapping scale uses every positive bin value, not bin means."""
    positive=np.asarray(evidence)[np.asarray(evidence)>0]
    if not len(positive):raise ValueError('Positive clean visual TRAIN evidence required')
    return float(np.quantile(positive,.95))


def reference_replay(restored,cached):
    """Use the original frozen-feature review's arithmetic tolerance."""
    np.testing.assert_allclose(restored,cached,rtol=1e-10,atol=1e-10)
    return dict(byte_exact=bool(np.array_equal(restored,cached)),
        maximum_absolute_error=float(np.max(np.abs(restored-cached))),rtol=1e-10,atol=1e-10,
        cached_reference_bytes_unchanged=True,original_feature_replay_tolerance_unchanged=True)


def register():
    if REG.exists():raise FileExistsError('Preserve the prospective scope')
    goal = read(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json')
    names = ['tools/prepare_native_residual_rank1.py','tools/fit_native_residual_rank1.py',
             'tools/review_native_residual_rank1.py','behavioral/research/native_residual_rank1.py',
             'behavioral/research/human_spike_bridge.py','behavioral/research/pooled_protocol.py',
             'behavioral/research/wang_bo_observation.py','tools/fit_wang_bo_observers.py',
             'tools/check_native_precision_metrics.py','bridge/frozen_case_capsule.py']
    old = ROOT.parent/'work/pooled_human_fit_20261101'
    value = dict(schema='prospective_rank1_native_residual_CPU_probe_v29',
        registered_at=datetime.now(timezone.utc).isoformat(),
        goal=bind(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json'),
        scope=bind(ROOT/'research/NATIVE_RESIDUAL_RANK1_PROPOSAL_20261103_v29.json'),
        protocol=goal['original_protocol'],geometry=bind(ROOT/'research/WANG_BO_OBSERVER_SCORE_20261103_v29.json'),
        frozen_features=bind(old/'human_spike_bridge_inputs_01/manifest.json'),
        frozen_feature_review=bind(old/'human_spike_likelihood_TRAIN_review_01/TRAIN_verification.json'),
        source_sha256={name:sha(ROOT/name) for name in names},
        pre_fit_preparation_repair=bind(BASE/'native_residual_rank1_prepare_failure_01/failure.json'),
        supersedes_unexecuted_fitting_registration=bind(ROOT/'research/NATIVE_RESIDUAL_RANK1_CPU_20261103_v29.json'),
        arithmetic_replay='Existing phi and cached reference differ at float64 arithmetic roundoff. Preserve every input byte/hash; original feature review rtol=atol=1e-10 remains the replay standard. No bit-exact numerical recomputation claim; original cached native input/anchor unchanged.',
        alphas=[.01,.1,1.],inner_folds=3,rank=1,gamma=1.,maximum_pre_norm_relative_update=.25,
        q95_policy='Original visual TRAIN q95, never recomputed for a human-trained head',
        grouping='Five original source contexts/task; own pilot TRAIN only. All noise versions of a source share an inner fold.',
        proxy='Inner source-held MSE of class-centered HUMAN minus ACTUAL reference R3 choice residuals. A CPU proxy, not a simulated Wang improvement.',
        gate='Selected alpha complete/domain-valid in all3inner folds; residual MSE lower than zero correction by >1e-12; final algebra/domain valid. >=3of5sourcecontexts/task before native promotion.',
        validation_use='No outer-held outcomes for learning, selection, scale or model promotion',
        native_parameter_change=False,SNN_training=False,raw_human_uploaded=False,
        observation_or_confidence_fit=False,maximum_processes=2,threads_per_process=1,
        worker_watchdog_seconds=600,per_context_watchdog_seconds=120,
        forecast_local_bytes=32*1024**2,save_reserve_bytes=512*1024**2,
        prior_local_ledger=bind(BASE/'Wang_BO_f1_behavioral_stage_closure_01.json'),
        prior_GPU_ledger=bind(BASE/'account_costs_after_Wang_BO_adaptive_01.json'),
        human_fit_accepted=False,goal_complete=False)
    write_json(REG,value)
    return value


def frozen_task(reg, task):
    manifest = bound(reg['frozen_features'])
    plan = bound(manifest['tasks'][task]['worker_plan'])
    f = plan['features']
    for name in ('phi','clean_phi','prior','fixed_basis_manifest','fixed_visual_mapping','spike_cache_proof'):
        if bind(f[name]['path']) != f[name]:raise ValueError('Frozen feature/model bytes changed: '+name)
    goal = bound(reg['goal']); identity = goal['tasks'][task]
    if (f['case_identity'] != identity['identity'] or f['fixed_basis_manifest'] != identity['capsule_manifest']
            or f['fixed_visual_mapping']['sha256'] != identity['visual_connector']['mapping_sha256']
            or f['baseline_scale95'] != identity['visual_connector']['positive_scale95']):
        raise ValueError('Frozen SNN/threshold/RFF/q95 identity differs')
    phi = np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False)
    clean = np.load(f['clean_phi']['path'],mmap_mode='r',allow_pickle=False)
    prior = np.load(f['prior']['path'],allow_pickle=False)
    cap = FrozenCaseEvidenceCapsule(Path(f['fixed_basis_manifest']['path']).parent,
        f['fixed_basis_manifest']['sha256'],task,identity['identity']['checkpoint_sha256'])
    model = CumulativeKernelEvidenceModel.load(f['fixed_visual_mapping']['path'])
    samples = f['samples']
    if (phi.dtype != np.float64 or phi.shape != (len(samples),30,len(prior))
            or clean.dtype != np.float64 or clean.shape[1:] != phi.shape[1:]
            or prior.shape != (256,int(task[0])) or not np.array_equal(prior,model.weights)
            or any(any(s[name] != cap.samples['test_noisy'][i][name] for name in ('source_id','label','noise_level')) for i,s in enumerate(samples))):
        raise ValueError('Frozen phi/head/sample alignment differs')
    restored = np.maximum(phi @ prior,0.)
    replay=reference_replay(restored,cap.arrays['causal-kernel']['test_noisy'])
    lengths = np.diff(np.rint(np.linspace(50.,1050.,31)/.1)*.1)/1000.
    if not np.array_equal(lengths,np.asarray(f['lengths_s'])):raise ValueError('Evidence clock changed')
    clean_evidence = np.maximum(clean @ prior,0.)
    reproduced_q95 = original_clean_q95(clean_evidence)
    if not np.isclose(reproduced_q95,f['baseline_scale95'],rtol=1e-10,atol=1e-10):
        raise ValueError('Original clean visual TRAIN q95 no longer reproduced')
    return plan,phi,clean,prior,cap,lengths,dict(
        frozen_phi=bind(f['phi']['path']),frozen_visual_prior=bind(f['prior']['path']),
        mapping=bind(f['fixed_visual_mapping']['path']),identity=f['case_identity'],
        current_reference_evidence_replay=replay,clean_visual_TRAIN_q95_reproduced=reproduced_q95,
        unchanged_reference_q95=f['baseline_scale95'],ordered_bins=30)


def prepare(registration, output):
    cpu,tick = time.process_time(),time.monotonic()
    registration,output = Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every prepared input attempt')
    reg = read(registration);check_sources(reg);bound(reg['scope']);bound(reg['frozen_feature_review'])
    if shutil.disk_usage(ROOT.anchor).free < reg['forecast_local_bytes']+reg['save_reserve_bytes']:
        raise OSError('Preparation and save reserve not available')
    geometry = bound(reg['geometry']);protocol = bound(reg['protocol'])
    all_rows = read_rows(protocol['dataset']['trials_path'])
    if sha(protocol['dataset']['trials_path']) != protocol['dataset']['trials_sha256'] or len(all_rows) != 25200:
        raise ValueError('All unchanged original human observations required')
    output.mkdir();tasks={}
    for task in ('3class','4class'):
        folder=output/task;folder.mkdir();k=int(task[0])
        p,ids,samples,arms=checked_inputs(geometry,task)
        if p != protocol:raise ValueError('Original human protocol differs')
        old,phi,clean,prior,cap,lengths,proof=frozen_task(reg,task)
        if any(any(samples[i][n] != old['features']['samples'][i][n] for n in ('source_id','label','noise_level')) for i in range(len(samples))):
            raise ValueError('Original pilot and frozen feature identities differ')
        native_p,_,_=frequencies(arms['reference']['rows'],ids,samples,k,bound(reg['goal'])['tasks'][task]['readout'])
        reference_setting=arms['reference']['candidate']
        if reference_setting != bound(reg['goal'])['tasks'][task]['reference_candidate']:
            raise ValueError('Residual target is not the actual fixed reference Wang')
        np.save(folder/'Z.npy',np.einsum('ntd,t->nd',phi[ids],lengths)/lengths.sum())
        np.save(folder/'reference_R3_probabilities.npy',native_p[ids])
        humans=[r for r in all_rows if r['task']==task]
        if len(humans) != 3600*k or len({r['subject_id'] for r in humans})!=20:raise ValueError('Wrong original cohort')
        source_ids={samples[i]['source_id'] for i in ids};contexts=[]
        for fold in protocol['tasks'][task]['folds']['source']:
            name='source_'+str(fold['fold']);rows,trainproof=own_pilot_rows(humans,fold,'source',source_ids)
            assignment=inner_assignment(rows,'source',k)
            full=human_counts(rows,samples,k)[ids]
            inner_train,inner_valid,partitions=[],[],[]
            for inner in range(3):
                train=[r for r in rows if assignment[r['source_id']]!=inner]
                valid=[r for r in rows if assignment[r['source_id']]==inner]
                inner_train.append(human_counts(train,samples,k)[ids]);inner_valid.append(human_counts(valid,samples,k)[ids])
                partitions.append(dict(fold=inner,train_signature=training_signature(train),validation_signature=training_signature(valid),
                    train_sources=sorted({r['source_id'] for r in train}),validation_sources=sorted({r['source_id'] for r in valid})))
            path=folder/(name+'_TRAIN.npz')
            np.savez_compressed(path,full=full,inner_train=np.asarray(inner_train),inner_valid=np.asarray(inner_valid))
            contexts.append(dict(name=name,TRAIN_proof=trainproof,targets=bind(path),inner_partitions=partitions,inner_source_assignment=assignment))
        tasks[task]=dict(task=task,features=old['features'],feature_proof=proof,
            image_indices=ids,samples=[samples[i] for i in ids],Z=bind(folder/'Z.npy'),
            reference_probabilities=bind(folder/'reference_R3_probabilities.npy'),reference_endpoint=arms['reference']['endpoint'],
            reference_candidate=reference_setting,contexts=contexts,reference_repeats=[0,1,2],
            new_native_paths=0,reporting_maps_fitted=0,human_targets_local_only=True)
        write_json(folder/'input_task.json',tasks[task]);tasks[task]=bind(folder/'input_task.json')
        print('NATIVE_RESIDUAL_INPUT '+json.dumps(dict(task=task,status='frozen_feature_and_ownTRAIN_inputs_prepared',contexts=5)),flush=True)
    result=dict(schema='frozen_rank1_native_residual_inputs_v29',status='prepared',registration=bind(registration),tasks=tasks,
        source_sha256=reg['source_sha256'],actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        outer_held_outcomes_used_for_learning=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--registration',type=Path,default=REG);p.add_argument('--output',type=Path);a=p.parse_args()
    result=register() if a.register else prepare(a.registration,a.output)
    print(json.dumps({k:result[k] for k in ('schema','status','actual_process_seconds') if k in result}))
