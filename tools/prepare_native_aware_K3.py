"""Prepare two human-blind small coupling directions on protected K3.

No helper prediction, human fit, native simulation, upload or submission.
The two directions need actual full Wang before any behavioral selection.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
from copy import deepcopy
import argparse,json,sys,time,hashlib
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.stats import qmc
from behavioral.pilot.common import read,sha
from behavioral.research.native_aware_coupling import mixing
from bridge.incumbent_wang_capsule import EvidenceCapsule,HEAD_SHA256
from bridge.schedule import construct_schedule
from tools.kaggle_parallel_vision import write_json


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def bound(s):
    if bind(s['path'])!=s:raise ValueError('Frozen protected K3 input changed')
    return read(s['path'])


def prepare(output,registration):
    tick,cpu=time.monotonic(),time.process_time();output,registration=Path(output).resolve(),Path(registration).resolve()
    if output.exists() or registration.exists():raise FileExistsError('Preserve every direction/preparation attempt')
    pilotpath=ROOT/'research/NATIVE_AWARE_CONNECTOR_PILOT_20261103_v29.json';pilot=read(pilotpath)
    parentpath=ROOT/'dist/kaggle_parallel_vision/20261031t201300z-incumbent-wang-20261103t103824z/jobs_manifest.json'
    parent=read(parentpath);job=parent['jobs'][0]
    cap=EvidenceCapsule(Path(job['evidence_origin_manifest']).parent,job['evidence_capsule']['manifest_sha256'],
                         '3class',job['expected_checkpoint_sha256']['3class'])
    context=cap.human_contexts['source_0'];headpath=cap.root/context['head_path'];head=np.load(headpath,allow_pickle=False)
    if sha(headpath)!=HEAD_SHA256 or pilot['task_scope']['3class']['head_sha256']!=HEAD_SHA256:raise ValueError('Protected best head changed')
    fplanpath=ROOT.parent/'work/pooled_human_fit_20261101/human_spike_bridge_inputs_01/3class/worker_plan.json'
    fplan=read(fplanpath);f=fplan['features']
    if bind(f['phi']['path'])!=f['phi'] or f['case_identity']!=cap.manifest['identity']:raise ValueError('Frozen SNN/RFF features changed')
    direction=2*qmc.Sobol(d=6,scramble=True,seed=0).random_base2(0)[0]-1
    direction=.05*direction/np.linalg.norm(direction)
    baseline=job['native_plan']['candidates'][0]
    if baseline['contrast']!=.25 or baseline['gain']!=16.:raise ValueError('Protected input settings changed')
    points=[]
    for name,sign in (('positive',1),('negative',-1)):
        points.append(dict(id='native-aware-K3-source0-'+name,theta=(sign*direction).tolist(),norm=.05,
                           evidence_case='coupling_'+name))
    reg=dict(schema='preregistered_K3_native_coupling_opposed_directions_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        pilot=bind(pilotpath),protected_parent_jobs=bind(parentpath),feature_plan=bind(fplanpath),
        base_human_capsule=dict(path=job['evidence_origin_manifest'],sha256=job['evidence_capsule']['manifest_sha256']),
        base_head=bind(headpath),frozen_phi=f['phi'],context='source_0',task='3class',points=points,
        selection_before_native='None. TwoopposedSobolseed0directions generatedwithout readinganyhumanoutcomes/helperprobabilities.',
        fixed_native_input=baseline,original_pilot_owner=job['incumbent_native_design']['owner'],
        native_image_indices=job['native_plan']['coverage']['image_indices'],native_seed=job['native_seed'],
        physical_slots='Exactly originalparentbaselineR3batchitems, includingpadding/expectedslot/repeat; pairedcachedreferenceR3.',
        intended_native_paths=810,new_actual_native_paths=0,new_human_fits=0,
        human_supervision_used=True,new_supervised_training=False,raw_human_records_included=False,human_response_targets_included=False,
        interpretation='Baseheadwaspreviouslyhuman-TRAINlearned; only6smalloffdiagonalmodifiers nowexplored. SNN/R-STDP andWang stayfixed. No biologicallearningclaimforthisnumericcouplingsearch.',
        acceptance='ActualfullWangpairedR3+controls/CPU-CUDA/oldrawanchor/source/zero/Hz/clock first; originalownTRAIN5choiceguards/J/matchedM1reporterbefore promotion. Bothopposeddirections mustbe preserved; noheldselection orproxyreal-score substitution.',
        source_sha256={n:sha(ROOT/n) for n in ('tools/prepare_native_aware_K3.py','behavioral/research/native_aware_coupling.py',
            'bridge/incumbent_wang_capsule.py','bridge/human_bridge_capsule.py','bridge/schedule.py')},
        goal_complete=False,human_fit_accepted=False)
    write_json(registration,reg);output.mkdir(parents=True)
    phi=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False)
    np.testing.assert_allclose(np.maximum(np.asarray(phi)@head,0.),cap.arrays['source_0']['test_noisy'],rtol=1e-10,atol=1e-10)
    old_batches=[b for b in job['native_plan']['batches'] if b['phase']=='incumbent_paired_Wang_TRAIN_R3_images' and b['setting']['id']==baseline['id']]
    if not old_batches:raise ValueError('Original paired-image plan required')
    ids=reg['native_image_indices'];samples=cap.samples['test_noisy'];proof=[]
    for point in points:
        folder=output/point['evidence_case'];folder.mkdir()
        matrix=mixing(np.array(point['theta']),3);newhead=head@matrix;e=np.maximum(np.asarray(phi)@newhead,0.)
        if not np.isfinite(e).all() or np.linalg.norm(matrix-np.eye(3))>.05+1e-12:raise ValueError('Invalid norm-anchored coupling')
        if np.any(np.zeros((2,30,256))@newhead):raise ValueError('Zero evidence acquired an additive offset')
        np.save(folder/'head.npy',newhead,allow_pickle=False);np.save(folder/'mixing.npy',matrix,allow_pickle=False)
        np.savez_compressed(folder/'evidence.npz',evidence=e,labels=np.array([s['label'] for s in samples]),
                            noise=np.array([s['noise_level'] for s in samples]),source_ids=np.array([s['source_id'] for s in samples]))
        batches=[];seen=set();maximum=0.
        for batch in old_batches:
            evidence=np.zeros((20,30,3));slots=[]
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                if item['index'] not in ids or item['expected_slot']!=slot:raise ValueError('Input/repetition/slot alignment changed')
                key=item['index'],item['repeat'],slot
                if key in seen:raise ValueError('A physical trial was duplicated')
                seen.add(key);slots.append(slot);evidence[slot]=e[item['index']]
            evidence=.25*evidence+.75*evidence.mean(axis=-1,keepdims=True)
            gain=40*16./cap.cases['source_0']['positive_scale95'];schedule=construct_schedule(evidence,gain,offset_ms=1050)
            if np.any(schedule[:500]) or np.any(schedule[10500:]) or schedule.max()*.0001>1:raise ValueError('Invalid extra sensory clock/Hz domain')
            maximum=max(maximum,float(schedule.max()))
            changed=evidence.copy();changed[:,20:]=0.
            future=construct_schedule(changed,gain,offset_ms=1050)
            boundary=int(np.rint(np.linspace(500,10500,31)[20]))
            if not np.array_equal(future[:boundary],schedule[:boundary]):raise ValueError('Future input changes earlier sensory ticks')
            batches.append(dict(parent_batch=batch['index'],valid_slots=slots,
                  input_schedule_sha256=hashlib.sha256(schedule.tobytes()).hexdigest()))
        if {(i,r) for i,r,_ in seen}!={(i,r) for i in ids for r in (0,1,2)} or len(seen)!=405:raise ValueError('Original R3 input programs incomplete')
        proof.append(dict(point=point,payload={n:bind(folder/n) for n in ('head.npy','mixing.npy','evidence.npz')},
            static_clean_visual_TRAIN_q95=cap.cases['source_0']['positive_scale95'],maximum_input_Hz=maximum,
            programs_checked=405,batches=batches,all_inference_images=len(e),new_actual_native_paths=0))
    result=dict(schema='prepared_K3_native_aware_directions_v29',status='prepared_independent_review_pending',registration=bind(registration),points=proof,
        protected_head_changed=False,new_payloads_have_distinct_head_hashes=True,original_q95_retained=True,
        CPU_CUDA_or_neural_outcomes_not_yet_tested=True,independent_native_collector_required=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        new_human_fits=0,new_actual_native_paths=0,human_fit_accepted=False,goal_complete=False)
    write_json(output/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--registration',type=Path,required=True)
    a=p.parse_args();result=prepare(a.output,a.registration);print(json.dumps(dict(status=result['status'],programs_checked=sum(p['programs_checked'] for p in result['points']))))
