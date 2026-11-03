"""Transport two preregistered amplitudes of existing ownTRAIN directions."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from copy import deepcopy
import argparse,json,shutil,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.native_residual_capsule import NativeResidualEvidenceCapsule
from bridge.native_step_capsule import NativeStepEvidenceCapsule,SCHEMA,LEARNING
from tools.prepare_native_residual_rank1 import bind,bound,check_sources
from tools.kaggle_parallel_vision import write_json

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
PROPOSAL=ROOT/'research/RANK1_NATIVE_STEP_PROPOSAL_20261103_v29.json'


def prepare(output):
    output=Path(output).resolve();cpu,tick=time.process_time(),time.monotonic()
    if output.exists():raise FileExistsError('Retain every immutable step preparation')
    proposal=read(PROPOSAL);negative=bound(proposal['prior_scientific_result'])
    if (proposal['new_candidate_values']!=[.25,.5] or proposal['cached_controls']!=[0.,1.]
            or negative['status']!='scientific_negative_independently_verified'
            or negative['technical_control_qualified_heads']!=10 or negative['choice_guards_passed']!=0):
        raise ValueError('The preregistered negative-result amplitude control is required')
    parent_path=BASE/'native_residual_rank1_transport_01/preparation.json'
    parent=read(parent_path);review=bound(parent['TRAIN_review']);inputs=bound(review['inputs'])
    check_sources(bound(review['registration']))
    if (review['status']!='verified' or review['algebraic_fits_checked']!=100 or review['outer_held_scoring']
            or parent['status']!='prepared_not_uploaded'):
        raise ValueError('Exact independently reviewed existing directions required')
    if shutil.disk_usage(ROOT.anchor).free<512*1024**2+96*1024**2:
        raise OSError('New evidence plus retained-output save reserve unavailable')
    output.mkdir();tasks={}
    for task,spec in parent['tasks'].items():
        source=bound(inputs['tasks'][task]);features=source['features']
        for field in ('phi','prior'):
            if bind(features[field]['path'])!=features[field]:raise ValueError('Frozen numerical input changed')
        phi=np.load(features['phi']['path'],mmap_mode='r',allow_pickle=False)
        prior=np.load(features['prior']['path'],allow_pickle=False);norm=float(np.linalg.norm(prior))
        root=Path(spec['manifest']['path']).parent
        old=NativeResidualEvidenceCapsule(root,spec['manifest']['sha256'],task,features['case_identity']['checkpoint_sha256'])
        if len(old.human_contexts)!=5 or old.base.cases['causal-kernel']['positive_scale95']!=spec['unchanged_reference_q95']:
            raise ValueError('Five original qualified source directions/task required')
        folder=output/task;folder.mkdir();shutil.copytree(old.base.root,folder/'evidence_inputs')
        human=folder/'human_evidence';human.mkdir();manifest=deepcopy(old.manifest)
        manifest.update(schema=SCHEMA,head_learning_method=LEARNING,contexts={},registered_gamma_values=[.25,.5],
            step_proposal_sha256=sha(PROPOSAL),parent_gamma1_manifest_sha256=spec['manifest']['sha256'],
            scope='Two preregistered scalar transports of existing human-ownTRAIN rank1 directions; no new direction/alpha/SNN training or human targets. Native behavioral improvement is unproven.')
        scale=spec['unchanged_reference_q95']
        for oldname,parentcase in old.human_contexts.items():
            direction_path=old.bound(parentcase['direction_path'],parentcase['direction_sha256'])
            d=np.load(direction_path,allow_pickle=False)
            for gamma,gamma_id in ((.25,'g025'),(.5,'g050')):
                name=parentcase['context']+'__native_step_'+gamma_id;dest=human/name;dest.mkdir()
                raw=prior+gamma*scale*d;rawnorm=float(np.linalg.norm(raw))
                if not np.isfinite(rawnorm) or rawnorm<=0 or np.linalg.norm(gamma*scale*d)/norm>.25:
                    raise ValueError('Physical step outside the original registered update domain')
                w=raw*(norm/rawnorm);np.save(dest/'head.npy',w)
                shutil.copyfile(direction_path,dest/'direction.npy')
                evidence=np.maximum(phi@w,0.)
                maximum=float(evidence.max()*40.*spec['reference']['gain']/scale)
                if not np.isfinite(maximum) or not 0<=maximum*.0001<1:
                    raise ValueError('Invalid actual Poisson domain; no clipping')
                samples=features['samples']
                np.savez_compressed(dest/'evidence.npz',evidence=evidence,
                    labels=np.asarray([s['label'] for s in samples]),noise=np.asarray([s['noise_level'] for s in samples]),
                    source_ids=np.asarray([s['source_id'] for s in samples]))
                case=deepcopy(parentcase)
                case.update(gamma=gamma,gamma_id=gamma_id,head_learning_method=LEARNING,
                    qualification_scope='existing_direction_only_not_native_choice_improvement',
                    parent_context=oldname,parent_gamma1_head_sha256=parentcase['mapping_sha256'],
                    parent_direction_sha256=parentcase['direction_sha256'],
                    head_path=name+'/head.npy',mapping_sha256=sha(dest/'head.npy'),
                    direction_path=name+'/direction.npy',direction_sha256=sha(dest/'direction.npy'),
                    evidence_path=name+'/evidence.npz',evidence_sha256=sha(dest/'evidence.npz'),
                    squared_relative_head_step=float(np.sum((w-prior)**2)/np.sum(prior**2)))
                manifest['contexts'][name]=case
        write_json(human/'manifest.json',manifest)
        cap=NativeStepEvidenceCapsule(human,sha(human/'manifest.json'),task,features['case_identity']['checkpoint_sha256'])
        for name,case in cap.human_contexts.items():
            w=np.load(human/case['head_path'],allow_pickle=False)
            np.testing.assert_array_equal(np.maximum(phi@w,0.),cap.arrays[name]['test_noisy'])
        tasks[task]=dict(manifest=bind(human/'manifest.json'),contexts=list(manifest['contexts']),
            reference=spec['reference'],pilot_image_indices=spec['pilot_image_indices'],
            reference_endpoint=spec['reference_endpoint'],unchanged_reference_q95=scale,input_task=inputs['tasks'][task])
    if set(tasks)!={'3class','4class'} or any(len(s['contexts'])!=10 for s in tasks.values()):
        raise ValueError('Twenty distinct amplitude heads required')
    result=dict(schema='prepared_rank1_native_step_capsules_v29',status='prepared_not_uploaded',
        step_proposal=bind(PROPOSAL),parent_transport=bind(parent_path),TRAIN_review=parent['TRAIN_review'],CPU_ledger=review['ledger'],
        tasks=tasks,registered_gamma_values=[.25,.5],cached_gamma_controls_not_repeated=[0.,1.],
        source_sha256={n:sha(ROOT/n) for n in ('tools/prepare_native_step_capsule.py','bridge/native_step_capsule.py','bridge/native_residual_capsule.py')},
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        new_fits=0,raw_human_rows_or_targets_included=False,new_native_paths=0,human_fit_accepted=False,goal_complete=False)
    write_json(output/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=prepare(a.output)
    print(json.dumps(dict(status=r['status'],heads={t:len(s['contexts']) for t,s in r['tasks'].items()},actual_process_seconds=r['actual_process_seconds'])))
