"""Package reviewed numerical heads/evidence, never human rows or targets."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import argparse,json,shutil,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read
from bridge.native_residual_capsule import NativeResidualEvidenceCapsule,SCHEMA,LEARNING,ANCHOR
from tools.prepare_native_residual_rank1 import bind,bound,check_sources
from tools.kaggle_parallel_vision import write_json


def prepare(review_path,output):
    cpu,tick=time.process_time(),time.monotonic();review_path,output=Path(review_path).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Never overwrite a transport preparation')
    review=read(review_path);reg=bound(review['registration']);check_sources(reg);inputs=bound(review['inputs']);ledger=bound(review['ledger'])
    if review['status']!='verified' or review['outer_held_scoring'] or review['Wang_simulated']:raise ValueError('Independent TRAIN-only proxy proof required')
    if shutil.disk_usage(ROOT.anchor).free<512*1024**2+64*1024**2:raise OSError('Transport and save reserve insufficient')
    output.mkdir();tasks={}
    for task in ('3class','4class'):
        if not review['tasks'][task]['native_promotion_proxy_gate']:continue
        source=bound(inputs['tasks'][task]);f=source['features'];phi=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False)
        if bind(f['phi']['path'])!=f['phi']:raise ValueError('Frozen phi changed')
        folder=output/task;folder.mkdir();original=Path(f['fixed_basis_manifest']['path'])
        if bind(original)!=f['fixed_basis_manifest']:raise ValueError('Original visual capsule changed')
        shutil.copytree(original.parent,folder/'evidence_inputs');human=folder/'human_evidence';human.mkdir()
        scale=f['baseline_scale95'];m=dict(schema=SCHEMA,task=task,classes=f['classes'],identity=f['case_identity'],
            reference_directory='evidence_inputs',reference_manifest_sha256=f['fixed_basis_manifest']['sha256'],
            scale_anchor=ANCHOR,fixed_visual_positive_scale95=scale,contexts={},
            head_learning_method=LEARNING,independent_TRAIN_review_sha256=bind(review_path)['sha256'],
            human_supervision_used=True,raw_human_records_included=False,human_response_targets_included=False,
            SNN_training=False,probabilities_are_sensory_input=False,
            scope='Local human ownTRAIN numerical rank1 residual learning; original SNN/native Wang and visual q95 fixed. Fold heads are not one final identity.')
        for row in review['records']:
            if row['task']!=task or not row['proxy_qualified']:continue
            fit=bound(row['TRAIN_result']);name=row['context']+'__native_residual_rank1';dest=human/name;dest.mkdir()
            head=fit['final']['head'];direction=fit['final']['direction']
            if bind(head['path'])!=head or bind(direction['path'])!=direction:raise ValueError('Reviewed numerical head changed')
            w=np.load(head['path'],allow_pickle=False)
            with np.load(direction['path'],allow_pickle=False) as z:d=z['direction'].copy()
            np.save(dest/'head.npy',w);np.save(dest/'direction.npy',d)
            e=np.maximum(phi@w,0.)
            maximum=float(e.max()*40.*source['reference_candidate']['gain']/scale)
            if not np.isfinite(maximum) or maximum*.0001>=1.:raise ValueError('Full transported schedule exceeds physical Hz domain; no clipping')
            np.savez_compressed(dest/'evidence.npz',evidence=e,labels=np.asarray([s['label'] for s in f['samples']]),
                noise=np.asarray([s['noise_level'] for s in f['samples']]),source_ids=np.asarray([s['source_id'] for s in f['samples']]))
            m['contexts'][name]=dict(context=row['context'],mapping_sha256=bind(dest/'head.npy')['sha256'],head_path=name+'/head.npy',
                direction_sha256=bind(dest/'direction.npy')['sha256'],direction_path=name+'/direction.npy',
                evidence_sha256=bind(dest/'evidence.npz')['sha256'],evidence_path=name+'/evidence.npz',
                head_learning_method=LEARNING,source_frozen_RFF_mapping_sha256=f['fixed_visual_mapping']['sha256'],
                independently_TRAIN_probe_qualified=True,held_responses_used_for_learning=False,
                ownTRAIN_signature_sha256=fit['TRAIN_proof']['original_ownTRAIN_signature'],
                pilot_TRAIN_signature_sha256=fit['TRAIN_proof']['pilot_TRAIN_signature'],
                allowed_TRAIN_source_ids=fit['TRAIN_proof']['source_ids'],
                bias=False,output='relu_causal_linear_head',positive_scale95=scale,scale_anchor=ANCHOR,
                normalized_probabilities_are_sensory_input=False,gamma=1.,maximum_pre_norm_relative_update=.25,
                pre_norm_rank_limit=1,complexity_penalty_eta=1.,
                squared_relative_head_step=fit['final']['transport']['final_relative_squared_step'])
        write_json(human/'manifest.json',m)
        cap=NativeResidualEvidenceCapsule(human,bind(human/'manifest.json')['sha256'],task,f['case_identity']['checkpoint_sha256'])
        for name,c in cap.human_contexts.items():
            w=np.load(human/c['head_path'],allow_pickle=False)
            np.testing.assert_array_equal(cap.arrays[name]['test_noisy'],np.maximum(phi@w,0.))
        tasks[task]=dict(manifest=bind(human/'manifest.json'),contexts=list(m['contexts']),reference=source['reference_candidate'],
            pilot_image_indices=source['image_indices'],reference_endpoint=source['reference_endpoint'],
            unchanged_reference_q95=scale,input_task=inputs['tasks'][task])
    result=dict(schema='prepared_rank1_native_residual_capsules_v29',status='prepared_not_uploaded',
        TRAIN_review=bind(review_path),CPU_ledger=review['ledger'],tasks=tasks,
        source_sha256={n:bind(ROOT/n)['sha256'] for n in ('tools/prepare_native_residual_capsule.py','bridge/native_residual_capsule.py')},
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        raw_human_rows_or_targets_included=False,new_native_paths=0,human_fit_accepted=False,goal_complete=False)
    write_json(output/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=prepare(a.review,a.output);print(json.dumps(dict(status=r['status'],tasks={t:len(s['contexts']) for t,s in r['tasks'].items()},actual_process_seconds=r['actual_process_seconds'])))
