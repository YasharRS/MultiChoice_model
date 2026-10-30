"""Freeze TRAIN-selected activation mappings, then evaluate original TEST evidence."""
from __future__ import annotations
import argparse,json,os,shutil,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from bridge.activation_data import load_activation_test
from bridge.temporal_evidence import TemporalEvidenceModel
from bridge.evidence import evidence_metrics


def select(report):
    if report['status']!='complete' or report['snn_training'] or report['test_data_used_for_selection'] or report['human_data_used']:raise ValueError('Complete TRAIN-only activation mapping CV required')
    candidates=[c for c in report['candidates'] if c.get('eligible_visual_train_gate') and c['status']=='converged']
    if not candidates:raise ValueError('No all-class informative TRAIN mapping')
    best=min(candidates,key=lambda c:(-c['noisy_balanced_accuracy'],c['mode']!='instant',-c['lambda_value']))
    expected={key:value for key,value in best.items() if key!='cv_lambdas'}
    if expected!=report['selected']:raise ValueError('TRAIN winner differs from recorded ranking')
    for candidate in candidates:
        for value in candidate['cv_lambdas']:
            if len(value['folds'])!=5 or {r['fold'] for r in value['folds']}!=set(range(5)) or any(r['status']!='converged' for r in value['folds']):raise ValueError('Incomplete/unconverged folds may not select mapping')
            score=float(np.mean([r['metrics'][candidate['mode']]['noisy_balanced_accuracy'] for r in value['folds']]))
            if not np.isclose(score,value['noisy_balanced_accuracy'],atol=1e-12,rtol=1e-12):raise ValueError('TRAIN CV score differs')
        chosen=min(candidate['cv_lambdas'],key=lambda c:(-c['noisy_balanced_accuracy'],-c['lambda_value']))
        if chosen['lambda_value']!=candidate['lambda_value']:raise ValueError('Selected regularization differs')
    return expected


def prepare(round_id,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Never overwrite a prepared evidence bank')
    root=ROOT.parent/'work/iterative_human_fit'/round_id;test_proof=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-activation-test')/'verified/comparison.json'
    train_proof=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-activation-train')/'verified/comparison.json';test=read(test_proof);train=read(train_proof)
    if test['status']!='verified' or train['status']!='verified':raise ValueError('Both independently verified feature banks required')
    chosen={};reports={}
    for task in ('3class','4class'):
        p=root/'activation_connectors'/task/'comparison.json';report=read(p);chosen[task]=select(report);reports[task]=sha(p)
        locked=test['tasks'][task]['locked_train_model'];path=Path(chosen[task]['model_path'])
        if locked['cv_report_sha256']!=sha(p) or locked['model_sha256']!=sha(path) or chosen[task]['model_sha256']!=sha(path) or chosen[task]['metadata_sha256']!=sha(path.with_suffix('.json')):raise ValueError('Mapping changed since pre-TEST lock')
    output.mkdir(parents=True);selection=dict(schema='locked_activation_train_selection_v1',selection={task:{'linear_temporal':v} for task,v in chosen.items()},
        test_used_for_selection=False,human_outcomes_used=False,reports=reports,training_proof_sha256=sha(train_proof))
    write(output/'visual_train_selection.json',selection);lock=sha(output/'visual_train_selection.json')
    manifest=dict(schema='prepared_robust_spike_evidence_bank_v1',status='preparing',round_id=round_id,selection_sha256=lock,
        sensory_family='frozen_gray_activation',activation_train_proof=str(train_proof.resolve()),activation_train_proof_sha256=sha(train_proof),
        activation_test_proof=str(test_proof.resolve()),activation_test_proof_sha256=sha(test_proof),human_data_included=False,wang_simulated=False,test_training=False,tasks={})
    for task,candidate in chosen.items():
        entry=train['tasks'][task];path=Path(candidate['model_path']);model=TemporalEvidenceModel.load(path);provenance=model.fit_manifest['provenance']
        if provenance['proof_sha256']!=sha(train_proof) or provenance['profile']!='gray_background' or provenance['activation_settings']!=entry['activation_settings'] or tuple(entry['classes'])!=model.classes:raise ValueError('Model/checkpoint/activation source differs')
        folder=output/task/'activation-linear_temporal';folder.mkdir(parents=True)
        for p in (path,path.with_suffix('.json')):shutil.copyfile(p,folder/('mapping'+p.suffix))
        case=dict(threshold=candidate['threshold'],profile='gray_background',activation_settings=entry['activation_settings'],family=model.family,temporal=True,representation=model.representation,
            mapping_relative_path=(folder/'mapping.npz').relative_to(output).as_posix(),mapping_sha256=sha(path),mapping_metadata_sha256=sha(path.with_suffix('.json')),
            positive_scale95=model.positive_scale95,drive_mode=candidate['mode'],alpha=model.alpha,lambda_value=candidate['lambda_value'],training_scope='clean_and_noisy_visual_TRAIN_only',
            activation_test_proof_sha256=sha(test_proof),splits={})
        manifest['tasks'][task]=dict(classes=entry['classes'],checkpoint_sha256=entry['checkpoint_sha256'],parameter_sha256=entry['parameter_sha256'],cases={'activation-linear_temporal':case})
        for split in ('test_clean','test_noisy'):
            data=load_activation_test(test_proof,task,split,model.representation);rows=data['samples'];e=model.transform(data['arrays'][model.representation])
            if e.shape!=(len(rows),30,len(model.classes)) or not np.isfinite(e).all() or np.any(e<0):raise ValueError('Malformed causal class evidence')
            labels=np.array([r['label'] for r in rows]);noise=np.array([r['noise_level'] for r in rows]);ids=np.array([r['source_id'] for r in rows]);p=folder/(split+'.npz')
            np.savez_compressed(p,evidence=e,labels=labels,noise=noise,source_ids=ids)
            case['splits'][split]=dict(relative_path=p.relative_to(output).as_posix(),sha256=sha(p),n=len(rows),
                metrics_by_noise={str(n):evidence_metrics(e[noise==n],labels[noise==n],len(model.classes)) for n in np.unique(noise)})
            write(output/'manifest.json',manifest)
    if sha(output/'visual_train_selection.json')!=lock:raise ValueError('TEST changed the locked TRAIN selection')
    manifest['status']='prepared';write(output/'manifest.json',manifest);return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=prepare(a.round_id,a.output)
    print(json.dumps(dict(status=r['status'],tasks=list(r['tasks']),wang_simulated=False)))
