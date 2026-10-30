"""Freeze noisy-TRAIN-selected connectors before inspecting diagnostic TEST outputs."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,BASE_RUN,artifact
from behavioral.pilot.diagnostics import frozen_inputs
from bridge.threshold_data import load_threshold_cache
from bridge.augmented_evidence import RobustEvidenceModel
from bridge.temporal_evidence import TemporalEvidenceModel
from bridge.evidence import evidence_metrics
from tools.fit_augmented_connectors import rank


def selected_mappings(report):
    if (report['schema']!='noisy_train_connector_cv_v1' or report['status']!='complete' or report['snn_training'] or
        report['human_data_used'] or report['test_data_used_for_selection']):raise ValueError('A complete noisy visual TRAIN-only CV result is required')
    result={}
    for family in ('soft','linear'):
        eligible=[c for c in report['candidates'] if c.get('eligible_visual_train_gate') and c['family']==family and c['status']=='converged']
        expected=None if not eligible else {key:value for key,value in min(eligible,key=rank).items() if key!='cv_alphas'}
        if expected!=report['selected_by_family'][family]:raise ValueError('Reported winner differs from held-out noisy TRAIN ranking')
        if expected is None:continue
        path=Path(expected['model_path'])
        if sha(path)!=expected['model_sha256'] or sha(path.with_suffix('.json'))!=expected['metadata_sha256']:raise ValueError('TRAIN-selected mapping changed')
        for alpha in min(eligible,key=rank)['cv_alphas']:
            if len(alpha['folds'])!=5 or {f['fold'] for f in alpha['folds']}!=set(range(5)) or any(f['status']!='converged' for f in alpha['folds']):
                raise ValueError('Incomplete or failed CV may not select a connector')
            score=float(np.mean([f['metrics']['noisy_balanced_accuracy'] for f in alpha['folds']]))
            if not np.isclose(score,alpha['noisy_balanced_accuracy'],rtol=1e-12,atol=1e-12):raise ValueError('CV score differs from retained evidence')
        best_alpha=min(min(eligible,key=rank)['cv_alphas'],key=lambda a:(-a['noisy_balanced_accuracy'],-(a['alpha'] or 0.)))
        if expected['alpha']!=best_alpha['alpha'] or not np.isclose(expected['noisy_balanced_accuracy'],best_alpha['noisy_balanced_accuracy'],rtol=1e-12,atol=1e-12):
            raise ValueError('Mapping regularizer differs from validation folds')
        result[family]=expected
    return result


def selected_temporal(report):
    if (report['schema']!='temporal_noisy_train_connector_cv_v1' or report['status']!='complete' or report['snn_training'] or
        report['human_data_used'] or report['test_data_used_for_selection']):raise ValueError('Complete temporal noisy-TRAIN CV required')
    candidates=[c for c in report['candidates'] if c.get('eligible_visual_train_gate') and c['status']=='converged']
    if not candidates:return None
    candidate=min(candidates,key=rank);expected={k:v for k,v in candidate.items() if k!='cv_alphas'}
    if expected!=report['selected']:raise ValueError('Temporal winner differs from retained TRAIN ranking')
    for alpha in candidate['cv_alphas']:
        if len(alpha['folds'])!=5 or {f['fold'] for f in alpha['folds']}!=set(range(5)) or any(f['status']!='converged' for f in alpha['folds']):raise ValueError('Incomplete temporal CV')
        score=float(np.mean([f['metrics'][candidate['mode']]['noisy_balanced_accuracy'] for f in alpha['folds']]))
        if not np.isclose(score,alpha['noisy_balanced_accuracy'],rtol=1e-12,atol=1e-12):raise ValueError('Temporal CV score differs')
    path=Path(expected['model_path'])
    if sha(path)!=expected['model_sha256'] or sha(path.with_suffix('.json'))!=expected['metadata_sha256']:raise ValueError('Temporal TRAIN model changed')
    return expected


def prepare(round_id,output,temporal_tasks=()):
    output=Path(output)
    if output.exists():raise FileExistsError('Prepared evidence banks are immutable')
    base=ROOT.parent/'work/iterative_human_fit'/round_id
    threshold_proof=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-vision-thresholds')/'verified/comparison.json'
    augmented_proof=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-noisy-train')/'verified/comparison.json'
    reports={task:read(base/'augmented_connectors'/task/'comparison.json') for task in ('3class','4class')}
    chosen={task:selected_mappings(report) for task,report in reports.items()}
    temporal_proof=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-noisy-train')/'verified_regional/comparison.json'
    temporal_reports={}
    for task in temporal_tasks:
        path=base/'temporal_connectors'/task/'comparison.json';report=read(path);candidate=selected_temporal(report)
        if report['binding']['proof_sha256']!=sha(temporal_proof) or read(temporal_proof)['parent_verification_sha256']!=sha(augmented_proof):raise ValueError('Temporal TRAIN provenance differs')
        shared_split=read(base/'augmented_connectors'/task/'source_folds.json');temporal_split=read(base/'temporal_connectors'/task/'source_folds.json')
        if shared_split!=temporal_split:raise ValueError('Temporal and shared-time validation folds differ')
        temporal_reports[task]=sha(path)
        if candidate is not None and ('linear' not in chosen[task] or rank(candidate)<rank(chosen[task]['linear'])):
            chosen[task].pop('linear',None);chosen[task]['linear_temporal']=candidate
    if not all(chosen.values()):raise ValueError('At least one TRAIN-eligible connector per task is required')
    if any(report['binding']['proof_sha256']!=sha(augmented_proof) for report in reports.values()):raise ValueError('TRAIN cache provenance changed')
    output.mkdir(parents=True)
    selection=dict(schema='locked_noisy_visual_train_connector_selection_v1',selection=chosen,test_used_for_selection=False,human_outcomes_used=False,
        reports={task:sha(base/'augmented_connectors'/task/'comparison.json') for task in reports},temporal_reports=temporal_reports)
    write(output/'visual_train_selection.json',selection);locked=sha(output/'visual_train_selection.json')
    manifest=dict(schema='prepared_robust_spike_evidence_bank_v1',status='preparing',round_id=round_id,
        selection_sha256=locked,threshold_proof_sha256=sha(threshold_proof),augmented_train_proof_sha256=sha(augmented_proof),
        human_data_included=False,wang_simulated=False,test_training=False,tasks={})
    for task,choices in chosen.items():
        old,original,source=frozen_inputs(ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN,task)
        record=dict(classes=old['classes'],checkpoint_sha256=source['checkpoint_sha256'],parameter_sha256=old['provenance']['parameter_sha256'],cases={})
        manifest['tasks'][task]=record
        original_path=artifact(source['model_inventory'],source['model_source']['path'])
        original_metadata=artifact(source['model_inventory'],source['model_source']['path'][:-4]+'.json')
        cases=[('original',2.,original,original_path,original_metadata,'clean_visual_TRAIN_only')]
        for family,candidate in choices.items():
            path=Path(candidate['model_path']);temporal=family=='linear_temporal';model=(TemporalEvidenceModel if temporal else RobustEvidenceModel).load(path)
            if (model.fit_manifest['training_data']!='clean_and_noisy_visual_TRAIN_only' or
                model.fit_manifest['provenance']['proof_sha256']!=sha(temporal_proof if temporal else augmented_proof) or
                model.fit_manifest['provenance']['checkpoint_sha256']!=source['checkpoint_sha256'] or
                model.fit_manifest['provenance']['parameter_sha256']!=old['provenance']['parameter_sha256']):
                raise ValueError('Mapping training/checkpoint source differs')
            cases.append(('robust-'+family,candidate['threshold'],model,path,path.with_suffix('.json'),'clean_and_noisy_visual_TRAIN_only'))
        for name,threshold,model,path,metadata_path,training_scope in cases:
            if tuple(old['classes'])!=model.classes:raise ValueError('Class order differs')
            folder=output/task/name;folder.mkdir(parents=True)
            for p in (Path(path),Path(metadata_path)):shutil.copyfile(p,folder/('mapping'+p.suffix))
            entry=dict(threshold=threshold,mapping_sha256=sha(path),mapping_metadata_sha256=sha(metadata_path),
                mapping_relative_path=(folder/'mapping.npz').relative_to(output).as_posix(),
                positive_scale95=model.positive_scale95,family=model.family,representation=model.representation,
                drive_mode=model.fit_manifest.get('drive_mode','instant'),temporal=model.temporal,alpha=model.alpha,training_scope=training_scope,splits={})
            record['cases'][name]=entry
            for split in ('test_clean','test_noisy'):
                if name=='original':arrays={key:value[split] for key,value in old['arrays'].items()};rows=old['samples'][split]
                else:
                    data=load_threshold_cache(threshold_proof,task,threshold,split);arrays=data['arrays'];rows=data['samples']
                expected=old['samples'][split]
                if [(r['source_id'],r['label'],r['noise_level']) for r in rows]!=[(r['source_id'],r['label'],r['noise_level']) for r in expected]:
                    raise ValueError('Feature/image/class/noise rows differ across mappings')
                key='regional_sum' if model.representation=='regional_sum' else 'global_sum';e=model.transform(arrays[key])
                if e.shape!=(len(rows),30,len(model.classes)) or not np.isfinite(e).all() or np.any(e<0):raise ValueError('Invalid class evidence')
                labels=np.array([r['label'] for r in rows]);noise=np.array([r['noise_level'] for r in rows]);ids=np.array([r['source_id'] for r in rows])
                p=folder/(split+'.npz');np.savez_compressed(p,evidence=e,labels=labels,noise=noise,source_ids=ids)
                entry['splits'][split]=dict(relative_path=p.relative_to(output).as_posix(),sha256=sha(p),n=len(rows),
                    metrics_by_noise={str(n):evidence_metrics(e[noise==n],labels[noise==n],len(model.classes)) for n in np.unique(noise)})
            write(output/'manifest.json',manifest)
    if sha(output/'visual_train_selection.json')!=locked:raise ValueError('Diagnostic TEST processing changed locked TRAIN selection')
    manifest.update(status='prepared');write(output/'manifest.json',manifest);return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--temporal-tasks',nargs='*',choices=('3class','4class'),default=[])
    a=p.parse_args();r=prepare(a.round_id,a.output,a.temporal_tasks);print(json.dumps(dict(status=r['status'],tasks=list(r['tasks']),wang_simulated=False)))
