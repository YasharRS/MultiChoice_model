"""Freeze TRAIN-selected connector variants as spike-derived Wang input banks.

No human fitting or Wang simulation occurs here. TEST readout metrics are
diagnostic; the clean-TRAIN CV selection is written before TEST is loaded.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,BASE_RUN
from behavioral.pilot.diagnostics import frozen_inputs
from bridge.threshold_data import load_threshold_cache
from bridge.evidence import EvidenceModel,evidence_metrics


def choose_clean_cv(report):
    if report['status']!='complete' or report['test_data_used_for_selection']:raise ValueError('A complete clean-TRAIN-only CV result is required')
    valid=[c for c in report['candidates'] if c.get('status')=='converged' and c.get('eligible_clean_train_gate')]
    if not valid:raise ValueError('No clean-TRAIN-eligible threshold mapping')
    return min(valid,key=lambda c:(-c['best']['balanced_accuracy'],-c['best']['alpha'],c['threshold']))


def prepare(round_id,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Keep evidence banks immutable')
    base=ROOT.parent/'work/iterative_human_fit'/round_id;proof=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-vision-thresholds')/'verified/comparison.json'
    reports={task:read(base/'threshold_connectors'/task/'comparison.json') for task in ('3class','4class')}
    selection={task:dict(threshold=choose_clean_cv(r)['threshold'],alpha=choose_clean_cv(r)['best']['alpha'],
        clean_train_cv_balanced_accuracy=choose_clean_cv(r)['best']['balanced_accuracy']) for task,r in reports.items()}
    output.mkdir(parents=True);write(output/'clean_train_selection.json',dict(selection=selection,test_used_for_selection=False,human_outcomes_used=False))
    locked=sha(output/'clean_train_selection.json');manifest=dict(schema='threshold_class_evidence_bank_v1',status='preparing',round_id=round_id,
        selection_sha256=locked,threshold_proof_sha256=sha(proof),tasks={},human_data_included=False,wang_simulated=False,source='rectified_linear_first_spike_evidence_not_probabilities')
    for task,report in reports.items():
        old,original,source=frozen_inputs(ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN,task);record=dict(classes=old['classes'],checkpoint_sha256=source['checkpoint_sha256'],cases={})
        manifest['tasks'][task]=record
        cases=[('original',2.,original,source['model_source']['sha256'],None)]
        for candidate in report['candidates']:
            if candidate.get('status')!='converged':continue
            p=Path(candidate['model_path'])
            if sha(p)!=candidate['model_sha256']:raise ValueError('Clean-TRAIN mapping changed')
            model=EvidenceModel.load(p)
            if model.fit_manifest['training_data']!='clean_TRAIN_only' or model.fit_manifest['provenance']['proof_sha256']!=sha(proof):raise ValueError('Wrong mapping training source')
            cases.append(('theta-'+f"{candidate['threshold']:g}".replace('.','p'),candidate['threshold'],model,sha(p),str(p.resolve())))
        for name,threshold,model,digest,model_path in cases:
            if tuple(old['classes'])!=model.classes:raise ValueError('Class order differs')
            entry=dict(threshold=threshold,mapping_sha256=digest,mapping_local_path=model_path,positive_scale95=model.positive_scale95,
                family=model.family,representation=model.representation,temporal=model.temporal,alpha=model.alpha,splits={})
            record['cases'][name]=entry
            for split in ('test_clean','test_noisy'):
                if name=='original':arrays={n:a[split] for n,a in old['arrays'].items()};rows=old['samples'][split]
                else:
                    data=load_threshold_cache(proof,task,threshold,split);arrays=data['arrays'];rows=data['samples']
                key='regional_sum' if model.representation=='regional_sum' else 'global_sum';e=model.transform(arrays[key])
                labels=np.array([r['label'] for r in rows]);noise=np.array([r['noise_level'] for r in rows]);ids=np.array([r['source_id'] for r in rows])
                if e.shape!=(len(rows),30,len(model.classes)) or not np.isfinite(e).all() or np.any(e<0):raise ValueError('Invalid class-evidence geometry/values')
                p=output/task/name/(split+'.npz');p.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(p,evidence=e,labels=labels,noise=noise,source_ids=ids)
                entry['splits'][split]=dict(path=str(p.resolve()),sha256=sha(p),n=len(rows),metrics_by_noise={str(n):evidence_metrics(e[noise==n],labels[noise==n],len(model.classes)) for n in np.unique(noise)})
            write(output/'manifest.json',manifest)
    if sha(output/'clean_train_selection.json')!=locked:raise ValueError('TEST evaluation changed locked TRAIN selection')
    manifest['status']='prepared';write(output/'manifest.json',manifest);return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=prepare(a.round_id,a.output);print(json.dumps(dict(status=r['status'],tasks=list(r['tasks']),wang_simulated=False)))
