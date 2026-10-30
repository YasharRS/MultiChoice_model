"""Bounded source-grouped CV on noisy visual TRAIN; never uses human or TEST rows."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from bridge.augmented_data import load_augmented
from bridge.augmented_evidence import fit_augmented,RobustEvidenceModel,MODES
from bridge.evidence import evidence_metrics,ALPHAS

LEVELS=(0.,.68,.74,.8,.86,.92)
PREFIXES=(5,10,15,20,25,30)


def source_folds(rows,k):
    groups={}
    for r in rows:
        if r['split']!='train_augmented' or r['noise_level'] not in LEVELS:raise ValueError('Audited visual TRAIN rows required')
        g=groups.setdefault(r['source_id'],dict(label=r['label'],levels=[]))
        if r['label']!=g['label'] or r['label'] not in range(k):raise ValueError('Source class changed across derivatives')
        g['levels'].append(r['noise_level'])
    if any(sorted(g['levels'])!=sorted(LEVELS) for g in groups.values()):raise ValueError('Each source needs exactly one clean and five noisy rows')
    assignment={};rng=np.random.default_rng(0)
    for c in range(k):
        ids=sorted(s for s,g in groups.items() if g['label']==c)
        if len(ids)<5:raise ValueError('Five independent sources per class required')
        for number,index in enumerate(rng.permutation(len(ids))):assignment[ids[index]]=number%5
    return np.array([assignment[r['source_id']] for r in rows]),assignment


def metrics(model,data,indices):
    evidence=model.sparse_transform(data,indices);rows=[data['rows'][i] for i in indices]
    labels=np.array([r['label'] for r in rows]);noise=np.array([r['noise_level'] for r in rows]);k=len(data['classes'])
    by_noise={str(level):{str(n):evidence_metrics(evidence[noise==level],labels[noise==level],k,n) for n in PREFIXES} for level in LEVELS}
    return dict(by_noise=by_noise,noisy_balanced_accuracy=float(np.mean([by_noise[str(n)]['30']['balanced_accuracy'] for n in LEVELS[1:]])),
        noisy_recall=np.mean([by_noise[str(n)]['30']['recall'] for n in LEVELS[1:]],axis=0).tolist(),
        clean_balanced_accuracy=by_noise['0.0']['30']['balanced_accuracy'])


def rank(candidate):
    return (-candidate['noisy_balanced_accuracy'],candidate['parameters'],candidate['threshold']!=2.,
        candidate['mode']!='instant',-(candidate['alpha'] or 0.))


def run(proof,task,output,seconds=1200):
    proof,output=Path(proof),Path(output);output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();deadline=started+seconds
    binding=dict(proof_sha256=sha(proof),runner_sha256=sha(__file__),model_code_sha256=sha(ROOT/'bridge/augmented_evidence.py'),
        loader_code_sha256=sha(ROOT/'bridge/augmented_data.py'),seed=0,alphas=ALPHAS,modes=MODES)
    manifest=read(proof);entry=manifest['tasks'][task]
    if entry['status']!='verified':raise ValueError('Only independently verified TRAIN caches may be fitted')
    report=dict(schema='noisy_train_connector_cv_v1',status='running',task=task,binding=binding,candidates=[],
        training_scope='clean_and_noisy_visual_TRAIN_only',human_data_used=False,test_data_used_for_selection=False,
        snn_training=False,selection_metric='mean of five noisy-level balanced accuracies in five held-out source folds',
        clean_scale='positive evidence 95th percentile on clean training-fold rows only')
    def check(**details):
        if time.monotonic()>=deadline-20:raise TimeoutError('Augmented TRAIN CV budget reached; completed folds preserved')
        write(output/'progress.json',dict(status='running',phase='source_grouped_noisy_visual_train_cv',task=task,
            remaining_seconds=max(0,deadline-time.monotonic()),**details))
    try:
        for threshold in (.5,2.):
            data=load_augmented(proof,task,threshold);rows=data['rows'];k=len(data['classes']);fold,assignment=source_folds(rows,k)
            foldpath=output/'source_folds.json'
            split=dict(seed=0,source_assignment=assignment,rule='all noise derivatives remain with source',classes=data['classes'])
            if foldpath.exists():
                if read(foldpath)!=split:raise ValueError('TRAIN source folds changed')
            else:write(foldpath,split)
            for family in ('soft','linear'):
                for mode in MODES:
                    alphas=ALPHAS if family=='linear' else (None,);valid_alphas=[]
                    for alpha in alphas:
                        records=[];tag=f't{threshold:g}-{family}-{mode}-a{alpha}'
                        for number in range(5):
                            check(threshold=threshold,family=family,mode=mode,alpha=alpha,fold=number)
                            train=np.flatnonzero(fold!=number);valid=np.flatnonzero(fold==number)
                            if {rows[i]['source_id'] for i in train}&{rows[i]['source_id'] for i in valid}:raise ValueError('TRAIN source leakage')
                            identity=fingerprint(dict(binding=binding,threshold=threshold,family=family,mode=mode,alpha=alpha,fold=number,assignment=assignment))
                            path=output/'folds'/f'{tag}-f{number}.json'
                            if path.exists():
                                record=read(path)
                                if record['input_sha256']!=identity:raise ValueError('Saved CV input identity differs')
                            else:
                                record=dict(input_sha256=identity,fold=number,training_sources=len({rows[i]['source_id'] for i in train}),
                                    validation_sources=len({rows[i]['source_id'] for i in valid}))
                                before=time.monotonic()
                                try:
                                    model=fit_augmented(data,train,family=family,mode=mode,alpha=alpha)
                                    record.update(status='converged',metrics=metrics(model,data,valid),linear_fits=model.fit_manifest.get('linear_fits'),
                                        training_q95=model.positive_scale95)
                                except (ValueError,RuntimeError) as exc:record.update(status='invalid',error=type(exc).__name__+': '+str(exc))
                                record['wall_seconds']=time.monotonic()-before;write(path,record)
                            records.append(record)
                        if all(r['status']=='converged' for r in records):
                            valid_alphas.append(dict(alpha=alpha,noisy_balanced_accuracy=float(np.mean([r['metrics']['noisy_balanced_accuracy'] for r in records])),
                                noisy_recall=np.mean([r['metrics']['noisy_recall'] for r in records],axis=0).tolist(),
                                clean_balanced_accuracy=float(np.mean([r['metrics']['clean_balanced_accuracy'] for r in records])),folds=records))
                    if not valid_alphas:
                        report['candidates'].append(dict(threshold=threshold,family=family,mode=mode,status='no_valid_cv'));write(output/'comparison.json',report);continue
                    best=min(valid_alphas,key=lambda v:(-v['noisy_balanced_accuracy'],-(v['alpha'] or 0.)))
                    check(threshold=threshold,family=family,mode=mode,phase_detail='full_visual_train_refit')
                    path=output/'models'/f't{threshold:g}-{family}-{mode}.npz'
                    if path.exists():
                        model=RobustEvidenceModel.load(path)
                        if (model.alpha!=best['alpha'] or model.fit_manifest['provenance']!=data['provenance'] or
                            model.fit_manifest['source_ids']!=sorted(assignment) or model.fit_manifest['row_count']!=len(rows)):
                            raise ValueError('Saved mapping was fitted on different TRAIN data')
                    else:model=fit_augmented(data,np.arange(len(rows)),family=family,mode=mode,alpha=best['alpha']);model.save(path)
                    eligible=best['noisy_balanced_accuracy']>1/k and all(r>0 for r in best['noisy_recall'])
                    report['candidates'].append(dict(threshold=threshold,family=family,mode=mode,status='converged',
                        noisy_balanced_accuracy=best['noisy_balanced_accuracy'],noisy_recall=best['noisy_recall'],clean_balanced_accuracy=best['clean_balanced_accuracy'],
                        alpha=best['alpha'],parameters=model.parameters,eligible_visual_train_gate=eligible,positive_clean_train_scale95=model.positive_scale95,
                        model_path=str(path.resolve()),model_sha256=sha(path),metadata_sha256=sha(path.with_suffix('.json')),cv_alphas=valid_alphas))
                    write(output/'comparison.json',report)
        selected={}
        for family in ('soft','linear'):
            candidates=[c for c in report['candidates'] if c['family']==family and c.get('eligible_visual_train_gate')]
            selected[family]=None if not candidates else {key:value for key,value in min(candidates,key=rank).items() if key!='cv_alphas'}
        report.update(status='complete',selected_by_family=selected)
    except TimeoutError as exc:report.update(status='partial_budget',error=str(exc))
    except Exception as exc:report.update(status='needs_review',error=type(exc).__name__+': '+str(exc));raise
    finally:
        report['wall_seconds']=time.monotonic()-started;write(output/'comparison.json',report)
        write(output/'progress.json',dict(status=report['status'],task=task,phase='source_grouped_noisy_visual_train_cv',candidates_done=len(report['candidates'])))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('proof','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--seconds',type=int,default=1200)
    a=p.parse_args();r=run(a.proof,a.task,a.output,a.seconds);print(json.dumps(dict(status=r['status'],task=a.task,candidates=len(r['candidates']))))
