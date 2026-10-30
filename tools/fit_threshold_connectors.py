"""Clean-TRAIN-only Ridge CV for verified original-weight Conv3 thresholds."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint,BASE_RUN
from behavioral.pilot.diagnostics import frozen_inputs
from bridge.threshold_data import load_threshold_cache
from bridge.evidence import EvidenceModel,fit_evidence,evidence_metrics,ALPHAS


def run(proof,task,output,seconds=1200):
    proof,output=Path(proof),Path(output);output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();deadline=started+seconds
    _,template,source=frozen_inputs(ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN,task)
    if template.family!='linear':raise ValueError('The selected original clean-TRAIN mapping must be linear')
    binding=dict(proof_sha256=sha(proof),template_sha256=source['model_source']['sha256'],code_sha256=sha(__file__),
        evidence_code_sha256=sha(ROOT/'bridge/evidence.py'),family='linear',representation=template.representation,temporal=template.temporal)
    report=dict(schema='threshold_connector_clean_train_cv_v1',status='running',task=task,binding=binding,candidates=[],human_fitting=False,
        training_data='clean_visual_TRAIN_only',test_data_used_for_selection=False,original_model_preserved=True)
    def progress(**details):
        write(output/'progress.json',dict(status='running',task=task,phase='clean_train_threshold_connector_cv',
            remaining_seconds=max(0,deadline-time.monotonic()),**details))
    try:
        for threshold in read(proof)['thresholds']:
            data=load_threshold_cache(proof,task,threshold,'train_clean');rows=data['samples'];k=int(task[0]);classes=tuple(read(proof)['tasks'][task]['classes'])
            if any(r['split']!='train_clean' or r['noise_level']!=0 for r in rows):raise ValueError('Only clean visual TRAIN may enter Ridge fitting')
            labels=np.array([r['label'] for r in rows]);ids=[r['source_id'] for r in rows]
            if len(set(ids))!=len(ids):raise ValueError('Source images must form distinct clean TRAIN groups')
            rng=np.random.default_rng(0);fold=np.empty(len(rows),dtype=int)
            for c in range(k):
                indices=np.flatnonzero(labels==c);order=rng.permutation(indices);fold[order]=np.arange(len(order))%5
            key='regional_sum' if template.representation=='regional_sum' else 'global_sum';x=data['arrays'][key]
            provenance=dict(data['provenance'],frozen_family_source_sha256=source['model_source']['sha256'])
            def fitted(indices,alpha):
                return fit_evidence(x[indices],labels[indices],classes,family='linear',representation=template.representation,temporal=template.temporal,
                    source_ids=[ids[i] for i in indices],provenance=provenance,alpha=alpha)
            candidates=[]
            for alpha in ALPHAS:
                records=[]
                for number in range(5):
                    if time.monotonic()>=deadline-20:raise TimeoutError('Clean-TRAIN fitting budget reached; completed folds retained')
                    train=np.flatnonzero(fold!=number);valid=np.flatnonzero(fold==number)
                    destination=output/'folds'/f't{threshold:g}-a{alpha:g}-f{number}.json'
                    identity=fingerprint(dict(binding=binding,threshold=threshold,alpha=alpha,fold=number,sources=ids))
                    if destination.exists():
                        record=read(destination)
                        if record['input_sha256']!=identity:raise ValueError('Immutable CV fold inputs changed')
                    else:
                        progress(threshold=threshold,alpha=alpha,fold=number)
                        record=dict(input_sha256=identity,threshold=threshold,alpha=alpha,fold=number)
                        try:
                            model=fitted(train,alpha);evidence=model.transform(x[valid])
                            record.update(status='converged',linear_fits=model.fit_manifest['linear_fits'],
                                prefixes={str(n):evidence_metrics(evidence,labels[valid],k,n) for n in (5,10,15,20,25,30)})
                        except (ValueError,RuntimeError) as exc:record.update(status='invalid',error=type(exc).__name__+': '+str(exc))
                        write(destination,record)
                    records.append(record)
                if all(r['status']=='converged' for r in records):
                    candidates.append(dict(alpha=alpha,balanced_accuracy=float(np.mean([r['prefixes']['30']['balanced_accuracy'] for r in records])),
                        recall=np.mean([r['prefixes']['30']['recall'] for r in records],axis=0).tolist(),folds=records))
            if not candidates:
                report['candidates'].append(dict(threshold=threshold,status='no_converged_clean_cv'));continue
            best=min(candidates,key=lambda c:(-c['balanced_accuracy'],-c['alpha']))
            if time.monotonic()>=deadline-20:raise TimeoutError('No budget for a complete final clean-TRAIN refit')
            path=output/'models'/f'threshold_{threshold:g}.npz'
            if path.exists():
                model=EvidenceModel.load(path)
                if model.alpha!=best['alpha'] or model.fit_manifest['provenance']!=provenance or model.fit_manifest['source_ids']!=ids:
                    raise ValueError('Previously saved clean-TRAIN mapping has changed inputs')
            else:
                model=fitted(np.arange(len(rows)),best['alpha']);model.save(path)
            eligible=best['balanced_accuracy']>1/k and all(v>0 for v in best['recall'])
            report['candidates'].append(dict(threshold=threshold,status='converged',eligible_clean_train_gate=eligible,
                best=best,all_converged_alphas=candidates,model_path=str(path.resolve()),model_sha256=sha(path)))
            write(output/'comparison.json',report)
        report['status']='complete'
    except TimeoutError as exc:report.update(status='partial_budget',error=str(exc))
    except Exception as exc:
        report.update(status='needs_review',error=type(exc).__name__+': '+str(exc));raise
    finally:
        report['wall_seconds']=time.monotonic()-started;write(output/'comparison.json',report)
        write(output/'progress.json',dict(status=report['status'],task=task,phase='clean_train_threshold_connector_cv',candidates_done=len(report['candidates'])))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('proof','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--seconds',type=int,default=1200)
    a=p.parse_args();r=run(a.proof,a.task,a.output,a.seconds);print(json.dumps(dict(status=r['status'],task=a.task,candidates=len(r['candidates']))))
