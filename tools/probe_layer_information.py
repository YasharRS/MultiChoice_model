"""Source-held-out signed Ridge probes of frozen TRAIN layers, not human fits."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.sparse import load_npz
from scipy.sparse.linalg import lsqr
from behavioral.pilot.common import read,write,sha,fingerprint
from tools.fit_augmented_connectors import source_folds,LEVELS
from tools.cpu_fit_slots import reserve


def predict_ridge(train,labels,test,k,alpha=100.):
    rms=np.sqrt(np.asarray(train.astype(float).power(2).mean(axis=0)).ravel());active=np.flatnonzero(rms>0)
    if not len(active):return np.zeros((test.shape[0],k)),dict(status='exact_zero_design',classes=[]),dict(active=active,rms=np.array([]),weights=np.zeros((k,0)))
    scale=rms[active];x=train[:,active].astype(float).multiply(1/scale).tocsr();weights=[];records=[]
    for c in range(k):
        y=np.where(labels==c,1.,-1/(k-1));solved=lsqr(x,y,damp=np.sqrt(alpha),atol=1e-6,btol=1e-6,iter_lim=2000)
        stop=int(solved[1]);exact_zero=stop==0 and np.linalg.norm(x.T.dot(y))<=1e-10
        if stop not in (1,2) and not exact_zero:raise RuntimeError(f'Layer probe did not converge: class={c}, istop={stop}, iterations={solved[2]}')
        weights.append(solved[0]);records.append(dict(class_index=c,istop=stop,iterations=int(solved[2]),exact_zero_gradient=bool(exact_zero)))
    weights=np.asarray(weights);scores=np.asarray(test[:,active].astype(float).multiply(1/scale).dot(weights.T))
    return scores,dict(status='converged',classes=records),dict(active=active,rms=scale,weights=weights)


def metrics(scores,truth,k):
    best=scores.max(axis=1);unique=np.isclose(scores,best[:,None],rtol=1e-8,atol=1e-10).sum(axis=1)==1;choice=np.where(unique,scores.argmax(axis=1),-1)
    matrix=np.zeros((k,k+1),dtype=int);np.add.at(matrix,(truth,np.where(unique,choice,k)),1)
    sizes=matrix.sum(axis=1)
    if np.any(sizes==0):raise ValueError('Every validation class is required')
    recall=np.diag(matrix[:,:k])/sizes
    return dict(n=len(truth),balanced_accuracy=float(recall.mean()),recall=recall.tolist(),confusion=matrix.tolist(),unresolved=int(np.count_nonzero(~unique)))


def run(proof,task,output,seconds=900,prefixes=(5,10,15,20,25,30)):
    proof,output=map(Path,(proof,output));output.mkdir(parents=True,exist_ok=True);started=time.monotonic();deadline=started+seconds
    value=read(proof)
    if value['schema'] not in ('verified_frozen_layer_train_audit_v1','verified_frozen_excitability_train_audit_v1') or value['status']!='verified':raise ValueError('Verified frozen TRAIN layers required')
    if not prefixes or any(n not in (5,10,15,20,25,30) for n in prefixes) or len(set(prefixes))!=len(prefixes):raise ValueError('Distinct ordinal prefixes required')
    task_data=value['tasks'][task];k=len(task_data['classes']);binding=dict(proof_sha256=sha(proof),code_sha256=sha(__file__),alpha=100.,seed=0,prefixes=list(prefixes))
    result=dict(schema='frozen_layer_information_probe_v1',status='running',task=task,binding=binding,cases=[],human_fitted=False,snn_training=False,
        scope='Diagnostic linear probe on visual TRAIN source folds; a weak probe alone does not establish absent SNN information',prefix_units='ordinal visual bins, not ms or RT')
    try:
        for profile,entry in task_data['profiles'].items():
            p=Path(entry['samples_path'])
            if sha(p)!=entry['samples_sha256']:raise ValueError('Layer sample metadata changed')
            rows=read(p);fold,assignment=source_folds(rows,k);labels=np.array([r['label'] for r in rows]);noise=np.array([r['noise_level'] for r in rows])
            for layer,spec in entry['designs'].items():
                path=Path(spec['path'])
                if sha(path)!=spec['sha256']:raise ValueError('Layer sparse features changed')
                x=load_npz(path);f=x.shape[1]//30
                if x.shape[0]!=len(rows) or x.shape[1]%30:raise ValueError('Layer prefix alignment differs')
                for prefix in prefixes:
                    case=dict(profile=profile,layer=layer,prefix_bins=prefix,folds=[],setting_spec=entry.get('setting_specs',{}).get(layer));data=x[:,:prefix*f].tocsr()
                    for number in range(5):
                        if time.monotonic()>=deadline-15:raise TimeoutError('Layer probe deadline; completed folds retained')
                        write(output/'progress.json',dict(status='running',phase='frozen_layer_information_probe',task=task,profile=profile,layer=layer,
                            prefix_bins=prefix,fold=number,remaining_seconds=max(0,deadline-time.monotonic())))
                        train=np.flatnonzero(fold!=number);valid=np.flatnonzero(fold==number);dest=output/'folds'/profile/layer/f'p{prefix}-f{number}.json'
                        identity=fingerprint(dict(binding=binding,profile=profile,layer=layer,prefix=prefix,fold=number,assignment=assignment))
                        if dest.exists():
                            record=read(dest)
                            if record['input_sha256']!=identity:raise ValueError('Immutable layer probe fold input changed')
                        else:
                            record=dict(input_sha256=identity,fold=number)
                            try:
                                scores,numerical,model=predict_ridge(data[train],labels[train],data[valid],k)
                                model_path=dest.with_suffix('.npz');model_path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(model_path,**model)
                                record.update(status=numerical['status'],numerical=numerical,model_sha256=sha(model_path),
                                    by_noise={str(level):metrics(scores[noise[valid]==level],labels[valid][noise[valid]==level],k) for level in LEVELS})
                            except RuntimeError as exc:record.update(status='invalid',error=str(exc))
                            write(dest,record)
                        case['folds'].append(record)
                    if all(r['status'] in ('converged','exact_zero_design') for r in case['folds']):
                        case.update(status='valid',by_noise={str(level):dict(balanced_accuracy=float(np.mean([r['by_noise'][str(level)]['balanced_accuracy'] for r in case['folds']])),
                            recall=np.mean([r['by_noise'][str(level)]['recall'] for r in case['folds']],axis=0).tolist()) for level in LEVELS})
                        case['noisy_balanced_accuracy']=float(np.mean([case['by_noise'][str(level)]['balanced_accuracy'] for level in LEVELS[1:]]))
                    else:case['status']='invalid_or_incomplete'
                    result['cases'].append(case);write(output/'comparison.json',result)
        result['status']='complete'
    except TimeoutError as exc:result.update(status='partial_budget',error=str(exc))
    except Exception as exc:result.update(status='needs_review',error=type(exc).__name__+': '+str(exc));raise
    finally:
        result['wall_seconds']=time.monotonic()-started;write(output/'comparison.json',result)
        write(output/'progress.json',dict(status=result['status'],task=task,phase='frozen_layer_information_probe',cases_done=len(result['cases'])))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('proof','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--seconds',type=int,default=900)
    p.add_argument('--prefixes',nargs='+',type=int,default=[5,10,15,20,25,30]);a=p.parse_args()
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=2700):r=run(a.proof,a.task,a.output,a.seconds,a.prefixes)
    print(json.dumps(dict(status=r['status'],task=a.task,cases=len(r['cases']))))
