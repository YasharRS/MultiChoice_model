# Separate paired-learning adapter; preserved parent tools/review_frozen_case_streamed.py SHA256 123f3d0972a7e5021473faa65e43cebf4248d1b760377b043f47b5a33255fe26.
# Memory-bounded independent verifier; parent SHA256 5b803affb069fd112552d8d3190a4f90a151c106b3ce35553972fe43df8f419e.
# Same RMS, gamma, targets, residual tolerance and all predictions;64image blocks.
# Separate adapter; immutable parent tools/review_kernel_connectors.py SHA256
# 915dc42511f840060167750fb44464bd904a20a96de3636fc2e78ad8ca2b7950.
# Independent normal-equation, prediction and selection replay is unchanged.
"""Replay every stored kernel fit and nested TRAIN prediction without optimizing.

Independent equations below check training-only scales, normal-equation residuals,
all temporal predictions, source separation and internal model selection. This
does not validate Wang dynamics or establish a fit to human behavior.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from bridge.paired_learning_data import load_case

PREFIXES=np.array([5,10,15,20,25,30])


def select(records):
    best=max(r['noisy_balanced_accuracy'] for r in records)
    close=[r for r in records if r['noisy_balanced_accuracy']>=best-.01-1e-12]
    return min(close,key=lambda r:(-min(r['noisy_recall']),-r['noisy_balanced_accuracy'],
        r['representation']!='global_sum',-r['lambda_value'],r['bandwidth_factor'],r['id']))


def metrics(scores,rows,k):
    labels=np.array([r['label'] for r in rows]);noise=np.array([r['noise_level'] for r in rows])
    by_noise={};result=[]
    for level in (0.,.68,.74,.8,.86,.92):
        mask=noise==level;by_noise[str(level)]={}
        for p,prefix in enumerate(PREFIXES):
            s=scores[mask,p];unique=(s==s.max(1,keepdims=True)).sum(1)==1
            predicted=s.argmax(1);truth=labels[mask]
            recall=[float(np.mean((predicted[truth==c]==c)&unique[truth==c])) for c in range(k)]
            confusion=np.zeros((k,k+1),dtype=int)
            for c in range(k):
                for choice in range(k):confusion[c,choice]=int(np.sum((truth==c)&unique&(predicted==choice)))
                confusion[c,k]=int(np.sum((truth==c)&~unique))
            by_noise[str(level)][str(prefix)]=dict(recall=recall,balanced_accuracy=float(np.mean(recall)),
                confusion_matrix=confusion.tolist(),unresolved=int((~unique).sum()),n=int(mask.sum()))
    noisy=[by_noise[str(n)]['30'] for n in (.68,.74,.8,.86,.92)]
    return dict(noisy_balanced_accuracy=float(np.mean([r['balanced_accuracy'] for r in noisy])),
        noisy_recall=np.mean([r['recall'] for r in noisy],axis=0).tolist(),
        clean_balanced_accuracy=by_noise['0.0']['30']['balanced_accuracy'],by_noise=by_noise)


def assert_metrics(actual,expected):
    for key in ('noisy_balanced_accuracy','noisy_recall','clean_balanced_accuracy'):
        np.testing.assert_allclose(actual[key],expected[key],rtol=0,atol=1e-12)
    if 'by_noise' in expected:
        for noise,values in actual['by_noise'].items():
            for prefix,value in values.items():
                for key in value:
                    np.testing.assert_allclose(value[key],expected['by_noise'][noise][prefix][key],rtol=0,atol=1e-12)


def projection(data,indices,inverse,omega):
    running=np.zeros((len(indices),128));values=[]
    for t in range(30):
        running+=data['matrices']['times'][np.asarray(indices)*30+t].dot(inverse[:,None]*omega)
        values.append(running.copy())
    return np.stack(values,axis=1)


def phi(projected,gamma):
    angle=projected*np.sqrt(2*gamma)
    return np.concatenate([np.cos(angle)-1,np.sin(angle)],axis=2)/np.sqrt(128)


def replay_context(folder,data,protocol_sha):
    """Replay identical normal equations/predictions in bounded image blocks."""
    meta=read(folder/'context.json');path=folder/'context.npz'
    if meta['status']!='complete' or meta['protocol_sha256']!=protocol_sha or sha(path)!=meta['arrays_sha256'] or meta['data_provenance']!=data['provenance']:
        raise ValueError('Context code/data provenance differs')
    with np.load(path,allow_pickle=False) as a:
        train=a['training_indices'].copy();valid=a['validation_indices'].copy()
        weights=a['weights'].copy();inverse=a['inverse_rms'].copy();saved=a['prefix_scores'].copy()
    rows=data['rows'];k=len(data['classes'])
    groups=lambda ids:sorted({rows[int(i)]['source_id'] for i in ids})
    if set(groups(train))&set(groups(valid)) or fingerprint(groups(train))!=meta['training_sources_sha256'] or fingerprint(groups(valid))!=meta['validation_sources_sha256']:
        raise ValueError('Source groups leaked or changed')
    x=data['matrices']['totals'][train].astype(float)
    rms=np.sqrt(np.asarray(x.power(2).mean(0)).ravel())
    expected=np.divide(1.,rms,out=np.zeros_like(rms),where=rms>0)
    np.testing.assert_array_equal(inverse,expected)
    rng=np.random.default_rng(0);a=rng.integers(len(train),size=2048);b=rng.integers(len(train),size=2048)
    diff=x.multiply(inverse).tocsr()[a]-x.multiply(inverse).tocsr()[b]
    distances=np.asarray(diff.power(2).sum(1)).ravel();median=float(np.median(distances[distances>0]))
    np.testing.assert_allclose(median,meta['median_squared_training_distance'],rtol=0,atol=0)
    del x,diff
    omega=np.random.default_rng(0).standard_normal((len(inverse),128))
    candidates=meta['candidates'];gammas=sorted({c['gamma'] for c in candidates})
    systems={g:(np.zeros((256,256)),np.zeros((256,k))) for g in gammas}
    # A block contains at most64images, never the full N x30 x256 array.
    for start in range(0,len(train),64):
        ids=train[start:start+64];projected=projection(data,ids,inverse,omega)[:,PREFIXES-1]
        labels=np.array([rows[int(i)]['label'] for i in ids])
        target=np.repeat(np.where(labels[:,None]==np.arange(k),1.,-1/(k-1)),6,axis=0)
        for gamma in gammas:
            design=phi(projected,gamma).reshape(-1,256)
            gram,rhs=systems[gamma];gram+=design.T@design;rhs+=design.T@target
        del projected,design
    residuals=[]
    for index,candidate in enumerate(candidates):
        gamma=candidate['bandwidth_factor']/median
        if candidate['status']!='converged' or abs(gamma-candidate['gamma'])>1e-15:raise ValueError('Invalid fit or bandwidth')
        gram,rhs=systems[candidate['gamma']];gram=gram/(len(train)*6);rhs=rhs/(len(train)*6)
        system=gram+candidate['lambda_value']*np.eye(256)
        residual=float(np.linalg.norm(system@weights[index]-rhs)/max(np.linalg.norm(rhs),1e-15))
        if residual>1e-8 or not np.isfinite(weights[index]).all():raise ValueError('Stored weight fit fails normal equations')
        residuals.append(residual)
    scores=np.empty((len(candidates),len(valid),6,k)) if len(valid) else np.empty((0,0,6,k))
    for start in range(0,len(valid),64):
        ids=valid[start:start+64];projected=projection(data,ids,inverse,omega)
        for gamma in gammas:
            features=phi(projected,gamma)
            for index,candidate in enumerate(candidates):
                if candidate['gamma']!=gamma:continue
                evidence=np.maximum(features@weights[index],0.)
                scores[index,start:start+len(ids)]=np.cumsum(evidence,axis=1)[:,PREFIXES-1]
    if len(valid):
        np.testing.assert_allclose(scores,saved,rtol=1e-11,atol=1e-11)
        for index,candidate in enumerate(candidates):assert_metrics(metrics(scores[index],[rows[int(i)] for i in valid],k),candidate)
    return dict(meta=meta,train=train,valid=valid,weights=weights,inverse=inverse,scores=scores,max_residual=max(residuals))


def averaged(contexts):
    result=[]
    for i in range(9):
        values=[c['meta']['candidates'][i] for c in contexts];r=dict(values[0])
        for key in ('noisy_balanced_accuracy','noisy_recall','clean_balanced_accuracy'):
            r[key]=np.mean([v[key] for v in values],axis=0).tolist()
        result.append(r)
    return result


def review(study,output,*,deadline=None):
    def budget_check():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('Paired connector review budget ended; no further context replay')
    budget_check()
    if output.exists():raise FileExistsError('Keep every independent review')
    started=time.monotonic();r=read(study/'comparison.json');p=read(study/'protocol.json');digest=sha(study/'protocol.json')
    if (p.get('schema')!='nested_causal_kernel_paired_learning_case_v1'
            or p.get('case') not in ('original','physical_initial','sg','class_stdp')
            or p.get('matched_learning_arms')!=['original','physical_initial','sg','class_stdp']):
        raise ValueError('Separate paired-learning connector protocol required')
    if r['status']!='complete' or r['protocol_sha256']!=digest or len(r['outer_folds'])!=5 or p['source_code']['runner']!=sha(ROOT/'tools/fit_paired_learning_connectors.py') or p['source_code']['model']!=sha(ROOT/'bridge/cumulative_kernel.py'):
        raise ValueError('Incomplete study or changed producer')
    if p['source_code']['loader'] != sha(ROOT/'bridge/paired_learning_data.py'):
        raise ValueError('Matched-case data reader changed')
    datasets={}
    for name,value in p['proofs'].items():
        path=Path(value['path'])
        if sha(path)!=value['sha256']:raise ValueError('Input proof changed')
        if read(path)['cases'][p['case']] != p['case_identity']:
            raise ValueError('Registered learning identity differs from independently verified SNN proof')
        datasets[name]=load_case(path,p['case'],'train_augmented',name)
        if datasets[name]['provenance']['case'] != p['case']:
            raise ValueError('Frozen SNN case changed')
    rows=datasets['global_sum']['rows'];k=len(datasets['global_sum']['classes']);n=len(rows)
    identity=lambda row:(row['source_id'],row['label'],row['noise_level'],row['split'])
    if list(map(identity,rows))!=list(map(identity,datasets['regional_sum']['rows'])) or any(row['split']!='train_augmented' for row in rows):raise ValueError('Input alignment/scope differs')
    for key in ('checkpoint_sha256','parameter_sha256','threshold','profile','activation_settings','channel_threshold_sha256','case','input_audit_sha256'):
        if datasets['global_sum']['provenance'][key]!=datasets['regional_sum']['provenance'][key]:raise ValueError('Physical SNN identities differ')
    from scipy.sparse import csr_matrix
    region=datasets['regional_sum']['matrices']['times'].tocoo()
    summed=csr_matrix((region.data,(region.row,region.col//9)),shape=datasets['global_sum']['matrices']['times'].shape)
    if (summed-datasets['global_sum']['matrices']['times']).nnz:raise ValueError('Nine regions fail exact global event identity')
    assignment=read(study/'source_folds.json')['source_assignment'];folds=np.array([assignment[row['source_id']] for row in rows])
    with np.load(study/'outer_predictions.npz',allow_pickle=False) as a:
        if sha(study/'outer_predictions.npz')!=r['predictions_sha256']:raise ValueError('OOF predictions changed')
        np.testing.assert_array_equal(a['folds'],folds);saved={name:a[name].copy() for name in ('global_sum','regional_sum','selected')}
        np.testing.assert_array_equal(a['row_indices'],np.arange(n))
    oof={name:np.zeros_like(value) for name,value in saved.items()};contexts=0;maximum=0.;outers={name:[] for name in datasets}
    for outer in range(5):
        budget_check()
        train=np.flatnonzero(folds!=outer);valid=np.flatnonzero(folds==outer)
        inner_map=read(study/f'outer{outer}/inner_sources.json')['source_assignment']
        inner_folds=np.array([inner_map[rows[int(i)]['source_id']] for i in train]);all_candidates=[];by_rep={}
        for name,data in datasets.items():
            inner=[]
            for part in range(3):
                budget_check()
                item=replay_context(study/f'outer{outer}'/f'inner{part}'/name,data,digest);contexts+=1;maximum=max(maximum,item['max_residual'])
                np.testing.assert_array_equal(item['train'],train[inner_folds!=part]);np.testing.assert_array_equal(item['valid'],train[inner_folds==part]);inner.append(item)
            candidates=averaged(inner);all_candidates+=candidates;by_rep[name]=select(candidates)
        selected=select(all_candidates);fold_record=r['outer_folds'][outer]
        if (selected['id'],selected['representation'])!=(fold_record['selected']['id'],fold_record['selected']['representation']):raise ValueError('Nested selection changed')
        for name,data in datasets.items():
            budget_check()
            item=replay_context(study/f'outer{outer}'/'refit'/name,data,digest);contexts+=1;maximum=max(maximum,item['max_residual']);outers[name].append(item)
            np.testing.assert_array_equal(item['train'],train);np.testing.assert_array_equal(item['valid'],valid)
            chosen=by_rep[name];index=next(i for i,c in enumerate(item['meta']['candidates']) if c['id']==chosen['id'])
            oof[name][valid]=item['scores'][index]
            if name==selected['representation']:
                index=next(i for i,c in enumerate(item['meta']['candidates']) if c['id']==selected['id']);oof['selected'][valid]=item['scores'][index]
        print(json.dumps(dict(task=p['task'],reviewed_outer=outer+1,contexts=contexts)),flush=True)
    for name,values in oof.items():
        np.testing.assert_allclose(values,saved[name],rtol=1e-11,atol=1e-11);assert_metrics(metrics(values,rows,k),r['nested_metrics'][name])
    nominated=select([c for values in outers.values() for c in averaged(values)]);stored=r['full_grid_development_nomination']
    if (nominated['id'],nominated['representation'])!=(stored['id'],stored['representation']):raise ValueError('Full TRAIN nomination changed')
    budget_check()
    final=replay_context(study/'full_refit',datasets[nominated['representation']],digest);contexts+=1;maximum=max(maximum,final['max_residual'])
    np.testing.assert_array_equal(final['train'],np.arange(n));assert not len(final['valid'])
    model=read(study/'model.json')
    if model['npz_sha256']!=sha(study/'model.npz') or r['model_sha256']!=sha(study/'model.npz') or r['metadata_sha256']!=sha(study/'model.json'):raise ValueError('Final model hash differs')
    index=next(i for i,c in enumerate(final['meta']['candidates']) if c['id']==nominated['id'])
    if (model['classes']!=datasets[nominated['representation']]['classes'] or model['representation']!=nominated['representation']
            or model['gamma']!=final['meta']['candidates'][index]['gamma'] or model['seed']!=0 or model['bias']):
        raise ValueError('Final mapping identity or zero anchoring differs')
    with np.load(study/'model.npz',allow_pickle=False) as a:
        np.testing.assert_array_equal(a['weights'],final['weights'][index]);np.testing.assert_array_equal(a['inverse_rms'],final['inverse'])
    data=datasets[nominated['representation']];clean=np.array([i for i,row in enumerate(rows) if row['noise_level']==0])
    omega=np.random.default_rng(0).standard_normal((len(final['inverse']),128))
    evidence=np.maximum(phi(projection(data,clean,final['inverse'],omega),model['gamma'])@final['weights'][index],0.)
    np.testing.assert_array_equal(phi(np.zeros((1,30,128)),model['gamma'])@final['weights'][index],np.zeros((1,30,k)))
    np.testing.assert_allclose(float(np.quantile(evidence[evidence>0],.95)),model['positive_scale95'],rtol=0,atol=1e-12)
    result=dict(schema='independently_verified_paired_learning_kernel_TRAIN_v1',status='verified',task=p['task'],case=p['case'],case_identity=p['case_identity'],fixed_SNN_conditioned_CV=True,memory_bounded_replay=True,replay_block_images=64,study=str(study.resolve()),
        comparison_sha256=sha(study/'comparison.json'),protocol_sha256=digest,verifier_sha256=sha(__file__),
        contexts_replayed=contexts,normal_equation_fits_checked=contexts*9,max_relative_residual=maximum,
        nested_metrics=r['nested_metrics']['selected'],model_path=str((study/'model.npz').resolve()),model_sha256=sha(study/'model.npz'),
        model_metadata_sha256=sha(study/'model.json'),nominee=stored,zero_input_exact=True,causality='explicit forward accumulation, all30bins',
        test_or_human_labels_used_for_fitting=False,wang_simulated=False,human_fit_accepted=False,
        eligible_for_native_comparison=nominated['noisy_balanced_accuracy']>1/k and min(nominated['noisy_recall'])>0,
        nomination_score_is_development_CV=True,wall_seconds=time.monotonic()-started)
    output.mkdir(parents=True);write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.study,a.output);print(json.dumps({k:r[k] for k in ('status','task','contexts_replayed','wall_seconds')}))
