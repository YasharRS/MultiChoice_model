"""Image-level comparison of two frozen R10 networks with screened human responses.

Compute only aggregate outputs. Use raw trial data in memory to preserve support,
time origin, timeout handling and confidence masks. No model fitting.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RELEASE = ROOT / 'publication/r10'
A06 = HERE.parent / 'A06_r10/files'
A10 = HERE.parents[1] / '03_confidence/A10_images/files'
A25 = HERE.parents[1] / '06_audits/A25_brier/files'
LEVELS = (68, 74, 80, 86, 92)
ENDPOINTS = ('accuracy_pct', 'departure_ms', 'confidence')
DRAWS = 4000
SEED = 40050


def check(a, b, atol=1e-8):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0)


def load(folder, task):
    k = int(task[0])
    with np.load(RELEASE/'reference/aggregate_reference.npz') as z:
        cats, y, pct, source, mask, hc = [z[task+'__'+key] for key in
            ['classes', 'labels', 'noise', 'source_id', 'confidence_C1_mask', 'human_choice']]
    n = len(y)
    cell = y*5 + np.searchsorted(LEVELS, pct)
    check(np.bincount(cell), 36)
    assert len(cats)==k and n==180*k and set(pct)==set(LEVELS)
    obj, group = np.unique([s.split('-')[0] for s in source], return_inverse=True)
    assert len(obj)=={3:29,4:39}[k]
    assert all(len(np.unique(y[group==i]))==1 for i in range(len(obj)))
    fields = ('subject_id vision_sample_index source_id true_label_vision class_name '
              'noise_level choice_class choice_vision correct valid_choice valid_DT '
              'decision_time_s confidence_0_100 valid_C raw_valid_C metadata_source_conflict').split()
    df = pd.read_csv(folder/f'behavioral_{task}_DT3_C1.csv',usecols=fields,
                     float_precision='round_trip', encoding='utf-8-sig')
    assert df.subject_id.nunique()==20 and len(df)=={3:10785,4:14324}[k]
    assert not df.duplicated(['subject_id','vision_sample_index']).any()
    idx = df.vision_sample_index.to_numpy()
    np.testing.assert_array_equal(source[idx],df.source_id)
    np.testing.assert_array_equal(cats[y[idx]],df.class_name)
    np.testing.assert_array_equal(cats[df.choice_vision],df.choice_class)
    check(y[idx],df.true_label_vision)
    check(pct[idx],100*df.noise_level)
    assert df.valid_choice.all() and df.valid_DT.all() and df.raw_valid_C.all()
    assert (mask[idx]==df.valid_C).all() and (df.correct==(y[idx]==df.choice_vision)).all()
    assert df.metadata_source_conflict.sum()=={3:540,4:0}[k]
    assert df.loc[df.metadata_source_conflict,'subject_id'].nunique()==int(k==3)
    p = json.loads((RELEASE/task/'protocol.json').read_text(encoding='utf-8'))
    delay = 1000*p['DT_offset_s' if k==3 else 'fixed_DT_offset_s']
    with np.load(RELEASE/task/'expected.npz') as z:
        image, opt, latency, cross, cert, valid = [z[key] for key in
            ('image_indices_0','choice','neural_latency_ms','crossing_time_ms',
             'confidence_fixed50','confidence_valid_C1')]
        rep = z['repeat' if k==3 else 'repeat_ids']
        assert np.array_equal(z['timeout'],opt<0)
    check(np.sort(rep*n+image),np.arange(n*10))
    assert np.isin(opt,np.arange(-1,k)).all()
    check(latency,cross-50)
    assert np.array_equal(np.isfinite(latency),opt>=0)
    assert np.array_equal(valid,mask[image]&np.isfinite(cert))
    prob = np.zeros((n,k+1))
    np.add.at(prob,(image,np.where(opt<0,k,opt)),1)
    prob /= 10
    check(prob.sum(1),1)
    model = np.full((n,10,3),np.nan)
    model[image,rep] = np.column_stack([100.*(opt==y[image]),latency+delay,cert])
    check(np.mean(model[:,:,0],axis=1),100*prob[np.arange(n),y])
    return cats,cell,group,mask,hc,df,model,prob


def human(df, n, k):
    h = np.zeros((n,k+1))
    idx = df.vision_sample_index.to_numpy()
    np.add.at(h,(idx,df.choice_vision),1)
    count = h.sum(1).astype(int)
    assert count.min()>=17 and count.max()<=20
    raw = np.column_stack([100.*df.correct,1000*df.decision_time_s,df.confidence_0_100])
    assert np.isfinite(raw).all()
    total = np.zeros((n,3))
    np.add.at(total,idx,raw)
    return count,h/count[:,None],total/count[:,None]


def center(a,cell):
    count = np.bincount(cell)
    return a-np.bincount(cell,weights=a)[cell]/count[cell]


def corr(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return np.nan
    return np.corrcoef(x,y)[0,1]


def pair_stats(a,b,cell,centered=False):
    if centered:
        a,b = center(a,cell),center(b,cell)
    # Remove machine-scale differences between analytically tied rates or times.
    x,y = np.round(a,10),np.round(b,10)
    rho = corr(rankdata(x),rankdata(y))
    if np.isfinite(rho):
        check(rho,spearmanr(x,y).statistic)
    return dict(spearman=rho,pearson=corr(a,b),mae=np.abs(a-b).mean(),
                mean_wang_minus_human=np.mean(b-a))


def object_weights(k,cell,group):
    rng = np.random.default_rng(SEED+k)
    g = group.max()+1
    w = np.zeros((DRAWS,g),int)
    for c in range(k):
        objects = np.unique(group[cell//5==c])
        selected = rng.choice(objects,size=(DRAWS,len(objects)))
        np.add.at(w,(np.arange(DRAWS)[:,None],selected),1)
    check(w.sum(1),g)
    return w[:,group]


def boot_rank(a,b,cell,weights):
    """Expand object resamples, recompute means, and rerank at each draw."""
    results = []
    for start in range(0,len(weights),80):
        block = weights[start:start+80]
        n = block.sum(1)
        ends = n.cumsum()
        row = np.repeat(np.arange(len(n)),n)
        col = np.arange(n.sum())-np.repeat(ends-n,n)
        pick = np.repeat(np.tile(np.arange(len(cell)),len(n)),block.ravel())
        group = row*(cell.max()+1)+cell[pick]
        mask = np.arange(n.max())[None,:]<n[:,None]
        size = np.bincount(group)
        def ranks(values,remove_cell):
            v = values[pick]
            if remove_cell:
                v = v-np.bincount(group,weights=v)[group]/size[group]
            padded = np.full(mask.shape,np.inf)
            padded[row,col] = np.round(v,10)
            r = rankdata(padded,axis=1)
            return np.where(mask,r-(n[:,None]+1)/2,0)
        def estimate(remove_cell):
            x,y = ranks(a,remove_cell),ranks(b,remove_cell)
            return (x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
        results.append(np.column_stack((estimate(False),estimate(True))))
    result = np.vstack(results)
    assert np.isfinite(result).all()
    return result


def groups(cats,cell):
    yield 'all','all',np.ones(len(cell),bool)
    for j,v in enumerate(LEVELS):
        yield 'all',v,cell%5==j
        for i,c in enumerate(cats):
            yield c,v,cell==i*5+j


def score_tables(task,cats,cell,weight,prob,h,count,checks,tables):
    k = len(cats)
    def loss(p):
        return 1+(p*p).sum(1)-2*(h*p).sum(1)
    def aggregate(x):
        return np.array([x[cell==i].sum(axis=0) for i in range(k*5)])[cell]
    assigned = (h*prob).sum(1)
    brier = loss(prob)
    uniform = 1-1/k
    variance = 1-(h*h).sum(1)
    lopo = variance*(count/(count-1))**2
    other_images = loss((aggregate(h)-h)/35)
    # Average of all possible alignments, not loss at the mean prediction.
    random = 1+aggregate((prob*prob).sum(1))/36-2*(aggregate(prob)*h).sum(1)/36
    corrected = brier-(1-(prob*prob).sum(1))/9
    check(brier,variance+((prob-h)**2).sum(1))
    check(assigned.sum(),np.einsum('ik,ik->',prob,h))
    complete = prob[:,-1]==0
    prior = checks['scores']['circuit']
    check(brier.mean(),prior['image_Brier'])
    check(corrected.mean(),prior['corrected_Brier'])
    check(brier[complete].mean(),checks['all_decided_image_Brier']['circuit'])
    check(assigned.mean(),checks['choice_agreement_human_circuit'])
    check(h[:,:k].max(1).mean(),checks['avg_human_max_choice_mass'])
    check(prob[:,:k].max(1).mean(),checks['avg_circuit_max_choice_mass'])
    a25 = pd.read_csv(A25/'brier.csv')
    ref = a25[(a25.task==task)&(a25.screen=='DT3')&(a25.schedule=='all')].iloc[0]
    check([count.sum(),np.average(brier,weights=count),np.average(random,weights=count)],
          [ref.trials,ref.model_Brier,ref.within_cell_random_alignment_expected_Brier])
    for category,v,idx in groups(cats,cell):
        def mean(x):
            return np.mean(x[idx])
        def trial(x):
            return np.average(x[idx],weights=count[idx])
        row = dict(task=task,category=category,replacement_pct=v,images=idx.sum(),trials=count[idx].sum(),
            wang_brier=mean(brier),uniform_brier=uniform,human_others_brier=mean(lopo),
            other_images_brier=mean(other_images),random_expected_brier=mean(random),
            corrected_wang_brier=mean(corrected),all_decided_images=(idx&complete).sum(),
            all_decided_brier=brier[idx&complete].mean() if (idx&complete).any() else np.nan,
            human_top_pct=100*mean(h[:,:k].max(1)),wang_top_pct=100*mean(prob[:,:k].max(1)),
            wang_omission_pct=100*mean(prob[:,-1]),mean_assigned_pct=100*mean(assigned),
            human_dispersion=mean(variance),squared_distance=mean(((prob-h)**2).sum(1)),
            trial_wang_brier=trial(brier),trial_random_brier=trial(random),
            trial_wang_minus_random=trial(brier-random))
        tables['choices'].append(row)
    # Resampling includes every view and replacement level belonging to an object.
    for label,values in [('wang_brier',brier),('wang_minus_uniform',brier-uniform),
                         ('wang_minus_human_others',brier-lopo),
                         ('wang_minus_other_images',brier-other_images),
                         ('top_difference_pp',100*(prob[:,:k].max(1)-h[:,:k].max(1)))]:
        sample = (weight@values)/weight.sum(1)
        lo,hi = np.quantile(sample,[.025,.975])
        tables['choice_intervals'].append(dict(task=task,measure=label,estimate=values.mean(),
            lower95=lo,upper95=hi,draws=DRAWS))


def task_tables(folder,task,tables):
    cats,cell,group,mask,hc,df,model,prob = load(folder,task)
    n,k = prob.shape[0],len(cats)
    weight = object_weights(k,cell,group)
    a06 = json.loads((A06/'success-results-20261122.json').read_text(encoding='utf-8'))
    a10 = pd.read_csv(A10/'confidence.csv')
    a25 = json.loads((A25/'comparators.json').read_text(encoding='utf-8'))[task]
    count,h,means = human(df,n,k)
    pooled = np.array([(h[cell==i,:k]*count[cell==i,None]).sum(0)/
                       count[cell==i].sum() for i in range(k*5)])
    check(pooled,hc)
    score_tables(task,cats,cell,weight,prob,h,count,a25,tables)
    if k==3:
        remain = df[~df.metadata_source_conflict]
        reduced_count,reduced_h,reduced_means = human(remain,n,k)
        check(reduced_count,count-1)
        brier = 1+(prob*prob).sum(1)-2*(reduced_h*prob).sum(1)
        earlier = pd.read_csv(A25/'brier.csv')
        ref = earlier[(earlier.task==task)&(earlier.screen=='DT3')&(earlier.schedule=='XLSX_schedule')]
        check(np.average(brier,weights=reduced_count),ref.model_Brier.item())
    for i,endpoint in enumerate(ENDPOINTS):
        x = means[:,i]
        reps = np.isfinite(model[:,:,i]).sum(1)
        y = np.divide(np.nansum(model[:,:,i],axis=1),reps,out=np.full(n,np.nan),where=reps>0)
        eligible = mask.copy() if i==2 else np.ones(n,bool)
        ok = eligible&(reps>0)
        boot = boot_rank(x[ok],y[ok],cell[ok],weight[:,ok])
        # Verify both draw estimators on a directly expanded object resample.
        take = np.repeat(np.flatnonzero(ok),weight[0,ok])
        for j,analysis in enumerate(['raw','centered']):
            check(boot[0,j],pair_stats(x[take],y[take],cell[take],j)['spearman'])
            points = pair_stats(x[ok],y[ok],cell[ok],j)
            lo,hi = np.quantile(boot[:,j],[.025,.975])
            tables['ranks'].append(dict(task=task,endpoint=endpoint,analysis=analysis,
                images=n,eligible_images=eligible.sum(),matched_images=ok.sum(),
                objects=len(np.unique(group[ok])),human_trials=count[ok].sum(),
                paths=reps[ok].sum(),**points,lower95=lo,upper95=hi,draws=DRAWS))
            if i==2:
                old = a06['tasks'][task]['image_associations']
                key = 'human_model_C'+('_centered' if j else '')
                check(points['spearman'],old['correlations'][key]['estimate'])
                check(ok.sum(),old['matched_images'])
        scenarios = [('primary',ok,x,count),('all_people',ok&(count==20),x,count),
                     ('all_repeats',ok&(reps==10),x,count),
                     ('complete_both',ok&(count==20)&(reps==10),x,count)]
        if i==2:
            scenarios.append(('without_C1',reps>0,x,count))
        if k==3:
            scenarios.append(('exclude_conflict_schedule',ok,reduced_means[:,i],reduced_count))
        for scenario,use,values,counts in scenarios:
            raw = pair_stats(values[use],y[use],cell[use])
            cen = pair_stats(values[use],y[use],cell[use],True)
            tables['sensitivity'].append(dict(task=task,endpoint=endpoint,screen=scenario,
                matched_images=use.sum(),conditions=len(np.unique(cell[use])),
                human_trials=counts[use].sum(),paths=reps[use].sum(),raw_spearman=raw['spearman'],
                centered_spearman=cen['spearman'],mae=raw['mae']))
            if i==2 and scenario in ['primary','without_C1']:
                label = 'C1' if scenario=='primary' else scenario
                row = a10[(a10.choices==k)&(a10.image_mask==label)].iloc[0]
                check(use.sum(),row.matched_images_for_correlation)
                check(cen['spearman'],row.centered_image_spearman)
        for cat,v,idx in groups(cats,cell):
            if cat=='all':
                continue
            use = idx&ok
            assert use.sum()>=2
            tables['cells'].append(dict(task=task,category=cat,replacement_pct=v,endpoint=endpoint,
                images=idx.sum(),eligible_images=(idx&eligible).sum(),matched_images=use.sum(),
                complete_images=(use&(count==20)&(reps==10)).sum(),
                human_trials=count[use].sum(),paths=reps[use].sum(),
                human_mean=x[use].mean(),wang_mean=y[use].mean(),
                **pair_stats(x[use],y[use],cell[use])))
        print(task,endpoint,ok.sum(),'matched images',flush=True)


def run(folder,out):
    if not __debug__:
        raise RuntimeError('Enable assertions to check reference results.')
    tables = {key:[] for key in ['ranks','cells','choices','choice_intervals','sensitivity']}
    for task in ('3class','4class'):
        task_tables(folder,task,tables)
    assert len(tables['cells'])==105 and len(tables['ranks'])==12
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(out/f'images_{name}.csv',index=False,
                                  float_format='%.12g',lineterminator='\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    run(args.data_dir,args.out)
