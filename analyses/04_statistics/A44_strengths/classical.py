"""Participant-level Brier contrasts conditional on frozen predictions and images."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f, t, ttest_rel

from primary import LEVELS, fit, individual_brier, load, save


def holm(p):
    p = np.asarray(p)
    assert np.isfinite(p).all() and np.all((p>=0) & (p<=1))
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted


def paired(wang, simple):
    diff = simple-wang
    n = len(diff)
    sd = diff.std(ddof=1)
    assert n == 20 and sd > 0
    se = sd/np.sqrt(n)
    avg = diff.mean()
    half = t.ppf(.975,n-1)*se
    test = ttest_rel(simple,wang)
    fit.same(test.statistic,avg/se)
    fit.same(test.pvalue,2*t.sf(abs(avg/se),n-1))
    return dict(n=n,wang=wang.mean(),accumulator=simple.mean(),advantage=avg,
                sd_difference=sd,low95=avg-half,high95=avg+half,t=test.statistic,
                df=n-1,dz=avg/sd,p_raw=test.pvalue,wang_lower=int((diff>0).sum()))


def interaction(wang, simple):
    """Two within-person factors. A two-model interaction reduces to the
    one-factor repeated-measures ANOVA of each participant's difference curve.
    """
    diff = simple-wang
    n, levels = diff.shape
    rank = levels-1
    row = diff - diff.mean(axis=1,keepdims=True)
    residual = row - row.mean(axis=0)
    ss_effect = n*np.sum(row.mean(axis=0)**2)
    ss_error = np.sum(residual**2)
    stat = (n-1)*ss_effect/ss_error
    cov = residual.T @ residual / (n-1)
    eps = np.trace(cov)**2/(rank*np.sum(cov**2))
    assert 1/rank-1e-8 <= eps <= 1+1e-8
    df1, df2 = rank*eps, rank*(n-1)*eps
    # Independent calculation in the full participant x model x level tensor.
    a = np.stack([wang,simple],axis=1)
    for axis in [1,2]:
        a = a-a.mean(axis=axis,keepdims=True)
    pred = a.mean(axis=0)
    fit.same(n*np.sum(pred**2),ss_effect/2)
    fit.same(np.sum((a-pred)**2),ss_error/2)
    eig = np.linalg.svd(residual,compute_uv=False)**2
    fit.same(eps,eig.sum()**2/(rank*(eig**2).sum()))
    return dict(n=n,F=stat,df1=rank,df2=rank*(n-1),epsilon_GG=eps,gg_df1=df1,gg_df2=df2,
                partial_eta2=ss_effect/(ss_effect+ss_error),
                p_uncorrected=f.sf(stat,rank,rank*(n-1)),p_GG=f.sf(stat,df1,df2))


def scores(h, pred, k, grid):
    loss = individual_brier(h,pred,k)
    # Check a second formula using explicitly coded human and model outcomes.
    codes = [*range(k),-1]
    explicit = sum(((pred==c).mean(0)-(h==c))**2 for c in codes)
    fit.same(loss[h>=0],explicit[h>=0])
    cells = np.nanmean(loss[:,grid],axis=-1)
    assert cells.shape == (20,k,5) and np.isfinite(cells).all()
    return cells.mean(axis=1)


def main(data_dir,archive,out):
    tables = defaultdict(list)
    for k in (3,4):
        task = str(k)+'class'
        _, grid, _, (human, wang, simple), _, _ = load(data_dir,archive,k)
        w, a = [scores(human,m,k,grid) for m in (wang,simple)]
        tables['paired'].append(dict(task=task,**paired(w.mean(1),a.mean(1))))
        tables['interaction'].append(dict(task=task,**interaction(w,a)))
        for j, level in enumerate(LEVELS):
            tables['posthoc'].append(dict(task=task,replacement_pct=level,
                                          **paired(w[:,j],a[:,j])))
    family = tables['paired'] + tables['interaction']
    adjusted = holm([r['p_raw'] if 'p_raw' in r else r['p_GG'] for r in family])
    for rec, p in zip(family,adjusted):
        rec.update(p_holm4=p,reject_holm4=bool(p<.05))
    gate = {r['task']: r['reject_holm4'] for r in tables['interaction']}
    post = tables['posthoc']
    for rec, p in zip(post,holm([r['p_raw'] for r in post])):
        flag = gate[rec['task']]
        rec.update(p_holm10=p,interaction_pass=flag,passes_both=bool(flag and p<.05))
    save(tables,out)
    for name in tables:
        print(name)
        print(pd.DataFrame(tables[name]).round(5).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',required=True,type=Path)
    parser.add_argument('--accumulator',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise ValueError('Enable assertions.')
    main(args.data_dir,args.accumulator,args.out)
