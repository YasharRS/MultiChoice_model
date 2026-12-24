"""Test the stability of the published visual layer associations on reduced grids."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]/'05_neural'


def estimates(frame,labels):
    # Demeaning both factors is exact for these rectangular, equally weighted grids.
    assert (frame.groupby(['category','replacement_pct']).size()==1).all()
    ncat,nlev = frame.category.nunique(),frame.replacement_pct.nunique()
    assert ncat*nlev==len(frame)
    v = frame[labels].to_numpy().reshape(ncat,nlev,-1)
    def center(x):
        z = x-x.mean(0,keepdims=True)-x.mean(1,keepdims=True)+x.mean((0,1),keepdims=True)
        z[:,:,np.max(np.abs(z),axis=(0,1))<1e-12] = 0.
        return z
    ranks = rankdata(v.reshape(len(frame),-1),axis=0).reshape(v.shape)
    def corr(x):
        return pd.DataFrame(x.reshape(len(frame),-1),columns=labels).corr()
    return dict(raw_rank=corr(ranks),raw=corr(v),adjusted=corr(center(v)),adjusted_rank=corr(center(ranks)))


def main(out):
    folder = ROOT/'A37_vision/layers'
    old = pd.read_csv(folder/'associations.csv')
    keys = ['task','category','replacement_pct']
    source = pd.read_csv(folder/'integrated_35.csv').sort_values(keys)
    prior = pd.read_csv(ROOT/'A41_origins/files/integrated_cells.csv').sort_values(keys)
    np.testing.assert_array_equal(source[keys],prior[keys])
    for col in prior.columns.difference(keys):
        np.testing.assert_allclose(source[col],prior[col],atol=1e-6,rtol=1e-8)
    pred = [f'L{i}_{m}' for i in [1,2,3] for m in ['early_pct','active_pct','onset','channels_cv_pct']]
    targets = list(old.outcome.unique())
    labels = list(dict.fromkeys(pred+targets))
    rows = []
    for task,f in source.groupby('task'):
        variants = [('full','all',f)]
        for key in keys[1:]:
            for v in f[key].unique():
                variants.append((key,str(v),f[f[key]!=v]))
        ref = old[old.task==task].set_index(['predictor','outcome'])
        calc = [(kind,value,estimates(sub,labels)) for kind,value,sub in variants]
        for x in pred:
            for y in targets:
                if x.startswith('L3') and y.startswith('L3'):
                    continue
                d = dict(task=task,predictor=x,outcome=y,cells=len(f),published=(x,y) in ref.index)
                for name in calc[0][2]:
                    vals = np.array([a[name].loc[x,y] for _,_,a in calc])
                    vals[np.abs(vals)<1e-12] = 0.
                    d[name] = vals[0]
                    sub = vals[1:]
                    d[name+'_valid'] = int(np.isfinite(sub).sum())
                    d[name+'_min'] = np.nanmin(sub) if np.isfinite(sub).any() else np.nan
                    d[name+'_max'] = np.nanmax(sub) if np.isfinite(sub).any() else np.nan
                    if np.isfinite(vals[0]) and np.isfinite(sub).any():
                        most = 1+np.nanargmax(abs(sub-vals[0]))
                        d[name+'_same_sign'] = int((sub*vals[0]>0).sum()) if vals[0]!=0 else np.nan
                        d[name+'_largest_omit'] = calc[most][1]
                d['omissions'] = len(calc)-1
                if d['published']:
                    previous = ref.loc[(x,y)]
                    np.testing.assert_allclose([d['raw_rank'],d['adjusted']],
                         [previous.spearman,previous.pearson_after_category_and_noise],atol=1e-6,rtol=0)
                rows.append(d)
    results = pd.DataFrame(rows)
    assert len(results)==184 and results.published.sum()==len(old)==128
    out.mkdir(exist_ok=True,parents=True)
    results.to_csv(out/'layer_checks.csv',index=False,lineterminator='\n',float_format='%.12g')
    print('Reproduced 128 layer correlations and evaluated 56 additional Conv3 comparisons.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    main(args.out)
