"""Post hoc direction check using the paired A42 object, participant and repeat draws."""
from pathlib import Path
from importlib import import_module
import argparse
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
a42 = import_module('04_statistics.A42_stability.sampling')
fit = a42.fit


def samples(task,folder):
    cats,grid,src,_,h,w,*_ = fit.data(folder,task)
    base,gaps,_ = a42.design(task,grid,src,h,w)
    # Restore the two sets of estimates before subtraction so each can change direction.
    names,ids = np.unique([s.split('-')[0] for s in src],return_inverse=True)
    keys = [np.unique(ids[row[0]]) for row in grid]
    rng = np.random.default_rng(675360+len(cats))
    def draw(n):
        return rng.multinomial(n,np.ones(n)/n,size=5000)
    obj = np.zeros((5000,len(names)))
    for k in keys:
        obj[:,k] = draw(len(k))
    ps,rs = draw(len(h)),draw(len(w))
    def means(x,weights,human):
        totals = a42.summaries(x,grid,ids,len(names))
        return a42.estimates(totals,keys,obj,weights,human)[1]
    human,wang = means(h,ps,True),means(w,rs,False)
    fit.same(wang-human,gaps['crossed'])
    h0,w0 = [fit.centers(*fit.stats(x,grid,x is h)) for x in (h,w)]
    fit.same(w0-h0,base)
    shape = (-1,len(cats),5,3)
    return cats,np.concatenate([h0[None],human]).reshape(shape),np.concatenate([w0[None],wang]).reshape(shape)


def sign(x):
    return np.where(abs(x)<=1e-9,0,np.sign(x))


def build(folder,out):
    rows,profiles = [],[]
    for task in ['3class','4class']:
        cats,h,w = samples(task,folder)
        for category,j in [('all',None)]+[(name,i) for i,name in enumerate(cats)]:
            x,y = [np.diff(z.mean(1) if j is None else z[:,j],axis=1) for z in [h,w]]
            signs = np.array([-1,1,-1])
            valid = np.isfinite(x)&np.isfinite(y)
            agree = sign(x)*sign(y)>0
            expected = (sign(x)==signs)&(sign(y)==signs)
            assert valid[0].all() and (sign(x[0])==signs).all()
            for m,metric in enumerate(a42.METRICS):
                for i,(lo,hi) in enumerate(zip([68,74,80,86],[74,80,86,92])):
                    ok = valid[1:,i,m]
                    a,b = x[1:,i,m][ok],y[1:,i,m][ok]
                    obs_h,obs_w = x[0,i,m],y[0,i,m]
                    low,high = np.quantile(b-a,[.025,.975])
                    rows.append(dict(task=task,category=category,metric=metric,unit=fit.UNIT[m],
                         start_pct=lo,end_pct=hi,human_step=obs_h,wang_step=obs_w,
                         difference=obs_w-obs_h,same_direction=bool(agree[0,i,m]),
                         wang_tie=bool(sign(obs_w)==0),valid_draws=int(ok.sum()),
                         human_expected_pct=100*(sign(a)==signs[m]).mean(),
                         wang_expected_pct=100*(sign(b)==signs[m]).mean(),
                         same_direction_pct=100*agree[1:,i,m][ok].mean(),
                         both_expected_pct=100*expected[1:,i,m][ok].mean(),
                         difference_lo95=low,difference_hi95=high))
            for metric,m in [(name,slice(i,i+1)) for i,name in enumerate(a42.METRICS)]+[('all',slice(None))]:
                ok = valid[1:,:,m].all((1,2))
                counts = agree[1:,:,m][ok].sum((1,2))
                exp = expected[1:,:,m][ok].sum((1,2))
                total = valid[0,:,m].size
                low,med,high = np.quantile(counts,[.025,.5,.975],method='inverted_cdf')
                profiles.append(dict(task=task,category=category,metric=metric,steps=total,
                     observed_matches=agree[0,:,m].sum(),valid_draws=ok.sum(),
                     mean_matches=counts.mean(),low=low,median=med,high=high,
                     all_match_pct=100*(counts==total).mean(),all_expected_pct=100*(exp==total).mean()))
    out.mkdir(exist_ok=True,parents=True)
    for name,records in [('adjacent_steps',rows),('direction_support',profiles)]:
        pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False,float_format='%.12g',lineterminator='\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    build(args.data_dir,args.out)
