"""Frozen R10 fit on 35 cells. No fitting, training or simulation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t

HERE = Path(__file__).resolve().parent
CAT = HERE.parents[1]
RELEASE = CAT.parent/'publication/r10'
sys.path.insert(0,str(HERE.parent))
from A36_human.behavior import load, LEVELS, LABELS

KEY = ['task','category','replacement_pct']
UNIT = ['pp','ms','points']


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def same(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-7)


def save(tables,out):
    out.mkdir(exist_ok=True,parents=True)
    for key,rows in tables.items():
        pd.DataFrame(rows).to_csv(out/(key+'.csv'),index=False,float_format='%.12g',lineterminator='\n')


def data(folder,task):
    k = int(task[0])
    with np.load(RELEASE/'reference/aggregate_reference.npz') as z:
        cats,y,levels,sources,mask = [z[task+'__'+name] for name in
            ('classes','labels','noise','source_id','confidence_C1_mask')]
    n = len(y)
    grid = np.lexsort((sources,levels,y)).reshape(k,5,36)
    assert (levels[grid]==np.array(LEVELS)[None,:,None]).all()
    assert (sources[grid]==sources[grid[:,:1]]).all() and mask.dtype==bool
    df = load(folder,task,cats)
    idx = df.vision_sample_index.to_numpy()
    np.testing.assert_array_equal(cats[y[idx]],df.class_name)
    np.testing.assert_array_equal(levels[idx],df.level)
    np.testing.assert_array_equal(mask[idx],df.valid_C)
    hi = pd.factorize(df.subject_id,sort=True)[0]
    h = np.full((20,n,3),np.nan)
    h[hi,idx] = df[list(LABELS)].to_numpy()
    human = np.full((20,n),-2,int)
    human[hi,idx] = pd.Categorical(df.choice_class,categories=cats).codes
    assert ((human>=0).sum(0)>=18).all()
    ref = read(CAT/'01_behavior/A06_r10/files/success-results-20261122.json')['tasks'][task]
    assert list(cats)==ref['classes']
    protocol = read(RELEASE/task/'protocol.json')
    offset = 1000*protocol['DT_offset_s' if k==3 else 'fixed_DT_offset_s']
    same(offset,ref['DT_offset_s']*1000)
    w = np.full((10,n,3),np.nan)
    wang = np.full((10,n),-2,int)
    with np.load(RELEASE/task/'expected.npz') as z:
        r,j,c = [z[key] for key in ('repeat' if k==3 else 'repeat_ids','image_indices_0','choice')]
        assert len(set(zip(r,j)))==len(j)==10*n
        wang[r,j] = c
        assert wang.min()>=-1 and wang.max()<k
        assert np.array_equal(c<0,z['timeout'])
        same(z['neural_latency_ms'],z['crossing_time_ms']-50)
        w[r,j,0] = 100.*(c==y[j])
        w[r,j,1] = offset+z['neural_latency_ms']
        w[r,j,2] = np.where(z['confidence_valid_C1'],z['confidence_fixed50'],np.nan)
        np.testing.assert_array_equal(z['confidence_valid_C1'],np.isfinite(z['confidence_fixed50'])&mask[j])
    assert np.isfinite(w[:,:,1]).sum()==ref['response_paths']
    assert np.isfinite(w[:,:,2]).sum()==ref['confidence_paths']
    return cats,grid,sources,mask,h,w,human,wang,ref,protocol


def stats(x,grid,human=False):
    v = x[:,grid.reshape(-1,36)]
    s,n = np.nansum(v,axis=2),np.isfinite(v).sum(2).astype(float)
    assert n.min()>0
    if human:
        s[:,:,2] /= n[:,:,2]
        n[:,:,2] = 1
    return s,n


def centers(s,n):
    return s.sum(0)/n.sum(0)


def units(s,n):
    return s/n


def sem(x):
    return x.std(0,ddof=1)/np.sqrt(len(x))


def bootstrap(parts,seed,draws):
    s,n = parts
    m = len(s)
    draws_w = np.random.default_rng(seed).multinomial(m,np.full(m,1/m),size=draws)
    return ((draws_w@s.reshape(m,-1))/(draws_w@n.reshape(m,-1))).reshape(draws,-1,3)


def crossed(h,w,grid,sources,seed):
    """Resample objects within category, then observers and native repeats."""
    rng = np.random.default_rng(seed)
    draws = 5000
    weights = []
    for row in grid:
        groups,index = np.unique([s.split('-')[0] for s in sources[row[0]]],return_inverse=True)
        n = len(groups)
        weights.append(rng.multinomial(n,np.full(n,1/n),size=draws)[:,index])
    objects = np.stack(weights,axis=1)

    def sample(x,human):
        n = len(x)
        mult = rng.multinomial(n,np.full(n,1/n),size=draws)
        z = x[:,grid].transpose(1,3,0,2,4)
        result = []
        for i in range(0,draws,100):
            sl = slice(i,i+100)
            s,c = [np.einsum('bkv,kvuld->bukld',objects[sl],a,optimize=True).reshape(100,n,-1)
                   for a in (np.nan_to_num(z),np.isfinite(z).astype(float))]
            if human:
                s[:,:,2::3] /= np.maximum(1,c[:,:,2::3])
                c[:,:,2::3] = c[:,:,2::3]>0
            total = mult[sl,None,:]@s
            den = mult[sl,None,:]@c
            result.append(np.divide(total,den,where=den>0,out=np.full_like(total,np.nan)).reshape(100,-1,3))
        return np.concatenate(result)
    return sample(h,True),sample(w,False)


def comparisons(a,b):
    """Published Welch diagnostic on unit means for the two primary endpoints."""
    def var(z):
        return np.where(np.ptp(z,axis=0)==0,0,z.var(0,ddof=1)/len(z))
    x,y = a[:,:,:2],b[:,:,:2]
    va,vb = var(x),var(y)
    df = (va+vb)**2/(va**2/19+vb**2/9)
    p = (2*t.sf(abs(x.mean(0)-y.mean(0))/np.sqrt(va+vb),df)).ravel()
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return p.reshape(-1,2),adj.reshape(-1,2)


def parts(x):
    """Orthogonal decomposition on the balanced category by replacement grid."""
    grid = x.reshape(-1,5,3)
    mu = grid.mean((0,1),keepdims=True)
    cat = grid.mean(1,keepdims=True)-mu
    level = grid.mean(0,keepdims=True)-mu
    return dict(grand=mu,category=cat,level=level,interaction=grid-mu-cat-level)


def evaluate(task,folder,tables):
    cats,grid,src,c1,h,w,human,wang,ref,protocol = data(folder,task)
    k = len(cats)
    old = read(CAT/'02_timing/A08_departure/files/metrics.json')[task]
    settings = old['bootstrap']
    draws = settings['n']
    hd,wd = stats(h,grid,True),stats(w,grid)
    H,W = centers(*hd),centers(*wd)
    hu,wu = units(*hd),units(*wd)
    for key,x in [('human_accuracy_pp_D_s_C',H),('model_accuracy_pp_D_s_C',W),
                  ('human_participant_SEM',sem(hu)),('model_repeat_SEM',sem(wu))]:
        same(x,np.array([v[key] for v in ref['cells']])*[1,1000,1])
    HB = bootstrap(hd,settings['human_seed'],draws)
    WB = bootstrap(wd,settings['model_seed'],draws)
    diff = W-H
    db = WB-HB
    mae = abs(diff).mean(0)
    eb = abs(db).mean(1)
    margins = np.array(ref['margins_accuracy_pp_D_ms_C'])
    same(margins,old['margin_check']['registered_200draw_recalculated'])
    same(mae,ref['errors_accuracy_pp_D_ms_C'])
    quant = np.quantile(eb,[.025,.95,.975],axis=0)
    same(quant,settings['mae_p025_p95_p975'])
    cross = old['exploratory_crossed_bootstrap']
    a,b = crossed(h,w,grid,src,cross['seed'])
    e_cross = abs(b-a).mean(1)
    valid = np.isfinite(e_cross).sum(0)
    same(valid,cross['valid_draws'])
    qcross = np.nanquantile(e_cross,[.025,.95,.975],axis=0)
    same(qcross,cross['mae_p025_p95_p975'])
    p,adjust = comparisons(hu,wu)
    checks = old['checks']
    same([(p<.05).sum(),(adjust<.05).sum(),adjust.min()],
         [checks['p_below_05'],checks['holm_below_05'],checks['min_holm_p']])
    cond = np.quantile(db,[.025,.975],axis=0)
    crossed_bounds = np.nanquantile(b-a,[.025,.975],axis=0)
    # Approximate simultaneous bands across the 15 or 20 cells of one endpoint.
    sd = db.std(0,ddof=1)
    assert sd.min()>0
    critical = np.quantile(np.max(abs((db-diff)/sd),axis=1),.95,axis=0)
    width = sd*critical
    for idx,(cat,lv) in enumerate((c,l) for c in cats for l in LEVELS):
        meta = dict(task=task,category=cat,replacement_pct=lv)
        i = grid.reshape(-1,36)[idx]
        support = dict(**meta,human_trials=np.isfinite(h[:,i,0]).sum(),human_confidence=np.isfinite(h[:,i,2]).sum(),
            images=36,paths=360,decisions=np.isfinite(w[:,i,1]).sum(),C1_paths=10*c1[i].sum(),
            wang_confidence=np.isfinite(w[:,i,2]).sum())
        support['timeouts'] = 360-support['decisions']
        support['C1_coverage_pct'] = 100*support['wang_confidence']/support['C1_paths']
        for j,key in enumerate(LABELS):
            d = diff[idx,j]
            support.update({key+'_human':H[idx,j],key+'_wang':W[idx,j],key+'_gap':d})
            tables['cell_intervals'].append(dict(**meta,metric=key,unit=UNIT[j],human=H[idx,j],wang=W[idx,j],
                human_sem=sem(hu)[idx,j],wang_sem=sem(wu)[idx,j],gap=d,abs_error=abs(d),
                lower95=cond[0,idx,j],upper95=cond[1,idx,j],sim_lower95=d-width[idx,j],
                sim_upper95=d+width[idx,j],cross_lower95=crossed_bounds[0,idx,j],
                cross_upper95=crossed_bounds[1,idx,j],cross_valid=np.isfinite(a[:,idx,j]-b[:,idx,j]).sum(),
                unit_mean_gap=wu[:,idx,j].mean()-hu[:,idx,j].mean(),
                welch_p=p[idx,j] if j<2 else None,holm_p=adjust[idx,j] if j<2 else None,
                share_absolute_error_pct=100*abs(d)/abs(diff[:,j]).sum()))
        tables['fit_cells'].append(support)
    comp = parts(diff)
    ss = np.mean(diff**2,0)
    same(sum(np.mean(z*z,(0,1)) for z in comp.values()),ss)
    baseline = dict(wang=W,constant=np.broadcast_to(np.median(H,0),H.shape),
        omitted_cell_median=np.stack([np.median(np.delete(H,i,axis=0),0) for i in range(len(H))]),
        other_categories=(np.tile(H.reshape(k,5,3).sum(0),(k,1))-H)/(k-1))
    means = np.stack([np.abs(y-H).mean(0) for y in baseline.values()])
    same(means,[old['benchmarks'][name] for name in ('mae_model','mae_constant',
        'mae_leave_cell_out_median','mae_mean_other_categories_same_noise')])
    for j,key in enumerate(LABELS):
        meta = dict(task=task,metric=key,unit=UNIT[j])
        lo,hi = np.quantile(db[:,:,j].mean(1),[.025,.975])
        x,y = H[:,j],W[:,j]
        r2 = 1-ss[j]/np.var(x)
        same(r2,old['benchmarks']['descriptive_r2_vs_human_mean'][j])
        tables['fit_summary'].append(dict(**meta,role='secondary' if j==2 else 'primary',cells=len(x),
            human=x.mean(),wang=y.mean(),bias=diff[:,j].mean(),bias_lo95=lo,bias_hi95=hi,
            mae=mae[j],rmse=np.sqrt(ss[j]),median_abs=np.median(abs(diff[:,j])),max_abs=max(abs(diff[:,j])),
            pearson=np.corrcoef(x,y)[0,1],spearman=spearmanr(x,y).statistic,r2=r2,
            margin=margins[j],mae_margin_ratio=mae[j]/margins[j],draws=draws,
            low95=quant[0,j],upper_one_sided95=quant[1,j],high95=quant[2,j],
            object_draws=valid[j],object_low95=qcross[0,j],object_upper_one_sided95=qcross[1,j],
            object_high95=qcross[2,j],simultaneous_multiplier=critical[j]))
        for component,z in comp.items():
            tables['residual_components'].append(dict(**meta,component=component,
                rms=np.sqrt(np.mean(z[:,:,j]**2)),squared_error_pct=100*np.mean(z[:,:,j]**2)/ss[j]))
        for method,z in baseline.items():
            tables['benchmarks'].append(dict(**meta,predictor=method,
                mae=np.abs(z[:,j]-x).mean(),difference_vs_wang=np.abs(z[:,j]-x).mean()-mae[j],
                below_reference=np.abs(z[:,j]-x).mean()<=margins[j]))
        for i,lv in enumerate(LEVELS):
            ids = np.arange(i,5*k,5)
            gap = diff[ids,j]
            q = np.quantile(db[:,ids,j].mean(1),[.025,.975])
            tables['profiles'].append(dict(**meta,replacement_pct=lv,human=x[ids].mean(),wang=y[ids].mean(),
                human_sem=sem(hu[:,ids,j].mean(1)),wang_sem=sem(wu[:,ids,j].mean(1)),
                gap=gap.mean(),lower95=q[0],upper95=q[1],mae_categories=abs(gap).mean(),
                cancellation=abs(gap).mean()-abs(gap.mean())))
        for i,cat in enumerate(['all',*cats]):
            left = np.arange(0,5*k,5) if i==0 else np.array([(i-1)*5])
            ids = np.arange(5*k) if i==0 else np.arange((i-1)*5,i*5)
            hchange = (x[left+4]-x[left]).mean()
            wchange = (y[left+4]-y[left]).mean()
            bounds = np.quantile((db[:,left+4,j]-db[:,left,j]).mean(1),[.025,.975])
            if i==0:
                same(bounds,-np.array(settings['change_92_minus_68_human_minus_model_ci'])[::-1,j])
            tables['changes'].append(dict(**meta,category=cat,human_change=hchange,wang_change=wchange,
                gap_change=wchange-hchange,lower95=bounds[0],upper95=bounds[1],
                bias=diff[ids,j].mean(),mae=abs(diff[ids,j]).mean()))
    params = protocol['parameters' if k==3 else 'native_parameters']
    tables['configuration'].append(dict(task=task,**params,mu0=protocol['mu0'],**{a:v for a,v in ref['readout'].items() if a not in ('family','gate_ms')},
        effective_gate_ms=ref['decision_gate_ms'],deadline_ms=ref['decision_deadline_ms'],
        origin_ms=ref['latency_origin_ms'],departure_offset_ms=1000*ref['DT_offset_s'],
        confidence_window_ms=ref['confidence_window_ms'],confidence_slope=ref['confidence_mapping']['slope'],
        confidence_intercept=ref['confidence_mapping']['intercept'],
        formal_task_acceptance=ref['formal_task_acceptance']))
    prev = pd.read_csv(HERE.parent/'A06_r10/files/by_repeat.csv')
    for i in range(10):
        per = abs(wu[i]-H).mean(0)
        decided = np.isfinite(w[i,:,1]).sum()
        valid_count = np.isfinite(w[i,:,2]).sum()
        previous = prev[(prev.k==k)&(prev.model=='Wang')&(prev.repeat==i+1)].iloc[0]
        same([*per,decided,valid_count],[previous.accuracy_MAE_pp,previous.D_MAE_ms,
                                       previous.C_MAE,previous.decided,previous.C1_valid])
        tables['sensitivity'].append(dict(task=task,repeat=i+1,decisions=decided,paths=len(w[i]),
            C1_defined=valid_count,C1_paths=c1.sum(),coverage_pct=100*valid_count/c1.sum(),
            accuracy_mae_pp=per[0],departure_mae_ms=per[1],confidence_mae=per[2]))
    print(task,draws,'fixed-image draws, matched all cells, repeats and both bootstrap audits.',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions for frozen R10 checks.')
    records = defaultdict(list)
    for name in ['3class','4class']:
        evaluate(name,args.data_dir,records)
    save(records,args.out)
