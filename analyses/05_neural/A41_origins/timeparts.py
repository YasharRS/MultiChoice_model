"""Account for departure-time discrepancies in the frozen R10 networks."""
import argparse
from collections import defaultdict
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CATALOG = HERE.parents[1]
sys.path.insert(0, str(CATALOG))
images = import_module('01_behavior.A40_fit.images')
A40 = CATALOG/'01_behavior/A40_fit/files'
A39 = HERE.parent/'A39_wang/files'
LEVELS = [68,74,80,86,92]
DRAWS = 4000


def ref(path, task):
    frame = pd.read_csv(path)
    return frame[frame.task==task]


def same(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-6)


def ratio(x,n):
    return np.divide(x,n,out=np.full_like(x,np.nan,dtype=float),where=n>0)


def draw_objects(task, cell, objects):
    # Share the sampled physical objects across images, levels, features and outcomes.
    rng = np.random.default_rng(41030+int(task[0]))
    count = np.zeros((DRAWS,int(objects.max())+1))
    for label in np.unique(cell//5):
        ids = np.unique(objects[cell//5==label])
        assert not count[:,ids].any()
        count[:,ids] = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),DRAWS)
    same(count.sum(1),count.shape[1])
    return np.vstack([np.ones(count.shape[1]),count])


def image_slopes(f,times,cell,objects,weights):
    """Within-condition slopes. Recenter and rescale under every resample."""
    # Each image contributes once per sampled copy of its object.
    size = len(weights)
    p = f.shape[1]
    var = np.zeros((size,p))
    cov = np.zeros((size,p,2))
    den = np.zeros(size)
    for idx in np.unique(cell):
        use = cell==idx
        x,t = f[use],times[use]
        wt = weights[:,objects[use]]
        n = wt.sum(1)
        assert n[0]==len(x)
        # A zero-weight condition contributes no images to this pooled estimate.
        center_wt = np.maximum(1,n)[:,None]
        sx,st = wt@x,wt@t
        var += wt@(x*x)-sx*sx/center_wt
        cov += (wt@(x[:,:,None]*t[:,None,:]).reshape(len(x),-1)).reshape(size,p,2)-(
            (sx/center_wt)[:,:,None]*st[:,None,:])
        den += n
    sd = np.sqrt(np.maximum(var,0)/den[:,None])
    slopes = ratio(cov,(sd*den[:,None])[:,:,None])
    return sd,slopes


def export_slopes(task, cutoff, features, model, human, cell, objects, complete, weights, output):
    total = np.isfinite(model).sum(1)
    times = np.column_stack([human,ratio(np.nansum(model,axis=1),total)])
    f = np.column_stack([v.mean(1) if v.ndim==2 else v for v in features.values()])
    for subset,keep in [('available',total>0),('complete',complete)]:
        sd,slopes = image_slopes(f[keep],times[keep],cell[keep],objects[keep],weights)
        for i,name in enumerate(features):
            vals = slopes[:,i]
            all_three = np.column_stack([vals, vals[:,1]-vals[:,0]])
            lo,hi = np.nanquantile(all_three[1:],[.025,.975],axis=0)
            output['slopes'].append(dict(task=task,through_ms=cutoff/10,subset=subset,feature=name,
                images=keep.sum(),objects=len(np.unique(objects[keep])),sd=sd[0,i],
                human_ms=vals[0,0],human_lower95=lo[0],human_upper95=hi[0],
                wang_ms=vals[0,1],wang_lower95=lo[1],wang_upper95=hi[1],
                gap_ms=all_three[0,2],lower95=lo[2],upper95=hi[2],
                draws=np.isfinite(all_three[1:,2]).sum()))
    # Scheduled input and the human reference are fixed across repeats of each image.
    # Estimate the corresponding association for neural fluctuations alone.
    eligible = total>=2
    paths = np.isfinite(model)&eligible[:,None]
    dt = np.where(paths,model-times[:,1,None],0.)
    for name,x in features.items():
        if x.ndim==1:
            continue
        mean_x = ratio((x*paths).sum(1),total)
        dx = np.where(paths,x-mean_x[:,None],0.)
        same(dx.sum(1),0)
        same(dt.sum(1),0)
        wt = weights[:,objects]
        n = wt@paths.sum(1)
        dev = np.sqrt((wt@(dx*dx).sum(1))/n)
        slopes = ratio(wt@(dt*dx).sum(1),dev*n)
        low,high = np.nanquantile(slopes[1:],[.025,.975])
        output['repeats'].append(dict(task=task,through_ms=cutoff/10,feature=name,
            images=eligible.sum(),paths=paths.sum(),images_variable_time=(
                eligible & (np.max(abs(dt),axis=1)>1e-7)).sum(),sd=dev[0],wang_ms=slopes[0],
            lower95=low,upper95=high,draws=np.isfinite(slopes[1:]).sum()))


def paired_views(task,cats,cell,obj,h,w,complete,weights,output):
    """Compare the same view under two degradation levels, giving categories equal weight."""
    with np.load(images.RELEASE/'reference/aggregate_reference.npz') as ref:
        sources = ref[task+'__source_id']
    keys = []
    for lvl in [0,4]:
        i = np.flatnonzero(cell%5==lvl)
        keys.append(i[np.argsort(sources[i])])
    a,b = keys
    np.testing.assert_array_equal(sources[a],sources[b])
    same(cell[a]//5,cell[b]//5)
    same(obj[a],obj[b])
    assert len(set(sources[a]))==36*len(cats)
    times = ratio(np.nansum(w,axis=1),np.isfinite(w).sum(1))
    for label,eligible in [('available',np.isfinite(times)),('complete',complete)]:
        ok = eligible[a]&eligible[b]
        left,right = a[ok],b[ok]
        values = np.column_stack([h[right]-h[left],times[right]-times[left]])
        strata = []
        for j in range(len(cats)):
            subset = (cell[left]//5)==j
            wt = weights[:,obj[left[subset]]]
            strata.append(ratio(wt@values[subset],wt.sum(1)[:,None]))
        means = np.mean(strata,axis=0)
        diffs = means[:,1]-means[:,0]
        lo,hi = np.nanquantile(diffs[1:],[.025,.975])
        output['paired'].append(dict(task=task,subset=label,view_pairs=len(left),
            objects=len(np.unique(obj[left])),human_change_ms=means[0,0],
            wang_change_ms=means[0,1],gap_change_ms=diffs[0],lower95=lo,upper95=hi,
            draws=np.isfinite(diffs[1:]).sum()))


def run(args, task, output):
    cats,cell,obj,_,_,df,model,_ = images.load(args.data_dir,task)
    k,n = len(cats),len(cell)
    count,_,hh = images.human(df,n,k)
    h = hh[:,1]
    w = model[:,:,1]
    resolved = np.isfinite(w).sum(1)
    complete = (resolved==10)&(count==20)
    opts = ref(A40/'configuration.csv',task).iloc[0]
    reader = ref(A39/'reader_cells.csv',task).set_index(['category','replacement_pct'])
    cells = ref(A40/'fit_cells.csv',task).set_index(['category','replacement_pct'])
    off,orig = opts.departure_offset_ms,opts.origin_ms
    gate,dwell = opts.effective_gate_ms,opts.dwell_ms
    floor = off-orig+gate+dwell
    with np.load(args.cache/(task+'.npz')) as z:
        ids,r = z['image'],z['repeat']
        ix = np.full(w.shape,-1,int)
        ix[ids,r] = np.arange(len(ids))
        assert ix.min()>=0 and len(ids)==n*10
        same(z['label'],cell[ids]//5)
        same(z['noise'],np.array(LEVELS)[cell[ids]%5])
        cross = z['commit_ms'][ix]
        same(cross+off-orig,w)
        assert np.nanmin(cross)>101.7
        same(z['time'][[24,35]],[90.7,101.7])
        sp = z['fixed'][:,[24,35]][ix]
        neural = sp/(int(z['size'])*.05)
        dose = z['dose'][ix,0,:]
    with np.load(args.visual/(task+'.npz')) as z:
        assert np.array_equal(z['classes'],cats)
        same(z['index'],np.arange(n))
        same(z['target'],cell//5)
        same(z['replacement'],np.array(LEVELS)[cell%5])
        rates,events,edges = z['rates_hz'],z['new_events'],z['output_ticks']
        same(edges[[0,-1]],[667,5667])
    assert ((events.sum(-1)>0)==(rates.sum(-1)>0)).all()
    weights = draw_objects(task,cell,obj)
    paired_views(task,cats,cell,obj,h,w,complete,weights,output)
    for j,cutoff in enumerate([907,1017]):
        width = np.clip(cutoff-edges[:-1],0,np.diff(edges))
        drive = (rates*(width[None,:,None]/10000)).sum(1)
        if cutoff==1017:
            same(dose, np.repeat(drive[:,None,:],10,axis=1))
        silent = ((events.sum(-1)==0).cumprod(axis=1)*width).sum(1)/10
        order = np.sort(neural[:,:,j],axis=-1)
        features = dict(initial_silence_ms=silent,conv3_memberships=events[:,width>0,:].sum((1,2)),
                        input_events=drive.sum(1),top_rate_hz=order[:,:,-1],
                        lead_hz=order[:,:,-1]-order[:,:,-2])
        export_slopes(task,cutoff,features,w,h,cell,obj,complete,weights,output)
    rows = []
    for i,name in enumerate(cats):
        for j,lvl in enumerate(LEVELS):
            sel = cell==5*i+j
            s = reader.loc[name,lvl]
            f = cells.loc[name,lvl]
            H = np.average(h[sel],weights=count[sel])
            W = np.nanmean(w[sel])
            rate,gap,retry = s.mean_wait_rate_ms,s.mean_extra_wait_gap_ms,s.mean_retry_delay_ms
            same([H,W,W-H],[f.departure_ms_human,f.departure_ms_wang,f.departure_ms_gap])
            same(floor+rate+gap+retry,W)
            late = cross[sel]>566.7+1e-7
            same(late.sum(),s.after_input)
            tail = np.nanmean(np.maximum(cross[sel]-566.7,0))
            below = max(0,floor-H)
            extra = max(0,W-H)-below
            early = max(0,H-W)
            same(below+extra+early,abs(W-H))
            ids = sel&(resolved>0)
            model_mean = np.nanmean(w[ids],axis=1)
            shared = model_mean-h[ids]
            equal_tail = np.nanmean(np.maximum(cross[ids]-566.7,0),axis=1).mean()
            tail_shift = equal_tail-tail
            rest_shift = model_mean.mean()-W-tail_shift
            human_shift = H-h[ids].mean()
            same(shared.mean(), W-H+human_shift+tail_shift+rest_shift)
            # The change in model mean also equals minus the covariance with response
            # count divided by mean response count over the same matched images.
            rbar = resolved[ids].mean()
            same(model_mean.mean()-W,-np.mean((resolved[ids]-rbar)*model_mean)/rbar)
            full = w[sel&complete].mean(1)-h[sel&complete]
            assert len(full)>0
            rows.append(dict(task=task,category=name,replacement_pct=lvl,paths=sel.sum()*10,
                resolved=int(s.resolved),late_decisions=int(late.sum()),human_trials=count[sel].sum(),
                matched_images=len(shared),complete_images=len(full),
                human_ms=H,wang_ms=W,gap_ms=W-H,departure_offset_ms=off,origin_ms=orig,gate_ms=gate,
                dwell_ms=dwell,floor_ms=floor,rate_ms=rate,extra_gap_ms=gap,retry_ms=retry,
                mae_ms=abs(W-H),minimum_mae_ms=below,excess_late_ms=extra,early_ms=early,
                post_offset_excess_ms=tail,pre_offset_wait_ms=W-floor-tail,
                matched_gap_ms=shared.mean(),matched_abs_cell_gap_ms=abs(shared.mean()),
                matched_human_ms=h[ids].mean(),matched_wang_ms=model_mean.mean(),
                human_reweight_ms=human_shift,wang_pre_offset_reweight_ms=rest_shift,
                wang_post_offset_reweight_ms=tail_shift,
                complete_gap_ms=full.mean(),complete_abs_cell_gap_ms=abs(full.mean())))
    output['cells'].extend(rows)
    frame = pd.DataFrame(rows)
    counts = ['paths','resolved','late_decisions','human_trials','matched_images','complete_images']
    means = [col for col in frame.columns if col.endswith('_ms')]
    summary = []
    for lvl in ['all',*LEVELS]:
        g = frame if lvl=='all' else frame[frame.replacement_pct==lvl]
        summary.append(dict(task=task,replacement_pct=lvl,
            **g[counts].sum().to_dict(),**g[means].mean().to_dict()))
    change = {name:summary[-1][name]-summary[1][name] for name in means}
    reported = ref(A40/'changes.csv',task).query('metric=="departure_ms" and category=="all"').iloc[0]
    same([change['human_ms'],change['wang_ms'],change['gap_ms'],summary[0]['mae_ms']],
         [reported.human_change,reported.wang_change,reported.gap_change,reported.mae])
    summary.append(dict(task=task,replacement_pct='92_minus_68',**change))
    output['summary'].extend(summary)
    print(task, 'matched departure gaps and endpoint changes.',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions for archive checks.')
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['data-dir','visual','cache','out']:
        parser.add_argument('--'+arg,type=Path,required=True)
    args = parser.parse_args()
    output = defaultdict(list)
    for task in ['3class','4class']:
        run(args,task,output)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in output.items():
        pd.DataFrame(rows).to_csv(args.out/f'timeparts_{name}.csv',index=False,
                                  float_format='%.12g',lineterminator='\n')
