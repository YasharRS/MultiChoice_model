"""Link delivered Conv3 prefixes, integrated input, 50 ms activity and frozen R10 choices."""
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import argparse
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAT = HERE.parents[1]
sys.path.insert(0,str(CAT))
images = import_module('01_behavior.A40_fit.images')
LEVELS = [68,74,80,86,92]
KEY = ['task','category','replacement_pct']
ROUTES = ['all_match','from_input','from_pool','native_only']
TIE,SILENT = -1,-2


def same(x,y):
    np.testing.assert_allclose(x,y,atol=1e-8,rtol=0)


def mean(a):
    return a.mean() if len(a) else np.nan


def lead(x):
    q = np.sort(x,axis=-1)
    total = x.sum(-1)
    return np.where(total==0,SILENT,np.where(q[...,-1]-q[...,-2]<=1e-12*total,TIE,x.argmax(-1)))


def score(x,y):
    total = x.sum(-1)
    assert (total>0).all()
    return x[np.arange(len(y)),y]/total


def sensory(v,idx,end):
    # Exactly those bins with a positive overlap with [667, end).
    bounds = v.output_ticks
    widths = np.clip(end[:,None]-bounds[:-1],0,np.diff(bounds))
    last = (widths>0).sum(1)-1
    assert last.min()>=0
    dose = np.einsum('nb,nbk->nk',widths/10000,v.rates_hz[idx])
    return last,v.prefix_counts[idx,last],dose


def load(args,task):
    cats,cell,objects,mask,_,df,model,prob = images.load(args.data_dir,task)
    k = len(cats)
    with np.load(args.visual/(task+'.npz')) as z:
        v = SimpleNamespace(**{key:z[key] for key in z.files})
    keys = ['classes','image','repeat','choice','label','noise','commit_ms','time','fixed',
            'widths','scales','event','rel_ms','dose','extra_dose','size','confidence']
    with np.load(args.cache/(task+'.npz')) as z:
        z = SimpleNamespace(**{key:z[key] for key in keys})
    y,c,idx = z.label,z.choice,z.image
    n = len(idx)
    assert n==1800*k and np.array_equal(v.classes,cats) and np.array_equal(cats,z.classes)
    same(v.index,np.arange(n//10))
    same(v.target[idx],y)
    same(v.replacement[idx],z.noise)
    same(5*y+np.searchsorted(LEVELS,z.noise),cell[idx])
    same(np.sort(z.repeat*len(cell)+idx),np.arange(n))
    same(v.new_events.cumsum(1),v.prefix_counts)
    same(v.output_ticks[[0,-1]],[667,5667])
    same((v.rates_hz*(np.diff(v.output_ticks)/1e4)[None,:,None]).cumsum(1),v.cumulative_dose)
    same(z.widths,[20,35,50,100,195])
    same(z.time[[0,24,35]],[66.7,90.7,101.7])
    same(z.rel_ms[[50,150]],[0,100])
    with np.load(images.RELEASE/task/'expected.npz') as expected:
        same(expected['image_indices_0'],idx)
        same(expected['repeat' if k==3 else 'repeat_ids'],z.repeat)
        same(expected['choice'],c)
        same(expected['crossing_time_ms'],z.commit_ms)
    hit = c>=0
    tick = np.rint(np.where(hit,z.commit_ms,566.7)*10).astype(int)
    assert tick[hit].min()>1017
    last,prefix,dose = sensory(v,idx,tick)
    same(dose[hit],z.dose[hit,1])
    same(z.fixed[:,35],z.scales[:,2,0])
    same(z.event[hit,50],z.scales[hit,2,1])
    native = z.scales[:,0 if k==3 else 4,1]
    same(lead(native[hit]),c[hit])
    same(model[idx,z.repeat,0],100*(c==y))
    full = v.cumulative_dose[idx,-1]
    counts = v.prefix_counts[idx,-1]
    same(dose[~hit],full[~hit])
    assert (dose.sum(1)>0).all()
    hc,hp,_ = images.human(df,len(cell),k)
    target_prob = hp[idx,y]
    choice_prob = hp[idx,np.maximum(c,0)]
    choice_prob[~hit] = np.nan
    pooled = np.bincount(cell,weights=hp[np.arange(len(cell)),v.target]*hc)/np.bincount(cell,weights=hc)
    a,b,s = lead(prefix),lead(dose),lead(z.event[:,50])
    group = np.select([~hit,s!=c,b!=c,a!=c],['unresolved','native_only','from_pool','from_input'],'all_match')
    flags = dict(correct=c==y,error=hit&(c!=y),timeout=~hit)
    return SimpleNamespace(task=task,k=k,v=v,z=z,cats=cats,idx=idx,y=y,c=c,hit=hit,tick=tick,last=last,
        prefix=prefix,dose=dose,native=native,full=full,counts=counts,a=a,b=b,s=s,route=group,
        cell=cell[idx],obj=objects[idx],ph=target_prob,pchoice=choice_prob,pool=pooled[cell[idx]],
        flags=flags,post=lead(z.event[:,150]),full_input=lead(full),full_counts=lead(counts))


def groups(d):
    for v in ['all',*LEVELS]:
        for i,cat in enumerate(['all'] if v=='all' else ['all',*d.cats]):
            use = ((d.z.noise==v) if v!='all' else np.ones(len(d.idx),bool)) & ((i==0)|(d.y==i-1))
            yield dict(task=d.task,category=cat,replacement_pct=v),use


def save(out,tables):
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,lineterminator='\n',float_format='%.12g')


def audit_cells(d,meta,m):
    n = len(d.idx)
    assert m.sum()==360
    V,A,W,H = d.refs
    key = tuple(meta.values())
    v,a,w,h = [x.loc[key] for x in (V,A,W,H)]
    same(100*score(d.full[m],d.y[m]).mean(),v.full_target_share_pct)
    same(100*mean(d.pool[m]),h.accuracy_pct_human)
    same(100*mean(d.flags['correct'][m]),h.accuracy_pct_wang)
    same((m&d.flags['timeout']).sum(),h.timeouts)
    same(a.choice_matches,(m&d.hit&(d.b==d.c)).sum())
    same(w.match_at_choice,(m&d.hit&(d.s==d.c)).sum())
    same(w.match_early,(m&d.hit&(lead(d.z.fixed[:,35])==d.c)).sum())
    assert n==d.k*1800


def follow(d,tables,split,both):
    """Frozen post-choice observations on the same error paths at each lag."""
    edges = d.v.output_ticks
    base = np.clip(d.tick[:,None]-edges[:-1],0,np.diff(edges))
    for lag in range(0,101,5):
        widths = np.clip(d.tick[:,None]+lag*10-edges[:-1],0,np.diff(edges))
        x = np.einsum('nb,nbk->nk',(widths-base)/10000,d.v.rates_hz[d.idx])
        pop = lead(d.z.event[:,50+lag])
        fresh,total = lead(x),lead(d.dose+x)
        if lag==100:
            same(x[d.hit],d.z.extra_dose[d.hit,1])
            same(pop[d.hit],d.post[d.hit])
        for name,mask,other in [('count_target',split,both),('count_chosen',both,split)]:
            by_image = np.bincount(d.idx,weights=mask)
            overlap = (by_image>0)&(np.bincount(d.idx,weights=other)>0)
            t = pop==d.y
            u = fresh==d.y
            n = mask.sum()
            def per_image(a):
                return 100*mean(np.bincount(d.idx,weights=mask*t)[a]/by_image[a])
            tables['followup'].append(dict(task=d.task,group=name,lag_ms=lag,paths=n,
                pool_target=(mask&t).sum(),pool_chosen=(mask&(pop==d.c)).sum(),
                total_target=(mask&(total==d.y)).sum(),new_target=(mask&u).sum(),
                new_silent=(mask&(fresh==SILENT)).sum(),pool_and_new_target=(mask&t&u).sum(),
                images=(by_image>0).sum(),image_target_pct=per_image(by_image>0),
                common_images=overlap.sum(),common_target_pct=per_image(overlap)))


def classify(d,tables):
    def ref(path):
        frame = pd.read_csv(CAT/path)
        frame = frame[frame.category!='all'].copy()
        frame['replacement_pct'] = frame.replacement_pct.astype(int)
        return frame.set_index(KEY)
    d.refs = [ref(path) for path in ['05_neural/A37_vision/files/vision_cells.csv',
        '05_neural/A38_transfer/files/exposure_summary.csv','05_neural/A39_wang/files/wang_cells.csv',
        '01_behavior/A40_fit/files/fit_cells.csv']]
    y,c,hit = d.y,d.c,d.hit
    e,good,to = (d.flags[key] for key in ['error','correct','timeout'])
    a,b,s = d.a,d.b,d.s
    # A target-leading count prefix, while the input integrated to that same point favors the chosen rival.
    split = e&(a==y)&(b==c)
    coherent = e&(a==c)&(b==c)
    follow(d,tables,split,coherent)
    current = d.v.rates_hz[d.idx,d.last]
    assert np.all(lead(current)[split & (current.sum(1)>0)]==y[split & (current.sum(1)>0)])
    fixed = {}
    for t,j in [(907,24),(1017,35)]:
        _,count,dose = sensory(d.v,d.idx,np.full(len(c),t))
        if t==1017:
            same(dose,d.z.dose[:,0])
        fixed[t] = (lead(count),lead(dose),lead(d.z.fixed[:,j]))
    fixed[0] = (a,b,s)
    q = d.v.output_ticks
    # First bin in the final uninterrupted target-leading run up to the current delivered bin.
    last_non_target = np.maximum.accumulate(np.where(
        lead(d.v.prefix_counts)[d.idx]!=y[:,None],np.arange(30),-1),axis=1)
    start = last_non_target[np.arange(len(y)),d.last]+1
    age = np.minimum(d.tick,5667)-q[start]
    assert (age[split]>0).all()
    # A direct count of new events equals the fraction of bin weight in the dose integral.
    weights = np.clip(d.tick[:,None]-q[:-1],0,np.diff(q))/np.diff(q)
    mass = weights*d.v.new_events[d.idx].sum(-1)
    dose_by_mass = np.einsum('nb,nbk->nk',mass,d.v.allocation[d.idx])
    same(dose_by_mass/mass.sum(1)[:,None],d.dose/d.dose.sum(1)[:,None])
    recent = (np.arange(30)>=start[:,None])
    recent_mass = (mass*recent).sum(1)/mass.sum(1)
    past_input = (d.tick>5667)
    # Track timing and repeats without giving an unresolved path a choice.
    every = np.bincount(d.idx,weights=hit)
    for meta,m in groups(d):
        if meta['category']!='all':
            audit_cells(d,meta,m)
        n = m.sum()
        error,correct,timeout = (m&mask for mask in [e,good,to])
        covered = error&split
        matched = error&coherent
        rows = dict(**meta,paths=n,images=len(np.unique(d.idx[m])),
            correct=correct.sum(),errors=error.sum(),timeouts=timeout.sum(),
            **{name:(error&(d.route==name)).sum() for name in ROUTES},
            count_matches=(error&(a==c)).sum(),count_target=(error&(a==y)).sum(),
            input_matches=(error&(b==c)).sum(),input_target=(error&(b==y)).sum(),
            pool_matches=(error&(s==c)).sum(),pool_target=(error&(s==y)).sum(),
            early_all_match=(error&np.all(np.stack(fixed[1017])==c,axis=0)).sum(),
            count_target_input_chosen=covered.sum(),count_target_input_chosen_pool_chosen=(covered&(s==c)).sum(),
            split_post_target=(covered&(d.post==y)).sum(),split_full_target=(covered&(d.full_input==y)).sum(),
            errors_full_input_target=(error&(d.full_input==y)).sum(),
            errors_full_count_target=(error&(d.full_counts==y)).sum(),
            errors_post_target=(error&(d.post==y)).sum(),
            rival_input_to_correct=(correct&(b>=0)&(b!=y)).sum(),
            timeout_full_target=(timeout&(d.full_input==y)).sum(),
            timeout_no_resolved_repeat=(timeout&(every[d.idx]==0)).sum(),
            human_pct=100*mean(d.pool[m]),wang_pct=100*mean(good[m]),
            gap_pp=100*(mean(good[m])-mean(d.pool[m])))
        assert sum(rows[name] for name in ROUTES)==error.sum()
        tables['origins_cells' if meta['category']!='all' else 'origins_summary'].append(rows)
        for label,o in [('correct',correct),('error',error)]:
            for instant,(v,inp,pool) in fixed.items():
                out = dict(**meta,outcome=label,cutoff=str(instant/10) if instant else 'choice',paths=o.sum())
                for name,x in [('count',v),('input',inp),('pool',pool)]:
                    out[name+'_chosen'] = (o&(x==c)).sum()
                    out[name+'_target'] = (o&(x==y)).sum()
                    out[name+'_tied'] = (o&(x==TIE)).sum()
                    out[name+'_silent'] = (o&(x==SILENT)).sum()
                out['all_chosen'] = (o&(v==c)&(inp==c)&(pool==c)).sum()
                out['all_target'] = (o&(v==y)&(inp==y)&(pool==y)).sum()
                tables['checkpoints'].append(out)
            if meta['category']=='all':
                for width,pop in zip(d.z.widths,np.moveaxis(d.z.scales[:,:,1],1,0)):
                    l = lead(pop)
                    tables['window_check'].append(dict(**meta,outcome=label,window_ms=width,paths=o.sum(),
                        all_match=(o&(a==c)&(b==c)&(l==c)).sum(),from_input=(o&(a!=c)&(b==c)&(l==c)).sum(),
                        from_pool=(o&(b!=c)&(l==c)).sum(),native_only=(o&(l!=c)).sum()))
        for name,sel in [('count_target',covered),('count_chosen',matched),('other_or_tie',error&(a!=y)&(a!=c)&(b==c)),
                         ('input_not_chosen',error&(b!=c))]:
            tables['rival_history'].append(dict(**meta,group=name,paths=sel.sum(),
                images=len(np.unique(d.idx[sel])),objects=len(np.unique(d.obj[sel])),
                active_bin=(sel&(current.sum(1)>0)&~past_input).sum(),
                beyond_offset=(sel&past_input).sum(),pool_chosen=(sel&(s==c)).sum(),
                target_plus100=(sel&(d.post==y)).sum(),full_input_target=(sel&(d.full_input==y)).sum(),
                human_target_pct=100*mean(d.ph[sel]),human_same_rival_pct=100*mean(d.pchoice[sel]),
                median_crossing_ms=np.median(d.tick[sel])/10 if sel.any() else np.nan,
                median_target_run_ms=np.median(age[sel])/10 if name=='count_target' and sel.any() else np.nan,
                recent_input_pct=100*mean(recent_mass[sel]) if name=='count_target' else np.nan))
        if meta['category']!='all':
            for option,cat in enumerate(d.cats):
                if cat==meta['category']:
                    continue
                u = error&(c==option)
                tables['rivals'].append(dict(**meta,rival=cat,errors=u.sum(),
                    images=len(np.unique(d.idx[u])),count_matches=(u&(a==c)).sum(),
                    input_matches=(u&(b==c)).sum(),pool_matches=(u&(s==c)).sum(),
                    all_match=(u&(d.route=='all_match')).sum(),count_target_input_chosen=(u&split).sum(),
                    human_same_rival_pct=100*mean(d.pchoice[u]),human_target_pct=100*mean(d.ph[u])))
    # Full contingency table for wrong options, retaining ties separately at every stage.
    def state(x):
        return np.select([x==c,x==y,x==TIE,x==SILENT],['chosen','target','tie','silent'],'other')
    events = pd.DataFrame(dict(task=d.task,category=d.cats[y],replacement_pct=d.z.noise,
        counts=state(a),integrated=state(b),pool50=state(s),route=d.route,after100=state(d.post)))
    tables['sequences'].extend(events[e].groupby(list(events.columns)).size().reset_index(name='paths').to_dict('records'))
    print(d.task,'verified A37–A40 and all native winners.',flush=True)


def options():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ['visual','cache','data-dir','out']:
        ap.add_argument('--'+key,type=Path,required=True)
    if not __debug__:
        raise RuntimeError('Enable assertions for trajectory verification.')
    return ap.parse_args()


if __name__=='__main__':
    args = options()
    tables = defaultdict(list)
    for task in ['3class','4class']:
        classify(load(args,task),tables)
    save(args.out,tables)
