"""Competition, trajectories and persistence on the frozen selective counts."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEVELS = [68,74,80,86,92]


def lead(x):
    """Integer counts. No arbitrary winners on ties."""
    return np.where((x==x.max(-1,keepdims=True)).sum(-1)==1,x.argmax(-1),-1)


def dose_lead(x):
    top = np.sort(x)
    return np.where(x.sum(-1)==0,-2,np.where(
        top[:,-1]-top[:,-2] <= 1e-12*x.sum(-1),-1,x.argmax(-1)))


def split(x,y):
    row = np.arange(len(x))
    by_option = np.moveaxis(x,-1,1)
    best = by_option[row,y]
    other = by_option[np.arange(x.shape[-1])!=y[:,None]].reshape(
        len(x),x.shape[-1]-1,*x.shape[1:-1])
    return best,other.max(1),other.mean(1)


def avg(a):
    return np.mean(a) if len(a) else np.nan


def median(a):
    return np.median(a) if len(a) else np.nan


def stable_runs(leader, steps):
    """First qualifying leader and number of switches between qualifying runs."""
    first = np.full(len(leader),-1)
    last = first.copy()
    changes = np.zeros_like(first)
    run = np.zeros_like(first)
    for i,a in enumerate(leader.T):
        run = np.where(a<0,0,np.where((i>0)&(a==leader[:,i-1]),run+1,1))
        new = run==steps
        first = np.where(new & (first<0),a,first)
        changes += new & (last>=0) & (a!=last)
        last = np.where(new,a,last)
    return first,changes


def fixed_metrics(d,k):
    x = d['fixed'][:,:36]
    hz = x/(d['size']*.05)
    p = d['position'][:,:36]
    y = d['label']
    target,strong,other = split(hz,y)
    share,smax,smean = split(p,y)
    l = lead(x)
    entropy = -(p*np.log(np.maximum(p,1e-30))).sum(-1)/np.log(k)
    assert np.all((entropy>=0)&(entropy<=1.0000001))
    length = np.linalg.norm(np.diff(p[:,::5],axis=1),axis=-1).sum(1)/np.sqrt(2)
    # A18 uses 71.7 to 101.7 in six 5 ms increments for the drift and diffusion.
    margin = share-smean
    diff = np.diff(margin[:,5::5],axis=1)
    order = np.lexsort((d['repeat'],d['image'])).reshape(-1,10)
    assert np.all(d['image'][order]==d['image'][order[:,0:1]])
    diffusion = np.empty(len(y))
    diffusion[order] = (diff[order].var(axis=1,ddof=1).mean(1)/.01)[:,None]
    metrics = dict(target_hz=target, strongest_hz=strong, mean_rival_hz=other,
        gap_hz=target-strong, target_share=share, strongest_share=smax,
        margin=share-smax, mean_margin=margin, entropy=entropy,
        target_leads=(l==y[:,None]), tie=(l<0), top_hz=hz.max(-1))
    paths = dict(length=length, drift_per_s=diff.mean(1)/.005, diffusion_per_s=diffusion)
    return metrics,paths,l


def check_earlier(task, level, m, path):
    old = HERE.parent/'A18_dynamics/files'
    trace = pd.read_csv(old/'time_course.csv')
    drift = pd.read_csv(old/'drift_summary.csv')
    geo = pd.read_csv(HERE.parent/'A19_geometry/files/geometry_summary.csv')
    for v in LEVELS:
        sel = level==v
        t = trace[(trace.task==task)&(trace.noise==v)&(trace.time_ms<=101.7)]
        np.testing.assert_allclose(m['mean_margin'][sel,::5].mean(0),t.mean_margin,atol=1e-10,rtol=0)
        for name in ['drift','diffusion']:
            row = drift[(drift.task==task)&(drift.noise==v)&(drift.lag_ms==5)&(drift.metric==name)]
            np.testing.assert_allclose(path[name+'_per_s'][sel].mean(),row['mean'].item(),atol=1e-9,rtol=0)
        row = geo[(geo.task==task)&(geo.noise==v)&(geo.grouping=='noise')&
                  (geo.metric=='path_length')&(geo.sample_step_ms==5)]
        np.testing.assert_allclose(path['length'][sel].mean(),row['mean'].item(),atol=1e-9,rtol=0)


def intervals(task,d,features,tables):
    """Paired 92 minus 68. Keep all images, repeat trajectories and levels for each object."""
    cats = d['classes']
    objects,group = np.unique(d['object'],return_inverse=True)
    g = len(objects)
    rng = np.random.default_rng(39010+len(cats))
    weights = np.zeros((10000,g))
    for i in range(len(cats)):
        ids = np.unique(group[d['label']==i])
        draws = rng.choice(ids,(10000,len(ids)))
        np.add.at(weights,(np.arange(len(weights))[:,None],draws),1)
    assert (weights.sum(1)==g).all()
    for key,x in features.items():
        values = []
        for v in [68,92]:
            ok = d['noise']==v
            n = np.bincount(group[ok])
            values.append(np.bincount(group[ok],weights=x[ok])/n)
        shift = values[1]-values[0]
        boot = weights@shift/g
        lo,hi = np.quantile(boot,[.025,.975])
        leave = (shift.sum()-shift)/(g-1)
        tables['object_changes'].append(dict(task=task,metric=key,objects=g,
            mean68=values[0].mean(),mean92=values[1].mean(),change=shift.mean(),
            lower95=lo,upper95=hi,omit_min=leave.min(),omit_max=leave.max()))


def relation(task,d,lead_early,tables):
    """Pathwise comparisons of fixed input, neural leader and eventual choice."""
    c = d['choice']
    y = d['label']
    hit = c>=0
    x = d['scales']
    for j,name in enumerate(['101.7','crossing']):
        inp = dose_lead(d['dose'][:,j])
        for i,w in enumerate(d['widths']):
            l = lead(x[:,i,j])
            for v in [0]+LEVELS:
                use = hit & ((v==0)|(d['noise']==v))
                agree = use & (inp>=0) & (inp==l)
                differ = use & (inp>=0) & (l>=0) & (inp!=l)
                tables['alignment'].append(dict(task=task,replacement_pct=v or 'all',time=name,
                    window_ms=w,resolved=use.sum(),ties=(use&(l<0)).sum(),
                    pool_matches=(use&(l==c)).sum(),pool_agreement_pct=100*avg(l[use]==c[use]),
                    input_matches=(use&(inp==c)).sum(),input_pool_same=agree.sum(),
                    both_match=(agree&(l==c)).sum(),input_pool_differ=differ.sum(),
                    follows_input=(differ&(inp==c)).sum(),follows_pool=(differ&(l==c)).sum(),
                    follows_other=(differ&(l!=c)&(inp!=c)).sum()))
    early = dose_lead(d['dose'][:,0])
    rows = pd.DataFrame(dict(task=task,category=d['classes'][y],replacement_pct=d['noise'],
        input_state=np.select([early==-2,early==-1,early==y],['silent','tie','target'],'rival'),
        pool_state=np.select([lead_early<0,lead_early==y],['tie','target'],'rival'),
        inputs_agree=(early>=0)&(early==lead_early),correct=(c==y),error=hit&(c!=y),
        timeout=~hit,choice_matches_input=hit&(early==c),choice_matches_pool=hit&(lead_early==c)))
    groups = list(rows.columns[:6])
    counts = rows.groupby(groups,as_index=False).sum()
    counts['paths'] = counts.correct+counts.error+counts.timeout
    tables['transitions'].extend(counts.to_dict('records'))


def task_tables(cache,task,tables):
    with np.load(cache/(task+'.npz')) as z:
        d = {key:z[key] for key in z.files if key!='total_hz'}
    y,c,level,cats = (d[key] for key in ['label','choice','noise','classes'])
    k = len(cats)
    good = c==y
    hit = c>=0
    err = hit & ~good
    outcomes = {'all':np.ones(len(c),bool),'correct':good,'error':err,'timeout':~hit}
    m,path,early = fixed_metrics(d,k)
    check_earlier(task,level,m,path)
    intervals(task,d,dict(**{name:values[:,-1] for name,values in m.items()},**path),tables)
    relation(task,d,early[:,-1],tables)
    first,switch = stable_runs(early,5)
    scale = d['size']*.05
    ev = d['event']
    rel = d['rel_ms']
    chosen,unchosen,_ = split(ev/scale,np.maximum(0,c))
    target,rival,_ = split(ev/scale,y)
    el = lead(ev)
    matches = el==c[:,None]
    # Duration is the span of 1 ms samples, censored at 50 ms before crossing.
    final = matches[:,50]&hit
    span = np.maximum(0,np.cumprod(matches[:,50::-1],axis=1).sum(1)-1)
    late = d['late']
    ll = lead(late)
    high = late.max(-1)/scale
    top = np.sort(late,axis=-1)
    gap = (top[:,:,-1]-top[:,:,-2])/scale
    for v in [0]+LEVELS:
        sel = (level==v)|(v==0)
        base = dict(task=task,replacement_pct=v or 'all')
        for outcome,subset in outcomes.items():
            use = subset&sel
            if not use.any():
                continue
            info = dict(**base,outcome=outcome,paths=use.sum())
            series = {name:at[use].copy().mean(0) for name,at in m.items()}
            for j in range(36):
                tables['onset'].append(dict(**info,time_ms=d['time'][j],
                    **{name:x[j] for name,x in series.items()}))
            for j,t in enumerate(d['late_ms']):
                prior = use & (ll[:,0]>=0)
                resolved = use & hit & (d['commit_ms']<=t+1e-8)
                tables['persistence'].append(dict(**info,time_ms=t,
                    unique_at_offset=prior.sum(),same_leader=(prior&(ll[:,0]==ll[:,j])).sum(),
                    resolved_by_time=resolved.sum(),choice_leads=(resolved&(ll[:,j]==c)).sum(),
                    top_hz=avg(high[use,j]),gap_hz=avg(gap[use,j]),ties=(use&(ll[:,j]<0)).sum(),
                    **{f'gap_above_{h}hz':(use&(gap[:,j]>h)).sum() for h in [5,10,15]}))
            resolved = use&hit
            if not resolved.any():
                continue
            for j,t in enumerate(rel):
                tables['aligned'].append(dict(**base,outcome=outcome,paths=resolved.sum(),
                    relative_ms=t,chosen_hz=avg(chosen[resolved,j]),strongest_unchosen_hz=avg(unchosen[resolved,j]),
                    target_hz=avg(target[resolved,j]),strongest_rival_hz=avg(rival[resolved,j]),
                    choice_leads_pct=100*avg(matches[resolved,j]),ties=(resolved&(el[:,j]<0)).sum(),
                    before_input=(resolved&(d['commit_ms']+t<66.7-1e-8)).sum(),
                    after_input=(resolved&(d['commit_ms']+t>566.7+1e-8)).sum()))
        for step in [1,3,5,10]:
            a,s = stable_runs(early,step)
            ok = sel&(a>=0)
            resolved = ok&hit
            tables['runs'].append(dict(**base,min_samples=step,paths=sel.sum(),qualified=ok.sum(),
                changed=(ok&(s>0)).sum(),multiple=(ok&(s>1)).sum(),first_target=(ok&(a==y)).sum(),
                resolved_qualified=resolved.sum(),first_matches=(resolved&(a==c)).sum()))
        for cat in range(-1,k) if v else [-1]:
            use = sel & ((cat<0)|(cat==y))
            chosen_set = use & hit
            supported = use & final
            start = early[:,-1]
            opp = (start>=0)&(start!=y)
            t = d['commit_ms'][chosen_set]
            info = dict(**base,category=cats[cat] if cat>=0 else 'all',images=len(np.unique(d['image'][use])),
                paths=use.sum(),correct=(use&good).sum(),error=(use&err).sum(),timeout=(use&~hit).sum(),
                resolved=chosen_set.sum(),median_crossing_ms=median(t),
                **{name:avg(x[use,-1]) for name,x in m.items() if name not in ('target_leads','tie')},
                **{name:avg(x[use]) for name,x in path.items()},
                early_target=(use&(start==y)).sum(),early_rival=(use&opp).sum(),early_tie=(use&(start<0)).sum(),
                target_to_error=(use&err&(start==y)).sum(),rival_to_correct=(use&good&opp).sum(),
                qualified=(use&(first>=0)).sum(),switched=(use&(switch>0)).sum(),
                match_early=(chosen_set&(c==start)).sum(),match_at_choice=supported.sum(),
                median_lead_span_ms=median(span[supported]),span_at_least_10=(supported&(span>=10)).sum(),
                span_at_least_25=(supported&(span>=25)).sum(),span_at_least_50=(supported&(span>=50)).sum(),
                chosen_hz_at_choice=avg(chosen[chosen_set,50]),competitor_hz_at_choice=avg(unchosen[chosen_set,50]),
                match_plus100=(chosen_set&matches[:,-1]).sum(),match_last=(chosen_set&(ll[:,-1]==c)).sum(),
                final_gap_over10=(use&(gap[:,-1]>10)).sum())
            tables['wang_cells' if cat>=0 else 'summary'].append(info)
    # Compare agreement with the target and with named wrong alternatives.
    for cat in range(k):
        for v in LEVELS:
            use = (y==cat)&(level==v)
            for alt in range(k):
                sub = use & (c==alt)
                tables['options'].append(dict(task=task,category=cats[cat],replacement_pct=v,
                    option=cats[alt],paths=use.sum(),early_hz=avg(d['fixed'][use,35,alt]/scale),
                    early_leads=(use&(early[:,-1]==alt)).sum(),choices=sub.sum(),
                    lead_then_chosen=(sub&(early[:,-1]==alt)).sum(),
                    hz_at_selection=avg(ev[sub,50,alt]/scale),target_hz_at_selection=avg(target[sub,50]),
                    strongest_other_hz_at_selection=avg(unchosen[sub,50])))
    print(task,'matched A18 and A19, computed all conditions',flush=True)


def main(cache,out):
    if not __debug__:
        raise RuntimeError('Enable assertions for reference checks.')
    tables = defaultdict(list)
    for task in ['3class','4class']:
        task_tables(cache,task,tables)
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.12g',lineterminator='\n')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args = ap.parse_args()
    main(args.cache,args.out)
