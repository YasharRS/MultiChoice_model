"""Compare activity before and after a frozen choice. No retrospective relabeling."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from dynamics import lead, split, dose_lead, LEVELS, avg


def analyze(cache,task,tables):
    with np.load(cache/(task+'.npz')) as z:
        d = {key:z[key] for key in ('classes','size','choice','noise','label','commit_ms',
                                   'dose','extra_dose','event','late','fixed','time','repeat','image')}
    c,y,ms = d['choice'],d['label'],d['commit_ms']
    scale = d['size']*.05
    t = d['time'][::5]
    fixed = d['fixed'][:,::5]
    target,strong,rest = split(fixed/scale,y)
    fl = lead(fixed)
    el = lead(d['event'])
    onset = fl[:,7]
    at,post = el[:,50],el[:,-1]
    assert d['dose'].shape[1]==3
    early,stop,later = [dose_lead(d['dose'][:,j]) for j in range(3)]
    add = d['dose'][:,2]-d['dose'][:,1]
    assert (add>=-1e-10).all()
    extra = dose_lead(d['extra_dose'][:,1])
    ll = lead(d['late'])
    ss = np.sort(d['late'],axis=-1)
    gap = (ss[:,:,-1]-ss[:,:,-2])/scale
    chosen = c>=0
    for v in [0]+LEVELS:
        use = (v==0)|(d['noise']==v)
        for j,time in enumerate(t):
            decided = use & (ms<=time+1e-8)
            pending = use & ~decided
            tables['presentation'].append(dict(task=task,replacement_pct=v or 'all',time_ms=time,
                paths=use.sum(),decided=decided.sum(),pending=pending.sum(),
                target_hz=avg(target[use,j]),strongest_hz=avg(strong[use,j]),mean_rival_hz=avg(rest[use,j]),
                target_leads=(use&(fl[:,j]==y)).sum(),ties=(use&(fl[:,j]<0)).sum(),
                choice_leads=(decided&(fl[:,j]==c)).sum(),
                pending_target_hz=avg(target[pending,j]),pending_strongest_hz=avg(strong[pending,j])))
        for h in [5,10,15]:
            strong_offset = use & (gap[:,0]>h)
            strong_end = use & (gap[:,-1]>h)
            retained = strong_offset & strong_end & (ll[:,0]==ll[:,-1])
            tables['retention'].append(dict(task=task,replacement_pct=v or 'all',gap_cutoff_hz=h,
                paths=use.sum(),strong_offset=strong_offset.sum(),strong_end=strong_end.sum(),
                same_both=retained.sum(),different_both=(strong_offset&strong_end&~retained).sum(),
                lost=(strong_offset&~strong_end).sum(),gained=(~strong_offset&strong_end).sum(),
                same_all_samples=(strong_offset & (ll==ll[:,0:1]).all(1)&(gap>h).all(1)).sum(),
                end_choice=(strong_end & (ll[:,-1]==c)).sum(),end_target=(strong_end & (ll[:,-1]==y)).sum()))
        for j,delay in enumerate([50,100]):
            dose = d['extra_dose'][:,j]
            drive = dose_lead(dose)
            signed = split(dose,y)
            pool = el[:,50+delay]
            errors = use & chosen & (c!=y) & (at==c)
            img = d['image']
            target_set = set(img[errors&(drive==y)])
            remainder = set(img[errors&(drive!=y)])
            for group,mask in [('target',drive==y),('chosen',drive==c),
                               ('other',(drive>=0)&(drive!=y)&(drive!=c)),
                               ('tie',drive==-1),('silent',drive==-2)]:
                pairs = errors&mask
                gap_input = (signed[0]-signed[1])[pairs]
                tables['error_input'].append(dict(task=task,replacement_pct=v or 'all',delay_ms=delay,
                    input_leader=group,paths=pairs.sum(),
                    target_input_images=len(target_set),remaining_images=len(remainder),
                    shared_images=len(target_set&remainder),images=len(np.unique(d['image'][pairs])),
                    target_leads=(pairs&(pool==y)).sum(),choice_leads=(pairs&(pool==c)).sum(),
                    other_leads=(pairs&(pool>=0)&(pool!=y)&(pool!=c)).sum(),ties=(pairs&(pool<0)).sum(),
                    mean_target_advantage=avg(gap_input),
                    median_target_advantage=np.median(gap_input) if pairs.any() else np.nan))
        for cat in (range(-1,len(d['classes'])) if v else [-1]):
            group = use & ((cat<0)|(y==cat))
            for result,subset in [('correct',c==y),('error',chosen&(c!=y))]:
                m = group&subset
                if not m.any():
                    continue
                follow = m & (at==c)
                to_target = follow & (post==y)
                # The leading pool was a rival at 101.7 ms. Keep ties separate.
                rival = m & (onset>=0)&(onset!=y)
                triple = rival & (early>=0)&(early!=y)
                tables['followup'].append(dict(task=task,replacement_pct=v or 'all',
                    category=d['classes'][cat] if cat>=0 else 'all',outcome=result,
                    paths=m.sum(),early_pool_rival=rival.sum(),
                    early_pool_rival_input_target_by_choice=(rival&(stop==y)).sum(),
                    early_both_rival=triple.sum(),
                    early_both_rival_input_target_by_choice=(triple&(stop==y)).sum(),
                    choice_leads_at_choice=follow.sum(),choice_leads_plus100=(m&(post==c)).sum(),
                    target_leads_plus100=(m&(post==y)).sum(),ties_plus100=(m&(post<0)).sum(),
                    chosen_then_target=to_target.sum(),chosen_then_target_new_target_input=(to_target&(extra==y)).sum(),
                    chosen_then_target_cumulative_target_input=(to_target&(later==y)).sum(),
                    chosen_then_target_no_new_input=(to_target&(extra==-2)).sum(),
                    choice_leads_last=(m&(ll[:,-1]==c)).sum(),target_leads_last=(m&(ll[:,-1]==y)).sum(),
                    last_ties=(m&(ll[:,-1]<0)).sum(),last_gap_over10=(m&(gap[:,-1]>10)).sum()))
    rng = np.random.default_rng(39100+len(d['classes']))
    draws = rng.integers(0,10,(10000,10))
    for outcome,sel in [('correct',c==y),('error',chosen&(c!=y))]:
        for moment,leaders in [('early',onset),('choice',at),('plus100',post),('last',ll[:,-1])]:
            den = np.bincount(d['repeat'][sel],minlength=10)
            for option,ref in [('chosen',c),('target',y)]:
                num = np.bincount(d['repeat'][sel&(leaders==ref)],minlength=10)
                boot = 100*num[draws].sum(1)/den[draws].sum(1)
                lo,hi = np.quantile(boot,[.025,.975])
                tables['outcomes'].append(dict(task=task,outcome=outcome,moment=moment,option=option,
                    paths=den.sum(),leads=num.sum(),percent=100*num.sum()/den.sum(),lower95=lo,upper95=hi))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args = ap.parse_args()
    tables = {key:[] for key in ['presentation','retention','followup','outcomes','error_input']}
    for task in ['3class','4class']:
        analyze(args.cache,task,tables)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(args.out/(name+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
