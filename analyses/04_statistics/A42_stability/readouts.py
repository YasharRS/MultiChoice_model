"""Score offline reader perturbations on the same images and paths, without fitting."""
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

from replay_counts import CAT, RELEASE, rules

sys.path.insert(0,str(CAT/'01_behavior'))
from A40_fit import images

FIT = CAT/'01_behavior/A40_fit/files'
METRICS = ['accuracy_pct','departure_ms','confidence']
LEVELS = [68,74,80,86,92]


def check(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-7)


def mean(x):
    return x.mean() if len(x) else np.nan


def lead(a):
    total = a.sum(1)
    s = np.sort(a,axis=1)
    return np.where(s[:,-1]-s[:,-2]>total*1e-12,a.argmax(1),-1)


def auc(correct,score):
    use = np.isfinite(score)
    pos = correct[use]
    n = pos.sum()
    return (rankdata(score[use])[pos].sum()-n*(n+1)/2)/(n*(len(pos)-n))


def controls(task,result,rows):
    k = int(task[0])
    c,t,pre,_ = result
    ref = pd.read_csv(CAT/'05_neural/A39_wang/files/reader_controls.csv')
    ref = ref[ref.task==task].sort_values('repeat')
    bg,pref = c.reshape(10,40)[:,:20],c.reshape(10,40)[:,20:]
    ct = (bg>=0).sum(1)
    valid = (pref>=0).sum(1)
    goal = np.arange(20)%k
    good = pref==goal
    worst = np.stack([good[:,goal==i].mean(1) for i in range(k)]).min(0)
    passed = (ct<=1)&(valid>=10)&(good.mean(1)>1/k)&(worst>0)
    if rows['name']=='original':
        check(ct,ref.background_choices)
        check(valid,ref.preferred_choices)
        check(good.sum(1),ref.preferred_correct)
        check(passed,ref.controls_pass)
    return dict(background_choices=ct.sum(),max_background=ct.max(),preferred_choices=valid.sum(),
                preferred_correct=good.sum(),control_pass_repeats=passed.sum(),pre_controls=pre.sum())


def score_task(task,args,out):
    cats,cells,objects,mask,_,df,model,prob = images.load(args.data_dir,task)
    k,n = len(cats),len(cells)
    _,h,_ = images.human(df,n,k)
    idx = pd.MultiIndex.from_product([cats,LEVELS],names=['category','replacement_pct'])
    def by_cell(path):
        q = pd.read_csv(path)
        return q[q.task==task].set_index(['category','replacement_pct']).loc[idx]
    fit = by_cell(FIT/'fit_cells.csv')
    prior = by_cell(CAT/'05_neural/A41_origins/files/origins_cells.csv')
    base = pd.read_csv(FIT/'fit_summary.csv').query('task==@task').set_index('metric').loc[METRICS]
    humans = fit[[m+'_human' for m in METRICS]].to_numpy()
    old = fit[[m+'_wang' for m in METRICS]].to_numpy()
    delay = pd.read_csv(FIT/'configuration.csv').set_index('task').loc[task,'departure_offset_ms']
    mp = json.loads((RELEASE/'reference/frozen_confidence_maps.json').read_text())[task]
    settings = list(rules(task))
    with np.load(args.local_cache/(task+'.npz')) as z:
        assert json.loads(str(z['settings']))==[asdict(r) for r in settings]
        res,im,rep = z['result'],z['image'],z['repeat']
    check(np.sort(rep*n+im),np.arange(10*n))
    cell = cells[im]
    y = cell//5
    apply = mask[im]
    with np.load(args.visual/(task+'.npz')) as z:
        check(z['target'][im],y)
        check(z['replacement'][im],np.array(LEVELS)[cell%5])
        edges,prefix,rates = [z[key] for key in ('output_ticks','prefix_counts','rates_hz')]
    c0,t0,_,g0 = res[0,:,:10*n]
    hit0 = c0>=0
    order = np.argsort(10*im+rep).reshape(n,10)
    check(np.eye(k+1)[c0.astype(int)][order].mean(1),prob)
    check(np.where(hit0,t0/10-50+delay,np.nan),model[im,rep,1])
    check(100.*(c0==y),model[im,rep,0])
    errors0 = hit0&(c0!=y)
    before = model[im,rep,:].copy()
    before[~apply,2] = np.nan
    summary = {}
    for r,raw in zip(settings,res):
        c,t,pre,g = raw[:,:10*n]
        c,t = c.astype(int),t.astype(int)
        hit = c>=0
        same = hit0&hit
        correct = c==y
        wrong = hit&~correct
        assert np.array_equal(t>=0,hit)
        assert (t[hit]>=round((r.gate_ms+r.dwell_ms)*10)).all() and (t[hit]<=round(r.deadline_ms*10)).all()
        if r.family=='confidence':
            check(c,c0)
            check(t,t0)
        if r.family=='deadline':
            check(t[same],t0[same])
            check(c[same],c0[same])
        shift = np.where(same,(t-t0)/10,np.nan)
        dt = np.where(hit,t/10-50+delay,np.nan)
        q = np.log1p(np.where(g>0,g,np.nan))
        conf = 100*expit(mp['intercept']+mp['slope']*q)
        if r.family=='original':
            check(conf,model[im,rep,2])
        cert = np.where(apply,conf,np.nan)
        valid = np.isfinite(cert)
        c1 = 100*valid[order].sum(0)/mask.sum()
        score = np.column_stack([100.*correct,dt,cert])
        pred = np.eye(k+1)[c][order].mean(1)
        br = 1+(pred**2).sum(1)-2*(pred*h).sum(1)
        if r.family=='original':
            z = pd.read_csv(FIT/'images_choices.csv',dtype={'replacement_pct':str})
            check(br.mean(),z.query('task==@task and category=="all" and replacement_pct=="all"').wang_brier.iloc[0])
        # Re-evaluate A41 at the new stopping time. A changed confidence window
        # does not redefine the common 50 ms diagnostic.
        widths = np.clip(t[:,None]-edges[:-1],0,np.diff(edges))
        dose = np.einsum('nb,nbk->nk',widths/10000,rates[im])
        last = (widths>0).sum(1)-1
        a,b = lead(prefix[im,last]),lead(dose)
        gap50 = g0 if r.family=='confidence' else g
        agreement = wrong&(a==c)&(b==c)&(gap50>0)
        split = wrong&(a==y)&(b==c)
        if r.family=='original':
            check(np.bincount(cell,weights=agreement),prior.all_match)
            check(np.bincount(cell,weights=split),prior.count_target_input_chosen)
        # Preserve the complete accounting of path changes, including all omissions.
        transitions = dict(changed=c!=c0,switched=same&(c!=c0),gained=hit&~hit0,lost=~hit&hit0,
                           to_correct=correct&(c0!=y),from_correct=~correct&(c0==y),
                           time_changed=same&(t!=t0),common=same,timeouts=~hit,
                           errors=wrong,all_match=agreement,count_target_input_chosen=split,
                           before_input=hit&(t<667),C1_defined=valid)
        assert np.array_equal(c!=c0,transitions['switched']|transitions['gained']|transitions['lost'])
        comp = np.zeros_like(old)
        for j,(cat,pct) in enumerate(idx):
            use = cell==j
            assert use.sum()==360
            comp[j] = np.nanmean(score[use],axis=0)
            record = dict(task=task,category=cat,replacement_pct=pct,name=r.name,scope=r.scope,
                          family=r.family,paths=use.sum(),**{key:(v&use).sum() for key,v in transitions.items()},
                          mean_paired_ms=mean(shift[use&same]),brier=br[cells==j].mean())
            for l,m in enumerate(METRICS):
                record.update({m:comp[j,l],m+'_shift':comp[j,l]-old[j,l],m+'_gap':comp[j,l]-humans[j,l]})
            out['readout_cells'].append(record)
            for col in [1,2]:
                x,ynew = before[use,col],score[use,col]
                was,now = np.isfinite(x),np.isfinite(ynew)
                paired = was&now
                assert paired.any()
                lost = x[paired].mean()-x[was].mean()
                within = (ynew[paired]-x[paired]).mean()
                added = ynew[now].mean()-ynew[paired].mean()
                shift_total = ynew[now].mean()-x[was].mean()
                assert abs(lost+within+added-shift_total)<1e-7
                if r.family in ['rate','gap','dwell','gate'] and col==1:
                    # A stricter test cannot move the first success earlier on common paths.
                    delta = (r.threshold_hz-settings[0].threshold_hz+r.gap_hz-settings[0].gap_hz
                             +r.dwell_ms-settings[0].dwell_ms+r.gate_ms-settings[0].gate_ms)
                    assert ((ynew[paired]-x[paired])*delta>=-1e-5).all()
                out['readout_support'].append(dict(task=task,category=cat,replacement_pct=pct,
                    name=r.name,scope=r.scope,metric=METRICS[col],original=was.sum(),current=now.sum(),
                    common=paired.sum(),lost=(was&~now).sum(),gained=(now&~was).sum(),
                    lost_effect=lost,paired_change=within,gained_effect=added,net_shift=shift_total))
        assert np.isfinite(comp).all()
        residual = comp-humans
        mae = np.abs(residual).mean(0)
        if r.family=='original':
            check(comp,old)
            check(mae,base.mae)
        limits = r.limits(k*120)
        item = dict(task=task,**asdict(r),min_top=limits[0],min_gap=limits[1],
                    paths=len(im),**{key:v.sum() for key,v in transitions.items()},
                    changed_pct=100*mean(c!=c0),changed_images=((c!=c0)[order]).any(1).sum(),
                    mean_paired_ms=mean(shift[same]),abs_paired_ms=mean(abs(shift[same])),
                    C1_pct=100*valid.sum()/apply.sum(),min_C1_pct=c1.min(),repeats_C1_ge95=(c1>=95).sum(),
                    brier=br.mean(),auroc2=auc(correct,cert),
                    all_match_pct=100*agreement.sum()/wrong.sum(),split_pct=100*split.sum()/wrong.sum(),
                    original_errors_kept=(errors0&(c==c0)).sum(),
                    pre_data=pre.sum(),**controls(task,raw[:,10*n:],asdict(r)))
        for j,m in enumerate(METRICS):
            gap = residual[:,j].reshape(k,5)
            item[m+'_mae'] = mae[j]
            item[m+'_bias'] = gap.mean()
            item[m+'_max_shift'] = abs(comp[:,j]-old[:,j]).max()
            item[m+'_trend_gap'] = (gap[:,-1]-gap[:,0]).mean()
            item[m+'_margin_ratio'] = mae[j]/base.margin.iloc[j]
        out['readout_summary'].append(item)
        summary[r.name] = (comp,c,t)
        if r.family=='original':
            # Change only the reporting transform, retaining the exact same path set.
            for change,steps in [('offset_ms',[-50,-25,0,25,50]),('intercept',[-.2,-.1,0,.1,.2]),
                                 ('slope_pct',[-20,-10,0,10,20])]:
                for step in steps:
                    j = 1 if change=='offset_ms' else 2
                    value = dt+step if j==1 else 100*expit(mp['intercept']+(step if change=='intercept' else 0)
                                  +mp['slope']*(1+step/100 if change=='slope_pct' else 1)*q)
                    if j==2:
                        value = np.where(apply,value,np.nan)
                        check(auc(correct,value),item['auroc2'])
                    arr = np.array([np.nanmean(value[cell==i]) for i in range(k*5)])
                    gap = arr-humans[:,j]
                    if step==0:
                        check(arr,old[:,j])
                    out['mappings'].append(dict(task=task,parameter=change,step=step,metric=METRICS[j],
                         mae=abs(gap).mean(),bias=gap.mean(),max_shift=abs(arr-old[:,j]).max(),
                         trend_gap=np.diff(gap.reshape(k,5)[:,[0,-1]],axis=1).mean(),
                         high_errors=((value>=80)&wrong).sum() if j==2 else np.nan,
                         auroc2=auc(correct,value) if j==2 else np.nan))
    for r in settings:
        if r.family!='joint':
            continue
        joint,c,t = summary[r.name]
        singles = [summary[tag+f'{int(v)-100:+d}pct'] for tag,v in
                   zip(['window','rate','gap'],r.name.split('_')[1:])]
        additive = old+sum(item[0]-old for item in singles)
        union = np.logical_or.reduce([item[1]!=c0 for item in singles])
        new = (c!=c0)&~union
        unchanged = (c==c0)&union
        row = dict(task=task,name=r.name,changed=(c!=c0).sum(),any_single=union.sum(),
                   joint_only=new.sum(),only_single=unchanged.sum())
        for j,m in enumerate(METRICS):
            row[m+'_nonadditive'] = abs(joint[:,j]-additive[:,j]).mean()
        out['joint_changes'].append(row)
    print(task,'verified original A39 controls, A40 fit and A41 histories for',len(settings),'readouts')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['local-cache','visual','data-dir','out']:
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    tables = defaultdict(list)
    for task in ['3class','4class']:
        score_task(task,args,tables)
    args.out.mkdir(exist_ok=True,parents=True)
    for key,rows in tables.items():
        pd.DataFrame(rows).to_csv(args.out/(key+'.csv'),index=False,lineterminator='\n',float_format='%.12g')
