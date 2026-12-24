"""Sensitivity of the R10 expected input, holding observed choices and clocks fixed."""
import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NEURAL = HERE.parents[1]/'05_neural'
sys.path.insert(0,str(NEURAL/'A38_transfer'))
from transfer import data, leader, LEVELS, RELEASE, replay, save

EARLY = 1017
END = 5667
FACTORS = (.8,.9,1.1,1.2)
BATCH = 12


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)


def load(args,task):
    first,cats,y,level,_,pools,rates = data(args.assets,task)
    sites = np.unique(np.concatenate(pools))
    selected = np.stack([np.isin(sites,pool) for pool in pools],axis=1).astype(np.int16)
    assert selected.sum()==sum(map(len,pools))
    first = first[:,sites]
    with np.load(args.visual/(task+'.npz')) as z:
        np.testing.assert_array_equal(z['classes'],cats)
        same(z['index'],np.arange(len(y)))
        same(z['rates_hz'],rates)
        same(z['target'],y)
        same(z['replacement'],level)
        edges = z['output_ticks']
        events = z['new_events'].astype(np.int16)
        prefix = z['prefix_counts']
        dose = z['cumulative_dose']
    assert edges[0]==667 and edges[-1]==END and len(edges)==31
    with np.load(args.assets/task/'input_capsule.npz') as z:
        same(edges,z['output_tick_edges'])
        same(events,z['unit_first_event_by_bin'])
        gain = float(z['task_output_unit_gain'])*replay.read(RELEASE/task/'protocol.json')['mu0']
    same(events,np.stack([(first==b)@selected for b in range(1,31)],axis=1))
    same(events.cumsum(1),prefix)
    with np.load(args.cache/(task+'.npz')) as z:
        np.testing.assert_array_equal(z['classes'],cats)
        image,rep,c,t,observed = [z[k] for k in ('image','repeat','choice','commit_ms','dose')]
        same(y[image],z['label'])
        same(level[image],z['noise'])
        same(z['widths'][2],50)
        pool = leader(z['scales'][:,2,1])
    with np.load(RELEASE/task/'expected.npz') as z:
        same(image,z['image_indices_0'])
        same(rep,z['repeat' if task=='3class' else 'repeat_ids'])
        same(c,z['choice'])
        same(t,z['crossing_time_ms'])
    same(np.sort(rep*len(y)+image),np.arange(10*len(y)))
    hit = c>=0
    assert np.array_equal(np.isfinite(t),hit)
    ticks = np.rint(t[hit]*10).astype(int)
    assert ticks.min()>EARLY
    return SimpleNamespace(task=task,cats=cats,sites=sites,selected=selected,first=first,
        y=y,level=level,edges=edges,events=events,prefix=prefix,gain=gain,rates=rates,dose=dose,
        image=image[hit],ticks=ticks,c=c[hit],pool=pool[hit],obs=observed[hit])


def schedule(d,x,beta=1.,scale=1.):
    """x is batch by image by bin by option. Every change updates both mass and allocation."""
    prefix = np.cumsum(x,axis=2,dtype=np.int32)
    scores = np.exp(beta*(prefix-prefix.max(-1,keepdims=True)))
    p = scores/scores.sum(-1,keepdims=True)
    mass = (d.gain*scale)*x.sum(-1,keepdims=True)
    rates = mass*p/(np.diff(d.edges)[None,None,:,None]/10000)
    assert rates.min()>=0 and rates.max()/10000<1
    dose = rates*(np.diff(d.edges)[None,None,:,None]/10000)
    same(dose.sum(-1),mass[...,0])
    return SimpleNamespace(prefix=prefix,rates=rates,cum=dose.cumsum(2))


def horizons(d):
    for label in ('early','crossing','full'):
        stop = label=='crossing'
        image = d.image if stop else np.arange(len(d.y))
        end = d.ticks if stop else np.full(len(image),EARLY if label=='early' else END)
        link = np.arange(len(d.c)) if stop else d.image
        yield SimpleNamespace(label=label,image=image,end=end,link=link,y=d.y[image])


def observe(d,s,h,delay=0):
    """Use delivery through the tick just before each observation, with partial bins."""
    ticks = np.minimum(h.end-delay,END)
    assert (ticks>d.edges[0]).all()
    last = np.searchsorted(d.edges,ticks,side='left')-1
    unused = (d.edges[last+1]-ticks)/10000
    dose = s.cum[:,h.image,last]-s.rates[:,h.image,last]*unused[None,:,None]
    # A zero-dose prefix is exactly silent. Round-off at bin boundaries cannot add events.
    assert dose.min()>=-1e-12
    dose = np.maximum(dose,0.)
    prefix = s.prefix[:,h.image,last]
    total = dose.sum(-1)
    assert np.array_equal(total==0,prefix.sum(-1)==0)
    target = dose[:,np.arange(len(h.y)),h.y]
    pct = np.divide(100*target,total,out=np.zeros_like(total),where=total>0)
    return SimpleNamespace(lead=leader(dose),count=leader(prefix),total=total,share=pct,
                           dose=dose,last=last)


def groups(d,h):
    for lv in ['all',*LEVELS]:
        for idx,category in enumerate(['all'] if lv=='all' else ['all',*d.cats]):
            m = (np.ones(len(h.y),bool) if lv=='all' else d.level[h.image]==lv)
            if idx:
                m &= h.y==idx-1
            u = m[h.link]
            e = u&(d.c!=d.y[d.image])
            meta = dict(task=d.task,category=category,replacement_pct=lv,horizon=h.label,
                        n=m.sum(),resolved=u.sum(),errors=e.sum())
            assert e.any() and m.any()
            yield meta,m,u,e


def scenarios(d,base):
    yield 'baseline',1.,base,0
    for factor in FACTORS:
        yield 'sharpness',factor,schedule(d,d.events[None],beta=factor),0
        yield 'gain',factor,schedule(d,d.events[None],scale=factor),0
    for ticks in [10,50,100,167]:
        yield 'delay_ms',ticks/10,base,ticks


def agreement(d,h,x):
    """Agreement with the recorded choice. Error classification applies at crossing only."""
    placed = x.lead[:,h.link]==d.c
    if h.label=='crossing':
        joint = placed&(x.count==d.c)&(d.pool==d.c)
        split = placed&(x.count==h.y)
    else:
        joint = split = None
    return placed,joint,split


def sweep(d,hs,base,tables):
    for name,value,scenario,delay in scenarios(d,base):
        for h in hs:
            x = observe(d,scenario,h,delay)
            ref = h.ref
            if name=='gain':
                same(x.total,ref.total*value)
                same(x.share,ref.share)
                same(x.lead,ref.lead)
            if name=='sharpness':
                same(x.total,ref.total)
            if name=='delay_ms':
                assert np.all(x.total<=ref.total+1e-8)
            match,joint,split = agreement(d,h,x)
            m0 = ref.lead[:,h.link]==d.c
            z,a = x.lead[0],ref.lead[0]
            for info,m,u,e in groups(d,h):
                changed = (a!=z)&m
                flip = changed&(a>=0)&(z>=0)
                active = (z!=-2)&m
                both = active&(a!=-2)
                diff = match[0,u].mean()-m0[0,u].mean()
                tables['visual_sweep'].append(dict(**info,parameter=name,value=value,
                    mean_events=x.total[0,m].mean(),silent=(m&~active).sum(),tied=(m&(z==-1)).sum(),
                    target_leads=(m&(z==h.y)).sum(),changed=changed.sum(),flips=flip.sum(),
                    changed_pct=100*changed.sum()/m.sum(),flip_pct=100*flip.sum()/m.sum(),
                    active_target_share_pct=x.share[0,active].mean() if active.any() else np.nan,
                    paired_active=both.sum(),paired_share_delta_pp=(x.share[0,both]-ref.share[0,both]).mean()
                    if both.any() else np.nan,
                    match_pct=100*match[0,u].mean(),match_delta_pp=100*diff,
                    error_match_pct=100*match[0,e].mean(),
                    all_three_error_pct=100*joint[0,e].mean() if joint is not None else np.nan,
                    split_error_pct=100*split[0,e].mean() if split is not None else np.nan))


def edit_plan(d):
    """Each exclusive site removal also represents the removal of its only membership."""
    site = np.arange(len(d.sites))
    shared = d.selected.sum(1)>1
    owner,option = np.nonzero(d.selected*shared[:,None])
    unit = np.r_[site,owner]
    mask = np.vstack([d.selected,np.eye(len(d.cats),dtype=np.int16)[option]])
    exclusive = np.r_[~shared,np.zeros(len(owner),bool)]
    physical = np.arange(len(unit))<len(site)
    sets = dict(sites=physical,memberships=exclusive|~physical,
                shared_sites=physical&~exclusive,shared_memberships=~physical)
    assert sets['memberships'].sum()==d.selected.sum()
    return unit,mask,sets


def remove(d,unit,mask,hs):
    """Recalculate all bins for each deletion and retain only quantities needed downstream."""
    for h in hs:
        shape = (len(unit),len(h.y))
        h.edits = SimpleNamespace(lead=np.empty(shape,np.int8),count=np.empty(shape,np.int8),
              visible=np.empty(shape,bool),share=np.empty(shape,float))
    for start in range(0,len(unit),BATCH):
        b = slice(start,start+BATCH)
        first = d.first[:,unit[b]].T
        changes = (first[:,:,None]==np.arange(1,31))[:,:,:,None]*mask[b,None,None,:]
        new = d.events[None]-changes
        assert new.min()>=0
        same(new.sum((2,3)),d.events.sum((1,2))[None]-(first>0)*mask[b].sum(-1)[:,None])
        s = schedule(d,new)
        for h in hs:
            x = observe(d,s,h)
            changed = first[:,h.image]
            visible = (changed>0)&(changed<=x.last+1)
            assert np.array_equal(visible,(h.ref.total-x.total)>1e-9)
            assert ((x.lead==h.ref.lead)|visible).all()
            h.edits.lead[b],h.edits.count[b] = x.lead,x.count
            h.edits.visible[b],h.edits.share[b] = visible,x.share


def check_removal(d,hs,unit,mask,sets):
    """Independent histogram and dose calculation for exclusive and shared edits."""
    from scipy.special import softmax
    for group in (sets['sites']&sets['memberships'],sets['shared_sites'],sets['shared_memberships']):
        candidates = np.flatnonzero(group)
        u = candidates[(d.first[:,unit[candidates]]>0).sum(0).argmax()]
        modified = d.selected.copy()
        modified[unit[u]] -= mask[u]
        hist = np.empty_like(d.events)
        for j,m in enumerate(modified.T):
            hist[:,:,j] = np.stack([np.bincount(row,minlength=31)[1:] for row in d.first[:,m>0]])
        prefix = hist.cumsum(1)
        p = softmax(prefix,axis=2)
        mass = d.gain*hist.sum(2)
        for h in hs:
            fraction = np.clip((h.end[:,None]-d.edges[:-1])/np.diff(d.edges),0,1)
            dose = np.einsum('nb,nbk,nb->nk',fraction,p[h.image],mass[h.image])
            same(h.edits.lead[u],leader(dose))
            same(h.edits.count[u],leader(prefix[h.image,(fraction>0).sum(1)-1]))
            total = dose.sum(1)
            target = dose[np.arange(len(h.y)),h.y]
            same(h.edits.share[u],np.divide(100*target,total,out=np.zeros_like(total),where=total>0))


def summarize(d,h,tables,sets):
    x = h.edits
    a = h.ref.lead
    m0 = a[:,h.link]==d.c
    changed = x.lead!=a
    flip = changed&(x.lead>=0)&(a>=0)
    lost = (x.lead==-2)&(a!=-2)
    match,joint,split = agreement(d,h,x)
    for info,m,u,e in groups(d,h):
        visible = x.visible[:,m].sum(1)
        common = (x.lead[:,m]!=-2)&(a[:,m]!=-2)
        assert (common.sum(1)>0).all()
        ds = ((x.share[:,m]-h.ref.share[:,m])*common).sum(1)/common.sum(1)
        pct = 100*match[:,u].mean(1)
        ref_pct = 100*m0[0,u].mean()
        error_match = 100*match[:,e].mean(1)
        for method,selected in sets.items():
            if method.startswith('shared_') and info['replacement_pct']!='all':
                continue
            delta = pct[selected]-ref_pct
            zz = changed[:,m][selected]
            ff = flip[:,m][selected]
            seen = visible[selected]
            silenced = lost[:,m][selected]
            row = dict(**info,deletion=method,edits=selected.sum(),visible_edits=(seen>0).sum(),
                visible_comparisons=seen.sum(),changed_comparisons=zz.sum(),
                conditional_changed_pct=100*zz.sum()/seen.sum() if seen.sum() else np.nan,
                median_changed_pct=100*np.median(zz.mean(1)),max_changed_pct=100*zz.mean(1).max(),
                any_changed=zz.any(0).sum(),any_changed_pct=100*zz.any(0).mean(),
                max_flip_pct=100*ff.mean(1).max(),any_flip=ff.any(0).sum(),
                any_flip_pct=100*ff.any(0).mean(),any_lost_input=silenced.any(0).sum(),
                min_common_active=common.sum(1)[selected].min(),
                max_abs_paired_share_pp=np.abs(ds[selected]).max(),
                baseline_match_pct=ref_pct,min_match_pct=pct[selected].min(),max_match_pct=pct[selected].max(),
                median_abs_match_pp=np.median(abs(delta)),max_abs_match_pp=abs(delta).max(),
                min_error_match_pct=error_match[selected].min(),max_error_match_pct=error_match[selected].max())
            if joint is not None:
                for key,flag in [('all_three',joint),('split',split)]:
                    vals = 100*flag[:,e][selected].mean(1)
                    row['min_'+key+'_error_pct'] = vals.min()
                    row['max_'+key+'_error_pct'] = vals.max()
            assert row['max_changed_pct']<=row['any_changed_pct']+1e-8
            assert row['any_flip']<=row['any_changed'] and row['any_lost_input']<=row['any_changed']
            assert row['changed_comparisons']<=row['visible_comparisons']
            tables['visual_deletions'].append(row)


def check(d,hs,base,tables):
    same(base.rates[0],d.rates)
    same(base.cum[0],d.dose)
    early,cross,full = hs
    same(early.ref.dose[0,d.image],d.obs[:,0])
    same(cross.ref.dose[0],d.obs[:,1])
    same(full.ref.dose[0],d.dose[:,-1])
    for h in hs:
        widths = np.clip(h.end[:,None]-d.edges[:-1],0,np.diff(d.edges))
        exact = np.einsum('nb,nbk->nk',widths/10000,d.rates[h.image])
        same(h.ref.dose[0],exact)
    def previous(path):
        x = pd.read_csv(NEURAL/path)
        return x[x.task==d.task].set_index(['category','replacement_pct']).sort_index()
    a = previous('A38_transfer/files/transfer_cells.csv')
    b = previous('A37_vision/files/vision_cells.csv')
    c = previous('A41_origins/files/origins_cells.csv')
    z = pd.DataFrame(tables['visual_sweep'])
    z = z[(z.task==d.task)&(z.category!='all')&(z.parameter=='baseline')].copy()
    z['replacement_pct'] = z.replacement_pct.astype(int)
    for h in hs:
        f = z[z.horizon==h.label].set_index(['category','replacement_pct']).sort_index()
        assert f.index.equals(a.index) and f.index.equals(b.index) and f.index.equals(c.index)
        same(f.resolved,a.resolved)
        same(f.errors,c.errors)
        if h.label=='early':
            same(f.match_pct,a.early_match_pct)
            same(f.mean_events,a.early_total_events)
            same(f.target_leads,a.early_unique_target)
            same(f.silent,a.early_no_input)
            same(f.tied,a.early_tied)
        if h.label=='full':
            same(f.active_target_share_pct,b.full_target_share_pct)
        if h.label=='crossing':
            same(f.match_pct,a.choice_match_pct)
            same(f.error_match_pct,100*c.input_matches/c.errors)
            same(f.all_three_error_pct,100*c.all_match/c.errors)
            same(f.split_error_pct,100*c.count_target_input_chosen/c.errors)
    tables['visual_checks'].append(dict(task=d.task,sites=len(d.selected),
        shared_sites=(d.selected.sum(1)>1).sum(),memberships=d.selected.sum(),
        images=len(d.y),resolved=len(d.c),timeouts=10*len(d.y)-len(d.c),cells=len(a),
        gain_per_event=d.gain,max_abs_rate_error_hz=abs(base.rates[0]-d.rates).max(),
        max_abs_crossing_dose_error=abs(cross.ref.dose[0]-d.obs[:,1]).max()))


def main(args):
    if not __debug__:
        raise ValueError('Enable assertions.')
    tables = defaultdict(list)
    for task in ['3class','4class']:
        d = load(args,task)
        base = schedule(d,d.events[None])
        hs = list(horizons(d))
        for h in hs:
            h.ref = observe(d,base,h)
        sweep(d,hs,base,tables)
        check(d,hs,base,tables)
        unit,mask,sets = edit_plan(d)
        remove(d,unit,mask,hs)
        check_removal(d,hs,unit,mask,sets)
        for h in hs:
            summarize(d,h,tables,sets)
        print(task,'verified A37, A38 and A41, evaluated',len(unit),'distinct deletions',flush=True)
    save(args.out,tables)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['assets','visual','cache','out']:
        parser.add_argument('--'+key,type=Path,required=True)
    main(parser.parse_args())
