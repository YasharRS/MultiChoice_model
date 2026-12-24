"""Account for the R10 confidence gap and trace reported errors along the same paths."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAT = HERE.parents[1]
RELEASE = CAT.parent/'publication/r10'
A40 = CAT/'01_behavior/A40_fit/files'
sys.path.insert(0, str(CAT/'01_behavior'))
from A36_human.behavior import load, LEVELS

DRAWS = 10000


def same(a, b):
    np.testing.assert_allclose(a, b, atol=1e-7, rtol=0)


def leader(x):
    """Strict maximum, using A38 relative tolerance for continuous doses."""
    t = np.sort(x,axis=-1)
    return np.where(t[:,-1]-t[:,-2]>x.sum(-1)*1e-12,x.argmax(-1),-1)


def contrast(a,c):
    obs = np.arange(len(c))
    return a[obs,c] - np.where(np.arange(a.shape[1])==c[:,None],-np.inf,a).max(1)


def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)


def units(score,correct):
    """Within a cell return count and sum over valid reports in each outcome."""
    valid = np.isfinite(score)
    masks = np.stack([valid&correct,valid&~correct],axis=-1)
    n = masks.sum(1)
    total = (masks*np.nan_to_num(score)[:,:,None]).sum(1)
    assert (n.sum(1)>0).all()
    return n,total


def components(h,w,weights):
    samples = []
    for i,((count,total),mult) in enumerate(zip([h,w],weights)):
        if i==0:  # Each person contributes one unit of weight per condition.
            den = count.sum(1,keepdims=True)
            count,total = count/den,total/den
        n,s = mult@count,mult@total
        p = n[:,0]/n.sum(1)
        samples.append((p,ratio(s[:,0],n[:,0]),ratio(s[:,1],n[:,1]),s.sum(1)/n.sum(1)))
    (ph,ah,bh,hc),(pw,aw,bw,wc) = samples
    p = (ph+pw)/2
    mix = (pw-ph)*((aw-bw)+(ah-bh))/2
    correct = p*(aw-ah)
    error = (1-p)*(bw-bh)
    complete = np.isfinite(mix)
    same((wc-hc)[complete],(mix+correct+error)[complete])
    return dict(human=hc,wang=wc,gap=wc-hc,human_correct_pct=100*ph,wang_correct_pct=100*pw,
                human_correct_mean=ah,wang_correct_mean=aw,human_error_mean=bh,wang_error_mean=bw,
                mixture=mix,correct_scores=correct,error_scores=error)


def decompose(task,cats,human,model,y,level,c1,rows):
    rng = np.random.default_rng(41030+len(cats))
    mult = [np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=DRAWS)]) for n in [20,10]]
    ref = pd.read_csv(A40/'fit_cells.csv').set_index(['task','category','replacement_pct'])
    grouped = defaultdict(list)
    for i,cat in enumerate(cats):
        for pct in LEVELS:
            ok = (y==i)&(level==pct)
            assert ok.sum()==36
            primary = ref.loc[(task,cat,pct)]
            for name,mask in [('C1',ok&c1),('before_C1',ok)]:
                a,b = [units(v[:,mask],ch[:,mask]==i) for v,ch in (human,model)]
                calc = components(a,b,mult)
                assert all(np.isfinite(x[0]) for x in calc.values())
                if name=='C1':
                    same([calc['human'][0],calc['wang'][0],calc['gap'][0],a[0].sum(),b[0].sum()],
                         [primary.confidence_human,primary.confidence_wang,primary.confidence_gap,
                          primary.human_confidence,primary.wang_confidence])
                counts = dict(eligible_images=mask.sum(),human_reports=a[0].sum(),wang_reports=b[0].sum(),
                              human_errors=a[0][:,1].sum(),wang_errors=b[0][:,1].sum())
                rows['cells'].append(dict(task=task,category=cat,replacement_pct=pct,screen=name,
                                          **counts,**{key:v[0] for key,v in calc.items()}))
                for key in (pct,'all'):
                    grouped[name,key].append((counts,calc))
    for (name,pct),group in grouped.items():
        counts = {key:sum(x[0][key] for x in group) for key in group[0][0]}
        vals = {key:np.mean([x[1][key] for x in group],axis=0) for key in group[0][1]}
        # Never replace a missing outcome mean in a resampled cell.
        valid = np.isfinite(vals['mixture'][1:])
        bounds = {}
        for key in ('gap','mixture','correct_scores','error_scores'):
            draws = vals[key][1:]
            low,high = np.quantile(draws if key=='gap' else draws[valid],[.025,.975])
            bounds[key+'_lo95'],bounds[key+'_hi95'] = low,high
        rows['summary'].append(dict(task=task,replacement_pct=pct,screen=name,cells=len(group),**counts,
            **{key:v[0] for key,v in vals.items()},**bounds,draws=DRAWS,component_draws=valid.sum()))


def task_analysis(args,task,rows):
    k = int(task[0])
    with np.load(RELEASE/'reference/aggregate_reference.npz') as z:
        cats,y,level,c1 = [z[task+'__'+key] for key in ('classes','labels','noise','confidence_C1_mask')]
    people = load(args.data_dir,task,cats)
    i = people.vision_sample_index.to_numpy()
    u = pd.factorize(people.subject_id,sort=True)[0]
    assert (y[i]==pd.Categorical(people.class_name,categories=cats).codes).all()
    assert (level[i]==people.level).all() and (c1[i]==people.valid_C).all()
    hc = np.full((20,len(y)),-1)
    hs = np.full(hc.shape,np.nan)
    hc[u,i] = pd.Categorical(people.choice_class,categories=cats).codes
    hs[u,i] = people.confidence_0_100.to_numpy()
    assert np.array_equal(np.isfinite(hs),hc>=0)
    prob = np.stack([(hc==j).sum(0) for j in range(k)],axis=1)/(hc>=0).sum(0)[:,None]
    with np.load(args.cache/(task+'.npz')) as z:
        img,r,c,ms,score,dose,extra = [z[key] for key in
            ('image','repeat','choice','commit_ms','confidence','dose','extra_dose')]
        t = y[img]
        np.testing.assert_array_equal(t,z['label'])
        np.testing.assert_array_equal(level[img],z['noise'])
        np.testing.assert_array_equal(cats,z['classes'])
        same(z['time'][35],101.7)
        same(z['rel_ms'][[50,-1]],[0,100])
        pool = z['fixed'][:,35]
        at,after = z['event'][:,50],z['event'][:,-1]
        size = int(z['size'])
        objects = z['object']
    same(np.sort(r*len(y)+img),np.arange(10*len(y)))
    with np.load(RELEASE/task/'expected.npz') as z:
        for field,value in [('image_indices_0',img),('choice',c),('crossing_time_ms',ms),
                            ('repeat' if k==3 else 'repeat_ids',r)]:
            same(z[field],value)
        raw = z['confidence_fixed50']
        same(score,np.where(c1[img],raw,np.nan))
    with np.load(args.visual/(task+'.npz')) as z:
        same(z['target'],y)
        same(z['replacement'],level)
        edges,rate,prefix = z['output_ticks'],z['rates_hz'],z['prefix_counts']
        early = np.searchsorted(edges,1017,side='left')-1
        assert early==2 and edges[early]<1017<edges[early+1]
        same(prefix,z['new_events'].cumsum(1))
        conv = prefix[img,early]
        ticks = np.rint(np.nan_to_num(ms)*10).astype(int)
        for j,end in enumerate([np.full(len(c),1017),ticks]):
            width = np.clip(end[:,None]-edges[:-1],0,np.diff(edges))
            same(dose[:,j],np.einsum('ij,ijk->ik',width/10000,rate[img]))
    valid = c>=0
    chosen = np.maximum(c,0)
    gap = contrast(at,chosen)/(.05*size)
    assert np.array_equal(np.isfinite(raw),valid&(gap>0))
    mp = json.loads((RELEASE/'reference/frozen_confidence_maps.json').read_text())[task]
    keep = np.isfinite(raw)
    same(raw[keep],100/(1+np.exp(-(mp['intercept']+mp['slope']*np.log1p(gap[keep])))))
    mc = np.full((10,len(y)),-1)
    ws = np.full(mc.shape,np.nan)
    mc[r,img],ws[r,img] = c,raw
    decompose(task,cats,(hs,hc),(ws,mc),y,level,c1,rows)
    wrong = valid&(c!=t)
    ordered = dict(count_early_chosen=leader(conv)==c,input_early_chosen=leader(dose[:,0])==c,
                   pool_early_chosen=leader(pool)==c,input_choice_chosen=leader(dose[:,1])==c,
                   new_input_target=leader(extra[:,1])==t,target_plus100=leader(after)==t)
    values = dict(crossing_ms=ms,input_margin_at_choice=contrast(dose[:,1],chosen),
                  pool_gap_hz=gap,confidence=raw,human_target_pct=100*prob[img,t],
                  human_choice_pct=100*prob[img,chosen])
    for screen,eligible in [('C1',np.isfinite(score)),('before_C1',keep)]:
        errors = wrong&eligible
        cutoff = np.quantile(raw[errors],.75)
        for pct in ['all',*LEVELS]:
            for i,cat in enumerate(['all'] if pct=='all' else ['all',*cats]):
                group = eligible&((pct=='all')|(level[img]==pct))&((i==0)|(t==i-1))
                e = wrong&group
                subsets = dict(all_error=e,high80_error=e&(raw>=80),below80_error=e&(raw<80),
                     input_match_error=e&ordered['input_choice_chosen'],
                     input_other_error=e&~ordered['input_choice_chosen'],correct=group&(c==t))
                if i==0 and pct=='all':
                    subsets.update(high70_error=e&(raw>=70),high90_error=e&(raw>=90),
                                   upper_quartile_error=e&(raw>=cutoff))
                for name,s in subsets.items():
                    n = s.sum()
                    counts = np.bincount(img[s],minlength=len(y))
                    weights = 1/counts[img[s]]
                    joint = ordered['new_input_target']&ordered['target_plus100']
                    rows['paths'].append(dict(task=task,category=cat,replacement_pct=pct,screen=screen,
                        group=name,paths=n,images=len(np.unique(img[s])),eligible_errors=e.sum(),
                        upper_quartile_cutoff=cutoff,**{key:a[s].sum() for key,a in ordered.items()},
                        target_input_and_plus100=joint[s].sum(),objects=len(np.unique(objects[s])),
                        equal_image_target_plus100_pct=(100*np.average(
                            ordered['target_plus100'][s],weights=weights) if n else np.nan),
                        equal_image_human_target_pct=(np.average(
                            values['human_target_pct'][s],weights=weights) if n else np.nan),
                        **{key:a[s].mean() if n else np.nan for key,a in values.items()}))
    print(task,'verified mapped confidence, C1 and all cell decompositions',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data-dir','visual','cache','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Keep assertions enabled.')
    tables = defaultdict(list)
    for task in ['3class','4class']:
        task_analysis(args,task,tables)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(args.out/f'confidence_{name}.csv',index=False,float_format='%.12g',
                                  lineterminator='\n')
