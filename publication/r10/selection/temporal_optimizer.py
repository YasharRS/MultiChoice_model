"""Discrete membership search: unit events, causal Softmax, no fitted unit weights.

Temporal terms are source diagnostics, NOT measured human prefix targets and NOT
native confidence. Only the whole-presentation source share uses human targets.
Final selection requires fresh native Poisson circuit evaluation.
"""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
from pathlib import Path
import json, time
import numpy as np

HERE = Path(__file__).resolve().parent
TIMES=np.array([100.,116.7,130.])
EDGES=np.rint(np.linspace(50.,550.,31)/.1).astype(int)+167

def read_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def load_data(first_bins):
    meta=read_npz(first_bins)
    ref=read_npz(HERE.parent/'reference/aggregate_reference.npz')
    labels=ref['3class__labels'];noise=ref['3class__noise']
    names=ref['3class__classes'].tolist()
    old=[set(ids) for ids in json.loads((HERE/'starts3.json').read_text())['previous']]
    groups=labels*5+np.searchsorted([68,74,80,86,92],noise)
    cells=[np.flatnonzero(groups==c)for c in range(15)]
    weights=[np.ones(30)]
    for t in TIMES:
        tick=round(t/.1)
        counts=np.maximum(0,np.minimum(EDGES[1:],tick+1)-np.maximum(EDGES[:-1],tick-499))
        weights.append(counts/np.diff(EDGES))
    return dict(first=meta['first_bin'],meta=meta,ref=ref,labels=labels,noise=noise,
      names=names,old=old,groups=groups,cells=cells,weights=np.array(weights),
      target=ref['3class__human_accuracy'])

def unit_events(first,supports):
    result=np.zeros((len(first),30,len(supports)),np.int32)
    for c,ids in enumerate(supports):
        bins=first[:,np.array(sorted(ids),int)]
        for b in range(1,31):result[:,b-1,c]=(bins==b).sum(axis=1)
    return result

def probabilities(events):
    x=events.cumsum(axis=1,dtype=np.int64).astype(float)
    x-=x.max(axis=2,keepdims=True)
    p=np.exp(x);return p/p.sum(axis=2,keepdims=True)

def dose_shares(events,weights,p=None):
    if p is None:p=probabilities(events)
    mass=events.sum(axis=2)
    numerator=np.einsum('wb,nb,nbc->nwc',weights,mass,p,optimize=True)
    denominator=mass@weights.T
    q=np.divide(numerator,denominator[:,:,None],out=np.zeros_like(numerator),where=denominator[:,:,None]>0)
    return q,denominator,p,mass

def features(q,denominator,labels):
    """q has arbitrary middle dims ending windows x options; returns ... x features."""
    shape=(len(labels),)+(1,)*(q.ndim-3)+(1,)
    truth=np.broadcast_to(labels.reshape(shape),q.shape[:-1])
    correct_share=np.take_along_axis(q,truth[...,None],axis=-1)[...,0]
    mx=q.max(axis=-1);win=q.argmax(axis=-1)
    # Treat arithmetic-scale ties consistently under alternative exact sum orders.
    unique=(np.abs(q-mx[...,None])<=1e-12).sum(axis=-1)==1
    active=denominator>0
    valid=unique&active
    correct=valid&(win==truth)
    wrong_horse=valid&(win==2)&(truth!=2)
    sorted_q=np.sort(q,axis=-1)
    gap=sorted_q[...,-1]-sorted_q[...,-2]
    wrong_gap=gap*valid*(win!=truth)
    concentration=(mx-1/3)*active
    # Whole trial q_true, full coverage, then six features per early window.
    values=[correct_share[...,0],active[...,0].astype(float)]
    for w in range(1,q.shape[-2]):
        values.extend([correct_share[...,w],correct[...,w].astype(float),
         wrong_horse[...,w].astype(float),wrong_gap[...,w],
         concentration[...,w],active[...,w].astype(float)])
    return np.stack(values,axis=-1)

def state(events,data):
    q,den,p,mass=dose_shares(events,data['weights'])
    f=features(q,den,data['labels'])
    means=np.array([f[ids].mean(axis=0)for ids in data['cells']])
    return dict(events=events,p=p,mass=mass,q=q,denominator=den,features=f,means=means)

def losses(means,data,config):
    """means shape (...,15,features). Return scalar or candidate vector."""
    err=means[...,0]-data['target']
    mae=np.mean(abs(err),axis=-1)
    band=config['whole_share_band_pp']/100
    excess=np.maximum(0,mae-band)
    loss=2*(excess/.01)**2+100*np.mean(err**2,axis=-1)
    early=[];wrong=[];horse=[];sharp=[];coverage=[]
    for j in range(len(TIMES)):
        k=2+6*j
        early.append(.45*(1-means[...,k])+.55*(1-means[...,k+1]))
        horse.append(means[...,k+2])
        wrong.append(means[...,k+3])
        sharp.append(means[...,k+4])
        coverage.append(1-means[...,k+5])
    # Earlier snapshots receive higher weight, without inventing human prefix curves.
    timeweights=np.asarray(config.get('time_weights',[.5,.3,.2]))
    def temporal_average(v):return np.stack(v,axis=-1)@timeweights
    high=np.array([c%5 in [3,4]for c in range(15)])
    loss+=config.get('early_weight',1.)*temporal_average(early).mean(axis=-1)
    loss+=.25*temporal_average(horse).mean(axis=-1)
    loss+=.35*temporal_average(wrong)[...,high].mean(axis=-1)
    loss+=config.get('sharpness_weight',0.)*temporal_average(sharp)[...,high].mean(axis=-1)
    loss+=.15*temporal_average(coverage).mean(axis=-1)
    loss+=100*np.maximum(0,.999-means[...,1].mean(axis=-1))
    return loss

def move_lookup(st,data,option,sign):
    """Exact feature change lookup indexed [image,first_bin0..30,feature]."""
    p=st['p'];mass=st['mass'];w=data['weights']
    factor=float(np.exp(sign));den=1+(factor-1)*p[:,:,option]
    pp=p/den[:,:,None];pp[:,:,option]*=factor
    delta=p*0+pp-p
    # For a unit first firing in bin b, cumulative probabilities change from b on.
    changed=[];changed_den=[]
    for wi,weights in enumerate(w):
        suffix=np.cumsum((weights[None,:,None]*mass[:,:,None]*delta)[:,::-1],axis=1)[:,::-1]
        numerator=np.einsum('b,nb,nbc->nc',weights,mass,p)[:,None,:]+suffix+sign*weights[None,:,None]*pp
        denominator=st['denominator'][:,wi,None]+sign*weights[None,:]
        q=np.divide(numerator,denominator[:,:,None],out=np.zeros_like(numerator),where=denominator[:,:,None]>0)
        changed.append(q);changed_den.append(denominator)
    q=np.stack(changed,axis=2);dn=np.stack(changed_den,axis=2)
    feature=features(q,dn,data['labels'])
    lookup=feature-st['features'][:,None,:]
    lookup=np.pad(lookup,((0,0),(1,0),(0,0)))
    return lookup

def candidate_losses(first,ids,lookup,st,data,config,chunk=256):
    result=np.empty(len(ids))
    for left in range(0,len(ids),chunk):
        selected=ids[left:left+chunk]
        means=np.empty((len(selected),15,st['features'].shape[1]))
        for c,images in enumerate(data['cells']):
            bins=first[np.ix_(images,selected)]
            changes=lookup[images[:,None],bins].mean(axis=0)
            means[:,c]=st['means'][c]+changes
        result[left:left+len(selected)]=losses(means,data,config)
    result[~np.isfinite(result)]=np.inf
    return result

def rank_candidates(data,top_each=192):
    """All90k ranked directly on stored activity, no historical eligible exclusion."""
    first=data['first'];labels=data['labels'];candidates=[set(x)for x in data['old']]
    ranklists=[[]for _ in range(3)]
    for b in [2,3,4,5,6,8,12,20,30]:
        active=(first>0)&(first<=b)
        for c in range(3):
            select=active[labels==c].mean(axis=0)-active[labels!=c].mean(axis=0)
            ids=np.lexsort((np.arange(90000),-select))[:top_each]
            ids=ids[select[ids]>0]
            candidates[c].update(ids.tolist());ranklists[c].append(ids)
    # Candidate choice still shared over all images and all noise levels.
    return [np.array(sorted(x),int)for x in candidates],ranklists

def describe(st,data,config,supports):
    means=st['means'];err=means[:,0]-data['target']
    out=dict(loss=float(losses(means,data,config)),counts=list(map(len,supports)),
      total_memberships=sum(map(len,supports)),whole_source_share_MAE_pp=float(abs(err).mean()*100),
      whole_source_share_max_error_pp=float(abs(err).max()*100),whole_source_share_cell_means=means[:,0].tolist(),
      full_source_coverage=float(means[:,1].mean()),temporal={})
    for j,t in enumerate(TIMES):
        k=2+6*j
        out['temporal'][str(t)]=dict(correct_fraction=float(means[:,k+1].mean()),
          correct_source_share=float(means[:,k].mean()),wrong_horse_fraction=float(means[:,k+2].mean()),
          wrong_normalized_gap=float(means[:,k+3].mean()),
          source_concentration=float(means[:,k+4].mean()),active_fraction=float(means[:,k+5].mean()))
    return out

def optimize(data,candidates,supports,config,folder,max_steps=160):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    supports=[set(x)for x in supports]
    st=state(unit_events(data['first'],supports),data)
    current=float(losses(st['means'],data,config));history=[];started=time.monotonic()
    for step in range(max_steps):
        best=(current,None,None,None)
        for c in range(3):
            add=np.setdiff1d(candidates[c],np.array(sorted(supports[c]),int),assume_unique=True)
            if sum(map(len,supports))<4096 and len(add):
                lookup=move_lookup(st,data,c,1)
                ll=candidate_losses(data['first'],add,lookup,st,data,config)
                j=int(ll.argmin())
                if ll[j]<best[0]:best=(float(ll[j]),c,int(add[j]),1)
            rem=np.array(sorted(supports[c]),int)
            if len(rem)>1:
                lookup=move_lookup(st,data,c,-1)
                ll=candidate_losses(data['first'],rem,lookup,st,data,config)
                j=int(ll.argmin())
                if ll[j]<best[0]:best=(float(ll[j]),c,int(rem[j]),-1)
        removed=None
        if best[1] is None or current-best[0]<1e-9:
            swap=find_swap(st,data,candidates,supports,config,current)
            if swap is None:
                reason='no_improving_single_move_or_shortlisted_swap';break
            value,c,neuron,removed=swap
            sign=1
            supports[c].remove(removed)
        else:value,c,neuron,sign=best
        if sign==1:supports[c].add(neuron)
        else:supports[c].remove(neuron)
        bins=data['first'][:,neuron];images=np.flatnonzero(bins)
        ev=st['events'].copy();ev[images,bins[images]-1,c]+=sign
        if removed is not None:
            bins=data['first'][:,removed];images=np.flatnonzero(bins)
            ev[images,bins[images]-1,c]-=1
        st=state(ev,data)
        actual=float(losses(st['means'],data,config))
        if abs(value-actual)>1e-9:raise AssertionError(('lookup mismatch',value,actual))
        current=actual
        entry=dict(step=step+1,option=c,neuron=neuron,sign=sign,removed_in_swap=removed,elapsed_s=time.monotonic()-started,**describe(st,data,config,supports))
        history.append(entry)
        if step%5==0:
            print(json.dumps(dict(config=config['name'],step=step+1,loss=current,counts=entry['counts'],whole_MAE_pp=entry['whole_source_share_MAE_pp'],early130=entry['temporal']['130.0']['correct_fraction'],elapsed_s=entry['elapsed_s'])),flush=True)
        if (step+1)%10==0:
            save_checkpoint(folder,supports,config,history,st,data,'running')
    else:reason='bounded_search_steps_reached'
    save_checkpoint(folder,supports,config,history,st,data,reason)
    return supports,st,history,reason

def find_swap(st,data,candidates,supports,config,current):
    """Exact additions after 12 best single removals/option; bounded local search."""
    best=None
    for c in range(3):
        selected=np.array(sorted(supports[c]),int)
        if len(selected)<=1:continue
        adds=np.setdiff1d(candidates[c],selected,assume_unique=True)
        if not len(adds):continue
        rem_lookup=move_lookup(st,data,c,-1)
        rr=candidate_losses(data['first'],selected,rem_lookup,st,data,config)
        shortlist=selected[np.argsort(rr)[:min(12,len(selected))]]
        for rem in shortlist:
            ev=st['events'].copy();bins=data['first'][:,rem];images=np.flatnonzero(bins)
            ev[images,bins[images]-1,c]-=1
            removed=state(ev,data)
            add_lookup=move_lookup(removed,data,c,1)
            ll=candidate_losses(data['first'],adds,add_lookup,removed,data,config)
            j=int(ll.argmin());value=float(ll[j])
            if value<current-1e-9 and (best is None or value<best[0]):best=(value,c,int(adds[j]),int(rem))
    return best

def save_checkpoint(folder,supports,config,history,st,data,status):
    value=dict(config=config,status=status,supports=[sorted(x)for x in supports],history=history,summary=describe(st,data,config,supports))
    temp=folder/'search.json.partial';temp.write_text(json.dumps(value,indent=2),encoding='utf-8');temp.replace(folder/'search.json')
