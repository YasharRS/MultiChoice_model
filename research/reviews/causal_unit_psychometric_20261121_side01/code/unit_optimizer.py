"""Discrete unit-neuron selection for causal class x noise input curves.

All coefficients are exactly1, Softmax temperature1, bias0. Exact single-unit
add/remove effects are scanned over the complete eligible spatial layer.
One-for-one swaps are exact within a deterministic shortlisted addition set.
No neuron weights, temperatures, group normalizations or image losses are fit.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[name]="1"
import time
import numpy as np
from scipy.special import softmax

TOL=1e-13
MAX_TOTAL=4096
SWAP_SHORTLIST=256
MAX_STEPS=1000


def unit_events(first,supports):
    n=len(first);result=np.zeros((n,30,len(supports)),dtype=np.int32)
    for c,ids in enumerate(supports):
        ids=np.array(sorted(ids),dtype=np.int64);bins=first[:,ids]
        for b in range(1,31):result[:,b-1,c]=(bins==b).sum(axis=1)
    return result


def make_state(events,cells,*,allow_empty=False):
    e=np.asarray(events)
    assert e.shape[1]==30 and np.issubdtype(e.dtype,np.integer) and e.min()>=0
    p=softmax(np.cumsum(e,axis=1,dtype=np.int64),axis=2)
    mass=e.sum(axis=2);total=mass.sum(axis=1)
    if not allow_empty and np.any(total<=0):raise ValueError("Every image must have a nonzero input dose.")
    target_p=p[np.arange(len(e))[:,None],np.arange(30)[None,:],cells['labels'][:,None]]
    target_dose=(mass*target_p).sum(axis=1)
    q=np.divide(target_dose,total,out=np.zeros(len(e)),where=total>0)
    means=np.array([q[indices].mean() for indices in cells['indices']])
    error=means-cells['target'];loss=float(np.mean(error**2)) if np.all(total>0) else float('inf')
    return dict(events=e,p=p,mass=mass,total=total,target_p=target_p,target_dose=target_dose,q=q,
                means=means,error=error,loss=loss,MAE_pp=float(abs(error).mean()*100),
                RMSE_pp=float(np.sqrt(loss)*100),max_error_pp=float(abs(error).max()*100))


def change_lookup(state,cells,option,sign):
    """Delta correct-option share indexed by [image,first_bin0..30]."""
    assert sign in (-1,1)
    p=state['p'];target_p=state['target_p'];factor=np.exp(sign)
    multiplier=np.where(cells['labels']==option,factor,1.)
    changed_p=target_p*multiplier[:,None]/(1+(factor-1)*p[:,:,option])
    delta=np.cumsum((state['mass']*(changed_p-target_p))[:,::-1],axis=1)[:,::-1]
    numerator=state['target_dose'][:,None]+delta+sign*changed_p
    denominator=state['total']+sign
    changed_q=np.divide(numerator,denominator[:,None],out=np.full_like(numerator,np.nan),where=denominator[:,None]>0)
    lookup=np.pad(changed_q-state['q'][:,None],((0,0),(1,0)))
    # For an internal provisional empty state, silence remains invalid. A
    # following swap addition must actually provide an event to that image.
    lookup[state['total']==0,0]=np.nan
    return lookup


def candidate_losses(first,ids,lookup,state,cells,chunk=8192):
    ids=np.asarray(ids,dtype=np.int64);losses=np.empty(len(ids))
    for left in range(0,len(ids),chunk):
        selected=ids[left:left+chunk];errors=np.empty((len(cells['indices']),len(selected)))
        for group,images in enumerate(cells['indices']):
            bins=first[np.ix_(images,selected)]
            changes=lookup[images[:,None],bins].mean(axis=0)
            errors[group]=state['means'][group]+changes-cells['target'][group]
        values=np.square(errors).mean(axis=0);values[~np.isfinite(values)]=np.inf
        losses[left:left+len(selected)]=values
    return losses


def apply_event(events,first,option,neuron,sign):
    bins=first[:,neuron];images=np.flatnonzero(bins)
    events[images,bins[images]-1,option]+=sign


def single_moves(first,eligible,supports,state,cells):
    best=None;add_rank=[];audits=[]
    total=sum(map(len,supports))
    for c,ids in enumerate(eligible):
        plus=candidate_losses(first,ids,change_lookup(state,cells,c,1),state,cells)
        plus[np.isin(ids,list(supports[c]))]=np.inf
        if total>=MAX_TOTAL:plus[:]=np.inf
        ranking=np.lexsort((ids,plus));short=ids[ranking[:min(SWAP_SHORTLIST,len(ids))]]
        short=short[np.isfinite(plus[ranking[:len(short)]])]
        add_rank.append(short)
        j=int(ranking[0]);proposal=(float(plus[j]),'add',c,int(ids[j]))
        if best is None or proposal<best:best=proposal
        remove_ids=np.array(sorted(supports[c]),dtype=np.int64)
        if len(remove_ids)>1:
            minus=candidate_losses(first,remove_ids,change_lookup(state,cells,c,-1),state,cells)
            order=np.lexsort((remove_ids,minus));j=int(order[0]);proposal=(float(minus[j]),'remove',c,int(remove_ids[j]))
            if proposal<best:best=proposal
            min_remove=float(minus[j])
        else:min_remove=None
        audits.append(dict(option=c,all_eligible_additions=len(ids),best_add_loss=float(plus[ranking[0]]),best_remove_loss=min_remove))
    return best,add_rank,audits


def best_swap(first,eligible,supports,state,cells,rankings,seed):
    rng=np.random.default_rng(seed);shortlists=[]
    for c,ids in enumerate(eligible):
        unused=ids[~np.isin(ids,list(supports[c]))]
        random=rng.choice(unused,min(64,len(unused)),replace=False) if len(unused) else np.array([],np.int64)
        shortlists.append(np.unique(np.r_[rankings[c],random]))
    best=(state['loss'],None,None,None,None);evaluated=0
    for rc in range(len(supports)):
        for remove in sorted(supports[rc]):
            events=state['events'].copy();apply_event(events,first,rc,remove,-1)
            reduced=make_state(events,cells,allow_empty=True)
            for ac,ids in enumerate(shortlists):
                if rc!=ac and len(supports[rc])<=1:continue
                ids=ids[ids!=remove]
                if not len(ids):continue
                losses=candidate_losses(first,ids,change_lookup(reduced,cells,ac,1),reduced,cells)
                evaluated+=len(ids);j=int(np.argmin(losses));value=float(losses[j])
                if value<best[0]-TOL:best=(value,rc,remove,ac,int(ids[j]))
    return best,dict(exact_pairs_evaluated=evaluated,addition_shortlist_sizes=list(map(len,shortlists)),
                     every_selected_removal_scanned=True,full_layer_swaps_exhaustive=False)


def optimize(first,eligible,cells,initial,*,start_id,callback=None):
    supports=[set(map(int,x)) for x in initial];state=make_state(unit_events(first,supports),cells)
    history=[];started=time.monotonic();audit={};last_notify=0.;swaps=0
    for step in range(MAX_STEPS):
        proposal,ranking,single_audit=single_moves(first,eligible,supports,state,cells)
        swap_audit={}
        if proposal is not None and proposal[0]<state['loss']-TOL:
            loss,kind,c,neuron=proposal;events=state['events'].copy()
            apply_event(events,first,c,neuron,1 if kind=='add' else -1)
            if kind=='add':supports[c].add(neuron)
            else:supports[c].remove(neuron)
            detail=dict(action=kind,option=c,neuron_id_0=neuron)
        else:
            swap,swap_audit=best_swap(first,eligible,supports,state,cells,ranking,2026112100+start_id*10000+swaps)
            if swap[1] is None or swap[0]>=state['loss']-TOL:
                audit=dict(converged=True,all_add_remove_checked=True,single_audit=single_audit,
                    swap_audit=swap_audit,tolerance=TOL,global_optimum_claim=False)
                break
            loss,rc,remove,ac,add=swap;events=state['events'].copy()
            apply_event(events,first,rc,remove,-1);apply_event(events,first,ac,add,1)
            supports[rc].remove(remove);supports[ac].add(add);swaps+=1
            detail=dict(action='swap',removed_option=rc,removed_neuron_id_0=remove,option=ac,neuron_id_0=add)
        updated=make_state(events,cells)
        assert abs(updated['loss']-loss)<1e-11,(updated['loss'],loss,detail)
        assert updated['loss']<state['loss']-TOL*.5
        state=updated
        record=dict(step=step+1,**detail,MSE=state['loss'],MAE_pp=state['MAE_pp'],RMSE_pp=state['RMSE_pp'],
                    max_error_pp=state['max_error_pp'],counts=list(map(len,supports)))
        history.append(record)
        if callback and (time.monotonic()-last_notify>20 or step==0):
            callback(record);last_notify=time.monotonic()
        if state['max_error_pp']<.01:
            audit=dict(converged=False,practical_target_reached=True,max_error_target_pp=.01,global_optimum_claim=False);break
    else:audit=dict(converged=False,iteration_bound_reached=True,max_steps=MAX_STEPS,global_optimum_claim=False)
    return dict(supports=[sorted(x) for x in supports],MSE=state['loss'],MAE_pp=state['MAE_pp'],RMSE_pp=state['RMSE_pp'],
        max_error_pp=state['max_error_pp'],means=state['means'].tolist(),signed_errors_pp=(state['error']*100).tolist(),
        counts=list(map(len,supports)),history=history,audit=audit,elapsed_seconds=time.monotonic()-started)


def synthetic_check():
    rng=np.random.default_rng(2026112117);first=rng.integers(0,31,(18,26),dtype=np.uint8)
    first[:,0:3]=rng.integers(1,31,(18,3),dtype=np.uint8)
    cells=dict(labels=np.arange(18)%3,indices=[np.arange(18)[np.arange(18)//3==g] for g in range(6)],target=rng.uniform(.3,.8,6))
    supports=[{0,3,4},{1,5,6},{2,7,8}];state=make_state(unit_events(first,supports),cells);checked=0
    for c in range(3):
        for sign in (-1,1):
            ids=np.array(sorted(supports[c]) if sign<0 else [j for j in range(26) if j not in supports[c]],dtype=np.int64)
            losses=candidate_losses(first,ids,change_lookup(state,cells,c,sign),state,cells)
            for j,value in zip(ids,losses):
                events=state['events'].copy();apply_event(events,first,c,int(j),sign)
                direct=make_state(events,cells,allow_empty=True)['loss']
                assert (np.isinf(value) and np.isinf(direct)) or abs(value-direct)<2e-14
                checked+=1
    reduced=state['events'].copy();apply_event(reduced,first,0,0,-1)
    reduced_state=make_state(reduced,cells,allow_empty=True)
    ids=np.array([9,10,11]);values=candidate_losses(first,ids,change_lookup(reduced_state,cells,1,1),reduced_state,cells)
    for j,value in zip(ids,values):
        full=reduced.copy();apply_event(full,first,1,int(j),1)
        assert abs(value-make_state(full,cells)['loss'])<2e-14
    # Pure silent provisional states may only be repaired by an observed event.
    empty=make_state(np.zeros((18,30,3),np.int32),cells,allow_empty=True)
    lookup=change_lookup(empty,cells,0,1);assert np.isnan(lookup[:,0]).all() and np.isfinite(lookup[:,1:]).all()
    return dict(status='passed',exact_single_changes_compared_to_full_recompute=checked,
                cross_pool_swap_checks=3,empty_provisional_state_handled=True)
