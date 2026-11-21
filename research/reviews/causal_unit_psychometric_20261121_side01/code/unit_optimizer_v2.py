"""Unit-membership search with earlier exact shortlisted exchanges.

Same frozen objective, coefficients, candidates, seeds, limits and exact loss
formula as v1. Exchanges are also considered when single gains fall below
1e-8 MSE, at most once per 12 accepted moves, to avoid long saturated tails.
Every accepted move must still improve the exact MSE by the original tolerance.
"""
import time
import numpy as np
import unit_optimizer as base
from unit_optimizer import unit_events,make_state,synthetic_check,MAX_TOTAL,SWAP_SHORTLIST,TOL,MAX_STEPS

EARLY_SWAP_GAIN=1e-8
SWAP_INTERVAL=12


def optimize(first,eligible,cells,initial,*,start_id,callback=None):
    supports=[set(map(int,x)) for x in initial]
    initial_ids=[sorted(x) for x in supports]
    state=make_state(unit_events(first,supports),cells)
    history=[];started=time.monotonic();audit={};last_notify=0.;swaps=0;last_swap_check=-SWAP_INTERVAL
    for step in range(MAX_STEPS):
        proposal,ranking,single_audit=base.single_moves(first,eligible,supports,state,cells)
        single_gain=state['loss']-proposal[0] if proposal is not None else -np.inf
        check_swap=(single_gain<=TOL) or (single_gain<EARLY_SWAP_GAIN and step-last_swap_check>=SWAP_INTERVAL)
        exchange=None;swap_audit={}
        if check_swap:
            exchange,swap_audit=base.best_swap(first,eligible,supports,state,cells,ranking,2026112100+start_id*10000+swaps)
            last_swap_check=step
        if exchange is not None and exchange[1] is not None and exchange[0]<state['loss']-TOL and (single_gain<=TOL or exchange[0]<proposal[0]-TOL):
            loss,rc,remove,ac,add=exchange;events=state['events'].copy()
            base.apply_event(events,first,rc,remove,-1);base.apply_event(events,first,ac,add,1)
            supports[rc].remove(remove);supports[ac].add(add);swaps+=1
            detail=dict(action='swap',removed_option=rc,removed_neuron_id_0=remove,option=ac,neuron_id_0=add)
        elif single_gain>TOL:
            loss,kind,c,neuron=proposal;events=state['events'].copy()
            base.apply_event(events,first,c,neuron,1 if kind=='add' else -1)
            if kind=='add':supports[c].add(neuron)
            else:supports[c].remove(neuron)
            detail=dict(action=kind,option=c,neuron_id_0=neuron)
        else:
            audit=dict(converged=True,all_add_remove_checked=True,single_audit=single_audit,
                swap_audit=swap_audit,tolerance=TOL,global_optimum_claim=False)
            break
        updated=make_state(events,cells)
        assert abs(updated['loss']-loss)<1e-11,(updated['loss'],loss,detail)
        assert updated['loss']<state['loss']-TOL*.5
        state=updated
        record=dict(step=step+1,**detail,MSE=state['loss'],MAE_pp=state['MAE_pp'],RMSE_pp=state['RMSE_pp'],
            max_error_pp=state['max_error_pp'],counts=list(map(len,supports)))
        history.append(record)
        if callback and (time.monotonic()-last_notify>20 or step==0):callback(record);last_notify=time.monotonic()
        if state['max_error_pp']<.01:
            audit=dict(converged=False,practical_target_reached=True,max_error_target_pp=.01,global_optimum_claim=False);break
    else:audit=dict(converged=False,iteration_bound_reached=True,max_steps=MAX_STEPS,global_optimum_claim=False)
    return dict(supports=[sorted(x) for x in supports],initial_supports=initial_ids,MSE=state['loss'],MAE_pp=state['MAE_pp'],RMSE_pp=state['RMSE_pp'],
        max_error_pp=state['max_error_pp'],means=state['means'].tolist(),signed_errors_pp=(state['error']*100).tolist(),
        counts=list(map(len,supports)),history=history,audit=audit,elapsed_seconds=time.monotonic()-started,
        search_variant='earlier_exact_shortlisted_exchanges',early_swap_single_gain_trigger=EARLY_SWAP_GAIN,swap_interval=SWAP_INTERVAL)
