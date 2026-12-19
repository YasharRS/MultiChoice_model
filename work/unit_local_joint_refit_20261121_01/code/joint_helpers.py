import numpy as np
from scipy.special import expit

def frozen_confidence(ordered50,decoded,pool,parameters):
    """Use a fixed50ms leader/gap at actual decision END; no future samples."""
    top,runner,winner=ordered50
    choices=decoded['choice'];latency=decoded['neural_latency_ms']
    ticks=np.rint(np.nan_to_num(latency,nan=-50.)/.1+500).astype(np.int32)
    good=(choices>=0)&np.isfinite(latency)&(ticks>=0)&(ticks<top.shape[1])
    ticks=np.clip(ticks,0,top.shape[1]-1)
    rows=np.arange(top.shape[0])[None,:]
    difference=top[rows,ticks]-runner[rows,ticks]
    good&=(choices==winner[rows,ticks])&(difference>0)
    gap=difference/(pool*.05)
    values=100*expit(parameters['intercept']+parameters['slope']*np.log1p(gap))
    return np.where(good,values,np.nan)

def confidence_cells(values,mask,cell_masks,human):
    valid=np.isfinite(values)&mask[None,:]
    means=np.full((len(values),len(cell_masks)),np.nan);counts=np.zeros_like(means,dtype=int)
    for j,keep in enumerate(cell_masks):
        ok=valid[:,keep];counts[:,j]=ok.sum(axis=1)
        np.divide(np.where(ok,values[:,keep],0).sum(axis=1),counts[:,j],out=means[:,j],where=counts[:,j]>0)
    error=np.abs(means-human[None,:]);mae=error.mean(axis=1)
    support=valid.sum(axis=1)/mask.sum()
    return means,counts,mae,support,valid

def joint_cost(choice_mae,dt_mae,confidence_mae,margins):
    normalized=np.column_stack((choice_mae/margins[0],dt_mae/margins[1],confidence_mae/margins[2]))
    cost=normalized.max(axis=1);cost[~np.isfinite(cost)]=np.inf
    return cost,normalized
