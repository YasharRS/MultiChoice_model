"""Optimistic categorical-count lower bound, not a simulated model result.

For fixed target p, each category's Jensen-Shannon contribution is convex in
q. On the finite count grid q=n/m, allocating the smallest available marginal
cost is the exact separable convex integer optimum. This oracle can allocate
counts independently in every scoring condition; a real circuit is more
constrained. It therefore cannot establish successful fitting or information.
"""
import heapq
import numpy as np
from scipy.special import rel_entr


def closest_count_distribution(probabilities,samples):
    p=np.asarray(probabilities,dtype=float)
    if (p.ndim!=1 or len(p)<2 or not np.isfinite(p).all() or np.any(p<0)
            or not np.isclose(p.sum(),1.,rtol=0,atol=1e-12)
            or isinstance(samples,bool) or not isinstance(samples,(int,np.integer)) or samples<1):
        raise ValueError('A finite probability vector and positive integer sample count are required')
    p=p/p.sum();grid=np.arange(samples+1,dtype=float)/samples
    q=grid[None];mid=(p[:,None]+q)/2
    costs=.5*(rel_entr(p[:,None],mid)+rel_entr(q,mid))/np.log(2)
    counts=np.zeros(len(p),dtype=int)
    pending=[(float(costs[i,1]-costs[i,0]),i) for i in range(len(p))];heapq.heapify(pending)
    for _ in range(samples):
        _,index=heapq.heappop(pending);counts[index]+=1;n=counts[index]
        if n<samples:heapq.heappush(pending,(float(costs[index,n+1]-costs[index,n]),index))
    return dict(choice_jsd=float(np.sum(costs[np.arange(len(p)),counts])),
        counts=counts.tolist(),probabilities=(counts/samples).tolist(),samples=int(samples))
