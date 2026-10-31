"""Exact optimistic completion of observed categorical counts.

Future counts are a mathematical oracle, never simulated responses. For fixed
human p, JSD is separable and convex in each model count. Starting at already
observed counts and greedily allocating the cheapest remaining marginal cost
therefore gives the exact integer minimum. A real locked circuit has additional
constraints. Exceeding a criterion certifies futility only for the specified
finite completion horizon, not for its unknown infinite-sample distribution.
"""
import heapq
import numpy as np
from scipy.special import rel_entr


def best_completion(probabilities,observed_counts,final_samples):
    p=np.asarray(probabilities,dtype=float);observed=np.asarray(observed_counts)
    if (p.ndim!=1 or len(p)<2 or observed.shape!=p.shape or observed.dtype.kind not in 'iu'
            or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1.,rtol=0,atol=1e-12)
            or np.any(observed<0) or isinstance(final_samples,bool) or not isinstance(final_samples,(int,np.integer))
            or final_samples<1 or int(observed.sum())>final_samples):
        raise ValueError('Finite probabilities, genuine nonnegative integer counts and a sufficient final horizon required')
    p=p/p.sum();counts=observed.astype(int).copy();grid=np.arange(final_samples+1,dtype=float)/final_samples
    q=grid[None];mid=(p[:,None]+q)/2
    cost=.5*(rel_entr(p[:,None],mid)+rel_entr(q,mid))/np.log(2)
    pending=[(float(cost[i,n+1]-cost[i,n]),i) for i,n in enumerate(counts) if n<final_samples];heapq.heapify(pending)
    for _ in range(final_samples-int(counts.sum())):
        _,i=heapq.heappop(pending);counts[i]+=1;n=counts[i]
        if n<final_samples:heapq.heappush(pending,(float(cost[i,n+1]-cost[i,n]),i))
    return dict(optimistic_choice_lower_bound=float(np.sum(cost[np.arange(len(p)),counts])),
        observed_counts=observed.tolist(),observed_samples=int(observed.sum()),final_samples=int(final_samples),
        hypothetical_best_final_counts=counts.tolist(),hypothetical_future_counts=(counts-observed).tolist(),
        hypothetical_counts_are_not_model_predictions=True,actual_neural_paths_added=0)
