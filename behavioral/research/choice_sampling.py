"""Finite-path sampling reference, never a neural prediction or new fit criterion."""
from collections import defaultdict
import numpy as np
from scipy.special import rel_entr
from behavioral.pilot.observation import balanced_weights,choice_matrix


def conditional_choice_reference(rows,k,repeats,draws=200,seed=0):
    if not rows or repeats<1 or draws<2:raise ValueError('Observed rows and positive sampling sizes required')
    weights=balanced_weights(rows,True);groups,target=choice_matrix(rows,k,True,weights)
    group_index={group:i for i,group in enumerate(groups)};images=defaultdict(list)
    for row,weight in zip(rows,weights):
        group=(float(row['noise_level']),int(row['true_label_vision']))
        choice=int(row['choice_vision'])
        if not 0<=choice<k:raise ValueError('This reference requires observed completed human choices')
        images[group,row['source_id']].append((choice,float(weight)))
    rng=np.random.default_rng(seed);matrix=np.zeros((draws,len(groups),k+2));expected=np.zeros_like(target);counts=np.zeros(len(groups),dtype=int);panel=[]
    for (group,source),observations in sorted(images.items()):
        p=np.zeros(k+2)
        for choice,weight in observations:p[choice]+=weight
        p/=p.sum();i=group_index[group];counts[i]+=1;expected[i]+=p
        matrix[:,i]+=rng.multinomial(repeats,p,size=draws)/repeats;panel.append(len(observations))
    matrix/=counts[None,:,None];expected/=counts[:,None]
    midpoint=(target[None]+matrix)/2
    losses=np.mean(np.sum(.5*rel_entr(target[None],midpoint)+.5*rel_entr(matrix,midpoint),axis=2),axis=1)/np.log(2)
    return dict(native_like_draws_per_image=int(repeats),monte_carlo_draws=int(draws),choice_jsd_mean=float(losses.mean()),
        choice_jsd_quantiles={str(q):float(np.quantile(losses,q)) for q in (.025,.5,.975)},
        choice_jsd_samples=losses.tolist(),observed_human_rows=len(rows),images=len(images),human_observations_per_image=dict(min=min(panel),max=max(panel)),
        max_expected_matrix_difference=float(np.max(np.abs(expected-target))),
        interpretation='Conditional draws from observed human image-choice frequencies; an optimistic finite-sampling reference, not a lower bound, neural simulation, model prediction or replacement acceptance threshold.')
