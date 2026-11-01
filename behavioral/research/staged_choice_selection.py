"""Cheap inner-TRAIN selection of Wang points before time/confidence calibration.

The documented remaining failure is choices. Observation fitting cannot change
native choices, so it is performed only after this choice-protected selection.
"""
from __future__ import annotations
import numpy as np
from scipy.special import rel_entr


def choice_metrics(target,native_rows,k):
    groups=target.groups;index={g:i for i,g in enumerate(groups)}
    counts=np.zeros((len(groups),k+2),dtype=np.int64)
    for row in native_rows:
        key=(float(row['noise_level']),int(row['label']))
        if key not in index:raise ValueError('Native row outside the matching human context')
        choice=int(row['choice']);tie=bool(row['tie']);timeout=bool(row['timeout'])
        if choice>=0:
            if choice>=k or tie or timeout:raise ValueError('Invalid unique native choice')
            column=choice
        else:
            if choice!=-1 or tie==timeout:raise ValueError('Tie and no-decision must remain distinct')
            column=k if tie else k+1
        counts[index[key],column]+=1
    totals=counts.sum(axis=1)
    if not np.all(totals>0):raise ValueError('Native condition coverage incomplete')
    predicted=counts/totals[:,None];valid=np.isfinite(target.matrix).all(axis=1)
    if not valid.any():raise ValueError('Human choice observations missing')
    human=target.matrix[valid];model=predicted[valid];middle=.5*(human+model)
    jsd=float(np.mean(.5*(rel_entr(human,middle)+rel_entr(model,middle)).sum(axis=1))/np.log(2))
    labels=np.array([g[1] for g in groups])[valid]
    accuracy=float(np.mean(np.abs(human[np.arange(len(human)),labels]-model[np.arange(len(model)),labels])))
    return dict(choice_jsd=jsd,accuracy_mae=accuracy,choice_standardized=jsd/target.norms['choice_jsd'],
        native_paths=len(native_rows),native_response_matrix=predicted.tolist(),ties=int(counts[:,k].sum()),
        no_decisions=int(counts[:,k+1].sum()),scope='Choice-only TRAIN screen; no claim about time/confidence or final human-fit acceptance')


def choose_point(metrics,ordered_points,*,reference='staged-reference',tie_tolerance=.001):
    """Input metrics are inner-held-out scores, never outer-held-out outcomes."""
    if reference not in metrics:raise ValueError('A technically eligible matched reference is required')
    if not ordered_points or ordered_points[0]!=reference or len(ordered_points)!=len(set(ordered_points)):
        raise ValueError('Registered unique point order must start with the reference')
    if tie_tolerance!=.001:raise ValueError('Registered tie tolerance required')
    if not set(metrics)<=set(ordered_points):raise ValueError('Unregistered candidate')
    for value in metrics.values():
        if not all(np.isfinite(value[n]) and value[n]>=0 for n in ('choice_standardized','accuracy_mae')):
            raise ValueError('Finite valid inner metrics required')
    base=metrics[reference]
    allowed=[name for name in ordered_points if name in metrics
        and metrics[name]['accuracy_mae']<=base['accuracy_mae']+1e-12
        and metrics[name]['choice_standardized']<=base['choice_standardized']+1e-12]
    best=min(metrics[n]['choice_standardized'] for n in allowed)
    tied=[n for n in allowed if metrics[n]['choice_standardized']<=best+tie_tolerance]
    selected=next(n for n in ordered_points if n in tied)
    return dict(selected=selected,reference=reference,eligible_choice_protected_points=allowed,
        inner_metrics=metrics,relative_choice_improvement=(base['choice_standardized']-metrics[selected]['choice_standardized'])/max(base['choice_standardized'],1e-12),
        selection_uses_outer_held_out_outcomes=False,confidence_used_to_select_Wang_point=False,
        tie_rule='Prespecified registered point order within0.001; reference is first',goal_complete=False)
