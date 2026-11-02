"""Score native background coefficients with already fitted report mappings.

Only sufficient statistics of original ownTRAIN human targets are cached. No
observations are fabricated and no numerical observation fit is repeated. The
primary error and missing-response penalties are exactly the original mean
protocol; an independent reviewer replays against full human rows afterward.
"""
import math
import numpy as np
from scipy.special import rel_entr
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import predict_means,_mae,FIELDS

REFERENCE='unchanged'


def target_summary(target):
    return dict(k=target.k,groups=[list(g) for g in target.groups],matrix=target.matrix.tolist(),
        means={n:v.tolist() for n,v in target.means.items()},counts=target.counts,
        norms=target.norms,human_trials=len(target.rows))


def choice(target,native):
    if target['groups']!=[list(g) for g in native.groups]:raise ValueError('Target/native conditions differ')
    h=np.asarray(target['matrix'],float);m=native.matrix;keep=np.isfinite(h).all(axis=1)
    if not keep.any():raise ValueError('No valid human choice groups')
    h,m=h[keep],m[keep];mid=(h+m)/2
    jsd=float((.5*rel_entr(h,mid)+.5*rel_entr(m,mid)).sum(axis=1).mean()/np.log(2))
    labels=np.array([g[1] for g in target['groups']])[keep]
    accuracy=float(np.abs(h[np.arange(len(h)),labels]-m[np.arange(len(m)),labels]).mean())
    return dict(choice_jsd=jsd,accuracy_mae=accuracy)


def score(target,native,calibration):
    if calibration.get('status')!='converged':raise ValueError('Only exact converged cached reference mappings may be reused')
    c=choice(target,native);means=predict_means(native,calibration['theta'],calibration['confidence'])
    errors={n:_mae(np.asarray(target['means'][n]),means[n],target['norms'][n]) for n in FIELDS}
    standardized=c['choice_jsd']/target['norms']['choice_jsd']
    timing=.5*(errors['DT']['standardized']+errors['RT']['standardized']);confidence=errors['C']['standardized']
    return dict(c,total=float((standardized+timing+confidence)/3),choice_standardized=standardized,
        DT_mean_mae_s=errors['DT']['raw'],RT_mean_mae_s=errors['RT']['raw'],C_mean_mae=errors['C']['raw'],
        time_standardized=float(timing),confidence_standardized=float(confidence),endpoint_errors=errors,
        human_trials=target['human_trials'],human_valid_counts=target['counts'],native_paths=len(native.rows),
        unique_native_responses=len(native.valid_indices),native_response_matrix=native.matrix.tolist(),
        condition_groups=target['groups'])


def select(context,native,k):
    """Only ownTRAIN statistics; every physical setting is global within task."""
    sources=set(context['sources'])
    local={name:make_native([r for r in entry['rows'] if r['source_id'] in sources],k) for name,entry in native.items()}
    if REFERENCE not in local or not native[REFERENCE]['readout_eligible']:raise ValueError('Eligible exact current reference required')
    blocks=context['inner_blocks'];base=choice(context['target'],local[REFERENCE])
    baseline=[]
    for block in blocks:
        subset=set(block['sources']);baseline.append(choice(block['target'],make_native([r for r in local[REFERENCE].rows if r['source_id'] in subset],k)))
    points={}
    for name,model in local.items():
        pooled=choice(context['target'],model);scores=[]
        for block in blocks:
            subset=set(block['sources']);scores.append(choice(block['target'],make_native([r for r in model.rows if r['source_id'] in subset],k)))
        improvements=[1-a['choice_jsd']/b['choice_jsd'] if b['choice_jsd']>0 else 0. for a,b in zip(scores,baseline)]
        qualified=sum(v>=.05 for v in improvements)
        eligible=(name==REFERENCE or (native[name]['readout_eligible'] and qualified>=3
            and all(math.isfinite(pooled[n]) and pooled[n]<=base[n]+.001 for n in ('choice_jsd','accuracy_mae'))))
        training={kind:score(context['target'],model,calib) for kind,calib in context['reference_calibrations'].items()}
        points[name]=dict(eligible=bool(eligible),pooled=pooled,blocks=scores,improvements=improvements,
            qualifying_blocks=qualified,training=training)
    # Physical choice is common to both confidence arms, using the registered
    # parametric primary joint score. No extra observer flexibility is added.
    score0=points[REFERENCE]['training']['parametric']['total']
    candidates=[n for n,p in points.items() if p['eligible'] and (n==REFERENCE or p['training']['parametric']['total']<score0-1e-12)]
    minimum=min(points[n]['training']['parametric']['total'] for n in candidates)
    tied=[n for n in candidates if points[n]['training']['parametric']['total']<=minimum+1e-12]
    selected=REFERENCE if REFERENCE in tied else min(tied)
    return dict(status='own_TRAIN_native_parameter_selected',selected=selected,points=points,
        train_signature=context['train_signature'],held_outcomes_used=False,new_observer_fits=0,
        primary_confidence_arm='parametric',other_confidence_arm_uses_same_native_coefficient=True,
        criterion='Original ownTRAIN5block5percent/3of5 choice gate; choice guard.001; strict parametric-joint improvement; reference then lower coefficient wins ties.')
