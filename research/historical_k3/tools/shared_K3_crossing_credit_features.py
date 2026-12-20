"""Training-only feature summary tied to an already measured reference crossing.

The deployed model still uses one static shared head on the original causal bins.
No image-specific deadline, human response or fitted readout is deployed.
"""
import math
import numpy as np


def crossing_credit_features(phi, weights, native_rows):
    if (phi.ndim!=3 or phi.shape[1:]!=(30,256) or weights.shape!=(256,3)
            or phi.dtype!=np.float64 or weights.dtype!=np.float64
            or not np.isfinite(phi).all() or not np.isfinite(weights).all()):
        raise ValueError('Frozen finite float64 thirty-bin256feature representation required')
    n=len(phi);rows={r['index']:r for r in native_rows}
    if len(rows)!=n or len(native_rows)!=n or set(rows)!=set(range(n)):
        raise ValueError('All original reference images exactly once required')
    boundaries=np.rint(np.linspace(50.,550.,31)/.1).astype(int)
    deadline=np.empty(n,dtype=int);counts=dict(unique=0,tie=0,timeout=0,zero_exposure=0)
    for i in range(n):
        row=rows[i]
        if row['choice']>=0:
            if row['choice']>=3 or row['tie'] or row['timeout']:raise ValueError('Malformed reference unique decision')
            counts['unique']+=1
        elif row['choice']==-1 and row['tie']!=row['timeout']:
            counts['tie' if row['tie'] else 'timeout']+=1
        else:raise ValueError('Disjoint original native outcomes required')
        if row['timeout']:
            if row['L_s'] is not None:raise ValueError('A timeout cannot acquire a synthetic latency')
            # All original input bins really were presented before the simulation ended.
            # This is an input-exposure endpoint, never an imputed decision/human DT.
            deadline[i]=boundaries[-1]
            continue
        latency=row['L_s']
        if latency is None or not math.isfinite(latency) or latency<0:raise ValueError('Actual unique/tie crossing is required')
        offset=round(latency*10000)
        if abs(offset-latency*10000)>1e-7 or offset>29500:raise ValueError('Reference crossing differs from the physical clock')
        deadline[i]=500+offset
    durations=np.maximum(0,np.minimum(boundaries[1:][None,:],deadline[:,None])-boundaries[:-1][None,:])
    denominator=durations.sum(1);mean=np.zeros((n,256),dtype=np.float64)
    visible=denominator>0
    mean[visible]=np.einsum('it,itd->id',durations[visible],phi[visible])/denominator[visible,None]
    counts['zero_exposure']=int((~visible).sum())
    if np.linalg.matrix_rank(weights)!=3:raise ValueError('The original shared head must have full column rank')
    q,_=np.linalg.qr(weights,mode='reduced')
    x=mean-(mean@q)@q.T
    return x,q,dict(schema='reference_native_crossing_exposure_feature_summary_v1',images=n,
        state_counts=counts,minimum_exposure_ms=float(denominator.min()*.1),maximum_exposure_ms=float(denominator.max()*.1),
        physical_onset_ms=50.,physical_input_end_ms=550.,dt_ms=.1,
        unique_and_tie_use_actual_recorded_crossings=True,timeouts_use_complete_presented_input_not_a_filled_DT=True,
        original_all30_bins_and256features_preserved=True,shared_column_span_projection=True,
        per_image_exposure_used_only_in_local_weight_training=True,no_image_specific_runtime_weights_or_schedules=True,
        no_human_time_or_confidence_used=True,native_derivative_or_cost_gradient_claimed=False)
