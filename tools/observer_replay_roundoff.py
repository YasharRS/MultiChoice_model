"""Prospective adaptive-native reporter replay, preserving original numeric tolerance.

Uses the demonstrated exact-tie/reduction handling already validated in the
independent counter control. All producer convergence/bounds and every start's
objective remain independently checked. No change to any fitted map or margin.
"""
from tools.review_wang_bo_observers import (
    moments,BOUNDS,replay,flag,human_valid,train_histogram,weights,
    path_means,make_target,time_vertex_check,np)

def select_verified_start(attempts,accepted,selected):
    recorded=min((a['objective'],a['start']) for a in attempts if a['status']=='converged')
    if selected!=recorded[1]:raise ValueError('Producer selected a different ownTRAIN start')
    choice=next(v for v in accepted if v[1]==selected);independent_best=min(accepted)
    if choice[0]>independent_best[0]+1e-9:raise ValueError('Selected start not independently optimal to original replay tolerance')
    return choice,dict(recorded_exact_minimum_start=recorded[1],independent_minimum_start=independent_best[1],
        selected_minus_independent_best=choice[0]-independent_best[0],original_arithmetic_replay_atol=1e-9,
        all_start_objectives_independently_replayed=True)

def check_reporting_calibration(train,native,k,fold,c):
    if c['status']!='converged':raise ValueError('Invalid fit cannot receive a valid score')
    initial=moments(train,native,k);theta=np.array(c['theta']);kind=c['confidence']['kind']
    if not np.isfinite(theta).all() or np.any(theta<BOUNDS[:,0]-1e-12) or np.any(theta>BOUNDS[:,1]+1e-12):raise ValueError('Observer parameter domain')
    np.testing.assert_allclose(theta[[1,3]],initial[[1,3]],rtol=0,atol=1e-12)
    if c['time_solver']['status']!=0:raise ValueError('Time fit not converged')
    result=replay(train,native,k,c,fold)
    if kind=='histogram':
        human=[r for r in train if flag(r.get('source_context_valid',True)) and human_valid(r,'C',k)]
        x,y=train_histogram(human,native)
        np.testing.assert_allclose(c['confidence']['x'],x,rtol=0,atol=1e-12);np.testing.assert_allclose(c['confidence']['y'],y,rtol=0,atol=1e-9)
    elif kind=='parametric':
        if c['fitted_free_parameters']!=5 or c['neural_repetitions_added']!=0:raise ValueError('Observer degrees of freedom/repetitions changed')
        v=np.array([i for i,r in enumerate(native) if r['choice']>=0]);nw=weights(native,False)[v]
        mg=float(np.average(np.log1p([native[i]['gap_hz'] for i in v]),weights=nw));center=initial[4]+initial[5]*mg
        starts=[initial[4:]]+[np.clip([center-s*mg,s,initial[6]],BOUNDS[4:,0],BOUNDS[4:,1]) for s in (.25,3.)]
        if len(c['attempts'])!=3:raise ValueError('Confidence start coverage changed')
        accepted=[]
        for a,start in zip(c['attempts'],starts):
            np.testing.assert_allclose(a['initial'],start,rtol=0,atol=1e-12)
            def loss(values):
                candidate=dict(theta=[*theta[:4],*values],confidence=dict(kind='parametric'))
                valid,pred=path_means(native,candidate);w=weights(native,False)[valid];vals=[]
                for noise,label in sorted({(r['noise_level'],r['true_label_vision']) for r in train}):
                    h=[r for r in train if (r['noise_level'],r['true_label_vision'])==(noise,label) and human_valid(r,'C',k)]
                    if not h:continue
                    truth=float(np.average([r['confidence_0_100'] for r in h],weights=weights(h,True)))
                    ix=[j for j,i in enumerate(valid) if (native[i]['noise_level'],native[i]['label'])==(noise,label)]
                    vals.append(abs(truth-np.average(pred['C'][ix],weights=w[ix]))/fold['norms']['C'] if ix else 1.)
                return float(np.mean(vals))
            first=loss(start);np.testing.assert_allclose(first,a['initial_objective'],rtol=0,atol=1e-9)
            if a['status']=='converged':
                values=np.array(a['theta']);value=loss(values)
                if not a['solver_success'] or not np.isfinite(value) or value>first+1e-8 or np.any(values<BOUNDS[4:,0]-1e-12) or np.any(values>BOUNDS[4:,1]+1e-12):raise ValueError('Invalid accepted confidence start')
                np.testing.assert_allclose(value,a['objective'],rtol=0,atol=1e-9);accepted.append((value,a['start']))
        if not accepted:raise ValueError('No converged confidence starts')
        choice,selection_proof=select_verified_start(c['attempts'],accepted,c['selected_start'])
        np.testing.assert_allclose(theta[4:],c['attempts'][choice[1]]['theta'],rtol=0,atol=0)
        np.testing.assert_allclose(choice[0],c['confidence_training_objective'],rtol=0,atol=1e-9)
    else:raise ValueError('Unregistered confidence model')
    target=make_target(train,k,norms=fold['norms'])
    return dict(status='verified',kind=kind,replay=result,time_optimality=time_vertex_check(target,native,c),selection_replay=selection_proof if kind=='parametric' else None,held_outcomes_used=False)
