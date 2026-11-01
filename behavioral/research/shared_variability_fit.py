"""Outer-TRAIN-only calibration, constrained GP proposals and model selection.

These functions accept no held responses. GP predictions only propose a new
sensory amplitude; no surrogate output is substituted for a native Wang run.
"""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF,WhiteKernel
from behavioral.pilot.common import fingerprint,read,sha
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.pooled_observation import make_target,fit_staged
from behavioral.research.pooled_confidence_support import fit_parametric
from tools.kaggle_parallel_vision import write_json

REFERENCE='unchanged'
FAMILIES=('bounded_normal_per_bin','bounded_normal_per_trial')
GUARD_TOLERANCE=.001


def train_cases(human_train,native_bank,norms,k,output,*,deadline,histogram_limit=.35,parametric_limit=1.65,progress=None):
    """Fit the registered empirical observer for each exact TRAIN/native set.

    Failed attempts remain failed, with no automatic restart. Cached completed
    fits require identical TRAIN, native rows, norms and computational limits.
    """
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    sources={r['source_id'] for r in human_train};signature=training_signature(human_train)
    target=make_target(human_train,k,norms=norms);cases={}
    root=Path(__file__).resolve().parents[2]
    code={n:sha(root/n) for n in ('behavioral/research/shared_variability_fit.py',
        'behavioral/research/pooled_observation.py','behavioral/research/pooled_confidence_support.py')}
    for name,entry in native_bank.items():
        rows=[r for r in entry['rows'] if r['source_id'] in sources]
        if {r['source_id'] for r in rows}!=sources:raise ValueError('Native TRAIN image coverage is incomplete')
        key=fingerprint(dict(train_signature=signature,native_rows=rows,norms=norms,
            histogram_limit=histogram_limit,parametric_limit=parametric_limit,code_sha256=code))
        path=output/(name+'.json')
        if path.exists():
            case=read(path)
            if case['cache_key']!=key:raise ValueError('Never reuse another TRAIN/model observer')
            cases[name]=case;continue
        if time.monotonic()>=deadline:raise TimeoutError('Retained local task deadline; no retry')
        case=dict(id=name,status='running',cache_key=key,train_signature=signature,native_rows=len(rows),
            specification=entry['specification'],native_proof=entry['native_proof'],calibrations={})
        if entry.get('readout_eligible') is not True:
            case['status']='ineligible_native_controls';write_json(path,case);cases[name]=case;continue
        write_json(path,case);started=time.monotonic()
        if progress:progress(dict(stage='same_TRAIN_observer_fit',candidate=name))
        try:
            nt=make_native(rows,k)
            hist=fit_staged(target,nt,'histogram',deadline=min(deadline,time.monotonic()+histogram_limit),max_nfev=2000)
            case['calibrations']['histogram']=hist;write_json(path,case)
            param=fit_parametric(target,nt,hist,deadline=min(deadline,time.monotonic()+parametric_limit),max_nfev=2000)
            case['calibrations']['parametric']=param
            if hist['status']=='converged' and param['status']=='converged':
                case.update(status='converged',training=param['training'])
            else:case['status']='failed_calibration'
        except Exception as exc:case.update(status='failed_calibration',error=type(exc).__name__+': '+str(exc))
        case['wall_seconds']=time.monotonic()-started;write_json(path,case);cases[name]=case
    return cases


def selectable(case,reference):
    return (case.get('status')=='converged' and reference.get('status')=='converged'
        and all(np.isfinite(case['training'][m]) and case['training'][m]<=reference['training'][m]+GUARD_TOLERANCE
                for m in ('choice_jsd','accuracy_mae')))


def select_train(cases,allowed):
    """A fold cannot use a proposal derived from another fold's held outcomes."""
    allowed=set(allowed)
    if REFERENCE not in allowed or REFERENCE not in cases:raise ValueError('Own unchanged reference required')
    reference=cases[REFERENCE]
    valid=[(name,c) for name,c in cases.items() if name in allowed and selectable(c,reference)]
    if not valid:return dict(status='no_valid_candidate',selected=None)
    def key(pair):
        name,c=pair;spec=c['specification'];condition=spec['condition']
        return c['training']['total'],spec['relative_sigma'],condition!='unchanged',condition!='mean_matched',name
    name,case=min(valid,key=key)
    return dict(status='selected_from_own_TRAIN',selected=name,train_signature=case['train_signature'],
        allowed_candidates=sorted(allowed),selection_training_score=case['training']['total'],
        choice_guard_tolerance=GUARD_TOLERANCE,held_outcomes_used=False)


def _prediction(x,y,grid):
    kernel=RBF(.5,length_scale_bounds='fixed')+WhiteKernel(1e-6,noise_level_bounds='fixed')
    gp=GaussianProcessRegressor(kernel=kernel,optimizer=None,normalize_y=True,random_state=0)
    gp.fit(np.asarray(x,float)[:,None],np.asarray(y,float))
    return gp.predict(grid[:,None],return_std=True)


def propose(cases,allowed):
    """One constrained expected-improvement proposal using this TRAIN only."""
    allowed=set(allowed);reference=cases.get(REFERENCE)
    if reference is None or reference.get('status')!='converged':return dict(status='no_converged_reference',proposal=None)
    eligible=[c for name,c in cases.items() if name in allowed and selectable(c,reference)]
    best=min(c['training']['total'] for c in eligible)
    suggestions=[]
    for family in FAMILIES:
        observed=[c for name,c in cases.items() if name in allowed and c.get('status')=='converged'
                  and c['specification']['condition'] in ('unchanged',family)]
        if len(observed)<2:continue
        x=[c['specification']['relative_sigma'] for c in observed]
        if len(set(x))<2:continue
        grid=np.linspace(0,1.5,257)
        grid=grid[np.all(np.abs(grid[:,None]-np.asarray(x)[None])>1e-8,axis=1)]
        means,std=_prediction(x,[c['training']['total'] for c in observed],grid)
        safe=np.maximum(std,1e-12);delta=best-means;z=delta/safe
        acquisition=np.maximum(delta*norm.cdf(z)+safe*norm.pdf(z),0.)
        for metric in ('choice_jsd','accuracy_mae'):
            m,s=_prediction(x,[c['training'][metric] for c in observed],grid)
            acquisition*=norm.cdf((reference['training'][metric]+GUARD_TOLERANCE-m)/np.maximum(s,1e-12))
        idx=int(np.argmax(acquisition))
        suggestions.append(dict(condition=family,relative_sigma=float(grid[idx]),expected_improvement=float(acquisition[idx])))
    if not suggestions:return dict(status='insufficient_converged_TRAIN_points',proposal=None)
    chosen=min(suggestions,key=lambda r:(-r['expected_improvement'],r['relative_sigma'],r['condition']))
    if chosen['expected_improvement']<=1e-12:return dict(status='no_positive_expected_improvement',proposal=None)
    return dict(status='native_forward_required',proposal=chosen,
        paired_control=dict(condition='mean_matched',relative_sigma=chosen['relative_sigma']),
        observed_training_candidates=sorted(allowed),held_outcomes_used=False,
        algorithm='Fixed RBF(.5)+jitter1e-6 constrained GP expected improvement on257amplitudes in[0,1.5]',
        interpretation='Surrogate proposal only; no reported model score until actual full-Wang outputs are verified')
