"""TRAIN-only localization of a frozen connector's native transfer error.

No fitting or new neural run. Compare the fixed loss surrogate with actual
Wang choices, its own native-training support, and input available at choice.
An offline full-program predictor is not itself a causal neural readout.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import logsumexp, rel_entr
from behavioral.pilot.common import read, sha
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def require(value, message):
    if not value:
        raise ValueError(message)


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(ref):
    require(binding(ref['path']) == ref, 'Immutable diagnostic input changed')
    return read(ref['path'])


def geometry(rates, widths, latency=None):
    """Constant bin-rate integrals on the original integer0.1ms clock."""
    rates, widths = np.asarray(rates,float), np.asarray(widths,float)
    require(rates.ndim == 3 and rates.shape[1] == 30 and widths.shape == (30,) and
            np.isfinite(rates).all() and (rates >= 0).all(), 'Finite original nonnegative30bin rates required')
    ticks = np.rint(widths/.0001).astype(np.int64)
    require(np.all(ticks > 0) and np.allclose(ticks*.0001,widths,rtol=0,atol=1e-12) and ticks.sum() == 10000,
            'Registered1second window on0.1ms clock required')
    weights = np.broadcast_to(widths, rates.shape[:2]).copy()
    if latency is not None:
        latency = np.asarray(latency,float)
        require(latency.shape == (len(rates),) and np.isfinite(latency).all() and (latency >= 0).all(),
                'Actual finite neural latencies required')
        decision = np.rint(latency/.0001).astype(np.int64)
        left = np.r_[0,np.cumsum(ticks)[:-1]]
        weights = np.clip(decision[:,None]-left[None,:],0,ticks[None,:])*.0001
    full = np.sum(rates*weights[:,:,None],axis=1)
    early = np.sum(rates[:,:5]*weights[:,:5,None],axis=1)
    k = rates.shape[2]
    centre = lambda a:(a+1e-9)/(a.sum(axis=1,keepdims=True)+k*1e-9)-1/k
    amplitude = np.log1p(full.sum(axis=1)/(40*k))
    return centre(full), centre(early), amplitude, full.sum(axis=1)


def conditional_probabilities(full, early, amplitude, beta):
    logits = beta[0]*full
    if len(beta) == 3:
        logits = logits + beta[1]*early + beta[2]*amplitude[:,None]*early
    require(len(beta) in (1,3), 'Only the existing fixed full/drive_time surrogate allowed')
    return np.exp(logits-logsumexp(logits,axis=1,keepdims=True))


def paired_jsd(p, q, weights):
    midpoint = .5*(p+q)
    values = np.sum(.5*rel_entr(p,midpoint)+.5*rel_entr(q,midpoint),axis=1)/np.log(2)
    return float(np.average(values,weights=weights))


def describe(rates, widths, rows, beta, weights, support):
    require(all(r['choice'] >= 0 and not r['tie'] and not r['timeout'] for r in rows),
            'This registered conditional diagnostic requires the already observed all-unique pilot')
    full,early,amp,total = geometry(rates,widths)
    past_f,past_e,past_a,past_total = geometry(rates,widths,[r['L_s'] for r in rows])
    p = conditional_probabilities(full,early,amp,beta)
    past = conditional_probabilities(past_f,past_e,past_a,beta)
    y = np.array([r['choice'] for r in rows],int)
    basis = full[:,None,:] if len(beta)==1 else np.stack((full,early,amp[:,None]*early),axis=1)
    lower,upper = support
    out_of_box = np.any((basis<lower[None,:,None]-1e-12)|(basis>upper[None,:,None]+1e-12),axis=(1,2))
    observed = np.asarray([r['input_mean_hz'] for r in rows],float)
    expected = np.sum(rates*np.asarray(widths)[None,:,None],axis=1)
    np.testing.assert_allclose(expected,observed,rtol=1e-10,atol=1e-9)
    positive = total>0
    future = np.zeros(len(total))
    future[positive] = 1-past_total[positive]/total[positive]
    result = dict(conditional_native_choice_NLL=float(-np.average(np.log(p[np.arange(len(y)),y]),weights=weights)),
                  surrogate_argmax_native_agreement=float(np.average(p.argmax(axis=1)==y,weights=weights)),
                  input_program_after_decision_fraction=float(np.average(future[positive],weights=weights[positive])) if positive.any() else None,
                  zero_sensory_input_paths=int((~positive).sum()),
                  surrogate_future_input_JS_sensitivity=paired_jsd(p,past,weights),
                  surrogate_future_input_argmax_change_fraction=float(np.average(p.argmax(axis=1)!=past.argmax(axis=1),weights=weights)),
                  outside_own_native_TRAIN_marginal_box_fraction=float(np.average(out_of_box,weights=weights)),
                  mean_total_physical_Hz=float(np.average(total,weights=weights)),
                  median_total_physical_Hz=float(np.median(total)),mean_neural_latency_s=float(np.average([r['L_s'] for r in rows],weights=weights)))
    return result,p


def diagnose(registration, output):
    cpu,tick = time.process_time(),time.monotonic()
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve every diagnostic version')
    reg = read(registration)
    require(reg['schema']=='registered_native_connector_transfer_diagnostic_v1', 'Prospective diagnostic scope required')
    require(sha(__file__)==reg['source_sha256'], 'Registered diagnostic interpretation changed')
    reviewed = bound(reg['native_choice_review'])
    independent = bound(reg['independent_scoring_check'])
    require(reviewed['status']==independent['status']=='verified', 'Reviewed actual native choices required')
    inputs,fitplan,old = bound(reg['inputs']),bound(reg['fit_plan']),bound(reg['reference_bank'])
    teacher = bound(reg['native_teacher_inputs'])
    protocol = bound(reg['protocol'])
    records = []
    for task,spec in inputs['tasks'].items():
        plan = bound(spec);features=plan['features'];samples=features['samples'];widths=np.array(features['lengths_s'])
        require(binding(features['phi']['path'])==features['phi'] and binding(features['prior']['path'])==features['prior'],
                'Frozen feature/visual head changed')
        phi=np.load(features['phi']['path'],mmap_mode='r');prior=np.load(features['prior']['path'])
        old_rate=np.maximum(phi@prior,0)*(40*features['native_gain']/features['baseline_scale95'])
        reference_spec=next(j for j in old['jobs'] if j['task']==task)
        require(sha(reference_spec['endpoint_path'])==reference_spec['endpoint_sha256'], 'Reference endpoint changed')
        reference={r['index']:r for r in read_native(reference_spec['endpoint_path']) if r['repeat']==0 and r['split']=='test_noisy'}
        tspec=teacher['tasks'][task];require(binding(tspec['metadata']['path'])==tspec['metadata'] and binding(tspec['arrays']['path'])==tspec['arrays'],'Native teacher input changed')
        metadata=read(tspec['metadata']['path'])
        with np.load(tspec['arrays']['path'],allow_pickle=False) as z:ta={n:z[n] for n in ('full','early','amplitude')}
        for result in [v for v in reviewed['records'] if v['task']==task]:
            name,family=result['context'],result['family'];context=next(c for c in plan['contexts'] if c['name']==name)
            fold=next(f for f in protocol['tasks'][task]['folds'][context['grouping']] if f['fold']==context['fold'])
            require(context['train_signature']==fold['train_signature']==result['ownTRAIN_signature'],'Context TRAIN scope changed')
            allowed=set(fold['train_ids'])
            teacher_ids=[i for i,m in enumerate(metadata) if m['head_context'] in ('reference',name) and m['choice_unique'] and
                         (context['grouping']!='source' or m['source_id'] in allowed)]
            require(teacher_ids,'No original scoped native calibration rows')
            base=ta['full'][teacher_ids,None,:] if family=='full' else np.stack((ta['full'][teacher_ids],ta['early'][teacher_ids],ta['amplitude'][teacher_ids,None]*ta['early'][teacher_ids]),axis=1)
            support=(base.min(axis=(0,2)),base.max(axis=(0,2)))
            fitted_path=Path(reg['fit_plan']['path']).parent/task/name/family/'result.json';fitted=read(fitted_path)
            require(fitted['status']=='converged' and fitted['frozen_native_link']==context['links'][family], 'Valid frozen teacher/head result required')
            link=bound(context['links'][family]);beta=np.array(link['coefficients']);require(binding(fitted['evidence']['path'])==fitted['evidence'],'Learned evidence changed')
            rows=read_native(result['endpoint']['path']);ids=[r['index'] for r in rows]
            require(binding(context['targets']['path'])==context['targets'],'OwnTRAIN targets changed')
            with np.load(context['targets']['path']) as z:weights=z['full'][ids].sum(axis=1)
            with np.load(fitted['evidence']['path']) as z:raw=z['evidence'][ids];cached=z['predicted_conditional_diagnostic'][ids,:len(features['classes'])]
            rates=raw*fitted['scale_hz'];a,p=describe(rates,widths,rows,beta,weights,support)
            np.testing.assert_allclose(p,cached,rtol=1e-10,atol=1e-12)
            b,_=describe(old_rate[ids],widths,[reference[i] for i in ids],beta,weights,support)
            records.append(dict(task=task,context=name,family=family,native_paths=len(ids),candidate=a,paired_reference=b,
                                native_teacher_TRAIN_paths=len(teacher_ids),teacher_support_min=support[0].tolist(),teacher_support_max=support[1].tolist(),
                                human_choice_JS_error=result['candidate']['choice_jsd'],reference_human_choice_JS_error=result['reference']['choice_jsd']))
    require(len(records)==36,'All existing qualified native views required')
    report=dict(schema='native_connector_transfer_localization_diagnostic_v1',status='verified',registration=binding(registration),records=records,
                interpretation='Surrogate accuracy, marginal support and sensitivity to program bins after actual neural choice are diagnostic. The spiking circuit and connector remain causal. Marginal support is not a multivariate generalization guarantee.',
                conditional_on_actual_unique_choices=True,new_fits=0,new_native_paths=0,held_human_outcomes_read=False,observer_fit_performed=False,
                actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,human_fit_accepted=False,goal_complete=False)
    write_json(output,report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=diagnose(args.registration,args.output)
    print(dict(status=result['status'],views=len(result['records']),held_outcomes_read=False,new_fits=0))
