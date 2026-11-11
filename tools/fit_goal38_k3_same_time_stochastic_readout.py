"""One conditional K3 rival-readout parameter on archived source_0 counts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.special import logsumexp

from behavioral.research.human_spike_bridge import inner_assignment
from tools import audit_goal38_k3_same_time_rivals as bound
from tools.screen_goal38_k3_direction_radial import report_choice


WORK = bound.WORK
OUTPUT = bound.OUTPUT
TASK = '3class'
CLASSES = ('cow','dog','horse')
SIGNATURE = bound.SIGNATURE
BOUND_SHA = 'ea5ea85e38cd1ac3bd78626e6fc7c4cae1351c7caf5a6095f46463a3059d59bb'
REGISTRATION_SHA = '1639533ded45dd2a98dcfe97abb0da0983dde1b05160bb180a4479c863456313'
DIRECTION_PLAN_SHA = '15906895a3aada476e2c746e758a5f12711d2ec219a1ffd47f46af50f99491cc'
DIRECTION_SOURCE_SHA = 'ba15a6089ace18dd044c890ce46d0747ef4d6f96c149956c9dd6626354eeafc8'
BETA_MAX = 20.
ATOL = 1e-12
DRAW_NAMESPACE = 'goal38_K3_fixed_time_rival_one_draw_v1'
ARMS = ('original','uniform_eligible','fitted_eligible')
POLICY = dict(
    eligibility=bound.RULE, beta_bounds=[0.,BETA_MAX], inner_folds=3, exact_original_gate_and_dwell=True,
    class_score='Arithmetic mean of 501 rolling spike counts during the original observed dwell divided by 240, equivalent to mean firing rate divided by 20 Hz.',
    choice_probability='Softmax(beta*class_score) over simultaneously eligible populations only. Original unresolved paths retain their state. Conditional on an observed original decision; no new decision timing or hidden threshold.',
    training_objective='One nonnegative inverse temperature, common across classes, sources and noise. Original inner TRAIN weighted conditional log score from human counts in the eligible set. Outside-set choice counts contribute no conditional information and remain in every full-target validation score. A convex derivative bracket determines the unique interior solution or a bound.',
    evaluation='Out-of-inner-fold expected class shares on complete original ownTRAIN counts, condition-balanced choice JSD and accuracy MAE and pooled max response bias. Original deterministic and beta0 uniform eligible comparators receive the same archived activity and times.',
    finite_check='One predeclared common Gumbel-max draw using SHA256(namespace, original ref/version/batch/slot/seed, response population token), independent of stimulus source, true class, noise and human outcome. Same realization for both stochastic arms. This is an observation-layer sensitivity, not extra neural repetitions.',
    draw_namespace=DRAW_NAMESPACE,
    acceptance='Expected fitted JSD and accuracy MAE improve versus both comparators and pass original human-human margins; pooled bias no worse than original; exactly two timeouts and zero ties. Finite-draw sensitivity is reported separately. No held validation or promotion follows automatically.',
    interpretation='R0 per image, same cohort, conditional on an existing human-TRAIN head learned on full outer source_0. Only the new readout parameter is cross-fitted across original inner source blocks. This is not an end-to-end independent prediction test and does not alter native outputs or measure neural uncertainty.',
)


def need(ok, detail):
    bound.need(ok, detail)


def checked(ref):
    return bound.checked(ref)


def read(path):
    return bound.archive.read(path)


def ref(path, sha):
    return dict(path=str(path),sha256=sha)


def register(output):
    cpu, wall = time.process_time(), time.perf_counter()
    bound_ref = ref(OUTPUT/'K3_same_time_rival_bound_01.json', BOUND_SHA)
    previous = read(checked(bound_ref))
    lock_ref = ref(OUTPUT/'K3_same_time_rival_registration_01.json', REGISTRATION_SHA)
    prior = read(checked(lock_ref))
    old_scope = ref(OUTPUT/'K3_direction_radial_registration_01.json', DIRECTION_PLAN_SHA)
    target_proof = read(checked(old_scope))
    need(previous['registration']==lock_ref and previous['source']==bound.archive.bind(bound.__file__)
         and previous['status']=='optimistic_necessary_bounds_hold_only' and all(previous['necessary_guards'].values())
         and previous['held_outcomes_read'] is False and previous['original_paths']==420
         and target_proof['original_ownTRAIN_signature']==SIGNATURE and target_proof['held_outcomes_allowed'] is False,
         'Require verified same-time physical support and original sealed target proof')
    refs = dict(same_time_bound=bound_ref, bound_registration=lock_ref, target_proof=old_scope,
                physical_source=previous['source'], score_source=ref(Path(report_choice.__code__.co_filename),DIRECTION_SOURCE_SHA),
                targets=target_proof['inputs']['counts'], worker=target_proof['inputs']['worker_plan'],
                protocol=prior['inputs']['protocol'], frozen_inputs=prior['inputs']['frozen_inputs'])
    for item in refs.values():
        checked(item)  # Bind the target container before loading any of its choice arrays.
    return bound.publish(output,dict(schema='goal38_K3_same_time_stochastic_readout_registration_v1',
                                     status='sealed_before_loading_targets', task=TASK, context='source_0',
                                     source=bound.archive.bind(__file__), recorded_at=bound.archive.utc_now(),
                                     inputs=refs, policy=POLICY, train_signature=SIGNATURE, ownTRAIN_paths=420,
                                     original_observations=8400, original_margins=prior['original_margins'],
                                     target_arrays_opened=False, outer_held_allowed=False,
                                     registration_process_seconds=time.process_time()-cpu,
                                     registration_wall_seconds=time.perf_counter()-wall))


def dwell_scores(rolling, tick, choice):
    eligible = bound.eligible_now(rolling,tick,choice)
    if choice < 0:
        return dict(eligible=eligible, scores=None)
    start = tick - bound.RULE['dwell_elapsed_ticks']
    score = rolling[:,start:tick+1].mean(axis=1)/bound.RULE['strict_rolling_count_threshold']
    need(np.all(np.isfinite(score)) and np.all(score[list(eligible)]>1.), 'Actual eligible class score invalid')
    return dict(eligible=eligible,scores=score)


def physical_paths(prior, score_inputs):
    refs = prior['inputs']
    first = read(checked(refs['previous_registration']))
    archived = read(checked(refs['previous_result']))
    replay = bound.replay_source(refs['source'])
    replay.__globals__['eligible_now'] = dwell_scores  # Private namespace of the verified archived primitive.
    paths, used = replay(first,archived['per_path_attainable_ticks'])
    ids = np.asarray(prior['image_indices'])
    need(used==archived['exact_input_artifacts'] and len(used)==81 and [r['index'] for r in paths]==ids.tolist(),
         'Original same-time trajectory/slot support changed')
    physical = {r['index']:r['physical_path'] for r in archived['per_path_attainable_ticks']}
    protocol = read(checked(score_inputs['protocol']))['tasks'][TASK]
    outer = protocol['folds']['source'][0]
    worker = read(checked(score_inputs['worker']))
    context, = (c for c in worker['contexts'] if c['name']=='source_0')
    need(outer['train_signature']==context['train_signature']==SIGNATURE and context['targets']==score_inputs['targets']
         and set(outer['train_ids'])==set(prior['owned_sources']) and not set(prior['owned_sources']) & set(outer['validation_ids']),
         'OwnTRAIN grouped context changed')
    rows = [worker['features']['samples'][i] for i in ids]
    grouping = inner_assignment([dict(source_id=r['source_id'],true_label_vision=r['label']) for r in rows], 'source',3)
    inner = np.array([grouping[r['source_id']] for r in rows])
    labels, noise = (np.asarray([row[name] for row in rows]) for name in ('label','noise_level'))
    need(np.bincount(inner).tolist()==[150,135,135] and len(set(grouping))==84
         and all((r['label'],r['noise'])==(y,n) for r,y,n in zip(paths,labels,noise,strict=True)),
         'Original physical class or validation groups changed')
    choice = np.asarray([r['original_choice'] for r in paths])
    ready = np.zeros((420,3),dtype=bool)
    score = np.zeros((420,3))
    for i,r in enumerate(paths):
        record = r['ready']
        if choice[i]>=0:
            ready[i,list(record['eligible'])]=True
            score[i]=record['scores']
    need(np.array_equal(ready.any(axis=1),choice>=0) and int(np.sum(ready.sum(1)>1))==387
         and sum(choice<0)==2 and all(ready[i,k] for i,k in enumerate(choice) if k>=0),
         'Preserved eligibility/timeout support changed')
    return ids, labels, noise, inner, choice, ready, score, physical, len(used)


def choice_shares(score, ready, beta):
    out = np.zeros((len(score),5),dtype=np.float64)
    valid = ready.any(1)
    logits = np.where(ready[valid],beta*score[valid],-np.inf)
    out[valid,:3] = np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
    out[~valid,4] = 1.
    need(np.allclose(out.sum(1),1.,rtol=0.,atol=ATOL) and np.array_equal(out[:,:3]>0.,ready), 'Choice support changed')
    return out


def fit_beta(x, ready, counts):
    use = ready.any(1)
    x, ready, counts = x[use],ready[use],counts[use]
    eligible = np.where(ready,counts,0.)
    mass = eligible.sum(1)
    need(np.any((ready.sum(1)>1)&(mass>0.)), 'No eligible competing human choice information')

    def loss_gradient(beta):
        logits = np.where(ready,beta*x,-np.inf)
        normalizer = logsumexp(logits,axis=1)
        p = np.exp(logits-normalizer[:,None])
        signed = (eligible*x).sum(1)
        loss = float(np.sum(mass*normalizer-beta*signed))
        gradient = float(np.sum(mass*(p*x).sum(1)-signed))
        return loss,gradient

    start, grad_start = loss_gradient(0.)
    stop, grad_stop = loss_gradient(BETA_MAX)
    if grad_start>=0.:
        beta = 0.
        location = 'lower_bound'
    elif grad_stop<=0.:
        beta = BETA_MAX
        location = 'upper_bound'
    else:
        low, high = 0., BETA_MAX
        for _ in range(72):
            middle = (low+high)/2.
            if loss_gradient(middle)[1]<0.:
                low=middle
            else:
                high=middle
        beta = (low+high)/2.
        location = 'interior'
    loss, gradient = loss_gradient(beta)
    need(np.isfinite([start,stop,loss,gradient]).all() and loss<=min(start,stop)+ATOL
         and (abs(gradient)<=ATOL if location=='interior' else gradient>=-ATOL if location=='lower_bound' else gradient<=ATOL),
         'Bounded one-parameter conditional optimum did not verify')
    return dict(beta=beta, optimum=location, start_loss=start, end_loss=loss, gradient=gradient,
                eligible_human_target_mass=float(mass.sum()),
                unavailable_human_target_mass=float(counts.sum()-mass.sum()),
                conditional_training_paths=len(x), outcome_probability_added_for_unavailable_class=False)


def common_noise(indices, physical):
    result = np.empty((len(indices),3))
    for row,index in enumerate(indices):
        p = physical[index]
        fields = [p[k] for k in ('ref','version','batch','slot','seed')]
        for k,name in enumerate(CLASSES):
            key = json.dumps([DRAW_NAMESPACE,*fields,name],separators=(',',':')).encode()
            bits = int.from_bytes(sha256(key).digest()[:8],'big')>>12
            uniform = (bits+.5)*2.**-52
            result[row,k] = -math.log(-math.log(uniform))
    return result


def finite_draw(score, ready, betas, common):
    valid = ready.any(1)
    logits = np.where(ready[valid],betas[valid,None]*score[valid]+common[valid],-np.inf)
    choices = np.full(len(score),4,dtype=int)
    choices[valid] = logits.argmax(1)
    need(np.all(ready[np.flatnonzero(valid),choices[valid]]), 'Finite draw selected an unavailable response')
    return np.eye(5)[choices]


def evaluate(path,digest,output):
    cpu,wall = time.process_time(),time.perf_counter()
    registration = bound.archive.bind(path)
    reg = read(path)
    need(registration['sha256']==digest and path.resolve().is_relative_to(OUTPUT)
         and reg['schema']=='goal38_K3_same_time_stochastic_readout_registration_v1'
         and reg['status']=='sealed_before_loading_targets' and reg['policy']==POLICY and reg['source']==bound.archive.bind(__file__)
         and reg['outer_held_allowed'] is False and reg['target_arrays_opened'] is False and not output.exists(),
         'Use the exact immutable registered readout')
    refs=reg['inputs']
    for item in refs.values():
        checked(item)
    prior = read(checked(refs['bound_registration']))
    ids,labels,noise,inner,choice,ready,score,physical,files = physical_paths(prior,refs)
    with np.load(checked(refs['targets']),allow_pickle=False) as data:
        full,train,valid = (data[k] for k in ('full','inner_train','inner_valid'))
    need(full.shape==(540,3) and train.shape==valid.shape==(3,540,3) and all(
        a.dtype==np.float64 and np.isfinite(a).all() and (a>=0.).all() for a in (full,train,valid))
        and np.array_equal(np.flatnonzero(full.sum(1)),ids),'Only original ownTRAIN pooled counts may enter scoring')
    owned = full[ids]
    weights = owned.sum(1)
    h = owned/weights[:,None]
    need(np.allclose(20*h,np.rint(20*h),atol=1e-10,rtol=0.) and abs(weights.sum()-1.)<=ATOL,
         'Exact original human image-level denominator must remain 20')
    target = np.pad(h,((0,0),(0,2)))
    baseline = np.eye(5)[np.where(choice>=0,choice,4)]
    uniform = choice_shares(score,ready,0.)
    model = np.zeros_like(baseline)
    betas=np.zeros(420)
    fits=[]
    for fold in range(3):
        validation = inner==fold
        training = ~validation
        need(np.array_equal(np.flatnonzero(train[fold].sum(1)),ids[training])
             and np.array_equal(np.flatnonzero(valid[fold].sum(1)),ids[validation])
             and not set(ids[training]) & set(ids[validation]), 'An inner-validation source entered fitting')
        for source, use in ((train[fold],training),(valid[fold],validation)):
            scoped=source[ids[use]]
            need(np.allclose(scoped/scoped.sum(1,keepdims=True),h[use],rtol=0.,atol=ATOL),'Inner target fractions differ')
        fit=fit_beta(score[training],ready[training],train[fold,ids[training]])
        beta=fit['beta']
        betas[validation]=beta
        model[validation]=choice_shares(score[validation],ready[validation],beta)
        oof = {}
        for name,arm in zip(ARMS,(baseline,uniform,model),strict=True):
            measured=report_choice(arm[validation],target[validation],weights[validation],labels[validation],noise[validation])
            oof[name]={k:measured[k] for k in ('fractional_target_Brier','choice_jsd','accuracy_mae','max_response_bias')}
        fits.append(dict(fold=fold,training_paths=int(training.sum()),validation_paths=int(validation.sum()),fit=fit,oof=oof))
    common = common_noise(ids,physical)
    expected = {name:report_choice(arm,target,weights,labels,noise) for name,arm in zip(ARMS,(baseline,uniform,model),strict=True)}
    finite = {name:report_choice(arm,target,weights,labels,noise) for name,arm in zip(
        ARMS,(baseline,finite_draw(score,ready,np.zeros(420),common),finite_draw(score,ready,betas,common)),strict=True)}
    for arm in (expected,finite):
        need(all(abs(r['zero_fraction']-2/420.)<=ATOL and r['tie_fraction']==0. for r in arm.values()), 'Original omissions/ties changed')
    old = read(checked(refs['same_time_bound']))['baseline']
    need(all(abs(expected['original'][k]-old[k])<=ATOL for k in ('choice_jsd','accuracy_mae','max_response_bias')),
         'Original response metrics did not reproduce')
    metrics = expected['fitted_eligible']
    guards = dict(
        better_JSD_than_both=all(metrics['choice_jsd']<expected[a]['choice_jsd']-ATOL for a in ARMS[:2]),
        better_accuracy_MAE_than_both=all(metrics['accuracy_mae']<expected[a]['accuracy_mae']-ATOL for a in ARMS[:2]),
        JSD_human_human_margin=metrics['choice_jsd']<=reg['original_margins']['choice_jsd']+ATOL,
        accuracy_human_human_margin=metrics['accuracy_mae']<=reg['original_margins']['accuracy']+ATOL,
        bias_no_worse=metrics['max_response_bias']<=expected['original']['max_response_bias']+ATOL,
        original_ties_and_timeouts_preserved=True)
    focal=(labels==0)&(noise==.92)
    cow92={mode:{name:next(row for row in val['cells'] if row['class_name']=='cow' and row['noise']==.92)
                 for name,val in arms.items()} for mode,arms in (('expected',expected),('fixed_one_draw',finite))}
    return bound.publish(output,dict(schema='goal38_K3_same_time_stochastic_readout_ownTRAIN_v1',
        status='original_choice_guards_passed_ownTRAIN_only' if all(guards.values()) else 'original_choice_guards_not_passed',
        registration=registration, source=bound.archive.bind(__file__), task=TASK, context='source_0',
        original_images=420, original_observations=8400, original_readout_tick_and_timeout_unchanged=True,
        raw_archive_files_rehashed=files, alternative_finite_draw_is_observation_only=True,
        novel_neural_repetitions=0, new_native_paths=0, fitted_parameter_count_per_fold=1, fits=fits,
        expected_shares=expected, fixed_one_draw=finite, expected_primary_guards=guards,
        cow92=dict(eligible_dog_paths=int(ready[focal,1].sum()), human_and_model_cells=cow92),
        scope=POLICY['interpretation'], raw_human_rows_read=False, outer_held_outcomes_read=False,
        no_confidence_or_timing_fit=True, written_per_path_alternative_responses=False,
        human_fit_accepted=False, model_promoted=False, goal_complete=False,
        process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest='action',required=True)
    actions.add_parser('register').add_argument('--output',type=Path,required=True)
    run=actions.add_parser('evaluate')
    run.add_argument('--registration',type=Path,required=True)
    run.add_argument('--sha256',required=True)
    run.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(register(args.output) if args.action=='register' else evaluate(args.registration,args.sha256,args.output)))
