"""Bound K3 alternative choices at the original decision tick using saved counts."""

from argparse import ArgumentParser
import ast
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

from tools import audit_goal37_k3_readout_bounds as archive
from tools.kaggle_parallel_vision import state_lock, write_json


ROOT = archive.ROOT
WORK = ROOT.parent / 'work'
OUTPUT = WORK / 'pooled_human_fit_20261111_v38'
PRIOR_WORK = WORK / 'pooled_human_fit_20261111_v37'
SIGNATURE = 'c7a195f91c4bb112ed11280be60c8cbda40eaffb62c1cc2a8e6d403e74f8477d'
HEAD = '9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591'
ARCHIVE_SOURCE_SHA = 'f01c317b70635dde8666b70868058f8dbfe86f686e72985be85c28d842cdb53f'
PRIOR_REGISTRATION_SHA = '194db7d3496085e03cfccd3ea43d660504d94ff51d6c157ec897f12b4a07ea66'
PRIOR_BOUND_SHA = 'baf061279b202b3c54b77511810d6048c338ef764702e099a459c74f070290ae'
ORIGINAL_PROTOCOL_SHA = 'a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518'
RULE = dict(dt_ms=.1, clock_samples=30000, onset_tick=500, availability_gate_tick=3000,
            exact_observed_decision_tick=True, population_size=240, trailing_rate_ticks=500,
            dwell_elapsed_ticks=500, dwell_includes_both_endpoints=True, dwell_samples=501,
            threshold_hz=20., strict_rolling_count_threshold=240, rival_unique_leader_required=False,
            original_timeouts_fixed=2, original_ties_fixed=0)
LIMITS = dict(
    focal_cell=dict(true_class='cow', noise=.92, alternative='dog', minimum_extra_eligible_paths=5),
    margin_source='Original source_0 TRAIN human-human JSD and accuracy MAE margins.',
    stopping='Falsify the fixed-time focal readout explanation if fewer than five additional Cow92 dog paths are eligible. Independently falsify global margin feasibility if either separate optimistic lower bound exceeds its original margin or the minimum pooled response bias exceeds reference. A passing bound is only a prerequisite; it does not select or fit a readout.',
    fractional_relaxation='Each resolved path may allocate arbitrary unit probability across simultaneously eligible classes; original timeouts remain fixed. Per-cell coordinate intervals with total mass are exact for three possible classes because every nontrivial subset has size one or a singleton complement. Separately minimized JSD and accuracy cannot be interpreted as a joint solution.',
)


def need(ok, message):
    archive.need(ok, message)


def checked(ref):
    path = archive.checked(ref).resolve()
    need(path.is_relative_to(WORK) or path.is_relative_to(ROOT), 'Bound project file escaped the workspace')
    return path


def publish(path, value):
    path = path.resolve()
    need(path.is_relative_to(OUTPUT) and path.parent.is_dir(), 'Use a fresh Goal38 work output')
    need(len(json.dumps(value, allow_nan=False).encode()) < 2**20, 'Unexpected durable output size')
    with state_lock(path.with_suffix('.lock')):
        need(not path.exists(), 'Never overwrite an immutable registration or result')
        write_json(path, value)
    return archive.bind(path)


def register(path):
    cpu, start = time.process_time(), time.perf_counter()
    prior_ref = dict(path=str(PRIOR_WORK/'K3_t11_readout_bound_registration_01.json'), sha256=PRIOR_REGISTRATION_SHA)
    prior = archive.read(checked(prior_ref))
    previous_bound = dict(path=str(PRIOR_WORK/'K3_t11_readout_bound_01.json'), sha256=PRIOR_BOUND_SHA)
    previous_review = archive.bind(ROOT/'research/GOAL37_K3_T11_READOUT_BOUND_REVIEW_20261111.json')
    bias_reference = archive.bind(ROOT/'research/GOAL37_K3_COMPETITION_HISTORY_REVIEW_20261111.json')
    review = archive.read(checked(previous_review))
    bias_proof = archive.read(checked(bias_reference))
    need(review['producer'] == previous_bound and review['registration'] == prior_ref
         and review['verified_raw_paths'] == 420 and review['held_human_outcomes_read'] is False
         and prior['source']['sha256'] == ARCHIVE_SOURCE_SHA and prior['frozen_head_sha256'] == HEAD
         and prior['ownTRAIN_signature'] == SIGNATURE and prior['protocol']['sha256'] == ORIGINAL_PROTOCOL_SHA
         and bias_proof['previous_cost_review'] == previous_review and bias_proof['verified_ownTRAIN_paths'] == 420
         and bias_proof['held_human_outcomes_read'] is False,
         'The independent original ownTRAIN archive proof changed')
    refs = dict(previous_registration=prior_ref, previous_result=previous_bound, previous_review=previous_review,
                original_bias_review=bias_reference,
                **{name:prior[name] for name in ('source','protocol','frozen_inputs','native_endpoints','native_bank',
                                                 'exact_job_inventory','exact_t11_objective','target_review')})
    for ref in refs.values():
        checked(ref)  # Bind previous scores and the full endpoint stream without opening their outcome rows.
    protocol = archive.read(checked(refs['protocol']))['tasks']['3class']
    fold = protocol['folds']['source'][0]
    with np.load(checked(refs['frozen_inputs']), allow_pickle=False) as frozen:
        indices, sources, labels, noise = (frozen[k] for k in ('index','source_ids','labels','noise'))
    need(fold['train_signature'] == SIGNATURE and len(indices) == len(set(indices)) == 420
         and len(set(sources)) == 84 and set(sources) == set(fold['train_ids'])
         and not set(sources) & set(fold['validation_ids']) and fold['train_rows'] == 8400
         and Counter(zip(noise,labels)) == Counter({(n,c):28 for n,c in archive.GROUPS}), 'OwnTRAIN membership changed')
    return publish(path, dict(schema='goal38_K3_same_time_rival_bound_registration_v1', status='sealed_before_new_analysis',
                             recorded_at=archive.utc_now(), source=archive.bind(__file__), inputs=refs, rule=RULE, guards=LIMITS,
                             task='3class', context='source_0', head_sha256=HEAD, train_signature=SIGNATURE,
                             image_indices=indices.tolist(), owned_sources=sorted(set(sources)), images=420,
                             human_observations_represented=8400, prior_pooled_targets_unchanged=True,
                             original_archived_policy=prior['archived_policy'], original_margins=prior['locked_original_margins'],
                             original_reference_bias_guard=bias_proof['choice_metrics']['reference']['max_response_bias'],
                             outcome_rows_opened=False, outer_held_allowed=False, new_native_paths=0,
                             registration_process_seconds=time.process_time()-cpu,
                             registration_wall_seconds=time.perf_counter()-start))


def original_owned_rows(identity, saved):
    """Rebuild the previously verified ownTRAIN projection without opening held endpoint rows."""
    need(len(saved) == len(identity) == 420 and {r['index'] for r in saved} == set(identity), 'Owned endpoint support changed')
    batches = defaultdict(list)
    for row in saved:
        idx, choice, tick, p = (row[k] for k in ('index','original_choice','original_decision_tick','physical_path'))
        src,label,noise,_ = identity[idx]
        need((label,noise) == (row['label'],row['noise']) and choice in (-1,0,1,2)
             and (tick == -1 if choice == -1 else RULE['availability_gate_tick'] + RULE['dwell_elapsed_ticks'] <= tick < RULE['clock_samples'])
             and p['version'] == 1 and p['seed'] == 2026110201,
             'An original exact ownTRAIN endpoint changed')
        batches[p['batch']].append(dict(index=idx, source_id=src, label=label, noise_level=noise, repeat=0,
                                      slot=p['slot'], expected_slot=p['slot'], batch=p['batch'], native_seed=p['seed'],
                                      physical_native_path=p, choice=choice, tie=False, timeout=choice<0,
                                      L_s=(tick*.1-50.)/1000. if choice>=0 else None, original_decision_tick=tick))
    return batches


def eligible_now(rolling, tick, choice):
    if choice < 0:
        need(tick == -1, 'Original timeout unexpectedly had a decision tick')
        return (3,)
    begin = tick - RULE['dwell_elapsed_ticks']
    need(begin >= RULE['availability_gate_tick'], 'Fixed dwell began before the locked gate')
    window = rolling[:,begin:tick+1]
    need(window.shape == (3, RULE['dwell_samples']), 'Fixed dwell must contain 501 rolling-count observations')
    ready = tuple(np.flatnonzero(np.all(window > RULE['strict_rolling_count_threshold'], axis=1)).tolist())
    need(choice in ready, 'New eligibility excluded the original archived winner')
    return ready


def replay_source(prior_source):
    """Retain the prior archived count/slot/source verification verbatim."""
    path = checked(prior_source)
    need(prior_source['sha256'] == ARCHIVE_SOURCE_SHA, 'Original readout primitive changed')
    text = path.read_text(encoding='utf-8')
    fn, = (n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == 'raw_reachability')
    source = ast.get_source_segment(text, fn)
    first, last = '\n    batches = defaultdict(list)', '\n    out = []'
    need(source.count(first) == source.count(last) == 1, 'Pinned exact-archive row loader changed')
    start, stop = source.index(first), source.index(last)
    source = source[:start] + '\n    batches = original_owned_rows(identity, prior_paths)' + source[stop:]
    source = source.replace('def raw_reachability(plan):', 'def raw_eligibility(plan, prior_paths):', 1)
    old = '\n            modes = {mode: first_crossings'
    end = '\n    need(sum(row["original_choice"]'
    need(source.count(old) == source.count(end) == 1, 'Pinned exact replay endpoint changed')
    start, stop = source.index(old), source.index(end)
    source = source[:start] + '''
            need(at == row['original_decision_tick'], 'Exact recorded completion tick did not replay')
            out.append(dict(index=idx, label=label, noise=noise, original_choice=choice,
                            original_decision_tick=at, ready=eligible_now(rolling[i], at, choice)))''' + source[stop:]
    context = dict(vars(archive), original_owned_rows=original_owned_rows, eligible_now=eligible_now)
    exec(compile(source, str(path), 'exec'), context)
    return context['raw_eligibility']


def fractional_bounds(low, high, target):
    """Exact separate per-cell minimum JSD on the box-simplex relaxation."""
    h = np.asarray(target, dtype=np.float64)
    lower, upper = np.asarray(low,dtype=np.float64), np.asarray(high,dtype=np.float64)
    need(lower.sum() <= 1.+1e-12 and upper.sum() >= 1.-1e-12
         and np.all((lower>=0.) & (lower<=upper)) and np.all(h[:3]>0.) and h[3]==0.
         and lower[3]==upper[3], 'Invalid fixed-time support or target')
    # The Lagrange multiplier makes p_k proportional to h_k where neither limit binds.
    # Human timeout mass is zero and its modeled probability is fixed.
    lo, hi = 0., float(np.max(upper[:3]/h[:3]))+1.
    for _ in range(80):
        mid = (lo+hi)*.5
        p = np.clip(mid*h, lower, upper)
        if p.sum() < 1.:
            lo = mid
        else:
            hi = mid
    p = np.clip((lo+hi)*.5*h,lower,upper)
    need(abs(float(p.sum())-1.) <= 1e-12, 'Fixed-time minimum JSD mass did not reconcile')
    return archive.jsd(p.tolist(), h.tolist())


def summarize(paths, prior, guards):
    groups = defaultdict(list)
    for path in paths:
        groups[path['noise'],path['label']].append(path)
    targets = {(r['noise'],r['label']):r['counts'] for r in prior['targets']}
    need(set(groups) == set(targets) == archive.GROUPS and all(len(v)==28 for v in groups.values()), 'Exact ownTRAIN cells changed')
    cells, all_baseline, all_human, all_low, all_high = [], np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
    for (noise,label), rows in sorted(groups.items()):
        observed = Counter(r['original_choice'] for r in rows)
        baseline = [observed[k] for k in (0,1,2,-1)]
        low = [sum(r['ready'] == (k,) for r in rows) for k in range(4)]
        high = [sum(k in r['ready'] for r in rows) for k in range(4)]
        human = targets[noise,label]
        need(all(l <= v <= h for l,v,h in zip(low,baseline,high,strict=True)) and sum(human)==560
             and low[3]==high[3]==baseline[3], 'An original choice or timeout disappeared')
        h = np.asarray(human)/560.
        lower = np.asarray(low)/28.
        upper = np.asarray(high)/28.
        accuracy = max(Fraction(low[label],28)-Fraction(human[label],560),
                       Fraction(human[label],560)-Fraction(high[label],28),Fraction(0))
        cells.append(dict(noise=noise, label=label, class_name=archive.CLASSES[label], images=28, human_observations=560,
                          human_counts=human, baseline_counts=baseline, eligible_count_upper=high, singleton_count_lower=low,
                          extra_ready_counts=[a-b for a,b in zip(high,baseline,strict=True)],
                          multi_ready_paths=sum(len(r['ready'])>1 for r in rows),
                          archived_jsd=archive.jsd(baseline,human), archived_accuracy_mae=float(archive.class_error(baseline,human,label)),
                          optimistic_min_jsd=fractional_bounds(lower,upper,h), optimistic_min_accuracy_mae=float(accuracy),
                          optimistic_min_accuracy_mae_exact=str(accuracy)))
        all_baseline += np.asarray(baseline)/420.
        all_human += h/15.
        all_low += lower/15.
        all_high += upper/15.
    baseline = dict(choice_jsd=math.fsum(c['archived_jsd'] for c in cells)/15.,
                    accuracy_mae=math.fsum(c['archived_accuracy_mae'] for c in cells)/15.,
                    max_response_bias=float(np.max(np.abs(all_baseline[:3]-all_human[:3]))),
                    ties=0, timeouts=int(round(all_baseline[3]*420)))
    focus, = (row for row in cells if row['label']==0 and row['noise']==.92)
    # A separate lower bound on marginal bias from the coordinate intervals. It need not attain the sum constraint.
    lower_bias = float(np.max(np.maximum(0.,np.maximum(all_low[:3]-all_human[:3],all_human[:3]-all_high[:3]))))
    limits = prior['locked_original_margins']
    exact_accuracy = sum((Fraction(c['optimistic_min_accuracy_mae_exact']) for c in cells),Fraction(0))/15
    bounds = dict(choice_jsd=math.fsum(c['optimistic_min_jsd'] for c in cells)/15., accuracy_mae=float(exact_accuracy),
                  accuracy_mae_exact=str(exact_accuracy), optimistic_coordinate_bias_lower_bound=lower_bias)
    necessary = dict(cow92_dog_support=focus['extra_ready_counts'][1]>=guards['focal_cell']['minimum_extra_eligible_paths'],
                     could_reach_JSD_margin=bounds['choice_jsd']<=limits['choice_jsd']+1e-12,
                     could_reach_accuracy_margin=bounds['accuracy_mae']<=limits['accuracy']+1e-12,
                     could_preserve_reference_bias=lower_bias<=baseline['max_response_bias']+1e-12)
    return baseline, bounds, focus, cells, necessary


def evaluate(path, digest, output):
    cpu, wall = time.process_time(), time.perf_counter()
    binding = archive.bind(path)
    need(binding['sha256']==digest and path.resolve().is_relative_to(OUTPUT), 'Exact prospective registration required')
    reg = archive.read(path)
    need(reg['schema']=='goal38_K3_same_time_rival_bound_registration_v1' and reg['status']=='sealed_before_new_analysis'
         and reg['source']==archive.bind(__file__) and reg['rule']==RULE and reg['guards']==LIMITS
         and reg['train_signature']==SIGNATURE and reg['outer_held_allowed'] is False, 'Registered rule or scope changed')
    need(not output.exists(), 'Preserve earlier comparison')
    refs = reg['inputs']
    for ref in refs.values():
        checked(ref)
    prior = archive.read(checked(refs['previous_registration']))
    old = archive.read(checked(refs['previous_result']))
    need(old['plan']==refs['previous_registration'] and old['held_human_outcomes_read'] is False
         and old['exact_archived_images']==420 and prior['native_endpoints']==refs['native_endpoints']
         and old['exact_archived_files']==81 and old['status']=='complete', 'Old exact ownTRAIN endpoint proof changed')
    paths, used = replay_source(refs['source'])(prior,old['per_path_attainable_ticks'])
    need(used==old['exact_input_artifacts'] and [r['index'] for r in paths]==reg['image_indices']
         and len(paths)==420, 'Raw archive/ownTRAIN paths differ from the sealed support')
    baseline, bounds, focus, cells, necessary = summarize(paths,prior,reg['guards'])
    objective = archive.read(checked(refs['exact_t11_objective']))
    actual = objective['choice_metrics']['candidate']
    need(all(abs(baseline[key]-actual[key])<1e-12 for key in ('choice_jsd','accuracy_mae','max_response_bias'))
         and baseline['timeouts']==2 and abs(baseline['max_response_bias']-reg['original_reference_bias_guard'])<1e-12,
         'Original native choice metrics did not reproduce')
    focal_pass = necessary['cow92_dog_support']
    global_pass = all(necessary[key] for key in ('could_reach_JSD_margin','could_reach_accuracy_margin','could_preserve_reference_bias'))
    return publish(output,dict(schema='goal38_K3_same_time_rival_ownTRAIN_bound_v1',
                               status='optimistic_necessary_bounds_hold_only' if focal_pass and global_pass else 'fixed_time_hypothesis_falsified_under_registered_scope',
                               registration=binding, source=archive.bind(__file__), task='3class', context='source_0',
                               original_paths=420, original_human_observations_represented=8400,
                               independently_rehashed_raw_artifacts=len(used), exact_recorded_decision_tick_replayed=True,
                               baseline=baseline, separate_optimistic_lower_bounds=bounds, focal_cow92=focus, cells=cells,
                               paths_with_multiple_ready_populations=sum(c['multi_ready_paths'] for c in cells),
                               necessary_guards=necessary, focal_explanation_falsified=not focal_pass,
                               global_margins_falsified=not global_pass, joint_feasibility_evaluated=False,
                               joint_scope='Separate relaxed optima do not imply simultaneous attainability; no candidate readout was selected.',
                               physical_support_scope=LIMITS['fractional_relaxation'], raw_human_outcomes_read=False,
                               held_outcomes_read=False, per_image_alternative_responses_written=False, new_fits=0,
                               new_native_paths=0, model_promoted=False, human_fit_accepted=False, goal_complete=False,
                               process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest='action',required=True)
    actions.add_parser('register').add_argument('--output',type=Path,required=True)
    run = actions.add_parser('evaluate')
    run.add_argument('--registration',type=Path,required=True)
    run.add_argument('--sha256',required=True)
    run.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    result = register(args.output) if args.action=='register' else evaluate(args.registration,args.sha256,args.output)
    print(json.dumps(result))
