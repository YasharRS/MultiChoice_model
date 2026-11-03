"""OwnTRAIN simulator-informed GP proposals, requiring real native execution.

The verified choice emulator only screens an interpolative candidate pool.
The objective GP and constraint GPs retain real full-Wang behavioral records;
no emulator prediction is an observed J, human result or Poisson input.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
from copy import deepcopy
from datetime import datetime, timezone
import argparse
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import rel_entr
from scipy.stats import norm, qmc
from behavioral.pilot.common import read, sha
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import read_rows, training_signature
from behavioral.research.pooled_observation import make_target, score
from behavioral.research.wang_bo_observation import revision29_objective
from behavioral.research.wang_bo_search import _regression, noisy_improvement, context_history, CONSTRAINTS
from behavioral.research.wang_bo_search_v2 import factorized_eligibility
from behavioral.research.wang_bo_plan import BOUNDS
from behavioral.research.native_conditional_critic import features, predict
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from decision.extended import ExtendedCircuit
from tools.wang_bo_adaptive_observer_inputs import checked_inputs, context_arms
from tools.review_native_residual_rank1 import observed_counts
from tools.propose_wang_bo_contexts import metrics, jackknife
from tools.kaggle_parallel_vision import write_json
from tools.cpu_fit_slots import reserve


def bind(p):
    return dict(path=str(Path(p).resolve()), sha256=sha(p))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Simulator-informed proposal input changed')
    return read(spec['path'])


def interpolation_pool(points, reference, *, power=12, seed=0):
    """Half full-hull, half reference-local; weights mix parameters, not images."""
    points, reference = np.asarray(points), np.asarray(reference)
    u = qmc.Sobol(len(points), scramble=True, seed=seed).random_base2(power)
    weights = -np.log(np.clip(u, 1e-12, 1-1e-12))
    weights /= weights.sum(axis=1, keepdims=True)
    pool = weights@points
    pool[:len(pool)//2] = .75*reference+.25*pool[:len(pool)//2]
    return pool, weights


def choice_fields(human, matrices, labels, k):
    p = np.asarray(matrices)
    h = np.asarray(human)
    if p.ndim == 2:
        p = p[None]
    middle = (p+h)/2
    js = np.sum(.5*rel_entr(h, middle)+.5*rel_entr(p, middle), axis=-1)/np.log(2)
    ix = np.arange(len(labels))
    return np.column_stack((js.mean(axis=-1), np.abs(p[:, ix, labels]-h[ix, labels]).mean(axis=-1),
                            np.max(np.abs(p[:, :, :k].mean(axis=1)-h[:, :k].mean(axis=0)), axis=1),
                            p[:, :, k].mean(axis=1), p[:, :, k+1].mean(axis=1)))


def append_owned_history(history, task, name, owner, arms, entry, train, fold, seal):
    """Reuse the already sealed f1 reporter, never refit it or invent its J."""
    info, model = arms[owner], entry['models'][owner]
    reference = arms['reference']
    v = info['candidate']
    limits = np.asarray(BOUNDS)
    values = np.array([np.log2(v['gain']/reference['candidate']['gain']), v['contrast'],
                       v['circuit']['w_plus'], v['circuit']['inhibition_scale']])
    row = dict(task=task, context=name, id=owner, proposal_origin=name,
               unit_point=((values-limits[:, 0])/np.diff(limits).ravel()).tolist(), parameters=values.tolist(),
               candidate=v, native_control_eligible=bool(info['eligible']), observer_fit_eligible=None,
               eligible=False, joint=None, variance=None, constraints=None, constraint_variance=None,
               native_endpoint=info['endpoint'], source_TRAIN_result=model.get('TRAIN_result'), held_outcomes_used=False)
    if model['status'] == 'TRAIN_calibration_locked':
        checked = next(c for c in seal['checked'] if c['task'] == task and c['context'] == name and c['arm'] == owner)
        if checked['TRAIN_result'] != model['TRAIN_result']:
            raise ValueError('Owned native reporter lacks independent seal')
        fitted = bound(model['TRAIN_result'])
        c = fitted['calibrations']['parametric']
        k = int(task[0])
        sources = {r['source_id'] for r in train}
        ref = [r for r in reference['rows'] if r['source_id'] in sources]
        actual = [r for r in info['rows'] if r['source_id'] in sources]
        human = c['training']['human_response_matrix']
        baseline, measured = metrics(ref, k, human), metrics(actual, k, human)
        target = make_target(train, k, norms=fold['norms'])
        difference = {n: measured[n]-baseline[n] for n in CONSTRAINTS}
        leave, dc = [], {n: [] for n in CONSTRAINTS}
        for repeat in (0, 1, 2):
            r, a = [v for v in ref if v['repeat'] != repeat], [v for v in actual if v['repeat'] != repeat]
            leave.append(revision29_objective(score(target, make_native(a, k), c), fold)['total'])
            rm, am = metrics(r, k, human), metrics(a, k, human)
            for n in CONSTRAINTS:
                dc[n].append(am[n]-rm[n])
        row.update(eligible=True, observer_fit_eligible=True, joint=fitted['v29_objective']['total'],
                   variance=jackknife(leave) if all(x is not None for x in leave) else 1.,
                   constraints=difference, constraint_variance={n: jackknife(v) for n, v in dc.items()},
                   locked_observer_jackknife_values=leave)
    elif info['eligible']:
        row['observer_fit_eligible'] = False if model['status'] not in ('choice_guard_failed', 'not_attempted') else None
    return history+[row]


def run(registration, output):
    cpu, tick = time.process_time(), time.monotonic()
    reg = read(registration)
    for name, digest in reg['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Registered simulator-informed proposer changed')
    critic_review = bound(reg['critic_TRAIN_review'])
    if critic_review['status'] != 'verified':
        raise ValueError('Independent emulator review required')
    producer = bound(critic_review['producer_ledger'])
    prepared = bound(producer['prepared'])
    execution = bound(producer['registration'])
    proof = bound(execution['envelope_TRAIN_review'])
    ereg = bound(bound(proof['producer_report'])['registration'])
    adaptive_reg, goal = bound(ereg['adaptive_registration']), bound(bound(execution['proposal'])['goal'])
    prior = bound(reg['initial_GP_proposals'])
    f1seal = bound(reg['f1_TRAIN_review'])
    f1ledger = bound(f1seal['observer_ledger'])
    if f1seal['held_evaluation_performed'] or f1seal['status'] not in ('verified', 'verified_available_invalid_preserved'):
        raise ValueError('Sealed own-context f1 reporter history required')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve all proposal attempts')
    output.mkdir()
    proposals = []
    for task, reviewed in critic_review['tasks'].items():
        name = reviewed['context']
        if name != 'source_0' or reviewed['status'] != 'qualified_native_emulator':
            raise ValueError('Only the independently qualified own-context pilot may propose')
        protocol, pilot, samples, initial, adaptive, bank = checked_inputs(adaptive_reg, task, ereg['adaptive_bank']['path'])
        spec = prepared['tasks'][task]
        arms, owner, view = context_arms(bank, adaptive, task, name, spec['TRAIN_proof'], initial)
        fold = next(f for f in protocol['tasks'][task]['folds']['source'] if 'source_'+str(f['fold']) == name)
        humans = [r for r in read_rows(protocol['dataset']['trials_path']) if r['task'] == task]
        full = [r for r in humans if r['source_id'] in set(fold['train_ids'])]
        train = [r for r in full if r['source_id'] in set(spec['TRAIN_proof']['source_ids'])]
        if (training_signature(full) != fold['train_signature']
                or training_signature(train) != spec['TRAIN_proof']['pilot_TRAIN_signature']):
            raise ValueError('Only original ownTRAIN human responses may screen proposals')
        history = context_history(prior['histories'], task, name)
        if {r['id'] for r in history} != {'reference', *(f'bo-init-{i:02d}' for i in range(8))}:
            raise ValueError('Wrong initial actual-Wang history')
        actual = bound(next(a['result'] for a in f1ledger['attempts'] if a['task'] == task))
        entry = next(c for c in actual['contexts'] if c['name'] == name)
        if entry['TRAIN_proof'] != spec['TRAIN_proof']:
            raise ValueError('Owned f1 context changed')
        history = append_owned_history(history, task, name, owner, arms, entry, train, fold, f1seal)
        valid = [r for r in history if r['eligible']]
        if len(valid) < 4:
            raise ValueError('Insufficient actual J observations')
        real = np.array([r['unit_point'] for r in history])
        reference = next(r for r in history if r['id'] == 'reference')
        eligible = np.array([r['unit_point'] for r in history if r['native_control_eligible']])
        pool, mixing_weights = interpolation_pool(eligible, reference['unit_point'])
        capspec = goal['tasks'][task]['capsule_manifest']
        cap = FrozenCaseEvidenceCapsule(Path(capspec['path']).parent, capspec['sha256'], task,
                                       goal['tasks'][task]['identity']['checkpoint_sha256'])
        raw = cap.arrays['causal-kernel']['test_noisy']
        scale, k = cap.cases['causal-kernel']['positive_scale95'], int(task[0])
        own_ids = [i for i in pilot if samples[i]['source_id'] in set(spec['TRAIN_proof']['source_ids'])]
        counts = observed_counts(train, samples, k)
        groups = sorted({(float(samples[i]['noise_level']), int(samples[i]['label'])) for i in own_ids})
        human, group_weights = [], np.zeros((len(groups), len(own_ids)))
        for g, (noise, label) in enumerate(groups):
            positions = [at for at, i in enumerate(own_ids) if samples[i]['noise_level'] == noise and samples[i]['label'] == label]
            ids = [own_ids[p] for p in positions]
            mass = counts[ids].sum()
            human.append(np.r_[counts[ids].sum(axis=0)/mass, 0., 0.])
            group_weights[g, positions] = counts[ids].sum(axis=1)/mass
        human, labels = np.asarray(human), np.array([g[1] for g in groups])
        result = bound(reviewed['producer_result'])
        fitted = result['fits'][reviewed['final_native_only_model_ids']['conditional']]
        if bind(spec['inputs']['path']) != spec['inputs']:
            raise ValueError('Original native emulator training inputs changed')
        with np.load(spec['inputs']['path'], allow_pickle=False) as archive:
            dataset = {n: archive[n].copy() for n in archive.files}
        training_design = features(dataset['rates'], dataset['parameters'], 'conditional')
        minimum, maximum = training_design.min(axis=(0, 1)), training_design.max(axis=(0, 1))
        refmask = dataset['point_ids'] == 'reference'
        if list(dataset['sample_indices'][refmask]) != own_ids:
            raise ValueError('Frozen reference forecast input support differs')
        refp = predict(fitted, training_design[refmask])
        reference_forecast = choice_fields(human, group_weights@refp, labels, k)[0]
        observed_reference = choice_fields(human, group_weights@dataset['targets'][refmask], labels, k)[0]
        reference_scale = np.array([fold['human_human_margins']['choice_jsd'], fold['human_human_margins']['accuracy'],
                                    max(observed_reference[2], .01), max(observed_reference[3], .01), max(observed_reference[4], .01)])
        bounds = np.asarray(BOUNDS)
        values = bounds[:, 0]+pool*np.diff(bounds).ravel()
        forecast = np.empty((len(pool), 5))
        support_mask = np.zeros(len(pool), bool)
        domain = np.zeros(len(pool), bool)
        base_gain = arms['reference']['candidate']['gain']
        e = raw[own_ids]
        for start in range(0, len(pool), 8):
            block = values[start:start+8]
            b = len(block)
            gains = base_gain*2**block[:, 0]
            compressed = block[:, 1, None, None, None]*e+(1-block[:, 1, None, None, None])*e.mean(axis=-1, keepdims=True)
            hz = compressed*40*gains[:, None, None, None]/scale
            parameter = np.column_stack((block[:, 0], block[:, 1]-1, block[:, 2]-1.6, block[:, 3]-1))
            a = features(hz.reshape(-1, 30, k), np.repeat(parameter, len(own_ids), axis=0), 'conditional')
            shaped = a.reshape(b, len(own_ids), k+2, -1)
            support_mask[start:start+b] = np.all((shaped >= minimum-1e-12)&(shaped <= maximum+1e-12), axis=(1, 2, 3))
            p = predict(fitted, a).reshape(b, len(own_ids), k+2)
            matrices = np.einsum('gn,bnr->bgr', group_weights, p)
            forecast[start:start+b] = choice_fields(human, matrices, labels, k)
            all_input = block[:, 1, None, None, None]*raw+(1-block[:, 1, None, None, None])*raw.mean(axis=-1, keepdims=True)
            domain[start:start+b] = np.max(all_input, axis=(1, 2, 3))*40*gains/scale*.0001 <= 1.
        distance = np.linalg.norm(pool[:, None]-real[None], axis=2).min(axis=1)
        usable = support_mask&domain&(distance >= 1e-3)
        violation = np.maximum(0., forecast-reference_forecast).dot(1/reference_scale)
        proxy_feasible = usable&np.all(forecast-reference_forecast <= 1e-12, axis=1)
        if proxy_feasible.any():
            screened, screen_kind = proxy_feasible, 'all_proxy_nonworsening_candidates'
        elif usable.any():
            positions = np.flatnonzero(usable)
            number = max(1, int(np.ceil(.25*len(positions))))
            cutoff = np.sort(violation[positions])[number-1]
            screened, screen_kind = usable&(violation <= cutoff+1e-12), 'lowest_violation_quartile_not_acceptance'
        else:
            screened, screen_kind = usable, 'no_supported_candidate'
        x = np.array([r['unit_point'] for r in valid])
        gp, center, sdscale, warnings = _regression(x, np.array([r['joint'] for r in valid]), np.array([r['variance'] for r in valid]), 0)
        feasible = [i for i, r in enumerate(valid) if all(r['constraints'][n] <= 1e-12 for n in CONSTRAINTS)]
        if not feasible:
            raise ValueError('Actual matching reference must remain feasible')
        improvement = noisy_improvement(gp, pool, x[feasible])*sdscale
        constraint_probability = np.ones(len(pool))
        constraint_models = {}
        for name_ in CONSTRAINTS:
            cg, cm, cs, cw = _regression(x, np.array([r['constraints'][name_] for r in valid]),
                                         np.array([r['constraint_variance'][name_] for r in valid]), 0)
            m, s = cg.predict(pool, return_std=True)
            constraint_probability *= norm.cdf(-(cm+cs*m)/np.maximum(cs*s, 1e-12))
            constraint_models[name_] = dict(kernel=str(cg.kernel_), warnings=cw)
        technical, technical_model = factorized_eligibility(history, pool)
        acquisition = improvement*constraint_probability*technical
        acquisition[~screened] = -np.inf
        index = int(np.argmax(acquisition))
        proposal = None
        if np.isfinite(acquisition[index]) and acquisition[index] > 0:
            point = values[index]
            candidate = deepcopy(arms['reference']['candidate'])
            candidate.update(id='bo-v29-'+task+'-source_0-critic-f2', gain=float(base_gain*2**point[0]), contrast=float(point[1]))
            candidate['circuit'] = ExtendedCircuit.from_dict(dict(candidate['circuit'], w_plus=float(point[2]), inhibition_scale=float(point[3]))).to_dict()
            proposal = dict(candidate=candidate, unit_point=pool[index].tolist(), pool_index=index,
                            expected_improvement=float(improvement[index]), acquisition=float(acquisition[index]),
                            actual_J_history_ids=[r['id'] for r in valid], original_ownTRAIN_signature=spec['TRAIN_proof']['original_ownTRAIN_signature'],
                            pilot_TRAIN_signature=spec['TRAIN_proof']['pilot_TRAIN_signature'], proposal_origin='source_0',
                            emulator_forecast_differences=(forecast[index]-reference_forecast).tolist(),
                            actual_native_execution_required=True, forecasts_are_not_results=True)
        pool_path = output/(task+'_candidate_pool.npz')
        np.savez_compressed(pool_path, unit_points=pool, hull_mixing_weights=mixing_weights, forecast=forecast,
                            support_mask=support_mask, physical_domain=domain, usable=usable, screened=screened,
                            violation=violation, improvement=improvement, constraint_probability=constraint_probability,
                            technical_probability=technical, acquisition=acquisition)
        proposals.append(dict(task=task, context='source_0', status='one_proposal_requires_actual_Wang' if proposal else 'no_supported_positive_acquisition',
                              TRAIN_proof=spec['TRAIN_proof'], proposal=proposal, actual_history=history,
                              GP_kernel=str(gp.kernel_), GP_warnings=warnings, GP_constraint_models=constraint_models,
                              technical_model=technical_model, screen_kind=screen_kind, usable_candidates=int(usable.sum()),
                              screened_candidates=int(screened.sum()), proxy_nonworsening_candidates=int(proxy_feasible.sum()),
                              candidate_pool=bind(pool_path), reference_forecast=reference_forecast.tolist(),
                              reference_actual=observed_reference.tolist(), forecast_only_ranking_scales=reference_scale.tolist()))
        print(json.dumps(dict(task=task, proposal=proposal['candidate']['id'] if proposal else None, usable=int(usable.sum()), screened=int(screened.sum()))), flush=True)
    result = dict(schema='ownTRAIN_native_emulator_assisted_Wang_GP_proposals_v29', status='proposals_require_native_validation',
                  recorded_at=datetime.now(timezone.utc).isoformat(), registration=bind(registration), proposals=proposals,
                  new_native_paths=0, new_reporter_fits=0, held_evaluation_performed=False,
                  human_fit_accepted=False, goal_complete=False, process_seconds=time.process_time()-cpu,
                  wall_seconds=time.monotonic()-tick, no_emulator_values_in_GP_observations=True)
    write_json(output/'proposals.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--registration', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    with reserve(ROOT.parent/'work/cpu_fit_slots', timeout=60):
        result = run(a.registration, a.output.resolve())
    print(json.dumps(dict(status=result['status'], proposals=sum(r['proposal'] is not None for r in result['proposals']))))
