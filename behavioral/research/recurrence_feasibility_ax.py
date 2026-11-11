"""New, finite partial-observation BO policy for the same Goal37 3D circuit.

Ax preserves actual trials; direct BoTorch ModelListGP acquisition models J and
the five human constraints only where measured, and the nominal-control margin
at every independently replayed physical point. Missing J is never imputed.
This prospective policy does not edit or relax the previous engine's contract.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from . import recurrence_interaction_ax as prior
from . import recurrence_interaction_domain as domain

SCHEMA = 'goal37_recurrence_feasibility_Ax_state_v1'
POLICY = 'goal37_sparse_nominal_feasibility_policy_v1'
CONSTRAINTS = prior.CONSTRAINTS
METRICS = ('J',)+CONSTRAINTS
fingerprint, bind, bound, sha = prior.fingerprint, prior.bind, prior.bound, prior.sha
identity_hash, environment = prior.identity_hash, prior.environment
DEFAULT_CONFIG = dict(seed=20261111, maximum_remaining_native_points=3,
    minimum_actual_J=2, minimum_unit_distance=.05, local_radius=.25,
    pool_size=4096, MC_samples=256, surrogate_maxiter=1000, surrogate_timeout_seconds=120.,
    surrogate_max_attempts=2, noise_policy='unknown_R1_SEM_None_inferred_by_GP',
    acquisition='qLogNoisyExpectedImprovement', nominal_model='Gaussian_signed_margin_approximation',
    kernel_policy='BoTorch_default_dimension_scaled_strong_priors')


def native_margin(background, preferred, k):
    values = [preferred['unique_fraction'], preferred['preferred_accuracy'], *preferred['recall']]
    if (k not in (3, 4) or type(background) is not int or not 0 <= background <= 20
            or len(preferred['recall']) != k or not np.isfinite(values).all()
            or min(values) < 0 or max(values) > 1):
        raise ValueError('Complete actual nominal control observations are required')
    return max((background-1)/20., .5-preferred['unique_fraction'],
               1/k-preferred['preferred_accuracy']+1e-12, 1e-12-min(preferred['recall']))


def _contract(state):
    return fingerprint(dict(identity=state['identity'], objective_signature_sha256=state['objective_signature_sha256'],
                            config=state['config'], provenance=state['provenance']))


def _review_contains(review, binding):
    if review == binding:
        return True
    if isinstance(review, dict):
        return any(_review_contains(v, binding) for v in review.values())
    return isinstance(review, list) and any(_review_contains(v, binding) for v in review)


def _checked_native(row, record, task):
    margin = native_margin(row['background_crossings'], row['preferred_control'], int(task[0]))
    eligible = bool(row['background_crossings'] <= 1 and row['preferred_control']['eligible'])
    if (row['parameter_key'] != record['parameter_key'] or row['unit_point'] != record['unit_point']
            or row['parameters'] != record['parameters'] or row['trial_index'] != record['trial_index']
            or row['measurement'] != record['measurement'] or row['independent_review'] != record['independent_review']
            or row['nominal_margin'] != margin or row['nominal_controls_eligible'] != eligible
            or (margin <= 0) != eligible or row.get('actual_control_replay_passed') is not True):
        raise ValueError('Native-control observation differs from the exact independently reviewed physical point')
    for name in ('measurement', 'independent_review', 'native_bank'):
        bound(row[name])
    if bound(row['measurement']).get('native_controls_eligible') != eligible:
        raise ValueError('The actual score and nominal-control replay disagree')
    for proof in row.get('control_proofs', {}).values():
        if (proof['version'] != 1 or proof['seed'] != 2026110201
                or bind(proof['selected_readout']['path']) != proof['selected_readout']):
            raise ValueError('An exact nominal control raw replay binding changed')
    return margin


def new_state(identity, signature, parent, parent_binding, native_rows, provenance, config=None):
    """Fork exactly four terminal compatible points; never merge old 4D/6D data."""
    environment(); prior.validate(parent); identity_hash(identity)
    cfg = dict(DEFAULT_CONFIG, **(config or {}))
    if (set(cfg) != set(DEFAULT_CONFIG) or any(cfg[n] != DEFAULT_CONFIG[n] for n in (
            'maximum_remaining_native_points', 'minimum_actual_J', 'noise_policy', 'acquisition',
            'nominal_model', 'kernel_policy')) or not 0 < cfg['minimum_unit_distance'] < .3
            or not 0 < cfg['local_radius'] <= .5 or cfg['pool_size'] < 64 or cfg['MC_samples'] < 16):
        raise ValueError('Explicit finite sparse-observation policy and unknown noise are required')
    if (parent['objective_signature_sha256'] != signature
            or any(identity[n] != parent['identity'][n] for n in prior.IDENTITY_FIELDS if n != 'objective_sha256')
            or len(parent['records']) != 4 or any(r['status'] == 'pending' for r in parent['records'])
            or sum(r.get('origin') == 'cached_anchor' for r in parent['records']) != 1
            or len(native_rows) != 4):
        raise ValueError('Only the same terminal 3D head/context/objective/full-support history may transfer')
    rows = {r['parameter_key']: r for r in native_rows}
    if len(rows) != 4:
        raise ValueError('Four distinct actual nominal observations required')
    records = deepcopy(parent['records'])
    for record in records:
        row = rows.get(record['parameter_key'])
        if row is None:
            raise ValueError('Every inherited physical point needs a real nominal-control observation')
        _checked_native(row, record, identity['task'])
        record.update(parent_origin=record['origin'], origin='inherited_compatible_native',
                      nominal_observation=deepcopy(row), inherited_from=deepcopy(parent_binding))
        score = bound(record['measurement'])
        if score['objective'] != record.get('objective'):
            raise ValueError('The inherited J differs from its immutable actual score')
        if record['status'] in ('valid', 'measured_infeasible'):
            if (score.get('native_controls_eligible') is not True
                    or record['data'] != dict(J=score['objective'], **score['choice_guard_deltas'])):
                raise ValueError('Only actual complete native J and signed guards transfer')
        elif record['objective'] is not None or record['data']:
            raise ValueError('A failed nominal point cannot contribute fabricated J or human deltas')
    out = dict(schema=SCHEMA, identity=deepcopy(identity), identity_sha256=identity_hash(identity),
        parent_identity=deepcopy(parent['identity']), objective_signature_sha256=signature,
        config=cfg, provenance=deepcopy(provenance), records=records, events=[],
        ax_snapshot=deepcopy(parent['ax_snapshot']), engine=environment(),
        Ax_role='actual_trial_ledger_only', BoTorch_role='partial_nominal_constrained_acquisition',
        parent_snapshot_sha256=None, new_native_jobs=0, human_fit_accepted=False, goal_complete=False)
    out['contract_sha256'] = _contract(out)
    validate(out); restore_exact_client(out)
    return out


def validate(state):
    if (state.get('schema') != SCHEMA or state['identity_sha256'] != identity_hash(state['identity'])
            or state['contract_sha256'] != _contract(state)):
        raise ValueError('Sparse search identity/objective/config contract changed')
    task = state['identity']['task']; keys, trials = set(), set()
    inherited = [r for r in state['records'] if r.get('origin') == 'inherited_compatible_native']
    if len(inherited) != 4 or len(state['records'])-4 > 3:
        raise ValueError('The new policy may retain four points and reserve at most three remaining points')
    for row in state['records']:
        if (row['parameter_key'] != domain.key(task, 'source_0', row['unit_point'])
                or row['parameters'] != domain.circuit(task, row['unit_point']).to_dict()
                or row['parameter_key'] in keys or row['trial_index'] in trials
                or row['status'] not in ('pending', 'valid', 'measured_infeasible', 'choice_only',
                    'invalid_objective', 'native_control_infeasible', 'technical_failure')):
            raise ValueError('Duplicate, foreign or modified native point')
        if row.get('origin') != 'inherited_compatible_native' and row['evaluation_key'] != fingerprint(dict(
                identity_sha256=state['identity_sha256'], parameter_key=row['parameter_key'])):
            raise ValueError('New reservation belongs to another prospective optimizer identity')
        if row['status'] == 'pending' and row.get('objective') is not None:
            raise ValueError('Pending/fantasy values cannot become observations')
        if row.get('origin') == 'inherited_compatible_native':
            parent = bound(row['inherited_from'])
            original = [r for r in parent['records'] if r['parameter_key'] == row['parameter_key']]
            if len(original) != 1 or any(row.get(n) != original[0].get(n) for n in (
                    'unit_point', 'parameters', 'trial_index', 'status', 'objective', 'data',
                    'measurement', 'independent_review', 'data_SEM')):
                raise ValueError('An inherited actual observation differs from its frozen parent record')
        elif row['status'] != 'pending':
            data, status = prior._checked_score(state, bound(row['measurement']))
            if data != row['data'] or status != row['status']:
                raise ValueError('Actual partial observation differs from its byte-bound score')
        if row['status'] != 'pending' and row.get('nominal_observation') is not None:
            _checked_native(row['nominal_observation'], row, task)
        keys.add(row['parameter_key']); trials.add(row['trial_index'])
    return state['identity']


def restore_exact_client(state):
    """Keep full-precision actual means and None SEM after Ax JSON restoration."""
    validate(state)
    from ax.service.ax_client import AxClient
    from ax.core.data_utils import DataLoaderConfig, extract_experiment_data
    client = AxClient.from_json_snapshot(deepcopy(state['ax_snapshot']), verbose_logging=False)
    if set(client.experiment.trials) != {r['trial_index'] for r in state['records']}:
        raise ValueError('Unexpected trial in sparse Ax ledger')
    df = client.experiment.lookup_data().df
    terminal = {'valid': 'COMPLETED', 'measured_infeasible': 'COMPLETED', 'choice_only': 'EARLY_STOPPED'}
    for row in state['records']:
        trial = client.experiment.trials[row['trial_index']]
        if trial.arm.parameters != {n: float(v) for n, v in zip(domain.ORDER, row['unit_point'])}:
            raise ValueError('Ax physical coordinate identity changed')
        if row['status'] not in terminal:
            if trial.status.name != ('RUNNING' if row['status'] == 'pending' else 'ABANDONED'):
                raise ValueError('Pending/failed Ax status changed')
            continue
        data = row['data']; subset = df[df.trial_index == row['trial_index']]
        means = dict(zip(subset.metric_name, subset['mean']))
        if (trial.status.name != terminal[row['status']] or len(subset) != len(data) or set(means) != set(data)
                or not bool(subset['sem'].isna().all()) or not all(math.isclose(means[n], v,
                    rel_tol=0, abs_tol=5.01e-11) for n, v in data.items())):
            raise ValueError('SDK changed actual support/precision or unknown SEM')
        trial.update_trial_data(raw_data={n: (v, None) for n, v in data.items()})
    loaded = extract_experiment_data(client.experiment, DataLoaderConfig()).observation_data
    for row in state['records']:
        if row['status'] in terminal and loaded.xs(row['trial_index'], level='trial_index')['mean'].iloc[0].dropna().to_dict() != row['data']:
            raise ValueError('BoTorch ledger must preserve exact measured values with absent J still absent')
    return client


def training_data(state):
    validate(state); task = state['identity']['task']
    result = {}
    for metric in METRICS:
        rows = [r for r in state['records'] if metric in r.get('data', {})]
        result[metric] = dict(X=[r['unit_point'] for r in rows], Y=[r['data'][metric] for r in rows],
                              parameter_keys=[r['parameter_key'] for r in rows])
    rows = [r for r in state['records'] if r.get('nominal_observation') is not None]
    result['nominal_margin'] = dict(X=[r['unit_point'] for r in rows],
        Y=[_checked_native(r['nominal_observation'], r, task) for r in rows],
        parameter_keys=[r['parameter_key'] for r in rows])
    return result


def readiness(state):
    values = training_data(state)
    n = len(values['J']['Y'])
    feasible = sum(r['status'] == 'valid' and r.get('nominal_observation', {}).get('nominal_controls_eligible') is True
                   for r in state['records'])
    return dict(actual_J_points=n, actual_nominal_points=len(values['nominal_margin']['Y']),
        feasible_actual_J_points=feasible, minimum_required_J=state['config']['minimum_actual_J'],
        full_affine_rank_is_not_required=True,
        ready=n >= state['config']['minimum_actual_J'] and feasible > 0,
        remaining_new_point_slots=3-sum(r['origin'] != 'inherited_compatible_native' for r in state['records']))


def fit_surrogates(state, output):
    """Fit acquisition surrogates only; never create measured behavioral scores."""
    environment(); gate = readiness(state)
    if not gate['ready']:
        raise ValueError('At least two actual J rows and an observed feasible anchor are required')
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    import torch
    from botorch.models import SingleTaskGP, ModelListGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from botorch.optim.fit import fit_gpytorch_mll_scipy
    from gpytorch.mlls import ExactMarginalLogLikelihood
    cfg = state['config']; seed = cfg['seed']+int(state['identity']['task'][0])
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    values = training_data(state); models, fits = [], []
    for name, data in values.items():
        X = torch.tensor(data['X'], dtype=torch.float64); Y = torch.tensor(data['Y'], dtype=torch.float64)[:, None]
        if not bool(torch.isfinite(X).all() and torch.isfinite(Y).all()):
            raise ValueError('Only finite exact actual observations may train a surrogate')
        model = SingleTaskGP(X, Y, outcome_transform=Standardize(m=1))
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        start = float(mll(model(*model.train_inputs), model.train_targets).detach()); attempts = []
        def optimizer(mll, **kwargs):
            attempt = fit_gpytorch_mll_scipy(mll, **kwargs)
            attempts.append(dict(status=attempt.status.name, fval=attempt.fval, steps=attempt.step,
                                 runtime=attempt.runtime, message=str(attempt.message)))
            (output/(name+'_attempts.json')).write_text(json.dumps(attempts, indent=2), encoding='utf-8')
            return attempt
        fit_gpytorch_mll(mll, optimizer=optimizer, max_attempts=cfg['surrogate_max_attempts'],
            optimizer_kwargs=dict(options=dict(maxiter=cfg['surrogate_maxiter']), timeout_sec=cfg['surrogate_timeout_seconds']))
        model.train(); final = float(mll(model(*model.train_inputs), model.train_targets).detach())
        if not attempts or attempts[-1]['status'] != 'SUCCESS' or not math.isfinite(final) or final < start-1e-9:
            raise ValueError('Surrogate numerical convergence or no-worse likelihood check failed: '+name)
        model.eval(); weights = output/(name+'.pt'); torch.save(model.state_dict(), weights)
        fits.append(dict(metric=name, actual_points=len(X), parameter_keys=data['parameter_keys'],
            noise_variance_given=None, inferred_noise=model.likelihood.noise.detach().tolist(),
            starting_mll=start, final_mll=final, attempts=attempts, weights=bind(weights)))
        models.append(model)
    model = ModelListGP(*models); model.eval()
    return model, dict(metric_order=[*METRICS, 'nominal_margin'], fits=fits, training_data=values,
        behavioral_J_imputed=False, nominal_probability_is_approximate=True, surrogate_values_are_not_results=True)


def ask(state, count=3, output=None):
    identity = validate(state); environment()
    if type(count) is not int or not 1 <= count <= 3:
        raise ValueError('One to three remaining points required')
    if any(r['status'] == 'pending' for r in state['records']):
        raise ValueError('Export/recover existing reservations before another acquisition')
    if any(r['origin'] != 'inherited_compatible_native' for r in state['records']):
        raise ValueError('This prospective continuation permits one finite remaining batch only')
    if output is None:
        raise ValueError('A fresh preserved acquisition directory is required')
    model, fit = fit_surrogates(state, Path(output)/'surrogates')
    import torch
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.sampling.normal import SobolQMCNormalSampler
    cfg = state['config']; data = fit['training_data']
    baseline = torch.tensor(data['J']['X'], dtype=torch.float64)
    all_X = torch.tensor([r['unit_point'] for r in state['records']], dtype=torch.float64)
    feasible_X = torch.tensor([r['unit_point'] for r in state['records'] if r['nominal_observation']['nominal_controls_eligible']], dtype=torch.float64)
    pool = torch.quasirandom.SobolEngine(3, scramble=True, seed=cfg['seed']+int(identity['task'][0])).draw(cfg['pool_size']).double()
    local = (pool[:, None, :]-feasible_X[None, :, :]).abs().amax(-1).amin(-1) <= cfg['local_radius']
    out = deepcopy(state); client = restore_exact_client(state); selected, pending = [], []
    for _ in range(count):
        prior_points = all_X if not selected else torch.cat([all_X, torch.stack(selected)])
        mask = local & (torch.cdist(pool, prior_points).amin(-1) >= cfg['minimum_unit_distance'])
        if not bool(mask.any()):
            raise ValueError('No distinct point remains in the prospectively declared local candidate pool')
        options = pool[mask]
        acquisition = qLogNoisyExpectedImprovement(model=model, X_baseline=baseline,
            X_pending=torch.stack(selected) if selected else None,
            sampler=SobolQMCNormalSampler(torch.Size([cfg['MC_samples']]), seed=cfg['seed']),
            objective=GenericMCObjective(lambda samples, X=None: -samples[..., 0]),
            constraints=[lambda samples, index=i: samples[..., index] for i in range(1, 7)],
            prune_baseline=False)
        with torch.no_grad():
            acquisition_values = torch.cat([acquisition(chunk[:, None, :]) for chunk in options.split(32)])
        if not bool(torch.isfinite(acquisition_values).all()):
            raise ValueError('Nonfinite constrained acquisition; no native points may be fabricated')
        at = int(acquisition_values.argmax()); unit_tensor = options[at]; unit = unit_tensor.tolist()
        parameter_key = domain.key(identity['task'], 'source_0', unit)
        if parameter_key in {r['parameter_key'] for r in out['records']}:
            raise ValueError('Duplicate exact physical parameter key')
        _, trial = client.attach_trial(parameters={n: v for n, v in zip(domain.ORDER, unit)})
        row = dict(trial_index=trial, unit_point=unit, ax_parameters={n: v for n, v in zip(domain.ORDER, unit)},
            parameters=domain.circuit(identity['task'], unit).to_dict(), parameter_key=parameter_key,
            evaluation_key=fingerprint(dict(identity_sha256=state['identity_sha256'], parameter_key=parameter_key)),
            status='pending', method='BoTorch_sparse_native_qLogNEI', origin='new_native_request', wave=2,
            objective=None, expected_log_acquisition=float(acquisition_values[at]),
            actual_observations_added=0, nominal_observation=None)
        out['records'].append(row); pending.append(deepcopy(row)); selected.append(unit_tensor)
    fit_path = Path(output)/'acquisition_review.json'
    fit_path.write_text(json.dumps(dict(status='pending_proposals_only', identity_sha256=state['identity_sha256'],
        readiness=readiness(state), fit=fit, pending=pending, actual_observations_added=0), indent=2, allow_nan=False), encoding='utf-8')
    out['events'].append(dict(kind='sparse_nominal_ask_pending', acquisition_review=bind(fit_path),
        trial_indices=[p['trial_index'] for p in pending], actual_J_added=0))
    out['ax_snapshot'] = client.to_json_snapshot(); out['parent_snapshot_sha256'] = fingerprint(state)
    validate(out); restore_exact_client(out)
    return out, dict(status='pending_actual_native_measurements', candidates=pending,
                     acquisition_review=bind(fit_path), readiness=readiness(state), new_native_jobs=0)


def tell(state, score, measurement, independent_review, native):
    validate(state); environment()
    if bound(measurement) != score:
        raise ValueError('Score differs from the exact preserved measurement')
    review = bound(independent_review)
    if review.get('status') != 'verified' or not _review_contains(review, measurement):
        raise ValueError('Independent exact native behavioral score review required')
    data, status = prior._checked_score(state, score)
    matches = [r for r in state['records'] if r['parameter_key'] == score['parameter_key']]
    if len(matches) != 1 or matches[0]['origin'] != 'new_native_request':
        raise ValueError('Only an exact new pending reservation may receive a result')
    existing = matches[0]
    if existing['status'] != 'pending':
        if existing.get('measurement') == measurement and existing.get('nominal_observation') == native:
            return deepcopy(state)
        raise ValueError('A terminal measured point cannot be overwritten')
    if (score.get('optimizer_identity_sha256') != state['identity_sha256']
            or score.get('trial_index') != existing['trial_index']
            or score.get('evaluation_key') != existing['evaluation_key']):
        raise ValueError('Measurement belongs to another Ax reservation')
    out = deepcopy(state); row = next(r for r in out['records'] if r['parameter_key'] == score['parameter_key'])
    row.update(measurement=deepcopy(measurement), independent_review=deepcopy(independent_review))
    _checked_native(native, row, state['identity']['task'])
    if native['nominal_controls_eligible'] != score['native_controls_eligible']:
        raise ValueError('Actual native and measured behavioral control eligibility disagree')
    client = restore_exact_client(state); trial = row['trial_index']
    if 'J' in data:
        client.complete_trial(trial, raw_data={n: (v, None) for n, v in data.items()})
    elif data:
        client.update_running_trial_with_intermediate_data(trial, raw_data={n: (v, None) for n, v in data.items()}); client.stop_trial_early(trial)
    else:
        client.abandon_trial(trial, reason=score.get('reason', score.get('error', status)))
    row.update(status=status, data=data, objective=data.get('J'), data_SEM={n: None for n in data},
               nominal_observation=deepcopy(native), unknown_R1_noise_not_zero=True)
    out['ax_snapshot'] = client.to_json_snapshot(); out['parent_snapshot_sha256'] = fingerprint(state)
    out['events'].append(dict(kind='actual_partial_native_tell', trial_index=trial, measurement=measurement, J_imputed=False))
    validate(out); restore_exact_client(out)
    return out
