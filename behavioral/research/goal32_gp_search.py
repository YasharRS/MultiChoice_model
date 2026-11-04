"""Six-dimensional own-TRAIN proposals from verified native measurements.

This module never simulates Wang, fits human observers, or reads held targets.
It proposes parameters only. A history is one immutable-identity snapshot with
records for one task/context/head/objective/stimulus support. ``append_record``
and ``resolve_record`` return copies and chain the previous snapshot digest.

Record contract:
  id, unit_point[6], parameter_key, identity_sha256, status
  valid: objective >=0, noise_variance >=0 (or declared unresolved-R1 assumption),
         native_measurement_verified=True, held_outcomes_used=False,
         measurement_sha256, constraints={five signed nonworse deltas}
  infeasible: objective=None, verified native measurement, reason
  invalid_objective: verified native paths but failed numerical calibration;
         objective=None and reason; excluded from objective AND feasibility GP.
  pending / technical_failure: objective=None; never scientific GP observations.

All reserved or previously attempted coordinates are excluded from proposals.
Technical retries are controller actions with cause-specific provenance, not
new scientific proposals from this optimizer. GP quadrature is not neural data.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
import warnings

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtri
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from .joint_intrinsic_domain import ORDER, BOUNDS, circuit, key as parameter_key

SCHEMA = 'goal32_native_GP_history_v1'
CONSTRAINTS = ('choice_jsd', 'accuracy_mae', 'max_response_bias', 'tie_fraction', 'timeout_fraction')
IDENTITY_FIELDS = ('task', 'context', 'head_sha256', 'objective_sha256', 'support_sha256')
NOISE_FIELDS = ('assumed_R1_observation_variance', 'noise_assumption')
STATUSES = ('pending', 'valid', 'infeasible', 'invalid_objective', 'technical_failure')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def identity_fingerprint(identity):
    if set(identity) not in (set(IDENTITY_FIELDS), set(IDENTITY_FIELDS + NOISE_FIELDS)):
        raise ValueError('Explicit immutable task/context/head/objective/support identity required')
    if identity['task'] not in ('3class', '4class') or identity['context'] != 'source_0':
        raise ValueError('This initial six-intrinsic block owns original source_0 only')
    if not all(_sha(identity[k]) for k in IDENTITY_FIELDS[2:]):
        raise ValueError('Hash-bound head, objective and support identities required')
    if 'noise_assumption' in identity:
        variance = identity['assumed_R1_observation_variance']
        if (identity['noise_assumption'] != 'unresolved_R1_prior' or isinstance(variance, bool)
                or not np.isfinite(variance) or variance <= 0):
            raise ValueError('R1 variance assumption must be explicit, positive and immutable')
    return fingerprint(identity)


def new_history(identity):
    return dict(schema=SCHEMA, identity=deepcopy(identity), identity_sha256=identity_fingerprint(identity),
                records=[], transitions=[], parent_snapshot_sha256=None)


def evaluation_key(identity, unit):
    return fingerprint(dict(identity_sha256=identity_fingerprint(identity),
                            parameter_key=parameter_key(identity['task'], identity['context'], unit)))


def _noise(row, identity):
    variance = row.get('noise_variance')
    if variance is None:
        if (row.get('noise_status') != 'unresolved_R1' or 'noise_assumption' not in identity):
            raise ValueError('Unresolved R1 noise needs its preregistered immutable assumption')
        return float(identity['assumed_R1_observation_variance']), 'assumed_R1_prior'
    if isinstance(variance, bool) or not np.isfinite(variance) or variance < 0:
        raise ValueError('Measured objective variance must be finite and nonnegative')
    return float(variance), 'measured_native_variance'


def _validate_row(row, identity, identity_sha):
    if not isinstance(row.get('id'), str) or not row['id'] or row.get('status') not in STATUSES:
        raise ValueError('Distinct measurement ID and explicit status required')
    unit = np.asarray(row.get('unit_point'), dtype=float)
    circuit(unit)  # Full six-dimensional physical bounds; no clipping.
    if (row.get('identity_sha256') != identity_sha
            or row.get('parameter_key') != parameter_key(identity['task'], identity['context'], unit)):
        raise ValueError('Foreign identity or altered physical parameter key')
    if row.get('evaluation_key') not in (None, evaluation_key(identity, unit)):
        raise ValueError('Changed full native evaluation cache identity')
    if row.get('held_outcomes_used') is not False:
        raise ValueError('Only explicit ownTRAIN-only records may enter this history')
    measured = row['status'] in ('valid', 'infeasible', 'invalid_objective')
    if measured and (row.get('native_measurement_verified') is not True
                     or not _sha(row.get('measurement_sha256'))):
        raise ValueError('Surrogate values or unverified observations cannot enter native GP')
    if row['status'] == 'valid':
        y = row.get('objective')
        if isinstance(y, bool) or y is None or not np.isfinite(y) or y < 0:
            raise ValueError('A valid actual native objective must be finite and nonnegative')
        _noise(row, identity)
        constraints = row.get('constraints', {})
        if (set(constraints) != set(CONSTRAINTS)
                or not all(not isinstance(v, bool) and np.isfinite(v) for v in constraints.values())):
            raise ValueError('All five measured nonworse constraint deltas required')
    elif row.get('objective') is not None:
        raise ValueError('An invalid, pending or technical record must not fabricate a J score')
    if row['status'] in ('infeasible', 'invalid_objective', 'technical_failure') and not row.get('reason'):
        raise ValueError('Preserve the demonstrated infeasibility or technical-failure reason')
    if row['status'] == 'invalid_objective' and row.get('feasibility_label') is not None:
        raise ValueError('A failed numerical objective is not native infeasibility evidence')
    return unit


def validate_history(history, task=None, context=None):
    if history.get('schema') != SCHEMA:
        raise ValueError('Explicit six-intrinsic history envelope required')
    identity = history['identity']; expected = identity_fingerprint(identity)
    if history.get('identity_sha256') != expected:
        raise ValueError('Immutable fitting identity changed')
    if ((task is not None and task != identity['task'])
            or (context is not None and context != identity['context'])):
        raise ValueError('Another task/context history cannot steer this proposal')
    ids, points = set(), set()
    for row in history['records']:
        _validate_row(row, identity, expected)
        if row['id'] in ids or row['parameter_key'] in points:
            raise ValueError('Duplicate native ID or physical parameter coordinates')
        ids.add(row['id']); points.add(row['parameter_key'])
    return identity


def append_record(history, row):
    validate_history(history)
    out = deepcopy(history)
    out['parent_snapshot_sha256'] = fingerprint(history)
    out['records'].append(deepcopy(row))
    validate_history(out)
    return out


def resolve_record(history, record_id, terminal):
    """Complete a reserved point; preserve its pending snapshot and transition."""
    validate_history(history)
    matches = [i for i, row in enumerate(history['records']) if row['id'] == record_id]
    if len(matches) != 1:
        raise ValueError('Exactly one pending reservation required')
    index = matches[0]; old = history['records'][index]
    if (old['status'] != 'pending' or terminal.get('status') == 'pending'
            or terminal.get('id') != record_id or terminal.get('parameter_key') != old['parameter_key']
            or terminal.get('unit_point') != old['unit_point']):
        raise ValueError('Only the same pending native point can be resolved')
    out = deepcopy(history); out['parent_snapshot_sha256'] = fingerprint(history)
    out['transitions'].append(dict(pending_record=deepcopy(old), terminal_record_sha256=fingerprint(terminal)))
    out['records'][index] = deepcopy(terminal)
    validate_history(out)
    return out


def initial_points(seed=0, count=2, radius=.08):
    """Center plus antithetic nearby Sobol points; same design across tasks."""
    if not isinstance(count, int) or count < 0 or count > 32 or not 0 < radius <= .25:
        raise ValueError('Finite local initial design required')
    n = (count + 1) // 2
    values = qmc.Sobol(6, scramble=True, seed=seed).random_base2(max(0, (max(1, n) - 1).bit_length()))[:n]
    points = [np.full(6, .5)]
    for value in values:
        delta = radius * (2 * value - 1)
        points.extend([.5 + delta, .5 - delta])
    return [point.tolist() for point in points[:count + 1]]


def _regression(x, y, variance, seed):
    center = float(np.mean(y)); scale = max(float(np.std(y)), .01)
    kernel = ConstantKernel(1., (.01, 100.)) * Matern(np.full(6, .2), (.02, 2.), nu=2.5)
    with warnings.catch_warnings(record=True) as caught:
        gp = GaussianProcessRegressor(kernel=kernel,
            alpha=np.maximum(np.asarray(variance) / scale**2, 1e-10),
            normalize_y=False, n_restarts_optimizer=0, random_state=seed).fit(x, (y-center)/scale)
    return gp, center, scale, [str(w.message) for w in caught]


def _noisy_improvement(gp, pool, baseline, seed):
    """Integrate latent incumbent uncertainty; no new native repetitions."""
    bm, bc = gp.predict(baseline, return_cov=True)
    mean, sd = gp.predict(pool, return_std=True)
    bc = (bc + bc.T) / 2 + np.eye(len(baseline)) * 1e-10
    chol = np.linalg.cholesky(bc)
    bt = solve_triangular(gp.L_, gp.kernel_(gp.X_train_, baseline), lower=True)
    pt = solve_triangular(gp.L_, gp.kernel_(gp.X_train_, pool), lower=True)
    cross = gp.kernel_(pool, baseline) - pt.T @ bt
    coefficient = np.linalg.solve(bc, cross.T).T
    conditional_variance = np.maximum(sd**2 - np.einsum('ij,ij->i', coefficient, cross), 0.)
    z = ndtri(np.clip(qmc.Sobol(len(baseline)+1, scramble=True, seed=seed).random_base2(6), 1e-12, 1-1e-12))
    latent = bm + z[:, :len(baseline)] @ chol.T
    conditional = (mean[:, None] + coefficient @ (latent-bm).T
                   + np.sqrt(conditional_variance[:, None]) * z[None, :, -1])
    return np.maximum(latent.min(axis=1)[None, :] - conditional, 0.).mean(1)


def _feasibility(history, pool, seed):
    observed = [r for r in history['records'] if r['status'] in ('valid', 'infeasible')]
    labels = np.asarray([r['status'] == 'valid' and all(r['constraints'][k] <= 1e-12 for k in CONSTRAINTS)
                         for r in observed], int)
    if len(np.unique(labels)) < 2:
        p = (float(labels.sum()) + 1.) / (len(labels) + 2.)
        return np.full(len(pool), p), dict(kind='Beta_smoothed_constant', observations=len(labels))
    x = np.array([r['unit_point'] for r in observed])
    with warnings.catch_warnings(record=True) as caught:
        model = GaussianProcessClassifier(kernel=ConstantKernel(1., (.01, 100.)) *
            Matern(np.full(6, .2), (.02, 2.), nu=2.5), random_state=seed,
            n_restarts_optimizer=0).fit(x, labels)
    return model.predict_proba(pool)[:, list(model.classes_).index(1)], dict(
        kind='native_feasibility_GP_classifier', observations=len(labels), kernel=str(model.kernel_),
        warnings=[str(w.message) for w in caught], probability_is_not_a_neural_result=True)


def _proposal(history, point, kind, **fields):
    identity = history['identity']
    return dict(status='requires_actual_native_measurement', kind=kind, task=identity['task'], context=identity['context'],
                identity_sha256=history['identity_sha256'], unit_point=list(map(float, point)),
                parameter_key=parameter_key(identity['task'], identity['context'], point),
                evaluation_key=evaluation_key(identity, point), parameters=circuit(point).to_dict(),
                parameter_order=list(ORDER), surrogate_values_are_not_results=True,
                new_native_paths=0, held_outcomes_used=False, goal_complete=False, **fields)


def propose(history, task, context, *, seed=0, initial_count=2, initial_radius=.08,
            pool_power=11, max_points=24, minimum_distance=1e-4):
    """Return one reservation-ready proposal, never a scored model result.

    ``max_points`` is this finite round's operational point allowance, not a
    restored project time budget. Start another registered round to extend it.
    A missing/failed reference requires cause review, not invented baseline J.
    """
    identity = validate_history(history, task, context)
    if (not isinstance(max_points, int) or max_points < 1 or not isinstance(pool_power, int)
            or not 4 <= pool_power <= 14 or not 0 < minimum_distance <= .01):
        raise ValueError('Finite proposal pool and operational point allowance required')
    rows = history['records']
    if len(rows) >= max_points:
        return dict(status='operational_round_point_limit', unit_point=None, goal_complete=False,
                    round_points=len(rows), project_budget_reset=False, new_native_paths=0)
    attempted = {r['parameter_key'] for r in rows}
    # The outcome-independent initial design is always seed0. ``seed`` below
    # changes only acquisition integration/GP optimization, never this design.
    for index, point in enumerate(initial_points(0, initial_count, initial_radius)):
        if parameter_key(task, context, point) not in attempted:
            return _proposal(history, point, 'reference' if index == 0 else 'paired_local_Sobol',
                             initial_index=index, initial_radius=initial_radius)
    reference = next((r for r in rows if np.array_equal(r['unit_point'], np.full(6, .5))), None)
    if (reference is None or reference['status'] != 'valid'
            or any(reference['constraints'][k] > 1e-12 for k in CONSTRAINTS)):
        return dict(status='await_verified_feasible_reference', unit_point=None, new_native_paths=0, goal_complete=False)
    measured = np.array([r['unit_point'] for r in rows])
    # First adaptive round stays local; accepted point movement can expand it.
    pool = qmc.Sobol(6, scramble=True, seed=seed+7919).random_base2(pool_power)
    local_radius = min(.5, .12 + .02 * max(0, len(rows) - initial_count - 1))
    pool = .5 + (2*pool-1)*local_radius
    distance = np.linalg.norm(pool[:, None] - measured[None], axis=2).min(1)
    keep = distance >= minimum_distance
    keep &= np.array([parameter_key(task, context, p) not in attempted for p in pool])
    if not keep.any():
        return dict(status='no_distinct_point_in_pool', unit_point=None, new_native_paths=0, goal_complete=False)
    probability, feasibility = _feasibility(history, pool, seed)
    valid = [r for r in rows if r['status'] == 'valid']
    if len(valid) < 2:
        acquisition = probability * distance * np.exp(-np.linalg.norm(pool-.5, axis=1)/.2)
        acquisition[~keep] = -np.inf; at = int(np.argmax(acquisition))
        return _proposal(history, pool[at], 'local_native_feasibility_exploration',
                         feasibility_probability=float(probability[at]), feasibility_model=feasibility,
                         reason='Too few valid native objectives for response-surface exploitation')
    x = np.array([r['unit_point'] for r in valid]); y = np.array([r['objective'] for r in valid])
    noises = [_noise(r, identity) for r in valid]
    gp, center, scale, caught = _regression(x, y, [n[0] for n in noises], seed)
    feasible = [i for i, r in enumerate(valid) if all(r['constraints'][k] <= 1e-12 for k in CONSTRAINTS)]
    improvement = _noisy_improvement(gp, pool, x[feasible], seed) * scale
    acquisition = improvement * probability
    acquisition[~keep] = -np.inf; at = int(np.argmax(acquisition))
    if not np.isfinite(acquisition[at]) or acquisition[at] <= 0:
        return dict(status='no_positive_constrained_acquisition', unit_point=None, new_native_paths=0, goal_complete=False)
    mean, sd = gp.predict(pool[at:at+1], return_std=True)
    return _proposal(history, pool[at], 'noise_aware_constrained_native_GP',
                     acquisition=float(acquisition[at]), expected_improvement=float(improvement[at]),
                     feasibility_probability=float(probability[at]), feasibility_model=feasibility,
                     surrogate_mean=float(center+scale*mean[0]), surrogate_sd=float(scale*sd[0]),
                     kernel=str(gp.kernel_), warnings=caught, acquisition_quadrature_points=64,
                     objective_noise=dict(measured_points=sum(n[1]=='measured_native_variance' for n in noises),
                         assumed_R1_points=sum(n[1]=='assumed_R1_prior' for n in noises),
                         assumed_R1_variance=identity.get('assumed_R1_observation_variance'),
                         interpretation='GP likelihood variance is a declared assumption for unresolved R1, not measured neural variability'),
                     observation_variances_used=[n[0] for n in noises],
                     local_unit_radius=local_radius)
