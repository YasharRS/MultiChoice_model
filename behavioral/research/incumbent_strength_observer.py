"""Unbound K3 M2 observation-layer control; not part of the active Ax scorer.

Root registration must fix the native identity, original outerTRAIN support,
inner folds and matched candidate/reference effort before any real fit. This
module changes no sensory input, choice, time calibration or existing model.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from behavioral.pilot.observation import make_native, quadrature
from . import mean_confidence_transfer as m1
from .pooled_observation import make_target, _mae, _native_group, endpoint_valid
from .pooled_protocol import training_signature

M2_BOUNDS = np.array([[-10., 10.], [0., 5.], [-5., 0.], [0., 5.], [0., 3.]])
M2_ORDER = ('intercept', 'gap', 'latency', 'past_sensory_strength', 'dispersion')


def native_key(row):
    """Image/repetition/physical path binding; outcomes are deliberately absent."""
    value = dict(source_id=str(row['source_id']), noise_level=float(row['noise_level']),
                 label=int(row['label']), repeat=int(row['repeat']))
    for name in ('slot', 'index', 'physical_native_path'):
        if name in row:
            value[name] = row[name]
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def causal_log_strength(sensory_hz, time_ms, crossing_time_ms, *,
                        input_start_ms=50., input_end_ms=1050., dt_ms=.1):
    """log1p of total sensory Hz averaged over strictly past input ticks.

    Pass the *actual additional sensory schedule*, not background, evidence,
    class probabilities or an image/noise-normalized proxy. The decision is an
    absolute simulation clock. After evidence ends, average only its observed
    input window, as in the earlier preregistered strength hypothesis.
    """
    rates = np.asarray(sensory_hz, dtype=np.float64)
    clock = np.asarray(time_ms, dtype=np.float64)
    values = np.array([crossing_time_ms, input_start_ms, input_end_ms, dt_ms], float)
    if (rates.ndim != 2 or rates.shape[1] != 3 or clock.ndim != 1
            or len(clock) != len(rates) or not len(clock) or not np.isfinite(rates).all()
            or not np.isfinite(clock).all() or not np.isfinite(values).all()
            or dt_ms <= 0 or input_start_ms < 0 or input_end_ms <= input_start_ms
            or np.any(rates < 0) or np.any(rates * dt_ms / 1000. > 1.)):
        raise ValueError('Finite actual K3 sensory Hz program on its simulation grid required')
    if not np.allclose(clock, np.arange(len(clock)) * dt_ms, atol=1e-8, rtol=0):
        raise ValueError('Actual simulation clock differs from the registered dt grid')
    indexes = np.rint(values[:3] / dt_ms).astype(int)
    if not np.allclose(indexes * dt_ms, values[:3], atol=1e-8, rtol=0):
        raise ValueError('Input/decision times must be actual simulation ticks')
    stop, begin, end = (int(v) for v in indexes)
    if not 0 <= stop < len(clock) or not 0 <= begin < end <= len(clock):
        raise ValueError('Decision/input boundary is outside the actual simulation')
    if np.any(rates[:begin] != 0) or np.any(rates[end:] != 0):
        raise ValueError('Pass additional sensory input only, with exact registered boundaries')
    stop = min(stop, end)
    if stop <= begin:
        return 0.
    return float(np.log1p(rates[begin:stop].sum(axis=1).mean()))


@dataclass(frozen=True)
class StrengthFeatures:
    keys: tuple
    values: np.ndarray
    proofs: tuple


def build_features(native_rows, schedule_provider, *, input_start_ms=50.,
                   input_end_ms=1050., dt_ms=.1):
    """Build aligned features without manufacturing confidence for omissions.

    Provider(row) returns identity=native_key(actual_batch_item), sensory_hz,
    time_ms and crossing_time_ms. Independently bind the actual archived batch
    metadata/slot, input evidence and gain; never echo the requested endpoint's
    identity without checking that slot. The caller separately hashes this
    feature cache and the immutable input artifacts used to reconstruct it.
    """
    keys = tuple(native_key(row) for row in native_rows)
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate native physical paths cannot become extra observations')
    values = np.full(len(keys), np.nan)
    proofs = []
    for i, row in enumerate(native_rows):
        if int(row['choice']) < 0:
            proofs.append(dict(status='no_unique_decision_no_strength_report'))
            continue
        actual = schedule_provider(row)
        if actual['identity'] != keys[i]:
            raise ValueError('Image/noise/repetition/slot schedule alignment differs')
        crossing = float(actual['crossing_time_ms'])
        if (not np.isfinite(row['L_s']) or float(row['L_s']) < 0
                or abs(crossing - input_start_ms - 1000. * float(row['L_s'])) > 1e-8):
            raise ValueError('Absolute decision clock and recorded onset-relative neural latency differ')
        values[i] = causal_log_strength(actual['sensory_hz'], actual['time_ms'], crossing,
            input_start_ms=input_start_ms, input_end_ms=input_end_ms, dt_ms=dt_ms)
        proofs.append(dict(status='strictly_past_actual_input', crossing_time_ms=crossing,
            input_start_ms=float(input_start_ms), input_end_ms=float(input_end_ms), dt_ms=float(dt_ms),
            actual_sensory_schedule_float64_sha256=hashlib.sha256(np.ascontiguousarray(
                actual['sensory_hz'], dtype='<f8').tobytes()).hexdigest(),
            actual_time_ms_float64_sha256=hashlib.sha256(np.ascontiguousarray(
                actual['time_ms'], dtype='<f8').tobytes()).hexdigest()))
    values.setflags(write=False)
    return StrengthFeatures(keys, values, tuple(proofs))


def _strength(native, features):
    if (not isinstance(features, StrengthFeatures)
            or features.keys != tuple(native_key(row) for row in native.rows)
            or features.values.shape != (len(native.rows),) or len(features.proofs) != len(native.rows)):
        raise ValueError('Native physical-path feature alignment changed')
    valid = np.asarray(native.valid_indices)
    absent = np.ones(len(native.rows), bool); absent[valid] = False
    if (not np.isfinite(features.values[valid]).all() or np.any(features.values[valid] < 0)
            or np.any(np.isfinite(features.values[absent]))):
        raise ValueError('Only actual unique decisions may have finite strength features')
    for i, row in enumerate(native.rows):
        proof = features.proofs[i]
        if int(row['choice']) < 0:
            if proof.get('status') != 'no_unique_decision_no_strength_report':
                raise ValueError('An omitted native path acquired a sensory confidence report')
        elif (proof.get('status') != 'strictly_past_actual_input'
                or not np.isfinite(row['L_s']) or float(row['L_s']) < 0
                or abs(proof['crossing_time_ms'] - proof['input_start_ms'] - 1000. * float(row['L_s'])) > 1e-8):
            raise ValueError('Strength feature belongs to a different decision clock')
    return features.values[valid]


def prepare(human_rows, native_rows, features, *, k, norms):
    """Original balanced mean estimand, retaining all human/native input rows."""
    if k != 3:
        raise ValueError('This narrowly scoped unbound control is K3 only')
    target = make_target(human_rows, k, norms=norms)
    native = make_native(native_rows, k)
    if len(target.rows) != len(human_rows):
        raise ValueError('Do not silently remove human rows from this registered scope')
    human_images = {(r['source_id'], float(r['noise_level']), int(r['true_label_vision'])) for r in target.rows}
    native_images = {(r['source_id'], float(r['noise_level']), int(r['label'])) for r in native.rows}
    if human_images != native_images or target.groups != native.groups:
        raise ValueError('Original human/native images and class/noise groups must match')
    _strength(native, features)
    _, _, total = _native_group(native)
    if np.any(total <= 0) or not np.isfinite(target.means['C']).all():
        raise ValueError('An entirely missing confidence condition has no valid score')
    report = dict(human_rows=len(target.rows), valid_human_C=sum(endpoint_valid(r, 'C') for r in target.rows),
        native_paths=len(native.rows), unique_native_decisions=len(native.valid_indices),
        ties=sum(int(r['choice']) < 0 and bool(r['tie']) for r in native.rows),
        omissions=sum(int(r['choice']) < 0 and not bool(r['tie']) for r in native.rows),
        human_rows_removed=0, images_removed=0, synthetic_native_reports=0,
        estimand='all-human balanced class/noise mean versus conditional unique-native-decision mean',
        per_image_confidence_completeness_claimed=False)
    return target, native, report


def source_folds(rows, *, k=3, seed=0, count=5):
    """Metadata-only class-balanced groups; 28 sources/class need not divide 5."""
    if k != 3 or count != 5 or type(seed) is not int:
        raise ValueError('Register this K3 five-source-fold scope explicitly')
    labels = {}; byclass = {label: set() for label in range(k)}
    for row in rows:
        source = str(row['source_id']); label = int(row['true_label_vision'])
        if label not in byclass or source in labels and labels[source] != label:
            raise ValueError('Source image class identity is inconsistent')
        labels[source] = label; byclass[label].add(source)
    result = {}
    for label, sources in byclass.items():
        if len(sources) < count:
            raise ValueError('Every class needs sources in every inner fold')
        ordered = sorted(sources, key=lambda s: hashlib.sha256(
            (f'goal34-strength-K3-source0-seed{seed}|' + s).encode()).hexdigest())
        result.update({source: i % count for i, source in enumerate(ordered)})
    return result


def scales(native, features):
    base = m1.scales(native)
    s = _strength(native, features); weights = native.weights[native.valid_indices]
    center = float(np.average(s, weights=weights))
    rms = float(np.sqrt(np.average((s - center) ** 2, weights=weights)))
    return dict(mean=base['mean'] + [center], rms=base['rms'] + [max(rms, 1e-12)],
        constant=base['constant'] + [rms < 1e-12],
        features=base['features'] + ['log1p_strictly_past_total_sensory_Hz'],
        learned_on='corresponding confidence innerTRAIN native paths only',
        zero_latency_guard_seconds=base['zero_latency_guard_seconds'])


def nested_theta(theta):
    value = np.asarray(theta, float)
    if value.shape != (4,):
        raise ValueError('A complete existing M1 vector is required')
    return np.array([value[0], value[1], value[2], 0., value[3]])


def _validate_theta(theta):
    value = np.asarray(theta, float)
    if (value.shape != (5,) or not np.isfinite(value).all()
            or np.any(value < M2_BOUNDS[:, 0] - 1e-12)
            or np.any(value > M2_BOUNDS[:, 1] + 1e-12)):
        raise ValueError('M2 observer parameters outside registered bounds')
    return value


class Support:
    """Exact feature triples and original conditional class/noise mass."""
    def __init__(self, native, features, scale):
        group, weights, total = _native_group(native)
        if np.any(total <= 0):
            raise ValueError('No artificial confidence for a missing native condition')
        raw = np.column_stack((native.log_gap, native.log_latency, _strength(native, features)))
        center = np.asarray(scale['mean'], float); rms = np.asarray(scale['rms'], float)
        if (center.shape != (3,) or rms.shape != (3,) or not np.isfinite(center).all()
                or not np.isfinite(rms).all() or np.any(rms <= 0)):
            raise ValueError('Finite positive ownTRAIN scales required')
        self.x, inverse = np.unique((raw - center) / rms, axis=0, return_inverse=True)
        size = len(self.x)
        mass = np.bincount(group * size + inverse, weights=weights,
                           minlength=len(total) * size).reshape(len(total), size)
        self.mass = mass / total[:, None]
        self.z = quadrature(0)[None, :, 2]

    def predict(self, theta):
        t = _validate_theta(theta)
        linear = t[0] + self.x @ t[1:4]
        return self.mass @ (100. * expit(linear[:, None] + t[4] * self.z)).mean(axis=1)


def means(native, features, model):
    if model['status'] != 'converged' or model['family'] != 'M2_past_strength':
        raise ValueError('Invalid or foreign confidence model has no valid predictions')
    return Support(native, features, model['scales']).predict(model['theta'])


def fit(target, native, features, *, m1_model, attempt_seconds=120., max_nfev=2000, progress=None):
    """Three bounded attempts, exactly nested M1, no changes to native paths.

    Caller must independently fit M1 on this same innerTRAIN for BOTH arms;
    reusing a fullTRAIN M1 inside an inner fold is leakage. This function does
    not select M2 using outerheld results or modify the active primary scorer.
    Inner CV evaluates this observer conditional on a frozen human-TRAIN head;
    it does not retrain that head or estimate whole-pipeline generalization.
    """
    if (native.k != 3 or target.groups != native.groups or m1_model['status'] != 'converged'
            or m1_model['family'] != 'M1' or attempt_seconds <= 0 or max_nfev < 1):
        raise ValueError('Valid matched ownTRAIN K3 M1 and operational limits required')
    human_signature = training_signature(target.rows)
    baseline_scale = m1.scales(native)
    for name in ('mean', 'rms', 'constant'):
        if baseline_scale[name] != m1_model['scales'][name]:
            raise ValueError('M1 must be refitted on these exact ownTRAIN native paths')
    scale = scales(native, features); support = Support(native, features, scale)
    nested = nested_theta(m1_model['theta'])
    baseline_prediction = m1.Support(native, baseline_scale).predict(m1_model['theta'], 'M1')
    np.testing.assert_allclose(support.predict(nested), baseline_prediction, atol=1e-10, rtol=0)
    baseline = _mae(target.means['C'], baseline_prediction, target.norms['C'])
    if baseline['missing_model_groups'] or baseline['observed_groups'] != len(target.groups):
        raise ValueError('Incomplete confidence group support is not a valid M2 attempt')
    if not np.isclose(baseline['standardized'], m1_model['objective'], atol=1e-9, rtol=0):
        raise ValueError('M1 objective is not reproducible on this exact ownTRAIN human target')
    seeds = m1.starts(target, native, 'M1', baseline_scale)
    starts = [nested, nested_theta(seeds[1]), nested_theta(seeds[2])]
    starts[2][3] = 1.
    attempts = []; begin = time.monotonic()
    for number, start in enumerate(starts):
        cpu, tick = time.process_time(), time.monotonic(); calls = 0; last = tick
        start = np.clip(start, M2_BOUNDS[:, 0], M2_BOUNDS[:, 1])
        initial = _mae(target.means['C'], support.predict(start), target.norms['C'])['standardized']
        def objective(value):
            nonlocal calls, last
            if time.monotonic() - tick > attempt_seconds:
                raise TimeoutError('Registered M2 confidence attempt watchdog')
            calls += 1
            if progress and time.monotonic() - last >= 5:
                progress(dict(phase='M2_confidence', start=number, evaluations=calls)); last = time.monotonic()
            return _mae(target.means['C'], support.predict(value), target.norms['C'])['standardized']
        try:
            solved = minimize(objective, start, method='Powell', bounds=M2_BOUNDS,
                options=dict(maxfev=int(max_nfev), maxiter=60, xtol=1e-4, ftol=1e-5))
            theta = _validate_theta(solved.x)
            value = float(_mae(target.means['C'], support.predict(theta), target.norms['C'])['standardized'])
            valid = bool(solved.success and np.isfinite(value) and value <= initial + 1e-8
                         and value <= baseline['standardized'] + 1e-8)
            record = dict(status='converged' if valid else 'nonconverged_or_regressed',
                theta=theta.tolist(), objective=value, solver_success=bool(solved.success), message=str(solved.message))
        except Exception as exc:
            record = dict(status='failed_attempt', theta=None, objective=None, solver_success=False,
                          message=type(exc).__name__ + ': ' + str(exc))
        record.update(start=number, initial_theta=start.tolist(), initial_objective=float(initial),
            evaluations=calls, actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - tick)
        attempts.append(record)
        if progress: progress(dict(phase='M2_confidence_attempt_terminal', **record))
    valid = [r for r in attempts if r['status'] == 'converged']
    best = min(valid, key=lambda r: (r['objective'], r['start'])) if valid else None
    return dict(status='converged' if best else 'no_valid_converged_fit', family='M2_past_strength',
        theta=best['theta'] if best else None, objective=best['objective'] if best else None,
        scales=scale, parameter_order=list(M2_ORDER), attempts=attempts,
        selected_start=best['start'] if best else None, nested_M1_objective=baseline['standardized'],
        human_TRAIN_signature=human_signature,
        native_TRAIN_path_keys_sha256=hashlib.sha256(json.dumps(features.keys,
            separators=(',', ':')).encode()).hexdigest(),
        wall_seconds=time.monotonic() - begin, unique_feature_triples=len(support.x),
        observation_quadrature_points=64, quadrature_is_not_native_repetition=True,
        dispersion_not_identified_from_means=True, held_evaluation_performed=False,
        native_choices_or_DT_RT_changed=False)
