"""Finite persisted Ax ask/tell for the new Goal37 recurrence interaction.

Only reviewed full-ownTRAIN native measurements enter the model. The one
cached center is explicitly imported; old four/six-dimensional histories are
never pooled. Ax searches unit coordinates; native requests carry the full
physical circuit. Ledger floats repair Ax DataFrame JSON precision on restore.
"""
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re

import numpy as np

from . import recurrence_interaction_domain as domain

SCHEMA = 'goal37_recurrence_Ax_state_v1'
CONSTRAINTS = ('choice_jsd', 'accuracy_mae', 'max_response_bias', 'tie_fraction', 'timeout_fraction')
IDENTITY_FIELDS = ('task', 'context', 'head_sha256', 'objective_sha256', 'support_sha256', 'anchor_sha256')
PINS = {'ax-platform': '1.3.1', 'botorch': '0.18.1', 'gpytorch': '1.15.2', 'linear_operator': '0.6.1'}
DEFAULT_CONFIG = dict(seed=20261111, initialization_points=3, required_design_rank=3,
    minimum_model_observations=4, minimum_unit_distance=.05, maximum_candidate_attempts=64,
    acquisition_num_restarts=5, acquisition_raw_samples=128, acquisition_maxiter=100,
    maximum_parallel_candidates=3, maximum_new_native_points=6, maximum_waves=2,
    stagnation_relative_improvement=.05, stagnation_consecutive_waves=2,
    noise_policy='unknown_R1_SEM_None_inferred_by_GP',
    acquisition='qLogNoisyExpectedImprovement')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Immutable native/optimizer input changed')
    return json.loads(Path(spec['path']).read_text(encoding='utf-8-sig'))


def identity_hash(identity):
    if (set(identity) != set(IDENTITY_FIELDS) or identity['context'] != 'source_0'
            or identity['task'] not in domain.HEADS
            or any(not isinstance(identity[n], str) or not re.fullmatch('[0-9a-f]{64}', identity[n])
                   for n in IDENTITY_FIELDS[2:])
            or identity['head_sha256'] != domain.HEADS[identity['task']]
            or identity['support_sha256'] != domain.SUPPORT[identity['task']]
            or identity['anchor_sha256'] != domain.anchor_signature(identity['task'])):
        raise ValueError('Protected head/circuit and complete source0 support identity required')
    return fingerprint(identity)


def environment():
    actual = {name: importlib.metadata.version(name) for name in PINS}
    if actual != PINS:
        raise ValueError('Use the pinned isolated Ax optimizer environment')
    import torch
    torch.set_num_threads(1)
    return dict(packages=actual, torch=torch.__version__, numpy=np.__version__,
                torch_path=str(Path(torch.__file__).resolve()), R1_SEM=None)


def _client(config):
    from ax.service.ax_client import AxClient
    from ax.service.utils.instantiation import ObjectiveProperties
    from ax.adapter.registry import Generators
    from ax.generation_strategy.generation_strategy import GenerationStrategy
    from ax.generation_strategy.generation_node import GenerationStep
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    strategy = GenerationStrategy(nodes=[GenerationStep(generator=Generators.BOTORCH_MODULAR,
        num_trials=-1, generator_kwargs={'botorch_acqf_class': qLogNoisyExpectedImprovement},
        generator_gen_kwargs={'model_gen_options': {'optimizer_kwargs': dict(
            num_restarts=config['acquisition_num_restarts'], raw_samples=config['acquisition_raw_samples'],
            options=dict(maxiter=config['acquisition_maxiter']))}}, should_deduplicate=True)])
    client = AxClient(generation_strategy=strategy, random_seed=config['seed'], verbose_logging=False,
                      enforce_sequential_optimization=False)
    client.create_experiment(parameters=[dict(name=name, type='range', value_type='float', bounds=[0., 1.])
        for name in domain.ORDER], objectives={'J': ObjectiveProperties(minimize=True)},
        outcome_constraints=[name+' <= 0' for name in CONSTRAINTS],
        immutable_search_space_and_opt_config=True)
    return client


def _contract(state):
    return fingerprint(dict(identity=state['identity'], objective_signature_sha256=state['objective_signature_sha256'],
                            config=state['config'], provenance=state['provenance']))


def new_state(identity, objective_signature_sha256, provenance, config=None):
    environment(); identity_hash(identity)
    if not re.fullmatch('[0-9a-f]{64}', objective_signature_sha256):
        raise ValueError('Original full-mean objective signature is required')
    cfg = dict(DEFAULT_CONFIG, **(config or {}))
    if (set(cfg) != set(DEFAULT_CONFIG) or any(cfg[name] != DEFAULT_CONFIG[name] for name in (
            'initialization_points', 'required_design_rank', 'minimum_model_observations',
            'maximum_parallel_candidates', 'maximum_new_native_points', 'maximum_waves',
            'stagnation_relative_improvement', 'stagnation_consecutive_waves', 'noise_policy', 'acquisition'))
            or not 0 < cfg['minimum_unit_distance'] < .3):
        raise ValueError('Fixed finite 3D initialization, noise and stopping policies required')
    value = dict(schema=SCHEMA, identity=deepcopy(identity), identity_sha256=identity_hash(identity),
        objective_signature_sha256=objective_signature_sha256, config=cfg, provenance=deepcopy(provenance),
        records=[], events=[], sobol_position=0, engine=environment(), ax_snapshot=_client(cfg).to_json_snapshot(),
        parent_snapshot_sha256=None, new_native_jobs=0, human_fit_accepted=False, goal_complete=False)
    value['contract_sha256'] = _contract(value)
    return value


def _ax_parameters(unit):
    return {name: float(x) for name, x in zip(domain.ORDER, unit)}


def validate(state):
    if (state.get('schema') != SCHEMA or state['identity_sha256'] != identity_hash(state['identity'])
            or state['contract_sha256'] != _contract(state)):
        raise ValueError('Optimizer identity/config/objective contract changed')
    seen, trials = set(), set()
    task = state['identity']['task']
    for row in state['records']:
        if (row['parameter_key'] != domain.key(task, 'source_0', row['unit_point'])
                or row['parameters'] != domain.circuit(task, row['unit_point']).to_dict()
                or row['ax_parameters'] != _ax_parameters(row['unit_point'])
                or row['parameter_key'] in seen or row['trial_index'] in trials
                or row['status'] not in ('pending', 'valid', 'measured_infeasible', 'choice_only',
                                         'invalid_objective', 'native_control_infeasible', 'technical_failure')):
            raise ValueError('Duplicate/foreign point, changed physical circuit or trial')
        if row.get('origin') == 'cached_anchor' and row['unit_point'] != [.5]*3:
            raise ValueError('Only the exact protected center can be imported')
        if row['status'] == 'pending' and row.get('objective') is not None:
            raise ValueError('Pending/fantasy values are not observations')
        seen.add(row['parameter_key']); trials.add(row['trial_index'])
    anchors = [r for r in state['records'] if r.get('origin') == 'cached_anchor']
    if len(anchors) > 1:
        raise ValueError('Only one compatible cached anchor may enter the new history')
    if len(state['records'])-len(anchors) > state['config']['maximum_new_native_points']:
        raise ValueError('Finite native point allowance exceeded')
    return state['identity']


def restore_exact_client(state):
    """Check rounded SDK snapshot, then restore only byte-exact ledger means."""
    validate(state)
    from ax.core.data_utils import DataLoaderConfig, extract_experiment_data
    from ax.service.ax_client import AxClient
    client = AxClient.from_json_snapshot(deepcopy(state['ax_snapshot']), verbose_logging=False)
    if set(client.experiment.trials) != {r['trial_index'] for r in state['records']}:
        raise ValueError('Foreign SDK trials are not part of the measured/pending ledger')
    serialized = client.experiment.lookup_data().df
    terminal = {'valid': 'COMPLETED', 'measured_infeasible': 'COMPLETED', 'choice_only': 'EARLY_STOPPED'}
    for row in state['records']:
        if row['status'] != 'pending':
            score = bound(row['measurement'])
            expected_data, expected_status = _checked_score(state, score)
            if row['data'] != expected_data or row['status'] != expected_status:
                raise ValueError('Immutable native observation data differs from its preserved measurement')
        trial = client.experiment.trials[row['trial_index']]
        if trial.arm.parameters != row['ax_parameters']:
            raise ValueError('Ax arm parameters changed in serialization')
        if row['status'] not in terminal:
            expected = 'RUNNING' if row['status'] == 'pending' else 'ABANDONED'
            if trial.status.name != expected:
                raise ValueError('Ax pending/failed trial status changed')
            continue
        subset = serialized[serialized.trial_index == row['trial_index']]
        means = dict(zip(subset.metric_name, subset['mean']))
        if (trial.status.name != terminal[row['status']] or len(subset) != len(row['data'])
                or set(means) != set(row['data']) or not bool(subset['sem'].isna().all())
                or not all(math.isclose(means[n], v, rel_tol=0, abs_tol=5.01e-11)
                           for n, v in row['data'].items())):
            raise ValueError('Ax snapshot changed measured support, precision or unknown SEM')
        trial.update_trial_data(raw_data={n: (v, None) for n, v in row['data'].items()})
    if any(r['status'] in terminal for r in state['records']):
        loaded = extract_experiment_data(client.experiment, DataLoaderConfig()).observation_data
        for row in state['records']:
            if row['status'] in terminal:
                values = loaded.xs(row['trial_index'], level='trial_index')
                if len(values) != 1 or values['mean'].iloc[0].dropna().to_dict() != row['data']:
                    raise ValueError('BoTorch must see exact measured values and absent J must remain absent')
    return client


def _checked_score(state, score):
    identity = state['identity']; task = identity['task']
    control_failure = score.get('status') == 'native_control_infeasible'
    if (score.get('task') != task or score.get('context') != 'source_0'
            or score.get('actual_output_head_sha256') != identity['head_sha256']
            or score.get('original_TRAIN_signature') != identity['support_sha256']
            or score.get('ownTRAIN_native_paths') != (0 if control_failure else domain.TRAIN_IMAGES[task])
            or score.get('human_TRAIN_rows') != 20*domain.TRAIN_IMAGES[task]
            or score.get('full_presented_native_images') != (0 if control_failure else 180*int(task[0]))
            or score.get('primary_confidence') != domain.CONFIDENCE[task]
            or score.get('held_human_outcomes_read') is not False
            or score.get('score_is_surrogate_prediction') is not False
            or score.get('registration', {}).get('sha256') != identity['objective_sha256']
            or score.get('parameter_key') != domain.key(task, 'source_0', score['unit_point'])
            or score.get('parameters') != domain.circuit(task, score['unit_point']).to_dict()
            or score.get('noise_variance') is not None or score.get('constraint_noise_variances') is not None):
        raise ValueError('Only exact full-ownTRAIN reviewed native R1 measurements may enter Ax')
    if score.get('original_TRAIN_margins') != state['provenance']['original_TRAIN_margins']:
        raise ValueError('Original human-human margins changed')
    if control_failure and (score.get('expected_full_presented_images') != 180*int(task[0])
            or score.get('native_controls_eligible') is not False or score.get('objective') is not None
            or score.get('choice_guard_deltas') not in (None, {})
            or score.get('independent_observer_replay_passed') is not False
            or score.get('all_required_mean_groups_predicted') is not False
            or score.get('observer_fits_started') is not False):
        raise ValueError('Native-control failure must retain zero image paths, no observer and no invented guards/J')
    status = score.get('status')
    deltas = score.get('choice_guard_deltas') or {}
    finite_guards = (set(deltas) == set(CONSTRAINTS)
                     and all(type(v) in (int, float) and math.isfinite(v) for v in deltas.values()))
    if status in ('valid', 'measured_infeasible'):
        if (score.get('actual_native_objective') is not True or score.get('native_controls_eligible') is not True
                or score.get('independent_observer_replay_passed') is not True
                or score.get('all_required_mean_groups_predicted') is not True
                or type(score.get('objective')) not in (int, float)
                or not math.isfinite(score['objective']) or score['objective'] < 0 or not finite_guards):
            raise ValueError('A finite J requires valid native controls, observer replay and all signed guards')
        if (status == 'valid') != all(v <= 0 for v in deltas.values()):
            raise ValueError('Measured feasibility disagrees with actual signed guards')
        return dict(J=float(score['objective']), **{n: float(deltas[n]) for n in CONSTRAINTS}), status
    if score.get('objective') is not None:
        raise ValueError('Invalid/nonconverged scientific outcomes may not receive invented penalty J')
    if status == 'invalid' and score.get('native_controls_eligible') is True and finite_guards:
        return {n: float(deltas[n]) for n in CONSTRAINTS}, 'choice_only'
    mapped = {'invalid': 'invalid_objective', 'native_control_infeasible': 'native_control_infeasible',
              'technical_failure': 'technical_failure'}.get(status)
    if mapped is None:
        raise ValueError('Explicit native scientific/technical status required')
    return {}, mapped


def tell(state, score, measurement, independent_review, *, import_anchor=False):
    validate(state); environment()
    if bound(measurement) != score:
        raise ValueError('Score differs from its immutable measurement')
    review = bound(independent_review)
    if review.get('status') != 'verified' or review.get('held_human_outcomes_read', False) is not False:
        raise ValueError('Independent measurement review must pass before Ax ingestion')
    # The wrapper verifies the review's endpoint/score lineage. The engine also
    # requires an exact result binding, so a different verified document cannot
    # authorize a substituted measurement.
    reviewed_binding = state['provenance']['anchor_measurement'] if import_anchor else measurement
    def contains(value):
        if value == reviewed_binding:
            return True
        if isinstance(value, dict):
            return any(contains(v) for v in value.values())
        return isinstance(value, list) and any(contains(v) for v in value)
    if not contains(review):
        raise ValueError('Independent review does not bind this exact measurement')
    data, status = _checked_score(state, score)
    out = deepcopy(state); client = restore_exact_client(state)
    matching = [r for r in out['records'] if r['parameter_key'] == score['parameter_key']]
    if matching and matching[0]['status'] != 'pending':
        if matching[0].get('measurement') == measurement and matching[0].get('independent_review') == independent_review:
            return out
        raise ValueError('A terminal native point cannot be overwritten')
    if import_anchor:
        if (out['records'] or score['unit_point'] != [.5]*3 or status != 'valid'
                or any(v != -1e-12 for n, v in data.items() if n != 'J')
                or score.get('cached_anchor_measurement') != out['provenance']['anchor_measurement']
                or score.get('cached_anchor_independent_review') != out['provenance']['anchor_independent_review']):
            raise ValueError('Only one independently bound byte-exact cached protected center can be imported')
        original = bound(out['provenance']['anchor_measurement'])
        if score['objective'] != original['objective']:
            raise ValueError('Cached anchor J cannot be recalibrated or rounded')
        _, index = client.attach_trial(parameters=_ax_parameters(score['unit_point']))
        row = dict(trial_index=index, origin='cached_anchor', method='exact_cached_native_anchor',
                   unit_point=[.5]*3, parameter_key=score['parameter_key'], wave=0)
        out['records'].append(row)
    else:
        if len(matching) != 1:
            raise ValueError('No matching pending native request; old histories cannot be imported')
        row = matching[0]; index = row['trial_index']
        if (score.get('optimizer_identity_sha256') != state['identity_sha256']
                or score.get('evaluation_key') != row['evaluation_key']
                or score.get('trial_index') != row['trial_index']):
            raise ValueError('The measured score does not own this exact reserved Ax trial and identity')
    if data and 'J' in data:
        client.complete_trial(index, raw_data={n: (v, None) for n, v in data.items()})
    elif data:
        client.update_running_trial_with_intermediate_data(index, raw_data={n: (v, None) for n, v in data.items()})
        client.stop_trial_early(index)
    else:
        client.abandon_trial(index, reason=score.get('error', status))
    row.update(status=status, parameters=domain.circuit(out['identity']['task'], score['unit_point']).to_dict(),
        ax_parameters=_ax_parameters(score['unit_point']), objective=data.get('J'), data=data,
        measurement=deepcopy(measurement), independent_review=deepcopy(independent_review),
        data_SEM={n: None for n in data}, unknown_R1_noise_not_zero=True)
    out['events'].append(dict(kind='actual_cached_anchor_tell' if import_anchor else 'actual_native_tell',
        trial_index=index, measurement=deepcopy(measurement), independent_review=deepcopy(independent_review), status=status))
    out['parent_snapshot_sha256'] = fingerprint(state)
    out['ax_snapshot'] = client.to_json_snapshot()
    validate(out); restore_exact_client(out)
    return out


def design_rank(rows):
    points = np.array([r['unit_point'] for r in rows if r['status'] in ('valid', 'measured_infeasible')])
    return int(np.linalg.matrix_rank(points-points[0], tol=1e-8)) if len(points) > 1 else 0


def _acquisition_proof(client, index, records):
    """Assert GP observations are the actual ledger, with no fantasy scores."""
    import torch
    trial = client.experiment.trials[index]
    generator = client.generation_strategy.adapter.generator
    if generator.botorch_acqf_class.__name__ != 'qLogNoisyExpectedImprovement':
        raise ValueError('Only the registered constrained noisy acquisition is allowed')
    expected = {n: sum(n in r.get('data', {}) for r in records) for n in ('J',)+CONSTRAINTS}
    observed = {}
    for data in generator.surrogate.training_data:
        if (data.Yvar is not None or data.X.dtype != torch.float64 or data.Y.dtype != torch.float64
                or data.X.shape[-1] != 3 or not bool(torch.isfinite(data.X).all() and torch.isfinite(data.Y).all())):
            raise ValueError('GP must infer unknown R1 noise from finite actual observations')
        for name in data.outcome_names:
            if name in observed:
                raise ValueError('Duplicate GP outcome support')
            observed[name] = len(data.X)
    acquisition = trial.generator_run.gen_metadata['expected_acquisition_value']
    if isinstance(acquisition, list) and len(acquisition) == 1:
        acquisition = acquisition[0]
    if (observed != expected or type(acquisition) not in (int, float) or not math.isfinite(acquisition)
            or not all(bool(torch.isfinite(p).all()) for p in generator.surrogate.model.parameters())):
        raise ValueError('Acquisition requires exact measured support and finite GP parameters')
    return dict(GP_training_rows=observed, expected_log_acquisition=acquisition,
                R1_SEM=None, surrogate_values_are_not_measurements=True)


def progress(state):
    validate(state)
    anchor = next((r for r in state['records'] if r.get('origin') == 'cached_anchor'), None)
    best = anchor['objective'] if anchor else None
    waves = []
    for wave in range(1, 1+state['config']['maximum_waves']):
        rows = [r for r in state['records'] if r.get('wave') == wave]
        if not rows or any(r['status'] == 'pending' for r in rows):
            continue
        values = [r['objective'] for r in rows if r['status'] == 'valid']
        next_best = min([best]+values) if best is not None else (min(values) if values else None)
        improvement = 0. if best is None or best == 0 else (best-next_best)/best
        waves.append(dict(wave=wave, points=len(rows), relative_improvement=improvement,
                          best_feasible_J=next_best))
        best = next_best
    stagnant = (len(waves) >= 2 and all(r['relative_improvement'] < .05 for r in waves[-2:]))
    created = len([r for r in state['records'] if r.get('origin') != 'cached_anchor'])
    return dict(completed_waves=waves, two_wave_stagnation=stagnant,
        new_reserved_points=created, remaining_native_point_slots=6-created,
        operational_stage_complete=created >= 6 and not any(r['status'] == 'pending' for r in state['records']),
        human_fit_accepted=False, goal_complete=False)


def ask(state, count=3):
    identity = validate(state); environment()
    if type(count) is not int or not 1 <= count <= 3:
        raise ValueError('One to three parallel native candidates required')
    if any(r['status'] == 'pending' for r in state['records']):
        raise ValueError('Export/resume existing pending requests before generating another batch')
    anchors = [r for r in state['records'] if r.get('origin') == 'cached_anchor' and r['status'] == 'valid']
    if len(anchors) != 1:
        raise ValueError('A byte-exact reviewed feasible native anchor is required before asking')
    completed_waves = len([e for e in state['events'] if e['kind'] == 'ask_pending'])
    report = progress(state)
    if (completed_waves >= 2 or report['remaining_native_point_slots'] < count or report['two_wave_stagnation']):
        raise ValueError('Finite native allowance/stagnation reached; review the bottleneck instead of unchanged continuation')
    initial = completed_waves == 0
    if initial and count != 3:
        raise ValueError('The prospective initialization reserves exactly three Sobol points')
    measured = [r for r in state['records'] if r['status'] in ('valid', 'measured_infeasible')]
    if not initial and (len(measured) < 4 or design_rank(measured) < 3):
        raise ValueError('Insufficient full-rank actual J support for qLogNEI; no synthetic fallback')
    out = deepcopy(state); client = restore_exact_client(state); rows, rejected = [], []
    from ax.adapter.registry import Generators
    for _ in range(count):
        for attempt in range(state['config']['maximum_candidate_attempts']):
            if initial:
                sobol = Generators.SOBOL(experiment=client.experiment, seed=state['config']['seed'],
                                        init_position=out['sobol_position'])
                unit = [float(sobol.gen(1).arms[0].parameters[n]) for n in domain.ORDER]
                out['sobol_position'] += 1; index = None; method = 'Ax_Sobol_initialization'
            else:
                raw, index = client.get_next_trial()
                unit = [float(raw[n]) for n in domain.ORDER]; method = 'Ax_BoTorch_constrained_qLogNEI'
                acquisition_proof = _acquisition_proof(client, index, out['records'])
            point = domain.key(identity['task'], 'source_0', unit)
            distance = min(float(np.linalg.norm(np.asarray(unit)-r['unit_point'])) for r in out['records'])
            existing = np.array([r['unit_point'] for r in out['records']])
            rank_before = int(np.linalg.matrix_rank(existing-existing[0], tol=1e-8)) if len(existing) > 1 else 0
            combined = np.vstack([existing, unit])
            rank_after = int(np.linalg.matrix_rank(combined-combined[0], tol=1e-8))
            reason = 'duplicate_or_near_existing' if distance < state['config']['minimum_unit_distance'] else None
            if initial and rank_after <= rank_before:
                reason = reason or 'initialization_does_not_add_independent_direction'
            if reason:
                if index is not None:
                    client.abandon_trial(index, reason=reason)
                    # Rejected SDK trials are not actual trials. Preserve their
                    # proposal metadata, remove the unsubmitted Ax reservation.
                    raise RuntimeError('A constrained GP proposal duplicated a reserved point; preserve and review before re-ask')
                rejected.append(dict(unit_point=unit, reason=reason)); continue
            if index is None:
                _, index = client.attach_trial(parameters=_ax_parameters(unit))
            row = dict(trial_index=index, unit_point=unit, ax_parameters=_ax_parameters(unit),
                parameters=domain.circuit(identity['task'], unit).to_dict(), parameter_key=point,
                evaluation_key=fingerprint(dict(identity_sha256=state['identity_sha256'], parameter_key=point)),
                status='pending', method=method, origin='new_native_request', wave=completed_waves+1,
                objective=None, rank_before=rank_before, rank_after=rank_after)
            if not initial:
                row['acquisition_proof'] = acquisition_proof
            out['records'].append(row); rows.append(deepcopy(row)); break
        else:
            raise RuntimeError('Finite candidate attempts exhausted without a valid new reservation')
    out['events'].append(dict(kind='ask_pending', wave=completed_waves+1, trial_indices=[r['trial_index'] for r in rows],
        rejected_proposals=rejected, actual_observations_added=0))
    out['parent_snapshot_sha256'] = fingerprint(state); out['ax_snapshot'] = client.to_json_snapshot()
    validate(out); restore_exact_client(out)
    return out, dict(status='pending_actual_native_measurements', identity=deepcopy(identity),
        identity_sha256=state['identity_sha256'], context='source_0', candidates=rows,
        readonly_center=deepcopy(anchors[0]), completed_actual_objectives=len(measured),
        completed_design_rank=design_rank(measured), R1_SEM=None, surrogate_values_are_not_results=True,
        new_native_jobs=0, human_fit_accepted=False, goal_complete=False)
