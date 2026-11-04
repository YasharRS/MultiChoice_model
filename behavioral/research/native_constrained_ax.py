"""Explicit Ax ledger for partial native-control and behavioral observations.

This is a distinct search schema, not a masqueraded legacy Ax state. Unknown J
stays absent from Ax; its independently replayed native control remains in the
separate acquisition data. No acquisition, observer fit or submission occurs.
"""
from copy import deepcopy
import math

from . import goal33_ax_search as ax

SCHEMA = 'goal33_native_feasibility_constrained_Ax_state_v1'
TERMINAL = ('valid', 'measured_infeasible', 'invalid_objective',
            'native_control_infeasible', 'technical_failure')


def validate(state):
    identity = state['identity']
    if (state.get('schema') != SCHEMA
            or state['identity_sha256'] != ax.identity_hash(identity)
            or state['contract_sha256'] != ax.fingerprint(dict(identity=identity,
                objective_signature_sha256=state['objective_signature_sha256'], config=state['config']))
            or not state.get('search_registration') or not state.get('parent_state')
            or state.get('goal_complete') is not False or state.get('human_fit_accepted') is not False):
        raise ValueError('Explicit partial-observation Ax identity/config/lineage required')
    keys, trials = set(), set()
    for row in state['records']:
        ax._physical(row['unit_point'])  # Physical domain is unchanged.
        if (row['parameter_key'] != ax.key(identity['task'], 'source_0', row['unit_point'])
                or row['parameter_key'] in keys or row['trial_index'] in trials
                or row['status'] not in ('pending', *TERMINAL)):
            raise ValueError('Duplicate/foreign partial-observation point or trial')
        keys.add(row['parameter_key']); trials.add(row['trial_index'])
        if row['status'] in ('valid', 'measured_infeasible'):
            value, constraints = row.get('objective'), row.get('constraints')
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    or value < 0 or not isinstance(constraints, dict) or set(constraints) != set(ax.CONSTRAINTS)
                    or not all(math.isfinite(v) for v in constraints.values())
                    or (row['status'] == 'valid') != all(v <= 0 for v in constraints.values())):
                raise ValueError('Actual finite J and signed constraints required')
        elif row.get('objective') is not None or row.get('constraints') is not None:
            raise ValueError('Pending or failed points must not contain fabricated J/constraints')
    if sum(r['status'] == 'pending' for r in state['records']) > 3:
        raise ValueError('At most three pending task candidates')
    for row in state.get('withdrawn_unsubmitted_trials', []):
        if (row.get('withdrawn_without_neural_execution') is not True
                or row['trial_index'] in trials or row['parameter_key'] in keys):
            raise ValueError('Unsubmitted withdrawn reservations cannot become observations')
    return identity


def tell(state, score, measurement, native):
    """Resolve one existing reservation using two byte-bound actual receipts."""
    identity = validate(state); ax.environment()
    if ax.bind(measurement['path']) != measurement:
        raise ValueError('Preserved native score bytes changed')
    import json
    from pathlib import Path
    if json.loads(Path(measurement['path']).read_text(encoding='utf-8-sig')) != score:
        raise ValueError('Score differs from its preserved measurement')
    if (score['task'] != identity['task'] or score['context'] != identity['context']
            or score['registration']['sha256'] != identity['objective_sha256']
            or score.get('actual_native_objective') is not True
            or score.get('score_is_surrogate_prediction') is not False
            or score.get('held_human_outcomes_read') is not False
            or score.get('actual_output_head_sha256') != identity['head_sha256']
            or native['task'] != identity['task'] or native['parameter_key'] != score['parameter_key']
            or native['unit_point'] != score['unit_point'] or native['actual_score'] != measurement
            or native['bank'] != score['native_bank'] or native['J'] != score.get('objective')
            or not math.isfinite(native['native_control_margin'])
            or (native['native_control_margin'] <= 0) != native['control_eligible']
            or native['control_eligible'] != score.get('native_controls_eligible')):
        raise ValueError('Only matched actual ownTRAIN score/native-control observations may enter Ax')
    matches = [r for r in state['records'] if r['parameter_key'] == score['parameter_key']]
    if len(matches) != 1:
        raise ValueError('No unique pending reservation; external points cannot be attached here')
    prior = matches[0]
    if prior['unit_point'] != score['unit_point']:
        raise ValueError('Reserved physical point changed')
    if prior['status'] != 'pending':
        if prior.get('measurement') == measurement and prior.get('native_observation') == native:
            return deepcopy(state)
        raise ValueError('A terminal point cannot be overwritten')
    data = ax._score_data(score)
    if data is not None:
        if (not native['control_eligible'] or score.get('independent_observer_replay_passed') is not True
                or score.get('all_required_mean_groups_predicted') is not True
                or (score['status'] == 'valid') != all(v <= 0 for v in score['choice_guard_deltas'].values())):
            raise ValueError('Failed controls/nonconverged observers cannot supply valid J')
        status = score['status']
    else:
        status = {'invalid': 'invalid_objective', 'native_control_infeasible': 'native_control_infeasible',
                  'technical_failure': 'technical_failure'}.get(score['status'])
        if status is None or score.get('objective') is not None:
            raise ValueError('Explicit failure without a penalty objective required')
        if status == 'native_control_infeasible' and native['control_eligible']:
            raise ValueError('Scientific control-failure status contradicts actual controls')
    out = deepcopy(state); client = ax._restore(state)
    trial = prior['trial_index']
    if client.experiment.trials[trial].status.name != 'RUNNING':
        raise ValueError('Ax reservation is not running; reconcile before importing')
    if data is None:
        client.abandon_trial(trial, reason=score.get('reason', score.get('error', status)))
    else:
        client.complete_trial(trial_index=trial, raw_data=data)
    row = next(r for r in out['records'] if r['trial_index'] == trial)
    row.update(status=status, measurement=deepcopy(measurement), native_observation=deepcopy(native),
        objective=None if data is None else score['objective'],
        constraints=None if data is None else deepcopy(score['choice_guard_deltas']),
        data_SEM=None if data is None else {n: v[1] for n, v in data.items()},
        unknown_R1_noise_was_not_set_to_zero=True)
    out['events'].append(dict(kind='actual_partial_native_tell', trial_index=trial,
        measurement=deepcopy(measurement), native_control_margin=native['native_control_margin'],
        status=status, J_imputed=False))
    out['parent_snapshot_sha256'] = ax.fingerprint(state)
    out['ax_snapshot'] = client.to_json_snapshot()
    validate(out)
    return out


def audit_snapshot(state):
    """Replay Ax storage against full-precision receipts without fitting a GP."""
    validate(state); client = ax._restore(state); data = client.experiment.lookup_data().df
    expected_count, maximum = 0, 0.
    for row in state['records']:
        at = data[data.trial_index == row['trial_index']] if len(data) else data
        trial_status = client.experiment.trials[row['trial_index']].status.name
        if row['status'] in ('valid', 'measured_infeasible'):
            if trial_status != 'COMPLETED' or len(at) != 6:
                raise ValueError('Every valid J needs exactly six actual Ax measurements')
            for name in ('J', *ax.CONSTRAINTS):
                cell = at[at.metric_name == name]
                value = row['objective'] if name == 'J' else row['constraints'][name]
                difference = abs(float(cell['mean'].iloc[0]) - value) if len(cell) == 1 else math.inf
                maximum = max(maximum, difference)
                # Ax's snapshot serializes means to ten decimal places. The
                # acquisition uses the separate full-precision records, never
                # rounded snapshot constraints, to preserve strict gate signs.
                if difference > 5.01e-11 or not cell['sem'].isna().all():
                    raise ValueError('Ax storage differs or unknown R1 SEM became measured zero')
            expected_count += 6
        elif len(at) or trial_status != ('RUNNING' if row['status'] == 'pending' else 'ABANDONED'):
            raise ValueError('Failed/pending trial contains fabricated measurements or wrong Ax status')
    if len(data) != expected_count:
        raise ValueError('Unowned Ax measurements detected')
    return dict(actual_metric_observations=len(data), maximum_Ax_JSON_quantization=maximum,
                unknown_SEM_not_zero=True, full_precision_acquisition_records_preserved=True)
