"""Restrict a TRAIN search using independently preserved no-stimulus controls."""
from pathlib import Path
from behavioral.pilot.common import read, write, sha

POLICY = ('rule', 'threshold_hz', 'margin_hz', 'dwell_ms', 'gate_fraction')


def restrict_views(views, controls, constraint):
    original = constraint['reference_view']; candidate = constraint['controlled_setting']
    allowed = {r['id']: r for r in constraint['allowed_policies']}
    technical = {r['index'] for r in controls if r['controls_eligible']}
    eligible = []
    for i, view in enumerate(views):
        reference = view == original
        valid = (view['setting'] == candidate and view['readout_id'] in allowed
                 and all(view[key] == allowed[view['readout_id']][key] for key in POLICY))
        if i in technical and (reference or valid):eligible.append(i)
    ref = [i for i, v in enumerate(views) if v == original]
    if len(ref) != 1 or ref[0] not in eligible:
        raise ValueError('The unchanged technically eligible original comparator is required')
    return eligible


def create(parent_lock, jobs, state, proof, output):
    from tools.audit_native_background_readouts import audit
    parent_lock, jobs, state, proof, output = map(lambda p: Path(p).resolve(), (parent_lock, jobs, state, proof, output))
    if output.exists():raise FileExistsError('Preserve each background constraint')
    parent = read(parent_lock); verification = read(parent_lock.parent/'lock_verification.json')
    if verification['status'] != 'verified_without_refitting' or verification['deployment_lock_sha256'] != sha(parent_lock):
        raise ValueError('Reviewed parent selection required')
    replay = audit(jobs, state, proof, None); job = read(jobs)['jobs'][0]
    setting = parent['calibrations']['selected']['view']['setting']
    if (replay['actual_locked']['eligible'] or job['native_plan']['candidates'] != [setting]
            or job['deployment_lock_sha256'] != sha(parent_lock)):
        raise ValueError('Constraint must address the actual failed locked candidate')
    result = dict(schema='preserved_background_constraint_v1', status='prepared', task=parent['task'],
        parent_lock=str(parent_lock), parent_lock_sha256=sha(parent_lock),
        jobs=str(jobs), jobs_sha256=sha(jobs), state=str(state), native_proof=str(proof), native_proof_sha256=sha(proof),
        background_replay=replay, controlled_setting=setting,
        reference_view=parent['calibrations']['reference']['view'],
        allowed_policies=[p['policy'] for p in replay['policies'] if p['eligible']],
        human_observations_loaded=False, stimulus_scores_used=False, replacement_selected=False,
        control_selection_is_development=True, independent_future_control_confirmation_required=True,
        code_sha256=sha(__file__), goal_complete=False)
    write(output, result);return result


def eligible_views(bank, controls, binding=None):
    if binding is None:return [r['index'] for r in controls if r['controls_eligible']]
    from tools.audit_native_background_readouts import audit
    path = Path(binding['path']); constraint = read(path)
    if (sha(path) != binding['sha256'] or constraint['schema'] != 'preserved_background_constraint_v1'
            or constraint['status'] != 'prepared' or constraint['code_sha256'] != sha(__file__)
            or sha(constraint['parent_lock']) != constraint['parent_lock_sha256']
            or sha(constraint['jobs']) != constraint['jobs_sha256']
            or sha(constraint['native_proof']) != constraint['native_proof_sha256']):
        raise ValueError('Technical eligibility constraint or its provenance changed')
    parent = read(constraint['parent_lock'])
    if bank['task'] != constraint['task'] or parent['bank_sha256'] != sha(parent['bank']) or bank != read(parent['bank']):
        raise ValueError('Different sensory/native search bank')
    # Reconstruct only the no-stimulus paths, never image/human scores.
    replay = audit(constraint['jobs'], constraint['state'], constraint['native_proof'], None)
    if replay != constraint['background_replay']:
        raise ValueError('Preserved background policy results no longer reconstruct')
    allowed = [p['policy'] for p in replay['policies'] if p['eligible']]
    if allowed != constraint['allowed_policies'] or parent['calibrations']['reference']['view'] != constraint['reference_view']:
        raise ValueError('Control-filtered policies or original comparator changed')
    return restrict_views(bank['views'], controls, constraint)
