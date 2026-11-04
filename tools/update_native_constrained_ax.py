"""Import one fully preserved wave into fresh forked Ax state snapshots.

Requires independent raw-control replay. Does not edit submitted code, prior
snapshots, fit observers/GPs, ask candidates or submit jobs.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import argparse
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from behavioral.research import native_constrained_ax as engine
from behavioral.research import goal33_ax_search as ax
from behavioral.research.goal32_native_objective import bind, bound, read, sha
from tools.goal33_ax_optimizer import check_registration
from tools.kaggle_parallel_vision import state_lock, write_json


def update(registration, output):
    tick, cpu = time.monotonic(), time.process_time()
    reg = read(registration)
    if reg['schema'] != 'registered_partial_native_Ax_feedback_v1':
        raise ValueError('Prospective explicit fork-feedback registration required')
    for name, digest in reg['source_sha256'].items():
        if sha(ROOT/name) != digest: raise ValueError('Registered feedback source changed')
    controller = bound(reg['terminal_controller'])
    if (controller['status'] != 'Ax_native_results_ready_for_tell'
            or controller.get('Ax_handoff') != reg['handoff']
            or controller.get('all_available_outputs_preserved') is not True):
        raise ValueError('Wait for genuine terminal preserved native handoff; do not duplicate a live scorer')
    handoff = bound(reg['handoff'])
    if (handoff['schema'] != 'goal33_Ax_verified_native_tell_handoff_v1'
            or handoff['status'] != 'ready_for_Ax_host_tell' or handoff['held_outcomes_used'] is not False
            or handoff['Ax_tell_performed'] or handoff['Ax_ask_performed']):
        raise ValueError('Wait for genuine terminal preserved native handoff; do not duplicate a live scorer')
    bank = bound(handoff['native_bank']); bound(handoff['reference_bank'])
    manifest = bound(handoff['jobs_manifest']); request = bound(handoff['Ax_requests'])
    data = bound(reg['native_data']); costs = bound(reg['costs'])
    if (bank['status'] != 'verified' or data['status'] != 'verified'
            or data['raw_human_rows_read'] or data['surrogate_predictions_or_imputed_J']
            or not costs['all_prior_charges_retained'] or costs['native_bank'] != handoff['native_bank']
            or request['analysis_registration'] != handoff['analysis_registration']):
        raise ValueError('Exact native/provenance/cost/partial-data bindings required')
    jobs = {j['job']: j for j in manifest['jobs']}
    if len(jobs) != 6 or len(handoff['measurements']) != 6:
        raise ValueError('Complete original six-point wave required')
    observations = {(r['task'], r['parameter_key']): r for r in data['records']}
    if len(observations) != len(data['records']): raise ValueError('Duplicate native observations')
    output = Path(output).resolve()
    if output.exists(): raise FileExistsError('Preserve every feedback attempt and original state')
    output.mkdir(parents=True)
    with state_lock(output/'feedback.json'):
        summary = {}
        for task in ('3class', '4class'):
            original = bound(reg['states'][task]); engine.validate(original)
            objective = check_registration(original)
            protocol = bound(objective['protocol'])
            fold = next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold'] == 0)
            if (request['tasks'][task]['ax_state_binding'] != reg['states'][task]
                    or original['identity_sha256'] != request['tasks'][task]['identity_sha256']
                    or original['provenance']['objective_registration'] != handoff['analysis_registration']):
                raise ValueError('This execution did not reserve these exact fork states')
            pending = {r['parameter_key']: r for r in original['records'] if r['status'] == 'pending'}
            items = [r for r in handoff['measurements'] if r['task'] == task]
            if len(items) != 3 or {r['parameter_key'] for r in items} != set(pending):
                raise ValueError('Every pending trial must resolve exactly once, with no external additions')
            current = original
            for item in items:
                row = pending[item['parameter_key']]; score = bound(item['result'])
                owner = [j for j in jobs.values() if j['tasks'] == [task]
                         and j['joint_intrinsic_design']['parameter_key'] == row['parameter_key']]
                if len(owner) != 1: raise ValueError('Native point has no unique notebook owner')
                job = owner[0]; scorer = read(Path(item['result']['path']).parent/'controller.json')
                if (scorer['status'] != 'terminal_'+score['status'] or scorer['result'] != item['result']
                        or item['trial_index'] != row['trial_index'] or item['evaluation_key'] != row['evaluation_key']
                        or item['identity_sha256'] != original['identity_sha256']
                        or item['actual_native_measurement'] is not True or item['surrogate_prediction']
                        or item['held_outcomes_used'] or item['objective'] != score['objective']
                        or job['Ax_trial_index'] != row['trial_index']
                        or job['Ax_identity_sha256'] != original['identity_sha256']
                        or score['native_bank'] != handoff['native_bank']
                        or score['reference_bank'] != handoff['reference_bank']
                        or score['source_sha256'] != objective['source_sha256']
                        or score['original_TRAIN_signature'] != fold['train_signature']
                        or score['original_TRAIN_margins'] != fold['human_human_margins']):
                    raise ValueError('Terminal ownTRAIN score/slot/trial/implementation identity changed')
                native = observations[(task, row['parameter_key'])]
                current = engine.tell(current, score, item['result'], native)
            for prior in original['records']:
                if prior['status'] != 'pending':
                    if next(r for r in current['records'] if r['parameter_key'] == prior['parameter_key']) != prior:
                        raise ValueError('A prior actual observation changed')
            proof = engine.audit_snapshot(current)
            folder = output/task; folder.mkdir()
            write_json(folder/'state.json', current)
            write_json(folder/'history.json', dict(identity=current['identity'], identity_sha256=current['identity_sha256'],
                records=current['records'], objective_signature_sha256=current['objective_signature_sha256']))
            summary[task] = dict(state=bind(folder/'state.json'), history=bind(folder/'history.json'),
                prior_state=reg['states'][task], Ax_snapshot_audit=proof,
                actual_points=len(current['records']), pending=sum(r['status']=='pending' for r in current['records']),
                J_observations=sum(r['status'] in ('valid','measured_infeasible') for r in current['records']),
                new_points=[dict(trial_index=r['trial_index'], status=r['status'], objective=r['objective'])
                            for r in current['records'] if r['parameter_key'] in pending])
        result = dict(schema='verified_partial_native_Ax_feedback_v1', status='actual_results_imported_no_new_ask',
            registration=bind(registration), tasks=summary, partial_native_data=reg['native_data'], costs=reg['costs'],
            no_failed_J_imputation=True, all_prior_observations_preserved=True,
            new_fits=0, new_neural_paths=0, new_submissions=0, held_human_outcomes_read=False,
            actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
            human_fit_accepted=False, goal_complete=False)
        write_json(output/'feedback.json', result)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=update(a.registration,a.output)
    print(json.dumps(dict(status=v['status'],tasks={t:r['J_observations'] for t,r in v['tasks'].items()})))
