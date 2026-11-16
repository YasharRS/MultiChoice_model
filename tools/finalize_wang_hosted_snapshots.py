"""Independently replay backed-up Wang snapshots and merge their measured feedback."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time

from tools import audit_continuous_wang_resume_lineage as lineage
from tools import merge_continuous_wang_hosted_feedback as feedback
from tools import review_continuous_wang_hosted as review
from tools import watch_continuous_wang_hosted as watch
from tools.kaggle_parallel_vision import TERMINAL, error_info, state_lock, write_json
from tools.propose_final_wang_fit import bind, checked, read, require, save


def backup_ready(task, folder, handoff, version):
    path = folder / task / 'exact_saved_run.json'
    inventory = folder / task / 'artifact_inventory' / f'hosted-{task}.json'
    if not path.is_file() or not inventory.is_file():
        return False
    pin, files = read(path), read(inventory)
    require(pin['task'] == task and pin['handoff'] == handoff and pin['version'] == version
            and files['account'] == pin['owner'] and files['ref'] == pin['ref'] and files['version_number'] == version,
            'The snapshot inventory belongs to another exact version')
    return (files['session_status'] in TERMINAL and files['backup_complete'] is True
            and files['listing_stale'] is False and files['available_files'] == files['downloaded_files'] > 0)


def freeze_inventory(path):
    """Bind a complete manifest while the watcher can refresh its live copy."""
    raw = path.read_bytes()
    files = json.loads(raw)
    require(files['session_status'] in TERMINAL and files['backup_complete'] is True
            and files['listing_stale'] is False and files['available_files'] == files['downloaded_files'] > 0,
            'The exact backup is incomplete')
    digest = sha256(raw).hexdigest()
    sealed = path.with_name(f'{path.stem}--{digest}.json')
    if not sealed.is_file():
        with sealed.open('xb') as stream:
            stream.write(raw)
    require(bind(sealed)['sha256'] == digest, 'Sealed inventory bytes changed')
    return sealed


def read_review(task, output, item, parent_watch, parent_reviews, child_watch, objective, t11_reference):
    pin = child_watch / task / 'exact_saved_run.json'
    exact = read(pin)
    output.mkdir(exist_ok=True)
    proof = output / 'review.json'
    inventory = child_watch / task / 'artifact_inventory' / f'hosted-{task}.json'
    capsule = item['input_capsule']
    if not proof.is_file():
        sealed = freeze_inventory(inventory)
        verified = review.audit_inventory(capsule['path'], capsule['sha256'], sealed, exact['ref'], exact['version'],
                                          registration=objective['path'], t11_reference=t11_reference if task == '3class' else None)
        save(proof, verified)
    link = output / 'save_extension.json'
    if not link.is_file():
        lineage.audit_snapshot(parent_watch / task / 'exact_saved_run.json', parent_reviews / task / 'review.json',
                               pin, proof, link)
    receipt = bind(link)
    result = checked(receipt)
    return dict(status='independently_verified', independent=bind(proof), continuation=receipt,
                newly_verified_R1=result['newly_resolved_R1'], newly_verified_R3=result['newly_resolved_R3'],
                newly_verified_R10=result['newly_resolved_R10'])


def run(args):
    handoff, items = watch.validate_handoff(args.handoff)
    objective = checked(handoff)['objective']
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / 'status.json'
    inputs = dict(handoff=handoff, version=args.child_version, child_watch=str(args.child_watch.resolve()),
                  parent_watch=str(args.parent_watch.resolve()), parent_reviews=str(args.parent_reviews.resolve()),
                  prior_history=bind(args.prior_history), t11_reference=bind(args.t11_reference))
    with state_lock(state_path):
        if state_path.is_file():
            state = read(state_path)
            require(state['inputs'] == inputs, 'Use a new output for a different snapshot lineage')
        else:
            state = dict(schema='continuous_wang_hosted_snapshot_finalizer_v1', inputs=inputs,
                         status='waiting_for_exact_backups', tasks={})
        require(type(args.child_version) is int and args.child_version > 1,
                'Use the exact newer saved version')
        while state['status'] not in ('feedback_verified', 'requires_review'):
            for task, item in items.items():
                current = state['tasks'].get(task, {}).get('status')
                if current in ('independently_verified', 'requires_review'):
                    continue
                try:
                    if not backup_ready(task, args.child_watch, handoff, args.child_version):
                        state['tasks'][task] = dict(status='waiting_for_exact_backup')
                        continue
                    state['tasks'][task] = dict(status='replaying_native_evidence')
                    write_json(state_path, state)
                    state['tasks'][task] = read_review(task, output / task, item, args.parent_watch,
                        args.parent_reviews, args.child_watch, objective, args.t11_reference)
                except Exception as exc:
                    state['tasks'][task] = dict(status='requires_review', error=error_info(exc))
                write_json(state_path, state)
            phases = {row['status'] for row in state['tasks'].values()}
            if phases <= {'independently_verified', 'requires_review'}:
                if phases == {'independently_verified'} and len(state['tasks']) == len(items):
                    try:
                        merge_path = output / 'feedback'
                        prior = checked(inputs['prior_history'])
                        require(prior['objective_registration'] == objective, 'Finalizer objective differs')
                        receipt = merge_path / 'merge.json'
                        state['feedback'] = bind(receipt) if receipt.is_file() else feedback.merge(args.prior_history,
                            args.handoff, [output/task/'review.json' for task in items], merge_path)
                        state['status'] = 'feedback_verified'
                    except Exception as exc:
                        state.update(status='requires_review', error=error_info(exc))
                else:
                    state['status'] = 'requires_review'
            write_json(state_path, state)
            if state['status'] != 'waiting_for_exact_backups' or not args.watch:
                break
            time.sleep(30)
        return state


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ('handoff', 'parent-watch', 'parent-reviews', 'child-watch', 'prior-history', 't11-reference', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--child-version', type=int, required=True)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    result = run(args)
    print(result, flush=True)
    return int(result['status'] == 'requires_review')


if __name__ == '__main__':
    raise SystemExit(main())
