"""Build an immutable local optimizer history from independently replayed notebook versions."""

from argparse import ArgumentParser
import math
from pathlib import Path

from tools import review_continuous_wang_hosted as review
from tools.bootstrap_continuous_wang import add_nominal
from tools.continuous_wang_acquisition import measured_outputs
from tools.final_wang_kaggle_objective import TASKS
from tools.propose_final_wang_fit import SCHEMA, bind, checked, circuit, require, save
from tools.watch_continuous_wang_hosted import validate_handoff


def merge(history_path, handoff_path, review_paths, output):
    source = bind(history_path)
    history = checked(source)
    handoff, items = validate_handoff(handoff_path)
    objective = history['objective_registration']
    require(history['schema'] == SCHEMA and checked(handoff)['objective'] == objective,
            'The notebook handoff belongs to a different optimization history')
    checked(objective)
    output = Path(output).resolve()
    packets = {}
    for path in review_paths:
        receipt = bind(path)
        proof = checked(receipt)
        task = proof['task']
        require(proof['schema'] == review.SCHEMA and task in items and task not in packets
                and proof['local_objective_registration'] == objective and proof['objective'] == objective['sha256']
                and proof['input_capsule'] == items[task]['input_capsule']
                and proof['package_sha256'] == proof['input_capsule']['sha256']
                and proof['whole_version_preserved'] is True,
                'Expected an independent full backup replay from the same task and objective')
        inventory = checked(proof['inventory'])
        require(inventory['ref'] == proof['kaggle_ref'] and inventory['version_number'] == proof['kaggle_version']
                and inventory['backup_complete'] is True and inventory['listing_stale'] is False,
                'The review does not bind a completely preserved exact version')
        packets[task] = receipt, proof

    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for task, (receipt, proof) in packets.items():
        state = history['tasks'][task]
        _, images, observations = TASKS[task]
        counts = dict(new_R1=0, reused_R1=0, nominal_R1_failures=0, verified_R3=0, verified_R10=0)
        evaluations = output/task
        evaluations.mkdir()
        measured = {review.search.prior.digest(row['parameters']): row for row in state['measurements']}
        nominal = state.setdefault('nominal_observations', [])
        hosted = dict(review=receipt, ref=proof['kaggle_ref'], version=proof['kaggle_version'],
                      paired_results=[], pending_snapshot=proof['pending'],
                      pending_repeats_verified=proof['independently_verified_pending_repeats'])
        previous = state.setdefault('hosted_snapshot_feedback', [])
        require(not any(row['ref'] == hosted['ref'] and row['version'] == hosted['version'] for row in previous),
                'An exact notebook version already entered this history')
        seen = set()
        for record in proof['measured_reports']:
            parameters = circuit(record['parameters']).to_dict()
            key = review.search.prior.digest(parameters)
            repeats = tuple(record['repeat_ids'])
            require(record['task'] == task and repeats in (review.R1, review.R3, review.R10)
                    and (key, repeats) not in seen, 'Duplicate or incompatible native trial in the notebook review')
            seen.add((key, repeats))
            eligible = record['actual_native_objective'] is True
            if eligible:
                require(record['native_controls_eligible'] is True and record['registration_sha256'] == objective['sha256']
                        and record['status'] == 'scored' and record['complete_coverage'] is True
                        and record['repeats'] == len(repeats) and record['native_paths'] == images * len(repeats)
                        and record['original_observations'] == observations and record['observer_refits'] == 0
                        and record['RT_scored'] is False and math.isfinite(record['J']),
                        'Notebook result does not cover the registered frozen objective')
                measured_outputs(record)
            else:
                require(record['native_controls_eligible'] is False and record['J'] is None
                        and record['status'] == 'native_control_ineligible',
                        'An unscored notebook trial must be a verified failure of the native controls')
            if repeats != review.R1:
                require((key, review.R1) in seen, 'A paired result has no earlier R1 observation')
                hosted['paired_results'].append(dict(parameters=parameters, repeat_ids=list(repeats),
                                                     native_controls_eligible=eligible))
                counts[f'verified_R{len(repeats)}'] += 1
                continue
            add_nominal(nominal, parameters, eligible, receipt, evidence_kind='independently_replayed_saved_notebook')
            if not eligible:
                require(key not in measured, 'A failed native control conflicts with an existing R1 cost')
                counts['nominal_R1_failures'] += 1
                continue
            if key in measured:
                existing = checked(measured[key]['score'])
                require(review.compare_values(measured_outputs(existing).tolist(), measured_outputs(record).tolist()),
                        'An independent R1 score conflicts with the existing physical measurement')
                counts['reused_R1'] += 1
                continue
            score = save(evaluations/f'{key}.json', dict(record, registration=objective,
                         candidate_setting={'circuit': parameters}, independent_hosted_review=receipt))
            row = dict(parameters=parameters, repeat_ids=[0], score=score)
            state['measurements'].append(row)
            measured[key] = row
            counts['new_R1'] += 1

        if pending := proof['pending']:
            circuit(pending['parameters'])
            require(tuple(pending['repeat_ids']) in (review.R1, review.R3, review.R10),
                    'A pending snapshot has an unknown repeat tier')
        previous.append(hosted)
        results[task] = counts
    require(bind(history_path) == source, 'The source optimizer history changed during merge')
    result = save(output/'history.json', history)
    return save(output/'merge.json', dict(schema='continuous_wang_hosted_feedback_merge_v1',
                source_history=source, updated_history=result, handoff=handoff, tasks=results,
                new_remote_submissions=0))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--handoff', type=Path, required=True)
    parser.add_argument('--review', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(merge(args.history, args.handoff, args.review, args.output))


if __name__ == '__main__':
    main()
