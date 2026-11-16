"""Attribute the new, independently reviewed t11 R3 choice changes on matched images."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from behavioral.research.pooled_observation import endpoint_valid
from tools import audit_final_wang_choice_transitions as pairs
from tools import score_final_wang_additive_dt as scorer
from tools.audit_continuous_wang_resume_lineage import inventory
from tools.control_final_wang_feedback import read_t11_certificate
from tools.propose_final_wang_fit import bind, checked, read, require, save
from tools.review_continuous_wang_hosted import SCHEMA as REVIEW_SCHEMA
from tools.review_final_wang_hosted import digest


TASK = '3class'
TIER = (0, 1, 2)
PAIR_KEYS = ('source_id', 'noise_level', 'label', 'native_seed', 'slot', 'split')


def new_measurements(previous, current):
    seen = {digest(row['parameters']) for row in previous['measured_reports'] if tuple(row['repeat_ids']) == TIER}
    accepted = [row for row in current['measured_reports'] if tuple(row['repeat_ids']) == TIER
                and row['actual_native_objective'] is True and row['native_controls_eligible'] is True
                and digest(row['parameters']) not in seen]
    require(accepted and len({digest(row['parameters']) for row in accepted}) == len(accepted),
            'Expected distinct, newly measured paired R3 circuits')
    return accepted


def read_candidate(store, identity, reference):
    rows, artifacts = {}, []
    for repeat in TIER:
        name = f'wang_fit/native/trials/{identity}/repeat-{repeat:02d}/complete.json'
        proof = read(store.verified[name])
        require(proof['identity'] == identity and proof['repeat'] == repeat and proof['eligible'] is True,
                'Expected exact, native-control-eligible R3 checkpoint')
        artifacts.append(dict(name=name, sha256=store.files[name]['sha256']))
        for row in proof['rows']:
            key = row['index'], repeat
            require(key in reference and key not in rows and row['repeat'] == repeat
                    and row['expected_slot'] == reference[key]['slot']
                    and all(row[field] == reference[key][field] for field in PAIR_KEYS),
                    'Unpaired image, label, noise or physical seed/slot')
            rows[key] = row
    require(rows.keys() == reference.keys(), 'Incomplete full-corpus paired R3')
    return rows, artifacts


def focal_rows(reference, candidate, human_choices, classes):
    cow, dog, horse = (classes.index(label) for label in ('cow', 'dog', 'horse'))
    focal = [(key, row) for key, row in reference.items() if row['label'] == cow and row['noise_level'] == .92]
    per_image, per_repeat = defaultdict(list), []
    k = len(classes)
    for repeat in TIER:
        matrix = np.zeros((k + 2, k + 2), dtype=int)
        alignment = []
        for key, row in focal:
            if key[1] != repeat:
                continue
            old, new = pairs.response(row, k), pairs.response(candidate[key], k)
            matrix[old, new] += 1
            probabilities = human_choices[key[0]]
            delta = float(probabilities[new] - probabilities[old])
            alignment.append(delta)
            per_image[key[0]].append(dict(repeat=repeat, reference=old, candidate=new, human_probability_delta=delta))
        net = matrix.sum(axis=0) - matrix.sum(axis=1)
        per_repeat.append(dict(repeat=repeat, paired_paths=int(matrix.sum()), transition_counts=matrix.tolist(),
                               dog_net=int(net[dog]), horse_net=int(net[horse]),
                               horse_to_dog=int(matrix[horse, dog]), dog_to_horse=int(matrix[dog, horse]),
                               mean_human_image_choice_probability_delta=float(np.mean(alignment))))
    require(per_image and all(len(rows) == len(TIER) for rows in per_image.values()), 'Incomplete focal image support')
    return dict(noise=.92, true_class='cow', output_order=[*classes, 'tie', 'timeout'],
                distinct_images=len(per_image), per_repeat=per_repeat,
                per_image=[dict(index=index, human_choice_probabilities=human_choices[index].tolist(), paired_choices=rows)
                           for index, rows in sorted(per_image.items())])


def run(finalizer_path, output):
    finalizer_ref = bind(finalizer_path)
    finalizer = checked(finalizer_ref)
    task = finalizer['tasks'][TASK]
    current, extension = checked(task['independent']), checked(task['continuation'])
    previous = checked(extension['parent_review'])
    require(task['status'] == 'independently_verified' and extension['child_review'] == task['independent']
            and extension['status'] == 'verified_append_only_optimizer_and_native_evidence'
            and all(report['schema'] == REVIEW_SCHEMA and report['task'] == TASK
                    and report['whole_version_preserved'] is True for report in (current, previous))
            and current['kaggle_ref'] == previous['kaggle_ref'] == extension['ref']
            and current['kaggle_version'] == extension['child_version']
            and previous['kaggle_version'] == extension['parent_version']
            and current['local_objective_registration'] == previous['local_objective_registration'],
            'Use an independently verified append-only save under the same objective')
    objective = current['local_objective_registration']
    registration, _, _, pooled = scorer.open_lock(Path(objective['path']))
    require(registration == objective, 'Frozen objective changed')
    native = scorer.fixed.old
    people = native.trials(pooled['trials'])
    spec, identities, target, _ = scorer.fixed.pooled_spec(pooled, TASK, people)
    certificate_ref = finalizer['inputs']['t11_reference']
    actual, certificate = read_t11_certificate(Path(certificate_ref['path']))
    require(actual == certificate_ref and certificate['repeats_per_image'] == 10, 'Missing exact t11 reference')
    reference = native.reference_rows(spec, identities, TASK, len(TIER), certificate['endpoints'])
    store = inventory(current['inventory'], TASK, current['kaggle_ref'], current['kaggle_version'])
    k = target.k
    counts = defaultdict(Counter)
    for row in people[TASK]:
        if endpoint_valid(row, 'choice'):
            counts[int(row['vision_sample_index'])][int(row['choice_vision'])] += 1
    human_choices = {i: np.asarray([counts[i][response] for response in range(k + 2)]) / sum(counts[i].values())
                     for i, ident in identities.items() if ident[1] == .92 and ident[2] == spec['classes'].index('cow')}
    require(all(np.isclose(p.sum(), 1.) for p in human_choices.values()), 'Human focal choice support changed')

    reports = []
    for score in new_measurements(previous, current):
        identity = digest(score['parameters'])
        rows, artifacts = read_candidate(store, identity, reference)
        summary = pairs.summarize(pairs.transitions(reference, rows, k), score, k, spec['classes'])
        del summary['transitions_by_repeat']
        parts = {metric: score['arms']['candidate']['objective'][metric] - score['arms']['reference']['objective'][metric]
                 for metric in ('choice', 'DT', 'confidence')}
        np.testing.assert_allclose(sum(parts.values()) / 3., score['J'] - score['reference_J'], rtol=0, atol=pairs.TOL)
        reports.append(dict(identity=identity, parameters=score['parameters'], J=score['J'], reference_J=score['reference_J'],
                            per_repeat_J_delta=score['per_repeat_J_delta'], normalized_objective_change=parts,
                            native_repeats=artifacts, summary=summary,
                            focal=focal_rows(reference, rows, human_choices, spec['classes'])))
    return save(output, dict(schema='t11_saved_r3_paired_choice_audit_v1', source=bind(__file__),
        finalizer=finalizer_ref, lineage=task['continuation'], native_inventory=current['inventory'], objective=objective,
        image_aligned_human_choices='Descriptive probabilities from valid responses in the original same cohort',
        reference=certificate['endpoints'], human_trials=pooled['trials'], reports=reports,
        additional_simulations=0, new_fits=0, scientific_acceptance_reevaluated=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--finalizer', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(run(args.finalizer, args.output))


if __name__ == '__main__':
    main()
