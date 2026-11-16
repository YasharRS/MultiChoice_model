"""Replay the geometry of a saved Wang search's independently verified native controls."""

from argparse import ArgumentParser
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from tools import review_continuous_wang_hosted as review
from tools.continuous_wang_acquisition import measured_outputs
from tools.final_wang_kaggle_gpu import digest
from tools.propose_final_wang_fit import INITIAL, bind, checked, coordinates, measurement_circuit, read, require, save
from tools.windows_artifact_inventory import WindowsArtifactInventory


def audit(history_path, proof_path, output):
    history_ref, proof_ref = bind(history_path), bind(proof_path)
    history, proof = checked(history_ref), checked(proof_ref)
    objective = history['objective_registration']
    task = proof['task']
    require(proof['schema'] == review.SCHEMA and proof['local_objective_registration'] == objective
            and proof['whole_version_preserved'] is True, 'Expected a verified, preserved native notebook version')
    state = history['tasks'][task]
    require(any(row['review'] == proof_ref for row in state['hosted_snapshot_feedback']),
            'The independent review must already be part of this local history')

    def point(parameters):
        return coordinates(parameters, state['incumbent_parameters'], INITIAL)

    capsule = proof['input_capsule']
    require(bind(capsule['path']) == capsule, 'The frozen native input changed')
    with ZipFile(capsule['path']) as bundle:
        study = json.loads(bundle.read('hosted_study.json'))
    require(study['task'] == task and study['registration_sha256'] == objective['sha256'],
            'The capsule uses a different objective')
    known = [(x, row['passed']) for row in study['search']['nominal_observations']
             if (x := point(row['parameters'])) is not None]
    initial_size = len(known)

    inventory_ref = proof['inventory']
    descriptor = checked(inventory_ref)
    path = Path(inventory_ref['path'])
    ref = proof['kaggle_ref']
    inventory = WindowsArtifactInventory(path, dict(job=descriptor['job'], account=ref.split('/')[0], kernel_slug=ref),
                                        dict(version_number=proof['kaggle_version']), path.parent.parent)
    trials = []
    for record in (row for row in proof['measured_reports'] if row['repeat_ids'] == [0]):
        physical = record['parameters']
        x = point(physical)
        require(x is not None, 'R1 trial is outside the original four-parameter search')
        identity = digest(physical)
        seal = read(inventory.verified[f'wang_fit/native/trials/{identity}/repeat-00/complete.json'])
        background, preferred = seal['controls']
        crossings, responsiveness = background['background_crossings'], preferred['preferred']['eligible']
        passed = crossings <= 1 and responsiveness
        require(type(responsiveness) is bool and seal['identity'] == identity and seal['repeat'] == 0
                and seal['eligible'] is passed and record['native_controls_eligible'] is passed,
                'The saved controls disagree with the independent repeat review')
        previous, outcomes = zip(*known, strict=True)
        distances = np.linalg.norm(np.asarray(previous) - x, axis=1)
        held = np.asarray(outcomes, dtype=bool)
        require(held.any() and (~held).any(), 'Prior evidence must contain both control outcomes')
        distance_pass, distance_fail = float(distances[held].min()), float(distances[~held].min())
        trials.append(dict(wave=len(trials)+1, parameters=physical, passed=passed,
                       background_crossings=crossings, preferred_passed=responsiveness,
                       prior_nearest_pass=distance_pass, prior_nearest_failure=distance_fail,
                       inside_prior_pass_support=distance_pass < distance_fail))
        known.append((x, passed))

    anchors = []
    pass_parameters = [row['parameters'] for row in state['nominal_observations'] if row['passed']]
    for receipt in state.get('paired_R3_reviews', []):
        pair = checked(receipt)
        score = pair['pooled_score']
        physical = measurement_circuit(score)
        require(pair['status'] == 'R3_reviewed_paired_full_corpus' and score['registration'] == objective
                and score['task'] == task and score['repeats'] == 3, 'Incompatible paired control evidence')
        bank = checked(pair['bank'])
        if bank['native_controls_eligible'] is True and physical in pass_parameters and point(physical) is not None:
            anchors.append(dict(parameters=physical, paired_review=receipt, real_repeats=3, J=score['J'],
                                matched_reference_J=score['arms']['reference']['objective']['J'],
                                max_endpoint_margin_excess=max(0., float(measured_outputs(score)[1:5].max()))))
    require(anchors, 'No separately verified passing anchor with three real repeats')
    anchor = min(anchors, key=lambda item: (item['max_endpoint_margin_excess'], item['J']))
    require(bind(proof_ref['path']) == proof_ref and bind(inventory_ref['path']) == inventory_ref,
            'Saved-version evidence changed during the audit')
    return save(output, dict(schema='continuous_wang_native_control_geometry_v1', source=bind(__file__),
                task=task, objective=objective, history=history_ref, exact_version_review=proof_ref,
                initial_in_slice_control_results=initial_size, selected_anchor=anchor, trials=trials,
                prequential_pass_support=dict(passes_kept=sum(r['passed'] and r['inside_prior_pass_support'] for r in trials),
                    passes_excluded=sum(r['passed'] and not r['inside_prior_pass_support'] for r in trials),
                    failures_kept=sum(not r['passed'] and r['inside_prior_pass_support'] for r in trials),
                    failures_excluded=sum(not r['passed'] and not r['inside_prior_pass_support'] for r in trials)),
                inference='Observed adaptive trajectory only. Proximity does not establish feasibility elsewhere.',
                new_remote_submissions=0))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('history', 'review', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    print(audit(args.history, args.review, args.output))


if __name__ == '__main__':
    main()
