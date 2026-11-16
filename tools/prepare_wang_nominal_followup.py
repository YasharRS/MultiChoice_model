"""Prepare one local BoTorch probe around a three-repeat native-control pass."""

from argparse import ArgumentParser
from pathlib import Path

from tools import continuous_wang_acquisition as optimizer
from tools import review_continuous_wang_hosted as hosted
from tools.propose_final_wang_fit import INITIAL, bind, checked, coordinates, measurement_circuit, require, save


def anchor_candidates(state, objective, task):
    known = [row['parameters'] for row in state['nominal_observations'] if row['passed'] is True]
    choices = {}

    def admit(score, physical, receipt, deltas):
        if physical not in known or coordinates(physical, state['incumbent_parameters'], INITIAL) is None:
            return
        require(score['task'] == task and score['repeats'] == 3 and score['complete_coverage'] is True
                and score['actual_native_objective'] is True and len(deltas) == 3,
                'A search anchor needs three independently measured native repeats')
        record = dict(parameters=physical, verified_R3=receipt,
                    J=score['J'], matched_reference_J=score['arms']['reference']['objective']['J'],
                    per_repeat_J_delta=deltas, paired_wins=sum(value < 0 for value in deltas),
                    worst_human_margin_violation=max(0., float(optimizer.measured_outputs(score)[1:5].max())),
                    failed_choice_guards=[key for key, passed in score['matched_reference_choice_guards'].items() if not passed],
                    human_margins=score['endpoints_within_pooled_human_margins'])
        key = hosted.search.prior.digest(physical)
        if key in choices:
            require(hosted.compare_values({k: v for k,v in record.items() if k != 'verified_R3'},
                                          {k: v for k,v in choices[key].items() if k != 'verified_R3'}),
                    'Conflicting paired evidence for this physical anchor')
        else:
            choices[key] = record

    for receipt in state.get('paired_R3_reviews', []):
        pair = checked(receipt)
        score = pair['pooled_score']
        require(pair['status'] == 'R3_reviewed_paired_full_corpus' and score['registration'] == objective,
                'Archived anchor uses another behavioral objective')
        bank = checked(pair['bank'])
        if bank['native_controls_eligible'] is True:
            admit(score, measurement_circuit(score), receipt,
                  [row['paired_J_delta'] for row in pair['per_repeat_comparisons']])

    for version in state.get('hosted_snapshot_feedback', []):
        receipt = version['review']
        proof = checked(receipt)
        require(proof['schema'] == hosted.SCHEMA and proof['task'] == task
                and proof['local_objective_registration'] == objective
                and proof['whole_version_preserved'] is True, 'Hosted anchor uses unverified evidence')
        for row in proof['measured_reports']:
            if row['repeat_ids'] == [0, 1, 2] and row['native_controls_eligible'] is True:
                admit(row, row['parameters'], receipt, row['per_repeat_J_delta'])
    return sorted(choices.values(), key=lambda row: (row['worst_human_margin_violation'], row['J']))


def prepare(merge_path, output, *, task, account, iteration, width):
    receipt = bind(merge_path)
    evidence = checked(receipt)
    require(evidence['schema'] == 'continuous_wang_hosted_feedback_merge_v1', 'Use verified notebook feedback')
    history = checked(evidence['updated_history'])
    state = history['tasks'][task]
    require(not state.get('approved_expansion'), 'This nominal follow-up is registered for the original four parameters')
    anchors = anchor_candidates(state, history['objective_registration'], task)
    require(anchors, 'No usable repeated native-control pass in the original four-parameter slice')
    output.mkdir(parents=True, exist_ok=False)
    plan = save(output/'anchor.json', dict(schema='continuous_wang_nominal_anchor_v1', task=task,
                verified_feedback=receipt, ranking='minimax positive human-margin violation, then paired cost',
                selected=anchors[0], alternatives=anchors[1:], thought_scope='prospective local control probe'))
    proposal = optimizer.propose(evidence['updated_history']['path'], task, [account], output/'proposal.json',
                               iteration=iteration, trust_half_width=width, nominal_anchor=anchors[0]['parameters'])
    return save(output/'preparation.json', dict(schema='continuous_wang_local_feasibility_followup_v1',
                task=task, source=bind(__file__), anchor=plan, proposal=proposal, optimizer_history=evidence['updated_history'],
                scientifically_measured=False, remote_submissions=0))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--feedback', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', choices=('3class','4class'), required=True)
    parser.add_argument('--account', required=True)
    parser.add_argument('--iteration', type=int, required=True)
    parser.add_argument('--width', type=float, required=True)
    args = parser.parse_args()
    print(prepare(args.feedback, args.output, task=args.task, account=args.account,
                  iteration=args.iteration, width=args.width))


if __name__ == '__main__':
    main()
