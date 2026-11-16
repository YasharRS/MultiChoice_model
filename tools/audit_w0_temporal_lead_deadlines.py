"""Compare exact W0 sensory-prefix lead certificates with native commitment clocks."""

from argparse import ArgumentParser
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal38_k4_temporal_rival_reach as targets
from tools import audit_w0_positive_temporal_mixing as mixing
from tools import goal39_k4_archive as archive
from tools.propose_final_wang_fit import save


def prefixes(rates, rival):
    """Bracket the first prefix admitting a strict rival lead, in complete bins."""
    @lru_cache(None)
    def status(length):
        return mixing.solve(rates[:length], rival)[4]

    def first(test):
        lower, upper = 0, len(rates)
        while upper - lower > 1:
            middle = (lower + upper) // 2
            if test(status(middle)):
                upper = middle
            else:
                lower = middle
        return upper

    archive.require(status(len(rates)) == mixing.POSSIBLE, 'A full-display positive witness is required')
    possible = first(lambda label: label != mixing.IMPOSSIBLE)
    witnessed = first(lambda label: label == mixing.POSSIBLE)
    archive.require(possible <= witnessed, 'Inconsistent prefix certificate')
    return possible, witnessed


def category(commit, dwell_ticks, possible_start, witnessed_end):
    if not len(commit):
        return 'no_unique_commit'
    if witnessed_end <= commit.min() - dwell_ticks:
        return 'witness_available_by_dwell_start_for_every_unique_commit'
    if possible_start > commit.max():
        return 'no_possible_lead_bin_started_by_any_unique_commit'
    return 'mixed_deadlines_or_bin_boundary'


def audit(report_path, output):
    source = archive.reference(report_path)
    report = archive.read(archive.bound(source))
    prior = archive.read(archive.bound(report['registration']))
    require = archive.require
    require(report['schema'] == prior['schema'] == mixing.SCHEMA and report['images'] == archive.TRAIN_IMAGES
            and report['native_paths'] == archive.TRAIN_IMAGES * archive.NATIVE_REPEATS
            and report['held_outcomes_opened'] is False, 'Use the independently verified W0 TRAIN certificate bank')
    output = Path(output).resolve()
    require(output.is_relative_to(archive.WORK.resolve()), 'Use the project work tree for this analysis')
    output.mkdir(parents=True, exist_ok=False)
    registration = save(output/'registration.json', dict(
        schema='W0_prefix_lead_deadline_audit_v1', prior_report=source, source=archive.reference(Path(__file__)),
        native_endpoints=prior['native_endpoints'], scope='original 560 W0 source_0 ownTRAIN images, native R10',
        window='500 to 10500 physical ticks, dt 0.1 ms; native L_s measured from tick 500',
        deadline='unique decision end and start of its last 50 ms causal dwell, not human time',
        available='earliest certified positive prefix uses bins fully received by deadline',
        unavailable='earliest not excluded prefix counts a bin as soon as its first tick arrives',
        per_image_oracle=True, new_native_runs=0))
    with np.load(archive.bound(report['certificates']), allow_pickle=False) as bank:
        ids, labels, levels, ticks, rates, certificates, counts = (bank[name] for name in (
            'image_index', 'true_class', 'noise', 'bin_ticks', 'archived_input_rates_hz',
            'input_certificate', 'native_choice_counts'))
    require(np.array_equal(ticks, np.rint(np.linspace(500, 10500, 31)).astype(int))
            and rates.shape == (archive.TRAIN_IMAGES, 30, 4), 'Unexpected stimulus timing geometry')
    id_position = {int(i): position for position, i in enumerate(ids)}
    commit = np.full((len(ids), archive.NATIVE_REPEATS), -1, dtype=int)
    seen = np.zeros_like(commit, dtype=bool)
    observed = np.zeros_like(counts)
    endpoints = archive.bound(prior['native_endpoints'], archive.ENDPOINTS_SHA256)
    with endpoints.open(encoding='utf-8-sig') as stream:
        for line in stream:
            row = json.loads(line)
            i = row['index']
            if i not in id_position:
                continue
            local, repeat = id_position[i], row['repeat']
            require(not seen[local, repeat] and row['label'] == labels[local]
                    and row['noise_level'] == levels[local] and row['readout_dwell_ms'] == 50.
                    and row['readout_gate_fraction'] == 0., 'Native timing identity differs')
            seen[local, repeat] = True
            choice = row['choice']
            code = choice if choice >= 0 else 4 + int(row['timeout'])
            observed[local, code] += 1
            if choice >= 0:
                clock_ticks = row['L_s'] * 10000 + 500
                tick = round(clock_ticks)
                require(abs(clock_ticks-tick) <= 1e-7 and 1000 <= tick < 30000,
                        'Unique neural choice has no matching physical commit tick')
                commit[local, repeat] = tick
            else:
                require(row['L_s'] is None, 'A tie or timeout has no unique commit clock')
    require(seen.all() and np.array_equal(observed, counts), 'The clock audit must cover every exact paired path')
    choice_counts = targets.aggregate_targets(prior['targets'], ids)
    cases = []
    with threadpool_limits(limits=1):
        for i, rival in zip(*np.nonzero((certificates == mixing.POSSIBLE) & (counts[:, :4] == 0)), strict=True):
            human = int(choice_counts[int(ids[i])][rival])
            if not human:
                continue
            possible, witnessed = prefixes(rates[i], rival)
            unique = commit[i][commit[i] >= 0]
            early_start, complete_by = ticks[possible-1], ticks[witnessed]
            cases.append(dict(label=int(labels[i]), noise=float(levels[i]), rival=int(rival), human=human,
                              unique_commits=len(unique), classification=category(unique, 500, early_start, complete_by)))
    prior_positive = report['overall']['by_input_certificate'][mixing.POSSIBLE]['human_wrong_choices_on_native_unseen_pairs']
    require(sum(row['human'] for row in cases) == prior_positive, 'The full-display positive cases did not reproduce')

    def summarize(rows):
        groups = {}
        for row in rows:
            group = groups.setdefault(row['classification'], dict(image_rival_pairs=0, human_choices=0))
            group['image_rival_pairs'] += 1
            group['human_choices'] += row['human']
        return groups

    by_condition = [dict(true_class=archive.CLASSES[label], rival=archive.CLASSES[rival], noise=noise,
                         groups=summarize([row for row in cases if (row['label'], row['rival'], row['noise']) ==
                                           (label, rival, noise)]))
                    for label, rival, noise in sorted({(row['label'], row['rival'], row['noise']) for row in cases})]
    return save(output/'report.json', dict(schema='W0_prefix_lead_deadline_audit_v1', registration=registration,
                human_wrong_choices=prior_positive, total_native_paths=len(ids)*archive.NATIVE_REPEATS,
                image_rival_pairs=len(cases), overall=summarize(cases), by_condition=by_condition,
                evaluates_sensory_upper_bound_not_observed_rival_lead=True, held_outcomes_opened=False,
                raw_human_rows_opened=False, new_native_runs=0))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(audit(args.prior_report, args.output))


if __name__ == '__main__':
    main()
