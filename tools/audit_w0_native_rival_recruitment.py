"""Verify W0 rival-pool recruitment before its exact archived commitments."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal38_k4_temporal_rival_reach as target
from tools import audit_goal41_k4_focal_native_rivals as native
from tools import audit_w0_positive_temporal_mixing as mixing
from tools import audit_w0_temporal_lead_deadlines as deadline
from tools import goal39_k4_archive as archive
from tools.kaggle_parallel_vision import state_lock
from tools.propose_final_wang_fit import save


SCHEMA = 'W0_early_positive_native_rival_recruitment_v1'
EARLY = 'witness_available_by_dwell_start_for_every_unique_commit'
CATEGORIES = ('no_threshold_crossing', 'transient_above_threshold', 'sustained_nonwinner', 'no_unique_commit')
FLAGS = ('native_ever_unique_lead', 'native_ever_unique_lead_above_threshold',
         'natural_input_ever_unique_lead', 'natural_input_unique_lead_50ms')


def classify(rolling, rival):
    competitors = np.arange(rolling.shape[0]) != rival
    above = rolling[rival] > native.LIMIT
    lead = rolling[rival] > rolling[competitors].max(axis=0)
    sustained = native.first_complete(above) is not None
    archive.require(native.first_complete(above & lead) is None,
                    'A sustained unique rival leader would have won under the exact locked readout')
    return (2 if sustained else 1 if above.any() else 0, bool(lead.any()), bool((above & lead).any()))


def natural_input_lead(rates, ticks, rival, commit):
    competitor = np.arange(rates.shape[1]) != rival
    wins = rates[:, rival] > rates[:, competitor].max(axis=1)
    active = np.clip(commit - ticks[:-1], 0, np.diff(ticks))
    elapsed = best = 0
    for wins_bin, length in zip(wins, active, strict=True):
        elapsed = elapsed + int(length) if wins_bin else 0
        best = max(best, elapsed)
    return best > 0, best >= native.WINDOW


def load_inputs(deadline_path):
    reference = archive.reference(deadline_path)
    prior = archive.read(archive.bound(reference))
    lock = archive.read(archive.bound(prior['registration']))
    all_bins = archive.read(archive.bound(lock['prior_report']))
    all_bins_lock = archive.read(archive.bound(all_bins['registration']))
    archive.require(prior['schema'] == lock['schema'] == 'W0_prefix_lead_deadline_audit_v1'
                    and all_bins['schema'] == all_bins_lock['schema'] == mixing.SCHEMA
                    and prior['overall'][EARLY] == dict(image_rival_pairs=335, human_choices=757)
                    and prior['raw_human_rows_opened'] is False and prior['held_outcomes_opened'] is False
                    and all_bins_lock['native_endpoints'] == lock['native_endpoints'],
                    'Require the same independently audited W0 early-positive scope')
    return reference, prior, lock, all_bins, all_bins_lock


def reproduce_cohort(prior, counts, ids, labels, levels, rates, ticks, certificates, observed, clocks):
    originals = Counter()
    cohort = defaultdict(dict)
    for i, rival in zip(*np.nonzero((certificates == mixing.POSSIBLE) & (observed[:, :4] == 0)), strict=True):
        image = int(ids[i])
        weight = int(counts[image][rival])
        if not weight:
            continue
        possible, witnessed = deadline.prefixes(rates[i], rival)
        commits = clocks[i][clocks[i] >= 0]
        if deadline.category(commits, native.WINDOW, ticks[possible-1], ticks[witnessed]) != EARLY:
            continue
        label, noise = archive.CLASSES[labels[i]], float(levels[i])
        group = (label, archive.CLASSES[rival], noise)
        originals[group, 'pairs'] += 1
        originals[group, 'human'] += weight
        cohort[image][int(rival)] = weight
    expected = Counter()
    for row in prior['by_condition']:
        if EARLY in row['groups']:
            group = row['true_class'], row['rival'], row['noise']
            expected[group, 'pairs'] = row['groups'][EARLY]['image_rival_pairs']
            expected[group, 'human'] = row['groups'][EARLY]['human_choices']
    archive.require(originals == expected and sum(map(len, cohort.values())) == 335
                    and sum(sum(value.values()) for value in cohort.values()) == 757,
                    'Exact archived early-positive pair membership did not reproduce')
    return cohort


def clock_rows(endpoint, ids, labels, levels, phenotypes):
    pos = {int(image): i for i, image in enumerate(ids)}
    clocks = np.full((len(ids), archive.NATIVE_REPEATS), -1, dtype=int)
    observed = np.zeros_like(phenotypes)
    seen = set()
    for line in archive.bound(endpoint, archive.ENDPOINTS_SHA256).open(encoding='utf-8-sig'):
        row = json.loads(line)
        if row['index'] not in pos:
            continue
        i, repeat = pos[row['index']], row['repeat']
        archive.require((i, repeat) not in seen and 0 <= repeat < archive.NATIVE_REPEATS
                        and row['label'] == labels[i] and row['noise_level'] == levels[i],
                        'Wrong W0 image or repeated path')
        native.case_locked_readout.require_row_policy(row, native.POLICY)
        seen.add((i, repeat))
        choice = row['choice']
        observed[i, choice if choice >= 0 else 4 + int(row['timeout'])] += 1
        if choice < 0:
            archive.require(row['L_s'] is None, 'Unanswered paths have no unique commitment')
            continue
        tick = native.ONSET + round(row['L_s'] * 10000)
        archive.require(abs(row['L_s'] * 10000 + native.ONSET - tick) < 1e-7
                        and native.ONSET + native.WINDOW <= tick < native.STEPS, 'Off-grid neural commitment')
        clocks[i, repeat] = tick
    archive.require(len(seen) == clocks.size and np.array_equal(observed, phenotypes),
                    'Full exact W0 clock bank has changed')
    return pos, clocks


def replay(ref, number, batch, endpoints, rates, ticks, position, clocks, cohort):
    pointers = [native.artifact(batch, number, name) for name in ('batch.json', 'activity.npz', 'selected_readout.npz')]
    metadata, activity, selected = (item[0] for item in pointers)
    info = archive.read(metadata)
    archive.require(all(info[key] == value for key, value in batch['plan'].items())
                    and info['native_seed'] == archive.SEED and info['decision_readout_policy'] == native.POLICY
                    and info['model_sha256'] == archive.MAPPING_SHA256 and info['input_window_ms'] == [50., 1050.]
                    and info['bin_boundaries_ms'] == (ticks * native.DT).tolist(),
                    'Invalid exact W0 metadata, readout or physical clock')
    slots = list(batch['slots'])
    with np.load(activity, allow_pickle=False) as raw:
        counts, clock, input_hz = raw['pool_counts'][slots], raw['time_ms'], raw['input_evidence'][slots] * raw['gain_hz']
    archive.require(counts.shape == (len(slots), 4, native.STEPS) and counts.dtype.kind in 'iu'
                    and counts.min() >= 0 and counts.max() <= native.LIMIT
                    and clock.shape == (native.STEPS,)
                    and np.allclose(clock, np.arange(native.STEPS) * native.DT, atol=1e-8, rtol=0.),
                    'Wrong W0 activity dimensions or integration clock')
    idx = [position[batch['slots'][slot]['index']] for slot in slots]
    np.testing.assert_array_equal(input_hz, rates[idx])
    rolling = np.cumsum(counts, axis=-1, dtype=np.int64)
    rolling[..., native.WINDOW:] -= rolling[..., :-native.WINDOW].copy()
    ordered = native.case_locked_readout.apply_policy(rolling / 12., clock, native.POLICY, window_ms=1000.)
    with np.load(selected, allow_pickle=False) as official:
        archive.require(set(official.files) == set(ordered), 'Archived locked readout fields differ')
        for name, values in ordered.items():
            np.testing.assert_allclose(values, official[name][slots], rtol=1e-10, atol=1e-8, equal_nan=True)
    paths = []
    for i, slot in enumerate(slots):
        entry = batch['slots'][slot]
        image, repeat = entry['index'], entry['repeat']
        row = endpoints[image, repeat]
        choice = row['choice']
        commit = clocks[position[image], repeat]
        archive.require(all(row[name] == ordered[name][i] for name in ('choice', 'tie', 'timeout')),
                        'Recovered native decision disagrees with its original endpoint')
        if choice >= 0:
            np.testing.assert_allclose(
                [row['L_s'], row['gap_hz'], commit * native.DT, (commit-native.WINDOW) * native.DT],
                [ordered['neural_latency_ms'][i] / 1000., ordered['confidence_rate_gap_hz'][i],
                 ordered['crossing_time_ms'][i], ordered['dwell_start_ms'][i]], rtol=0., atol=1e-8)
        else:
            archive.require(commit == -1 and np.isnan(ordered['crossing_time_ms'][i]),
                            'An unanswered path cannot have a cutoff')
        for rival in cohort[image]:
            archive.require(choice != rival, 'Early-positive subset requires this rival absent from recorded R10 choices')
            if commit < 0:
                paths.append((image, rival, repeat, commit, 3, -1, -1, -1, -1))
            else:
                flags = classify(rolling[i, :, native.ONSET:commit+1], rival)
                senses = natural_input_lead(input_hz[i], ticks, rival, commit)
                paths.append((image, rival, repeat, commit, *flags, *senses))
    return paths, dict(ref=ref, batch=number, files=[item[1] for item in pointers])


def summarize(paths, cohort):
    path_counts = Counter(CATEGORIES[row[4]] for row in paths)
    flags = {name: int(sum(row[5+i] == 1 for row in paths)) for i, name in enumerate(FLAGS)}
    groups = defaultdict(list)
    for row in paths:
        groups[row[0], row[1]].append(row)
    output = Counter()
    human_flags = Counter()
    pair_flags = Counter()
    for (image, rival), values in groups.items():
        usable = [row for row in values if row[4] < 3]
        category = CATEGORIES[max(row[4] for row in usable)] if usable else CATEGORIES[3]
        output[category, 'image_rival_pairs'] += 1
        output[category, 'human_wrong_choices'] += cohort[image][rival]
        for i, name in enumerate(FLAGS):
            if any(row[5+i] == 1 for row in usable):
                pair_flags[name] += 1
                human_flags[name] += cohort[image][rival]
    return dict(
        image_rival_pairs=len(groups), pair_repeat_paths=len(paths),
        distinct_image_repeat_paths=len({(r[0], r[2]) for r in paths}),
        by_path={name:path_counts[name] for name in CATEGORIES},
        by_best_recruitment_per_pair={name: {unit:output[name, unit] for unit in
                    ('image_rival_pairs', 'human_wrong_choices')} for name in CATEGORIES},
        flags_per_path=flags, flags_on_any_path_by_pair=dict(pair_flags),
        human_wrong_choices_on_pairs_with_any_flag=dict(human_flags))


def audit(deadline_path, output):
    started = monotonic()
    prior_ref, prior, lock, full, upstream = load_inputs(deadline_path)
    output = Path(output).resolve()
    archive.require(output.is_relative_to(archive.WORK.resolve()) and not output.exists(),
                    'Use a fresh audit output under the existing work directory')
    with state_lock(output):
        output.mkdir(parents=True, exist_ok=False)
        registration = save(output/'registration.json', dict(
            schema=SCHEMA, status='locked_before_original_ownTRAIN_aggregate_open',
            prior_deadline=prior_ref, prior_deadline_registration=prior['registration'],
            full_bin_report=lock['prior_report'], certificates=full['certificates'],
            source=archive.reference(Path(__file__)), method_dependencies=[archive.reference(Path(m.__file__))
                for m in (archive, deadline, mixing, native, target)],
            native_endpoints=upstream['native_endpoints'], ownTRAIN_aggregate=upstream['targets'],
            minimum_rate_hz_strict=20., causal_window_ms=50., pool_size=240, dwell_ms=50.,
            observed_commit='unique original crossing at end of dwell, inclusive for native traces',
            group=prior['overall'][EARLY], raw_human_rows_opened=False, held_outcomes_opened=False,
            cpu_fitting=False, new_native_runs=0, remote_submissions=0))
        with np.load(archive.bound(full['certificates']), allow_pickle=False) as bank:
            ids, labels, levels, ticks, rates, certificate, observed = (bank[key] for key in
                ('image_index', 'true_class', 'noise', 'bin_ticks', 'archived_input_rates_hz',
                 'input_certificate', 'native_choice_counts'))
        archive.require(len(ids) == archive.TRAIN_IMAGES and len(set(ids)) == len(ids)
                        and np.array_equal(ticks, np.rint(np.linspace(500, 10500, 31)).astype(int)),
                        'The exact ownTRAIN original display is required')
        position, clocks = clock_rows(upstream['native_endpoints'], ids, labels, levels, observed)
        counts = target.aggregate_targets(upstream['targets'], ids)
        with threadpool_limits(limits=1):
            cohort = reproduce_cohort(prior, counts, ids, labels, levels, rates, ticks, certificate, observed, clocks)
        earlier = archive.read(archive.bound(archive.reference(native.EARLIER), native.EARLIER_SHA))
        refs = {key: earlier['inputs'][key] for key in ('protocol', 'jobs', 'deployment', 'endpoint', 'bank')}
        archive.require(refs['endpoint'] == upstream['native_endpoints']
                        and refs['jobs'] == upstream['jobs'] and refs['protocol'] == upstream['protocol'],
                        'The native activity archive is a different set of original W0 runs')
        inspection = archive.read(archive.bound(upstream['source_inspection']))
        samples = inspection['features']['samples']
        selected = {image:samples[image] for image in cohort}
        batches, inventories, expected = native.archived_batches(refs, selected)
        endpoints = native.archived_endpoints(refs['endpoint'], expected, selected)
        paths, proofs = [], []
        with threadpool_limits(limits=1):
            for (ref, number), batch in sorted(batches.items()):
                rows, proof = replay(ref, number, batch, endpoints, rates, ticks, position, clocks, cohort)
                paths.extend(rows)
                proofs.append(proof)
        archive.require({tuple(row[:3]) for row in paths} == {
                (image, rival, repeat) for image, group in cohort.items() for rival in group
                for repeat in range(archive.NATIVE_REPEATS)} and len(paths) == 3350,
                'Every eligible rival must be audited on its ten exact original paths')
        detail = output/'native_recruitment_paths.npz'
        names = ['image_index', 'rival', 'repeat', 'commit_tick', 'recruitment_category', *FLAGS]
        np.savez_compressed(detail, **dict(zip(names, np.asarray(paths, dtype=np.int32).T, strict=True)))
        activity = save(output/'activity_proofs.json', dict(inventories=inventories, verified_batches=proofs))
        by_condition = defaultdict(list)
        for row in paths:
            i = position[row[0]]
            by_condition[archive.CLASSES[labels[i]], float(levels[i]), archive.CLASSES[row[1]]].append(row)
        return save(output/'report.json', dict(
            schema=SCHEMA, status='verified_original_W0_rival_recruitment', registration=registration,
            paths=archive.reference(detail), activity_proofs=activity, original_ownTRAIN_scope_images=len(ids),
            original_ownTRAIN_scope_paths=int(clocks.size), analyzed_distinct_images=len(cohort), verified_batches=len(batches),
            categories=list(CATEGORIES), overall=summarize(paths, cohort),
            by_class_noise_rival=[dict(true_class=label, noise=noise, rival=rival, **summarize(rows, cohort))
                                 for (label, noise, rival), rows in sorted(by_condition.items())],
            interpretation=('A per-image positive temporal linear witness is an optimistic opportunity. '
                            'Natural input means the actual original, unweighted Poisson rate ranking, '
                            'measured for up to the original commit. Neural threshold and sustained readout '
                            'support are descriptive properties of these archived W0 trajectories. '
                            'Missing choice in ten repetitions does not identify a structural zero.'),
            raw_human_rows_opened=False, held_outcomes_opened=False, human_per_image_targets_written=False,
            new_native_runs=0, model_fits=0, remote_submissions=0, wall_seconds=monotonic()-started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(audit(args.deadline_report, args.output))


if __name__ == '__main__':
    main()
