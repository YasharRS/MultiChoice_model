"""Compare exact paired W0 repeat-zero rival recruitment with archived intrinsic settings."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path, PurePosixPath
from time import monotonic
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.research.case_parallel_gpu import validate_counts
from behavioral.research.final_wang_native import incumbent
from tools import audit_goal41_k4_focal_native_rivals as native
from tools import audit_w0_native_rival_recruitment as prior
from tools import goal39_k4_archive as archive
from tools.final_wang_kaggle_gpu import coverage, digest, endpoint
from tools.kaggle_parallel_vision import state_lock
from tools.propose_final_wang_fit import save
from tools.review_continuous_wang_hosted import SCHEMA as REVIEW_SCHEMA
from tools.windows_artifact_inventory import WindowsArtifactInventory


SCHEMA = 'W0_archived_intrinsic_recruitment_comparison_v1'
PRIOR_SHA = '29dc74bd839053a5c9ab20c87998f6d7fc01a33a6a2846887ab28b4f17ac2679'
WINDOWS = ('each_own_unique_commit', 'common_reference_commit', 'common_first_unique_commit')
METRICS = ('peak_hz', 'mean_hz', 'end_hz', 'ever_above_20hz', 'sustained_above_20hz_50ms')
INTRINSIC = {'w_plus', 'inhibition_scale', 'nmda_conductance_scale', 'tau_nmda_ms'}
DERIVED = {'w_minus', 'effective_w_plus', 'effective_w_minus'}


def recruitment(rolling, end_tick):
    if end_tick < 0:
        return (np.nan,) * len(METRICS)
    archive.require(native.ONSET <= end_tick < native.STEPS, 'Invalid native cutoff')
    values = rolling[native.ONSET:end_tick + 1]
    above = values > native.LIMIT
    return (values.max()/12., values.mean()/12., values[-1]/12., bool(above.any()),
            native.first_complete(above) is not None)


def matched_windows(reference, candidate):
    both = reference >= 0 and candidate >= 0
    first = min(reference, candidate) if both else -1
    return ((reference, candidate), (reference, reference), (first, first))


def same_slot_group(original, hosted):
    fields = ('index', *archive.SOURCE_FIELDS, 'split', 'repeat', 'expected_slot')
    return len(original) == len(hosted) == 20 and all(
        a['expected_slot'] == b['expected_slot'] == slot
        and all(a[key] == b[key] for key in fields)
        for slot, (a, b) in enumerate(zip(original, hosted, strict=True)))


def trace(counts, clock):
    validate_counts(dict(pool_counts=counts, time_ms=clock), 4)
    rolling = np.cumsum(counts, axis=-1, dtype=np.int64)
    rolling[..., native.WINDOW:] -= rolling[..., :-native.WINDOW].copy()
    selected = native.case_locked_readout.apply_policy(rolling/12., clock, native.POLICY, window_ms=1000.)
    return rolling, selected


def commit_tick(selected, slot):
    if selected['choice'][slot] < 0:
        return -1
    crossing = selected['crossing_time_ms'][slot]
    tick = round(crossing/native.DT)
    archive.require(native.ONSET + native.WINDOW <= tick < native.STEPS
                    and abs(crossing - tick*native.DT) < 1e-8
                    and abs(selected['dwell_start_ms'][slot] - (tick-native.WINDOW)*native.DT) < 1e-8,
                    'Recovered clock does not match the end of the fixed dwell period')
    return tick


def exact_choices(selected, official):
    for name, values in selected.items():
        np.testing.assert_allclose(values, official[name], rtol=1e-10, atol=1e-8, equal_nan=True)


def compare_metrics(values):
    summary = {}
    for name, outcomes in zip(WINDOWS, values, strict=True):
        paired = outcomes[np.isfinite(outcomes).all(axis=(1, 2))]
        result = dict(pair_count=len(paired), undefined_pair_count=len(outcomes)-len(paired))
        if len(paired):
            delta = paired[:, 1] - paired[:, 0]
            for col, metric in enumerate(METRICS):
                if col < 3:
                    result[metric] = dict(reference_mean=float(paired[:, 0, col].mean()),
                                          candidate_mean=float(paired[:, 1, col].mean()),
                                          mean_change=float(delta[:, col].mean()),
                                          median_change=float(np.median(delta[:, col])),
                                          increases=int((delta[:, col] > 0).sum()),
                                          decreases=int((delta[:, col] < 0).sum()))
                else:
                    result[metric] = dict(reference=int(paired[:, 0, col].sum()),
                                          candidate=int(paired[:, 1, col].sum()),
                                          gained=int((delta[:, col] > 0).sum()),
                                          lost=int((delta[:, col] < 0).sum()))
        summary[name] = result
    return summary


def inputs(prior_path, review_path):
    prior_ref = archive.reference(prior_path)
    recruitment_report = archive.read(archive.bound(prior_ref, PRIOR_SHA))
    prior_lock = archive.read(archive.bound(recruitment_report['registration']))
    archive.require(recruitment_report['schema'] == prior_lock['schema'] == prior.SCHEMA
                    and recruitment_report['status'] == 'verified_original_W0_rival_recruitment'
                    and prior_lock['group'] == dict(image_rival_pairs=335, human_choices=757),
                    'Require the original independently frozen 335-pair subset')
    with np.load(archive.bound(recruitment_report['paths']), allow_pickle=False) as paths:
        cohort = defaultdict(dict)
        for image, rival, tick in zip(paths['image_index'][paths['repeat'] == 0],
                                      paths['rival'][paths['repeat'] == 0],
                                      paths['commit_tick'][paths['repeat'] == 0], strict=True):
            archive.require(rival not in cohort[int(image)] and 0 <= rival < 4, 'Repeated pair')
            cohort[int(image)][int(rival)] = int(tick)
    archive.require(len(cohort) == 263 and sum(map(len, cohort.values())) == 335,
                    'The fixed pair/image membership changed')
    all_bins = archive.read(archive.bound(prior_lock['full_bin_report']))
    upstream = archive.read(archive.bound(all_bins['registration']))
    earlier = archive.read(archive.bound(archive.reference(native.EARLIER), native.EARLIER_SHA))
    refs = {key: earlier['inputs'][key] for key in ('protocol', 'jobs', 'deployment', 'endpoint', 'bank')}
    archive.require(refs['endpoint'] == upstream['native_endpoints'] == prior_lock['native_endpoints'],
                    'The frozen cohort refers to a different reference bank')
    samples = archive.read(archive.bound(upstream['source_inspection']))['features']['samples']
    all_images = dict(enumerate(samples))
    batches, reference_inventories, expected = native.archived_batches(refs, all_images)
    focal_expected = {(i, r): row for (i, r), row in expected.items() if i in cohort}
    archive.bound(refs['endpoint'], archive.ENDPOINTS_SHA256)
    rows = native.archived_endpoints(refs['endpoint'], focal_expected, {i: all_images[i] for i in cohort})

    review_ref = archive.reference(review_path)
    review = archive.read(archive.bound(review_ref))
    archive.require(review['schema'] == REVIEW_SCHEMA and review['task'] == archive.TASK
                    and review['kaggle_version'] == 2 and review['whole_version_preserved'],
                    'Require independently reviewed and preserved exact-v2 W0')
    review_inventory_path = archive.bound(review['inventory'])
    inv_job = dict(job=archive.read(review_inventory_path)['job'], account=review['kaggle_ref'].split('/')[0],
                   kernel_slug=review['kaggle_ref'])
    inventory = WindowsArtifactInventory(review_inventory_path, inv_job, {'version_number':2},
                                          review_inventory_path.parent.parent)
    archive.require(inventory.value['backup_complete'] and not inventory.value['listing_stale']
                    and inventory.value['session_status'] == 'COMPLETE', 'Incomplete exact saved W0 inventory')
    with ZipFile(archive.bound(review['input_capsule'], review['package_sha256'])) as code:
        plan = json.loads(code.read('paired_plan.json'))['repeats']
        base = json.loads(code.read('base_job.json'))
    coverage(plan, archive.TASK)
    archive.require(base['decision_readout'] == native.POLICY and base['tasks'] == [archive.TASK]
                    and base['expected_checkpoint_sha256'] == {archive.TASK:archive.CHECKPOINT_SHA256}
                    and plan[0]['seed'] == archive.SEED, 'Hosted source/readout/seed differs from exact W0')
    center = incumbent(archive.TASK).to_dict()
    original_circuit = next(iter(batches.values()))['plan']['setting']['circuit']
    archive.require(all(center[name] == value for name, value in original_circuit.items()),
                    'Reference circuit conflicts with the hosted center')
    candidates = [m for m in review['measured_reports'] if m['repeat_ids'] == [0]
                  and m['native_controls_eligible'] and m['actual_native_objective'] and m['complete_coverage']]
    archive.require(len(candidates) == len({digest(m['parameters']) for m in candidates}) == 3
                    and all(m['parameters'].keys() == center.keys()
                            and {k for k in center if m['parameters'][k] != center[k]} - DERIVED == INTRINSIC
                            for m in candidates),
                    'Three complete independent intrinsic R1 measurements required')
    scope = dict(prior_report=prior_ref, prior_paths=recruitment_report['paths'], review=review_ref,
                 candidate_inventory=review['inventory'], original_inventories=reference_inventories,
                 input_capsule=review['input_capsule'], original_endpoints=refs['endpoint'])
    return cohort, batches, rows, candidates, inventory, plan[0]['batches'], scope


def matched_batches(original, plan, cohort):
    ref_by_group = {}
    for (ref, number), batch in original.items():
        items = batch['plan']['items']
        if not all(item['repeat'] == 0 for item in items):
            continue
        group = tuple(item['index'] for item in items)
        archive.require(group not in ref_by_group,
                        'Duplicate original native group')
        ref_by_group[group] = (ref, number, batch)
    archive.require(len(ref_by_group) == len(plan) == 36, 'Incomplete original R0 plan')
    seen = set()
    found = []
    for number, items in enumerate(plan):
        group = tuple(item['index'] for item in items)
        ref, original_number, batch = ref_by_group[group]
        archive.require(group not in seen and same_slot_group(batch['plan']['items'], items),
                        'Full physical slot group is not equal across reference and candidate')
        seen.add(group)
        if any(image in cohort for image in group):
            found.append((number, ref, original_number, batch))
    return found


def original_trace(number, batch, items, rows, cohort):
    pointers = [native.artifact(batch, number, name) for name in ('batch.json', 'activity.npz', 'selected_readout.npz')]
    info = archive.read(pointers[0][0])
    archive.require(all(info[key] == value for key, value in batch['plan'].items())
                    and info['native_seed'] == archive.SEED and info['decision_readout_policy'] == native.POLICY
                    and info['model_sha256'] == archive.MAPPING_SHA256 and info['input_window_ms'] == [50., 1050.]
                    and info['setting']['gain'] == archive.GAIN,
                    'Original archived realized identity is different')
    with np.load(pointers[1][0], allow_pickle=False) as raw:
        counts, clock = raw['pool_counts'], raw['time_ms']
        gain_hz = float(raw['gain_hz'])
        input_hz = raw['input_evidence']*gain_hz
        archive.require(np.isfinite(gain_hz) and gain_hz > 0., 'Invalid saved reference Hz scaling')
    counts, selected = trace(counts, clock)
    with np.load(pointers[2][0], allow_pickle=False) as official:
        exact_choices(selected, official)
    for slot, item in enumerate(items):
        image = item['index']
        if image not in cohort:
            continue
        row = rows[image, 0]
        tick = commit_tick(selected, slot)
        archive.require(row['slot'] == slot and row['native_seed'] == archive.SEED
                        and all(selected[key][slot] == row[key] for key in ('choice', 'tie', 'timeout'))
                        and set(cohort[image].values()) == {tick}, 'Original frozen native row changed')
    return counts, selected, (gain_hz, input_hz), [ref for _, ref in pointers]


def artifact(inventory, name):
    row = inventory.files[name]
    path = inventory.verified[name]
    archive.require(row['currently_published'], 'Artifact is outside the exact published snapshot')
    return path, dict(name=name, sha256=row['sha256'], bytes=row['downloaded_bytes'])


def candidate_trace(number, trial, inventory, items, parameters, complete, reference_input):
    prefix = f'{trial}/batch-{number:04d}'
    path, proof_ref = artifact(inventory, prefix+'/verified.json')
    proof = archive.read(path)
    archive.require(proof['key'] == digest(dict(mode='data', values=items, parameters=parameters,
                    seed=archive.SEED, slots=list(range(20)))) and proof['native_end'] > proof['native_start'],
                    'Candidate data replay does not bind the original matched slots, seed or parameters')
    activity_name = PurePosixPath(proof['activity'])
    archive.require(len(activity_name.parts) == 2 and activity_name.parts[0].startswith('attempt-')
                    and activity_name.name == 'activity.npz', 'Unsafe activity pointer')
    path, raw_ref = artifact(inventory, prefix+'/'+activity_name.as_posix())
    archive.require(proof['activity_sha256'] == raw_ref['sha256'], 'Candidate verified activity SHA changed')
    with np.load(path, allow_pickle=False) as raw:
        counts, selected = trace(raw['pool_counts'], raw['time_ms'])
        gain_hz, input_hz = reference_input
        archive.require(float(raw['gain_hz']) == gain_hz, 'Candidate altered the frozen W0 rate scaling')
        np.testing.assert_array_equal(raw['input_evidence']*gain_hz, input_hz)
        exact_choices(selected, raw)
    endpoints = [endpoint(item, selected, slot, archive.SEED) for slot, item in enumerate(items)]
    archive.require(endpoints == proof['rows'] and all(e == complete[e['index']] for e in endpoints),
                    'Candidate replay rows diverge from its independent exact-v2 full-coverage bank')
    return counts, selected, [proof_ref, raw_ref]


def audit(prior_path, review_path, output):
    started = monotonic()
    output = Path(output).resolve()
    archive.require(output.is_relative_to(archive.WORK.resolve()) and not output.exists(), 'Use a fresh work directory')
    with state_lock(output), threadpool_limits(limits=1):
        cohort, originals, rows, candidates, inventory, plan, inputs_refs = inputs(prior_path, review_path)
        batches = matched_batches(originals, plan, cohort)
        output.mkdir(parents=True, exist_ok=False)
        registration = save(output/'registration.json', dict(
            schema=SCHEMA, source=archive.reference(Path(__file__)), dependencies=[archive.reference(Path(x.__file__))
                for x in (native, archive, prior)], inputs=inputs_refs, repeat=0, seed=archive.SEED,
            registered_before_trajectory_analysis=True, parameters=[m['parameters'] for m in candidates],
            cohort_origin='335 prior early-positive incumbent pairs on 263 exact source_0 ownTRAIN images',
            cutoff_windows=list(WINDOWS), policy=native.POLICY, readout_pool_neurons=240, causal_window_ms=50.,
            raw_human_rows_opened=False, held_human_outcomes_opened=False, model_fits=0, new_native_runs=0))
        measurements = []
        for candidate in candidates:
            identity = digest(candidate['parameters'])
            trial = f'wang_fit/native/trials/{identity}/repeat-00'
            path, receipt = artifact(inventory, trial+'/complete.json')
            complete = archive.read(path)
            archive.require(complete['identity'] == identity and complete['repeat'] == 0
                            and complete['eligible'] and Counter(e['index'] for e in complete['rows'])
                            == dict.fromkeys(range(archive.IMAGES), 1), 'Missing complete verified candidate R0')
            measurements.append(dict(identity=identity, trial=trial, receipt=receipt, score=candidate,
                                     complete={e['index']:e for e in complete['rows']}, rows={}, proofs=[]))
        original_files = []
        detail = {}
        for number, ref, original_number, batch in batches:
            items = plan[number]
            reference_count, reference_choice, reference_input, proofs = original_trace(
                original_number, batch, items, rows, cohort)
            original_files.append(dict(ref=ref, batch=original_number, files=proofs))
            for m in measurements:
                candidate_count, candidate_choice, files = candidate_trace(number, m['trial'], inventory, items,
                    m['score']['parameters'], m['complete'], reference_input)
                m['proofs'].append(dict(batch=number, files=files))
                for slot, item in enumerate(items):
                    image = item['index']
                    if image not in cohort:
                        continue
                    a, b = commit_tick(reference_choice, slot), commit_tick(candidate_choice, slot)
                    for rival in cohort[image]:
                        arm = tuple((recruitment(reference_count[slot, rival], cutoff_a),
                                     recruitment(candidate_count[slot, rival], cutoff_b))
                                    for cutoff_a, cutoff_b in matched_windows(a, b))
                        m['rows'][image, rival] = (a, b, int(candidate_choice['choice'][slot]), arm)
        reports = []
        for m in measurements:
            pairs = sorted(m['rows'])
            archive.require(len(pairs) == 335 and set(pairs) == {(i, r) for i in cohort for r in cohort[i]},
                            'The same prior pair subset is mandatory for all candidates')
            row = [m['rows'][pair] for pair in pairs]
            ticks = np.asarray([r[:3] for r in row], dtype=np.int32)
            metrics = np.asarray([r[3] for r in row]).transpose(1, 0, 2, 3)
            group = defaultdict(list)
            per_image = {p['index']:p for batch in plan for p in batch}
            for i, (image, rival) in enumerate(pairs):
                item = per_image[image]
                group[item['label'], item['noise_level'], rival].append(i)
            detail[m['identity']+'_pair'] = np.asarray(pairs, dtype=np.int32)
            detail[m['identity']+'_commit_choice'] = ticks
            detail[m['identity']+'_metrics'] = metrics
            a, b, choices = ticks.T
            score = m['score']
            reports.append(dict(identity=m['identity'], parameters=score['parameters'], J_R1=score['J'],
                reference_J_R1=score['reference_J'], paired_reference_cost_delta=score['J']-score['reference_J'],
                candidate_native_rival_choices=int((choices == np.asarray(pairs)[:, 1]).sum()),
                undefined_reference_commit_pairs=int((a < 0).sum()), undefined_candidate_commit_pairs=int((b < 0).sum()),
                candidate_committed_earlier_pairs=int(((b >= 0) & (a >= 0) & (b < a)).sum()),
                candidate_committed_later_pairs=int(((b >= 0) & (a >= 0) & (b > a)).sum()),
                measured=compare_metrics(metrics), by_condition=[dict(true_class=archive.CLASSES[k],noise=noise,
                    rival=archive.CLASSES[r], measured=compare_metrics(metrics[:, ix]))
                    for (k,noise,r), ix in sorted(group.items())]))
        activity = save(output/'activity_proofs.json', dict(original=original_files,
            candidate=[dict(identity=m['identity'], repeat_receipt=m['receipt'], batches=m['proofs']) for m in measurements]))
        paths = output/'paired_metrics.npz'
        np.savez_compressed(paths, **detail)
        return save(output/'report.json', dict(schema=SCHEMA, status='verified_frozen_W0_intrinsic_rival_comparison',
            registration=registration, activity_proofs=activity, detail=archive.reference(paths),
            pair_count=335, image_count=263, original_R0_batch_count=len(batches), candidates=reports,
            metric_order=list(METRICS), window_order=list(WINDOWS),
            scope='One matched physical seed/slot stream per image and three archived combinations. The fixed pair set was '
                  'selected from the incumbent audit. Descriptive changes do not isolate individual parameters.',
            caveat='The common reference deadline can extend beyond a candidate commitment. The first-commit analysis '
                   'uses the earlier of both unique native commitments and excludes pairs with either absent. The own-arm '
                   'cutoff may differ between arms. All windows include the cutoff tick and use absolute causal pool rates.',
            raw_human_rows_opened=False, held_human_outcomes_opened=False, new_native_runs=0, model_fits=0,
            wall_seconds=monotonic()-started))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.prior, args.review, args.output)))


if __name__ == '__main__':
    main()
