"""Test the full-bin positive linear sensory reach of the exact W0 input."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from tools import audit_goal38_k4_temporal_rival_reach as temporal
from tools import audit_goal40_k4_reservoir_input_scope as sensory
from tools import goal39_k4_archive as archive
from tools.kaggle_parallel_vision import state_lock
from tools.propose_final_wang_fit import save


SCHEMA = 'W0_positive_30bin_temporal_mixing_v1'
DEFAULT_SUPPORT = archive.WORK/'pooled_human_fit_20261112_v39/k4_w0_r10_choice_support_01.json'
TOL_HZ = 1e-9
CERTIFICATE_GAP_HZ = 1e-7
POSSIBLE, IMPOSSIBLE, UNRESOLVED = ('strict_lead_possible', 'no_strict_lead_certified', 'near_zero_unresolved')


def solve(rates, rival):
    """Return independently evaluated primal/dual witnesses for one sensory pool."""
    bins, classes = rates.shape
    others = [label for label in range(classes) if label != rival]
    differences = rates[:, [rival]] - rates[:, others]
    inequality = np.column_stack((-differences.T, np.ones(classes - 1)))
    result = linprog(np.r_[np.zeros(bins), -1.], A_ub=inequality, b_ub=np.zeros(classes - 1),
                     A_eq=[np.r_[np.ones(bins), 0.]], b_eq=[1.],
                     bounds=[(0., None)] * bins + [(None, None)], method='highs',
                     options=dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9,
                                  ipm_optimality_tolerance=1e-10))
    archive.require(result.success, 'The sensory reach LP did not converge')
    primal = np.maximum(result.x[:bins], 0.)
    dual = np.maximum(-result.ineqlin.marginals, 0.)
    archive.require(primal.sum() > 0. and dual.sum() > 0., 'Invalid primal or dual probability witness')
    primal /= primal.sum()
    dual /= dual.sum()

    # Recompute bounds from feasible simplex witnesses, independently of the solver objective.
    lower = float(np.min(primal @ differences))
    upper = float(np.max(differences @ dual))
    roundoff = max(TOL_HZ, 128 * np.finfo(np.float64).eps * float(np.abs(rates).max()))
    archive.require(lower <= upper + roundoff and upper - lower <= CERTIFICATE_GAP_HZ
                    and np.isfinite([lower, upper]).all(), 'Primal/dual sensory certificates disagree')

    # Exact binwise comparison also proves a nonpositive upper bound at an exact tie.
    dominated = bool(np.any(np.all(rates[:, others] >= rates[:, [rival]], axis=0)))
    status = POSSIBLE if lower > roundoff else IMPOSSIBLE if upper < -roundoff or dominated else UNRESOLVED
    archive.require(not (status == POSSIBLE and dominated), 'A binwise dominated rival cannot strictly lead')
    return lower, upper, primal, dual, status, dominated


def inputs(support_path):
    support_ref = archive.reference(support_path)
    support = archive.read(archive.bound(support_ref))
    provenance = support['provenance']
    archive.require(support['schema'] == 'goal39_k4_w0_r10_choice_support_v1'
                    and support['status'] == 'ownTRAIN_choice_support_complete'
                    and provenance['train_signature'] == archive.TRAIN_SIGNATURE
                    and provenance['mapping']['sha256'] == archive.MAPPING_SHA256
                    and provenance['identity']['checkpoint_sha256'] == archive.CHECKPOINT_SHA256,
                    'The support receipt must bind the exact archived W0 task')
    for key, sha in (('source_inspection', sensory.FILES['visual_inspection'][1]),
                     ('protocol', archive.PROTOCOL_SHA256), ('native_bank', archive.BANK_SHA256),
                     ('native_endpoints', archive.ENDPOINTS_SHA256),
                     ('mapping', archive.MAPPING_SHA256), ('targets', None), ('jobs', None)):
        archive.bound(provenance[key], sha)
    return support_ref, support, provenance


def count_summary(human, native, statuses, dominant, mask):
    total = int(human[mask].sum())
    missing = mask & ~native
    return dict(
        image_rival_pairs=int(mask.sum()),
        human_wrong_choices=total,
        human_wrong_choices_on_native_unseen_pairs=int(human[missing].sum()),
        by_input_certificate={
            name: dict(image_rival_pairs=int((mask & (statuses == name)).sum()),
                       pairs_with_any_native_choice=int((mask & (statuses == name) & native).sum()),
                       human_wrong_choices=int(human[mask & (statuses == name)].sum()),
                       human_wrong_choices_on_native_unseen_pairs=int(human[missing & (statuses == name)].sum()))
            for name in (POSSIBLE, IMPOSSIBLE, UNRESOLVED)
        },
        binwise_single_competitor_upper_bound_pairs=int((mask & dominant).sum()),
        binwise_single_competitor_upper_bound_human_choices=int(human[mask & dominant].sum()),
    )


def audit(support_path, output):
    started = monotonic()
    support_ref, support, provenance = inputs(support_path)
    output = Path(output).resolve()
    archive.require(output.is_relative_to(archive.WORK.resolve()) and not output.exists(),
                    'Use a new W0 analysis directory under the project work tree')
    with state_lock(output):
        output.mkdir(parents=True, exist_ok=False)
        registration = save(output/'registration.json', dict(
            schema=SCHEMA, status='method_locked_before_ownTRAIN_target_open', recorded_at=datetime.now(timezone.utc).isoformat(),
            source=archive.reference(Path(__file__)), sources=[archive.reference(Path(m.__file__))
                for m in (archive, temporal, sensory)],
            prior_support=support_ref, source_inspection=provenance['source_inspection'],
            protocol=provenance['protocol'], mapping=provenance['mapping'],
            frozen_sensory_manifest=provenance['sensory_manifest'], targets=provenance['targets'],
            native_bank=provenance['native_bank'], native_endpoints=provenance['native_endpoints'], jobs=provenance['jobs'],
            scope='W0, original 560 source_0 ownTRAIN images, 20 original people and ten observed neural choices per image',
            objective='Maximize the minimum rival-minus-other-pool Hz margin over one nonnegative normalized vector '
                      'of weights on the original 30 temporal bins, common to all options on each image.',
            independent_time_weights_per_image_and_rival=True, positive_tolerance_hz=TOL_HZ,
            raw_participant_rows_opened=False, held_outcomes_opened=False, new_native_runs=0, model_fits=0))
        inspection = archive.read(archive.bound(provenance['source_inspection']))
        protocol = archive.read(archive.bound(provenance['protocol']))
        require = archive.require
        raw, gain, samples, ids, ticks = sensory.frozen_inputs(inspection, protocol)
        require(inspection['features']['fixed_basis_manifest'] == provenance['sensory_manifest']
                and raw.shape == (archive.IMAGES, 30, len(archive.CLASSES)),
                'Exact W0 capsule and bin geometry must match the support receipt')
        rates = raw * gain
        width = np.diff(ticks)
        means = np.einsum('itk,t->ik', rates, width) / width.sum()
        bank = archive.read(archive.bound(provenance['native_bank'], archive.BANK_SHA256))
        locked, = [item for item in bank['jobs'] if item['task'] == archive.TASK]
        require(bank['status'] == locked['status'] == 'verified'
                and locked['locked_candidate']['mapping_sha256'] == archive.MAPPING_SHA256
                and locked['locked_candidate']['gain'] == archive.GAIN and locked['locked_candidate']['contrast'] == 1.
                and locked['locked_candidate']['window_ms'] == 1000.
                and locked['full_repeated_coverage']['native_data_paths'] == archive.IMAGES * archive.NATIVE_REPEATS
                and locked['decision_readout'] == provenance['readout']
                and locked['endpoint_sha256'] == archive.ENDPOINTS_SHA256
                and bank['jobs_manifest_sha256'] == provenance['jobs']['sha256'],
                'The native bank must bind the same W0 physical schedule, policy and complete R10')
        jobs = {row['kernel_slug']:row for row in archive.read(archive.bound(provenance['jobs']))['jobs']
                if row['tasks'] == [archive.TASK]}
        require(set(jobs) == set(locked['shard_refs']) and len(jobs) == 3,
                'Exact three archived W0 shards are required')
        native, _, _ = archive.native_responses(archive.bound(provenance['native_endpoints'], archive.ENDPOINTS_SHA256),
                                                 jobs, locked, samples, means, set(ids))
        require(np.all(native[ids].sum(axis=1) == archive.NATIVE_REPEATS),
                'Every original ownTRAIN stimulus needs all ten measured outcomes')
        counts = temporal.aggregate_targets(provenance['targets'], ids)
        human = np.asarray([counts[i] for i in ids])
        native_seen = native[ids, :len(archive.CLASSES)] > 0
        labels = np.array([samples[i]['label'] for i in ids])
        levels = np.array([samples[i]['noise_level'] for i in ids])
        require(Counter(zip(labels, levels)) == {(i, n):28 for i in range(4) for n in archive.LEVELS},
                'All original class and noise cells must remain balanced')

        choices = np.arange(len(archive.CLASSES))
        rivals = labels[:, None] != choices
        human[~rivals] = 0
        shape = human.shape
        statuses = np.full(shape, 'true_class', dtype='U26')
        lower = np.full(shape, np.nan)
        upper = np.full(shape, np.nan)
        dominant = np.zeros(shape, dtype=bool)
        primal = np.full((*shape, 30), np.nan)
        dual = np.full((*shape, 3), np.nan)
        with threadpool_limits(limits=1):
            for row, rival in zip(*np.nonzero(rivals), strict=True):
                (lower[row, rival], upper[row, rival], primal[row, rival], dual[row, rival],
                 statuses[row, rival], dominant[row, rival]) = solve(rates[ids[row]], rival)
        tensors = output/'certificates.npz'
        np.savez_compressed(tensors, image_index=np.asarray(ids), true_class=labels, noise=levels,
                            native_choice_counts=native[ids], archived_input_rates_hz=rates[ids], bin_ticks=ticks,
                            lower_hz=lower, upper_hz=upper, primal_weights=primal, dual_weights=dual,
                            input_certificate=statuses, binwise_dominated=dominant)
        def summarize(mask):
            return count_summary(human, native_seen, statuses, dominant, mask)
        overall = summarize(rivals)
        require(overall['human_wrong_choices'] == support['overall']['human_wrong_trials']
                and overall['human_wrong_choices_on_native_unseen_pairs'] ==
                support['overall']['missing_human_wrong_trials'], 'Earlier all-class response support must reproduce')
        rows = [dict(true_class=archive.CLASSES[label], rival=archive.CLASSES[rival], noise=noise,
                     **summarize((labels[:, None] == label) & (levels[:, None] == noise) & (choices == rival)))
                for noise in archive.LEVELS for label in choices for rival in choices if label != rival]
        return save(output/'report.json', dict(
            schema=SCHEMA, status='ownTRAIN_positive_temporal_mixing_audit_complete',
            registration=registration, certificates=archive.reference(tensors), images=len(ids),
            human_observations=len(ids)*archive.HUMANS_PER_IMAGE, native_paths=len(ids)*archive.NATIVE_REPEATS,
            solved_image_rival_LPs=int(rivals.sum()), local_elapsed_seconds=monotonic()-started,
            overall=overall, by_class_noise_rival=rows,
            interpretation=[
                'A positive primal witness makes that option a unique maximum of the weighted archived sensory rates. '
                'The arbitrary per-image, per-rival weights grant an optimistic upper bound for a shared time weighting.',
                'A nonpositive upper certificate excludes a unique maximum under any choice-common nonnegative mixing of '
                'the fixed 30 rate bins. A zero or near-zero boundary that cannot be certified is reported separately.',
                'The bound does not apply to nonlinear Wang dynamics, unrestricted class-specific transformations, '
                'or arbitrary shared schedules defined by time-dependent neural responses.',
                'No observed choice in ten runs is finite-sample support. A possible sensory lead with no observed '
                'native response does not alone prove that Wang suppressed a physiologically relevant signal.',
                'The native and sensory arms share the same W0 images and identity. Neither arm represents a new fit.',
            ], raw_participant_rows_opened=False, held_outcomes_opened=False, human_per_image_targets_written=False,
            new_native_runs=0, model_fits=0))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--support', type=Path, default=DEFAULT_SUPPORT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.support, args.output)))


if __name__ == '__main__':
    main()
