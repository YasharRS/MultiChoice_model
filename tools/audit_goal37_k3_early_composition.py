"""Audit one bounded early composition perturbation on archived K3 ownTRAIN rates."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.screen_goal37_sensory_composition import load_k3, read, require, unique_winner, verified

import numpy as np

from behavioral.research import paired_sensory_composition as composition
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.log_gain_native_api import bind


PHYSICAL_SEAL = ROOT / 'research/GOAL37_SENSORY_COMPOSITION_PHYSICAL_REVIEW_20261111.json'
TEMPORAL_SEAL = ROOT / 'research/GOAL37_TEMPORAL_REVIEW_20261111.json'
WORK = ROOT.parent / 'work/pooled_human_fit_20261111_v37'
EARLY_TICKS = 3000
FULL_TICKS = 10000
DT_SECONDS = .0001


def counts(choices, names):
    observed = Counter(np.asarray(choices).ravel().tolist())
    return {name: observed[index] for index, name in enumerate(names)} | {'undecided_rank_or_choice': observed[-1]}


def summarize(initial, winners, fixed, rows, names, mask):
    labels = np.asarray([row['label'] for row in rows])
    old_choice = np.asarray([row['choice'] for row in rows])
    elapsed = np.asarray([row['L_s'] for row in rows], dtype=np.float64)
    determinate = np.isfinite(elapsed) & (old_choice >= 0) & mask
    timing = elapsed[determinate]
    dog = names.index('dog')
    return dict(images=int(mask.sum()), baseline_rank_counts=counts(initial[mask], names),
                fixed_sign_rank_counts=counts(fixed[mask], names),
                all_six_sign_rank_counts=counts(winners[:, mask], names),
                signs_per_image=6, images_with_any_rank_change=int((np.any(winners != initial, axis=0) & mask).sum()),
                sign_image_rank_changes=int(np.sum((winners != initial)[:, mask])),
                fixed_sign_rank_changes=int(np.sum((fixed != initial) & mask)),
                fixed_correct_to_wrong=int(np.sum((initial == labels) & (fixed != labels) & mask)),
                fixed_wrong_to_correct=int(np.sum((initial != labels) & (fixed == labels) & mask)),
                fixed_non_dog_to_dog=int(np.sum((initial != dog) & (fixed == dog) & mask)),
                any_sign_non_dog_to_dog=int(np.sum((initial != dog) & np.any(winners == dog, axis=0) & mask)),
                archived_native_R0_choices=counts(old_choice[mask], names),
                archived_native_R0_unique_decided_by_300ms=int(np.sum(determinate & (elapsed <= .3))),
                archived_native_R0_finite_unique_decisions=int(determinate.sum()),
                archived_native_R0_latency_since_input_ms_quantiles=(
                    (1000. * np.quantile(timing, [.1, .5, .9])).tolist() if timing.size else None))


def check_input_math(rates, candidate, patterns, first_late, strength):
    baseline = rates[None, :, :first_late, :]
    independent = np.empty_like(candidate[:, :, :first_late, :])
    for index, pattern in enumerate(patterns):
        pairwise = pattern[:, None] - pattern[None, :]
        total = baseline[0].sum(-1, keepdims=True)
        interactions = np.einsum('itj,kj->itk', baseline[0], pairwise)
        relative = np.divide(interactions, total, out=np.zeros_like(interactions), where=total > 0.)
        independent[index] = baseline[0] + strength * baseline[0] * relative
    early = candidate[:, :, :first_late, :]
    np.testing.assert_allclose(independent, early, rtol=1e-14, atol=1e-12)
    np.testing.assert_array_equal(candidate == 0., np.broadcast_to(rates == 0., candidate.shape))
    np.testing.assert_allclose(candidate.mean(0), rates, rtol=0., atol=1e-10)
    np.testing.assert_allclose(candidate.sum(-1), np.broadcast_to(rates.sum(-1), candidate.shape[:-1]), rtol=0., atol=1e-10)
    tail = rates[:, first_late:, :].tobytes()
    require(all(arm[:, first_late:, :].tobytes() == tail for arm in candidate), 'Preserve exact late input bytes')
    require(np.isfinite(candidate).all() and float(candidate.min()) >= 0. and float(candidate.max()) * DT_SECONDS <= 1.,
            'Native sensory rate domain changed')
    return dict(late_tail_sha256=hashlib.sha256(tail).hexdigest(), late_tail_byte_exact_all_signs=True,
                zero_support_preserved=True, same_total_per_bin=True, class_mean_unchanged_across_all_six_signs=True,
                peak_candidate_hz=float(candidate.max()), pairwise_arithmetic_max_abs_error=float(np.max(abs(early - independent))))


def audit():
    cpu, wall = time.process_time(), time.perf_counter()
    physical, temporal = read(PHYSICAL_SEAL), read(TEMPORAL_SEAL)
    scaled = read(verified(physical['scaled_K3_plan']))
    original = read(verified(physical['common_plan']))
    earlier_independent = read(verified(physical['scaled_K3_independent']))
    require(physical['status'] == 'verified_archived_input_feasibility_not_native_result'
            and temporal['status'] == 'independently_verified_negative_TRAIN_control'
            and original['transform'] == bind(composition.__file__)
            and scaled['strength'] == .10 and scaled['archived_contrast'] == .25,
            'Use the previously reviewed .10 composition strength and archived input')
    registration = read(verified(temporal['registration']))
    require(registration['input_clock']['onset_simulation_ms'] == 50
            and registration['input_clock']['end_early_simulation_ms'] == 350
            and registration['input_clock']['offset_simulation_ms'] == 1050,
            'Reuse the fixed original 300ms early interval')
    task = read(verified(original['protocol']))['tasks']['3class']
    archive = read(verified(original['K3_input_registration']))
    rates, durations, rows, _ = load_k3(original, task)
    require(len(rows) == earlier_independent['images'] == 420
            and earlier_independent['native_R0_endpoints'] == archive['inputs']['t11_endpoints']
            and earlier_independent['physical_input_archive'] == archive['inputs']['frozen_inputs'],
            'Every archived original ownTRAIN physical input must remain paired')
    ticks = np.rint(durations / DT_SECONDS).astype(np.int64)
    np.testing.assert_allclose(ticks * DT_SECONDS, durations, rtol=0., atol=1e-14)
    boundaries = np.r_[0, ticks.cumsum()]
    first_late, = np.flatnonzero(boundaries == EARLY_TICKS).tolist()
    require(boundaries[-1] == FULL_TICKS, 'All native input bins must keep their original physical boundaries')

    strength = scaled['strength']
    patterns = composition.sign_patterns(3)
    candidate = np.broadcast_to(rates, (len(patterns), *rates.shape)).copy()
    for index, pattern in enumerate(patterns):
        candidate[index, :, :first_late, :] = composition.redistribute(rates[:, :first_late, :], pattern, strength)
    physical_checks = check_input_math(rates, candidate, patterns, first_late, strength)
    assigned = np.stack([composition.path_sign(3, row['source_id'], row['repeat']) for row in rows])
    match = (patterns[:, None, :] == assigned[None, :, :]).all(-1)
    require(np.all(match.sum(axis=0) == 1), 'One fixed original sign draw per source and repeat')
    selected = match.argmax(axis=0)
    names = task['classes']
    labels = np.asarray([row['label'] for row in rows])
    noise = np.asarray([row['noise_level'] for row in rows])
    groups = {'all': np.ones(len(rows), dtype=bool), 'easy_68_74': noise <= .74, 'high_86_92': noise >= .86}
    groups.update({f'{name}_{level:g}': (labels == label) & (noise == level)
                   for label, name in enumerate(names) for level in sorted(set(noise))})
    windows = {'first_300ms': np.where(boundaries[:-1] < EARLY_TICKS, durations, 0.),
               'full_1000ms_with_untouched_tail': durations}
    result = {}
    for name, widths in windows.items():
        before = unique_winner(np.einsum('itk,t->ik', rates, widths))
        after = np.stack([unique_winner(np.einsum('itk,t->ik', arm, widths)) for arm in candidate])
        fixed = after[selected, np.arange(len(rows))]
        result[name] = {group: summarize(before, after, fixed, rows, names, mask) for group, mask in groups.items()}

    return dict(schema='goal37_K3_early_only_composition_exploratory_v1', status='archived_physical_diagnostic_complete',
                recorded_at=datetime.now(timezone.utc).isoformat(), source=bind(__file__),
                goal=original['goal'], protocol=original['protocol'], previous_goal_cost_review=bind(PHYSICAL_SEAL),
                temporal_negative=bind(TEMPORAL_SEAL), prior_scaled_full_window=physical['scaled_K3_independent'],
                archived_input=archive['inputs']['frozen_inputs'], archived_native_R0=archive['inputs']['t11_endpoints'],
                frozen_head_sha256=original['K3_frozen_head_sha256'], context='source_0', input_onset_sim_ms=50,
                early_end_sim_ms=350, input_end_sim_ms=1050, strength=strength, source_images=84, noisy_images=420,
                class_order=names, first_untouched_bin=first_late, physical_checks=physical_checks, windows=result,
                timing='Archived native L_s since sensory onset; <=300ms corresponds to simulation time <=350ms.',
                interpretation='Preserve the protected t11. Physical rank perturbation creates early dog availability for some cow92 inputs, but no extra full-window dog winner in that cell across any of six signs. Early easy-image rank losses are more common than gains. This is insufficient evidence to promote or to spend GPU time on a broad early perturbation.',
                raw_human_trials_read=False, held_outcomes_read=False, new_native_paths=0, new_fits=0,
                human_fit_accepted=False, goal_complete=False,
                actual_process_seconds=time.process_time() - cpu, actual_wall_seconds=time.perf_counter() - wall)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    output = parser.parse_args().output.resolve()
    require(output.is_relative_to(WORK.resolve()) and output.parent.is_dir(), 'Use a fresh work output')
    with state_lock(output):
        require(not output.exists(), 'Preserve the existing diagnostic')
        result = audit()
        write_json(output, result)
    print(json.dumps(dict(output=bind(output), status=result['status'], actual_process_seconds=result['actual_process_seconds'])))
