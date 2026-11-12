"""Bound sensory-rank changes from conservative binwise leader/runner transfer."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal43_option_adaptation as original
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


prior, OUT = original.prior, original.OUT
SCHEMA = "goal43_binwise_runner_transfer_capacity_v1"
MAX_HZ = 10000.
DESIGN = dict(
    original="Exact protected t11/W0 rates for 420/560 original source_0 ownTRAIN stimuli. "
             "Both registered 250/1000ms duration-weighted windows.",
    pair="At each bin use only the original unique leader and unique positive runner-up. Transfer at most half "
         "their gap from leader to runner. No creation of positive drive at a zero option, per-bin total unchanged.",
    fair="Also bound equal-probability positive or negative transfer of the same magnitude. "
         "Clip the amplitude before the sign to min(half gap, runner rate, max valid Hz minus leader rate). "
         "This keeps conditional rate means unchanged, with no invalid rates.",
    relaxation="Give each image, time bin and rival comparison its own favorable amplitude and, in the fair arm, "
               "its own sign. Include ties as possible rank reach. Ignore easy guards for the upper bound. "
               "Any shared causal ambiguity gate in either family can only reduce the stated opportunity.",
    interpretation="Bounds on ranking duration-weighted commanded dose for these families. No inference about "
                   "actual spike-count or Wang decision probabilities. Published focal rates are illustrative.",
    K3_scope="An exploratory target-free K3 one-sided upper count was inspected before sealing. "
             "Reproduce it from exact cached physical arrays without changing the family.",
)


def plan():
    reference = original.plan()
    return dict(schema=SCHEMA, status="locked_before_replay", design=DESIGN,
                source_inputs=reference["input_registration"], original_previous_screen=reference["previous_screen"],
                source_files=[bind(path) for path in (__file__, original.__file__, prior.__file__)],
                held_outcomes_allowed=False, raw_human_allowed=False)


def direction(rates):
    n, bins, options = rates.shape
    require(n > 0 and bins == 30 and options >= 3 and np.isfinite(rates).all()
            and np.all((rates >= 0.) & (rates <= MAX_HZ)), "Exact valid sensory Hz required")
    order = np.argsort(rates, axis=-1)
    leader, runner = order[..., -1], order[..., -2]
    highest, next_, third = (np.take_along_axis(rates, order[..., k, None], axis=-1)[..., 0]
                             for k in (-1, -2, -3))
    active = (highest > next_) & (next_ > third) & (next_ > 0.)
    transfer = np.eye(options)[runner] - np.eye(options)[leader]
    half = np.where(active, (highest - next_) * .5, 0.)
    signed = np.minimum(half, np.minimum(next_, MAX_HZ - highest))
    return leader, runner, half[..., None] * transfer, signed[..., None] * transfer


def margins(rates, move, desired, weights, signed):
    base = rates[..., desired, None] - rates
    change = move[..., desired, None] - move
    best = np.abs(change) if signed else np.maximum(change, 0.)
    return np.einsum("ntk,t->nk", base + best, weights)


def analyze(task, rows, ticks):
    rates, labels, noise = (rows[name] for name in ("rates", "labels", "noise"))
    leader, runner, forward, fair = direction(rates)
    np.testing.assert_array_equal(forward.sum(axis=-1), 0.)
    np.testing.assert_array_equal(fair.sum(axis=-1), 0.)
    for shifted in (rates + forward, rates + fair, rates - fair):
        require(np.all((shifted >= 0.) & (shifted <= MAX_HZ)) and np.all(shifted[rates == 0.] == 0.),
                "Physical transfer envelope is invalid")
    output = {}
    for duration in prior.CLOCKS:
        weights = prior.window_overlap(ticks, duration).astype(float)
        weights /= weights.sum()
        pooled = np.einsum("ntk,t->nk", rates, weights)
        easy = np.isin(noise, (.68, .74)) & (pooled.argmax(axis=1) == labels)
        easy &= (np.partition(pooled, -2, axis=1)[:, -1] - np.partition(pooled, -2, axis=1)[:, -2]) > prior.RANK_TOL
        details = {}
        for focal_index, (true, wanted) in enumerate(prior.FOCAL[task]):
            selected = (labels == true) & (noise == .92)
            require(selected.sum() == 28, "Original focal scope changed")
            rivals = np.arange(rates.shape[-1]) != wanted
            x = rates[selected]
            minimums = {}
            for name, perturbation, signed in (("one_sided", forward, False), ("fair_signed", fair, True)):
                upper = margins(x, perturbation[selected], wanted, weights, signed)[:, rivals].min(axis=1)
                epsilon = 1e-9 + 32. * np.finfo(float).eps * len(weights) * np.max(x)
                minimums[name] = dict(possible_count_including_ties=int(np.sum(upper >= -epsilon)),
                                      certified_unreachable_count=int(np.sum(upper < -epsilon)),
                                      best_margin_upper_Hz=upper.tolist())
            base = pooled[selected]
            baseline = int(np.sum(np.min(base[:, wanted, None] - base[:, rivals], axis=1) > prior.RANK_TOL))
            key = prior.CHOICES[task][true] + "_to_" + prior.CHOICES[task][wanted]
            details[key] = dict(
                images=28, archived_fixed_unique_leads=baseline, illustrative_reference_count=original.FOCAL_TARGETS[task][focal_index],
                positive_runner_availability=int(np.sum(np.any((runner[selected] == wanted) & (weights > 0.)
                                                              & np.any(forward[selected] != 0., axis=-1), axis=1))),
                unique_leader_availability=int(np.sum(np.any((leader[selected] == wanted) & (weights > 0.)
                                                           & np.any(forward[selected] != 0., axis=-1), axis=1))),
                **minimums)
        output[str(duration)] = dict(focal=details, easy_original_correct_unique=int(easy.sum()),
                                     easy_guards_relaxed_in_upper_bound=True)
    return dict(images=len(rates), windows=output)


def run(registration, digest, output):
    start, wall = process_time(), perf_counter()
    reference = prior.k3.fixed(registration, digest)
    lock = read(checked(reference))
    require({key: value for key, value in lock.items() if key != "recorded_at"} == plan(),
            "Frozen transfer bound differs")
    with reserve(OUT.parent / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        ticks, arrays = prior.physical_inputs(read(checked(lock["source_inputs"])))
        result = {task: analyze(task, rows, ticks) for task, rows in arrays.items()}
    return save_new(original.output_path(output), dict(
        schema=SCHEMA, status="verified_exact_relaxed_sensory_rank_envelope", registration=reference,
        results=result, raw_human_rows_opened=False, held_outcomes_opened=False, new_native_paths=0,
        process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, human_fit_accepted=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    register, execute = commands.add_parser("register"), commands.add_parser("run")
    for action in (register, execute):
        action.add_argument("--output", type=Path, required=True)
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--digest", required=True)
    args = vars(parser.parse_args())
    if args.pop("action") == "register":
        print(save_new(original.output_path(args["output"]), dict(**plan(), recorded_at=now())))
    else:
        print(run(**args))
