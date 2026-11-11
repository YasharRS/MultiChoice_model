"""Paired uncertainty for held DT, RT and numeric confidence with frozen observers."""
from argparse import ArgumentParser
from pathlib import Path

from tools import fit_goal38_paired_recurrence_observers as observers
from tools import score_goal38_paired_recurrence_choice as choices
from tools import uncertainty_goal38_paired_recurrence_choice as choice_uncertainty

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from behavioral.pilot.observation import quadrature
from behavioral.research.pooled_observation import FIELDS, endpoint_valid, truth
from behavioral.research.pooled_protocol import NOISES
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read


ENDPOINTS = tuple(FIELDS)
DRAWS = choice_uncertainty.DRAWS
MODES = observers.MODES


def human_values(path, task, source_ids, subjects):
    source_index = {key: i for i, key in enumerate(source_ids)}
    subject_index = {key: i for i, key in enumerate(subjects)}
    rows = choices.human_subset(path, task, "source", set(source_ids))
    values = np.full((len(subjects), len(source_ids), len(NOISES), len(ENDPOINTS)), np.nan)
    require = choices.require
    require(len(rows) == 20 * len(source_ids) * len(NOISES), "Original continuous human support changed")
    for row in rows:
        if "source_context_valid" in row and not truth(row["source_context_valid"]):
            continue
        position = (subject_index[row["subject_id"]], source_index[row["source_id"]], NOISES.index(row["noise_level"]))
        for e, name in enumerate(ENDPOINTS):
            if endpoint_valid(row, name):
                values[position + (e,)] = row[FIELDS[name]]
    return values


def observation_samples(decisions, calibration):
    result = np.full((len(decisions), len(ENDPOINTS)), np.nan)
    if calibration["status"] != "converged":
        return result
    theta = np.asarray(calibration["theta"])
    confidence = calibration["confidence"]
    choices.require(theta.shape == (7,) and np.isfinite(theta).all() and confidence["kind"] == "parametric",
                    "Exact matched numeric confidence observer required")
    valid = decisions[:, 0] >= 0
    latency, gap = decisions[valid, 3:5].T
    z = quadrature(0)
    dt = np.exp(np.log(np.maximum(latency, .0001)) + theta[0]) * np.exp(theta[1] * z[:, 0]).mean()
    completion = np.exp(theta[2] + theta[3] * z[:, 1]).mean()
    c = (100 * expit(theta[4] + theta[5] * np.log1p(gap)[:, None] + theta[6] * z[None, :, 2])).mean(1)
    result[valid] = np.column_stack((dt, dt + completion, c))
    return result


def safe_divide(values, weights):
    return np.divide(values, weights, out=np.full_like(values, np.nan), where=weights > 0)


def means_by_class(human, native, labels, source_mass, subject_mass, repeat_mass):
    source_mass = np.asarray(source_mass, dtype=np.float64)
    subject_mass = np.asarray(subject_mass, dtype=np.float64)
    hum, model = [], []
    for label in range(int(labels.max()) + 1):
        keep = labels == label
        sm = source_mass[:, keep]
        h = human[:, keep]
        person_mean = safe_divide(np.einsum("ds,hsne->dhne", sm, np.nan_to_num(h), optimize=True),
                                  np.einsum("ds,hsne->dhne", sm, np.isfinite(h), optimize=True))
        hum.append(safe_divide(np.einsum("dh,dhne->dne", subject_mass, np.nan_to_num(person_mean), optimize=True),
                              np.einsum("dh,dhne->dne", subject_mass, np.isfinite(person_mean), optimize=True)))
        n = native[:, keep]
        rm = repeat_mass[:, keep] * sm[:, :, None, None]
        model.append(safe_divide(np.einsum("dsnr,asnre->dane", rm, np.nan_to_num(n), optimize=True),
                                np.einsum("dsnr,asnre->dane", rm, np.isfinite(n), optimize=True)))
    return np.stack(hum, axis=2), np.stack(model, axis=3)


def errors(truth, model):
    h = truth[:, None]
    observed = np.isfinite(h)
    valid = np.all(~observed | np.isfinite(model), axis=(2, 3))
    counts = observed.sum(axis=(2, 3))
    error = np.sum(np.where(observed, np.abs(h - model), 0), axis=(2, 3))
    return np.where(valid & (counts > 0), safe_divide(error, counts), np.nan)


def interval(delta, estimate):
    finite = delta[np.isfinite(delta)]
    record = dict(estimate=None, lower=None, upper=None, finite_draws=int(len(finite)))
    if np.isfinite(estimate):
        record["estimate"] = float(estimate)
        if len(finite) == len(delta):
            record["lower"], record["upper"] = [float(value) for value in np.percentile(finite, (2.5, 97.5))]
    return record


def intervals(task, proof, held, train, choice_lock, protocol, trials):
    native_grid, _, stream, labels, sources, subjects, clusters = choice_uncertainty.grids(
        task, trials, choices.rows(proof["pairs"]), choice_lock["views"], protocol)
    del native_grid
    pairs = choices.rows(proof["pairs"])
    locations = {name: i for i, name in enumerate(sources)}
    indices = tuple(np.array(a) for a in zip(*[(locations[p["source_id"]], NOISES.index(p["noise_level"]),
                                               p["repeat"]) for p in pairs], strict=True))
    human = human_values(trials, task, sources, subjects)
    with np.load(choices.checked(train["fixed_decisions"]), allow_pickle=False) as archive:
        decisions = archive["decisions"]
    observers.validate_decisions(decisions, len(pairs), int(task[0]))
    subject_folds = choice_uncertainty.fold_groups(subjects, protocol["folds"]["subject"])
    source_folds = choice_uncertainty.fold_groups(sources, protocol["folds"]["source"])
    rng = np.random.default_rng(choice_uncertainty.SEED + int(task[0]))
    source_indices, person_indices = np.arange(len(sources)), np.arange(len(subjects))
    strata = [source_indices[labels == label] for label in range(int(task[0]))]
    every_source = choice_uncertainty.cluster_counts(rng, strata, len(sources), DRAWS)
    every_person = choice_uncertainty.cluster_counts(rng, [person_indices], len(subjects), DRAWS)
    neural = rng.dirichlet(np.ones(len(clusters)), size=DRAWS)
    streams = np.ones((DRAWS, len(clusters)))
    result = {}
    maximum_replay_error = 0.
    for grouping in ("source", "subject"):
        point_sum = np.zeros(len(ENDPOINTS))
        samples = {name: np.zeros((DRAWS, len(ENDPOINTS))) for name in choice_uncertainty.RESAMPLING}
        for number in range(5):
            key = f"{grouping}_{number}"
            if grouping == "source":
                member = np.asarray(source_folds[number])
                source_base = np.broadcast_to(np.isin(source_indices, member), (DRAWS, len(sources)))
                person_base = np.ones((DRAWS, len(subjects)))
                source_draw = choice_uncertainty.cluster_counts(
                    rng, [member[labels[member] == label] for label in range(int(task[0]))], len(sources), DRAWS)
                person_draw = every_person
            else:
                member = np.asarray(subject_folds[number])
                source_base = np.ones((DRAWS, len(sources)))
                person_base = np.broadcast_to(np.isin(person_indices, member), (DRAWS, len(subjects)))
                source_draw = every_source
                person_draw = choice_uncertainty.cluster_counts(rng, [member], len(subjects), DRAWS)
            activity = np.full((2, len(sources), len(NOISES), 3, len(ENDPOINTS)), np.nan)
            for mode, name in enumerate(MODES):
                record = read(choices.checked(train["folds"][key][name]))
                choices.require(record["context"] == key and record["mode"] == name
                                and record["held_outcomes_used"] is False, "Exact ownTRAIN calibration required")
                activity[(mode, *indices)] = observation_samples(decisions[mode], record["fit"])

            def compute(sm, hm, cm):
                h, n = means_by_class(human, activity, labels, sm, hm,
                                      choice_uncertainty.normalize_repeats(cm, stream))
                return errors(h, n)

            point = compute(source_base[:1], person_base[:1], streams[:1])[0]
            for mode, name in enumerate(MODES):
                for e, metric in enumerate(observers.CONTINUOUS):
                    expected = held["folds"][key][name][metric]
                    observed = point[mode, e]
                    choices.require(np.isnan(observed) if expected is None else abs(observed - expected) < 1e-12,
                                    "Independent continuous point replay differs")
                    if expected is not None:
                        maximum_replay_error = max(maximum_replay_error, abs(observed - expected))
            point_sum += (point[1] - point[0]) / 5
            weight_sets = ((source_draw, person_base, streams), (source_base, person_draw, streams),
                           (source_draw, person_draw, streams), (source_base, person_base, neural))
            for family, mass in zip(choice_uncertainty.RESAMPLING, weight_sets, strict=True):
                draw = compute(*mass)
                samples[family] += (draw[:, 1] - draw[:, 0]) / 5
        result[grouping] = {family: {name: interval(sample[:, i], point_sum[i]) for i, name in enumerate(ENDPOINTS)}
                            for family, sample in samples.items()}
    return dict(groupings=result, maximum_point_replay_error=maximum_replay_error,
                native_seed_count=len({seed for seed, _ in clusters}), physical_stream_clusters=len(clusters))


def run(folder, output):
    freeze = read(folder / "TRAIN_frozen.json")
    choices.require(freeze["schema"] == "goal38_paired_recurrence_all_TRAIN_locks_v1"
                    and freeze["held_outcomes_read"] is False, "Complete frozen ownTRAIN locks required")
    runtime = read(choices.checked(freeze["runtime"]))
    choices.require(runtime["status"] == "verified" and runtime["native_bank"] == freeze["native_bank"],
                    "Independent physical runtime review required")
    _, original, bank = observers.validate_inputs(freeze["registration"], freeze["native_bank"])
    protocol = read(choices.checked(original["protocol"]))["tasks"]
    trials = choices.checked(original["trials"])
    lock = read(choices.checked(freeze["locks"]["choice"]))
    results, held_proofs = {}, {}
    with threadpool_limits(limits=1):
        for task in observers.TASKS:
            train_ref = freeze["locks"]["observers"][task]
            train = read(choices.checked(train_ref))
            path = folder / (task + "_observers_held.json")
            held = read(path)
            choices.require(held["status"] == "secondary_paired_recurrence_held_scored"
                            and held["task"] == task and held["TRAIN_lock"] == train_ref
                            and held["native_proof"] == freeze["native_bank"], "Exact frozen held evaluation required")
            results[task] = intervals(task, bank["tasks"][task], held, train, lock["tasks"][task],
                                      protocol[task], trials)
            held_proofs[task] = bind(path)
    return choices.artifact(output, dict(schema="goal38_paired_recurrence_continuous_uncertainty_v1",
        status="verified_paired_percentile_intervals", source=bind(__file__), TRAIN_freeze=bind(folder / "TRAIN_frozen.json"),
        held=held_proofs, tasks=results, resampling_draws=DRAWS, paired_contrast="OFF minus ON error, averaged over five folds",
        human_clusters="Original class-stratified source images and whole participants",
        neural_clusters="Common positive masses for matched (seed, slot), normalized within each stimulus",
        conditional_scope="Frozen observer and one native seed, with no refitting or unseen-cohort claim",
        missing_groups="Point or interval remains null when its required complete estimate cannot be reproduced",
        held_used_to_fit=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--review-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.review_directory.resolve(), args.output.resolve()))
