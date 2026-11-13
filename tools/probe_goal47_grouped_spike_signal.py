"""Localize the rejected Goal47 intervention using grouped TRAIN spike features."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from behavioral.research.pooled_observation import endpoint_valid
from tools.audit_goal39_image_choice_localization import permutations
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.prepare_goal47_regional_rates import OUT, TICKS, WORK, bind, checked, read, require
from tools.score_goal46_conv3_spatial import EPS, averages, kernel, simplex
from tools.score_goal47_direct_choices import FOCAL


ARMS = ("noise_only", "class_noise", "reference_Hz", "mixture_Hz", "original_Conv3", "regional_Conv3")
CONTROLS = ARMS[:-1]
FOLDS = 3
SCOPE = "The original Goal47 source_0 screen images only. Six sources/class and five noise variants per source."
EPOCHS = ((0, 5), (5, 15), (15, 30))
POLICY = dict(scope=SCOPE, fixed_epochs=EPOCHS,
              features="Three duration-weighted causal cumulative summaries per image. Fixed TRAIN-only centering/RMS, equal coordinate variance and ridge 1 in each fit.",
              primary="Conditional wrong-option Brier, weighted by the observed count of wrong choices. Absolute accuracy is scored separately.",
              controls=CONTROLS, gates="Regional Conv3 improves pooled, every source fold and each task-specific 92% focal error relative to all comparators. Pooled permutation p <= .025 for the two tasks; .68/.74 accuracy Brier nonworse than original Conv3 and reference physical Hz.",
              limits="Probe predicts diagnostic human choice distributions. All data remain local. K3 frozen t11 Hz may already depend on original source_0 human choices. No fit acceptance or effect on Wang follows from a positive probe.")


def arrays(task, panel, rates_ref):
    part = panel["tasks"][task]
    indices = np.array(sorted(part["screen_indices"]), dtype=np.int64)
    fixture = {row["index"]: row for row in read(checked(part["fixture"]))["rows"] if row["index"] in indices}
    rows = [fixture[i] for i in indices]
    labels = np.array([r["label"] for r in rows])
    noise = np.array([r["noise_level"] for r in rows])
    source = np.array([r["source_id"] for r in rows])
    k = int(task[0])
    source_folds = {}
    for label in range(k):
        members = sorted(set(source[labels == label]), key=lambda value: sha256(
            f"goal47-direction-probe|seed0|{task}|{value}".encode()).digest())
        require(len(members) == 6, "Original six sources per class required")
        source_folds.update({value: i % FOLDS for i, value in enumerate(members)})
    groups = np.array([source_folds[s] for s in source])
    levels = sorted(panel["noise_levels"])
    cells = labels * len(levels) + np.searchsorted(levels, noise)
    blocks = defaultdict(list)
    for name in sorted(set(source)):
        here = np.flatnonzero(source == name)
        here = here[np.argsort(noise[here])]
        require(noise[here].tolist() == levels and len(set(labels[here])) == 1, "Keep all five source masks paired")
        blocks[labels[here[0]], groups[here[0]]].append(here)
    require(len(blocks) == k*FOLDS and all(len(block) == 2 for block in blocks.values()), "Expected balanced probe folds")

    rate = read(checked(rates_ref))
    feature = read(checked(rate["features_receipt"]))
    require(rate["status"] == "rate_package_verified" and rate["task"] == task
            and set(rate["screen_indices"]) == set(indices) and feature["status"] == "verified"
            and feature["task"] == task and feature["first_events_only"] and not feature["held_outcomes_read"],
            "Verified paired original and regional spike features are required")
    weights = np.diff(TICKS) * .0001

    def summarize(values, *, cumulative):
        if cumulative:
            values = np.cumsum(values, axis=1, dtype=np.float64)
        return np.concatenate([np.average(values[:, start:stop], axis=1, weights=weights[start:stop])
                               for start, stop in EPOCHS], axis=1)

    features = {}
    with np.load(checked(rate["rates"]), allow_pickle=False) as data:
        selected = np.searchsorted(data["index"], indices)
        np.testing.assert_array_equal(data["index"][selected], indices)
        np.testing.assert_array_equal(data["tick_edges"], TICKS)
        for name, key in (("reference_Hz", "reference_hz"), ("mixture_Hz", "candidate_hz")):
            features[name] = summarize(data[key][selected], cumulative=False)
    with np.load(checked(feature["features"]), allow_pickle=False) as data:
        selected = np.searchsorted(data["index"], indices)
        np.testing.assert_array_equal(data["index"][selected], indices)
        for name, key in (("original_Conv3", "reference_coarse"), ("regional_Conv3", "regional_coarse")):
            features[name] = summarize(data[key][selected].reshape(len(indices), 30, 3600), cumulative=True)
    shuffle = permutations(list(blocks.values()), len(indices))
    np.testing.assert_array_equal(cells[shuffle], np.broadcast_to(cells, shuffle.shape))
    np.testing.assert_array_equal(groups[shuffle], np.broadcast_to(groups, shuffle.shape))
    return indices, rows, labels, noise, cells, groups, shuffle, features


def fractions(task, protocol, samples):
    k = int(task[0])
    allowed = {(row["source_id"], row["noise_level"]): (i, row["label"]) for i, row in enumerate(samples)}
    source_ids = {source for source, _ in allowed}
    original = protocol["dataset"]
    require(bind(original["trials_path"])["sha256"] == original["trials_sha256"], "Human observations changed")
    counts = np.zeros((len(samples), k), dtype=np.int64)
    observations = np.zeros(len(samples), dtype=np.int64)
    people = set()
    with Path(original["trials_path"]).open(encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            if raw["task"] != task or raw["source_id"] not in source_ids:
                continue
            index, label = allowed[raw["source_id"], float(raw["noise_level"])]
            require(int(raw["true_label_vision"]) == label, "Human source label differs")
            identity = raw["subject_id"], index
            require(identity not in people, "Repeated person and stimulus observation")
            people.add(identity)
            observations[index] += 1
            if endpoint_valid(raw, "choice"):
                choice = int(raw["choice_vision"])
                require(0 <= choice < k, "Invalid human response option")
                counts[index, choice] += 1
    require(np.all(observations == 20) and np.all(counts.sum(axis=1) == 20), "Original 20 observed choices per image required")
    return counts / observations[:, None]


def predict(targets, features, groups, cells, noise):
    predictions = {arm: np.empty_like(targets) for arm in ARMS}
    for fold in range(FOLDS):
        fit, test = groups != fold, groups == fold
        y = targets[:, fit].transpose(1, 0, 2).reshape(int(fit.sum()), -1)
        shape = (int(test.sum()), len(targets), targets.shape[-1])
        for arm, level in (("noise_only", noise), ("class_noise", cells)):
            predictions[arm][:, test] = averages(y, level, fit, test).reshape(shape).transpose(1, 0, 2)
        fit_means = averages(y, cells, fit, fit)
        test_means = averages(y, cells, fit, test)
        centered = y - fit_means
        for arm in ARMS[2:]:
            gram, cross = kernel(features[arm], fit, test)
            system = gram + np.eye(len(gram))
            dual = solve(system, centered, assume_a="pos")
            np.testing.assert_allclose(system @ dual[:, :targets.shape[-1]], centered[:, :targets.shape[-1]],
                                       atol=1e-10, rtol=0.)
            estimate = (test_means + cross @ dual).reshape(shape).transpose(1, 0, 2)
            predictions[arm][:, test] = simplex(estimate)
    return predictions


def evaluate(task, labels, noise, groups, targets, predictions):
    k = int(task[0])
    indicator = np.eye(k, dtype=bool)[labels]
    correct = (targets * indicator).sum(axis=2)
    wrong = np.where(indicator, 0., targets)
    mass = wrong.sum(axis=2, keepdims=True)
    empirical = np.divide(wrong, mass, where=mass > 0., out=np.zeros_like(wrong))
    errors, accuracy = {}, {}
    for arm, p in predictions.items():
        alternative = np.where(indicator, 0., p)
        weight = alternative.sum(axis=2, keepdims=True)
        conditional = np.divide(alternative, weight, where=weight > EPS,
                                out=np.broadcast_to(~indicator / (k-1), p.shape).copy())
        errors[arm] = (conditional - empirical)**2 * mass
        accuracy[arm] = ((p * indicator).sum(axis=2) - correct)**2

    scopes = {}
    for scope, mask in (("pooled", np.ones(len(labels), dtype=bool)), *[(f"group_{i}", groups == i) for i in range(FOLDS)],
                        ("easy_68", noise == .68), ("easy_74", noise == .74)):
        denominator = mass[0, mask].sum()
        require(denominator > 0, "Missing human wrong choices in a registered probe scope")
        scopes[scope] = dict(wrong_option_Brier={arm: float(v[0, mask].sum()/denominator) for arm, v in errors.items()},
                             accuracy_Brier={arm: float(v[0, mask].mean()) for arm, v in accuracy.items()})
    focal = []
    for label, answer in FOCAL[task]:
        use = (labels == label) & (noise == .92)
        denom = mass[0, use].sum()
        require(denom > 0, "Missing human wrong choices in focal cell")
        focal.append(dict(label=label, answer=answer,
                          wrong_option_Brier={arm: float(v[0, use, answer].sum()/denom) for arm, v in errors.items()}))
    errors_per_draw = {arm: v.sum(axis=(1, 2))/mass.sum(axis=(1, 2)) for arm, v in errors.items()}
    candidate = "regional_Conv3"
    gain = np.minimum.reduce([errors_per_draw[arm] for arm in CONTROLS]) - errors_per_draw[candidate]
    tail = float(np.count_nonzero(gain >= gain[0] - 1e-15)/len(gain))

    def improves(values):
        return values[candidate] < min(values[arm] for arm in CONTROLS) - EPS

    gates = {name: improves(row["wrong_option_Brier"]) for name, row in scopes.items() if not name.startswith("easy")}
    for name in ("easy_68", "easy_74"):
        values = scopes[name]["accuracy_Brier"]
        gates[name] = values[candidate] <= min(values["original_Conv3"], values["reference_Hz"]) + EPS
    gates["focal"] = all(improves(row["wrong_option_Brier"]) for row in focal)
    gates["whole_source_permutation"] = tail <= .025
    return dict(scopes=scopes, focal=focal, regional_vs_best_comparator_gain=float(gain[0]), permutation_p=tail,
                gates=gates, supports_connector_followup=all(gates.values()))


def run(execution_path, output):
    wall, cpu = perf_counter(), process_time()
    er = bind(execution_path)
    execution = read(checked(er))
    panel_ref = execution["panel"]
    panel = read(checked(panel_ref))
    protocol = read(checked(panel["protocol"]))
    require(execution["status"] == "paired_native_screen_no_candidates_qualified"
            and all(not row["screen_qualified"] for row in execution["native_screen"].values()), "Use only after exact screen rejection")
    output = output.resolve()
    require(output.parent == OUT.resolve() and not output.exists(), "Use a fresh Goal47 diagnostic report")
    lock_path = output.with_name(output.stem+"_registration.json")
    rate_refs = {task: row["rates"] for task, row in execution["regional_extraction_corrected"]["verified"].items()}
    seal = save_new(lock_path, dict(schema="goal47_grouped_spike_signal_registration_v1", status="locked_before_probe_target_analysis",
        execution=er, panel=panel_ref, rate_receipts=rate_refs, source=bind(__file__), policy=POLICY,
        human_outcomes_for_probe_opened=False, recorded_at=now()))
    with reserve(WORK/"cpu_fit_slots",timeout=30), threadpool_limits(limits=1):
        results = {}
        for task, rate_ref in rate_refs.items():
            indices, samples, labels, noise, cells, groups, shuffle, features = arrays(task, panel, rate_ref)
            y = fractions(task, protocol, samples)
            targets = y[shuffle]
            predicted = predict(targets, features, groups, cells, noise)
            results[task] = dict(images=len(indices), human_choices=len(indices)*20, permuted_draws=len(shuffle)-1,
                                 **evaluate(task, labels, noise, groups, targets, predicted))
    return save_new(output, dict(schema="goal47_grouped_spike_signal_probe_v1", status="verified_train_diagnostic",
        registration=seal, tasks=results, human_confirmation_rows_opened=False, outer_held_rows_opened=False,
        new_native_paths=0, new_connector_weights=0, process_seconds=process_time()-cpu,
        wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--execution", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.execution, args.output))
