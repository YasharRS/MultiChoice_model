"""Probe paired changes in wrong-option evidence on Goal47 discovery sources."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from time import perf_counter, process_time

from tools import prepare_goal47_regional_rates as locked

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from bridge.cumulative_kernel import anchored_features, frequencies, project_prefixes
from tools.audit_goal39_image_choice_localization import permutations
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.probe_goal47_grouped_spike_signal import fractions
from tools.score_goal46_conv3_spatial import averages, kernel
from tools.score_goal47_direct_choices import FOCAL


PANEL = dict(path=str(locked.OUT / "panel_01.json"), sha256=locked.PANEL_SHA256)
OUT = locked.WORK / "pooled_human_fit_20261113_v48"
PLAN = OUT / "paired_noise_rival_probe_registration_01.json"
REPORT = OUT / "paired_noise_rival_probe_01.json"
CLOSURE = locked.ROOT / "research/GOAL47_EXECUTION_20261113.json"
DISCOVERY_ROOT = locked.WORK / "conv3_wang_joint_fit_20261113_01"
DISCOVERY_PATHS = {
    "3class": DISCOVERY_ROOT / "3class_connector_registration.json",
    "4class": DISCOVERY_ROOT / "k4_choice_distribution_01/registration.json",
}
EXPECTED = {"3class": 240, "4class": 320}
STAGES = ("regional_Conv3", "frozen_RFF", "sensory_Hz")
CONTROLS = ("class_transition", "sensory_Hz")
WINDOW_TICKS = 2500
TOL = 1e-12

DESIGN = dict(
    scope="Original source_0 discovery only, disjoint from both locked screens and outer held sources. "
          "Keep the four adjacent noise-mask pairs from each grouped source.",
    endpoint="For each wrong option, subtract the mean frequency of all wrong options from its observed "
             "unconditional frequency. Predict high-minus-low change in that contrast. Both members and all "
             "20 choices enter the diagnostic. No artificial response when either mask has zero errors.",
    predictors="For the same pair, difference the duration-weighted first 250 ms of cumulative first-spike "
               "regional counts, fixed zero-anchored RFF, or exact Poisson input Hz. A class/transition mean "
               "uses complementary discovery only. Feature residuals and RMS, outputs and ridge=1 fit in "
               "the complementary source groups. Ground-truth class defines diagnostic scores only.",
    evaluation="Wrong-option mean squared change error pooled, by group and for each registered .86-to-.92 "
               "focal direction. Compare to both class/transition and exact protected rates. Whole-source "
               "permutations preserve the five ordered masks, class and inner fold. Holm across two feature "
               "stages and two tasks. Require lower error against both controls in every scope and adjusted "
               "tail at most .05 to justify a separate physical connector proposal.",
    limitations="Previous t11 rate weights used source_0 human TRAIN and are a descriptive comparator. "
                "Paired masks are two different stimuli, not an intervention on noise strength alone. "
                "All contrast and class conditioning are diagnostic. Deployment would receive one image "
                "at a time, with neither its true label nor a response to a sibling mask.",
)


def discovery_scope(task, panel, protocol):
    part = panel["tasks"][task]
    scope = protocol["tasks"][task]["folds"]["source"][0]
    reserved = set(part["screen_sources"]) | set(part["confirm_sources"])
    train = set(scope["train_ids"])
    locked.require(part["train_signature"] == scope["train_signature"] and reserved <= train
                   and not train.intersection(scope["validation_ids"]), "Original training scope differs")
    rows = sorted((row for row in locked.read(locked.checked(part["fixture"]))["rows"]
                   if row["source_id"] in train - reserved), key=lambda row: row["index"])
    proof = locked.bind(DISCOVERY_PATHS[task])
    folds = locked.read(locked.checked(proof))["discovery_sources_by_fold"]
    locked.require(len(rows) == EXPECTED[task] and {r["source_id"] for r in rows} == set(folds) == train - reserved
                   and set(folds.values()) == {0, 1, 2}, "Original discovery grouping differs")
    return rows, folds


def registration():
    current = locked.read(CLOSURE)
    reference = current["k4_matched_input_total"]["terminal_review"]["focal_paired_replay"]
    paired = locked.read(locked.checked(reference))
    locked.require(current["panel"] == PANEL and not paired["qualifies_for_disjoint_R3"]
                   and not paired["held_outcomes_read"], "Require the verified same-image negative screen")
    return dict(
        schema="goal47_paired_noise_rival_probe_v1", status="registered_before_probe_targets",
        source=locked.bind(__file__), panel=PANEL, paired_W0_review=reference,
        prior_grouped_report=current["grouped_train_probe"], expected_images=EXPECTED,
        discovery_folds={task: locked.bind(path) for task, path in DISCOVERY_PATHS.items()},
        pretarget_definition=DESIGN, held_outcomes_allowed=False, screen_outcomes_allowed=False,
    )


def visual_stages(task, panel, rows):
    inputs = locked.task_inputs(task, locked.checked(PANEL))
    identity = inputs["identity"]
    checkpoint = identity["checkpoint_sha256"]
    cache_ref = dict(
        path=str(locked.WORK / "iterative_human_fit/20261031t201300z" /
                 f"frozen_case_analysis_{task}/verified/comparison.json"),
        sha256=locked.VISUAL_CACHE_HASHES[task])
    cache = locked.load_case(locked.checked(cache_ref), "trained", "test_noisy", "regional_sum")
    locked.require(cache["provenance"]["checkpoint_sha256"] == checkpoint
                   and cache["classes"] == identity["classes"], "Frozen spike geometry changed")
    ids = np.array([row["index"] for row in rows])
    fields = ("source_id", "label", "noise_level")
    for i, row in zip(ids, rows, strict=True):
        locked.require(all(cache["rows"][i][key] == inputs["rows"][i][key] == row[key] for key in fields)
                       and cache["rows"][i]["input"]["image_sha256"] == row["jpeg_sha256"],
                       "Original JPEG, source, class or mask differs")
    edges = locked.TICKS
    duration = np.clip(edges[0] + WINDOW_TICKS - edges[:-1], 0, np.diff(edges))
    locked.require(duration.sum() == WINDOW_TICKS, "The reference sensory clock differs")
    n_bins = int(np.count_nonzero(duration))
    widths = duration[:n_bins] / WINDOW_TICKS
    sparse = cache["matrices"]["times"]
    raw = np.zeros((len(ids), sparse.shape[1]), dtype=np.float64)
    for time, weight in enumerate(widths[::-1].cumsum()[::-1]):
        raw += weight * sparse[ids * 30 + time].toarray()
    model = inputs["model"]
    omega = frequencies(len(model.inverse_rms), model.weights.shape[0] // 2, model.seed)
    projected = project_prefixes(sparse, ids, model.inverse_rms, omega, range(1, n_bins + 1))
    phi = anchored_features(projected, model.gamma)
    rebuilt = locked.rates(np.maximum(phi @ model.weights, 0.), inputs["gain"], inputs["contrast"])
    capsule_path = locked.checked(identity["capsule"])
    capsule = locked.load_capsule(capsule_path.parent, identity["capsule"]["sha256"], task, checkpoint)
    original = capsule.arrays[inputs["case"]]["test_noisy"][ids, :n_bins]
    hz = locked.rates(original, inputs["gain"], inputs["contrast"])
    np.testing.assert_allclose(rebuilt, hz, atol=locked.HZ_TOLERANCE, rtol=0.)
    stages = dict(zip(STAGES, (raw, widths @ phi, widths @ hz), strict=True))
    return stages, dict(visual=cache_ref, identity=identity, early_bin_widths_ticks=duration[:n_bins].tolist(),
                        matched_JPEGs=len(ids), max_reference_replay_Hz=float(np.max(np.abs(rebuilt - hz))))


def partition(task, panel, protocol, rows, fold_ids):
    labels = np.array([row["label"] for row in rows])
    noises = np.array([row["noise_level"] for row in rows])
    groups = np.array([fold_ids[row["source_id"]] for row in rows])
    sources = np.array([row["source_id"] for row in rows])
    by_cell = defaultdict(list)
    profiles = []
    for source in sorted(fold_ids):
        ids = np.flatnonzero(sources == source)
        profile = ids[np.argsort(noises[ids])]
        locked.require(noises[profile].tolist() == panel["noise_levels"] and len(set(labels[ids])) == 1,
                       "Adjacent pairs require all five masks of one source and class")
        profiles.append(profile)
        by_cell[labels[ids[0]], fold_ids[source]].append(profile)
    shuffled = permutations(list(by_cell.values()), len(rows))
    for field in (labels, noises, groups):
        np.testing.assert_array_equal(field[shuffled], np.broadcast_to(field, shuffled.shape))
    matrix = np.stack(profiles)
    lower, higher = matrix[:, :-1].ravel(), matrix[:, 1:].ravel()
    np.testing.assert_array_equal(sources[lower], sources[higher])
    cells = labels[higher] * 4 + np.tile(np.arange(4), len(matrix))
    own = protocol["tasks"][task]["folds"]["source"][0]
    reserved = set(panel["tasks"][task]["screen_sources"]) | set(panel["tasks"][task]["confirm_sources"])
    locked.require(set(sources) == set(own["train_ids"]) - reserved
                   and not set(sources).intersection(own["validation_ids"]), "Original discovery support changed")
    return lower, higher, labels, noises, groups, cells, shuffled


def wrong_contrast(human, labels):
    alternative = ~np.eye(human.shape[-1], dtype=bool)[labels]
    wrong = np.where(alternative, human, 0.)
    output = np.where(alternative, wrong - wrong.sum(axis=-1, keepdims=True) / (human.shape[-1] - 1), 0.)
    np.testing.assert_allclose(output.sum(axis=-1), 0., atol=TOL, rtol=0.)
    return output


def predict(task, y, features, cells, groups, labels):
    estimates = {arm: np.empty_like(y) for arm in ("class_transition", *STAGES)}
    checks = []
    for group in np.unique(groups):
        fit, test = groups != group, groups == group
        fit_target = y[:, fit].transpose(1, 0, 2).reshape(fit.sum(), -1)
        test_shape = (test.sum(), y.shape[0], y.shape[2])
        mean = averages(fit_target, cells, fit, test)
        estimates["class_transition"][:, test] = mean.reshape(test_shape).transpose(1, 0, 2)
        residual = fit_target - averages(fit_target, cells, fit, fit)
        other = ~np.eye(int(task[0]), dtype=bool)[labels[test]]
        for name, x in features.items():
            centered = x.copy()
            centered[fit] -= averages(x[fit], cells, fit, fit)
            centered[test] -= averages(x[fit], cells, fit, test)
            gram, cross = kernel(centered, fit, test)
            gram.flat[::len(gram)+1] += 1.
            weights = solve(gram, residual, assume_a="pos")
            error = float(np.max(np.abs(gram @ weights[:, :y.shape[-1]] - residual[:, :y.shape[-1]])))
            locked.require(error <= 1e-10, "Ridge replay does not satisfy the normal equations")
            value = (cross @ weights).reshape(test_shape).transpose(1, 0, 2)
            valid = np.where(other, value, 0.)
            centered_prediction = np.where(other, valid - valid.sum(axis=-1, keepdims=True)/(y.shape[2]-1), 0.)
            estimates[name][:, test] = estimates["class_transition"][:, test] + centered_prediction
            checks.append(dict(source_group=int(group), stage=name, normal_equation_max_error=error))
    return estimates, checks


def score(task, y, predicted, labels, noises, groups):
    err = {name: (value-y)**2 for name, value in predicted.items()}
    k = int(task[0])
    scopes = {"pooled": np.ones(len(labels), dtype=bool),
              **{f"source_{i}": groups == i for i in np.unique(groups)}}
    measurements = {scope: {name: float(array[0, mask].sum()/(mask.sum()*(k-1)))
                            for name, array in err.items()} for scope, mask in scopes.items()}
    focal = {}
    for label, rival in FOCAL[task]:
        mask = (labels == label) & (noises == .92)
        focal[f"{label}_to_{rival}"] = dict(pairs=int(mask.sum()),
            change_error={name: float(array[0, mask, rival].mean()) for name, array in err.items()})
    control = np.minimum.reduce([err[name].sum(axis=(1, 2))/(len(labels)*(k-1)) for name in CONTROLS])
    result = {}
    for name in STAGES[:2]:
        gain = control - err[name].sum(axis=(1, 2))/(len(labels)*(k-1))
        result[name] = dict(
            gain=float(gain[0]), paired_profile_shuffle_tail=float(np.mean(gain >= gain[0] - TOL)),
            guards={scope: values[name] < min(values[a] for a in CONTROLS) - TOL
                    for scope, values in (measurements | {f"focal_{key}": row["change_error"]
                                                        for key, row in focal.items()}).items()})
    return dict(change_error=measurements, focal_changes=focal, candidates=result)


def run_task(task, panel, protocol, lock_ref):
    rows, folds = discovery_scope(task, panel, protocol)
    stages, evidence = visual_stages(task, panel, rows)
    low, high, labels, noises, groups, cells, shuffled = partition(task, panel, protocol, rows, folds)
    features = {name: value[high]-value[low] for name, value in stages.items()}
    before = save_new(OUT / f"paired_noise_rival_probe_{task}_pretarget_01.json",
        dict(registration=lock_ref, task=task, inputs=evidence,
             feature_digests={name: sha256(value.tobytes()).hexdigest() for name, value in features.items()},
             shuffled_source_masks=sha256(shuffled.tobytes()).hexdigest(), images=len(rows), pairs=len(low),
             original_source_ids=len(folds), targets_opened=False, recorded_at=now()))
    human = fractions(task, protocol, rows)
    contrast = wrong_contrast(human[shuffled], labels)
    y = contrast[:, high] - contrast[:, low]
    estimates, checks = predict(task, y, features, cells, groups[high], labels[high])
    return dict(pretarget=before, images=len(rows), human_choices=20*len(rows), adjacent_pairs=len(low),
                shuffled_profiles=len(shuffled)-1,
                both_pair_members_have_human_errors=int(np.count_nonzero(
                    (human[low, labels[low]] < 1.) & (human[high, labels[high]] < 1.))),
                ridge_checks=checks, **score(task, y, estimates, labels[high], noises[high], groups[high]))


def run(digest):
    lock_ref = locked.bind(PLAN)
    lock = locked.read(locked.checked(lock_ref))
    locked.require(lock_ref["sha256"] == digest and lock == (registration() | {"recorded_at": lock["recorded_at"]})
                   and not REPORT.exists(), "Use the unchanged prospective plan")
    panel = locked.read(locked.checked(PANEL))
    protocol = locked.read(locked.checked(panel["protocol"]))
    start, wall = process_time(), perf_counter()
    try:
        with reserve(locked.WORK / "cpu_fit_slots", timeout=60), threadpool_limits(limits=1):
            results = {}
            for task in EXPECTED:
                print(f"Auditing {task} discovery stimulus pairs", flush=True)
                results[task] = run_task(task, panel, protocol, lock_ref)
        candidates = [row for result in results.values() for row in result["candidates"].values()]
        running = 0.
        for index, row in enumerate(sorted(candidates, key=lambda row: row["paired_profile_shuffle_tail"])):
            running = max(running, min(1., (len(candidates)-index)*row["paired_profile_shuffle_tail"]))
            row["holm_p"] = running
            row["supports_physical_connector_proposal"] = bool(running <= .05 and all(row["guards"].values()))
        record = dict(status="completed_grouped_discovery_probe", tasks=results)
    except Exception as error:
        save_new(REPORT, dict(registration=lock_ref, status="execution_failed", error_type=type(error).__name__,
                              error=str(error), held_outcomes_read=False, recorded_at=now(),
                              process_seconds=process_time()-start, wall_seconds=perf_counter()-wall))
        raise
    return save_new(REPORT, dict(registration=lock_ref, **record, held_outcomes_read=False,
                                screen_or_confirmation_outcomes_read=False, model_promoted=False,
                                new_native_paths=0, recorded_at=now(), process_seconds=process_time()-start,
                                wall_seconds=perf_counter()-wall))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("register")
    sub.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "register":
        print(save_new(PLAN, registration() | {"recorded_at": now()}))
    else:
        print(run(args.sha256))
