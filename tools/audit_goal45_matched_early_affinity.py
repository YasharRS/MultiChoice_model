"""Compare one causal diagnostic across exact archived visual and sensory stages."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal40_k4_conv2_layer_signal as k4_layer
from tools import audit_goal40_k4_reservoir_input_scope as k4_sensory
from tools import audit_goal41_k4_conv2_early_leader_reliability as k4_anchor
from tools import audit_goal45_k3_image_only_snn_difficulty as difficulty
from tools import audit_goal45_k3_s1_image_difficulty as s1
from tools import audit_goal45_k4_visual_rival_affinity as affinity
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require

import numpy as np
from threadpoolctl import threadpool_limits


OUT = affinity.OUT
OWNED = s1.OWNED
SCHEMA = "goal45_matched_early_layer_and_sensory_affinity_v1"
BINS, REGIONS, EPS = 5, 3600, 1e-12
NAMES = {"3class": ("S1_count", "Conv3", "t11_Hz"), "4class": ("Conv2", "Conv3", "W0_Hz")}
DIRECTIONS = {"3class": ((0, 1, "cow_to_dog"),), "4class": ((2, 3, "cup_to_pear"), (3, 2, "pear_to_cup"))}


def paths(task):
    tag = "K" + task[0] + "_matched_early_affinity"
    return [OUT / (tag + ending) for ending in ("_registration_01.json", "_pretarget_01.json",
                                               "_features_01.npz", "_01.json")]


def fixed(path, digest):
    ref = bind(path)
    require(ref["sha256"] == digest, "Archived diagnostic changed: " + Path(path).name)
    return ref


def registration(task):
    visual_ref = fixed(affinity.REPORT, "ad859047697492f2983b924e1b2d031c2bf378f8fdfc19c64429d3edf076e5b6")
    visual = read(checked(visual_ref))
    require(visual["result"]["supports_spike_cue"] and not visual["held_outcomes_read"],
            "The fixed visual geometry comparator must first pass")
    if task == "3class":
        reference = fixed(s1.REPORT, "02789c938bed7ed64e8ef5d41bceb3275dc223c113ef1b9790e7e96f71d070c6")
        previous = read(checked(reference))
        prior = read(checked(previous["registration"]))
        require(not previous["held_outcomes_read"] and not previous["results"]["count"]["source_stable_gain"],
                "Use the earlier whole-S1 reliability screen")
        refs = dict(prior=reference, S1_bank=prior["bank"], behavior=OWNED.inputs())
    else:
        reference = fixed(k4_anchor.PRIOR, k4_anchor.PRIOR_SHA)
        previous = read(checked(reference))
        require(not previous["held_outcomes_read"] and previous["verified_Conv2_bank"]["sha256"] == k4_anchor.BANK_SHA,
                "Use the one verified protected K4 Conv2 bank")
        refs = dict(prior=reference, layer_lock=previous["registration"], Conv2_bank=previous["verified_Conv2_bank"],
                    visual_comparator=visual_ref, visual_plan=visual["registration"])
    return dict(schema=SCHEMA, status="locked_before_matched_early_outcome_score", task=task, context="source_0",
                helpers=[bind(p) for p in (__file__, affinity.__file__, s1.__file__, OWNED.__file__,
                                           difficulty.__file__, k4_layer.__file__, k4_sensory.__file__)],
                inputs=refs, prefix=[0, BINS], simulation_clock_ms=[50., 216.7], stages=list(NAMES[task]),
                features="Use only the first five completed bins. Compare duration-weighted cumulative Conv2 and "
                         "Conv3 regional events in K4 with the exact delivered mean Hz. K3 S1 uses counts "
                         "of the first events in the same interval and compares early Conv3 and delivered Hz. "
                         "The S1 summary and regional epoch operators retain their archived definitions.",
                wrong_alternatives="Same .68 visual-label centroids and complementary class/noise affinity centering "
                                   "as the external positive comparator. Fit one nonnegative conditional tilt per "
                                   "complement and refit the original 499 whole-source profile shuffles. "
                                   "True class is an analytic condition and cannot be a sensory input.",
                difficulty="K3 only: the same label-blind Ridge1 correct-frequency diagnostic on each early stage, "
                           "with original class/noise and no-image controls. Separate from wrong-choice identity.",
                controls="Class/noise wrong-frequency and diagnostic no-image noise-only controls from the same "
                         "complementary sources. Report easy strata separately. Adjust within each endpoint across "
                         "the two pre-connector arms. Fixed t11 and W0 sensory views are descriptive.",
                followup="Directional association requires all three source groups, adjusted p <= .05, pooled "
                         "gain against both controls and positive registered focal gains. A pass only authorizes "
                         "a separate label-blind physical proposal. No held outcomes or new native paths.",
                raw_human_rows_allowed=False, held_outcomes_allowed=False, native_or_gpu_allowed=False)


def k3_inputs(refs):
    source = refs["behavior"]
    samples, ids, folds = OWNED.scope_metadata(source)
    labels, noise, cells, groups, shuffles = OWNED.group_rows(samples, ids)
    hz, lengths = OWNED.baseline_features(source["frozen_t11_rates"], samples, ids)
    raw, _ = OWNED.raw_conv3(source["frozen_raw_Conv3"], samples, ids, lengths)
    cues, _ = s1.s1.read_bank(refs["S1_bank"], ids)
    np.testing.assert_allclose(1000. * lengths[:BINS].sum(), 166.7, rtol=0., atol=1e-10)
    features = dict(S1_count=cues[:, 1, :18], Conv3=raw[:, :REGIONS], t11_Hz=hz[:, :3])
    return ids, labels, noise, cells, groups, shuffles, features, folds


def k4_inputs(refs):
    lock = read(checked(refs["layer_lock"]))
    bank, bank_ref, model = k4_layer.reviewed_bank(Path(refs["Conv2_bank"]["path"]), k4_anchor.BANK_SHA,
                                                 refs["layer_lock"], lock)
    require(bank_ref == refs["Conv2_bank"] and bank["epochs"][0] == [0, BINS], "Wrong verified Conv2 epoch")
    cache, frozen_rows, metadata, samples, ids, lengths, protocol, _, _ = k4_layer.source_plan(lock, model)
    labels, noise, cells, groups, _, shuffles = k4_layer.partition(samples, ids, protocol)
    conv2 = k4_layer.exact_conv2(bank, frozen_rows, ids)[:, :REGIONS].astype(np.float64)
    conv3 = k4_layer.frozen_conv3(cache, frozen_rows, ids, lengths)[:, :REGIONS]
    inspection = read(checked(metadata["source_inspection"]))
    evidence, gain, presented, index, ticks = k4_sensory.frozen_inputs(inspection, protocol)
    require(presented == samples and ticks[0] == 500 and ticks[BINS] == 2167,
            "Exact visual clock or stimulus order differs")
    np.testing.assert_array_equal(index, ids)
    hz = np.average(evidence[ids, :BINS] * gain, axis=1, weights=lengths[:BINS])
    external_plan = read(checked(refs["visual_plan"]))
    eids, elabels, enoise, ecells, egroups, eshuffle, escores, _ = affinity.visual_design(external_plan)
    for a, b in zip((ids, labels, noise, cells, groups, shuffles), (eids, elabels, enoise, ecells, egroups, eshuffle), strict=True):
        np.testing.assert_array_equal(a, b)
    features = dict(Conv2=conv2, Conv3=conv3, W0_Hz=hz)
    return np.asarray(ids), labels, noise, cells, groups, shuffles, features, dict(
        targets=metadata["targets"], external_scores=escores)


def own_k4_targets(ref, ids, groups):
    with np.load(checked(ref), allow_pickle=False) as stored:
        full, train, valid = (stored[key] for key in ("full", "inner_train", "inner_valid"))
    require(full.shape == (720, 4) and train.shape == valid.shape == (3, 720, 4), "Invalid sealed K4 counts")
    np.testing.assert_array_equal(np.flatnonzero(full.sum(1)), ids)
    counts = np.rint(full[ids] * 11200).astype(np.int64)
    np.testing.assert_allclose(full[ids], counts / 11200., atol=EPS, rtol=0.)
    np.testing.assert_array_equal(counts.sum(axis=1), 20)
    require(counts.min() >= 0 and counts.sum() == 11200, "Original K4 TRAIN aggregate count changed")
    for group in range(3):
        for array, mask in ((train, groups != group), (valid, groups == group)):
            np.testing.assert_array_equal(np.flatnonzero(array[group].sum(1)), ids[mask])
            local = array[group, ids[mask]]
            np.testing.assert_allclose(local / local.sum(1, keepdims=True), counts[mask] / 20., atol=EPS, rtol=0.)
    return counts / 20.


def class_scores(features, labels, noise, cells, groups):
    require(features.ndim == 2 and len(features) == len(labels) and np.isfinite(features).all()
            and (features >= 0.).all(), "Invalid archived feature matrix")
    k = len(set(labels))
    rival = ~np.eye(k, dtype=bool)[labels]
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    unit = np.divide(features, norm, out=np.zeros_like(features), where=norm > 0.)
    scores = np.empty((3, len(labels), k))
    for group in range(3):
        fit = groups != group
        centers = np.stack([unit[fit & (noise == .68) & (labels == i)].mean(axis=0) for i in range(k)])
        length = np.linalg.norm(centers, axis=1, keepdims=True)
        require((length > 0.).all(), "A complementary template has no activity")
        current = unit @ (centers / length).T
        for cell in np.unique(cells):
            rows = cells == cell
            current[rows] -= current[rows & fit].mean(axis=0)
        # No synthetic directional cue for an actually silent feature row.
        scores[group] = np.where(rival & (norm > 0.), current, 0.)
    return scores, rival, int(np.count_nonzero(norm == 0.))


def conditional_probabilities(y, score, rival, cells, groups):
    wrong_y = y * rival
    base, predicted = np.empty_like(y), np.empty_like(y)
    slopes = []
    ncells = len(np.unique(cells))
    uniform = np.stack([rival[np.flatnonzero(cells == i)[0]] / (y.shape[-1] - 1) for i in range(ncells)])
    for group in range(3):
        fit, check = groups != group, groups == group
        sums = np.stack([wrong_y[:, fit & (cells == i)].sum(axis=1) for i in range(ncells)], axis=1)
        mass = sums.sum(axis=2, keepdims=True)
        prior = np.divide(sums, mass, out=np.broadcast_to(uniform, sums.shape).copy(), where=mass > 0.)
        slope = affinity.fit_slope(wrong_y[:, fit], prior[:, cells[fit]], score[group, fit])
        slopes.append(float(slope[0]))
        base[:, check] = prior[:, cells[check]]
        predicted[:, check] = affinity.tilt(base[:, check], score[group, check], slope)
    require(not predicted[:, ~rival].any() and np.allclose(predicted.sum(axis=2), 1.),
            "Invalid conditional wrong-choice support")
    return base, predicted, slopes


def wrong_loss(y, score, rival, cells, groups, labels, noise, directions):
    wrong_y = y * rival
    wrong = wrong_y.sum(axis=2)
    observed = np.divide(wrong_y, wrong[:, :, None], out=np.zeros_like(y), where=wrong[:, :, None] > 0.)
    base, predicted, slopes = conditional_probabilities(y, score, rival, cells, groups)
    old = (base - observed) ** 2 * wrong[:, :, None]
    new = (predicted - observed) ** 2 * wrong[:, :, None]
    gain = (old - new).sum(axis=(1, 2)) / wrong.sum(axis=1)
    no_image = s1.s1.noise_only_prediction(y[0], noise, groups)
    _, no_image_error, _ = OWNED.probe.losses(no_image[None], y[:1], labels)
    scopes = {"pooled": np.ones(len(noise), dtype=bool), "easy_68": noise == .68, "easy_74": noise == .74,
              **{f"group_{g}": groups == g for g in range(3)}}
    def loss(x, mask):
        return float(x[mask].sum() / wrong[0, mask].sum())

    losses = {name: dict(class_noise=loss(old[0], mask), candidate=loss(new[0], mask),
                         noise_only=loss(no_image_error[0], mask)) for name, mask in scopes.items()}
    focal = {}
    for label, alternate, name in directions:
        mask = (labels == label) & (noise == .92)
        baseline, candidate = (loss(x[0, :, alternate], mask) for x in (old, new))
        focal[name] = dict(class_noise=baseline, candidate=candidate, gain=baseline - candidate)
    tail = float((1 + np.count_nonzero(gain[1:] >= gain[0] - 1e-15)) / len(gain))
    return dict(losses=losses, focal=focal, slope=slopes, pooled_gain=float(gain[0]), shuffle_tail=tail)


def adjust(results, field, names):
    running = 0.
    for index, name in enumerate(sorted(names, key=lambda key: results[key][field])):
        row = results[name]
        running = max(running, min(1., (len(names) - index) * row[field]))
        row["holm_p"] = running


def run(task, digest):
    plan, pretarget, features_path, output = paths(task)
    ref = bind(plan)
    lock = read(checked(ref))
    require(ref["sha256"] == digest and lock == registration(task)
            and not any(path.exists() for path in (pretarget, features_path, output)), "Use the unchanged plan once")
    start, wall = process_time(), perf_counter()
    with reserve(OWNED.WORK / "cpu_fit_slots", timeout=60), threadpool_limits(limits=1):
        loader = k3_inputs if task == "3class" else k4_inputs
        ids, labels, noise, cells, groups, shuffles, features, auxiliary = loader(lock["inputs"])
        scores = {name: class_scores(values, labels, noise, cells, groups) for name, values in features.items()}
        require(tuple(scores) == NAMES[task], "Registered stage order changed")
        with features_path.open("xb") as stream:
            np.savez_compressed(stream, indices=ids, labels=labels, noise=noise, groups=groups,
                                **{name: row[0] for name, row in scores.items()})
        before = save_new(pretarget, dict(registration=ref, scores=bind(features_path),
            stage_arrays={key: OWNED.seal_array(value) for key, value in features.items()},
            shuffles=OWNED.seal_array(shuffles), silent_images={name: row[2] for name, row in scores.items()},
            ownTRAIN_choices_opened=False, recorded_at=now()))
        if task == "3class":
            human = OWNED.own_train_targets(lock["inputs"]["behavior"]["sealed_ownTRAIN_counts"], ids, groups, auxiliary)
        else:
            human = own_k4_targets(auxiliary["targets"], ids, groups)
        y = human[shuffles]
        wrong = {name: wrong_loss(y, score, rival, cells, groups, labels, noise, DIRECTIONS[task])
                 for name, (score, rival, _) in scores.items()}
        adjust(wrong, "shuffle_tail", NAMES[task][:2])
        for name in NAMES[task][:2]:
            row = wrong[name]
            row["stable_directional_signal"] = (row["holm_p"] <= .05
                and all(row["losses"][key]["candidate"] < min(row["losses"][key]["class_noise"],
                                                           row["losses"][key]["noise_only"]) - EPS
                        for key in ("pooled", "group_0", "group_1", "group_2"))
                and all(focal["gain"] > EPS for focal in row["focal"].values()))
        if task == "3class":
            correct = human[np.arange(len(ids)), labels][shuffles]
            reliability = {name: difficulty.score(x, correct, noise, cells, groups) for name, x in features.items()}
            adjust(reliability, "source_shuffle_tail", NAMES[task][:2])
            for name in NAMES[task][:2]:
                row = reliability[name]
                row["stable_correct_frequency_signal"] = row["holm_p"] <= .05 and all(row["guards"].values())
            replay = None
        else:
            rival = scores["Conv3"][1]
            replay = wrong_loss(y, auxiliary["external_scores"], rival, cells, groups, labels, noise, DIRECTIONS[task])
            old = read(checked(lock["inputs"]["visual_comparator"]))["result"]
            np.testing.assert_allclose([replay["losses"]["pooled"]["class_noise"], replay["losses"]["pooled"]["candidate"],
                                        replay["shuffle_tail"]], [old["baseline"], old["candidate"], old["grouped_shuffle_tail"]],
                                       atol=EPS, rtol=0.)
            reliability = None
    return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_matched_diagnostic_complete", task=task,
        registration=ref, pretarget=before, images=len(ids), observations=len(ids) * 20, wrong_alternative=wrong,
        correct_frequency=reliability, external_affinity_replay=replay, native_paths_added=0, fit_accepted=False,
        raw_human_rows_read=False, held_outcomes_read=False, actual_process_seconds=process_time()-start,
        wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(NAMES))
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("--digest")
    args = parser.parse_args()
    print(save_new(paths(args.task)[0], registration(args.task)) if args.action == "register" else run(args.task, args.digest))
