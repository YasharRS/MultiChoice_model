"""Test whether frozen spiking features can reconstruct visual rival geometry."""

from argparse import ArgumentParser
from time import perf_counter, process_time

from tools import audit_goal45_matched_early_affinity as matched
from tools import audit_goal45_k4_visual_rival_affinity as visual
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits


OUT = matched.OUT
PLAN = OUT / "K4_visual_affinity_transfer_registration_01.json"
PRETARGET = OUT / "K4_visual_affinity_transfer_inputs_01.json"
PREDICTIONS = OUT / "K4_visual_affinity_transfer_predictions_01.npz"
REPORT = OUT / "K4_visual_affinity_transfer_01.json"
SCHEMA = "goal45_K4_frozen_visual_affinity_transfer_v1"
STAGES = ("Conv2", "Conv3", "RFF", "W0_Hz")
RIDGE, EPS = 1., 1e-12


def registration():
    ref = matched.fixed(matched.paths("4class")[-1], "a814b317f7bd4ef7896793fb0f88a892101d160ebec73fbe53d5c310cd4d599d")
    previous = read(checked(ref))
    require(previous["status"] == "ownTRAIN_matched_diagnostic_complete" and not previous["held_outcomes_read"]
            and all(not previous["wrong_alternative"][name]["stable_directional_signal"] for name in ("Conv2", "Conv3")),
            "The direct spiking prototype transfer must first be insufficient")
    matched_plan = read(checked(previous["registration"]))
    teacher_plan = read(checked(matched_plan["inputs"]["visual_plan"]))
    provenance = read(checked(teacher_plan["original_localization"]))["tasks"]["4class"]["provenance"]
    require(provenance["feature_phi"]["sha256"] == visual.archive.PHI_SHA256
            and provenance["mapping"]["sha256"] == visual.archive.MAPPING_SHA256,
            "Exact protected causal RFF and W0 mapping required")
    return dict(schema=SCHEMA, status="locked_before_target_free_transfer_scores", task="4class", context="source_0",
                source=bind(__file__), matched=ref, matched_plan=previous["registration"],
                matched_source=bind(matched.__file__), external_visual_plan=matched_plan["inputs"]["visual_plan"],
                rff=provenance["feature_phi"], map=provenance["mapping"], inspection=provenance["source_inspection"],
                stages=list(STAGES), images=560, source_groups=3, prefix=[0, matched.BINS], alpha=RIDGE,
                target="Reconstruct all four label-derived CLIP class cosine affinities, minus their image mean. "
                       "Use the same frozen embeddings and complementary .68 template sources as the positive "
                       "external geometry. No human choice value, true class or noise enters the deployed regressor.",
                procedure="Fixed ridge1 with complementary TRAIN mean/RMS and active-dimension kernel divisor. "
                          "A single four-output head per stage and group applies to all images and noises. "
                          "Use the exact first-five-bin Conv2 and Conv3 regional epochs, duration-averaged causal RFF "
                          "and physical W0 rates. Refit all 499 original within-class/group whole-source shuffles.",
                evaluation="Assess relative affinity among wrong options (mean-zero across alternatives), only "
                           "using true class to define this target-free diagnostic. Compare original grouped "
                           "class/noise and noise-only teacher means and separately report both .92 rival coordinates. "
                           "Holm correction across the four stages. No human scores or fit-acceptance criterion here.",
                advance="Only a positive pooled/all-groups gain against both controls, both focal gains and adjusted "
                        "shuffle tail <= .05 supports a separate ownTRAIN behavior transfer test. No Wang dispatch.",
                human_outcomes_allowed=False, held_outcomes_allowed=False, native_or_gpu_allowed=False)


def teacher(lock, ids, labels, noise, groups):
    plan = read(checked(lock["external_visual_plan"]))
    with np.load(checked(plan["visual"]), allow_pickle=False) as data:
        for key, value in (("indices", ids), ("labels", labels), ("noise", noise)):
            np.testing.assert_array_equal(data[key], value)
        x = data["features"].astype(np.float64)
    require(x.shape == (560, 512) and np.isfinite(x).all(), "Frozen teacher features differ")
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., atol=2e-6, rtol=0.)
    scores = []
    for group in range(3):
        fit = groups != group
        templates = np.stack([x[fit & (noise == .68) & (labels == k)].mean(axis=0) for k in range(4)])
        norm = np.linalg.norm(templates, axis=1, keepdims=True)
        require((norm > 0.).all(), "Empty teacher template")
        cosines = x @ (templates / norm).T
        scores.append(cosines - cosines.mean(axis=1, keepdims=True))
    return np.asarray(scores)


def relative_rivals(values, rival):
    rival_mean = (values * rival).sum(axis=-1, keepdims=True) / 3.
    return np.where(rival, values - rival_mean, 0.)


def predict(x, y, fit, check):
    mean = x[fit].mean(axis=0)
    std = x[fit].std(axis=0)
    active = std > EPS
    require(active.any(), "All registered feature coordinates are constant")
    z = (x[:, active] - mean[active]) / (std[active] * np.sqrt(active.sum()))
    train, assess = z[fit], z[check]
    intercept = y[:, fit].mean(axis=1, keepdims=True)
    target = y[:, fit] - intercept
    gram = train @ train.T
    gram.flat[::len(train) + 1] += RIDGE
    columns = target.shape[-1]
    dual = solve(gram, target.transpose(1, 0, 2).reshape(len(train), -1), assume_a="pos")
    coef = train.T @ dual[:, :columns]
    residual = train.T @ (train @ coef - target[0]) + RIDGE * coef
    np.testing.assert_allclose(residual, 0., atol=1e-10, rtol=0.)
    estimated = (assess @ train.T) @ dual
    return estimated.reshape(len(assess), len(y), columns).transpose(1, 0, 2) + intercept, float(np.abs(residual).max())


def evaluate(features, targets, labels, noise, cells, groups, shuffles):
    n = len(labels)
    shape = (len(shuffles), n, 4)
    prediction, expected, class_noise, noise_only = (np.empty(shape) for _ in range(4))
    residuals = []
    for group in range(3):
        fit, check = groups != group, groups == group
        target = targets[group, shuffles]
        expected[:, check] = target[:, check]
        prediction[:, check], residual = predict(features, target, fit, check)
        residuals.append(residual)
        for base, metadata in ((class_noise, cells), (noise_only, noise)):
            for cell in np.unique(metadata):
                same = metadata == cell
                require((fit & same).any(), "Missing complementary teacher control cell")
                base[:, check & same] = target[:, fit & same].mean(axis=1, keepdims=True)
    rival = ~np.eye(4, dtype=bool)[labels]
    truth = relative_rivals(expected, rival)
    errors = [(relative_rivals(a, rival) - truth) ** 2 for a in (prediction, class_noise, noise_only)]
    scores = np.stack([error.sum(axis=-1) / 3. for error in errors], axis=-1)
    gains = scores.mean(axis=1)[:, 1:].min(axis=1) - scores.mean(axis=1)[:, 0]
    tail = float((1 + np.count_nonzero(gains[1:] >= gains[0] - 1e-15)) / len(gains))
    masks = dict(pooled=np.ones(n, dtype=bool), **{f"group_{i}": groups == i for i in range(3)})
    names = ("student", "class_noise", "noise_only")
    rows = {name: dict(zip(names, scores[0, mask].mean(0).tolist(), strict=True)) for name, mask in masks.items()}
    focal = {name: dict(zip(names, (float(e[0, (labels == label) & (noise == .92), alt].mean()) for e in errors), strict=True))
             for label, alt, name in matched.DIRECTIONS["4class"]}
    passed = all(row["student"] < min(row["class_noise"], row["noise_only"]) - EPS for row in (*rows.values(), *focal.values()))
    return dict(scores=rows, focal=focal, shuffle_tail=tail, gain=float(gains[0]), all_error_gates=passed,
                normal_equation_max_residual=residuals), prediction[0]


def run(digest):
    ref = bind(PLAN)
    lock = read(checked(ref))
    require(ref["sha256"] == digest and lock == registration()
            and not any(path.exists() for path in (PRETARGET, PREDICTIONS, REPORT)), "Use the unchanged registration once")
    start, wall = process_time(), perf_counter()
    match = read(checked(lock["matched_plan"]))
    with reserve(visual.archive.WORK / "cpu_fit_slots", timeout=60), threadpool_limits(limits=1):
        ids, labels, noise, cells, groups, shuffles, base, _ = matched.k4_inputs(match["inputs"])
        phi = np.load(checked(lock["rff"]), mmap_mode="r", allow_pickle=False)
        inspection = read(checked(lock["inspection"]))
        widths = np.asarray(inspection["features"]["lengths_s"][:matched.BINS])
        require(phi.shape == (720, 30, 256) and phi.dtype == np.float64
                and abs(widths.sum() - .1667) < 1e-10, "Original causal RFF clock or shape changed")
        phi = phi[ids, :matched.BINS]
        with np.load(checked(lock["map"]), allow_pickle=False) as data:
            head = data["weights"]
        gain = 283.06957658674565
        np.testing.assert_allclose(np.average(np.maximum(phi @ head, 0.) * gain, axis=1, weights=widths),
                                   base["W0_Hz"], atol=1e-9, rtol=1e-11)
        features = dict(Conv2=base["Conv2"], Conv3=base["Conv3"], RFF=np.average(phi, axis=1, weights=widths), W0_Hz=base["W0_Hz"])
        target = teacher(lock, ids, labels, noise, groups)
        before = save_new(PRETARGET, dict(registration=ref, target=matched.OWNED.seal_array(target),
            images=len(ids), shuffles=matched.OWNED.seal_array(shuffles), human_choice_values_opened=False,
            features={name: matched.OWNED.seal_array(x) for name, x in features.items()}, recorded_at=now()))
        measured = {name: evaluate(x, target, labels, noise, cells, groups, shuffles) for name, x in features.items()}
        results = {name: pair[0] for name, pair in measured.items()}
        matched.adjust(results, "shuffle_tail", STAGES)
        for row in results.values():
            row["qualifies_behavior_test"] = row["holm_p"] <= .05 and row["all_error_gates"]
        with PREDICTIONS.open("xb") as stream:
            np.savez_compressed(stream, ids=ids, groups=groups, teacher=target,
                                **{name: pair[1] for name, pair in measured.items()})
    return save_new(REPORT, dict(schema=SCHEMA, status="visual_transfer_complete", registration=ref, pretarget=before,
        predictions=bind(PREDICTIONS), results=results, images=len(ids), human_outcomes_read=False,
        held_outcomes_read=False, new_native_paths=0, fit_accepted=False, actual_process_seconds=process_time()-start,
        wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("--digest")
    args = parser.parse_args()
    print(save_new(PLAN, registration()) if args.action == "register" else run(args.digest))
