"""Separate loss of visual information from class/noise calibration in K4."""

from argparse import ArgumentParser
from time import perf_counter, process_time

from tools import audit_goal45_k4_visual_affinity_transfer as direct
from tools import audit_goal45_matched_early_affinity as matched
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require

import numpy as np
from threadpoolctl import threadpool_limits


OUT = matched.OUT
PLAN = OUT / "K4_affinity_residual_transfer_registration_01.json"
INPUTS = OUT / "K4_affinity_residual_transfer_inputs_01.json"
REPORT = OUT / "K4_affinity_residual_transfer_01.json"
SCHEMA = "goal45_K4_visual_affinity_residual_transfer_v1"


def registration():
    ref = matched.fixed(direct.REPORT, "115912bece45f3d769d42edada5434c7535dd198f092874e7d23f3841e7723f5")
    old = read(checked(ref))
    require(not old["human_outcomes_read"] and all(not x["qualifies_behavior_test"] for x in old["results"].values()),
            "Require the exact negative absolute transfer result")
    return dict(schema=SCHEMA, status="locked_before_conditional_visual_transfer", source=bind(__file__),
                helpers=[bind(direct.__file__), bind(matched.__file__)], prior=ref, prior_plan=old["registration"],
                prior_features=old["pretarget"], frozen_teacher=old["predictions"], task="4class", context="source_0",
                stages=list(direct.STAGES), fixed_change="Remove complementary TRAIN class/noise means from both "
                    "input and the frozen visual teacher before the same fixed ridge1. Check the recoverable image "
                    "residual rather than asking spikes to also learn the between-cell means. Use one shared "
                    "four-output head across the centered cells; refit all 499 whole-source profiles. "
                    "The diagnostic knows class/noise to center evaluation rows, so it is unavailable as a model input.",
                endpoint="Within-cell rival-relative MSE against zero-residual control, pooled, each source group "
                    "and both .92 reciprocal directions. Holm across all four fixed stages. Any pass only localizes "
                    "recoverable information and requires a separate label-blind validation step.",
                human_outcomes_allowed=False, held_outcomes_allowed=False, native_or_gpu_allowed=False)


def center(values, cells, fit, row_axis):
    ordered = np.moveaxis(values, row_axis, 0)
    output = ordered.copy()
    for cell in np.unique(cells):
        mask = cells == cell
        require((mask & fit).any(), "Missing complementary class/noise mean")
        output[mask] -= ordered[mask & fit].mean(axis=0)
    return np.moveaxis(output, 0, row_axis)


def evaluate(features, teacher, labels, noise, cells, groups, shuffled):
    rival = ~np.eye(4, dtype=bool)[labels]
    shape = (len(shuffled), len(labels), 4)
    prediction, expected = np.empty(shape), np.empty(shape)
    errors = []
    for group in range(3):
        fit, check = groups != group, groups == group
        x = center(features, cells, fit, 0)
        y = center(teacher[group, shuffled], cells, fit, 1)
        expected[:, check] = y[:, check]
        prediction[:, check], error = direct.predict(x, y, fit, check)
        errors.append(error)
    truth = direct.relative_rivals(expected, rival)
    reference = truth ** 2
    new = (direct.relative_rivals(prediction, rival) - truth) ** 2
    gains = (reference - new).sum(axis=(1, 2)) / (3 * len(labels))
    tail = float((1 + np.count_nonzero(gains[1:] >= gains[0] - 1e-15)) / len(gains))
    scopes = dict(pooled=np.ones(len(labels), dtype=bool), **{f"group_{g}": groups == g for g in range(3)})
    rows = {name: dict(class_noise=float(reference[0, mask].sum() / (3 * mask.sum())),
                       candidate=float(new[0, mask].sum() / (3 * mask.sum()))) for name, mask in scopes.items()}
    focal = {}
    for label, alternative, name in matched.DIRECTIONS["4class"]:
        mask = (labels == label) & (noise == .92)
        focal[name] = dict(class_noise=float(reference[0, mask, alternative].mean()),
                           candidate=float(new[0, mask, alternative].mean()))
    gates = all(row["candidate"] < row["class_noise"] - direct.EPS for row in (*rows.values(), *focal.values()))
    return dict(scores=rows, focal=focal, gain=float(gains[0]), shuffle_tail=tail,
                all_error_gates=gates, normal_equation_max_residual=errors)


def run(digest):
    ref = bind(PLAN)
    lock = read(checked(ref))
    require(ref["sha256"] == digest and lock == registration() and not INPUTS.exists() and not REPORT.exists(),
            "Use the unchanged registration once")
    start, wall = process_time(), perf_counter()
    prior = read(checked(lock["prior_plan"]))
    scope = read(checked(prior["matched_plan"]))
    original = read(checked(lock["prior_features"]))
    with reserve(matched.OWNED.WORK / "cpu_fit_slots", timeout=60), threadpool_limits(limits=1):
        ids, labels, noise, cells, groups, shuffles, features, _ = matched.k4_inputs(scope["inputs"])
        rff = np.load(checked(prior["rff"]), mmap_mode="r", allow_pickle=False)
        widths = np.asarray(read(checked(prior["inspection"]))["features"]["lengths_s"][:matched.BINS])
        features["RFF"] = np.average(rff[ids, :matched.BINS], axis=1, weights=widths)
        receipts = {name: matched.OWNED.seal_array(value) for name, value in features.items()}
        require(receipts == original["features"] and matched.OWNED.seal_array(shuffles) == original["shuffles"],
                "Residualization must use the identical absolute transfer arrays")
        with np.load(checked(lock["frozen_teacher"]), allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored["ids"], ids)
            np.testing.assert_array_equal(stored["groups"], groups)
            teacher = stored["teacher"]
        require(matched.OWNED.seal_array(teacher) == original["target"], "Identical frozen visual target required")
        sealed = save_new(INPUTS, dict(registration=ref, stages=receipts, teacher=original["target"],
                                      human_outcomes_opened=False, recorded_at=now()))
        results = {name: evaluate(features[name], teacher, labels, noise, cells, groups, shuffles) for name in direct.STAGES}
        matched.adjust(results, "shuffle_tail", direct.STAGES)
        for row in results.values():
            row["stable_conditional_transfer"] = row["all_error_gates"] and row["holm_p"] <= .05
    return save_new(REPORT, dict(schema=SCHEMA, status="conditional_visual_transfer_complete", registration=ref,
        sealed_inputs=sealed, images=len(ids), results=results, human_outcomes_read=False, held_outcomes_read=False,
        new_native_paths=0, fit_accepted=False, actual_process_seconds=process_time()-start,
        wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("--digest")
    args = parser.parse_args()
    print(save_new(PLAN, registration()) if args.action == "register" else run(args.digest))
