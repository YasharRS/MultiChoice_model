"""Test one exchangeable early difficulty cue on the locked t11 ownTRAIN bank."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import screen_goal37_k3_residual_information as archive
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import WORK, checked, require


OUT = WORK / "pooled_human_fit_20261112_v45"
PLAN = OUT / "K3_t11_early_difficulty_registration_01.json"
RESULT = OUT / "K3_t11_early_difficulty_01.json"
EARLY_SECONDS = .25
RIDGE = 1.


def specification():
    plan = archive.load_plan(archive.ROOT / "research/GOAL37_K3_RESIDUAL_INFORMATION_20261111.json",
                             "42f15f24cf89a3af61c0d5d0da45a0bf503127f487fd3114046a4b7467ad39c8")
    return dict(
        schema="goal45_t11_early_difficulty_v1", source=bind(__file__), loader=bind(archive.__file__),
        inputs={key: plan["inputs"][key] for key in ("protocol", "counts", "frozen_inputs", "head", "phi")},
        scope="Original K3 source_0 ownTRAIN, 420 images, 84 sources, 8400 human choices. Three locked inner source groups.",
        cue="First 250ms of physical sensory rates: relative integrated leader-runner gap, mean total Hz, "
            "silent time fraction, and fraction of active time with a strict instantaneous leader matching "
            "the unique integrated leader. Standardized ridge with intercept and output clipped to [0,1]. "
            "No class, noise, image ID, slot or future input in the predictor.",
        ridge=RIDGE, endpoint="Squared error in image mean human correct-choice fraction. Compare to complementary "
            "TRAIN means given noise or class and noise. Compare pooled, each source group, easy (68/74%), "
            "and high (86/92%). Report differences to both controls without changing the tested feature set.",
        qualification="Strictly better than both controls pooled, in each source group and in high noise. "
            "No worse than either control in easy images. A pass licenses a separately designed physical "
            "proposal, no GPU submission. Conditional on existing human-trained t11 head, no fresh outer validation.",
    )


def features(rates, lengths):
    starts = np.r_[0., np.cumsum(lengths[:-1])]
    early = np.clip(EARLY_SECONDS - starts, 0., lengths)
    active = early > 0.
    weights, rates = early[active], rates[:, active, :]
    np.testing.assert_allclose(weights.sum(), EARLY_SECONDS, rtol=0., atol=1e-12)
    dose = np.einsum("ntc,t->nc", rates, weights)
    ordered = np.sort(dose, axis=-1)
    mass = dose.sum(axis=-1)
    gap = ordered[:, -1] - ordered[:, -2]
    margin = np.divide(gap, mass, out=np.zeros_like(gap), where=mass > 0.)
    silent = (rates.sum(axis=-1) == 0.) @ weights / EARLY_SECONDS
    ranked = np.sort(rates, axis=-1)
    unique_match = ((ranked[..., -1] > ranked[..., -2]) & (gap[:, None] > 0.)
                    & (rates.argmax(axis=-1) == dose.argmax(axis=-1)[:, None]))
    visible = EARLY_SECONDS * (1. - silent)
    agreement = np.divide(unique_match @ weights, visible, out=np.zeros_like(visible), where=visible > 1e-12)
    return np.column_stack((margin, mass / EARLY_SECONDS, silent, agreement))


def predict(x, y, inner, noise, cell):
    prediction = np.full((len(y), 3), np.nan)
    coefficients = []
    for group in sorted(set(inner)):
        train = inner != group
        test = ~train
        location, scale = x[train].mean(axis=0), x[train].std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1.)
        design = (x[train] - location) / scale
        center = y[train].mean()
        target = y[train] - center
        slope = np.linalg.solve(design.T @ design + RIDGE * np.eye(x.shape[1]), design.T @ target)
        augmented = np.vstack((design, np.sqrt(RIDGE) * np.eye(x.shape[1])))
        replay = np.linalg.lstsq(augmented, np.r_[target, np.zeros(x.shape[1])], rcond=None)[0]
        np.testing.assert_allclose(slope, replay, rtol=1e-11, atol=1e-12)
        prediction[test, 0] = np.clip(center + ((x[test] - location) / scale) @ slope, 0., 1.)
        coefficients.append(dict(group=int(group), location=location.tolist(), scale=scale.tolist(),
                                 intercept=float(center), slopes=slope.tolist()))
        for column, labels in enumerate((noise, cell), 1):
            for label in np.unique(labels[test]):
                matched = train & (labels == label)
                require(matched.any(), "A complementary control cell is absent")
                prediction[test & (labels == label), column] = y[matched].mean()
    require(np.isfinite(prediction).all(), "All 420 within-TRAIN predictions are required")
    return prediction, coefficients


def run(digest):
    cpu, wall = process_time(), perf_counter()
    receipt = bind(PLAN)
    lock = read(PLAN)
    require(receipt["sha256"] == digest and not RESULT.exists()
            and {k: v for k, v in lock.items() if k != "recorded_at"} == specification(), "Use the locked screen")
    for ref in lock["inputs"].values():
        checked(ref)
    plan = archive.load_plan(archive.ROOT / "research/GOAL37_K3_RESIDUAL_INFORMATION_20261111.json",
                             "42f15f24cf89a3af61c0d5d0da45a0bf503127f487fd3114046a4b7467ad39c8")
    data = archive.load_inputs(plan)
    rates, lengths = data["rates"], data["lengths"]
    x = features(rates, lengths)
    np.testing.assert_allclose(x, features(rates[..., [2, 0, 1]], lengths), rtol=1e-13, atol=1e-12)
    future = rates.copy()
    future[:, 8:] *= 3.
    np.testing.assert_array_equal(x, features(future, lengths))
    np.testing.assert_array_equal(features(np.zeros_like(rates[:1]), lengths), [[0., 0., 1., 0.]])
    y = data["full"][np.arange(len(x)), data["labels"]] / data["full"].sum(axis=1)
    prediction, coefficients = predict(x, y, data["inner"], data["noise"], data["cell"])
    loss = (prediction - y[:, None]) ** 2
    masks = {"pooled": np.ones(len(x), dtype=bool), "easy": data["noise"] <= .74, "high": data["noise"] >= .86,
             **{f"source_group_{group}": data["inner"] == group for group in (0, 1, 2)}}
    table, guards = {}, {}
    for name, mask in masks.items():
        means = loss[mask].mean(axis=0)
        independent = [sum(float(v) for v in loss[mask, column]) / mask.sum() for column in range(3)]
        np.testing.assert_allclose(means, independent, rtol=0., atol=1e-14)
        table[name] = dict(zip(("early_cue", "noise_only", "class_and_noise"), means.tolist(), strict=True))
        guards[name] = bool(means[0] <= means[1:].min() if name == "easy" else means[0] < means[1:].min())
    result = dict(schema="goal45_t11_early_difficulty_result_v1", registration=receipt, scores=table,
                  guards=guards, qualifies_for_physical_proposal=all(guards.values()), coefficients=coefficients,
                  images=len(x), sources=len(set(data["sources"])), human_choices=8400, new_native_paths=0,
                  held_outcomes_read=False, fit_accepted=False, actual_process_seconds=process_time()-cpu,
                  wall_seconds=perf_counter()-wall)
    save_new(RESULT, result)
    return dict(report=bind(RESULT), scores=table, guards=guards)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("register")
    modes.add_parser("audit").add_argument("--sha256", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        OUT.mkdir(exist_ok=True)
        print(save_new(PLAN, dict(**specification(), recorded_at=now())) if args.action == "register"
              else run(args.sha256))
