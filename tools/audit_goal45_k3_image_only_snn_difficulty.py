"""Compare image-only K3 difficulty from exact frozen Conv3 and downstream stages."""

from argparse import ArgumentParser
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from tools import audit_goal42_k3_conv2_increment as owned
from tools import audit_goal45_k3_clip_difficulty as clip
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = clip.OUT
PLAN = OUT / "K3_SNN_image_only_difficulty_registration_01.json"
PRETARGET = OUT / "K3_SNN_image_only_difficulty_pretarget_01.json"
REPORT = OUT / "K3_SNN_image_only_difficulty_01.json"
CLIP_SHA = "ea60b26f85ebdc9fcd0d3c56b401ffd166347cb91036ab5d085be5a393431d52"
STAGES = ("raw_Conv3", "frozen_RFF", "t11_Hz_descriptive")
RIDGE, TOL = 1., 1e-12


def design():
    clip_ref = owned.fixed(clip.REPORT, CLIP_SHA)
    prior = read(checked(clip_ref))
    require(prior["supports_image_only_difficulty_control"] and not prior["CLIP_used_as_sensory_input"]
            and not prior["outer_held_outcomes_opened"], "Original independent visual control required")
    refs = owned.inputs()
    scope = read(checked(refs["t11_scope"]))
    worker = read(checked(refs["worker_plan"]))
    phi = scope["inputs"]["phi"]
    require(worker["features"]["phi"] == phi, "Protected frozen RFF archive changed")
    return dict(schema="goal45_K3_image_only_SNN_difficulty_v1", source=bind(__file__), clip_comparator=clip_ref,
                helpers=[bind(owned.__file__), bind(owned.regional.__file__)], inputs=dict(behavior=refs, phi=phi),
                scope="Exact 420 source_0 ownTRAIN images, 8400 aggregate choices and original three inner source groups.",
                features="The three already registered physical epoch summaries of protected raw regional cumulative "
                         "first-spike counts, exact frozen RFF, and exact protected t11 sensory Hz. No image-level "
                         "normalization, label, class, noise, or metadata enters the predictor. The t11 head was "
                         "already human-supervised on this source_0 ownTRAIN and is a descriptive sensitivity.",
                epochs=[list(epoch) for epoch in owned.probe.EPOCHS], stages=list(STAGES), ridge=RIDGE,
                procedure="One direct scalar correct-frequency ridge with global intercept per complementary source "
                          "split. The same TRAIN-only RMS scaling, kernel divisor and ridge1 as the frozen CLIP "
                          "control. Original class/noise and noise-only means are separate matched controls. Refit "
                          "each source-profile permutation, same 499 shuffles. No early-window or model search.",
                gate="Strict pooled and all-source-group gains against both controls, each easy level nonworse, "
                     "and adjusted shuffle p <= .05 across the two target-independent SNN stages. A pass only "
                     "supports registering a separate causal class-shared connector change. No CLIP sensory input.",
                held_outcomes_allowed=False, raw_human_rows_allowed=False, new_native_paths=0)


def prepare(refs):
    samples, ids, folds = owned.scope_metadata(refs["behavior"])
    labels, noise, cells, inner, shuffled = owned.group_rows(samples, ids)
    hz, lengths = owned.baseline_features(refs["behavior"]["frozen_t11_rates"], samples, ids)
    raw, _ = owned.raw_conv3(refs["behavior"]["frozen_raw_Conv3"], samples, ids, lengths)
    phi = np.load(checked(refs["phi"]), mmap_mode="r", allow_pickle=False)
    require(phi.shape == (len(samples), 30, 256) and phi.dtype == np.float64, "Original frozen RFF geometry required")
    phi = phi[ids]
    rff = np.concatenate([np.average(phi[:, a:b], axis=1, weights=lengths[a:b]) for a, b in owned.probe.EPOCHS], axis=1)
    matrices = dict(zip(STAGES, (raw, rff, hz), strict=True))
    require(all(len(x) == len(ids) and np.isfinite(x).all() for x in matrices.values()), "Incomplete SNN stage archive")
    return matrices, labels, noise, cells, inner, shuffled, ids, folds


def fit(features, target, noise, cells, inner):
    output, noise_mean, class_noise_mean = (np.empty_like(target) for _ in range(3))
    checks = []
    for group in np.unique(inner):
        train, assess = inner != group, inner == group
        location = features[train].mean(0)
        rms = np.sqrt(np.mean((features[train]-location)**2, axis=0))
        active = rms > TOL
        require(active.any(), "Complementary training has no varying coordinates")
        z = (features[:, active]-location[active])/(rms[active]*np.sqrt(active.sum()))
        x, query = z[train], z[assess]
        offset = target[:, train].mean(axis=1, keepdims=True)
        residual = target[:, train] - offset
        gram = x @ x.T
        gram.flat[::len(x)+1] += RIDGE
        dual = solve(gram, residual.T, assume_a="pos")
        output[:, assess] = np.clip(offset+((query @ x.T) @ dual).T, 0., 1.)
        beta = x.T @ dual[:, 0]
        error = x.T @ (x @ beta-residual[0])+RIDGE*beta
        np.testing.assert_allclose(error, 0., atol=1e-10, rtol=0.)
        checks.append(dict(group=int(group), training_images=len(x), assessed_images=len(query),
                           active_coordinates=int(active.sum()), normal_residual=float(np.abs(error).max())))
        for output_mean, labels in ((noise_mean, noise), (class_noise_mean, cells)):
            output_mean[:, assess] = clip.earlier.stratum_means(target, labels, train)[:, assess]
    return (output, noise_mean, class_noise_mean), checks


def score(features, y, noise, cells, inner):
    predictions, checks = fit(features, y, noise, cells, inner)
    require(all(np.isfinite(x).all() for x in predictions), "Missing cross-fitted predictions")
    loss = np.stack([(x-y)**2 for x in predictions], axis=-1)
    pooled = loss.mean(axis=1)
    gain = pooled[:, 1:].min(axis=1)-pooled[:, 0]
    tail = float((1+np.count_nonzero(gain[1:] >= gain[0]))/len(gain))
    masks = dict(pooled=np.ones(len(noise), dtype=bool), easy_68=noise == .68, easy_74=noise == .74,
                 high=noise >= .86, **{f"source_group_{g}": inner == g for g in range(3)})
    rows, guards = {}, {}
    for name, mask in masks.items():
        values = loss[0, mask].mean(0)
        rows[name] = dict(zip(("image_only", "noise_only", "class_noise"), values.tolist(), strict=True))
        if name != "high":
            limit = values[1:].min()
            guards[name] = bool(values[0] <= limit+TOL if name.startswith("easy") else values[0] < limit-TOL)
    return dict(scores=rows, guards=guards, source_shuffle_tail=tail, pooled_gain=float(gain[0]),
                normal_equations=checks)


def run(digest):
    require(not PRETARGET.exists() and not REPORT.exists(), "Use fresh diagnostic outputs")
    cpu, wall = process_time(), perf_counter()
    receipt = owned.fixed(PLAN, digest)
    lock = read(checked(receipt))
    require({key: val for key, val in lock.items() if key != "recorded_at"} == design(), "Frozen scope changed")
    with reserve(owned.WORK / "cpu_fit_slots", timeout=60):
        features, labels, noise, cells, inner, shuffled, ids, folds = prepare(lock["inputs"])
        pretarget = save_new(PRETARGET, dict(registration=receipt, arrays={name: owned.seal_array(value)
            for name, value in dict(**features, labels=labels, noise=noise, inner=inner, cells=cells, ids=ids,
                                    shuffles=shuffled).items()}, ownTRAIN_targets_opened=False, recorded_at=now()))
        human = owned.own_train_targets(lock["inputs"]["behavior"]["sealed_ownTRAIN_counts"], ids, inner, folds)
        y = human[np.arange(len(ids)), labels][shuffled]
        require(y.shape == (500, 420), "Original target row and 499 source shuffles are required")
        report = {name: score(x, y, noise, cells, inner) for name, x in features.items()}
    prior = read(checked(lock["clip_comparator"]))
    for entry in report.values():
        for name, row in entry["scores"].items():
            np.testing.assert_allclose([row["noise_only"], row["class_noise"]],
                                       [prior["scores"][name][key] for key in ("noise_only", "class_noise")],
                                       rtol=0., atol=TOL)
    running = 0.
    for index, name in enumerate(sorted(STAGES[:2], key=lambda key: report[key]["source_shuffle_tail"])):
        stage = report[name]
        running = max(running, min(1., (2-index)*stage["source_shuffle_tail"]))
        stage["holm_p"] = running
        stage["qualifies_for_connector_proposal"] = running <= .05 and all(stage["guards"].values())
    result = dict(schema="goal45_K3_image_only_SNN_difficulty_result_v1", registration=receipt, pretarget=pretarget,
                  clip_comparator=lock["clip_comparator"], stages=report, human_choices=8400, images=len(ids),
                  held_outcomes_read=False, raw_human_rows_read=False, new_native_paths=0, fit_accepted=False,
                  actual_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now())
    save_new(REPORT, result)
    return dict(report=bind(REPORT), pooled={name: r["scores"]["pooled"] for name, r in report.items()},
                qualified={name: report[name]["qualifies_for_connector_proposal"] for name in STAGES[:2]})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("register")
    sub.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(save_new(PLAN, dict(**design(), recorded_at=now())) if args.action == "register" else run(args.sha256))
