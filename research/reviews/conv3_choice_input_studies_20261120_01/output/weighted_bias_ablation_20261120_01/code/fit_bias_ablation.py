"""Add shared option biases to the exact previous weighted zero-bias model.

All original 540/720 images are fitted using choice fractions only. Fixed-weight
bias fitting isolates the bias effect. A matched-regularization no-bias weight
refit and a same-support joint weight/bias refit are separate controls. No neuron
selection, SNN inference, noise gating, Gaussian/Poisson, or Wang is performed.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
from argparse import ArgumentParser
import csv
from hashlib import file_digest
import json
from pathlib import Path
import platform
import shutil
import time
import zipfile

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from apply_weighted_bias import apply_weighted_bias

HERE = Path(__file__).resolve().parent
L2 = .001
FRACTION = .05


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def corr(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-15 and b.std() > 1e-15 else None


def ce(score, target):
    return float(np.mean(logsumexp(score, axis=1)-(score*target).sum(1)))


def center_bias(value):
    return np.asarray(value, float)-np.mean(value)


def bias_ce_objective(theta, score, target):
    bias = np.r_[theta, 0.]
    probability = softmax(score+bias, axis=1)
    return ce(score+bias, target), (probability-target).mean(0)[:-1]


def bias_r_objective(theta, score, target):
    probability = softmax(score+np.r_[theta, 0.], axis=1)
    pc, hc = probability-1/probability.shape[1], target-1/target.shape[1]
    p2, h2 = float(np.square(pc).sum()), float(np.square(hc).sum())
    denominator = np.sqrt(p2*h2)
    if denominator < 1e-20:
        raise ValueError("Undefined probability Pearson correlation at a constant prediction.")
    r = float(np.sum(pc*hc)/denominator)
    gradient_p = hc/denominator-r*pc/p2
    gradient_score = probability*(gradient_p-(probability*gradient_p).sum(1, keepdims=True))
    return -r, -gradient_score.sum(0)[:-1]


def fit_bias(score, target, criterion="CE", initial=None):
    k = target.shape[1]
    objective = bias_ce_objective if criterion == "CE" else bias_r_objective
    starts = [np.zeros(k-1)]
    if initial is not None:
        starts.append(np.asarray(initial[:-1]-initial[-1]))
    fits = []
    for start in starts:
        fitted = minimize(objective, start, args=(score, target), jac=True, method="BFGS",
                          options=dict(gtol=1e-10, maxiter=2000))
        loss, gradient = objective(fitted.x, score, target)
        if np.max(np.abs(gradient)) > 1e-7:
            raise RuntimeError(f"Bias fit did not converge: {criterion}, {gradient}")
        fits.append(dict(bias=center_bias(np.r_[fitted.x, 0.]), objective=float(loss),
                         gradient_residual=float(np.max(np.abs(gradient))), iterations=int(fitted.nit)))
    return min(fits, key=lambda fit: fit["objective"])


def weight_objective(value, x, target, penalties, with_bias):
    n, k = target.shape
    offsets = np.cumsum([0]+[matrix.shape[1] for matrix in x])
    bias = np.r_[value[offsets[-1]:], 0.] if with_bias else np.zeros(k)
    scores = np.broadcast_to(bias, (n, k)).copy()
    regularizer = 0.
    for c, matrix in enumerate(x):
        weights = value[offsets[c]:offsets[c+1]]
        scores[:, c] += matrix@weights
        regularizer += penalties[c]*weights.sum()+.5*L2*(weights@weights)
    error = softmax(scores, axis=1)-target
    gradient = np.empty_like(value)
    for c, matrix in enumerate(x):
        weights = value[offsets[c]:offsets[c+1]]
        gradient[offsets[c]:offsets[c+1]] = matrix.T@error[:, c]/n+penalties[c]+L2*weights
    if with_bias:
        gradient[offsets[-1]:] = error.mean(0)[:-1]
    return ce(scores, target)+regularizer, gradient


def refit_weights(x, target, penalties, old_weights, with_bias, initial_bias=None):
    k = target.shape[1]
    offsets = np.cumsum([0]+[len(w) for w in old_weights])
    start = np.concatenate(old_weights)
    if with_bias:
        initial = np.zeros(k) if initial_bias is None else initial_bias
        start = np.r_[start, initial[:-1]-initial[-1]]
    fitted = minimize(weight_objective, start, args=(x, target, penalties, with_bias),
                      jac=True, method="L-BFGS-B",
                      bounds=[(0., None)]*int(offsets[-1])+[(None, None)]*(k-1 if with_bias else 0),
                      options=dict(ftol=1e-15, gtol=1e-9, maxiter=15000, maxls=50, maxcor=35))
    loss, gradient = weight_objective(fitted.x, x, target, penalties, with_bias)
    projected = np.where(fitted.x[:offsets[-1]] > 1e-8, np.abs(gradient[:offsets[-1]]),
                         np.maximum(-gradient[:offsets[-1]], 0.))
    residual = float(projected.max(initial=0))
    if with_bias:
        residual = max(residual, float(np.max(np.abs(gradient[offsets[-1]:]))))
    if residual > 1e-6:
        raise RuntimeError(f"Same-support weight fit failed KKT: {residual}")
    assert loss <= weight_objective(start, x, target, penalties, with_bias)[0]+1e-10
    weights = [fitted.x[offsets[c]:offsets[c+1]].copy() for c in range(k)]
    bias = center_bias(np.r_[fitted.x[offsets[-1]:], 0.]) if with_bias else np.zeros(k)
    return dict(weights=weights, bias=bias, objective=float(loss),
                KKT_residual=residual, iterations=int(fitted.nit))


def metrics(neural, bias, target, noise, classes):
    score = neural+bias
    probability = softmax(score, axis=1)
    leaders = np.isclose(score, score.max(1, keepdims=True), rtol=1e-12, atol=1e-12)
    agreement = (target*leaders).sum(1)/leaders.sum(1)
    result = dict(probability_Pearson_r=corr(probability, target), cross_entropy_nats=ce(score, target),
        Brier=float(np.square(probability-target).sum(1).mean()),
        uniform_tie_choice_agreement_percent=float(100*agreement.mean()),
        tied_images=int((leaders.sum(1) > 1).sum()),
        neural_input_Pearson_r=corr(neural, target), bias_augmented_logit_Pearson_r=corr(score, target),
        bias_centered=bias.tolist(), zero_event_choice_probability=softmax(bias).tolist())
    result["by_noise"] = []
    for level in np.unique(noise):
        use = noise == level
        result["by_noise"].append(dict(noise_percent=round(float(level)*100), images=int(use.sum()),
            probability_Pearson_r=corr(probability[use], target[use]),
            cross_entropy_nats=ce(score[use], target[use]),
            Brier=float(np.square(probability[use]-target[use]).sum(1).mean()),
            uniform_tie_choice_agreement_percent=float(100*agreement[use].mean())))
    result["by_option"] = [dict(option=name, probability_Pearson_r=corr(probability[:, c], target[:, c]))
                           for c, name in enumerate(classes)]
    return result, probability


def verify_gradients():
    rng = np.random.default_rng(202611206)
    x = [rng.integers(0, 2, (21, size)).astype(float) for size in (3, 4, 2)]
    old = [rng.uniform(.05, .4, matrix.shape[1]) for matrix in x]
    score = np.column_stack([matrix@w for matrix, w in zip(x, old)])
    true_bias = np.array([.4, -.25, -.15])
    target = softmax(score+true_bias, axis=1)
    penalties = np.array([.003, .004, .002])
    eps, errors = 1e-6, []
    for with_bias in (False, True):
        theta = np.concatenate(old)
        if with_bias:
            theta = np.r_[theta, [.1, -.2]]
        _, actual = weight_objective(theta, x, target, penalties, with_bias)
        numerical = np.empty_like(theta)
        for j in range(len(theta)):
            delta = np.zeros_like(theta)
            delta[j] = eps
            numerical[j] = (weight_objective(theta+delta, x, target, penalties, with_bias)[0]-
                            weight_objective(theta-delta, x, target, penalties, with_bias)[0])/(2*eps)
        errors.append(float(np.max(np.abs(numerical-actual))))
    for objective in (bias_ce_objective, bias_r_objective):
        theta = np.array([.13, -.21])
        _, actual = objective(theta, score, target)
        numerical = np.array([(objective(theta+np.eye(2)[j]*eps, score, target)[0]-
                               objective(theta-np.eye(2)[j]*eps, score, target)[0])/(2*eps) for j in range(2)])
        errors.append(float(np.max(np.abs(numerical-actual))))
    assert max(errors) < 2e-8
    recovered = fit_bias(score, target)
    np.testing.assert_allclose(recovered["bias"], true_bias, rtol=0, atol=2e-7)
    return dict(status="passed", maximum_finite_difference_gradient_error=max(errors),
                fixed_weight_known_bias_recovered=True)


def run(root, task):
    started = time.monotonic()
    source = root/"output/noise_group_competition_20261120_01"/task
    out = root/"output/weighted_bias_ablation_20261120_01"/task
    out.mkdir(parents=True, exist_ok=True)
    old_report = read(source/"report.json")
    provenance = read(root/"output/human_choice_conv3_20261120_01"/task/"input_provenance.json")
    paths = [source/"report.json", source/"pooled_zero_bias_pools.json", source/"pooled_zero_bias_input.npz",
             source/"pooled_zero_bias_weights.npz", source/"all_image_comparison.npz",
             Path(old_report["source_activity"]), Path(old_report["source_weights"]),
             Path(provenance["human_dataset"])]
    hashes = {str(path): digest(path) for path in paths}
    assert hashes[str(paths[5])] == old_report["source_activity_sha256"]
    assert hashes[str(paths[6])] == old_report["source_weights_sha256"]
    assert hashes[str(paths[7])] == provenance["human_dataset_sha256"]
    pools = read(paths[1])
    with np.load(paths[5], allow_pickle=False) as z:
        first = z["first_bin"]
        checkpoint = str(z["checkpoint_sha256"].item())
        activation = str(z["activation_sha256"].item())
    with np.load(paths[4], allow_pickle=False) as z:
        target, noise, labels = z["human_choice_fraction"], z["noise"], z["labels"]
        source_ids, classes = z["source_id"], z["classes"].tolist()
    n, k = target.shape
    assert n == {"3class": 540, "4class": 720}[task]
    np.testing.assert_allclose(target.sum(1), 1., rtol=0, atol=1e-12)
    binary = first > 0
    groups = [np.asarray(pool["neuron_ids_0"], int) for pool in pools]
    old_weights = [np.asarray(pool["weights"], float) for pool in pools]
    x = [np.ascontiguousarray(binary[:, ids], dtype=float) for ids in groups]
    neural_old = np.column_stack([matrix@w for matrix, w in zip(x, old_weights)])
    with np.load(paths[2], allow_pickle=False) as z:
        np.testing.assert_allclose(neural_old, z["nonnegative_final_input"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(softmax(neural_old, axis=1), z["human_choice_probability"], atol=1e-12, rtol=0)
    # Recover precisely the previous penalty scale, evaluated over its original
    # full candidate unions rather than rescaling it to the active support.
    penalties = []
    with np.load(paths[6], allow_pickle=False) as z:
        for c, name in enumerate(classes):
            candidate_ids = z[f"{name}_neuron_ids_0"]
            matrix = np.ascontiguousarray(binary[:, candidate_ids], dtype=float)
            gradient = matrix.T@(target[:, c]-1/k)/n
            penalties.append(FRACTION*max(float(gradient.max(initial=0.)), 1e-8))
    penalties = np.asarray(penalties)
    bias_ce = fit_bias(neural_old, target, "CE")
    bias_r = fit_bias(neural_old, target, "Pearson", bias_ce["bias"])
    zero_refit = refit_weights(x, target, penalties, old_weights, False)
    zero_score = np.column_stack([matrix@w for matrix, w in zip(x, zero_refit["weights"])])
    joint_start_bias = fit_bias(zero_score, target)["bias"]
    joint = refit_weights(x, target, penalties, zero_refit["weights"], True, joint_start_bias)
    assert joint["objective"] <= zero_refit["objective"]+1e-9
    models = {
        "previous_weighted_zero_bias": dict(weights=old_weights, bias=np.zeros(k), weights_refitted=False, bias_fit="none"),
        "fixed_previous_weights_bias_CE": dict(weights=old_weights, bias=bias_ce["bias"], weights_refitted=False, bias_fit="CE"),
        "fixed_previous_weights_bias_Pearson": dict(weights=old_weights, bias=bias_r["bias"], weights_refitted=False, bias_fit="probability Pearson"),
        "same_support_refit_zero_bias": dict(weights=zero_refit["weights"], bias=np.zeros(k), weights_refitted=True, bias_fit="none"),
        "same_support_refit_weights_and_bias_CE": dict(weights=joint["weights"], bias=joint["bias"], weights_refitted=True, bias_fit="CE")}
    results, arrays, bias_rows, checks = {}, {}, [], []
    for mode, model in models.items():
        weights, bias = model["weights"], model["bias"]
        neural = np.column_stack([matrix@w for matrix, w in zip(x, weights)])
        result, probability = metrics(neural, bias, target, noise, classes)
        results[mode] = result
        if not model["weights_refitted"]:
            for a, b in zip(weights, old_weights):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(neural, neural_old)
        archive = dict(classes=np.array(classes), geometry=np.array([30, 400, 15, 15]),
            checkpoint_sha256=np.array(checkpoint), activation_sha256=np.array(activation),
            nominal_noise_required=np.array(False), bias_is_noise_specific=np.array(False),
            bias_is_final_logit_offset=np.array(True), bias_centered=bias,
            bias_nonnegative_equivalent=bias-bias.min(), weights_refitted=np.array(model["weights_refitted"]))
        for name, ids, w in zip(classes, groups, weights):
            archive[f"{name}_neuron_ids_0"] = ids
            archive[f"{name}_weights"] = w
        model_folder = out/mode
        model_folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(model_folder/"model.npz", **archive)
        applied = apply_weighted_bias(first, model_folder/"model.npz",
            checkpoint_sha256=checkpoint, activation_sha256=activation)
        np.testing.assert_allclose(applied["neural_summed_input"], neural, atol=2e-12, rtol=0)
        np.testing.assert_allclose(applied["choice_probability"], probability, atol=2e-13, rtol=0)
        np.testing.assert_allclose(applied["logits"]-applied["neural_summed_input"],
                                   np.broadcast_to(bias, (n, k)), atol=2e-12, rtol=0)
        np.testing.assert_allclose(softmax(applied["nonnegative_score_equivalent"], axis=1), probability,
                                   atol=2e-13, rtol=0)
        assert applied["nonnegative_score_equivalent"].min() >= -1e-12
        blank = apply_weighted_bias(np.zeros((2, 90000), dtype=np.uint8), model_folder/"model.npz",
            checkpoint_sha256=checkpoint, activation_sha256=activation)
        assert not blank["neural_summed_input"].any()
        np.testing.assert_allclose(blank["choice_probability"], np.broadcast_to(softmax(bias), (2, k)), atol=1e-14, rtol=0)
        if mode == "previous_weighted_zero_bias":
            try:
                apply_weighted_bias(first[:1], model_folder/"model.npz",
                    checkpoint_sha256="foreign", activation_sha256=activation)
            except ValueError:
                pass
            else:
                raise AssertionError("Foreign visual checkpoint accepted")
        np.savez_compressed(model_folder/"all_image_readout.npz", classes=np.array(classes),
            source_id=source_ids, noise=noise, labels=labels, human_choice_fraction=target, **{key: value for key, value in applied.items() if key != "classes"})
        write(model_folder/"result.json", dict(mode=mode, metrics=result, weights_refitted=model["weights_refitted"],
            bias_fit_criterion=model["bias_fit"], fixed_neuron_supports=True,
            bias_applied_once_per_image=True, bias_temporal_current_schedule_not_defined=True))
        for c, name in enumerate(classes):
            bias_rows.append(dict(task=task, mode=mode, option=name, bias_centered=float(bias[c]),
                bias_nonnegative_equivalent=float(bias[c]-bias.min()),
                zero_neuron_event_choice_probability=float(softmax(bias)[c])))
        arrays[mode+"_neural_input"] = neural
        arrays[mode+"_logits"] = neural+bias
        arrays[mode+"_probability"] = probability
        checks.append(dict(mode=mode, all_image_runtime_replay_verified=True,
            same_original_neuron_ids=True, fixed_weights_exact=not model["weights_refitted"],
            bias_applied_once_not_per_bin=True, zero_event_bias_prior_verified=True,
            nonnegative_score_common_shift_probability_equivalence_verified=True))
    assert results["fixed_previous_weights_bias_CE"]["cross_entropy_nats"] <= results["previous_weighted_zero_bias"]["cross_entropy_nats"]+1e-10
    assert results["fixed_previous_weights_bias_Pearson"]["probability_Pearson_r"] >= results["previous_weighted_zero_bias"]["probability_Pearson_r"]-1e-10
    np.savez_compressed(out/"all_image_comparison.npz", classes=np.array(classes), source_id=source_ids,
                        noise=noise, labels=labels, human_choice_fraction=target, **arrays)
    csv_write(out/"bias_values.csv", bias_rows)
    # Verify the target directly from the previously approved cleaned choice
    # rows. Timing/confidence values are not used as features or targets.
    human_counts = np.zeros_like(target, dtype=int)
    people, seen = set(), set()
    with paths[7].open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["valid_choice"].lower() != "true":
                continue
            i, pick = int(row["vision_sample_index"]), int(row["choice_vision"])
            key = (i, row["subject_id"])
            assert key not in seen and row["source_id"] == source_ids[i]
            assert int(row["true_label_vision"]) == labels[i] and abs(float(row["noise_level"])-noise[i]) < 1e-12
            seen.add(key)
            people.add(row["subject_id"])
            human_counts[i, pick] += 1
    np.testing.assert_allclose(human_counts/human_counts.sum(1, keepdims=True), target, atol=1e-14, rtol=0)
    assert len(people) == 20
    for path in paths:
        assert digest(path) == hashes[str(path)]
    report = dict(status="complete_verified", task=task, images=n, classes=classes, metrics=results,
        original_neuron_counts=dict(zip(classes, map(len, groups))), original_supports_preserved=True,
        bias_is_shared_across_all_images_and_noise_levels=True, independent_bias_parameters=k-1,
        centered_bias_gauge="sum(bias)=0; subtracting a common scalar is Softmax-equivalent",
        nonnegative_bias_equivalent="bias_centered-min(bias_centered); same probabilities, separate physical common offset",
        no_new_neuron_selection=True, no_new_SNN_Gaussian_Poisson_or_Wang_run=True,
        no_DT_RT_confidence_targets=True, all_original_images_used=True, new_holdout_not_required=True,
        same_weight_regularization=dict(l2=L2, l1_fraction=FRACTION, penalties=penalties.tolist(),
            penalty_scale="Recovered from the original full candidate union, then held fixed across both weight-refit arms."),
        optimizer_checks=dict(fixed_weights_bias_CE=bias_ce, fixed_weights_bias_Pearson=bias_r,
            zero_bias_weight_refit_KKT=zero_refit["KKT_residual"],
            joint_weight_bias_KKT=joint["KKT_residual"]),
        runtime_checks=checks, human_target_verified_from_original_rows=True,
        human_choice_rows=len(seen), original_source_sha256=hashes,
        runtime_s=time.monotonic()-started, fit_code_sha256=digest(Path(__file__)),
        runtime_code_sha256=digest(HERE/"apply_weighted_bias.py"))
    # NumPy arrays in optimizer diagnostics are converted explicitly.
    for key in ("fixed_weights_bias_CE", "fixed_weights_bias_Pearson"):
        report["optimizer_checks"][key] = {name: value.tolist() if isinstance(value, np.ndarray) else value
                                          for name, value in report["optimizer_checks"][key].items()}
    write(out/"report.json", report)
    print(json.dumps(dict(task=task, status="complete_verified", metrics={mode: dict(r=value["probability_Pearson_r"],
        CE=value["cross_entropy_nats"], Brier=value["Brier"]) for mode, value in results.items()}, runtime_s=report["runtime_s"])), flush=True)
    return report


def main():
    parser = ArgumentParser()
    parser.add_argument("--workspace", type=Path)
    args = parser.parse_args()
    roots = [args.workspace] if args.workspace else [HERE, *HERE.parents]
    root = next((path for path in roots if path is not None and
                 (path/"output/noise_group_competition_20261120_01/3class/report.json").is_file()), None)
    if root is None:
        raise ValueError("Supply --workspace pointing to the project with the archived reference inputs.")
    out = root/"output/weighted_bias_ablation_20261120_01"
    out.mkdir(parents=True, exist_ok=True)
    write(out/"optimizer_verification.json", verify_gradients())
    reports = {task: run(root, task) for task in ("3class", "4class")}
    summary, by_noise, by_option = [], [], []
    for task, report in reports.items():
        for mode, result in report["metrics"].items():
            scalar = {key: value for key, value in result.items() if key not in (
                "by_noise", "by_option", "bias_centered", "zero_event_choice_probability")}
            summary.append(dict(task=task, mode=mode, images=report["images"], **scalar))
            by_noise.extend(dict(task=task, mode=mode, **cell) for cell in result["by_noise"])
            by_option.extend(dict(task=task, mode=mode, **cell) for cell in result["by_option"])
    csv_write(out/"comparison.csv", summary)
    csv_write(out/"by_noise.csv", by_noise)
    csv_write(out/"by_option.csv", by_option)
    receipt = dict(status="complete_verified", images={task: report["images"] for task, report in reports.items()},
        all_original_sources_unchanged=True, choice_only=True, no_noise_conditioned_bias=True,
        fixed_weight_arms_isolate_bias_effect=True, same_support_matched_regularization_refits=True,
        Gaussian_Poisson_Wang_not_run=True,
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__))
    write(out/"analysis_receipt.json", receipt)
    labels = {"previous_weighted_zero_bias": "وزن‌دار قبلی، بایاس صفر",
              "fixed_previous_weights_bias_CE": "همان نورون‌ها و وزن‌های ثابت؛ فقط بایاس با CE برازش شد",
              "fixed_previous_weights_bias_Pearson": "همان نورون‌ها و وزن‌های ثابت؛ فقط بایاس برای بیشترین همبستگی برازش شد",
              "same_support_refit_zero_bias": "کنترل بازبرازش وزن‌ها با بایاس صفر",
              "same_support_refit_weights_and_bias_CE": "بازبرازش هم‌زمان وزن‌های غیرمنفی و بایاس، با همان نورون‌ها"}
    lines = ["آزمون افزودن بایاس به خوانش وزن‌دار قبلی — ۲۰ نوامبر ۲۰۲۶", "",
        "هر گزینه یک بایاس ثابت برای همهٔ تصاویر و همهٔ نویزها دارد؛ هیچ بایاس مخصوص تصویر یا سطح نویز برازش نشده است.",
        "همهٔ ۵۴۰ و ۷۲۰ تصویر و انتخاب‌های انسانی موجود استفاده شدند. در سه‌کلاسه ۲ و در چهارکلاسه ۳ پارامتر مستقل بایاس داریم.",
        "نورون‌های مرجع ثابت‌اند. در آزمایش اصلی، وزن‌ها هم دقیقاً ثابت‌اند؛ کنترلِ بازبرازش وزن و بایاس جدا ذخیره شده است.",
        "در کنترل‌های بازبرازش، همان جریمه‌های وزن مدل قبلی نگه داشته شدند و بایاس جریمه ندارد.", ""]
    for mode, label in labels.items():
        values = [reports[task]["metrics"][mode] for task in ("3class", "4class")]
        lines.append(f"{label}: r سه‌کلاسه={values[0]['probability_Pearson_r']:.6f}، چهارکلاسه={values[1]['probability_Pearson_r']:.6f}؛ CE برابر {values[0]['cross_entropy_nats']:.6f} و {values[1]['cross_entropy_nats']:.6f}.")
    lines += ["", "این r همبستگی احتمال انتخاب پس از Softmax با فراوانی انتخاب انسانی است. همبستگی ورودی عصبی و logit پس از بایاس، ستون‌های جداگانهٔ comparison.csv هستند.",
        "بایاس، آفست آماری نهایی است؛ یک بار پس از جمع ۳۰ بازه اضافه می‌شود و اسپایک نورون Conv3 نیست. در این مرحله برای آن جریان زمانی زیستی تعریف نشده است.",
        "بایاسهای علامت‌دار با میانگین صفر ذخیره شده‌اند؛ نسخهٔ غیرمنفیِ معادل هم با کسر کمترین بایاس ذخیره شده و احتمال Softmax یکسانی می‌دهد. این جابه‌جایی مشترک در جریان فیزیکی می‌تواند اثر داشته باشد و اجرای Wang محسوب نمی‌شود.",
        "با ورودی عصبی صفر، خروجی مدل دارای بایاس برابر Softmax همان بایاس است و الزاماً یکنواخت نیست.",
        "کد کامل برازش و خوانش در code/ موجود است. apply_weighted_bias.py فقط فعالیت Conv3 و مدل ذخیره‌شده را می‌گیرد؛ پاسخ انسانی یا سطح نویز در اجرای خوانش وارد نمی‌شود.",
        "فایل‌ها و مدل‌های قبلی حفظ شده‌اند؛ هیچ انتشار GitHub در این اجرا انجام نشده است."]
    (out/"README_FA.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    code = out/"code"
    code.mkdir(exist_ok=True)
    for filename in ("fit_bias_ablation.py", "apply_weighted_bias.py"):
        if (HERE/filename).resolve() != (code/filename).resolve():
            shutil.copy2(HERE/filename, code/filename)
    write(out/"model_index.json", {task: {mode: str(out/task/mode/"model.npz") for mode in labels}
                                  for task in reports})
    files = {str(path.relative_to(out)).replace("\\", "/"): digest(path)
             for path in sorted(out.rglob("*")) if path.is_file() and path.name != "manifest.json"}
    write(out/"manifest.json", dict(files_sha256=files, all_original_sources_preserved=True))
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(out.parent))
    print(json.dumps(dict(status="complete_verified", archive=str(archive), archive_bytes=archive.stat().st_size,
                          comparison=summary)), flush=True)


if __name__ == "__main__":
    main()
