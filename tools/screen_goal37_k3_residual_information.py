"""Test conditional RFF information on the three archived K3 inner source folds."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from behavioral.research.human_spike_bridge import choice_summary, inner_assignment
from behavioral.research.human_spike_likelihood import EPSILON
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import write_json

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
HEAD = "9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591"
SIGNATURE = "c7a195f91c4bb112ed11280be60c8cbda40eaffb62c1cc2a8e6d403e74f8477d"
CLASSES = ("cow", "dog", "horse")
NOISE = (.68, .74, .80, .86, .92)
RANK = 8
SECONDS = 20.
PENALTY = (.02, .10)
CONTRASTS = np.array([[1., 1.], [-1., 1.], [0., -2.]]) / np.sqrt([2., 6.])
POLICY = dict(early_seconds=.3, full_seconds=1., residual_rank=RANK,
              base_l2=PENALTY[0], residual_l2=PENALTY[1],
              fit_watchdog_seconds=SECONDS, minimum_pooled_relative_CE_gain=.01,
              required_inner_fold_wins=3, nonworse_tolerance=1e-12)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def checked(ref):
    path = Path(ref["path"]).resolve(strict=True)
    require(sha(path) == ref["sha256"], f"Changed input {path.name}")
    return path


def load_plan(path, expected):
    require(sha(path) == expected, "The prospective plan hash differs")
    plan = read(path)
    require(plan["schema"] == "goal37_K3_residual_information_plan_v1"
            and plan["policy"] == POLICY and plan["context"] == "source_0"
            and plan["fixed_head_sha256"] == HEAD and plan["fixed_TRAIN_signature"] == SIGNATURE
            and plan["outer_held_outcomes_allowed"] is False, "Exact registered diagnostic required")
    for name, digest in plan["source_sha256_LF"].items():
        require(source_sha(ROOT / name) == digest, f"Changed numerical source {name}")
    for name in ("goal", "protected_best", "recurrence_review", "temporal_review", "prior_costs"):
        checked(plan[name])
    return plan


def prefix_widths(lengths, seconds):
    starts = np.r_[0., lengths.cumsum()[:-1]]
    return np.clip(seconds - starts, 0., lengths)


def load_inputs(plan):
    refs = plan["inputs"]
    protocol = read(checked(refs["protocol"]))["tasks"]["3class"]
    outer = protocol["folds"]["source"][0]
    feature_plan = read(checked(refs["worker_plan"]))
    spec = next(x for x in feature_plan["contexts"] if x["name"] == "source_0")
    features = feature_plan["features"]
    require(outer["fold"] == 0 and outer["train_signature"] == spec["train_signature"] == SIGNATURE
            and spec["train_rows"] == outer["train_rows"] == 8400
            and tuple(protocol["classes"]) == tuple(features["classes"]) == CLASSES,
            "Original outer source fold or class order differs")
    require(spec["targets"] == refs["counts"] and features["phi"] == refs["phi"],
            "Original source_0 TRAIN targets or feature binding differs")
    samples = features["samples"]
    ids = np.array([i for i, row in enumerate(samples) if row["source_id"] in outer["train_ids"]])
    rows = [samples[i] for i in ids]
    require(len(samples) == 540 and len(ids) == 420 and len({r["source_id"] for r in rows}) == 84
            and len(spec["inner_partitions"]) == 3
            and len({(r["source_id"], r["noise_level"]) for r in rows}) == 420
            and not {r["source_id"] for r in rows} & set(outer["validation_ids"]),
            "Source_0 TRAIN ownership changed")
    with np.load(checked(refs["counts"]), allow_pickle=False) as targets:
        full, train, valid = (targets[key] for key in ("full", "inner_train", "inner_valid"))
    require(full.shape == (540, 3) and train.shape == valid.shape == (3, 540, 3)
            and all(x.dtype == np.float64 and np.isfinite(x).all() and (x >= 0).all()
                    for x in (full, train, valid)), "Invalid archived choice counts")
    np.testing.assert_array_equal(np.flatnonzero(full.sum(1)), ids)
    labels = np.array([r["label"] for r in rows])
    noise = np.array([r["noise_level"] for r in rows])
    assignments = inner_assignment([dict(source_id=r["source_id"], true_label_vision=r["label"])
                                    for r in rows], "source", len(CLASSES))
    inner = np.array([assignments[r["source_id"]] for r in rows])
    for fold, saved in enumerate(spec["inner_partitions"]):
        require(saved["fold"] == fold and saved["train_rows"] == int((inner != fold).sum()) * 20
                and saved["validation_rows"] == int((inner == fold).sum()) * 20,
                "Original inner fold support differs")
        for counts, mask in ((train[fold], inner != fold), (valid[fold], inner == fold)):
            np.testing.assert_array_equal(np.flatnonzero(counts.sum(1)), ids[mask])
            np.testing.assert_allclose(counts.sum(), 1., rtol=0, atol=1e-12)
    cell = labels * len(NOISE) + np.array([NOISE.index(n) for n in noise])
    require(np.array_equal(np.bincount(cell), np.repeat(28, 15)), "All 15 balanced TRAIN cells required")
    masses = full[ids].sum(1)
    fractional = full[ids] / masses[:, None]
    for fold in range(3):
        for array, mask in ((train[fold, ids], inner != fold), (valid[fold, ids], inner == fold)):
            np.testing.assert_allclose(array[mask] / array[mask].sum(1, keepdims=True),
                                       fractional[mask], rtol=0, atol=1e-12)

    seal = read(checked(refs["frozen_input_report"]))
    require(seal["mapping_sha256"] == HEAD and seal["ownTRAIN_signature"] == SIGNATURE
            and seal["held_outcomes_used"] is False and seal["arrays"] == refs["frozen_inputs"]
            and seal["gain_multiplier"] == 16 and seal["contrast"] == .25
            and seal["static_clean_visual_TRAIN_q95"] == 1.0730018794008156,
            "Exact t11 frozen input identity required")
    audited_rows = seal["per_image"]
    require([(r["index"], r["source_id"], r["label"], r["noise_level"]) for r in audited_rows]
            == [(i, r["source_id"], r["label"], r["noise_level"]) for i, r in zip(ids, rows)]
            and all(r["human_valid_choice_count"] == r["human_rows"] == 20 for r in audited_rows),
            "Sealed independent ownTRAIN report differs")
    np.testing.assert_allclose(fractional, [r["human_choice_fraction"] for r in audited_rows],
                               rtol=0, atol=1e-12)
    head_path = checked(refs["head"])
    require(refs["head"]["sha256"] == HEAD, "Protected 9506 head differs")
    head = np.load(head_path, allow_pickle=False)
    phi = np.load(checked(refs["phi"]), mmap_mode="r", allow_pickle=False)[ids]
    require(head.shape == (256, 3) and phi.shape == (420, 30, 256)
            and head.dtype == phi.dtype == np.float64 and np.isfinite(phi).all()
            and np.isfinite(head).all(), "Frozen regional RFF dimensions or dtype differ")
    with np.load(checked(refs["frozen_inputs"]), allow_pickle=False) as frozen:
        for name, value in (("index", ids), ("labels", labels), ("noise", noise),
                            ("source_ids", [r["source_id"] for r in rows])):
            np.testing.assert_array_equal(frozen[name], value)
        lengths = frozen["bin_lengths_seconds"]
        raw = np.maximum(phi @ head, 0.)
        rates = (.25 * raw + .75 * raw.mean(2, keepdims=True)) * (40 * 16 / 1.0730018794008156)
        np.testing.assert_array_equal(raw, frozen["raw_nonnegative_evidence"])
        np.testing.assert_array_equal(rates, frozen["physical_additional_rates_Hz"])
    exact_lengths = np.diff(np.rint(np.linspace(50., 1050., 31) / .1)) * .0001
    np.testing.assert_array_equal(lengths, exact_lengths)
    return dict(ids=ids, labels=labels, noise=noise, cell=cell, inner=inner,
                sources=np.array([r["source_id"] for r in rows]),
                phi=phi, rates=rates, lengths=lengths, full=full[ids],
                train=train[:, ids], valid=valid[:, ids])


def localize(data, refs):
    score = read(checked(refs["t11_objective"]))
    require(score["status"] == "valid" and score["context"] == "source_0"
            and score["actual_output_head_sha256"] == HEAD
            and score["original_TRAIN_signature"] == SIGNATURE
            and score["candidate_endpoint"] == refs["t11_endpoints"]
            and score["ownTRAIN_native_paths"] == 420, "Exact verified t11 bank required")
    endpoints = {}
    owned = set(data["ids"])
    with checked(refs["t11_endpoints"]).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            index = row["index"]
            if index in owned and row["repeat"] == 0:
                require(index not in endpoints, "Duplicate t11 endpoint")
                endpoints[index] = row
    require(set(endpoints) == owned, "Missing t11 ownTRAIN endpoint")
    choices = []
    for i, index in enumerate(data["ids"]):
        row = endpoints[index]
        physical = row["physical_native_path"]
        require((row["source_id"], row["label"], row["noise_level"]) ==
                (data["sources"][i], data["labels"][i], data["noise"][i])
                and row["task"] == "3class" and row["native_seed"] == physical["seed"] == 2026110201
                and row["slot"] == row["expected_slot"] == physical["slot"]
                and row["batch"] == physical["batch"] and physical["version"] == 1
                and row["choice"] in (-1, 0, 1, 2), "Exact t11 ownTRAIN image or stream differs")
        expected = data["lengths"] @ data["rates"][i]
        np.testing.assert_allclose(expected, row["input_mean_hz"], rtol=1e-11, atol=1e-9)
        choices.append(row["choice"])
    choices = np.array(choices)
    results = []
    for seconds in (.3, 1.):
        widths = prefix_widths(data["lengths"], seconds)
        integrals = np.einsum("t,itk->ik", widths, data["rates"])
        last_dog = (integrals[:, :1] > integrals[:, 1:2]).ravel() & (integrals[:, 2] > integrals[:, 1])
        cell = (data["labels"] == 0) & (data["noise"] == .92)
        keep = cell & last_dog
        human = data["full"][keep]
        require(human.sum() > 0, "No original data in focal ownTRAIN cell")
        results.append(dict(elapsed_seconds=seconds, cow92_images=int(cell.sum()),
                            dog_strictly_last_input_images=int(keep.sum()),
                            human_dog_fraction=float(human[:, 1].sum() / human.sum()),
                            native_dog_fraction=float(np.mean(choices[keep] == 1))))
    return dict(ownTRAIN_exact_t11_R0_images=len(choices),
                rank_source="integral of exact t11 additional Poisson Hz on original dt=.1ms grid",
                focal_dog_last=results, new_fits=0, new_native_paths=0)


def states(integrals):
    zero = integrals.sum(1) == 0
    tie = ~zero & ((integrals == integrals.max(1, keepdims=True)).sum(1) != 1)
    return zero, tie


def prepare_design(data, train_counts):
    lengths = data["lengths"]
    early = prefix_widths(lengths, .3)
    rates = data["rates"]
    v_early = np.einsum("t,itk->ik", early, rates)
    v_full = np.einsum("t,itk->ik", lengths, rates)
    early_zero, early_tie = states(v_early)
    full_zero, full_tie = states(v_full)
    physical = np.column_stack((v_early, v_full))
    mass = train_counts.sum(1)
    scale = np.sqrt(mass @ (physical**2) / mass.sum())
    require((scale > 0).all(), "A physical baseline feature has no TRAIN scale")
    baseline = np.column_stack((np.eye(15)[data["cell"]], physical / scale,
                                early_zero, early_tie))
    # Outcome-free, inner-TRAIN weighted residualization and fixed-rank PCA.
    # This block only uses RFF features available by the exact early cutoff.
    phi = np.einsum("t,itd->id", early / early.sum(), data["phi"])
    root_mass = np.sqrt(mass)[:, None]
    projection = np.linalg.lstsq(root_mass * baseline, root_mass * phi, rcond=1e-10)[0]
    residual = phi - baseline @ projection
    _, singular, vectors = np.linalg.svd(root_mass * residual, full_matrices=False)
    require(singular[RANK - 1] > 1e-9, "Insufficient independent residual feature directions")
    directions = vectors[:RANK].T
    score = residual @ directions / singular[:RANK]
    fallback = np.log(v_full + EPSILON) - np.log(v_full.sum(1, keepdims=True) + 3 * EPSILON)
    return baseline, score, dict(zero=full_zero, tie=full_tie, early_zero=early_zero,
                                 early_tie=early_tie, logp=fallback), dict(
        physical_scale=scale, projection=projection, directions=directions,
        residual_scale=singular[:RANK])


def log_probabilities(x, weights, state):
    logits = x @ weights @ CONTRASTS.T
    logp = logits - logsumexp(logits, axis=1, keepdims=True)
    invalid = state["zero"] | state["tie"]
    logp[invalid] = state["logp"][invalid]
    return logp


def objective(flat, x, counts, state, penalty):
    weights = flat.reshape(x.shape[1], 2)
    logp = log_probabilities(x, weights, state)
    delta = counts.sum(1, keepdims=True) * np.exp(logp) - counts
    delta[state["zero"] | state["tie"]] = 0.
    grad = x.T @ delta @ CONTRASTS + 2 * penalty[:, None] * weights
    value = -np.sum(counts * logp) + np.sum(penalty[:, None] * weights**2)
    return float(value), grad.ravel()


def fit(x, counts, state, baseline_width):
    penalty = np.r_[np.full(baseline_width, PENALTY[0]),
                    np.full(x.shape[1] - baseline_width, PENALTY[1])]
    start = np.zeros(x.shape[1] * 2)
    initial, _ = objective(start, x, counts, state, penalty)
    cpu, tick = time.process_time(), time.monotonic()
    calls = 0

    def loss(theta):
        nonlocal calls
        if time.monotonic() - tick >= SECONDS:
            raise TimeoutError("Conditional CPU diagnostic watchdog")
        calls += 1
        return objective(theta, x, counts, state, penalty)

    try:
        solution = minimize(loss, start, jac=True, method="L-BFGS-B",
                            options=dict(maxiter=500, maxls=50, ftol=1e-13, gtol=1e-7))
        value, gradient = objective(solution.x, x, counts, state, penalty)
        norm = float(np.max(np.abs(gradient)))
        good = (solution.success and np.isfinite(solution.x).all() and np.isfinite(value)
                and value <= initial + 1e-12 and norm <= 1e-4)
        result = dict(status="converged" if good else "invalid", success=bool(solution.success),
                      initial=initial, objective=value if np.isfinite(value) else None,
                      gradient_inf=norm if np.isfinite(norm) else None, iterations=int(solution.nit),
                      message=str(solution.message))
        weights = solution.x.reshape(x.shape[1], 2) if good else None
    except TimeoutError as exc:
        result, weights = dict(status="timeout", initial=initial, message=str(exc)), None
    result.update(evaluations=calls, process_seconds=time.process_time() - cpu,
                  wall_seconds=time.monotonic() - tick)
    return result, weights


def diagnostics(counts, logp, state, data):
    p = np.pad(np.exp(logp), ((0, 0), (0, 2)))
    tied = ~state["zero"] & (state["tie"] | ((p[:, :3] == p[:, :3].max(1, keepdims=True)).sum(1) > 1))
    p[tied | state["zero"]] = 0.
    p[tied, 3] = 1.
    p[state["zero"], 4] = 1.
    summary = choice_summary(counts, p, data["labels"], data["noise"])
    h, m = np.asarray(summary["human_matrix"]), np.asarray(summary["model_matrix"])
    require(h.shape == m.shape == (15, 5), "All 15 original choice cells are required")
    bias = (m[:, :3] - h[:, :3]).mean(0)
    cell_CE = []
    for noise, label in summary["groups"]:
        keep = (data["noise"] == noise) & (data["labels"] == label)
        cell_CE.append(float(-(counts[keep] * logp[keep]).sum() / counts[keep].sum()))
    return dict(summary, fractional_CE=float(-(counts * logp).sum() / counts.sum()),
                max_response_bias=float(np.max(np.abs(bias))), signed_response_bias=bias.tolist(),
                tie_fraction=float(m[:, 3].mean()), timeout_fraction=float(m[:, 4].mean()),
                fractional_CE_by_cell=cell_CE,
                scope="Conditional CPU distributions; nuisance labels and probabilities never enter Wang")


def run(plan_ref, data, output, localization):
    with reserve(WORK / "cpu_fit_slots", timeout=60.):
        output.mkdir()
        cpu, tick = time.process_time(), time.monotonic()
        result = dict(schema="goal37_K3_residual_information_result_v1", status="incomplete",
                      plan=plan_ref, localization=localization, records=[], whole_pipeline_validation=False,
                      frozen_head_previously_saw_all_source0_TRAIN=True, held_human_outcomes_read=False,
                      new_native_paths=0, human_fit_accepted=False, goal_complete=False)
        write_json(output / "report.json", result)
        oof = {arm: np.full((420, 3), np.nan) for arm in ("baseline", "residual")}
        common_state = {}
        for fold in range(3):
            train, valid = data["train"][fold], data["valid"][fold]
            base, added, common_state, transform = prepare_design(data, train)
            eligible = data["inner"] == fold
            records, saved = {}, dict(ids=data["ids"][eligible], **transform)
            for arm, x in (("baseline", base), ("residual", np.column_stack((base, added)))):
                record, weights = fit(x, train, common_state, base.shape[1])
                if weights is not None:
                    logp = log_probabilities(x, weights, common_state)
                    record["inner_validation"] = diagnostics(valid, logp, common_state, data)
                    oof[arm][eligible] = logp[eligible]
                    saved[f"{arm}_weights"] = weights
                    saved[f"{arm}_logp"] = logp[eligible]
                records[arm] = record
            path = output / f"inner_{fold}.npz"
            np.savez_compressed(path, **saved)
            result["records"].append(dict(fold=fold, validation_images=int(eligible.sum()),
                                          arms=records, artifact=dict(path=str(path), sha256=sha(path))))
            write_json(output / "report.json", result)
            print(json.dumps(dict(inner_fold=fold, attempts={arm: r["status"] for arm, r in records.items()})),
                  flush=True)
        complete = all(np.isfinite(x).all() for x in oof.values())
        if complete:
            measures = {arm: diagnostics(data["full"], x, common_state, data) for arm, x in oof.items()}
            a, b = measures["baseline"], measures["residual"]
            gain = (a["fractional_CE"] - b["fractional_CE"]) / a["fractional_CE"]
            wins = sum(r["arms"]["residual"]["inner_validation"]["fractional_CE"]
                       < r["arms"]["baseline"]["inner_validation"]["fractional_CE"] - 1e-12
                       for r in result["records"])
            guards = {metric: b[metric] <= a[metric] + 1e-12 for metric in (
                "choice_jsd", "accuracy_mae", "max_response_bias", "tie_fraction", "timeout_fraction")}
            passed = gain >= POLICY["minimum_pooled_relative_CE_gain"] and wins == 3 and all(guards.values())
            result.update(status="information_gate_passed" if passed else "information_gate_not_passed",
                          information_gate_passed=passed, pooled_out_of_inner_fold=measures,
                          pooled_relative_CE_gain=gain, inner_fold_wins=wins, choice_guards=guards)
        else:
            result.update(status="incomplete_invalid_fit", information_gate_passed=False)
        result.update(policy=POLICY, original_TRAIN_images=420, original_TRAIN_human_rows=8400,
                      fixed_input_reconstructed_byte_exact=True,
                      raw_input_states={key: int(common_state[key].sum()) for key in (
                          "early_zero", "early_tie", "zero", "tie")},
                      nuisance_true_class_noise_only_diagnostic=True, native_escalation_automatic=False,
                      actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - tick)
        write_json(output / "report.json", result)
        return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("inspect", "run"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    args = cli.parse_args()
    plan = load_plan(args.plan, args.sha256)
    data = load_inputs(plan)
    output = Path(plan["output"]).resolve()
    require(output.is_relative_to(WORK) and output.parent.is_dir(),
            "Registered output must be inside the work tree")
    localization = localize(data, plan["inputs"])
    if args.action == "inspect":
        print(json.dumps(dict(status="ready_for_review", images=len(data["ids"]),
                              inner_image_counts=np.bincount(data["inner"]).tolist(),
                              exact_physical_Hz_reproduced=True, output_exists=output.exists(),
                              held_human_outcomes_read=False, fits=0, localization=localization)))
        return
    require(shutil.disk_usage(output.parent).free >= 129 * 2**20,
            "Insufficient headroom for diagnostic output and preserved downloads")
    report = run(dict(path=str(args.plan.resolve()), sha256=args.sha256), data, output, localization)
    print(json.dumps({key: report[key] for key in ("status", "information_gate_passed")}))


if __name__ == "__main__":
    main()
