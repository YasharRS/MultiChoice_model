"""One projected Gauss–Newton step per K4 ownTRAIN fold and supervision arm."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from behavioral.research import human_spike_bridge as bridge
from behavioral.research.dual_supervision_bridge import visual_counts
from behavioral.research.human_spike_likelihood import crossentropy
from tools.continue_goal37_dual_supervision import load_targets
from tools.cpu_fit_slots import reserve
from tools.fit_dual_supervision_bridge import binding, checked, read
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.vision_artifacts import RESERVE_BYTES


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work" / "pooled_human_fit_20261111_v37"
INSPECTION = WORK / "K4_dual_input_inspection_01.json"
CONVEX = ROOT / "research" / "GOAL37_K4_CONVEX_DUAL_REVIEW_20261111.json"
COMPOSITION = ROOT.parent / "work" / "kaggle_parallel_vision" / "goal37-sensory-composition-20261111t032102z" / "ownTRAIN_choice_review_01.json"
SCHEMA = "goal37_k4_one_step_physical_brier_plan_v1"
LAMBDAS = (0., .25)
ALPHA = .01
STEPS = (1., .5, .25, .125, .0625)
TOL = 1e-12
FORECAST_BYTES = 2**20
SOLVE_TOL = 1e-8


def require(test, message):
    if not test:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def artifact(path):
    path = Path(path).resolve()
    require(path.is_relative_to(WORK.resolve()) and path.parent.is_dir() and not path.exists(),
            "Use an unused path under Goal37 work")
    return path


def source_bindings():
    paths = (Path(__file__), ROOT / "tools/continue_goal37_dual_supervision.py",
             ROOT / "tools/fit_dual_supervision_bridge.py", ROOT / "behavioral/research/human_spike_bridge.py",
             ROOT / "behavioral/research/human_spike_likelihood.py", ROOT / "behavioral/research/dual_supervision_bridge.py")
    return [binding(path) for path in paths]


def register(path, output):
    start = time.process_time()
    path, output = artifact(path), artifact(output)
    original, convex, composition = read(INSPECTION), read(CONVEX), read(COMPOSITION)
    require(original["status"] == "verified_inputs_no_fit" and original["task"] == "4class"
            and len(original["contexts"]) == 1 and original["contexts"][0]["name"] == "source_0"
            and convex["status"] == "verified_all_six_converged_visual_mix_negative"
            and composition["status"] == "verified_independent_choice_recount"
            and composition["choice_qualified"] is False and not composition["held_outcomes_scored"],
            "Require the independently sealed original K4 and both failed comparison branches")
    context, = original["contexts"]
    features = original["features"]
    for item in (original["protocol"], context["targets"], original["clean_visual_samples"],
                 *(features[key] for key in ("phi", "clean_phi", "prior", "fixed_visual_mapping"))):
        checked(item)
    require(features["baseline_scale95"] == convex["original_clean_TRAIN_q95"] == 1.1304641207245285
            and context["train_rows"] == 11200, "Original visual scale or sample support changed")
    require(shutil.disk_usage(WORK).free >= RESERVE_BYTES + FORECAST_BYTES, "Insufficient save reserve")
    document = dict(schema=SCHEMA, status="registered_before_one_step_fits", recorded_at=utc(),
        source_bindings=source_bindings(), inspection=binding(INSPECTION), prior_costs=binding(COMPOSITION),
        previous_signed_softmax_control=binding(CONVEX), protocol=original["protocol"], original_train=context,
        output=str(output), task="4class", context="source_0", frozen_q95=features["baseline_scale95"],
        frozen_gain=features["native_gain"], alpha=ALPHA, lambdas=list(LAMBDAS), backtracking=list(STEPS),
        solve_relative_residual_tolerance=SOLVE_TOL, objective_tolerance=TOL, attempts=6,
        step_acceptance="First fixed step giving strict exact nonlinear regularized TRAIN loss decrease and physical Hz domain. "
                        "One projected linear solve per arm/fold, no validation-informed damping.",
        objective="Balanced fractional human Brier on duration-integrated ReLU evidence divided by its total, plus "
                  "lambda times separately balanced clean visual-label Brier, plus alpha times squared distance to W0. "
                  "Zero total is a timeout with zero class mass; no pseudo-evidence. No intercept.",
        radial_constraint="Frobenius dot(W0, delta)=0; positive regularization makes the constrained local solve unique.",
        gate="All six accepted steps, pooled physical CE nonworse and JSD/accuracy MAE strictly better than both exact "
             "W0 and matched lambda0 for lambda.25. Original above-chance balanced accuracy, positive class recall, "
             "fixed q95 and physical Hz domain. A source_0 screen does not qualify a native model.",
        raw_rates="Only original per-bin unnormalized nonnegative evidence at the fixed q95 can drive Wang.",
        forecast_output_bytes=FORECAST_BYTES, save_reserve_bytes=RESERVE_BYTES,
        final_refits=0, new_native_paths=0, held_human_outcomes_read=False,
        registration_process_seconds=time.process_time()-start)
    with state_lock(path):
        require(not path.exists(), "Preserve the first prospective registration")
        write_json(path, document)
    return binding(path)


def probabilities(mass):
    total = mass.sum(axis=1)
    return np.divide(mass, total[:, None], where=total[:, None] > 0., out=np.zeros_like(mass)), total


def balanced_targets(counts):
    mass = counts.sum(axis=1)
    require(np.all(mass > 0.), "Pass exactly the registered active TRAIN rows")
    return counts / mass[:, None], mass / mass.sum()


def brier(p, total, target, mass):
    # Human and clean one-hot labels have zero mass in the timeout state.
    return float(np.dot(mass, np.sum((p - target)**2, axis=1) + (total == 0.)))


def physical(weights, phi, lengths, scale, gain):
    evidence = bridge.evidence(phi, weights)
    integrated = np.einsum("ntk,t->nk", evidence, lengths)
    p, total = probabilities(integrated)
    hz = float(evidence.max()) * (40. * gain / scale)
    diagnostics = dict(zero_integrated_paths=int(np.count_nonzero(total == 0.)),
        minimum_positive_integrated_mass=float(total[total > 0.].min()) if np.any(total > 0.) else None,
        mean_integrated_mass=float(total.mean()), maximum_additional_hz=hz, maximum_step_probability=hz * .0001)
    return evidence, p, total, diagnostics


def normal_equations(phi, prior, lengths, targets):
    """Accumulate the physical quotient-rule Jacobian in bounded chunks."""
    q, weights = targets
    shape = prior.size
    gram = np.zeros((shape, shape))
    rhs = np.zeros(shape)
    radial = prior.T.ravel()
    max_gauge_error = 0.
    for i in range(0, len(phi), 128):
        block = phi[i:i+128]
        z = block @ prior
        p, total = probabilities(np.einsum("ntk,t->nk", np.maximum(z, 0.), lengths))
        mass_gradient = np.einsum("t,ntk,ntd->nkd", lengths, z > 0., block)
        jac_scale = np.eye(prior.shape[1])[None] - p[:, :, None]
        jac_scale = np.divide(jac_scale, total[:, None, None], where=total[:, None, None] > 0.,
                              out=np.zeros_like(jac_scale))
        jac = (jac_scale[..., None] * mass_gradient[:, None]).reshape(len(block), prior.shape[1], shape)
        max_gauge_error = max(max_gauge_error, float(np.max(abs(jac @ radial))))
        weighted = np.sqrt(weights[i:i+128, None])
        jac *= weighted[:, :, None]
        design = jac.reshape(-1, shape)
        residual = ((p - q[i:i+128]) * weighted).ravel()
        gram += design.T @ design
        rhs += design.T @ residual
    require(max_gauge_error <= 1e-10, "Exact evidence scaling must be a local null direction")
    return gram, rhs, max_gauge_error


def solve_projected(human, visual, prior, mixing):
    gram, grad = human[0] + mixing * visual[0], human[1] + mixing * visual[1]
    gram.flat[::len(gram)+1] += ALPHA
    radial = prior.T.ravel()
    radial = radial / np.linalg.norm(radial)
    factor = cho_factor(gram, check_finite=True)
    raw, gauge = cho_solve(factor, np.column_stack((-grad, radial))).T
    multiplier = float(np.dot(radial, raw) / np.dot(radial, gauge))
    delta = raw - multiplier * gauge
    error = np.linalg.norm(gram @ delta + grad + multiplier * radial) / max(np.linalg.norm(grad), 1e-15)
    orthogonality = abs(float(np.dot(radial, delta)))
    require(np.isfinite(delta).all() and error <= SOLVE_TOL and orthogonality <= SOLVE_TOL,
            "Projected regularized normal equations failed the residual check")
    return delta.reshape(prior.T.shape).T, dict(normal_equation_relative_residual=float(error),
        radial_projection_absolute_residual=orthogonality, local_directional_derivative=float(2*np.dot(grad, delta)),
        human_jacobian_gauge_error=human[2], visual_jacobian_gauge_error=visual[2])


def validation(weights, phi, labels, noise, lengths, counts, scale, gain):
    evidence, p, total, rates = physical(weights, phi, lengths, scale, gain)
    probabilities6 = bridge.diagnostic_probabilities(evidence, lengths)
    diagnostic = bridge.choice_summary(counts, probabilities6, labels, noise)
    target, mass = balanced_targets(counts)
    return dict(validation_human_CE=crossentropy(weights, phi, counts, lengths),
                validation_human_Brier=brier(p, total, target, mass), diagnostics=diagnostic, physical=rates)


def attempt(human, visual, prior, mix, x, clean, targets, visual_targets, lengths, scale, gain):
    def exact(weights):
        _, p, total, human_rates = physical(weights, x, lengths, scale, gain)
        _, cv, cv_total, visual_rates = physical(weights, clean, lengths, scale, gain)
        h, v = brier(p, total, *targets), brier(cv, cv_total, *visual_targets)
        penalty = ALPHA * float(np.sum((weights-prior)**2))
        return dict(loss=h + mix*v + penalty, human_Brier=h, clean_visual_Brier=v, regularizer=penalty,
                    human_physical=human_rates, visual_physical=visual_rates)

    delta, proof = solve_projected(human, visual, prior, mix)
    initial = exact(prior)
    records = []
    for step in STEPS:
        w = prior + step*delta
        value = exact(w)
        valid = (np.isfinite(value["loss"]) and value["loss"] < initial["loss"] - TOL
                 and all(0 <= value[key]["maximum_step_probability"] <= 1.
                         for key in ("human_physical", "visual_physical")))
        records.append(dict(step=step, accepted=bool(valid), **value))
        if valid:
            return dict(status="accepted_one_step", step=step, initial=initial, search=records, solver=proof), w, delta
    return dict(status="no_accepted_step", step=None, initial=initial, search=records, solver=proof), None, delta


def summarize(rows, scale):
    def average(values):
        scores = [row["diagnostics"] for row in values]
        out = {key: float(np.mean([r[key] for r in scores])) for key in ("choice_jsd", "accuracy_mae", "argmax_balanced_accuracy")}
        return dict(out, recall=np.mean([row["recall"] for row in scores], axis=0).tolist(),
                    human_CE=float(np.mean([r["validation_human_CE"] for r in values])),
                    human_Brier=float(np.mean([r["validation_human_Brier"] for r in values])),
                    maximum_step_probability=max(r["physical"]["maximum_step_probability"] for r in values),
                    zero_integrated_paths=sum(r["physical"]["zero_integrated_paths"] for r in values))

    baseline = average([row["validation_W0"] for row in rows if row["mixing"] == 0.])
    arms = {str(mix): [row["validation"] for row in rows if row["mixing"] == mix and row["status"] == "accepted_one_step"]
            for mix in LAMBDAS}
    summary = {mix: average(values) if len(values) == 3 else None for mix, values in arms.items()}
    a, b = summary["0.0"], summary["0.25"]
    gates = dict(all_six_steps_accepted=all(value is not None for value in summary.values()))
    if gates["all_six_steps_accepted"]:
        gates.update(lambda0_passes_original_visual_guards=bridge.qualify(a, baseline, positive_scale=scale,
                      maximum_step_probability=a["maximum_step_probability"], k=4),
                     dual_passes_original_visual_guards=bridge.qualify(b, baseline, positive_scale=scale,
                      maximum_step_probability=b["maximum_step_probability"], k=4),
                     dual_improves_matched_lambda0_choices=all(b[key] < a[key] - TOL for key in ("choice_jsd", "accuracy_mae")),
                     dual_validation_CE_nonworse_than_both=b["human_CE"] <= min(a["human_CE"], baseline["human_CE"]) + TOL)
    return dict(visual_prior=baseline, by_lambda=summary, guards=gates,
                dual_supervision_screen_passed=all(gates.get(key, False) for key in (
                    "all_six_steps_accepted", "dual_passes_original_visual_guards", "dual_improves_matched_lambda0_choices",
                    "dual_validation_CE_nonworse_than_both")))


def run(path, digest):
    started = time.process_time()
    require(binding(path)["sha256"] == digest, "Prospective registration hash differs")
    plan = read(path)
    require(plan["schema"] == SCHEMA and plan["status"] == "registered_before_one_step_fits"
            and plan["source_bindings"] == source_bindings() and plan["lambdas"] == list(LAMBDAS)
            and plan["backtracking"] == list(STEPS) and plan["alpha"] == ALPHA and plan["attempts"] == 6,
            "Prospective physical Brier method changed")
    output = artifact(plan["output"])
    original = read(checked(plan["inspection"]))
    checked(plan["prior_costs"])
    checked(plan["previous_signed_softmax_control"])
    protocol = read(checked(plan["protocol"]))["tasks"]["4class"]["folds"]["source"][0]
    feature = original["features"]
    samples = feature["samples"]
    train_sources = set(protocol["train_ids"])
    ids = np.array([sample["source_id"] in train_sources for sample in samples])
    train, valid = load_targets(original)
    require(original["contexts"] == [plan["original_train"]] and protocol["train_signature"] == plan["original_train"]["train_signature"]
            and int(ids.sum()) == 560 and np.all(((train + valid).sum(2) > 0.) == ids)
            and [int(np.count_nonzero(v.sum(1))) for v in train] == [360, 380, 380], "Original source-grouped TRAIN partitions changed")
    noisy = np.load(checked(feature["phi"]), mmap_mode="r", allow_pickle=False)[ids]
    clean = np.load(checked(feature["clean_phi"]), mmap_mode="r", allow_pickle=False)
    prior = np.load(checked(feature["prior"]), allow_pickle=False)
    with np.load(checked(feature["fixed_visual_mapping"]), allow_pickle=False) as visual_model:
        require(np.array_equal(prior, visual_model["weights"]), "Exact original visual weights changed")
    visual_rows = read(checked(original["clean_visual_samples"]))
    visual = balanced_targets(visual_counts(np.array([r["label"] for r in visual_rows if r["noise_level"] == 0.]), 4))
    train, valid = train[:, ids], valid[:, ids]
    labels, noises = (np.asarray([r[key] for r in samples])[ids] for key in ("label", "noise_level"))
    lengths = np.array(feature["lengths_s"])
    scale, gain = plan["frozen_q95"], plan["frozen_gain"]
    require(noisy.shape == (560,30,256) and clean.shape == (1496,30,256) and prior.shape == (256,4)
            and all(x.dtype == np.float64 and np.isfinite(x).all() for x in (noisy, clean, prior))
            and scale == feature["baseline_scale95"] and gain == feature["native_gain"], "Exact frozen head/features changed")
    with state_lock(output.with_suffix(".lock")), reserve(ROOT.parent / "work" / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        require(shutil.disk_usage(WORK).free >= RESERVE_BYTES + FORECAST_BYTES, "Insufficient save reserve")
        output.mkdir()
        rows = []
        visual_normal = normal_equations(clean, prior, lengths, visual)
        for fold in range(3):
            ti, vi = train[fold].sum(1) > 0., valid[fold].sum(1) > 0.
            x, vx = noisy[ti], noisy[vi]
            h = balanced_targets(train[fold, ti])
            human = normal_equations(x, prior, lengths, h)
            baseline = validation(prior, vx, labels[vi], noises[vi], lengths, valid[fold, vi], scale, gain)
            for mix in LAMBDAS:
                cpu = time.process_time()
                prefix = output / f"fold{fold}_lambda{str(mix).replace('.', 'p')}"
                write_json(prefix.with_suffix(".intent.json"), dict(plan=binding(path), fold=fold, mixing=mix, recorded_at=utc()))
                row = dict(fold=fold, mixing=mix, validation_W0=baseline)
                try:
                    record, weights, delta = attempt(human, visual_normal, prior, mix, x, clean, h, visual, lengths, scale, gain)
                    model = prefix.with_suffix(".npz")
                    np.savez_compressed(model, direction=delta, **({"weights": weights} if weights is not None else {}))
                    row.update(record, weights=binding(model))
                    if weights is not None:
                        row["validation"] = validation(weights, vx, labels[vi], noises[vi], lengths, valid[fold, vi], scale, gain)
                except (np.linalg.LinAlgError, ValueError, FloatingPointError) as error:
                    row.update(status="invalid_preserved", error_type=type(error).__name__, error=str(error))
                row.update(attempt_process_seconds=time.process_time()-cpu)
                proof = prefix.with_suffix(".json")
                write_json(proof, row)
                rows.append(dict(row, record=binding(proof)))
                print(json.dumps(dict(fold=fold, mixing=mix, status=row["status"], step=row.get("step"))), flush=True)
        result = dict(schema="goal37_k4_one_step_physical_brier_result_v1", status="complete", recorded_at=utc(),
            registration=binding(path), source_bindings=source_bindings(), prior_costs=plan["prior_costs"],
            attempts=rows, summary=summarize(rows, scale), fitted_single_steps=sum(r["status"] == "accepted_one_step" for r in rows),
            task="4class", context="source_0", ownTRAIN_images=560, ownTRAIN_observations=11200, clean_visual_TRAIN_images=1496,
            held_human_outcomes_read=False, native_qualified=False, new_native_paths=0, final_refits=0,
            human_fit_accepted=False, goal_complete=False, actual_process_seconds=time.process_time()-started)
        path = output / "comparison.json"
        write_json(path, result)
        return binding(path)


def main():
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    for command in ("register", "run"):
        child = actions.add_parser(command)
        child.add_argument("--registration", type=Path, required=True)
        if command == "register":
            child.add_argument("--output", type=Path, required=True)
        else:
            child.add_argument("--registration-sha256", required=True)
    args = cli.parse_args()
    result = register(args.registration, args.output) if args.action == "register" else run(args.registration, args.registration_sha256)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
