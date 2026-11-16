"""Train time-resolved Conv3 option weights at fixed total sensory input."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from tools import fit_k4_conv3_choice_distribution as previous
from tools.fit_joint_conv3_connector import (
    FOLDS, GOAL47, OUTPUT, PANEL_SHA256, RATES_SHA256, TICKS, VISUAL_CACHE_HASHES, WIDTHS, WORK,
    bind, checked, fixed, load_case, observed_targets, rates, read, require, save_arrays,
    save_json, select_scope, task_inputs,
)
from tools.audit_goal47_confirmation_streams import rows_for


TASK = "4class"
EASY = (.68, .74)
FOCAL = ((2, 3), (3, 2))
WINDOWS = np.array([5, 8, 12, 16])
WINDOW_WEIGHTS = np.array([.15, .35, .35, .15])
DESIGNS = ((.40, 66., 4.), (.65, 133., 6.))
CHANNELS = 32
EPS = 1e-12
DEFAULT_OUTPUT = OUTPUT / "k4_joint_full_fit_02"


def physical_basis(counts, reference, half_life_ms, fraction):
    """Mix only option allocation, with a causal trace of the original Conv3 counts."""
    trace = lfilter([1.], [1., -2. ** (-1000. * np.median(WIDTHS) / half_life_ms)], counts, axis=1)
    active = trace.sum(axis=-1, keepdims=True)
    share = np.divide(trace, active, out=np.zeros_like(trace), where=active > 0.)
    p = fraction * (active > 0.)
    return (1. - p) * reference, p * reference.sum(axis=-1, keepdims=True) * share


def integrate(values):
    return np.cumsum(values * WIDTHS[None, :, None], axis=1)[:, WINDOWS-1]


def pooled_probability(scores, scale):
    return np.einsum("c,nck->nk", WINDOW_WEIGHTS, softmax(scale * scores, axis=-1))


def fit_scale(reference, native):
    normal = np.sqrt(np.maximum(5., reference.sum(axis=-1, keepdims=True)))

    def loss(value):
        return previous.cross_entropy(native, pooled_probability(reference / normal, value))

    solution = minimize_scalar(loss, bounds=(.1, 8.), method="bounded")
    require(solution.success and np.isfinite(solution.x), "Unable to calibrate the reference input proxy")
    return float(solution.x)


def optimize(counts, reference, target, native, labels, noise, design):
    fraction, half_life_ms, focal_weight = design
    original = integrate(reference)
    scale = fit_scale(original, native)
    rank_data = previous.Data(
        np.cumsum(counts, axis=1)[:, WINDOWS-1], original, labels, noise, target, native, None,
    )
    channels = previous.rank_channels(rank_data, np.arange(len(labels)), scale, CHANNELS)
    base_hz, design_hz = physical_basis(counts[..., channels], reference, half_life_ms, fraction)
    base, basis = integrate(base_hz), integrate(design_hz)
    normal = np.sqrt(np.maximum(5., original.sum(axis=-1, keepdims=True)))
    offset, transform = scale * base / normal, scale * basis / normal
    masks = [(noise == .92) & (labels == a) for a, _ in FOCAL]
    means = [np.mean(target[mask, b]) for (_, b), mask in zip(FOCAL, masks, strict=True)]

    def loss(packed):
        weights = packed.reshape(CHANNELS, 4)
        probability = softmax(offset + transform @ weights, axis=-1)
        average = np.einsum("nck,c->nk", probability, WINDOW_WEIGHTS)
        result = previous.cross_entropy(target, average)
        derivative = -target / np.maximum(average, EPS) / len(target)
        for (_, b), mask, mean in zip(FOCAL, masks, means, strict=True):
            residual = average[mask, b].mean() - mean
            result += focal_weight * residual**2
            derivative[mask, b] += 2. * focal_weight * residual / mask.sum()
        gradient = probability * (derivative[:, None, :] - (probability * derivative[:, None, :]).sum(-1, keepdims=True))
        gradient *= WINDOW_WEIGHTS[None, :, None]
        result += .08 * np.square(weights - .25).mean()
        diff = transform.reshape(-1, CHANNELS).T @ gradient.reshape(-1, 4)
        diff += .16 * (weights - .25) / packed.size
        return float(result), diff.ravel()

    (images, clocks, rivals), gaps = previous.easy_margins(original, labels, noise)
    signs = np.eye(4)[labels[images]] - np.eye(4)[rivals]
    eq = np.repeat(np.eye(CHANNELS), 4, axis=1)
    neq = (basis[images, clocks, :, None] * signs[:, None, :]).reshape(len(images), -1)
    base_gap = (base[images, clocks] * signs).sum(axis=1)
    # Traces can be silent at onset. In that case the reference already carries the full rate.
    requested_gap = np.minimum(.55 * gaps[images, clocks, rivals], base_gap)
    initial = np.full(CHANNELS*4, .25)
    fit = minimize(loss, initial, method="SLSQP", jac=True, bounds=[(0., 1.)]*initial.size,
                   constraints=(
                       dict(type="eq", fun=lambda x: eq @ x - 1., jac=lambda _: eq),
                       dict(type="ineq", fun=lambda x: neq @ x + base_gap - requested_gap, jac=lambda _: neq),
                   ), options=dict(maxiter=130, ftol=1e-7))
    slack = float(np.min(neq @ fit.x + base_gap - requested_gap, initial=0.))
    require(np.isfinite(fit.x).all() and slack >= -1e-7 and np.max(abs(eq @ fit.x-1.)) <= 1e-9
            and (fit.success or fit.fun < loss(initial)[0]), f"Connector fit failed: {fit.message}")
    weights = fit.x.reshape(CHANNELS, 4)
    weights /= weights.sum(axis=-1, keepdims=True)
    return channels, weights, scale, dict(converged=bool(fit.success), iterations=int(fit.nit),
                                          min_easy_margin_slack=slack, protected_margins=len(images))


def predictions(counts, reference, channels, weights, design):
    fraction, half_life_ms, _ = design
    base, basis = physical_basis(counts[..., channels], reference, half_life_ms, fraction)
    predicted = base + basis @ weights
    np.testing.assert_allclose(predicted.sum(-1), reference.sum(-1), rtol=1e-12, atol=1e-11)
    require(np.isfinite(predicted).all() and (predicted >= 0.).all(), "Fitted rates must be physical")
    return predicted


def fit(output):
    output.mkdir(parents=True, exist_ok=False)
    panel_path = GOAL47 / "panel_01.json"
    panel = fixed(panel_path, PANEL_SHA256)
    protocol = read(checked(panel["protocol"]))
    rows, folds = select_scope(TASK, panel, protocol)
    ids = np.array([r["index"] for r in rows], dtype=np.int64)
    ins = task_inputs(TASK, panel_path)
    visual_path = WORK / "iterative_human_fit/20261031t201300z/frozen_case_analysis_4class/verified/comparison.json"
    visual = dict(path=str(visual_path), sha256=VISUAL_CACHE_HASHES[TASK])
    checked(visual)
    reference_receipt = fixed(GOAL47 / f"rates_{TASK}.json", RATES_SHA256[TASK])
    require(reference_receipt["panel"] == ins["panel"] and reference_receipt["identity"] == ins["identity"],
            "Original physical W0 input is required")
    registration = output / "registration.json"
    save_json(registration, dict(
        schema="k4_joint_conv3_connector_fit_v1", source=bind(__file__), panel=ins["panel"], visual=visual,
        reference_rates=reference_receipt["rates"], designs=[dict(
            fraction=f, half_life_ms=h, focal_weight=w) for f, h, w in DESIGNS], fit_indices=ids.tolist(),
        source_folds=folds, protected_easy_noises=EASY, easy_margin_fraction_ceiling=.55,
        easy_constraint="At least the smaller of 55% of the original margin and the retained reference margin",
        clock_bins=WINDOWS.tolist(),
        scope="Only grouped discovery choices learn the direct weights. Selection of joint candidate settings uses native scores.",
    ))
    case = load_case(visual_path, "trained", "test_noisy", "regional_sum")
    require(case["provenance"]["checkpoint_sha256"] == ins["identity"]["checkpoint_sha256"]
            and list(case["classes"]) == ins["identity"]["classes"], "Frozen Conv3 identity changed")
    labels = np.asarray([row["label"] for row in rows])
    noise = np.asarray([row["noise_level"] for row in rows])
    groups = np.asarray([folds[row["source_id"]] for row in rows])
    original = rows_for(ins["endpoints"], set(ids.tolist()), tuple(range(10)))
    require(len(original) == 10*len(ids), "Full W0 repeat calibration support is required")
    native = np.asarray([np.bincount([original[i, j]["choice"] for j in range(10)
                                    if original[i, j]["choice"] >= 0], minlength=4) for i in ids])
    native = np.divide(native, native.sum(axis=-1, keepdims=True),
                       out=np.full(native.shape, .25), where=native.sum(axis=-1, keepdims=True) > 0.)
    human, _, observations = observed_targets(protocol, TASK, rows)

    def counts_for(indices):
        require(all(all(ins["rows"][i][key] == case["rows"][i][key] for key in ("source_id", "label", "noise_level"))
                    for i in indices), "Conv3 and W0 image rows differ")
        sparse = case["matrices"]["times"][(indices[:, None]*30 + np.arange(30)).ravel()]
        require(np.all(sparse.data == np.rint(sparse.data)) and np.all((sparse.data >= 0) & (sparse.data <= 25)),
                "Expected quantized Conv3 event counts")
        return sparse.toarray().reshape(len(indices), 30, 400, 9).sum(axis=-1)

    counts = counts_for(ids)
    reference = rates(ins["model"].sparse_transform(case, ids), ins["gain"], ins["contrast"])
    original_integrated = integrate(reference)
    mean_scale = np.sqrt(np.maximum(5., original_integrated.sum(axis=-1, keepdims=True)))
    with np.load(checked(reference_receipt["rates"]), allow_pickle=False) as payload:
        np.testing.assert_array_equal(payload["index"], ins["indices"])
        np.testing.assert_array_equal(payload["tick_edges"], TICKS)
        panel_baseline = payload["reference_hz"]
    panel_counts = counts_for(ins["indices"])
    artifacts = []
    for position, design in enumerate(DESIGNS, start=1):
        predicted, reference_probability, candidate_probability = (
            np.empty_like(original_integrated), np.empty_like(human), np.empty_like(human))
        fold_proofs = []
        for fold in range(FOLDS):
            train, valid = groups != fold, groups == fold
            channels, weights, scale, proof = optimize(
                counts[train], reference[train], human[train], native[train], labels[train], noise[train], design)
            fold_proofs.append(proof)
            predicted[valid] = integrate(predictions(counts[valid], reference[valid], channels, weights, design))
            reference_probability[valid] = pooled_probability(original_integrated[valid]/mean_scale[valid], scale)
            candidate_probability[valid] = pooled_probability(predicted[valid]/mean_scale[valid], scale)
        diagnostic_data = previous.Data(None, None, labels, noise, human, native, groups)
        diagnostic = previous.diagnostics(diagnostic_data, (candidate_probability, original_integrated), predicted,
                                          reference_probability)
        channels, weights, _, proof = optimize(counts, reference, human, native, labels, noise, design)
        candidate = predictions(panel_counts, panel_baseline, channels, weights, design)
        directory = output / f"connector_{position}"
        directory.mkdir()
        rate_ref = save_arrays(directory / "rates.npz", dict(
            index=ins["indices"], tick_edges=TICKS, reference_hz=panel_baseline, direct_hz=candidate))
        weight_ref = save_arrays(directory / "weights.npz", dict(channel=channels, choice_weights=weights))
        receipt = dict(schema="joint_conv3_connector_v1", status="connector_inputs_verified", task=TASK,
            source=bind(__file__), panel=ins["panel"], identity=ins["identity"], registration=bind(registration),
            screen_indices=ins["screen"], confirm_indices=ins["confirm"], discovery_images=len(ids),
            discovery_human_observations=observations, direct_fraction=design[0], half_life_ms=design[1],
            focal_weight=design[2], weights=weight_ref, rates=rate_ref, native_connector_rank=position,
            grouped_discovery=dict(folds=fold_proofs, fit=proof, endpoints=diagnostic),
            preserves_reference_total_per_bin=True, raw_human_records_included=False)
        path = directory / "connector.json"
        save_json(path, receipt)
        artifacts.append(bind(path))
        print(f"Connector {position}, discovery loss {diagnostic['candidate_log_loss']:.3f}, "
              f"both focal gains {[round(row['gain'], 4) for row in diagnostic['focal']]}", flush=True)
    save_json(output / "connectors.json", dict(registration=bind(registration), connectors=artifacts))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        fit(args.output.resolve())


if __name__ == "__main__":
    main()
