"""Refit direct Conv3 rates on pooled human choices with W0 held fixed."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from tools.fit_joint_conv3_connector import (
    FOLDS, GOAL47, OUTPUT, PANEL_SHA256, RATES_SHA256, TICKS, VISUAL_CACHE_HASHES, WIDTHS, WORK,
    bind, checked, fixed, load_case, observed_targets, rates, read, remove_cell_means,
    require, save_arrays, save_json, select_scope, task_inputs,
)
from tools.audit_goal47_confirmation_streams import rows_for


TASK = "4class"
EASY = (.68, .74)
WINDOWS = np.asarray([5, 8, 12, 16])
CLOCK_WEIGHTS = np.asarray([.15, .35, .35, .15])
FRACTIONS = (.2, .45, .65)
BUDGETS = (24, 48)
FOCAL = ((2, 3), (3, 2))
PROTECT_FRACTION = .45
EPS = 1e-10


@dataclass
class Data:
    doses: np.ndarray
    reference: np.ndarray
    labels: np.ndarray
    noise: np.ndarray
    human: np.ndarray
    native: np.ndarray
    groups: np.ndarray


def targets(data, rows):
    labels, noise = data.labels[rows], data.noise[rows]
    focal = [(labels == a) & (noise == .92) for a, _ in FOCAL]
    return labels, noise, focal


def probabilities(scores):
    return np.exp(scores - logsumexp(scores, axis=-1, keepdims=True))


def clock_mean(values):
    return np.einsum("nck,c->nk", values, CLOCK_WEIGHTS)


def calibrated_scale(reference, native):
    total = reference.sum(axis=-1, keepdims=True)
    normal = np.sqrt(np.maximum(total, 5.))
    standardized = reference / normal

    def cross_entropy(slope):
        p = clock_mean(probabilities(slope * standardized))
        return -float(np.mean(np.sum(native * np.log(np.maximum(p, EPS)), axis=1)))

    fit = minimize_scalar(cross_entropy, bounds=(.1, 8.), method="bounded")
    require(fit.success, "W0 probability calibration failed")
    return float(fit.x)


def rank_channels(data, rows, slope, count):
    ref = data.reference[rows]
    p = clock_mean(probabilities(slope * ref / np.sqrt(np.maximum(ref.sum(axis=-1, keepdims=True), 5.))))
    residual = data.human[rows] - p
    labels, noise, focal = targets(data, rows)
    for (_, answer), mask in zip(FOCAL, focal, strict=True):
        residual[mask, answer] *= 3.
    x = np.einsum("ncf,c->nf", data.doses[rows], CLOCK_WEIGHTS)
    cells = np.unique(noise, return_inverse=True)[1] * 4 + labels
    a, b = remove_cell_means(x, cells), remove_cell_means(residual, cells)
    x -= x.mean(axis=0)
    residual -= residual.mean(axis=0)
    scale = np.maximum(np.sqrt(np.mean(x*x, axis=0))*len(x), EPS)
    signal = (.55 * x.T @ residual + .45 * a.T @ b) / scale[:, None]
    rank = np.linalg.norm(signal, axis=1)
    return np.sort(np.argsort(-rank, kind="stable")[:count])


def easy_margins(reference, labels, noise):
    other = np.arange(4)[None, None, :] != labels[:, None, None]
    true = reference[np.arange(len(labels))[:,None], np.arange(reference.shape[1]), labels[:,None]]
    gaps = true[..., None] - reference
    protected = (np.isin(noise, EASY)[:,None] & (np.min(np.where(other, gaps, np.inf), axis=-1) > EPS))
    protected[:, 0] = False
    return np.nonzero(protected[..., None] & other), gaps


def fit_weights(data, rows, fraction, count):
    r, y = data.reference[rows], data.human[rows]
    labels, noise, focal = targets(data, rows)
    slope = calibrated_scale(r, data.native[rows])
    features = rank_channels(data, rows, slope, count)
    x = data.doses[rows][:,:,features]
    total = r.sum(axis=-1, keepdims=True)
    base_weights = np.full((count, 4), np.median(total[:,1]) / (4*np.median(x[:,1].sum(axis=-1))))
    require(np.isfinite(base_weights).all() and base_weights.min() > 0., "Selected channels were silent")
    scale = base_weights[0,0]
    base = (1.-fraction)*r
    normal = np.sqrt(np.maximum(total, 5.))
    offset = slope * base / normal
    scaled = (slope*fraction*scale/normal)*x
    focal_targets = np.asarray([y[mask, b].mean() for (_, b), mask in zip(FOCAL, focal, strict=True)])

    def objective(packed):
        weights = packed.reshape(count,4)
        direct = x @ (scale*weights)
        individual = probabilities(offset + scaled @ weights)
        pooled = clock_mean(individual)
        loss = -np.mean(np.sum(y*np.log(np.maximum(pooled, EPS)), axis=1))
        dp = -y / np.maximum(pooled, EPS) / len(rows)
        for (_, answer), mask, target in zip(FOCAL, focal, focal_targets, strict=True):
            error = pooled[mask, answer].mean() - target
            loss += 3.*error**2
            dp[mask, answer] += 6.*error / mask.sum()
        ds = individual * (dp[:,None,:] - (individual*dp[:,None,:]).sum(axis=-1, keepdims=True))
        ds *= CLOCK_WEIGHTS[None,:,None]
        grad = (scaled.reshape(-1, count).T @ ds.reshape(-1, 4))
        dose_error = (direct.sum(axis=-1, keepdims=True)-total)/np.maximum(total, 8.)
        loss += .15*np.mean(dose_error**2) + .006*np.mean(weights**2)
        dose_gradient = .3*dose_error / np.maximum(total, 8.) / total.size
        grad += scale * (x.reshape(-1, count).T @ dose_gradient.reshape(-1,1)) + .012*weights/weights.size
        return float(loss), grad.ravel()

    (i, j, rival), gaps = easy_margins(r, labels, noise)
    axis = np.eye(4)[labels[i]] - np.eye(4)[rival]
    coefficients = (fraction*scale*x[i,j,:,None] * axis[:,None,:]).reshape(len(i), -1)
    min_gap = min(PROTECT_FRACTION, 1.-fraction) * gaps[i,j,rival]
    slack = (1.-fraction)*gaps[i,j,rival]-min_gap
    constraint = dict(type="ineq", fun=lambda q: coefficients @ q + slack, jac=lambda q: coefficients)
    fit = minimize(objective, np.ones(count*4), jac=True, bounds=[(0.,8.)]*(count*4),
                   constraints=[constraint], method="SLSQP", options=dict(maxiter=125, ftol=2e-8))
    worst = float(np.min(constraint["fun"](fit.x), initial=0.))
    require(np.isfinite(fit.x).all() and worst >= -1e-7, "Easy-image fit constraint failed")
    require(fit.success or fit.fun < objective(np.ones(count*4))[0], f"Connector optimization failed: {fit.message}")
    return features, (scale*fit.x).reshape(count,4), dict(slope=slope, converged=bool(fit.success),
        iterations=int(fit.nit), worst_train_easy_margin_slack=worst, easy_margin_constraints=len(i))


def predict(data, rows, features, weights, fraction, slope):
    ref = data.reference[rows]
    signal = (1.-fraction)*ref + fraction*(data.doses[rows][:,:,features] @ weights)
    normal = np.sqrt(np.maximum(ref.sum(axis=-1, keepdims=True), 5.))
    return signal, clock_mean(probabilities(slope*signal/normal)), clock_mean(probabilities(slope*ref/normal))


def cross_entropy(human, predicted):
    return -float(np.mean(np.sum(human * np.log(np.maximum(predicted, EPS)), axis=1)))


def diagnostics(data, a, b, direct_rates):
    p, ref = a
    labels, noise, focal = targets(data, np.arange(len(data.labels)))
    easy = []
    for value in EASY:
        use = noise == value
        # A correct sensory leader is available for every clock regardless of neural timeout.
        flags = ref[use,1:].argmax(axis=-1) == labels[use,None]
        corrected = b[use,1:].argmax(axis=-1) == labels[use,None]
        easy.append(dict(noise=value, previous_correct=int(flags.sum()), fitted_correct=int(corrected.sum()),
                         previously_correct_lost=int((flags & ~corrected).sum())))
    human_nll, ref_nll = cross_entropy(data.human, p), cross_entropy(data.human, direct_rates)
    focal_report = []
    for (label, rival), mask in zip(FOCAL, focal, strict=True):
        target = float(data.human[mask,rival].mean())
        previous, candidate = float(direct_rates[mask,rival].mean()), float(p[mask,rival].mean())
        focal_report.append(dict(label=label, rival=rival, human=target, reference=previous, candidate=candidate,
                                 gain=abs(previous-target)-abs(candidate-target)))
    jsd = []
    for arm in (direct_rates, p):
        middle = .5*(arm + data.human)
        orig = np.sum(data.human*np.log(np.maximum(data.human, EPS)/np.maximum(middle, EPS)), axis=1)
        pred = np.sum(arm*np.log(np.maximum(arm, EPS)/np.maximum(middle, EPS)), axis=1)
        jsd.append(float(np.mean(orig+pred)/(2.*np.log(2.))))
    return dict(reference_log_loss=ref_nll, candidate_log_loss=human_nll, log_loss_gain=ref_nll-human_nll,
                reference_JSD=jsd[0], candidate_JSD=jsd[1], focal=focal_report, easy=easy)


def rank_candidate(result):
    cv = result["discovery_cv"]
    easy_loss = sum(max(0,row["previous_correct"]-row["fitted_correct"]) for row in cv["easy"])
    focal = [value["gain"] for value in cv["focal"]]
    return (easy_loss > 0, easy_loss, not all(g > 0 for g in focal), -min(focal),
            -cv["log_loss_gain"], result["features"])


def fit(output):
    output.mkdir(parents=True, exist_ok=False)
    panel_path = GOAL47/"panel_01.json"
    panel = fixed(panel_path, PANEL_SHA256)
    protocol = read(checked(panel["protocol"]))
    rows, folds = select_scope(TASK, panel, protocol)
    ids = np.array([r["index"] for r in rows], dtype=np.int64)
    ins = task_inputs(TASK, panel_path)
    visual_path = WORK/"iterative_human_fit/20261031t201300z/frozen_case_analysis_4class/verified/comparison.json"
    visual = dict(path=str(visual_path), sha256=VISUAL_CACHE_HASHES[TASK])
    checked(visual)
    reference_path = GOAL47/f"rates_{TASK}.json"
    reference_receipt = fixed(reference_path, RATES_SHA256[TASK])
    require(reference_receipt["panel"] == ins["panel"] and reference_receipt["identity"] == ins["identity"],
            "Archived rates must be the original W0 inputs")
    registration = output/"registration.json"
    save_json(registration, dict(schema="k4_conv3_full_choice_fit_registration_v1", source=bind(__file__),
        visual=visual, panel=bind(panel_path), prior_W0_rates=bind(reference_path), discovery_sources_by_fold=folds,
        fit_indices=ids.tolist(), fractions=FRACTIONS, channel_budgets=BUDGETS, clocks_bins=WINDOWS.tolist(),
        clock_weights=CLOCK_WEIGHTS.tolist(), easy_noises=EASY, focal=FOCAL, focal_noise=.92,
        easy_minimum_preserved_input_margin=PROTECT_FRACTION,
        objective="Full human four-option cross entropy, both reciprocal high-noise probability errors, "
                  "preserved positive easy input margins, and dose and weight regularization",
        selection="Prefer preserving easy sensory accuracy at each level; then improve both focal directions, "
                  "worst focal and full-distribution gain; only group-held discovery sources are used"))
    case = load_case(visual_path,"trained","test_noisy","regional_sum")
    require(case["provenance"]["checkpoint_sha256"] == ins["identity"]["checkpoint_sha256"]
            and list(case["classes"]) == ins["identity"]["classes"], "Frozen Conv3 identity changed")
    for i in (*ids, *ins["indices"]):
        require(all(ins["rows"][i][key] == case["rows"][i][key] for key in ("source_id","label","noise_level")),
                "Feature and W0 rows are misaligned")
    labels = np.asarray([row["label"] for row in rows])
    noise = np.asarray([row["noise_level"] for row in rows])
    groups = np.asarray([folds[row["source_id"]] for row in rows])
    original = rows_for(ins["endpoints"], set(ids.tolist()), tuple(range(10)))
    require(len(original) == 10*len(ids), "Full W0 repeat calibration support is required")
    native = np.asarray([np.bincount([original[i,j]["choice"] for j in range(10)
                         if original[i,j]["choice"] >= 0], minlength=4) for i in ids])
    human, _, count = observed_targets(protocol, TASK, rows)
    native = np.divide(native, native.sum(axis=-1, keepdims=True),
                       out=np.full(native.shape,.25), where=native.sum(axis=-1, keepdims=True)>0)
    times = case["matrices"]["times"]
    pooled = times[(ids[:,None]*30+np.arange(30)).ravel()].toarray().reshape(len(ids),30,400,9).sum(axis=-1)
    raw_ref = rates(ins["model"].sparse_transform(case,ids), ins["gain"], ins["contrast"])
    ref = np.cumsum(raw_ref*WIDTHS[None,:,None], axis=1)[:,WINDOWS-1]
    data = Data(np.cumsum(pooled,axis=1)[:,WINDOWS-1],ref,labels,noise,human,native,groups)
    candidates = []
    for fraction in FRACTIONS:
        for budget in BUDGETS:
            output_rates, output_p, output_ref_p = np.empty_like(ref), np.empty_like(human), np.empty_like(human)
            checks = []
            for fold in range(FOLDS):
                train, valid = map(np.flatnonzero, (groups != fold, groups == fold))
                features, weights, proof = fit_weights(data, train, fraction, budget)
                output_rates[valid], output_p[valid], output_ref_p[valid] = predict(
                    data, valid, features, weights, fraction, proof["slope"])
                checks.append(proof)
            scores = diagnostics(data, (output_p,ref), output_rates, output_ref_p)
            record = dict(fraction=fraction, features=budget, discovery_cv=scores, folds=checks)
            candidates.append(record)
            print(f"{fraction=:.2f} {budget=} rank {rank_candidate(record)}", flush=True)
    selected = min(candidates, key=rank_candidate)
    features, weights, proof = fit_weights(data, np.arange(len(ids)), selected["fraction"], selected["features"])
    require(np.isfinite(weights).all() and np.all(weights >= 0.) and np.all(weights.sum(axis=0) > 0.),
            "Each Wang pool needs physically valid Conv3 weights")
    indices = ins["indices"]
    regions = (features[:,None]*9+np.arange(9)).ravel()
    weights = np.repeat(weights,9,axis=0)
    counts = times[(indices[:,None]*30+np.arange(30)).ravel()][:,regions].toarray()
    require(np.all(counts == np.rint(counts)) and np.all((0 <= counts)&(counts <= 25)),
            "Only original quantized Conv3 event counts may be delivered")
    counts = counts.astype(np.uint16).reshape(len(indices),30,-1)
    direct = (counts @ weights) / WIDTHS[None,:,None]
    require(np.isfinite(direct).all() and np.all((direct >= 0.) & (direct <= 10000.)),
            "Fitted direct rates exceed the native domain")
    with np.load(checked(reference_receipt["rates"]), allow_pickle=False) as payload:
        np.testing.assert_array_equal(payload["index"], indices)
        np.testing.assert_array_equal(payload["tick_edges"], TICKS)
        baseline = payload["reference_hz"]
    arrays = dict(index=indices, tick_edges=TICKS)
    receipt = dict(schema="joint_conv3_connector_v1", status="connector_inputs_verified", task=TASK,
        source=bind(__file__), registration=bind(registration), panel=ins["panel"], identity=ins["identity"],
        reference_rates=bind(reference_path), discovery_images=len(ids), discovery_human_observations=count,
        screen_indices=ins["screen"], confirm_indices=ins["confirm"], spatial="channel",
        selected=selected, candidates=candidates, all_discovery_fit=proof,
        selection_scope="discovery grouped by clean source; no screen or confirmation human outcomes",
        raw_human_records_included=False, human_response_targets_included=False,
        blank_rate_zero=True, whole_rate_max_Hz=float(direct.max()),
        rates=save_arrays(output/"rates.npz",dict(arrays, reference_hz=baseline, direct_hz=direct)),
        events=save_arrays(output/"events.npz",dict(arrays, event_counts=counts, event_weights=weights,
            feature_channel=regions//9, feature_region=regions%9)))
    path = output/"4class_connector.json"
    save_json(path,receipt)
    print(path, flush=True)
    return path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT/"k4_choice_distribution_01")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        fit(args.output.resolve())


if __name__ == "__main__":
    main()
