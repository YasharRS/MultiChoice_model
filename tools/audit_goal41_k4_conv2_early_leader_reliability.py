"""Test one class/noise-blind Conv2 cue for human agreement with the protected W0 early leader."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal39_image_choice_localization as grouped
from tools import audit_goal40_k4_conv2_layer_signal as layer
from tools import audit_goal40_k4_reservoir_input_scope as input_scope
from tools import goal39_k4_archive as archive
from tools.audit_goal40_k4_global_sensory_signal import partition

import numpy as np
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal41_K4_conv2_early_leader_reliability_v1"
OUT = archive.WORK / "pooled_human_fit_20261112_v41"
PRIOR = layer.OUT / "k4_conv2_layer_signal_01.json"
PRIOR_SHA = "9bb648087ced6eed84415a76b750bc18991264e96d313111cedeb8e104c8606e"
BANK_SHA = "6804468cbfb1190665933b544247866d0fc4d79054c9dbfe58a98fc03d93770a"
INSPECTION_SHA = "2190149ca805dbb2958f77b649f0c3c1b355093f41405498aead7a19695e00f8"
TRAIN_ROWS = archive.TRAIN_IMAGES * archive.HUMANS_PER_IMAGE
BINS = 5
REGIONS_PER_EPOCH = 400 * 3 * 3
ALPHA = 1.
BOOTSTRAPS = 2000
SEED = 0
ARMS = ("protected_W0_two_cues", "protected_W0_two_cues_plus_Conv2_activity")
SOURCES = (Path(__file__), Path(layer.__file__), Path(archive.__file__), Path(input_scope.__file__),
           Path(grouped.__file__), grouped.ROOT / "tools/audit_goal40_k4_global_sensory_signal.py")


def new_output(path):
    path = path.resolve()
    require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal41 output")
    return path


def register(output):
    output = new_output(output)
    started = process_time()
    prior_ref = bind(PRIOR)
    prior = read(archive.bound(prior_ref, PRIOR_SHA))
    require(prior["status"] == "ownTRAIN_diagnostic_complete" and prior["held_outcomes_read"] is False
            and prior["images"] == archive.TRAIN_IMAGES and prior["original_human_rows"] == TRAIN_ROWS
            and prior["verified_Conv2_bank"]["sha256"] == BANK_SHA
            and prior["inputs"]["visual_inspection"]["sha256"] == INSPECTION_SHA,
            "Use the one exact earlier ownTRAIN Conv2 assay and W0")
    layer_lock = read(archive.bound(prior["registration"], layer.LOCK_SHA))
    layer.reviewed_bank(Path(prior["verified_Conv2_bank"]["path"]), BANK_SHA, prior["registration"], layer_lock)
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_targets", source_files=[bind(path) for path in SOURCES],
        prior_assay=prior_ref, layer_registration=prior["registration"], Conv2_bank=prior["verified_Conv2_bank"],
        inputs=prior["inputs"], task=archive.TASK, context="source_0",
        images=archive.TRAIN_IMAGES, human_rows=TRAIN_ROWS, sources=112, people=archive.HUMANS_PER_IMAGE,
        early_bins=[0, BINS], alpha=ALPHA, bootstraps=BOOTSTRAPS, seed=SEED,
        baseline=["log1p(sum(time_weighted_first5_W0_Hz))",
                  "(top_W0_Hz - runner_up_W0_Hz)/sum(W0_Hz), zero if no activity"],
        only_new_predictor="log1p(total first-epoch Conv2 regional cumulative first-event activity)",
        target="Fraction of the 20 human choices for the protected W0 early leader. For an exact tie, average "
               "human shares for the tied options. An all-zero W0 row is a four-way tie and contributes a "
               "constant target of 0.25. Report exact ties and zero rows.",
        fitting="Same three original inner source folds within source_0 ownTRAIN; each source and its five "
                "noise levels stay together and have equal total weight. One shared intercept and "
                "standardized ridge minimizing sum of squared errors plus alpha times squared non-intercept "
                "coefficients. Train-only mean and population SD; clip predictions to [0,1]. True class and "
                "nominal noise are never inference inputs.",
        primary="Paired difference in Brier loss on fractional human early-leader agreement. Positive improvement "
                "in each of three source groups and pooled. Paired percentile 95% interval from 2,000 fixed "
                "bootstrap resamples of complete sources within original true-class × inner-fold strata; "
                "strictly positive lower bound required. Resamples use fixed out-of-fold predictions.",
        held_outcomes_allowed=False, targets_opened=False, raw_human_uploaded=False, native_paths_added=0,
        registration_process_seconds=process_time()-started, recorded_at=now()))


def inputs(registration):
    protocol = read(archive.bound(registration["inputs"]["protocol"], archive.PROTOCOL_SHA256))
    inspection = read(archive.bound(registration["inputs"]["visual_inspection"], INSPECTION_SHA))
    evidence, gain, samples, ids, ticks = input_scope.frozen_inputs(inspection, protocol)
    labels, _, _, inner, train, _ = partition(samples, ids, protocol)
    layer_lock = read(archive.bound(registration["layer_registration"], layer.LOCK_SHA))
    bank, bank_ref, model = layer.reviewed_bank(Path(registration["Conv2_bank"]["path"]), BANK_SHA,
                                               registration["layer_registration"], layer_lock)
    require(bank_ref == registration["Conv2_bank"], "Verified Conv2 bank changed")
    cache = read(archive.bound(registration["inputs"]["frozen_raw_Conv3"], layer.raw.MANIFESTS[archive.TASK][0]))
    require(cache["cases"]["trained"] == model and tuple(cache["classes"]) == archive.CLASSES,
            "W0 and Conv2 use different frozen visual origins")
    spec = cache["splits"]["test_noisy"]
    frozen = read(checked(layer.source_ref(spec, "samples")))
    require(len(frozen) == len(samples) == archive.IMAGES
            and all(row["row_index"] == i and row["split"] == "test_noisy"
                    and all(row[key] == samples[i][key] for key in archive.SOURCE_FIELDS)
                    for i, row in enumerate(frozen)), "Original W0/Conv2 indexing differs")
    conv2 = layer.exact_conv2(bank, frozen, ids)
    early_w0 = np.average(evidence[ids, :BINS, :] * gain, axis=1, weights=np.diff(ticks)[:BINS])
    early_activity = conv2[:, :REGIONS_PER_EPOCH].sum(1, dtype=np.float64)
    base, candidate, leaders, silent = features(early_w0, early_activity)
    sources = np.asarray([samples[i]["source_id"] for i in ids])
    require(len(ids) == archive.TRAIN_IMAGES and set(sources) == train
            and all(np.count_nonzero(sources == source) == 5 for source in train),
            "Complete balanced sources are required")
    return samples, ids, labels, inner, train, sources, base, candidate, leaders, silent


def features(early_w0, conv2):
    require(early_w0.ndim == 2 and early_w0.shape[1] == len(archive.CLASSES)
            and conv2.shape == (len(early_w0),) and all(np.isfinite(x).all() and (x >= 0.).all()
                                                       for x in (early_w0, conv2)),
            "First-five-bin physical input is invalid")
    total = early_w0.sum(1)
    ordered = np.sort(early_w0, axis=1)
    gap = np.divide(ordered[:, -1] - ordered[:, -2], total, out=np.zeros_like(total), where=total > 0.)
    base = np.column_stack((np.log1p(total), gap))
    candidate = np.column_stack((base, np.log1p(conv2)))
    leaders = early_w0 == ordered[:, -1, None]
    return base, candidate, leaders, total == 0.


def fit_ridge(x, y, inner):
    prediction = np.empty_like(y)
    fits = []
    for fold in range(3):
        train = inner != fold
        held = ~train
        offset = x[train].mean(0)
        spread = x[train].std(0)
        scale = np.where(spread > 0., spread, 1.)
        target_mean = y[train].mean()
        z = (x[train] - offset) / scale
        system = z.T @ z + ALPHA * np.eye(x.shape[1])
        right = z.T @ (y[train] - target_mean)
        slopes = np.linalg.solve(system, right)
        np.testing.assert_allclose(system @ slopes, right, atol=1e-10, rtol=1e-12)
        prediction[held] = np.clip(target_mean + ((x[held] - offset) / scale) @ slopes, 0., 1.)
        fits.append(dict(fold=fold, means=offset.tolist(), sd=scale.tolist(), intercept=float(target_mean),
                         slopes=slopes.tolist(), train_images=int(train.sum()), prediction_images=int(held.sum())))
    require(np.isfinite(prediction).all(), "Invalid out-of-fold prediction")
    return prediction, fits


def source_bootstrap(paired, sources, labels, inner):
    strata = {}
    for source in sorted(set(sources)):
        idx = sources == source
        require(idx.sum() == 5 and len(set(labels[idx])) == len(set(inner[idx])) == 1,
                "A source crossed an inner group")
        stratum = (int(labels[idx][0]), int(inner[idx][0]))
        strata.setdefault(stratum, []).append(paired[idx].mean())
    require(len(strata) == len(archive.CLASSES) * 3, "Missing bootstrap stratum")
    rng = np.random.default_rng(SEED)
    draws = np.zeros(BOOTSTRAPS)
    n_sources = 0
    for stratum in sorted(strata):
        values = np.asarray(strata[stratum])
        draws += values[rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))].sum(1)
        n_sources += len(values)
    draws /= n_sources
    return np.quantile(draws, [.025, .975]).tolist()


def score(registration, expected, output):
    output = new_output(output)
    start, wall = process_time(), perf_counter()
    receipt = bind(registration)
    lock = read(archive.bound(receipt, expected))
    require(lock["schema"] == SCHEMA and lock["status"] == "locked_before_targets"
            and lock["source_files"] == [bind(path) for path in SOURCES]
            and lock["prior_assay"]["sha256"] == PRIOR_SHA and lock["Conv2_bank"]["sha256"] == BANK_SHA
            and lock["early_bins"] == [0, BINS] and lock["alpha"] == ALPHA
            and lock["bootstraps"] == BOOTSTRAPS and lock["seed"] == SEED
            and lock["held_outcomes_allowed"] is False and lock["targets_opened"] is False,
            "Exact prospective W0 leader reliability registration required")
    targets_opened = False
    try:
        with reserve(archive.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            samples, ids, labels, inner, train, sources, baseline, candidate, leader, silent = inputs(lock)
            targets_opened = True
            counts = archive.original_targets(checked(lock["inputs"]["ownTRAIN_trials"]), samples, train)
            with np.load(checked(lock["inputs"]["ownTRAIN_target"]), allow_pickle=False) as target_file:
                old = target_file["full"]
            np.testing.assert_array_equal(np.flatnonzero(counts.sum(1)), ids)
            np.testing.assert_array_equal(counts[ids].sum(1), np.full(len(ids), archive.HUMANS_PER_IMAGE))
            np.testing.assert_allclose(old, counts / TRAIN_ROWS, atol=1e-12, rtol=0.)
            shares = counts[ids] / archive.HUMANS_PER_IMAGE
            tied_count = leader.sum(1)
            target = (shares * leader).sum(1) / tied_count
            require(np.isfinite(target).all() and ((target >= 0.) & (target <= 1.)).all()
                    and np.all(tied_count[silent] == len(archive.CLASSES))
                    and np.allclose(target[silent], .25, atol=1e-12, rtol=0.), "Invalid early leader target")
            losses, fits = {}, {}
            for arm, matrix in zip(ARMS, (baseline, candidate), strict=True):
                prediction, fits[arm] = fit_ridge(matrix, target, inner)
                losses[arm] = (prediction - target) ** 2
            paired = losses[ARMS[0]] - losses[ARMS[1]]
            pooled_gain = float(paired.mean())
            group_metrics = [dict(inner_fold=fold, sources=len(set(sources[inner == fold])),
                                  images=int(np.count_nonzero(inner == fold)),
                                  brier={arm: float(loss[inner == fold].mean()) for arm, loss in losses.items()},
                                  gain=float(paired[inner == fold].mean())) for fold in range(3)]
            interval = source_bootstrap(paired, sources, labels, inner)
        gates = dict(pooled_gain_positive=pooled_gain > 0.,
                     each_group_gain_positive=all(row["gain"] > 0. for row in group_metrics),
                     paired_source_95pct_lower_positive=interval[0] > 0.)
        return save_new(output, dict(
            schema=SCHEMA, status="ownTRAIN_diagnostic_complete", registration=receipt,
            source=bind(__file__), verified_Conv2_bank=lock["Conv2_bank"], task=archive.TASK, context="source_0",
            images=len(ids), sources=len(train), original_human_rows=int(counts.sum()),
            target_mean=float(target.mean()), exact_tied_images=int((tied_count > 1).sum()),
            nonzero_tied_images=int(((tied_count > 1) & ~silent).sum()), all_zero_W0_images=int(silent.sum()),
            pooled_brier={arm: float(loss.mean()) for arm, loss in losses.items()}, pooled_paired_gain=pooled_gain,
            source_block_95pct_interval=interval, grouped=group_metrics, fitted_coefficients=fits,
            eligibility_gates=gates, supports_future_reliability_control=all(gates.values()),
            uncertainty_scope="Paired source resampling conditional on fixed out-of-fold predictions and same cohort.",
            human_fit_accepted=False, model_promoted=False, held_outcomes_read=False, new_Wang_paths=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=receipt,
            source=bind(__file__), error_type=type(error).__name__, error=str(error),
            ownTRAIN_targets_opened=targets_opened, held_outcomes_read=False, new_Wang_paths=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    lock = actions.add_parser("register")
    run = actions.add_parser("run")
    for action in (lock, run):
        action.add_argument("--output", type=Path, required=True)
    run.add_argument("--registration", type=Path, required=True)
    run.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else score(args.registration, args.sha256, args.output))

