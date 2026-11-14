"""Test whether local Conv3 spike order carries human rival-choice information."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

from tools import prepare_goal47_regional_rates as frozen
from tools import probe_goal47_paired_noise_rivals as paired

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from bridge.cumulative_kernel import anchored_features, frequencies, project_prefixes
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.score_goal46_conv3_spatial import averages, kernel, simplex
from tools.score_goal47_direct_choices import FOCAL


SCHEMA = "goal47_early_local_spike_order_v1"
BINS = 7
GRID = np.arange(9).reshape(3, 3)
LEFT = np.r_[GRID[:, :-1].ravel(), GRID[:-1].ravel()]
RIGHT = np.r_[GRID[:, 1:].ravel(), GRID[1:].ravel()]
CONTROLS = ("noise_only", "class_noise", "sensory_Hz", "unordered_spikes")
CANDIDATE = "local_spike_order"
EPS = 1e-12
SWAP_REVIEW = paired.OUT / "k4_early_rival_swap_independent_review_01.json"
SWAP_SHA = "0df4c27eaf2a6523172bd7b1512416f9e0f483ba0ab6e3ce72ff7df572c32515"


def registration():
    pair_ref = frozen.bind(paired.REPORT)
    preceding = frozen.read(frozen.checked(pair_ref))
    require = frozen.require
    require(preceding["status"] == "completed_grouped_discovery_probe"
            and not preceding["held_outcomes_read"]
            and not any(row["supports_physical_connector_proposal"]
                        for result in preceding["tasks"].values() for row in result["candidates"].values()),
            "Expected the closed mean early-evidence probe")
    swap_ref = dict(path=str(SWAP_REVIEW), sha256=SWAP_SHA)
    swap = frozen.read(frozen.checked(swap_ref))
    require(swap["status"] == "verified_paired_mechanism"
            and [row["new_rival_choices"] for row in swap["directions"]] == [3, 1],
            "Expected the exact fixed-W0 early input mechanism")
    return dict(
        schema=SCHEMA, status="locked_before_discovery_target_reanalysis", source=frozen.bind(__file__),
        reused_sources=[frozen.bind(prepare) for prepare in (paired.__file__, frozen.__file__)],
        panel=paired.PANEL, mean_evidence_result=pair_ref, unchanged_W0_mechanism=swap_ref,
        discovery=preceding["registration"], expected_images=paired.EXPECTED, first_completed_bins=BINS,
        clock_ms_from_sensory_onset=(int(frozen.TICKS[BINS])-int(frozen.TICKS[0]))*.1,
        pairs=np.stack((LEFT, RIGHT), axis=1).tolist(),
        feature="Within each channel, contrast first-event pairs in adjacent regions by which region fired earlier. "
                "An event can contribute to this contrast only after both events occur. Simultaneous pairs do not "
                "contribute. Reverse both regions to reverse the sign. No division by image activity.",
        unordered_controls="Use regional totals and average cumulative counts, exact binned counts with "
                           "spatial positions summed within each channel, and the unsigned opportunities with "
                           "the same two regions and distinct bins. Average the four corresponding scaled kernels.",
        comparison="Add one scaled signed-order kernel to the identical unordered kernel. Also test noise-only, "
                   "class/noise and exact protected input Hz over the same bins. Ridge=1, scale and cell "
                   "means within complementary discovery groups. Diagnostic probabilities are local only.",
        replication="Original source_0 discovery groups, all five masks per source. Screen, confirmation, "
                    "and outer held outcomes excluded. Reuse the 499 whole-source within-cell shuffles.",
        primary="Conditional wrong-choice Brier weighted by observed wrong responses. Require improvement vs "
                "each comparator pooled, in each group, and for each registered 92% rival. Preserve accuracy "
                "Brier at 68% and 74% vs unordered spikes and exact Hz. Bonferroni p <= .025 per task.",
        decision="A pass permits design of one shared early connector with W0/t11 fixed. A positive "
                 "local decoder alone is neither a legal Wang input schedule nor a neural choice improvement.",
        held_outcomes_allowed=False, locked_screen_outcomes_allowed=False,
    )


def ordered_pairs(counts):
    """Return strictly ordered pair counts through the supplied completed bins."""
    prior = np.zeros(counts.shape[:1] + counts.shape[2:], dtype=np.int32)
    lr = np.zeros(prior.shape[:2] + (len(LEFT),), dtype=np.int32)
    rl = np.zeros_like(lr)
    for current in counts.swapaxes(0, 1):
        lr += prior[..., LEFT] * current[..., RIGHT]
        rl += prior[..., RIGHT] * current[..., LEFT]
        prior += current
    return lr - rl, lr + rl


def order_checks(counts, signed, unsigned):
    # A separate contraction over early/late bin pairs checks both population traces and axes.
    sample = np.linspace(0, len(counts)-1, 7, dtype=int)
    x = counts[sample]
    before, after = np.triu_indices(BINS, k=1)
    lr = (x[:, before, :, :][..., LEFT] * x[:, after, :, :][..., RIGHT]).sum(axis=1)
    rl = (x[:, before, :, :][..., RIGHT] * x[:, after, :, :][..., LEFT]).sum(axis=1)
    np.testing.assert_array_equal(signed[sample], lr - rl)
    np.testing.assert_array_equal(unsigned[sample], lr + rl)
    reversed_signed, reversed_unsigned = ordered_pairs(x[:, ::-1])
    np.testing.assert_array_equal(reversed_signed, -signed[sample])
    np.testing.assert_array_equal(reversed_unsigned, unsigned[sample])
    zero_signed, zero_unsigned = ordered_pairs(np.zeros_like(x[:1]))
    frozen.require(not zero_signed.any() and not zero_unsigned.any(), "An empty spike input gave an order signal")
    return len(sample)


def feature_bank(task, rows):
    inputs = frozen.task_inputs(task, frozen.checked(paired.PANEL))
    identity = inputs["identity"]
    cache_ref = dict(path=str(frozen.WORK / "iterative_human_fit/20261031t201300z" /
                              f"frozen_case_analysis_{task}/verified/comparison.json"),
                     sha256=frozen.VISUAL_CACHE_HASHES[task])
    cache = frozen.load_case(frozen.checked(cache_ref), "trained", "test_noisy", "regional_sum")
    frozen.require(cache["provenance"]["checkpoint_sha256"] == identity["checkpoint_sha256"]
                   and cache["classes"] == identity["classes"], "Frozen visual identity changed")
    ids = np.asarray([row["index"] for row in rows], dtype=np.int64)
    for index, row in zip(ids, rows, strict=True):
        visual = cache["rows"][index]
        reference = inputs["rows"][index]
        frozen.require(all(visual[k] == reference[k] == row[k] for k in ("source_id", "label", "noise_level"))
                       and visual["input"]["image_sha256"] == row["jpeg_sha256"], "Original image alignment differs")
    sparse = cache["matrices"]["times"]
    counts = np.stack([sparse[ids*30+t].toarray().astype(np.int32) for t in range(BINS)], axis=1)
    counts = counts.reshape(len(ids), BINS, 400, 9)
    total = counts.sum(axis=1, dtype=np.int32)
    frozen.require((counts >= 0).all() and total.max() <= 25, "Invalid quantized first-event geometry")
    signed, unsigned = ordered_pairs(counts)
    checked_count = order_checks(counts, signed, unsigned)
    widths = np.diff(frozen.TICKS[:BINS+1])
    duty = widths[::-1].cumsum()[::-1] / widths.sum()
    model = inputs["model"]
    omega = frequencies(len(model.inverse_rms), model.weights.shape[0] // 2, model.seed)
    phi = anchored_features(project_prefixes(sparse, ids, model.inverse_rms, omega, range(1, BINS+1)), model.gamma)
    rebuilt = frozen.rates(np.maximum(phi @ model.weights, 0.), inputs["gain"], inputs["contrast"])
    capsule_path = frozen.checked(identity["capsule"])
    capsule = frozen.load_capsule(capsule_path.parent, identity["capsule"]["sha256"], task,
                                  identity["checkpoint_sha256"])
    original = capsule.arrays[inputs["case"]]["test_noisy"][ids, :BINS]
    hz = frozen.rates(original, inputs["gain"], inputs["contrast"])
    np.testing.assert_allclose(rebuilt, hz, rtol=0., atol=frozen.HZ_TOLERANCE)
    arrays = dict(regional_total=total, regional_mean=np.einsum("t,ntcr->ncr", duty, counts),
                  channel_timing=counts.sum(axis=-1, dtype=np.int32), unordered_pairs=unsigned, signed_pairs=signed,
                  sensory_Hz=hz)
    proof = dict(visual_cache=cache_ref, identity=identity, matched_images=len(rows),
                 max_abs_Hz_error=float(np.max(np.abs(rebuilt - hz))),
                 independent_order_checks=checked_count, silent_prefix=int((total.sum(axis=(1, 2)) == 0).sum()),
                 nonzero_signed_images=int(np.any(signed, axis=(1, 2)).sum()),
                 feature_sha256={name: sha256(value.tobytes()).hexdigest() for name, value in arrays.items()})
    return {name: value.reshape(len(rows), -1).astype(np.float64) for name, value in arrays.items()}, proof


def predict(y, features, cells, noise, groups):
    estimates = {arm: np.empty_like(y) for arm in (*CONTROLS, CANDIDATE)}
    checks = {}
    k = y.shape[-1]
    for group in np.unique(groups):
        fit, test = groups != group, groups == group
        target = y[:, fit].transpose(1, 0, 2).reshape(int(fit.sum()), -1)
        shape = (int(test.sum()), len(y), k)
        for arm, values in (("noise_only", noise), ("class_noise", cells)):
            estimates[arm][:, test] = averages(target, values, fit, test).reshape(shape).transpose(1, 0, 2)
        base = estimates["class_noise"][:, test].transpose(1, 0, 2).reshape(int(test.sum()), -1)
        residual = target - averages(target, cells, fit, fit)
        blocks = {}
        for name, value in features.items():
            x = value.copy()
            x[fit] -= averages(value[fit], cells, fit, fit)
            x[test] -= averages(value[fit], cells, fit, test)
            blocks[name] = kernel(x, fit, test)
        unordered = tuple(np.mean(grouped, axis=0) for grouped in zip(
            *(blocks[name] for name in ("regional_total", "regional_mean", "channel_timing", "unordered_pairs")),
            strict=True))
        ordered = tuple(u + s for u, s in zip(unordered, blocks["signed_pairs"], strict=True))
        for arm, (gram, cross) in zip(CONTROLS[2:] + (CANDIDATE,),
                                       (blocks["sensory_Hz"], unordered, ordered), strict=True):
            system = gram + np.eye(len(gram))
            dual = solve(system, residual, assume_a="pos")
            error = float(np.max(np.abs(system @ dual - residual)))
            frozen.require(error < 1e-10, "A diagnostic fit failed its normal equations")
            checks[f"{group}_{arm}"] = error
            estimates[arm][:, test] = simplex((base + cross @ dual).reshape(shape)).transpose(1, 0, 2)
    return estimates, checks


def score(task, labels, noise, groups, y, predicted):
    k = y.shape[-1]
    is_true = np.eye(k, dtype=bool)[labels]
    wrong = np.where(is_true, 0., y)
    mass = wrong.sum(axis=-1, keepdims=True)
    observed = np.divide(wrong, mass, out=np.zeros_like(wrong), where=mass > 0)
    accuracy = {}
    errors = {}
    for name, p in predicted.items():
        rival = np.where(is_true, 0., p)
        weight = rival.sum(axis=-1, keepdims=True)
        conditional = np.divide(rival, weight, out=np.broadcast_to(~is_true/(k-1), p.shape).copy(), where=weight > EPS)
        errors[name] = (conditional - observed)**2 * mass
        accuracy[name] = ((p - y) * is_true).sum(axis=-1)**2

    def wrong_brier(mask, option=None):
        total_wrong = float(mass[0, mask].sum())
        frozen.require(total_wrong > 0., "No wrong responses in a preregistered comparison")
        return {name: float((err[0, mask] if option is None else err[0, mask, option]).sum()/total_wrong)
                for name, err in errors.items()}

    scopes = dict(pooled=np.ones(len(labels), dtype=bool),
                  **{f"group_{g}": groups == g for g in np.unique(groups)})
    primary = {name: wrong_brier(mask) for name, mask in scopes.items()}
    focal = {f"{label}_to_{rival}_92": wrong_brier((labels == label) & (noise == .92), rival)
             for label, rival in FOCAL[task]}
    easy = {f"easy_{int(level*100)}": {name: float(err[0, noise == level].mean())
                                      for name, err in accuracy.items()} for level in (.68, .74)}
    loss = {name: err.sum(axis=(1, 2)) / mass.sum(axis=(1, 2)) for name, err in errors.items()}
    gain = np.minimum.reduce([loss[name] for name in CONTROLS]) - loss[CANDIDATE]
    tail = float(np.mean(gain >= gain[0] - EPS))
    gates = {name: v[CANDIDATE] < min(v[arm] for arm in CONTROLS) - EPS for name, v in (primary | focal).items()}
    gates.update({name: v[CANDIDATE] <= min(v["sensory_Hz"], v["unordered_spikes"]) + EPS for name, v in easy.items()})
    gates["source_permutation"] = tail <= .025
    return dict(wrong_option_Brier=primary, focal_wrong_option_Brier=focal, easy_accuracy_Brier=easy,
                gain_vs_best=float(gain[0]), source_shuffle_p=tail, gates=gates, qualifies_connector_design=all(gates.values()))


def run_task(task, panel, protocol, lock, output):
    rows, source_folds = paired.discovery_scope(task, panel, protocol)
    features, proof = feature_bank(task, rows)
    _, _, labels, noise, groups, _, shuffled = paired.partition(task, panel, protocol, rows, source_folds)
    cells = labels*len(panel["noise_levels"]) + np.unique(noise, return_inverse=True)[1]
    pretarget = save_new(output / f"{task}_pretarget.json", dict(registration=lock, **proof,
        shuffles_sha256=sha256(shuffled.tobytes()).hexdigest(), targets_opened=False, recorded_at=now()))
    observed = paired.fractions(task, protocol, rows)
    y = observed[shuffled]
    estimates, checks = predict(y, features, cells, noise, groups)
    path = output / f"{task}_held_discovery_predictions.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, indices=np.array([r["index"] for r in rows]), groups=groups, label=labels,
                            noise=noise, aggregate_counts=np.rint(20*observed).astype(np.uint8),
                            **{arm: values[0] for arm, values in estimates.items()})
    return dict(pretarget=pretarget, predictions=frozen.bind(path), images=len(rows), original_choices=len(rows)*20,
                original_sources=len(source_folds), shuffles=len(shuffled)-1, normal_equations=checks,
                **score(task, labels, noise, groups, y, estimates))


def run(output, digest):
    wall, cpu = perf_counter(), process_time()
    lock = frozen.bind(output / "registration.json")
    report = output / "report.json"
    frozen.require(lock["sha256"] == digest and frozen.read(frozen.checked(lock)) == registration()
                   and not any(p for p in output.iterdir() if p.name not in ("registration.json", "registration.json.lock")),
                   "Use the immutable registration and an unused output directory")
    panel = frozen.read(frozen.checked(paired.PANEL))
    protocol = frozen.read(frozen.checked(panel["protocol"]))
    try:
        with reserve(frozen.WORK / "cpu_fit_slots", timeout=60), threadpool_limits(limits=1):
            result = {}
            for task in paired.EXPECTED:
                print(f"{task}: checking original discovery images and local spike order", flush=True)
                result[task] = run_task(task, panel, protocol, lock, output)
        outcome = dict(status="grouped_discovery_complete", tasks=result)
    except Exception as error:
        save_new(report, dict(status="failed", registration=lock, error_type=type(error).__name__, error=str(error),
                              process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now()))
        raise
    return save_new(report, dict(schema=SCHEMA, registration=lock, **outcome, held_outcomes_read=False,
                                 screen_or_confirmation_outcomes_read=False, new_native_paths=0,
                                 new_physical_connectors=0, fit_accepted=False, process_seconds=process_time()-cpu,
                                 wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--digest")
    args = parser.parse_args()
    if args.action == "register":
        args.output.mkdir(parents=True, exist_ok=False)
        print(save_new(args.output / "registration.json", registration()))
    else:
        print(run(args.output, args.digest))

