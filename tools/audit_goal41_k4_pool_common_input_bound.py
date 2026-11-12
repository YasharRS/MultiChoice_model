"""Bound fixed-window sensory count reversals under the tested pool sharing law."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal40_k4_reservoir_input_scope as scope
from tools import audit_goal41_k4_reciprocal_human_reliability as focal
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import require

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.research.goal38_k3_pool_common_pilot_input import RHO
from decision.config import WangConfig


SCHEMA = "goal41_K4_W0_pool_common_input_bound_v1"
OUT = focal.OUT
FOCAL_REPORT = OUT / "k4_reciprocal_human_reliability_01.json"
FOCAL_SHA = "8308b470afc3da1092d8272e373a14e7bb49694cedd218a92f580e057adb0f99"
N = WangConfig(4).pool_size
WINDOWS = {"first_250ms": (500, 3000), "last_250ms": (8000, 10500), "full_1000ms": (500, 10500)}
SEGMENTS = tuple((start, start + 500) for start in range(500, 10500, 500))
THETA = np.geomspace(1e-6, 2., 160)
ARMS = {"private": 0., "K3_factor_two": RHO}


def sources():
    return [bind(path) for path in (
        __file__, scope.__file__, focal.__file__, Path(__file__).parents[1] / "decision/config.py",
        Path(__file__).parents[1] / "decision/goal38_pool_common_sensory.py",
        Path(__file__).parents[1] / "behavioral/research/goal38_k3_pool_common_pilot_input.py",
    )]


def fresh(path):
    require(path.resolve().parent == OUT.resolve() and not path.exists(), "Use fresh Goal41 output")


def register(path):
    fresh(path)
    refs = {name: bind(value[0]) for name, value in scope.FILES.items()}
    require(all(refs[name]["sha256"] == value[1] for name, value in scope.FILES.items())
            and bind(FOCAL_REPORT)["sha256"] == FOCAL_SHA and N == 240 and 1 + (N - 1) * RHO == 2.,
            "Protected rate archives, published focal counts or tested K3 mixture changed")
    return save_new(path, dict(
        schema=SCHEMA, status="locked_before_W0_count_bound", sources=sources(), inputs=refs,
        aggregate_focal_counts=bind(FOCAL_REPORT), train_scope="original source_0 ownTRAIN, Cup92/Pear92, 28 sources each",
        dt_ms=scope.DT_MS, pool_size=N, switch_probability=ARMS, fixed_windows_ticks=WINDOWS,
        nonoverlap_50ms_ticks=SEGMENTS, nonnegative_tilt_grid=THETA.tolist(),
        law="Independent across ticks and pools. Each tick is Binomial(240,p) with probability 1-rho "
            "or 240 times Bernoulli(p) with probability rho. p is exact W0 Hz times .0001.",
        estimand="Upper Chernoff bound on P(rival pooled sensory count > true-class pooled sensory count) "
                 "in each fixed window. For any one of the 20 prespecified 50 ms windows, use the union bound. "
                 "Report stimulus-mean bounds and expected gap/SD, deterministic mean-lead fractions and "
                 "exact probability of at least one shared rival volley. Also evaluate the locked 44/40 Hz weak pair.",
        decision_scope="If a fixed-window bound lies below the published unconditional human reciprocal-choice share, "
                       "direct sensory count reversal on that window cannot by itself explain that share. This does not "
                       "require reversal for a Wang response and does not bound recurrent dynamics or sliding windows.",
        raw_human_rows_opened=False, held_outcomes_allowed=False, native_output_files_opened=False,
        native_paths=0, no_fit=True, recorded_at=now()))


def log_mgf(p, tilt, rho):
    """Log moment generating function of an entire 240-cell pool for one tick."""
    with np.errstate(divide="ignore"):
        quiet, event = np.log1p(-p), np.log(p)
    private = N * np.logaddexp(quiet, event + tilt)
    if rho == 0.:
        return private
    common = np.logaddexp(quiet, event + N * tilt)
    return np.logaddexp(np.log1p(-rho) + private, np.log(rho) + common)


def kernels(rates, true, rival, ticks, rho):
    p = rates * scope.DT_MS / 1000.
    require(np.isfinite(p).all() and (p >= 0.).all() and (p <= 1.).all(), "Invalid native Bernoulli rates")
    intervals = tuple(WINDOWS.values()) + SEGMENTS
    counts = np.array([np.maximum(0, np.minimum(ticks[1:], b)-np.maximum(ticks[:-1], a))
                       for a, b in intervals])
    np.testing.assert_array_equal(counts.sum(1), [b - a for a, b in intervals])
    lead, alternative = p[:, :, true], p[:, :, rival]
    tilt = THETA[:, None, None]
    mgf = log_mgf(alternative, tilt, rho) + log_mgf(lead, -tilt, rho)
    # Any chosen nonnegative tilt gives an upper bound. The tiny positive
    # slack protects against round-off from summing the integration ticks.
    log_bound = np.minimum(0., np.min(mgf @ counts.T - tilt + 1e-10, axis=0))
    gap = N * ((lead - alternative) @ counts.T)
    variance = N * (1 + (N - 1) * rho) * ((lead * (1 - lead) + alternative * (1 - alternative)) @ counts.T)
    with np.errstate(divide="ignore"):
        rival_volley = -np.expm1(np.log1p(-rho * alternative) @ counts.T)
    # A positive representable floor preserves the bound when exp underflows.
    bound = np.exp(np.maximum(log_bound, np.log(np.finfo(np.float64).tiny)))
    return bound, gap, np.sqrt(variance), rival_volley


def aggregate(rates, true, rival, ticks, rho, human_share):
    bounds, gap, sd, volley = kernels(rates, true, rival, ticks, rho)
    ratio = np.divide(gap, sd, out=np.zeros_like(gap), where=sd > 0.)
    windows = {}
    for i, name in enumerate(WINDOWS):
        windows[name] = dict(stimulus_mean_probability_upper=float(bounds[:, i].mean()),
            median_probability_upper=float(np.median(bounds[:, i])),
            expected_count_deficit_median=float(np.median(gap[:, i])),
            expected_count_deficit_in_SD_median=float(np.median(ratio[:, i])),
            rival_has_higher_expected_count_fraction=float((gap[:, i] < 0).mean()),
            rival_shared_volley_probability_mean=float(volley[:, i].mean()),
            below_human_reference=float(bounds[:, i].mean()) < human_share if human_share is not None else None)
    union = np.minimum(1., bounds[:, len(WINDOWS):].sum(1))
    windows["any_prespecified_50ms"] = dict(stimulus_mean_probability_upper=float(union.mean()),
        median_probability_upper=float(np.median(union)),
        below_human_reference=float(union.mean()) < human_share if human_share is not None else None)
    return windows


def run(registration, digest, output):
    fresh(output)
    cpu, wall = process_time(), perf_counter()
    ref = bind(registration)
    lock = read(registration)
    require(ref["sha256"] == digest and lock["schema"] == SCHEMA and lock["status"] == "locked_before_W0_count_bound"
            and lock["sources"] == sources() and lock["switch_probability"] == ARMS
            and lock["nonnegative_tilt_grid"] == THETA.tolist(), "Use exact preregistration")
    with reserve(scope.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        refs = lock["inputs"]
        artifacts = {name: read(scope.bound(refs[name], binding[1])) for name, binding in scope.FILES.items()}
        prep, cold, inspection = (artifacts[k] for k in ("preparation", "cold_preflight", "visual_inspection"))
        require(inspection["protocol"] == prep["original_protocol"], "W0 reference protocol changed")
        protocol = read(scope.bound(prep["original_protocol"], scope.PROTOCOL_SHA256))
        frozen, gain, samples, ids, ticks = scope.frozen_inputs(inspection, protocol)
        rates, paired = scope.verified_pairs(prep, cold, artifacts["paired_manifest"], frozen, gain, samples, ids)
        weak = scope.verify_weak_schedule(artifacts["operating_registration"])
        weak_rates = np.tile(weak["preferred_rates_hz"], (1, 30, 1))
        prior = read(scope.bound(lock["aggregate_focal_counts"], FOCAL_SHA))
        require(prior["held_outcomes_read"] is False and prior["focal_images"] == 56
                and prior["focal_human_rows"] == 1120, "Published focal ownTRAIN aggregate required")
        controls = {arm: aggregate(weak_rates, 2, 3, ticks, rho, None) for arm, rho in ARMS.items()}
        comparisons = {}
        for true, rival in focal.FOCAL:
            name = focal.names(true, rival)
            rows = [j for j, i in enumerate(ids) if samples[i]["label"] == true and samples[i]["noise_level"] == focal.NOISE]
            counts = prior["archived_protected_counts_reconciled"][name]
            require(len(rows) == counts["images"] == 28 and counts["protected_R10_reciprocal"] == 0
                    and counts["protected_R10_paths"] == 280, "Original focal rows and aggregate must match")
            human_share = counts["human_reciprocal_choices"] / (len(rows) * scope.goal39_k4_archive.HUMANS_PER_IMAGE)
            comparisons[name] = dict(images=len(rows), human_unconditional_rival_share=human_share,
                native_archived_rival_paths=0, native_archived_total_paths=280,
                arms={arm: aggregate(rates[rows], true, rival, ticks, rho, human_share)
                      for arm, rho in ARMS.items()})
    return save_new(output, dict(
        schema=SCHEMA, status="verified_W0_sensory_only_count_bounds", registration=ref,
        paired_sensory_refs=paired, original_mapping=scope.MAPPING_SHA256, original_checkpoint=scope.CHECKPOINT_SHA256,
        original_train_schedules=len(ids), focal_schedules=56, transport_slots_verified=1680,
        fixed_windows_ms={key: [tick*scope.DT_MS for tick in val] for key, val in WINDOWS.items()},
        weak_pair_control=controls, focal=comparisons, input_counts_are_not_Wang_decisions=True,
        raw_human_rows_opened=False, held_outcomes_read=False, native_output_files_opened=False,
        new_native_paths=0, new_model_fits=0, model_promoted=False,
        process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    register_action, run_action = (actions.add_parser(name) for name in ("register", "run"))
    for action in (register_action, run_action):
        action.add_argument("--output", type=Path, required=True)
    run_action.add_argument("--registration", type=Path, required=True)
    run_action.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
