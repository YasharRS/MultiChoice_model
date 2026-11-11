"""Verify the offline K3 sensory event-switch law without a neural simulation."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import time

import numpy as np

from tools.kaggle_parallel_vision import now, state_lock, write_json


WORK = Path(__file__).resolve().parents[2] / "work" / "pooled_human_fit_20261111_v38"
REGISTRATION = "goal38_K3_pool_poisson_fixture_registration_v1"
RESULT = "goal38_K3_pool_poisson_fixture_v1"
POOL_SIZE = 240
RHO = Fraction(1, POOL_SIZE - 1)
DT_MS = Fraction(1, 10)
SEED = 2026110201
CHANNELS = tuple(product((0, 19), range(3)))
RATES_AND_TICKS = ((40, 600_000), (320, 240_000), (640, 240_000))
BOUNDARY_RATES = (0, 40, 320, 640, 10_000)
BOUNDARY_TICKS = 16_384
BLOCK = 4096
MARGINAL_FAMILY_ALPHA = 0.005
MOMENT_SIGMAS = 6
POLICY = dict(
    pool_size=POOL_SIZE, dt_ms=str(DT_MS), rho=str(RHO), seed=SEED,
    channels=[list(channel) for channel in CHANNELS],
    rate_hz_and_ticks_per_channel=[list(pair) for pair in RATES_AND_TICKS],
    boundary_rates_hz=list(BOUNDARY_RATES), boundary_ticks=BOUNDARY_TICKS, block_ticks=BLOCK,
    generator="PCG64 with SeedSequence(seed, rate_case, slot, pool, domain). Separate domains for private, switch, and common uniforms.",
    pairing="For a tick and pool, both arms start from the same private draws. Only activated ticks replace every private draw with one common draw.",
    variance_test="Known-mean centred second moments, exact fourth-moment standard errors, and observed variant variance above observed reference. Pairwise cross-pool and cross-slot covariance uses exact product standard error under independence.",
    marginal_family_alpha=MARGINAL_FAMILY_ALPHA, moment_regression_band_sigmas=MOMENT_SIGMAS,
    scope="Offline Bernoulli event fixture only. No Brian2, CUDA, native paths, behavioral fit, or human outcomes.",
)


def bind(path):
    path = path.resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def publish(path, value):
    path = path.resolve()
    if path.parent != WORK.resolve() or not path.parent.is_dir():
        raise ValueError("Use a fresh result directly inside the Goal38 work directory")
    with state_lock(path):
        if path.exists():
            raise FileExistsError(f"Preserve the existing record: {path.name}")
        write_json(path, value)
    return bind(path)


def register(output):
    return publish(output, dict(
        schema=REGISTRATION, status="sealed_before_fixture", recorded_at=now(),
        source=bind(Path(__file__)), policy=POLICY, native_paths=0, human_outcomes_read=False,
    ))


def probability(rate_hz):
    return rate_hz * DT_MS / 1000


def streams(case, slot, pool):
    return tuple(np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [SEED, case, slot, pool, domain]))) for domain in range(3))


def switched_events(private, gate_draws, common, rho):
    """Replace exactly the gated rows. The private random stream is untouched."""
    selected = gate_draws < float(rho)
    candidate = private.copy()
    candidate[selected] = common[selected, None]
    return candidate


def event_digest(events):
    return sha256(np.packbits(events, axis=1, bitorder="little").tobytes()).hexdigest()


def check_boundaries():
    schedule = np.array([float(probability(rate)) for rate in BOUNDARY_RATES])
    p = schedule[np.arange(BOUNDARY_TICKS) // 137 % len(schedule)]
    rows = []
    for slot, pool in CHANNELS:
        private_rng, gate_rng, common_rng = streams(0, slot, pool)
        reference_rng, _, _ = streams(0, slot, pool)
        shape = (BOUNDARY_TICKS, POOL_SIZE)
        private = private_rng.random(shape) < p[:, None]
        reference = reference_rng.random(shape) < p[:, None]
        gates = gate_rng.random(BOUNDARY_TICKS)
        common = common_rng.random(BOUNDARY_TICKS) < p
        zero = switched_events(private, gates, common, Fraction(0))
        changed = switched_events(private, gates, common, RHO)
        selected = gates < float(RHO)
        rows.append(dict(
            slot=slot, pool=pool, reference_sha256=event_digest(reference), rho0_sha256=event_digest(zero),
            rho0_bit_exact=bool(np.array_equal(reference, zero)),
            next_private_draw_exact=bool(np.array_equal(private_rng.random(32), reference_rng.random(32))),
            nonswitched_rows_exact=bool(np.array_equal(reference[~selected], changed[~selected])),
            switched_rows_common=bool(np.all(changed[selected] == common[selected, None])),
            switched_ticks=int(selected.sum()), switched_zero_ticks=int((selected & (p == 0.)).sum()),
            zero_rate_silent=bool(not changed[p == 0.].any() and not zero[p == 0.].any()),
            full_probability_saturated=bool(changed[p == 1.].all() and zero[p == 1.].all()),
        ))
    valid = all(
        row["rho0_bit_exact"] and row["next_private_draw_exact"] and row["nonswitched_rows_exact"]
        and row["switched_rows_common"] and row["zero_rate_silent"] and row["full_probability_saturated"]
        and row["switched_ticks"] > 0 and row["switched_zero_ticks"] > 0
        for row in rows
    )
    return dict(valid=valid, channels=rows)


def exact_moments(p):
    pq = p * (1 - p)
    variance = POOL_SIZE * pq
    reference_fourth = 3 * variance**2 + variance * (1 - 6 * pq)
    common_fourth = POOL_SIZE**4 * pq * (1 - 3 * pq)
    candidate_variance = variance + POOL_SIZE * (POOL_SIZE - 1) * RHO * pq
    candidate_fourth = (1 - RHO) * reference_fourth + RHO * common_fourth
    return dict(
        neuron_event_mean=p, neuron_event_variance=pq, within_pool_neuron_covariance=RHO*pq,
        cross_pool_or_slot_covariance=Fraction(0), pool_count_mean=POOL_SIZE*p,
        reference_variance=variance, candidate_variance=candidate_variance,
        reference_fourth=reference_fourth, candidate_fourth=candidate_fourth,
        variance_ratio=candidate_variance / variance,
    )


def evaluate_rate(case, rate_hz, ticks):
    p = float(probability(rate_hz))
    moments = exact_moments(probability(rate_hz))
    mu = float(moments["pool_count_mean"])
    n_channels = len(CHANNELS)
    generators = [streams(case, slot, pool) for slot, pool in CHANNELS]
    totals = np.zeros((2, n_channels, POOL_SIZE), dtype=np.int64)
    cross_products = np.zeros((2, n_channels, n_channels))
    switched = 0
    for begin in range(0, ticks, BLOCK):
        size = min(BLOCK, ticks - begin)
        counts = np.empty((2, n_channels, size))
        for channel, (private_rng, gate_rng, common_rng) in enumerate(generators):
            private = private_rng.random((size, POOL_SIZE)) < p
            gates = gate_rng.random(size)
            candidate = switched_events(private, gates, common_rng.random(size) < p, RHO)
            switched += np.count_nonzero(gates < float(RHO))
            for arm, events in enumerate((private, candidate)):
                totals[arm, channel] += events.sum(0)
                counts[arm, channel] = events.sum(1) - mu
        cross_products += counts @ counts.transpose(0, 2, 1)
    arm_reports = {}
    total_ticks = n_channels * ticks
    comparisons = len(RATES_AND_TICKS) * 2 * n_channels * POOL_SIZE
    log_factor = math.log(2 * comparisons / MARGINAL_FAMILY_ALPHA)
    neuron_tol = math.sqrt(2 * p * (1 - p) * log_factor / ticks) + 2 * log_factor / (3 * ticks)
    variances = np.trace(cross_products, axis1=1, axis2=2) / total_ticks
    for arm, name in enumerate(("reference", "candidate")):
        expected_variance = float(moments[f"{name}_variance"])
        fourth = float(moments[f"{name}_fourth"])
        variance_se = math.sqrt((fourth - expected_variance**2) / total_ticks)
        frequencies = totals[arm] / ticks
        covariance_se = expected_variance / math.sqrt(ticks)
        cross = [
            dict(left=list(CHANNELS[i]), right=list(CHANNELS[j]), covariance=float(cross_products[arm, i, j] / ticks))
            for i, j in combinations(range(n_channels), 2)
        ]
        variance_ok = abs(variances[arm] - expected_variance) <= MOMENT_SIGMAS * variance_se
        marginal_error = float(np.max(abs(frequencies - p)))
        covariance_ok = all(abs(pair["covariance"]) <= MOMENT_SIGMAS * covariance_se for pair in cross)
        arm_reports[name] = dict(
            expected_pool_variance=expected_variance, measured_pool_variance=float(variances[arm]),
            variance_standard_error=variance_se, variance_pass=bool(variance_ok),
            measured_mean_event_probability=float(frequencies.mean()),
            min_neuron_probability=float(frequencies.min()), max_neuron_probability=float(frequencies.max()),
            max_neuron_probability_error=marginal_error, marginal_bernstein_radius=neuron_tol,
            marginals_pass=marginal_error <= neuron_tol,
            cross_covariance_standard_error=covariance_se, cross_covariance_pass=covariance_ok,
            cross_covariances=cross,
        )
    valid = variances[1] > variances[0] and all(
        arm["variance_pass"] and arm["marginals_pass"] and arm["cross_covariance_pass"]
        for arm in arm_reports.values()
    )
    return dict(
        valid=bool(valid), rate_hz=rate_hz, ticks_per_channel=ticks,
        measured_switch_fraction=switched / total_ticks, exact={key: str(value) for key, value in moments.items()},
        measured_variance_ratio=float(variances[1] / variances[0]), **arm_reports,
    )


def evaluate(registration, digest, output):
    started, cpu = time.perf_counter(), time.process_time()
    ref = bind(registration)
    plan = json.loads(registration.read_text(encoding="utf-8"))
    if (registration.resolve().parent != WORK.resolve() or ref["sha256"] != digest
            or plan["schema"] != REGISTRATION or plan["status"] != "sealed_before_fixture"
            or plan["source"] != bind(Path(__file__)) or plan["policy"] != POLICY):
        raise ValueError("Expected the exact prospective fixture registration and source")
    if output.exists():
        raise FileExistsError("Preserve the existing fixture")
    boundary = check_boundaries()
    rates = [evaluate_rate(case, rate, ticks) for case, (rate, ticks) in enumerate(RATES_AND_TICKS, 1)]
    valid = boundary["valid"] and all(row["valid"] and row["exact"]["variance_ratio"] == "2" for row in rates)
    return publish(output, dict(
        schema=RESULT, status="verified_offline_moments" if valid else "offline_fixture_gate_failed",
        registration=ref, source=plan["source"], numpy_version=np.__version__, boundary=boundary, rates=rates,
        scope=POLICY["scope"], native_paths=0, human_outcomes_read=False,
        process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-started,
    ))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("register").add_argument("--output", type=Path, required=True)
    run = sub.add_parser("evaluate")
    run.add_argument("--registration", type=Path, required=True)
    run.add_argument("--sha256", required=True)
    run.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = register(args.output) if args.action == "register" else evaluate(args.registration, args.sha256, args.output)
    print(json.dumps(result))
