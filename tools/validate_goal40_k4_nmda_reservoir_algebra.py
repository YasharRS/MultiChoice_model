"""Algebra-only qualification of a K4 NMDA reservoir with preserved focal self-weights."""
from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path
from time import perf_counter, process_time
import json
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from decision.config import WangConfig
from decision.goal40_reciprocal_nmda import DEFAULT_PAIR, NOMINAL, PARENT_SHA256
from tools import goal39_k4_archive as archive

ROOT = Path(__file__).resolve().parents[1]
OUT = archive.WORK / "pooled_human_fit_20261112_v40"
ORIGINAL = archive.WORK / "pooled_human_fit_20261111_v38/reporting_original_folds_registration_01.json"
W0_WORK = archive.WORK / "kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z"
PARENT = ROOT / "decision/recurrence_ablation_graph.py"
SOURCE_PILOT = ROOT / "research/GOAL40_K4_RECIPROCAL_NMDA_PILOT_20261112.json"
SCHEMA = "goal40_k4_NMDA_self_preserving_reservoir_algebra_v1"
SIZES = (240, 240, 240, 240, 640)
SEED = 809314


def save_new(path, value):
    path = path.resolve()
    archive.require(path.parent == OUT.resolve(), "Use a fresh Goal40 work output")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return archive.reference(path)


def w0_identity():
    original = archive.read(ORIGINAL)
    bank_path = archive.bound(original["native_bank"], archive.BANK_SHA256)
    bank = archive.read(bank_path)
    job, = (row for row in bank["jobs"] if row["task"] == archive.TASK)
    inv_path = W0_WORK / "artifact_inventory/wang-r10-4c-s1.json"
    inv = archive.read(inv_path)
    row, = (item for item in inv["files"] if item["name"] == "human_outputs/report.json")
    report_path = archive.bound(dict(path=row["local_path"], sha256=row["sha256"]))
    report = archive.read(report_path)
    cfg = WangConfig(**{key: report["config"][key] for key in WangConfig.__dataclass_fields__})
    parameters = report["fixed_circuit_parameters"]
    policy = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
                  dwell_ms=50., gate_fraction=0.)
    archive.require(job["status"] == "verified" and inv["ref"] in job["shard_refs"]
                    and inv["version_number"] == 1 and inv["backup_complete"] and report["status"] == "complete"
                    and row["backup_status"] in ("downloaded","verified") and job["decision_readout"] == policy
                    and (cfg.n_choices, cfg.batch_size, cfg.n_e, cfg.n_i, cfg.pool_size,
                         cfg.n_nonselective, cfg.dt_ms) == (4, 20, 1600, 400, 240, 640, .1)
                    and parameters["effective_w_plus"] == NOMINAL.w_plus == cfg.w_plus
                    and parameters["effective_w_minus"] == NOMINAL.w_minus == cfg.w_minus
                    and archive.digest(PARENT) == PARENT_SHA256, "Exact protected W0 geometry changed")
    refs = dict(archive_registration=archive.reference(ORIGINAL), bank=original["native_bank"],
                inventory=archive.reference(inv_path), actual_W0_report=archive.reference(report_path),
                unchanged_graph=archive.reference(PARENT), failed_pilot_registration=archive.reference(SOURCE_PILOT))
    return refs, cfg, parameters, policy


def register(output):
    refs, cfg, parameters, policy = w0_identity()
    return save_new(output, dict(schema=SCHEMA, status="locked_before_algebra",
        source=archive.reference(Path(__file__)), inputs=refs, config=cfg.to_dict(),
        prior_technical_attempt=archive.reference(OUT/"k4_nmda_reservoir_algebra_failure_01.json"),
        protected_parameters=parameters, protected_readout=policy, populations=list(SIZES),
        focal_indices=list(DEFAULT_PAIR), reservoir_index=4, synthetic_seed=SEED,
        delta=(cfg.w_plus-cfg.w_minus)*.25,
        delta_role="The failed .25 pilot's absolute reciprocal increment, for a mechanical comparator only.",
        rule="Target rows and source columns. Add delta to the two reciprocal pair blocks. "
             "Subtract rho*delta in all four pair/reservoir directions. Add 2*rho^2*delta to the "
             "reservoir self block, with rho=240/640. Keep every selective self block fixed.",
        tests="Exact population-weighted row and column conservation by rational factors; dense "
              "all-neuron row/column mass, nonnegativity and selective self equality; compact "
              "population expression on two isolated arbitrary synthetic replicas; sign using "
              "above/equal/below partner mean relative to the reservoir.",
        next_requirements="Implement a separate graph only after independent review. Require exact zero-arm "
              "W0 replay, dense/population and CPU/CUDA full circuit parity, actual variable readback, "
              "matched blank and strong preferred control for every option, then weak pair-biased/equal "
              "controls with the same schedules, slots and seeds. Select no human-fit dose from the algebra.",
        scientific_direction_selected=False, raw_human_data_read=False, held_outcomes_read=False,
        simulation=False, gpu=False, new_native_image_paths=0))


def prove(cfg, delta):
    n = cfg.n_e
    pair_a, pair_b = DEFAULT_PAIR
    rho = Fraction(cfg.pool_size, cfg.n_nonselective)
    # Use explicit exact fractional block coefficients for the conservation proof.
    coeff = [[Fraction(0) for _ in SIZES] for _ in SIZES]
    coeff[pair_a][pair_b] = coeff[pair_b][pair_a] = Fraction(1)
    for choice in (pair_a, pair_b):
        coeff[choice][4] = coeff[4][choice] = -rho
    coeff[4][4] = 2*rho*rho
    for i in range(len(SIZES)):
        archive.require(sum(coeff[i][j]*SIZES[j] for j in range(len(SIZES))) == 0
                        and sum(coeff[j][i]*SIZES[j] for j in range(len(SIZES))) == 0,
                        "Rational population-weighted mass differs")

    pools = np.repeat(np.arange(len(SIZES)), SIZES)
    target, source = pools[:, None], pools[None, :]
    protected = np.where(target == 4, 1., np.where(target == source, cfg.w_plus, cfg.w_minus))
    # Materialize per-neuron masks independently of the population-expression implementation.
    change = np.zeros((n,n), dtype=np.float64)
    for choice, rival in ((pair_a,pair_b),(pair_b,pair_a)):
        change[(target == choice) & (source == rival)] = delta
        change[(target == choice) & (source == 4)] = -float(rho)*delta
        change[(target == 4) & (source == choice)] = -float(rho)*delta
    change[(target == 4) & (source == 4)] = 2*float(rho)**2*delta
    candidate = protected + change
    direct_delta = candidate-protected
    errors = {key:float(np.max(np.abs(direct_delta.sum(axis=axis))))
              for key,axis in (("incoming",1),("outgoing",0))}
    subtract_totals_drift = {key:float(np.max(np.abs(candidate.sum(axis=axis)-protected.sum(axis=axis))))
                             for key,axis in (("incoming",1),("outgoing",0))}
    archive.require(max(errors.values()) < 1e-11 and candidate.min() >= 0.,
                    "Dense weight balance or nonnegativity differs")
    self_indices = (target == source) & (target < 4)
    archive.require(np.array_equal(candidate[self_indices], protected[self_indices]),
                    "Selective within-pool NMDA must be identical")

    rng = np.random.default_rng(SEED)
    states = rng.uniform(0., 1., (2,n,8))
    states[:,: ,0] = .4
    states[:,pools == pair_b,1] = .9
    states[:,pools == pair_b,2] = .1
    states[:,pools == pair_a,3] = .9
    states[:,pools == pair_a,4] = .1
    states[:,pools == 4,1:5] = .5
    dense = np.zeros((2*n,2*n), dtype=np.float64)
    dense[:n,:n] = change
    dense[n:,n:] = change
    out = (dense @ states.reshape(2*n,-1)).reshape(2,n,-1)
    grouped = np.stack([states[:,pools == i].sum(axis=1) for i in range(len(SIZES))],axis=1)
    expected = np.zeros_like(out)
    for choice,rival in ((pair_a,pair_b),(pair_b,pair_a)):
        expected[:,pools == choice] = delta*(grouped[:,rival]-float(rho)*grouped[:,4])[:,None]
    expected[:,pools == 4] = (delta*(-float(rho)*(grouped[:,pair_a]+grouped[:,pair_b])
                                    + 2*float(rho)**2*grouped[:,4]))[:,None]
    error = float(np.max(np.abs(out-expected)))
    altered = states.copy()
    altered[1] = 0.
    altered_output = (dense @ altered.reshape(2*n,-1)).reshape(2,n,-1)
    isolation = np.array_equal(altered_output[0], out[0]) and not altered_output[1].any()
    cross_zero = not dense[:n,n:].any() and not dense[n:,:n].any()
    a,c = np.flatnonzero(pools == pair_a)[0], np.flatnonzero(pools == pair_b)[0]
    direction = (not np.any(np.abs(out[:,:,0])>1e-11) and np.all(out[:,a,1]>0.)
                 and np.all(out[:,a,2]<0.) and np.all(out[:,c,3]>0.) and np.all(out[:,c,4]<0.))
    archive.require(error < 1e-11 and isolation and cross_zero and direction,
                    "Dense/compact, isolation, or conditional direction differs")
    return dict(rational_balance=True, dense_sum_max_errors=errors,
                subtract_large_totals_drift=subtract_totals_drift, nonnegative=True,
                minimum_weight=float(candidate.min()), selective_self_exact=True,
                dense_vs_population_max_abs_error=error, isolated_replicas=2,
                exact_zero_cross_replica_blocks=cross_zero, changed_second_leaves_first_exact=isolation,
                conditional_direction_verified=True, synthetic_states_per_replica=8,
                pair_cross_weight_before_after=[cfg.w_minus,cfg.w_minus+delta],
                reservoir_to_pair_weight_before_after=[cfg.w_minus,cfg.w_minus-float(rho)*delta],
                pair_to_reservoir_weight_before_after=[1.,1.-float(rho)*delta],
                reservoir_self_weight_before_after=[1.,1.+2*float(rho)**2*delta])


def run(registration, digest, output):
    start, cpu = perf_counter(), process_time()
    lock_ref = archive.reference(registration)
    lock = archive.read(registration)
    refs, cfg, parameters, policy = w0_identity()
    archive.require(lock_ref["sha256"] == digest and lock["schema"] == SCHEMA
                    and lock["source"] == archive.reference(Path(__file__)) and lock["inputs"] == refs
                    and lock["config"] == cfg.to_dict() and lock["protected_parameters"] == parameters
                    and lock["protected_readout"] == policy and lock["synthetic_seed"] == SEED
                    and lock["delta"] == .25*(cfg.w_plus-cfg.w_minus), "Prospective algebra lock differs")
    measurements = prove(cfg, lock["delta"])
    return save_new(output, dict(schema=SCHEMA, status="verified_algebra_only", registration=lock_ref,
        measurement=measurements, prospective_sign="Pair-target change is proportional to the partner "
            "mean NMDA gate minus the reservoir mean; archive coverage and nonlinear dynamics "
            "cannot establish a beneficial behavioral sign.",
        raw_human_data_read=False, held_outcomes_read=False, scientific_direction_selected=False,
        simulation=False,gpu=False,new_native_image_paths=0,process_seconds=process_time()-cpu,
        wall_seconds=perf_counter()-start))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage",required=True)
    seal, proof = sub.add_parser("register"), sub.add_parser("run")
    proof.add_argument("--registration",type=Path,required=True)
    proof.add_argument("--sha256",required=True)
    for command in (seal,proof):
        command.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    print(register(args.output) if args.stage=="register" else run(args.registration,args.sha256,args.output))
