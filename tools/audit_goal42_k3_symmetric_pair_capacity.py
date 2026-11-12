"""Bound Cow92 Dog dose rank under one shared symmetric, total-preserving pair mixer."""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from threadpoolctl import threadpool_limits

from tools import audit_goal42_k3_input_accumulation as dose
from tools import score_goal42_k3_input_off_choice as exact
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal42_K3_shared_symmetric_pair_capacity_v1"
WORK = dose.WORK
TRIGGER = dose.trigger
PAIRS = tuple(combinations(range(3),2))
CLOCKS = ("gate_300_ms","input_off_1050_ms")
CAPS = (.25,.5)
RANK_TOL = 1.e-7
VERIFY_TOL = 2.e-6
M = 2.
DOG = 1
INCIDENCE = np.array([[int(c in pair) for pair in PAIRS] for c in range(3)], dtype=float)
RULE = dict(
    identity="Exact same 420 K3 t11 source_0 ownTRAIN physical added sensory doses, no bin/clock/gain changes.",
    scope="One shared symmetric 3x3 doubly stochastic matrix across all images and clocks. "
          "Lambda is nonnegative for each unordered class pair, with each row's two incident weights "
          "summing to at most .25 or .50. Matrix diagonal is one minus that sum.",
    cap_roles="The .25 cap is the modest range. The .50 cap is a deliberately permissive nested envelope, "
              "matching the historical minimum diagonal. Each clock is bounded separately, allowing "
              "different optimizing witnesses and making the exclusion optimistic.",
    focus="Maximum possible number of Cow/.92 images where Dog can be among the dose maximizers.",
    easy="In guarded cases retain as a maximizer each originally correct unique dose leader at .68 and .74. "
         "Never use labels, noise or stimulus IDs when applying the actual candidate mixing matrix.",
    numerical="Divide each dose by its positive maximum only when forming equivalent rank inequalities. "
              "Allow a 1e-7 rank tolerance and all ties as successes. This is a generous rank-capacity "
              "test, not a physical per-image normalization. Verify MIP objective, dual, integrality, "
              "and independently verify guarded <=1 with expanded-tolerance singleton and pair LPs.",
    exploration="The two clocks, caps and exact same guard were evaluated interactively before this durable registration. "
                "This is a frozen exploratory capacity analysis, not confirmatory inference or a fit.",
    interpretation="A limited rank capacity diagnoses this deterministic mechanism under the easy guard. "
                   "It does not bound the actual circuit's stochastic choices or justify fitting/launching a candidate.",
)


def inputs():
    return dict(dose=TRIGGER.fixed_ref(exact.DOSE, exact.DOSE_SHA))


def sources():
    return [bind(p) for p in (Path(__file__),Path(dose.__file__))]


def register(output):
    return save_new(TRIGGER.output_path(output),dict(
        schema=SCHEMA,status="exploratory_rule_sealed",recorded_at=now(),rule=RULE,
        inputs=inputs(),sources=sources(),clock_names=list(CLOCKS),caps=list(CAPS),rank_tol=RANK_TOL,
        human_data_allowed=False,held_outcomes_allowed=False,physical_runs_allowed=False))


def rank_constraints(doses, classes):
    raw = np.asarray(doses,dtype=float)
    require(raw.ndim == 2 and raw.shape[1] == 3 and len(raw) == len(classes)
            and np.isfinite(raw).all() and (raw >= 0.).all() and np.all(raw.max(1) > 0.),
            "Require finite positive-dose K3 rows")
    e = raw/raw.max(1,keepdims=True)
    delta = np.zeros((len(raw),3,len(PAIRS)))
    for k,(a,b) in enumerate(PAIRS):
        delta[:,a,k],delta[:,b,k] = e[:,b]-e[:,a],e[:,a]-e[:,b]
    coeffs, offsets = [],[]
    for i,c in enumerate(classes):
        others = [k for k in range(3) if k != c]
        coeffs.append(delta[i,c]-delta[i,others])
        offsets.append(e[i,c]-e[i,others])
    return np.asarray(coeffs),np.asarray(offsets)


def rank_window(rows,clock):
    focal = [r for r in rows if (r["label"],r["noise"]) == (0,.92)]
    easy = [r for r in rows if r["noise"] in (.68,.74) and r[clock]["choice"] == r["label"]]
    require(len(focal) == 28 and len(easy) == (122 if clock == CLOCKS[0] else 130),
            "Exact focal/easy dose scope changed")
    def pack(items, classes):
        return rank_constraints([r[clock]["expected_events_per_neuron"] for r in items],classes)
    return focal,easy,pack(focal,[DOG]*len(focal)),pack(easy,[r["label"] for r in easy])


def solve(focus, easy, cap):
    a,b = focus
    n = len(a)
    require(a.shape == (n,2,3) and b.shape == (n,2), "Unexpected rank geometry")
    gate_a,gate_b = easy
    static = np.concatenate((INCIDENCE,-gate_a.reshape(-1,3)),axis=0)
    static_limit = np.r_[np.full(3,cap),gate_b.reshape(-1)+RANK_TOL]
    static = np.pad(static,((0,0),(0,n)))
    # -a@x + M*z <= b + M + tolerance. The two comparisons share each image's z.
    binaries = np.repeat(np.eye(n),2,axis=0)
    focus_rows = np.concatenate((-a.reshape(-1,3),M*binaries),axis=1)
    hi = np.r_[static_limit,b.reshape(-1)+M+RANK_TOL]
    objective = np.r_[np.zeros(3),-np.ones(n)]
    outcome = milp(objective, integrality=np.r_[np.zeros(3),np.ones(n)],
                   bounds=Bounds(np.zeros(n+3),np.ones(n+3)),
                   constraints=LinearConstraint(np.concatenate((static,focus_rows)), -np.inf, hi),
                   options={"time_limit":5.,"mip_rel_gap":0.})
    require(outcome.status == 0 and outcome.success and outcome.mip_gap == 0.
            and abs(outcome.fun-outcome.mip_dual_bound) < 1e-10 and np.isfinite(outcome.x).all(),
            "Pair capacity search lacks a finite closed integer primal/dual certificate")
    x = outcome.x[:3]
    picked = np.rint(outcome.x[3:]).astype(int)
    require(np.max(np.abs(outcome.x[3:]-picked)) <= 1.e-6
            and np.isin(picked,(0,1)).all() and picked.sum() == round(-outcome.fun)
            and (x >= -VERIFY_TOL).all() and (INCIDENCE@x <= cap+VERIFY_TOL).all(),
            "Invalid independent primal weights or integer witness")
    matrix = np.diag(1.-INCIDENCE@x)
    for (i,j),value in zip(PAIRS,x,strict=True):
        matrix[i,j] = matrix[j,i] = value
    np.testing.assert_allclose(matrix.sum(0),1.,rtol=0.,atol=1e-12)
    np.testing.assert_allclose(matrix.sum(1),1.,rtol=0.,atol=1e-12)
    easy_differences = gate_a@x+gate_b
    focus_differences = a[picked==1]@x+b[picked==1]
    require((easy_differences >= -VERIFY_TOL).all() and (focus_differences >= -VERIFY_TOL).all(),
            "Primal witness violates separately evaluated easy/focal conditions")
    return dict(maximum_dog_among_maximizers=int(picked.sum()), pair_weights=x.tolist(),
                mixing_matrix=matrix.tolist(), witness_focal_positions=np.flatnonzero(picked).tolist(),
                max_integrality_error=float(np.max(np.abs(outcome.x[3:]-picked))),
                minimum_guarded_easy_margin=float(easy_differences.min()) if easy_differences.size else None,
                minimum_witness_focal_margin=float(focus_differences.min()) if focus_differences.size else None,
                primal_objective=float(outcome.fun),dual_bound=float(outcome.mip_dual_bound),mip_gap=float(outcome.mip_gap),
                node_count=int(outcome.mip_node_count),status=int(outcome.status),solver_message=str(outcome.message))


def guarded_pair_certificate(focus,easy,cap):
    a,b = focus
    ea,eb = easy
    A = np.concatenate((INCIDENCE,-ea.reshape(-1,3)),axis=0)
    limit = np.r_[np.full(3,cap+VERIFY_TOL),eb.reshape(-1)+VERIFY_TOL]
    statuses = {"feasible":0,"infeasible":0}
    def feasible(ids):
        check = linprog(np.zeros(3), A_ub=np.concatenate((A,-a[ids].reshape(-1,3)),axis=0),
                        b_ub=np.r_[limit,b[ids].reshape(-1)+VERIFY_TOL], bounds=(0.,1.),
                        method="highs",options={"primal_feasibility_tolerance":1.e-9,
                                                "dual_feasibility_tolerance":1.e-9,"time_limit":3.})
        require(check.status in (0,2), "Independent guarded LP did not decide feasibility")
        statuses["feasible" if check.status == 0 else "infeasible"] += 1
        return check.status == 0
    eligible = [i for i in range(len(a)) if feasible([i])]
    pair_count = 0
    for pair in combinations(eligible,2):
        pair_count += 1
        require(not feasible(list(pair)), "Expanded-tolerance guard allows two Dog maximizers")
    return dict(singletons_checked=len(a),feasible_singletons=eligible,pairs_checked=pair_count,
                lp_status_counts=statuses,expanded_rank_and_cap_tolerance=VERIFY_TOL,
                guarded_capacity_upper=int(bool(eligible)))


def run(registration,sha256,output):
    cpu, wall = process_time(),perf_counter()
    output = TRIGGER.output_path(output)
    lock_ref = TRIGGER.fixed_ref(registration,sha256)
    lock = read(checked(lock_ref))
    require(lock["schema"] == SCHEMA and lock["status"] == "exploratory_rule_sealed"
            and lock["rule"] == RULE and lock["clock_names"] == list(CLOCKS) and lock["caps"] == list(CAPS)
            and lock["rank_tol"] == RANK_TOL and lock["sources"] == sources() and lock["inputs"] == inputs(),
            "Fixed symmetric pair-mixer analysis changed")
    report = read(checked(lock["inputs"]["dose"]))
    rows = report["paths"]
    require(report["status"] == "verified_fixed_input_comparators_descriptive"
            and len(rows) == len({r["index"] for r in rows}) == 420 and not report["held_outcomes_opened"],
            "Exact 420 ownTRAIN dose rows required")
    results = {}
    with reserve(WORK/"cpu_fit_slots",timeout=30),threadpool_limits(limits=1):
        for clock in CLOCKS:
            focal,easy,focus,guards = rank_window(rows,clock)
            records = {}
            for cap in CAPS:
                unguarded = solve(focus,(np.empty((0,2,3)),np.empty((0,2))),cap)
                guarded = solve(focus,guards,cap)
                proof = guarded_pair_certificate(focus,guards,cap)
                require(guarded["maximum_dog_among_maximizers"] == proof["guarded_capacity_upper"] == 1,
                        "Independent expanded-tolerance LP ceiling differs from the exploratory result")
                for arm in (unguarded,guarded):
                    arm["witness_focal_indices"] = [focal[i]["index"] for i in arm["witness_focal_positions"]]
                proof["feasible_focal_indices"] = [focal[i]["index"] for i in proof["feasible_singletons"]]
                records[str(cap)] = dict(unguarded=unguarded,guarded=guarded,expanded_LP_proof=proof)
            results[clock] = dict(eligible_easy_rows=len(easy), focal_rows=len(focal), caps=records)
    return save_new(output,dict(schema=SCHEMA,status="verified_exploratory_shared_symmetric_pair_capacity",
        recorded_at=now(),registration=lock_ref,results=results,
        easy_preserving_guarded_capacity_at_most_one=True,
        human_aggregate_parsed=False,raw_subject_rows_opened=False,held_outcomes_opened=False,
        new_native_paths=0,new_gpu_jobs=0,fitted_behavioral_parameters=0,model_promoted=False,
        process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stage = parser.add_subparsers(dest="stage",required=True)
    stage.add_parser("register").add_argument("--output",type=Path,required=True)
    assay = stage.add_parser("run")
    assay.add_argument("--registration",type=Path,required=True)
    assay.add_argument("--sha256",required=True)
    assay.add_argument("--output",type=Path,required=True)
    args=vars(parser.parse_args())
    method=args.pop("stage")
    print((register if method == "register" else run)(**args))
