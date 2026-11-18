"""One prospectively registered class-column strength probe, not a circuit fit.

Only the original K3 center and two actual R1 axes identify the two sensitivities.
Their saturated linear model has no residual degrees of freedom or interaction
validation. R3 adds conditional uncertainty, never a fourth parameter coordinate.
The LP predicts only accuracy/DT; five guards are actual promotion requirements,
not predicted constraints. No native execution, input training or submission here.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import route_filtered_wang_bayesian as route
from tools import advance_filtered_native_wang as frozen
from tools.run_filtered_native_wang import checked, pin, require, write_new

local = route.local
SCHEMA = "parallel_K3_class_strength_exploratory_registration_v1"
HISTORY_SHA256 = "99a34039d6b252d32202dc091ca24f7ebfc1e11ba0fb7bf30cf75b831bf903a5"
SOURCE_PINS = {
    "tools/route_filtered_wang_bayesian.py": "315de0daa8b40fe7a2da9a82c40d3215d369d2fef5faa7138a2fa1c05766542f",
    "tools/advance_filtered_native_wang.py": "4743d1ae0e367cfd9ad41a7b943bae422ae07b760835b7aea63514966a3202c8",
    "behavioral/research/targeted_wang_search.py": "c12f796a93416e04076ebf12c9b231a300bcdc83d297208a5462decdbd0945ab",
    "tools/monitor_intrinsic_filtered_wang.py": "59af8c594b6cf34d826ade9691fa9026e0c69764bc04a2bc97e946ef10223e3c",
    "tools/kaggle_parallel_vision.py": "90ef8ed46ca354a4fd9434f85fbc2cc0747fe44e097f6672c0fdccab8cc04435",
}
GUARDS = ("accuracy_mae", "choice_jsd", "max_response_bias", "tie_fraction", "timeout_fraction")


def _registration(path, output):
    receipt, reg = frozen._load(path)
    require(reg["schema"] == SCHEMA and reg["status"] == "registered_prospectively"
        and reg["scope"] == local.SCOPE and reg["task"] == "3class"
        and reg["one_proposal_only"] is True and reg["actual_native_runs_at_registration"] == 0
        and reg["confidence_in_cost"] is False and reg["accepted"] is False
        and reg["promotion_references"] == ["original_neutral_theta0", "current_Dog_plus_Horse_minus_theta0"]
        and reg["all_five_guards_HH_R3_R10_unchanged"] is True,
        "A sealed prospective one-probe registration is required before authentication or fitting")
    stamp = datetime.fromisoformat(reg["registered_at"])
    require(stamp.tzinfo is not None and stamp <= datetime.now(timezone.utc), "Prospective registration timestamp required")
    require(Path(reg["proposal_output"]).resolve() == Path(output).resolve() and not Path(output).exists(),
            "One immutable registered output directory only")
    require(reg["method_source"]["sha256"] == pin(__file__)["sha256"], "Planner source differs from registration")
    for name, expected in SOURCE_PINS.items():
        require(pin(ROOT/name)["sha256"] == expected, "Sealed numerical dependency changed")
    require(reg["history"]["sha256"] == HISTORY_SHA256, "Only the exact original class-strength history is authorized")
    old = checked(reg["old_failed_head_qualification"])
    require(old["bridge_stage_qualified"] is False, "The old tie/SEM failure must remain failed")
    return receipt, reg


@contextmanager
def numerical_runtime():
    """Same two OS-held slots as native observers; no change to LP mathematics."""
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    from threadpoolctl import threadpool_limits
    original = local.linprog
    info = dict(coordination_root=str(ROOT.parent/"work/native_intrinsic_observer_coordination"),
                maximum_simultaneous_fitters=2, BLAS_threads=1, HiGHS_threads=1, solver_time_limit_seconds=120.)
    def serial(*args, **kwargs):
        kwargs["options"] = dict(kwargs.get("options", {}), threads=1, time_limit=120.)
        return original(*args, **kwargs)
    with numerical_slot(state_lock, Path(info["coordination_root"])), threadpool_limits(limits=1):
        local.linprog = serial
        try:
            yield info
        finally:
            local.linprog = original


def plan_authenticated(auth, state, *, pending=()):
    """Plan from already authenticated JSON only; callable with synthetic fixtures."""
    _, target, lock, registry, _, _, _ = state
    h = auth["history"]
    require(h["task"] == target["task"] == registry["task"] == "3class" and h["scope"] == local.SCOPE
            and registry["phase"] == "bridge" and len(registry["parameters"]) == 2
            and h.get("next_request") is None and h["plateau_rounds"] < 2,
            "Original two-dimensional class-strength history without pending work required")
    r1, zero = route._observations(auth)
    require(len(r1) == 3 and len({tuple(item["record"]["coordinates"]) for item in r1}) == 3,
            "Exactly three unique actual R1 points, not R3 pseudopoints, required")
    require({tuple(item["record"]["coordinates"]) for item in r1} == {(0.,0.),(1.,0.),(0.,1.)},
            "Original center and two independent measured axes required")
    require(lock["geometry"]["total_neurons"] == 3000 and lock["native_protocol"]["stimulus_duration_ms"] == 500.
            and lock["native_protocol"]["threshold_hz"] == 25. and lock["DT_slope"] == 1.,
            "Current fixed original circuit/clock only")
    best = min(r1, key=lambda item:item["score"]["objective"]["J"])
    traces, feasible = [], []
    for item in r1:
        comparisons = {name:{g:item["score"]["metrics"][g]-ref["score"]["metrics"][g] for g in GUARDS}
                       for name,ref in (("original_neutral_theta0",zero),("current_Dog_plus_Horse_minus_theta0",best))}
        passed = all(v <= 1e-12 for d in comparisons.values() for v in d.values())
        traces.append(dict(key=item["record"]["key"], coordinates=item["record"]["coordinates"],
                           actual_R1_guard_deltas=comparisons, all_five_point_guards_nonworse_against_both=passed))
        if passed:
            feasible.append(item)
    require(feasible, "No actual R1 anchor passes all five point guards against both references")
    anchor = min(feasible,key=lambda item:item["score"]["objective"]["J"])
    fit = local.fit_linear_response([item["record"]["coordinates"] for item in r1],
        dict(accuracy=[item["score"]["residuals"]["normalized_accuracy"] for item in r1],
             DT=[item["score"]["residuals"]["normalized_DT"] for item in r1]),
        [item["record"]["metadata"] for item in r1], registry=registry,anchor_index=r1.index(anchor),pending=pending)
    require(fit["status"] == "identified_linear_response" and fit["rank"] == 2 and fit["actual_measurements"] == 3,
            "Three actual R1 points must identify rank two; no fabricated inverse")
    radius = min(1.,h["trust_radius"])
    proposal = local.propose_local_step(registry,fit,trust_radius=radius,pending=pending,l1_penalty=.01)
    require(proposal["proposal"] is not None and math.isfinite(proposal["predicted_J"])
            and proposal["anchor_J"]-proposal["predicted_J"] > 1e-6,
            "No positive genuinely novel bounded LP probe; do not hand-tweak or broaden the grid")
    point = proposal["proposal"]["coordinates"]
    require(not any(max(abs(a-b) for a,b in zip(point,item["record"]["coordinates"])) <= 1e-8 for item in r1),
            "An observed coordinate cannot be relabeled novel")
    return fit, proposal, traces, radius


def prepare(registration, output):
    """After a sealed prospective registration, emit one LOCAL standard native request."""
    cpu,tick = time.process_time(),time.monotonic()
    reg_pin,reg = _registration(registration,output)
    with numerical_runtime() as runtime:
        pp,prepared = frozen._load(reg["prepared_run"])
        hp,history = frozen._load(reg["history"])
        ap,advance = frozen._load(reg["source_advance"])
        require(advance["actual_history"]["sha256"] == hp["sha256"] and advance["schema"] == frozen.SCHEMA
                and advance["next_request"] is None and history["next_request"] is None,
                "Exact completed original advance/history without pending request required")
        state = frozen._target_state(prepared,"3class")
        auth = route._authenticate(pp,prepared,"3class",hp,state,cache={},deadline=time.monotonic()+150.)
        fit,proposal,traces,radius = plan_authenticated(auth,state)
        require(time.monotonic()-tick <= 180., "Local authentication/planning elapsed gate expired")
        pins,target,lock,registry,_,_,_ = state
        template = next(iter(auth["collections"].values()))["request"]
        envelope = frozen._request(template,"3class",target,registry,proposal["proposal"]["coordinates"],[0],
            kind="focused_R1_step",diagnostics=dict(anchor_J=proposal["anchor_J"],predicted_J=proposal["predicted_J"],
                predicted_improvement=proposal["anchor_J"]-proposal["predicted_J"],trust_radius=radius,
                predictions_are_not_results=True,all_five_guards_and_both_references_required=True))
        route._native_request(envelope,state,template)
        output = Path(output).resolve()
        fit_pin = write_new(output/"sensitivity.json",fit)
        plan_pin = write_new(output/"linear_plan.json",proposal)
        guards_pin = write_new(output/"five_guard_review.json",dict(actual_R1_traces=traces,
            promotion_references=reg["promotion_references"],scientific_promotion_allowed=False,
            new_proposal_guards_predicted=False,old_failed_head_qualification=reg["old_failed_head_qualification"],accepted=False))
        sources=[pin(__file__),pin(route.__file__),pin(frozen.__file__),pin(local.__file__)]
        proposal_reg=write_new(output/"proposal_registration.json",dict(schema=route.REGISTRATION_SCHEMA,task="3class",
            scope=local.SCOPE,prepared_run=pp,parent_history=hp,source_advance=ap,source_pins=sources,
            native_request_sha256=route.digest(envelope["native_request"]),backend_diagnostics=plan_pin,
            R3_noise_provenance=None,five_guard_review=guards_pin,exact_cost_ledgers=auth["costs"],
            prospective_class_strength_registration=reg_pin,remote_submissions=0,accepted=False))
        provenance=dict(schema="parallel_K3_class_strength_proposal_provenance_v1",registration=reg_pin,parent_history=hp,
            old_failed_head_qualification=reg["old_failed_head_qualification"],intended_compute_owner="yasharkhiabanian",
            initial_account_cache_policy="fresh_reference_and_candidate; no foreign private cache parents",
            fixed_original_intrinsics=lock["intrinsic_parameters"],DT_offset_s=lock["DT_offset_s"],DT_slope=1.,
            actual_R1_design_points=3,rank=2,saturated_linear_fit=True,R3_is_not_fourth_coordinate=True,
            promotion_references=reg["promotion_references"],all_five_guards_HH_R3_R10_unchanged=True,
            numerical_runtime=runtime,source_pins=sources,accepted=False)
        envelope.update(proposal_registration=proposal_reg,parallel_class_strength=provenance)
        next_pin=write_new(output/"next_request.json",envelope)
        derived=deepcopy(auth["history"])
        derived.update(next_request=next_pin,parallel_class_strength=provenance,
            proposal_policy=dict(schema=route.POLICY,registration=proposal_reg,source_pins=sources,
                policy="One prospectively registered bounded 2D class-strength LP information probe; actual guards and both references mandatory.",
                scientific_objective_unchanged=True,predictions_are_not_results=True))
        history_pin=write_new(output/"history.json",derived)
        return write_new(output/"advance.json",dict(schema=frozen.SCHEMA,task="3class",scope=local.SCOPE,prepared_run=pp,
            parent_history=hp,actual_history=history_pin,next_request=next_pin,source_advance=ap,registration=proposal_reg,
            sensitivity=fit_pin,linear_plan=plan_pin,five_guard_review=guards_pin,exact_cost_ledgers=auth["costs"],
            decision=dict(status="parallel_class_strength_focused_R1_requires_actual_native_measurement",accepted=False,
                scientific_promotion_allowed=False,predictions_are_not_results=True,all_five_guards_required=True,
                both_references_required=True,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick),
            remote_submissions=0,native_bank=None,accepted=False,final_identity_locked=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(prepare(args.registration,args.output)))
