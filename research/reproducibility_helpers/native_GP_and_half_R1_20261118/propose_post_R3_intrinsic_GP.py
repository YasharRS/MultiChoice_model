"""One prospective constrained GP step after measured, unsuccessful R3 reviews.

Reuses the unchanged native history verifier, fixed-hyperparameter Matérn GP,
objective, physical registry and request emitter. It does not confirm weak old
axis points automatically, run a native model, or accept a fit. No BoTorch or
hyperparameter-learning claim is made by this NumPy/SciPy implementation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools import advance_intrinsic_filtered_wang as core

SCHEMA="post_measured_R3_intrinsic_GP_policy_v1"

def require(condition,message):
    if not condition:raise ValueError(message)

def pin(path):
    path=Path(path).resolve();data=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))

def read(path):return json.loads(Path(path).read_bytes())

def checked(receipt):
    require(pin(receipt["path"])["sha256"]==receipt["sha256"],"Registered input/source changed: "+receipt["path"])
    return read(receipt["path"])

def history_preserved(before,after):
    """Only a prospective request/policy may change; all actual evidence stays."""
    names=("schema","task","scope","bridge_lock","selected_head_sha256","target_sha256",
           "registry_sha256","records","rounds","trust_radius","plateau_rounds","bridge_cost_ancestry")
    for name in names:require(before[name]==after[name],"Actual history changed: "+name)
    require(after["accepted"] is False and after["final_identity_locked"] is False,"No proposal can lock/accept a model")

def deferred_axis(state,envelope,observed):
    require(envelope["kind"]=="paired_intrinsic_R3_confirmation","Only an unsubmitted axis confirmation may be deferred")
    require(len(envelope["points"])==1,"One old prospective confirmation expected")
    point=envelope["points"][0]
    matches=[r for r in state["records"] if r["repeat_ids"]==[0] and r["parameters"]==point["parameters"]]
    require(len(matches)==1 and matches[0]["point_guard_noninferiority"] is False,
            "A five-guard noninferior point retains its R3 priority")
    require(not any(r["repeat_ids"]==[0,1,2] and r["parameters"]==point["parameters"] for r in state["records"]),
            "A completed confirmation cannot be described as unsubmitted")
    require(len(observed)>=2 and all(not r["eligible_for_final_R10_review"] for r in observed),
            "At least two actual unsuccessful R3 reviews required")
    require(state["plateau_rounds"]<2,"Respect the existing two-round bottleneck stop")
    return matches[0]

@contextmanager
def capture_posterior(bayes,cache):
    """Record original numerical outputs; never replace their values."""
    original_posterior,original_acquisition=bayes._posterior,bayes._noisy_improvement
    def posterior(X,Y,noise,query,length_scale,**kwargs):
        value=original_posterior(X,Y,noise,query,length_scale,**kwargs)
        cache.update(X=np.array(X,copy=True),Y=np.array(Y,copy=True),likelihood_variance=np.array(noise,copy=True),
                     query=np.array(query,copy=True),posterior_mean=np.array(value[0],copy=True),posterior_covariance=np.array(value[1],copy=True))
        return value
    def acquisition(mean,cov,baseline_count,reference_index,samples,seed,**kwargs):
        value=original_acquisition(mean,cov,baseline_count,reference_index,samples,seed,**kwargs)
        cache.update(constrained_noisy_EI=np.array(value[0],copy=True),guard_feasibility_probability=np.array(value[1],copy=True),
                     baseline_count=np.array(baseline_count),reference_index=np.array(reference_index),MC_samples=np.array(samples),MC_seed=np.array(seed))
        return value
    bayes._posterior,bayes._noisy_improvement=posterior,acquisition
    try:yield
    finally:bayes._posterior,bayes._noisy_improvement=original_posterior,original_acquisition

def run(registration_path):
    registration_path=Path(registration_path).resolve();reg=read(registration_path)
    require(reg["schema"]==SCHEMA and reg["authorized_local_proposal_only"] is True,"Prospective local-only policy required")
    require(pin(__file__)["sha256"]==reg["algorithm"]["sha256"],"Algorithm changed after registration")
    for source in reg["source_pins"]:checked(source) if Path(source["path"]).suffix==".json" else require(pin(source["path"])["sha256"]==source["sha256"],"Source pin changed")
    old_advance=checked(reg["actual_advance"])
    review=checked(reg["independent_R3_review"])
    require(review["status"]=="passed" and review["actual_advance"]["sha256"]==reg["actual_advance"]["sha256"],"Independent actual R3 review mismatch")
    require(review["accepted"] is False and review["scientific"]["both_HH_components_within_bounds"] is False,"Current review has no accepted final fit")
    output=Path(reg["output"]).resolve();require(not output.exists(),"Preserve prior proposal attempt; do not repeat unchanged")
    start,cpu=time.monotonic(),time.process_time()
    output.mkdir(parents=True);(output/"prospective_registration.json").write_bytes(registration_path.read_bytes())
    lock_pin,lock,target,registry=core._read_lock(reg["bridge_lock"]["path"])
    require(lock_pin["sha256"]==reg["bridge_lock"]["sha256"] and lock["task"]=="4class","Exact retained W0 head required")
    require(lock["mode"]==core.RETAINED_LOCK and lock["DT_slope"]==1 and lock["DT_offset_s"]==reg["DT_offset_s"],"Frozen W0 clock/mode changed")
    hp,state,collections=core._history(reg["history"]["path"],lock_pin,lock,target,registry)
    require(hp["sha256"]==reg["history"]["sha256"]==old_advance["actual_history"]["sha256"],"Actual history differs")
    require(state["next_request"]==reg["deferred_request"],"Only the registered prospective axis request may be deferred")
    old_envelope=checked(reg["deferred_request"])
    observed=[checked(p) for p in old_advance["decision"]["actual_R3_reviews"]]
    old_point=deferred_axis(state,old_envelope,observed)
    before=deepcopy(state)
    r1=[r for r in state["records"] if r["repeat_ids"]==[0]]
    require(len(r1)==reg["required_actual_R1_points"]==6 and len(registry["parameters"])==4,"Six real initialized PRIMARY4 points required")
    require(reg["pending_requests"]==[],"This one-off policy expects reconciled terminal W0 runs, no pending W0 request")
    scores={r["key"]:core.checked(r["score"]) for r in r1}
    reference=next(r for r in r1 if not any(r["coordinates"]))
    baseline=scores[reference["key"]]
    observations=[core.bayes.observation_from_score(r,scores[r["key"]],reference_score=baseline,
        accuracy_margin=target["margins"]["accuracy"],is_reference=r is reference) for r in r1]
    obs_pin=core.write_new(output/"actual_R1_observations_private.json",observations)
    noise,provenance=core._R3_noise(lock,target,state,collections,output)
    noise_pin=core.write_new(output/"actual_R3_noise_provenance.json",dict(noise=noise,provenance=provenance))
    cache={};GP_start,GP_cpu=time.monotonic(),time.process_time()
    with capture_posterior(core.bayes,cache):
        gp=core.bayes.propose(registry,observations,pending=[],r3_noise=noise,trust_radius=state["trust_radius"],
            seed=reg["seed"],candidate_count=64,mc_samples=256,length_scale=1.,max_seconds=reg["GP_watchdog_seconds"])
    GP_cost=dict(process_CPU_seconds=time.process_time()-GP_cpu,wall_seconds=time.monotonic()-GP_start)
    gp_pin=core.write_new(output/"GP_diagnostics.json",gp)
    cache_pin=None
    if cache:
        p=output/"GP_posterior_private.npz"
        with p.open("xb") as f:np.savez_compressed(f,**cache)
        cache_pin=pin(p)
    decision=dict(status=gp["status"],accepted=False,final_identity_locked=False,all_five_guards_required=True,
        objective="max(mean(abs(accuracy_signed_normalized)),mean(abs(DT_signed_normalized)))",
        DT_offset_s=lock["DT_offset_s"],DT_slope=1.,Bayesian_diagnostics=gp_pin,actual_R3_reviews=old_advance["decision"]["actual_R3_reviews"],
        planning_policy=pin(registration_path),planner_source=pin(__file__),
        deferred_unsubmitted_request=reg["deferred_request"],deferred_point_guard_deltas=old_point["guard_deltas"],
        deferral_is_not_measurement_or_cancellation=True,actual_history_preserved=True,pending_W0_requests=[],
        plateau_rounds=state["plateau_rounds"],trust_radius=state["trust_radius"],
        fixed_hyperparameter_Matern_GP_not_BoTorch=True,predictions_are_not_results=True)
    envelope=None
    if gp["proposal"] is not None:
        coordinates=gp["proposal"]["coordinates"];parameters=core._physical(registry,coordinates)
        require(not any(r["parameters"]==parameters for r in r1),"No repeated actual R1 point")
        envelope=core._request(lock_pin,lock,registry,[coordinates],[0],kind="intrinsic_Bayesian_R1_step",diagnostics=dict(
            constrained_noisy_expected_improvement=gp["proposal"]["constrained_noisy_expected_improvement"],
            posterior_mean_J=gp["proposal"]["posterior_mean_J"],predictions_are_not_results=True,prospective_planning_policy=pin(registration_path)))
        decision["status"]="intrinsic_Bayesian_R1_requires_actual_native_measurement"
    state["post_R3_scheduling_policy"]=dict(registration=pin(registration_path),deferred_unsubmitted_axis_request=reg["deferred_request"],prior_actual_history=hp)
    advance=core._emit(output,lock_pin,state,envelope,decision,parent_history=hp)
    updated=checked(checked(advance)["actual_history"]);history_preserved(before,updated)
    require(read(reg["history"]["path"])==before,"Original history was mutated")
    report=dict(schema="actual_post_R3_intrinsic_GP_proposal_report_v1",status=decision["status"],registered_method=pin(registration_path),
        source=pin(__file__),created_at=datetime.now(timezone.utc).isoformat(),actual_advance=advance,parent_history=hp,
        actual_R1_observations=obs_pin,actual_R3_noise=noise_pin,posterior_cache=cache_pin,GP_diagnostics=gp_pin,
        actual_training_points=len(r1),R3_means_added_as_R1_points=0,past_records_rounds_costs_radius_plateau_unchanged=True,
        new_fits_of_human_observers_or_connector=0,new_native_runs=0,remote_operations=0,accepted=False,
        cost=dict(process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,threads=1,GP=GP_cost))
    rp=core.write_new(output/"proposal_report.json",report)
    print(json.dumps(dict(report=rp,advance=advance,status=decision["status"],proposal=gp["proposal"],cost=report["cost"]),allow_nan=False))
    return rp

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--registration",type=Path,required=True)
    args=p.parse_args();run(args.registration)

if __name__=="__main__":main()
