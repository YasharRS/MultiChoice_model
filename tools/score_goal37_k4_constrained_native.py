"""Score the protected-paired K4 pilot on the original 4,000 ownTRAIN choices."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np

from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_goal37_sensory_composition_choices import (
    GUARDS, TOL, checked, endpoints, fractions, metrics, native_counts, require,
)


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
SCHEMA = "goal37_k4_constrained_choice_registration_v1"
BANK_SCHEMA = "verified_goal37_k4_constrained_native_R0_v1"
PROTOCOL_SHA = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
SEED = 2026110201


def scope(preparation, digest):
    require(sha(preparation) == digest, "Exact immutable native preparation required")
    prep = read(preparation)
    jobs = read(checked(prep["jobs_manifest"]))
    job, = jobs["jobs"]
    review = read(checked(prep["input_review"]))
    inputs = read(checked(review["preparation"]))
    plan = read(checked(review["native_plan"]))
    refit = read(checked(inputs["refit"]))
    context, = [row for row in refit["contexts"] if row["context"] == "source_0"]
    feature_plan = read(checked(read(checked(refit["registration"]))["worker_plan"]))
    protocol = read(checked(inputs["protocol"]))
    fold = protocol["tasks"]["4class"]["folds"]["source"][0]
    require(prep["schema"] == "goal37_k4_constrained_native_preparation_v1"
            and review["status"] == "verified" and review["actual_protected_pairs"] == 200
            and review["held_human_outcomes_read"] is False and review["qualified_context"] == "source_0"
            and job["native_plan"] == plan and plan["neural_seed"] == SEED
            and inputs["protocol"]["sha256"] == PROTOCOL_SHA
            and context["train_signature"] == fold["train_signature"] == review["original_TRAIN_signature"]
            and Path(context["training_targets"]["path"]).name == "source_0_TRAIN.npz",
            "Original native pilot or ownTRAIN target identity changed")
    return prep, job, inputs, context, feature_plan, fold


def human_matrices(context, feature_plan, fold, indices):
    samples = feature_plan["features"]["samples"]
    allowed = set(fold["train_ids"])
    own = {i for i, row in enumerate(samples) if row["source_id"] in allowed}
    require(len(own) == 560 and len(indices) == 200 and indices <= own, "Original 560 ownTRAIN or 200 pilot rows differ")
    with np.load(checked(context["training_targets"]), allow_pickle=False) as archive:
        counts = archive["full"]
    require(counts.shape == (720, 4) and counts.dtype == np.float64
            and np.isfinite(counts).all() and np.all(counts >= 0.), "OwnTRAIN aggregate invalid")
    scaled = counts*11200.
    integer = np.rint(scaled).astype(np.int64)
    require(np.allclose(scaled,integer,rtol=0.,atol=1e-10)
            and set(np.flatnonzero(integer.sum(1))) == own and np.all(integer[list(own)].sum(1) == 20),
            "Archived balanced targets must replay original integer choice multiplicities")
    full, pilot = defaultdict(Counter), defaultdict(Counter)
    for i in sorted(own):
        row = samples[i]
        cell = (row["noise_level"], row["label"])
        counts_i = Counter({k:int(v) for k,v in enumerate(integer[i])})
        full[cell].update(counts_i)
        if i in indices:
            pilot[cell].update(counts_i)
    require(len(full) == len(pilot) == 20 and all(sum(v.values()) == 560 for v in full.values())
            and all(sum(v.values()) == 200 for v in pilot.values())
            and sum(sum(v.values()) for v in pilot.values()) == 4000, "Original class/noise counts differ")
    groups = sorted(pilot)
    human = fractions(pilot,200,groups)
    no_image = [[sum(full[(noise,k)][i] for k in range(4))/2240 for i in range(6)] for noise,_ in groups]
    return groups, human, no_image


def registration_fields(preparation,digest):
    prep,job,inputs,context,feature_plan,fold = scope(preparation,digest)
    indices = job["native_plan"]["coverage"]["image_indices"]
    groups,_,_ = human_matrices(context,feature_plan,fold,set(indices))
    return dict(
        source=bind(__file__), arithmetic_source=bind(ROOT/"tools/review_goal37_sensory_composition_choices.py"),
        preparation=bind(preparation), jobs_manifest=prep["jobs_manifest"], input_review=prep["input_review"],
        ownTRAIN_targets=context["training_targets"], protocol=inputs["protocol"],
        protected_original_endpoints=inputs["protected_endpoints"], prior_costs=prep["prior_costs"],
        image_indices=indices, groups=[list(group) for group in groups], human_human_margins=fold["human_human_margins"],
        scope="Original source_0 ownTRAIN R0: 40 sources, 200 images, 4,000 observations",
        guard_endpoints=list(GUARDS), tolerance=TOL, paired_comparator="protected_R0",
        guard_policy="All original choice metrics nonworse versus protected paired R0. Strictly lower original "
                     "margin-scaled choice loss versus protected R0 and original ownTRAIN noise-only comparator.",
        held_outcomes_allowed=False, observer_fits=0,
    )


def safe_output(path):
    path = path.resolve()
    require(path.is_relative_to(WORK) and path.parent.is_dir() and not path.exists(), "Use a new output under work")
    return path


def register(preparation,digest,output):
    fields = registration_fields(preparation,digest)
    output = safe_output(output)
    with state_lock(output):
        require(not output.exists(),"Preserve first score registration")
        write_json(output,dict(schema=SCHEMA,status="registered_before_native_outcomes_read",**fields))
    return bind(output)




def run(bank_path,bank_sha,registration,reg_sha,output):
    started = time.process_time()
    require(sha(bank_path) == bank_sha and sha(registration) == reg_sha, "Exact bank and score lock required")
    reg = read(registration)
    preparation = checked(reg["preparation"])
    fields = registration_fields(preparation,reg["preparation"]["sha256"])
    require(reg["schema"] == SCHEMA and reg["status"] == "registered_before_native_outcomes_read"
            and all(reg[key] == value for key,value in fields.items()), "Score contract changed")
    bank = read(bank_path)
    require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified"
            and bank["preparation"] == reg["preparation"] and bank["jobs_manifest"] == reg["jobs_manifest"]
            and bank["input_review"] == reg["input_review"] and bank["protocol"] == reg["protocol"]
            and bank["held_human_outcomes_read"] is False and bank["new_human_fits"] == 0
            and bank["image_indices"] == reg["image_indices"], "Verified exact native result required")
    if bank["scientific_status"] == "native_control_infeasible":
        require(bank["readout_eligible"] is False and bank["scoreable_native_paths"] == 0,
                "An ineligible control cannot contribute native endpoints")
        result = dict(status="native_control_infeasible",choice_scored=False,choice_qualified=False,
                      original_ownTRAIN_observations_scored=0)
    else:
        require(bank["readout_eligible"] is True and bank["scoreable_native_paths"] == 200
                and bank["scientific_status"] == "native_paths_complete", "Complete native pilot required")
        _,job,_,context,feature_plan,fold = scope(preparation,reg["preparation"]["sha256"])
        indices = set(reg["image_indices"])
        candidate = endpoints(checked(bank["candidate_endpoint"]),indices)
        original = endpoints(checked(bank["protected_endpoint"]),indices)
        protected = endpoints(checked(reg["protected_original_endpoints"]),indices)
        require(original == protected,"The protected endpoints must match the exact preserved archive")
        physical = {}
        for batch in job["native_plan"]["batches"][4:]:
            for slot,item in enumerate(batch["items"]):
                if item is not None:
                    physical[item["index"]] = (dict(ref=job["kernel_slug"],version=1,batch=batch["index"],slot=slot,seed=SEED),
                        dict(ref=batch["protected_ref"],version=1,batch=batch["protected_batch"],slot=slot,seed=SEED))
        for i,row in candidate.items():
            old = original[i]
            new_path, old_path = physical[i]
            require(all(row[k] == old[k] for k in ("source_id","label","noise_level","slot","native_seed","repeat"))
                    and row["physical_native_path"] == new_path
                    and row["paired_baseline_native_path"] == old["physical_native_path"] == old_path,
                    "Candidate/reference physical pairing differs")
        groups,human,no_image = human_matrices(context,feature_plan,fold,indices)
        matrices = {"candidate":fractions(native_counts(candidate),10,groups),
                    "protected_R0":fractions(native_counts(original),10,groups),"noise_only":no_image}
        margins = fold["human_human_margins"]
        scores = {arm:dict(**metrics(human,matrix,groups,margins),response_matrix=matrix)
                  for arm,matrix in matrices.items()}
        new = scores["candidate"]
        guards = {key:new[key] <= scores["protected_R0"][key]+TOL for key in GUARDS}
        better = {arm:new["choice_loss"] < scores[arm]["choice_loss"]-TOL for arm in ("protected_R0","noise_only")}
        changed = sum(any(candidate[i][key] != original[i][key] for key in ("choice","tie","timeout")) for i in indices)
        result = dict(status="verified_native_pilot_choice_screen",choice_scored=True,
                      original_ownTRAIN_observations_scored=4000,paired_native_paths_per_arm=200,source_count=40,
                      groups=[list(g) for g in groups],margins=margins,human_response_matrix=human,scores=scores,
                      changed_choice_states=changed,protected_R0_nonworse=guards,better_choice_loss=better,
                      choice_qualified=all(guards.values()) and all(better.values()))
    output = safe_output(output)
    with state_lock(output):
        require(not output.exists(),"Preserve earlier choice scores")
        write_json(output,dict(schema="goal37_k4_constrained_choice_result_v1",bank=bind(bank_path),
            registration=bind(registration),source=bind(__file__),prior_costs=reg["prior_costs"],
            held_outcomes_scored=False,raw_human_rows_opened=False,new_observer_fits=0,
            human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-started,**result))
    return bind(output)


def main():
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    registration = sub.add_parser("register")
    registration.add_argument("--preparation",type=Path,required=True)
    registration.add_argument("--preparation-sha256",required=True)
    registration.add_argument("--output",type=Path,required=True)
    score = sub.add_parser("run")
    for key in ("bank","registration","output"):
        score.add_argument("--"+key,type=Path,required=True)
    score.add_argument("--bank-sha256",required=True)
    score.add_argument("--registration-sha256",required=True)
    args = cli.parse_args()
    result = (register(args.preparation,args.preparation_sha256,args.output) if args.action == "register"
              else run(args.bank,args.bank_sha256,args.registration,args.registration_sha256,args.output))
    print(json.dumps(result))


if __name__ == "__main__":
    main()

