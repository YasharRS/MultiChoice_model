"""Replay weaker archived K4 t5 a1 under the unchanged locked W0 first-bin gate."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from decision.extended import ExtendedCircuit
from decision.synaptic_precision import SynapticCircuit
from tools import audit_goal37_k4_omission_bound as archived
from tools import audit_goal44_k4_deadline as policy
from tools import audit_goal44_k4_t6_first_bin_capacity as capacity
from tools import audit_goal44_k4_t6_group_protected_gate as gate
from tools import score_goal44_k4_t6_paired_repeat as paired
from tools.audit_goal44_k4_deadline import bound, read, reference, require
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


PLAN = gate.PLAN.with_name("K4_t5_fixed_78_gate_registration_02.json")
OUT = gate.OUT.with_name("K4_t5_fixed_78_gate_01.json")
GATE_SHA = "1288a6fa39762fedc78999dd930541f0369a1f19dbea6b7cfc149d2d66b4c90f"
SEALED_T5_SHA = "bf1b396a19f2a4e64845e48125e67e54f46c5c0b67af895f1f38121113510d54"
MAPPING = "dcd5984b1f4b86c8f7614fb4fd9327025a512b61d472f55946bd0dd128bc5cba"
T5_PARAMETERS = dict(mix=.43350280334880487, gain=1.082558368053772, temporal_tilt=-.10152579393732754)
REPEATS = (1, 2)
SCHEMA = "goal44_K4_t5_a1_fixed_78_gate_ownTRAIN_v1"


def plan():
    gate_report = reference(gate.OUT)
    require(gate_report["sha256"] == GATE_SHA, "Exact locked cutoff report required")
    gate_result = read(bound(gate_report))
    gate_lock = read(bound(gate_result["registration"]))
    capacity_lock = gate_lock["capacity_registration"]
    capacity_inputs = read(bound(read(bound(capacity_lock))["prior_registration"]))
    seal = reference(archived.ROOT/"research/GOAL35_K4_REPEAT_AND_OMISSION_REVIEW_20261105.json")
    t5 = read(bound(seal))["paired_R3_review"]
    require(t5["sha256"] == SEALED_T5_SHA, "Use independently verified archival t5 R3 review")
    reviewed = read(bound(t5))
    bank = read(bound(reviewed["native_bank"]))
    parent = read(bound(reviewed["parent_measurement"]))
    protocol = capacity_inputs["inputs"]["protocol"]
    fold = read(bound(protocol))["tasks"]["4class"]["folds"]["source"][0]
    require(reviewed["status"] == bank["status"] == "verified"
            and reviewed["union"]["paired_case_streams"]
            and reviewed["union"]["actual_native_paths"] == 4320
            and reviewed["original_TRAIN_signature"] == fold["train_signature"] == policy.TRAIN_SIGNATURE
            and not reviewed["held_human_outcomes_read"]
            and parent["parameters"] == T5_PARAMETERS
            and parent["actual_output_head_sha256"] == MAPPING,
            "Exact weaker t5 a1 identity, paired native bank and ownTRAIN scope required")
    protected = capacity_inputs["inputs"]["protected"]
    r10 = read(bound(reviewed["reference_R10_bank"]))
    original, = [row for row in r10["jobs"] if row["task"] == "4class"]
    require(original["endpoint_sha256"] == protected["sha256"] == policy.ENDPOINTS_SHA256
            and original["endpoint_path"] == protected["path"]
            and original["readout_eligible"],
            "Archive has to use exactly protected W0")
    cutoff = gate_result["selected_final_ownTRAIN_cutoff"]["cutoff"]
    original_reg = read(policy.OLD_REPORTING)
    require(original_reg["tasks"]["4class"]["endpoints"] == protected, "Wrong protected inventory scope")
    return dict(schema=SCHEMA, status="locked_before_reading_gate_conditioned_t5_outcomes",
                source=reference(Path(__file__)), gate_report=gate_report, capacity_lock=capacity_lock,
                gate_cutoff=cutoff, gate_images=78, t5_seal=seal, t5_review=t5, t5_bank=reviewed["native_bank"],
                t5_parent=reviewed["parent_measurement"], t5_a1_endpoints=reviewed["union_endpoints"]["a1"],
                t5_inventories=[j["inventory"] for j in bank["jobs"]], protected=protected,
                w0_inventories=original_reg["tasks"]["4class"]["inventories"], protocol=protocol,
                primary=policy.PRIMARY, fallback=policy.FALLBACK, omission_deadline_ms=3000.,
                repeats=list(REPEATS), t5_parameters=T5_PARAMETERS,
                helpers=[reference(Path(m.__file__)) for m in (capacity, policy, paired, archived)],
                circuit_sources=[reference(Path(archived.ROOT)/"decision"/name)
                                 for name in ("extended.py","nmda_charge.py","synaptic_precision.py")],
                hypothesis="Compare the already simulated weaker t5 directional transfer with W0 using the exact "
                           "previously locked t6 first-bin gate. t5 gain and temporal tilt differ too, so this "
                           "does not estimate a pure mix effect or the effect of a new half-clamp.",
                method="No new fitted threshold, no a1.5 paths. All 560 ownTRAIN images per repeat. Route "
                       "only the same 78 eligible images to archived t5 a1, with exact paired seed/slot. "
                       "Reconstruct the fixed 20Hz primary and its 10Hz deadline fallback from all routed raw "
                       "t5 trajectories, and replay any W0 primary omissions identically. Existing original "
                       "pooled, each-repeat and pooled source-group choice guards remain unchanged.",
                no_held_outcomes=True, no_raw_human_outcomes=True, new_native_paths=0)


def inventories(refs):
    result = {}
    for item in refs:
        inv = read(bound(item))
        require(inv["backup_complete"] and inv["session_status"] == "COMPLETE" and inv["version_number"] == 1,
                "Complete preserved exact original native inventory required")
        inv["files_by_name"] = {r["name"]: r for r in inv["files"]}
        require(inv["ref"] not in result, "Duplicate archive identity")
        result[inv["ref"]] = inv
    return result


def replay(row, all_inventories, cache):
    path = row["physical_native_path"]
    key = path["ref"], path["batch"]
    if key not in cache:
        inv = all_inventories[path["ref"]]
        meta,_,_ = policy.load_batch(inv,path["batch"])
        raw_path,raw_ref = policy.artifact(inv,path["batch"],"activity.npz")
        primary,final = paired.replay(paired.arrays(raw_path))
        cache[key] = meta,primary,final,raw_ref
    meta,primary,final,raw_ref = cache[key]
    slot = path["slot"]
    item = meta["items"][slot]
    require(all(item[n] == row[n] for n in ("index","repeat","source_id","label","noise_level"))
            and meta["setting"] == row["setting"] and meta["native_seed"] == row["native_seed"]
            and primary[slot] == archived.outcome(row), "Raw replay differs from original exact native endpoint")
    return int(final[slot]),raw_ref


def run(digest):
    cpu,wall = process_time(),perf_counter()
    reg = reference(PLAN)
    lock = read(bound(reg))
    require(reg["sha256"] == digest and not OUT.exists()
            and {k:v for k,v in lock.items() if k != "recorded_at"} == plan(),
            "Use the exact preregistration and fresh output")
    ancestry = read(bound(lock["capacity_lock"]))
    cues,data = capacity.load_aligned(ancestry)
    first = cues["normalized_gap"]
    chosen = np.isfinite(first) & (first <= lock["gate_cutoff"])
    require(int(chosen.sum()) == 78, "Original locked gate support changed")
    fold = read(bound(lock["protocol"]))["tasks"]["4class"]["folds"]["source"][0]
    own = set(fold["train_ids"])
    original = paired.protected_rows(lock,own)
    previous = archived.endpoint_rows(lock["t5_a1_endpoints"],own)
    candidate = {k:v for k,v in previous.items() if k[1] in REPEATS}
    require(candidate.keys() == original.keys() and len(original) == 1120, "Incomplete original paired census")
    ids = sorted(i for i,r in original if r == REPEATS[0])
    for key,w0 in original.items():
        t5 = candidate[key]
        require(all(t5[k] == w0[k] for k in policy.PHYSICAL_FIELDS)
                and t5["setting"]["mapping_sha256"] == MAPPING
                and t5["setting"]["circuit"] == SynapticCircuit().to_dict()
                and w0["setting"]["circuit"] == ExtendedCircuit().to_dict(),
                "t5/W0 physical pairing or a1-only circuit changed")
    np.testing.assert_array_equal(data["labels"], [original[i,1]["label"] for i in ids])
    np.testing.assert_array_equal(data["noise"], [original[i,1]["noise_level"] for i in ids])
    np.testing.assert_array_equal(data["sources"], [original[i,1]["source_id"] for i in ids])
    raw_inventories = inventories(lock["w0_inventories"] + lock["t5_inventories"])
    cache,comparisons,changed_omissions = {},{},[]
    for r in REPEATS:
        control = np.array([archived.outcome(original[i,r]) for i in ids])
        output = control.copy()
        for j,i in enumerate(ids):
            if control[j] == policy.TIMEOUT:
                control[j],_ = replay(original[i,r],raw_inventories,cache)
                output[j] = control[j]
            if not chosen[j]:
                continue
            row = candidate[i,r]
            output[j],proof = replay(row,raw_inventories,cache)
            if row["timeout"] or control[j] == policy.TIMEOUT:
                changed_omissions.append(dict(image_index=i,repeat=r,reference=int(control[j]),
                    t5_primary=archived.outcome(row),t5_after_fallback=int(output[j]),t5_raw=proof))
        comparisons[r] = control,output
    all_rows = np.ones(len(ids),dtype=bool)

    def score(mask,control,output,reps=1):
        return capacity.old.check(mask,np.tile(data["labels"],reps),np.tile(data["noise"],reps),
                                  np.tile(data["target"],(reps,1)),control,output)

    repeats = {str(r):score(all_rows,*v) for r,v in comparisons.items()}
    by_repeat_group = {str(r):{str(g):score(data["groups"]==g,*v) for g in range(3)}
                       for r,v in comparisons.items()}
    control,output = (np.concatenate([comparisons[r][k] for r in REPEATS]) for k in range(2))
    pooled = score(np.tile(all_rows,2),control,output,2)
    pooled_groups = {str(g):score(np.tile(data["groups"]==g,2),control,output,2) for g in range(3)}
    qualified = (capacity.both_improve(pooled) and pooled["all_choice_guards"]
                 and all(v["all_choice_guards"] for v in (*repeats.values(),*pooled_groups.values())))
    result = dict(schema=SCHEMA+"_result",status="verified_archived_same_gate_weaker_transfer",
                  registration=reg,images=len(ids),same_gate_images=int(chosen.sum()),t5_a1_archived_paths=156,
                  compared_endpoints_per_arm=len(control),raw_batches_replayed=len(cache),
                  per_repeat=repeats,group_by_repeat=by_repeat_group,pooled=pooled,pooled_group=pooled_groups,
                  changed_per_repeat={str(r):int(np.sum(a!=b)) for r,(a,b) in comparisons.items()},
                  archived_omission_fallbacks=changed_omissions,matched_choice_guard_pass=bool(qualified),
                  held_outcomes_read=False,raw_human_outcomes_read=False,new_native_paths=0,
                  time_and_confidence_unscored=True,human_fit_accepted=False,goal_complete=False,
                  actual_process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now())
    save_new(OUT,result)
    return dict(report=reference(OUT),qualified=bool(qualified),per_repeat=repeats,pooled=pooled,
                changed=result["changed_per_repeat"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    sub.add_parser("register")
    sub.add_parser("audit").add_argument("--sha256",required=True)
    args = cli.parse_args()
    print(save_new(PLAN,dict(**plan(),recorded_at=now())) if args.action=="register" else run(args.sha256))

