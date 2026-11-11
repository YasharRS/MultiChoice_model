"""Independently recount K4 protected-paired pilot choices using integer counts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
import json
import math
from pathlib import Path
import time

import numpy as np

from tools.kaggle_parallel_vision import state_lock, write_json


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RESULT = "24b1bcf9118b9455ce9da4edec906d1cf6cd6f7cfb4606679a5efd41cbcdeb8d"
EXPECTED_BANK = "fee1d6fd1f793abd3cb4c04e39928c72fe8f141f7ef2c19067f29f5f6ad32639"
EXPECTED_LOCK = "04336caa609a03243502e7e0a043af876a13dd97d17ba59096acefc8c05f7ef9"
NOISE = (.68,.74,.8,.86,.92)
CELLS = [(noise,label) for noise in NOISE for label in range(4)]
GUARDS = ("choice_jsd","accuracy_mae","max_response_bias","tie_fraction","timeout_fraction")
TOL = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def binding(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        return dict(path=str(path),sha256=file_digest(stream,"sha256").hexdigest())


def read(path):
    return json.loads(Path(path).read_bytes())


def bound(record):
    path = Path(record["path"])
    require(binding(path) == record,"Hash-bound dependency changed: "+path.name)
    return path


def rows(path, expected):
    found = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            i = row["index"]
            if i not in expected or row["repeat"] != 0:
                continue
            require(i not in found and row["task"] == "4class" and row["split"] == "test_noisy",
                    "Duplicate or foreign endpoint")
            found[i] = row
    require(set(found) == expected,"Endpoint coverage differs")
    return found


def response(row):
    c,t,o = row["choice"],row["tie"],row["timeout"]
    require(type(c) is int and type(t) is bool and type(o) is bool,"Invalid response representation")
    if 0 <= c < 4 and not t and not o:
        return c
    require(c == -1 and t != o,"Invalid decision/omission")
    return 4 if t else 5


def score(human,model,margin):
    div,errors = [],[]
    for cell in CELLS:
        h,m = human[cell],model[cell]
        div.append(math.fsum(x*.5*math.log2(2.*x/(a+b))
                             for a,b in zip(h,m,strict=True) for x in (a,b) if x > 0.))
        errors.append(abs(h[cell[1]]-m[cell[1]]))
    jsd,acc = math.fsum(div)/20,math.fsum(errors)/20
    bias = max(abs(math.fsum(model[c][k]-human[c][k] for c in CELLS))/20 for k in range(4))
    return dict(choice_jsd=jsd,accuracy_mae=acc,max_response_bias=bias,
                tie_fraction=math.fsum(model[c][4] for c in CELLS)/20,
                timeout_fraction=math.fsum(model[c][5] for c in CELLS)/20,
                choice_loss=.5*(jsd/margin["choice_jsd"]+acc/margin["accuracy"]))


def count_training(target,samples,own,pilot):
    with np.load(target,allow_pickle=False) as archive:
        full = archive["full"].tolist()
    require(len(full) == len(samples) == 720,"Wrong original training table")
    a,b = {c:[0]*6 for c in CELLS},{c:[0]*6 for c in CELLS}
    for i,proportions in enumerate(full):
        cell = samples[i]["noise_level"],samples[i]["label"]
        observed = [round(11200*p) for p in proportions]
        require(len(observed) == 4 and all(x >= 0 for x in observed)
                and all(abs(11200*p-count) <= 1e-10 for p,count in zip(proportions,observed,strict=True))
                and sum(observed) == (20 if i in own else 0),"Non-integer or out-of-scope human responses")
        if i not in own:
            continue
        for k,count in enumerate(observed):
            a[cell][k] += count
            if i in pilot:
                b[cell][k] += count
    require(all(sum(a[c]) == 560 and sum(b[c]) == 200 for c in CELLS),"Unbalanced original observations")
    return a,b


def matrix(by_index):
    counts = {c:Counter() for c in CELLS}
    for row in by_index.values():
        counts[(row["noise_level"],row["label"])][response(row)] += 1
    require(all(sum(x.values()) == 10 for x in counts.values()),"Unbalanced native endpoints")
    return {c:[counts[c][k]/10 for k in range(6)] for c in CELLS}




def verify(result_path,output):
    started = time.process_time()
    result_ref = binding(result_path)
    require(result_ref["sha256"] == EXPECTED_RESULT,"Exact original score required")
    result = read(result_path)
    bank = read(bound(result["bank"]))
    reg = read(bound(result["registration"]))
    require(result["bank"]["sha256"] == EXPECTED_BANK and result["registration"]["sha256"] == EXPECTED_LOCK
            and result["status"] == "verified_native_pilot_choice_screen" and not result["held_outcomes_scored"]
            and result["new_observer_fits"] == 0 and bank["native_data_paths"] == bank["paired_baseline_paths"] == 200
            and bank["status"] == "verified" and bank["qualified_context"] == "source_0"
            and reg["guard_endpoints"] == list(GUARDS) and not reg["held_outcomes_allowed"],
            "Original verified pilot and lock required")
    checked_sources = [binding(Path(__file__)),result["source"],bank["collector"]]
    for ref in checked_sources:
        path = bound(ref)
        compile(path.read_bytes(),str(path),"exec")
    prep = read(bound(bank["preparation"]))
    manifest = read(bound(prep["jobs_manifest"]))
    job, = manifest["jobs"]
    inputs = read(bound(read(bound(prep["input_review"]))["preparation"]))
    refit = read(bound(bank["refit"]))
    saved = read(bound(refit["registration"]))
    worker = read(bound(saved["worker_plan"]))
    protocol = read(bound(reg["protocol"]))
    fold = protocol["tasks"]["4class"]["folds"]["source"][0]
    samples = worker["features"]["samples"]
    train_sources = set(fold["train_ids"])
    own = {i for i,r in enumerate(samples) if r["source_id"] in train_sources}
    expected = set(reg["image_indices"])
    require(len(own) == 560 and expected <= own and len(expected) == 200
            and len({samples[i]["source_id"] for i in expected}) == 40,
            "Expected all 40 complete original source_0 TRAIN stimulus sets")
    target = bound(reg["ownTRAIN_targets"])
    require(target.name == "source_0_TRAIN.npz"
            and refit["contexts"][0]["training_targets"] == reg["ownTRAIN_targets"]
            and fold["train_signature"] == refit["contexts"][0]["train_signature"],
            "Original archived ownTRAIN aggregate required")
    full,pilot = count_training(target,samples,own,expected)
    human = {cell:[v/200 for v in pilot[cell]] for cell in CELLS}
    noise = {c:[sum(full[(c[0],i)][k] for i in range(4))/2240 for k in range(6)] for c in CELLS}
    new = rows(bound(bank["candidate_endpoint"]),expected)
    protected = rows(bound(bank["protected_endpoint"]),expected)
    require(protected == rows(bound(inputs["protected_endpoints"]),expected),"Protected archive differs")
    covered = set()
    for batch in job["native_plan"]["batches"][4:]:
        for slot,item in enumerate(batch["items"]):
            if item is None:
                continue
            i = item["index"]
            n,p = new[i],protected[i]
            a = (job["kernel_slug"],1,batch["index"],slot,2026110201)
            b = (batch["protected_ref"],1,batch["protected_batch"],slot,2026110201)
            fields = ("ref","version","batch","slot","seed")
            require(i not in covered and tuple(n["physical_native_path"][k] for k in fields) == a
                    and tuple(p["physical_native_path"][k] for k in fields) == b
                    and n["paired_baseline_native_path"] == p["physical_native_path"]
                    and all(n[k] == p[k] == item[k] == samples[i][k] for k in ("source_id","label","noise_level")),
                    "Original physical slot, image or paired native stream differs")
            covered.add(i)
    require(covered == expected,"Expected every exact physical pair")
    margins = fold["human_human_margins"]
    require(margins == result["margins"] == reg["human_human_margins"] and result["groups"] == [list(c) for c in CELLS]
            and result["human_response_matrix"] == [human[c] for c in CELLS],"Original score matrix or margins changed")
    matrices = {"candidate":matrix(new),"protected_R0":matrix(protected),"noise_only":noise}
    arithmetic = {arm:score(human,values,margins) for arm,values in matrices.items()}
    for arm,values in arithmetic.items():
        old = result["scores"][arm]
        require(old["response_matrix"] == [matrices[arm][c] for c in CELLS]
                and all(math.isclose(value,old[k],rel_tol=0.,abs_tol=TOL) for k,value in values.items()),
                "Independent score differs for "+arm)
    a = arithmetic["candidate"]
    guards = {k:a[k] <= arithmetic["protected_R0"][k]+TOL for k in GUARDS}
    better = {arm:a["choice_loss"] < arithmetic[arm]["choice_loss"]-TOL for arm in ("protected_R0","noise_only")}
    changed = [i for i in sorted(expected) if response(new[i]) != response(protected[i])]
    qualified = all(guards.values()) and all(better.values())
    require(guards == result["protected_R0_nonworse"] and better == result["better_choice_loss"]
            and qualified == result["choice_qualified"] and len(changed) == result["changed_choice_states"]
            and result["original_ownTRAIN_observations_scored"] == 4000,
            "Independent choice gate or original observation total differs")
    inventory = read(bound(bank["inventory"]))
    require(inventory["backup_complete"] and inventory["session_status"] == "COMPLETE"
            and len(inventory["files"]) == bank["published_files_rehashed"],"Published inventory differs")
    for ref in (bank["frozen_checkpoint"],bank["terminal_state"],bank["official_submission"],bank["controller"]):
        bound(ref)
    quota_path = result_path.parent/"account_quota_before_submission.json"
    quota = read(quota_path)
    saved_bytes = sum(row["downloaded_bytes"] for row in inventory["files"])
    output = output.resolve()
    require(output.parent == result_path.parent.resolve(),"Review must stay in this exact run folder")
    receipt = dict(schema="goal37_k4_constrained_choice_independent_v1",status="verified",
        result=result_ref,bank=result["bank"],registration=result["registration"],source_bindings=checked_sources,
        ownTRAIN_targets=reg["ownTRAIN_targets"],native_paths_per_arm=len(expected),pilot_human_observations=4000,
        control_human_observations=11200,changed_image_indices=changed,
        scores=arithmetic,protected_R0_nonworse=guards,better_choice_loss=better,choice_qualified=qualified,
        inventory=bank["inventory"],published_files=bank["published_files_rehashed"],published_downloaded_bytes=saved_bytes,
        frozen_checkpoint=bank["frozen_checkpoint"],official_submission=bank["official_submission"],
        native_worker_wall_seconds=bank["native_worker_wall_seconds"],collector_process_seconds=bank["actual_process_seconds"],
        scorer_process_seconds=result["actual_process_seconds"],prior_costs=result["prior_costs"],
        observed_prelaunch_quota=dict(evidence=binding(quota_path),remaining_hours=quota["remaining_hours"]),
        gpu_quota_charge_verified=False,held_human_outcomes_read=False,raw_human_rows_opened=False,
        new_fits=0,new_native_paths=0,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-started)
    with state_lock(output):
        require(not output.exists(),"Preserve the first independent result")
        write_json(output,receipt)
    return binding(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--result",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.result.resolve(),args.output)))


if __name__ == "__main__":
    main()

