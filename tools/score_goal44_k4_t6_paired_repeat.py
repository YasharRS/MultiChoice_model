"""Independently verify and score the frozen K4 t6 paired TRAIN repeats."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter, process_time
from zipfile import ZipFile

import numpy as np

from behavioral.research.dual_gpu import native_equal
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from tools import audit_goal44_k4_deadline as policy
from tools import audit_goal44_k4_t6_first_bin_switch as scoring
from tools import audit_goal44_k4_t6_source_stability as stable
from tools import build_goal44_k4_t6_paired_repeat as build
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_goal38_paired_recurrence import arrays
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.review_standalone_readback_v2 import verify_receipt
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


REGISTRATION = "paired_repeat_scoring_registration_01.json"
RESULT = "paired_repeat_ownTRAIN_score_01.json"
PREFIX = "human_outputs/"
REPEATS = (1, 2)
N = 560
require, read, ref, bound = policy.require, policy.read, policy.reference, policy.bound


def design(preparation, digest):
    link = ref(preparation)
    require(link["sha256"] == digest and preparation.name == "preparation.json" and
            preparation.parent.is_relative_to(build.WORK / "kaggle_parallel_vision"),
            "An exact local preparation is required")
    prep = read(bound(link))
    cold = read(bound(prep["cold_source_preflight"]))
    gate = read(bound(prep["cpu_screen"], build.PASS_SHA))
    original = read(policy.OLD_REPORTING)
    ancestors = read(bound(read(bound(gate["registration"]))["capacity_registration"]))
    initial = read(bound(ancestors["prior_registration"]))
    old = original["tasks"]["4class"]
    require(prep["new_native_image_paths"] == 156 and not prep["held_outcomes_read"] and
            cold["status"] == "verified_offline_before_submission" and
            cold["jobs_manifest"] == prep["jobs_manifest"] and not cold["source_target_rows_included"] and
            prep["original_protocol"] == original["protocol"] == initial["inputs"]["protocol"] and
            old["endpoints"] == initial["inputs"]["protected"],
            "Paired ownTRAIN scope or protected archive differs")
    for item in (prep["jobs_manifest"], prep["source"], prep["local_pair_map"],
                 initial["ownTRAIN_targets"], old["endpoints"], *old["inventories"]):
        bound(item)
    return dict(schema="goal44_K4_t6_paired_repeat_scoring_v1", preparation=link,
                source=ref(Path(__file__)), sources=[ref(Path(mod.__file__)) for mod in (build, policy, scoring, stable)],
                gate=prep["cpu_screen"], protocol=prep["original_protocol"], jobs=prep["jobs_manifest"],
                local_pairs=prep["local_pair_map"], protected=old["endpoints"], w0_inventories=old["inventories"],
                ownTRAIN_targets=initial["ownTRAIN_targets"], repeats=list(REPEATS),
                primary=policy.PRIMARY, fallback=policy.FALLBACK, omission_deadline_ms=3000.,
                method="Verify preserved exact-v1 worker trajectories and source bytes first. Apply the identical "
                       "20 Hz primary and deadline-only 10 Hz fallback to both arms. On an original W0 omission "
                       "replay its verified raw counts. For each repeat retain W0 for every image outside the "
                       "78-image gate. Score complete ownTRAIN per repeat and equally pooled. Protect all previously "
                       "correct easy choices, bias, ties, and omissions. Report separate source groups. "
                       "No time/confidence refit, no outer-held outcomes or final model acceptance.")


def register(preparation, digest):
    root = preparation.parent
    require(not (root / "terminal_deployment_01.json").exists(), "Register before preserved terminal output")
    return save_new(root / REGISTRATION, dict(**design(preparation, digest), recorded_at=now()))


def replay(raw):
    counts, clock = raw["pool_counts"], raw["time_ms"]
    require(counts.shape == (20, 4, 30000) and counts.dtype.kind in "iu" and
            np.all((counts >= 0) & (counts <= 240)) and clock.shape == (30000,) and
            np.allclose(clock, np.arange(30000)*.1, rtol=0., atol=1e-8), "Invalid native count archive")
    verify_rasters(raw, counts, 4)
    a,b = policy.policies((counts, clock))
    primary = np.where(a["timeout"], policy.TIMEOUT, np.where(a["tie"], policy.TIE, a["choice"]))
    use = a["timeout"] & (b["choice"] >= 0)
    require(np.all((b["crossing_time_ms"][use] >= 1100.-1e-8) & (b["crossing_time_ms"][use] < 3000.)),
            "A fallback response used an invalid physical interval")
    return primary, np.where(use, b["choice"], primary)


def verify_parallel(inv, job, plan, source):
    proof = inv.json(PREFIX + "parallel_execution.json")
    launch = inv.json(PREFIX + "parallel_replay_approved.json")
    dispatch = dict(batches_by_gpu={str(g):list(range(g,len(plan["batches"]),2)) for g in (0,1)},
                    replay_batch_index=0, replay_owner=0, native_plan_sha256=plan["plan_sha256"])
    require(proof["status"] == "complete" and proof["dispatch"] == dispatch and
            proof["actual_extra_replay_paths_used_as_data"] == 0 and launch["status"] == "verified" and
            len(set(launch["physical_devices"])) == 2 and all(v["passed"] for v in launch["checks"].values()),
            "Exact concurrent native controls were not verified")
    name = job["baseline_anchor"]["relative_path"]
    code = "wang_code/" + source["sha256"][:16] + "/"
    anchor = inv.get(code + name)
    require(ref(anchor)["sha256"] == job["baseline_anchor"]["sha256"], "Historical t6 anchor changed")
    original = arrays(anchor)
    overlaps = []
    for g, worker in enumerate(proof["workers"]):
        worker_prefix = PREFIX + f"parallel_workers/gpu{g}/"
        gate = inv.json(PREFIX + worker["gate_path"] + "/report.json")
        check = arrays(inv.get(worker_prefix + "replay_parallel/activity.npz"))
        require(worker["status"] == "complete" and worker["gpu"] == g and
                worker["assigned_batches"] == dispatch["batches_by_gpu"][str(g)] and
                worker["physical_pci"] == launch["physical_devices"][g] and gate["passed"] is True and
                native_equal(original, check)["passed"] and
                np.array_equal(original["input_evidence"], check["input_evidence"]) and
                float(original["gain_hz"]) == float(check["gain_hz"]) == build.GAIN,
                "Independent t6 anchor, CPU/CUDA parity, or distinct physical device differs")
        overlaps.append(inv.json(worker_prefix + "replay_parallel.json"))
    require(len(overlaps) == 2 and max(v["native_start"] for v in overlaps) <
            min(v["native_end"] for v in overlaps), "No concurrent measured native overlap")


def new_paths(root, job, saved, submission, preparation):
    require(saved["status"] == "COMPLETE" and saved["version_number"] == submission["version"] == 1 and
            saved["ref"] == submission["ref"] == job["kernel_slug"] and submission["is_private"] is True and
            submission["enable_gpu"] is True and saved["source_fingerprint"] == submission["source_fingerprint"],
            "Exact complete private v1 deployment required")
    inv = WindowsArtifactInventory(root/"artifact_inventory"/(job["job"]+".json"), job, saved, root)
    require(inv.value["backup_complete"] and not inv.unavailable and inv.value["session_status"] == "COMPLETE",
            "Complete preserved terminal outputs required")
    runtime = verify_pinned_worker(job, submission, inv)
    plan = job["native_plan"]
    repeat = plan["repeat"]
    cfg = WangConfig(4,batch_size=20,seed=build.SEED,stim_on_ms=50,stim_off_ms=1050)
    report = inv.json(PREFIX + "report.json")
    require(report["status"] == "complete" and report["config"] == cfg.to_dict() and
            report["job"] == {k:v for k,v in job.items() if k != "notebook_sha256"} and
            report["result"]["trial_count"] == 78 and inv.json(PREFIX + "native_plan.json") == plan,
            "Native run report, path count or plan differs")
    source = preparation["source"]
    require(source["sha256"] == job["bundle_sha256"], "Scientific source identity changed")
    code = "wang_code/" + source["sha256"][:16] + "/"
    with ZipFile(bound(source)) as archive:
        manifest = json.loads(archive.read("source_manifest.json"))
        require(inv.json(code+"source_manifest.json") == manifest and
                all(manifest[k] is False for k in build.FLAGS), "Published private source inventory differs")
        input_manifest = json.loads(archive.read("paired_inputs/manifest.json"))
        shard = input_manifest["shards"][str(repeat)]
        published = inv.get(code+"paired_inputs/"+shard["file"])
        require(ref(published)["sha256"] == shard["sha256"] and
                shard["plan_sha256"] == plan["plan_sha256"], "Published source input shard differs")
        with np.load(published,allow_pickle=False) as data:
            require(data.files == ["input_evidence"], "Unexpected source payload")
            tensor = data["input_evidence"]
    require(tensor.shape == (len(plan["batches"]),20,30,4) and tensor.dtype == np.float64,
            "Invalid frozen source shard geometry")
    verify_parallel(inv,job,plan,source)
    paths = {}
    for batch in plan["batches"]:
        if batch["phase"] != build.PHASE:
            continue
        number = batch["index"]
        prefix = PREFIX + f"batches/batch_{number:04d}/"
        meta = inv.json(prefix+"batch.json")
        raw_path = inv.get(prefix+"activity.npz")
        raw = arrays(raw_path)
        slots = [s for s,v in enumerate(batch["items"]) if v is not None]
        require(all(meta[k] == v for k,v in batch.items()) and meta["native_seed"] == build.SEED and
                meta["valid_slots"] == slots and meta["input_window_ms"] == [50.,1050.] and
                meta["circuit_parameters"] == build.transport.ON and
                meta["paired_input_sha256"] == shard["sha256"] and
                ref(raw_path)["sha256"] == meta["artifacts"]["activity.npz"]["sha256"] and
                np.array_equal(raw["input_evidence"],tensor[number]) and float(raw["gain_hz"]) == build.GAIN,
                "Published input, runtime graph or physical path metadata differs")
        receipt = meta["runtime_argument_receipt"]
        receipt_name = PREFIX + receipt["relative_path"]
        require(ref(inv.get(receipt_name))["sha256"] == receipt["sha256"], "Runtime argument receipt changed")
        verify_receipt(inv, receipt_name, [build.transport.ON]*20,
                       construct_schedule(tensor[number],build.GAIN,offset_ms=1050.))
        primary,final = replay(raw)
        for slot in slots:
            item = batch["items"][slot]
            key = item["index"], item["repeat"]
            require(key not in paths and item["repeat"] == repeat and item["expected_slot"] == slot,
                    "Duplicated or unpaired candidate output")
            paths[key] = dict(primary=int(primary[slot]), choice=int(final[slot]), physical=dict(
                ref=job["kernel_slug"],version=1,batch=number,slot=slot,seed=build.SEED),activity=ref(raw_path))
    require(len(paths) == 78, "All selected exact native paths required")
    return paths, dict(inventory=ref(inv.path), runtime=runtime, new_paths=len(paths),
                       ref=job["kernel_slug"], repeat=repeat, version=1)


def protected_rows(lock, train):
    wanted = {}
    with bound(lock["protected"],policy.ENDPOINTS_SHA256).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            if row["source_id"] not in train or row["repeat"] not in REPEATS:
                continue
            k = row["index"],row["repeat"]
            path = row["physical_native_path"]
            policy.case_locked_readout.require_row_policy(row,policy.PRIMARY)
            require(k not in wanted and path["version"] == 1 and
                    row["native_seed"] == path["seed"] == build.SEED and
                    row["slot"] == row["expected_slot"] == path["slot"] and row["batch"] == path["batch"],
                    "Original W0 physical path differs")
            wanted[k] = row
    require(len(wanted) == N*2 and {v["source_id"] for v in wanted.values()} == train,
            "Original W0 paired coverage changed")
    return wanted


def score(preparation,digest):
    start,cpu = perf_counter(),process_time()
    root = preparation.parent
    lock_path = root / REGISTRATION
    lock = read(lock_path)
    require({k:v for k,v in lock.items() if k!="recorded_at"} == design(preparation,digest) and
            not (root/RESULT).exists(), "Use exact frozen scoring registration and fresh output")
    prep = read(preparation)
    state_path = root/"terminal_deployment_01.json"
    official_path = root/"server_submission_validation_01.json"
    terminal,official = read(state_path),read(official_path)
    jobs = read(bound(lock["jobs"]))["jobs"]
    require(terminal["run_id"] == prep["run_id"] and official["status"] == "verified" and
            official["jobs_manifest_sha256"] == lock["jobs"]["sha256"] and
            {j["native_plan"]["repeat"] for j in jobs} == set(REPEATS) and len(jobs) == 2,
            "Complete exact deployment and official notebook source proof required")
    by_ref = {v["ref"]:v for v in official["jobs"]}
    generated,reports = {},[]
    for job in jobs:
        paths,summary = new_paths(root,job,terminal["jobs"][job["job"]],by_ref[job["kernel_slug"]],prep)
        require(not paths.keys() & generated.keys(), "Duplicate exact native paths")
        generated.update(paths)
        reports.append(summary)
    pairs = read(bound(lock["local_pairs"]))["pairs"]
    expected = {(v["index"],v["repeat"]):v for v in pairs}
    require(len(pairs)==len(expected)==len(generated)==156 and expected.keys()==generated.keys(),
            "Exact registered candidate path coverage differs")
    fold = read(bound(lock["protocol"]))["tasks"]["4class"]["folds"]["source"][0]
    require(fold["train_signature"]==policy.TRAIN_SIGNATURE and fold["train_rows"]==11200 and
            not set(fold["train_ids"])&set(fold["validation_ids"]), "Wrong original ownTRAIN partition")
    original = protected_rows(lock,set(fold["train_ids"]))
    invs = {}
    for item in lock["w0_inventories"]:
        inv = read(bound(item))
        require(inv["backup_complete"] and inv["session_status"]=="COMPLETE" and inv["version_number"]==1,
                "Exact completed W0 archive required")
        inv["files_by_name"] = {r["name"]:r for r in inv["files"]}
        invs[inv["ref"]] = inv
    for key,item in expected.items():
        old = original[key]["physical_native_path"]
        actual = generated[key]["physical"]
        require(old == item["baseline"] and all(actual[k] == item["candidate"][k] for k in ("seed","slot","batch"))
                and item["candidate"]["repeat"] == key[1] and actual["slot"] == old["slot"],
                "Paired W0/t6 stream, repeat or physical slot differs")
    ids = sorted(i for i,r in original if r == REPEATS[0])
    require(len(ids) == N and all((i,r) in original for i in ids for r in REPEATS), "Wrong paired baseline census")
    with np.load(bound(lock["ownTRAIN_targets"]),allow_pickle=False) as payload:
        full = payload["full"]
    np.testing.assert_array_equal(np.flatnonzero(full.sum(1)),ids)
    human = np.pad(full[ids]*N,((0,0),(0,2)))
    np.testing.assert_allclose(human.sum(1),1.,rtol=0.,atol=1e-11)
    exemplar = [original[i,REPEATS[0]] for i in ids]
    labels,noise = [np.array([r[k] for r in exemplar]) for k in ("label","noise_level")]
    sources = [r["source_id"] for r in exemplar]
    assignments = stable.grouped.inner_assignment([dict(source_id=s,true_label_vision=int(c)) for s,c in
                                                    zip(sources,labels,strict=True)],"source",4)
    groups = np.array([assignments[s] for s in sources])
    samples = {}
    fallback_sources = {}
    for r in REPEATS:
        a,b = [],[]
        for i in ids:
            key = i,r
            row = original[key]
            exemplar_row = original[i,REPEATS[0]]
            require(all(row[k]==exemplar_row[k] for k in ("source_id","label","noise_level")),
                    "W0 repeat changed stimulus identity")
            choice = stable.response(row)
            if choice == policy.TIMEOUT:
                path = row["physical_native_path"]
                meta,data,files = policy.load_batch(invs[path["ref"]],path["batch"])
                s = path["slot"]
                p,q = policy.policies(data)
                require(meta["items"][s]["index"] == i and meta["items"][s]["repeat"] == r and
                        bool(p["timeout"][s]) and not bool(p["tie"][s]), "Protected omission replay differs")
                if q["choice"][s] >= 0:
                    require(1100.-1e-8 <= q["crossing_time_ms"][s] < 3000., "Invalid protected late dwell")
                    choice = int(q["choice"][s])
                fallback_sources[f"{i}:{r}"] = files
            a.append(choice)
            b.append(generated[key]["choice"] if key in generated else choice)
        samples[r] = np.array([a,b])
    all_rows = np.ones(N,dtype=bool)
    per_repeat = {str(r):scoring.check(all_rows,labels,noise,human,*samples[r]) for r in REPEATS}
    group_scores = {str(r):{str(g):scoring.check(groups==g,labels,noise,human,*samples[r])
                           for g in sorted(set(groups))} for r in REPEATS}
    merged = np.concatenate([samples[r] for r in REPEATS],axis=1)
    pooled = scoring.check(np.tile(all_rows,2),np.tile(labels,2),np.tile(noise,2),np.tile(human,(2,1)),*merged)
    pooled_group = {str(g):scoring.check(np.tile(groups==g,2),np.tile(labels,2),np.tile(noise,2),
                                       np.tile(human,(2,1)),*merged) for g in sorted(set(groups))}
    improve = all(pooled["candidate"][k] < pooled["reference"][k]-policy.TOLERANCE
                  for k in ("choice_jsd","accuracy_mae"))
    result = dict(schema="goal44_K4_t6_paired_repeat_result_v1",status="verified_paired_ownTRAIN_native",
                  registration=ref(lock_path),terminal_deployment=ref(state_path),official=ref(official_path),
                  jobs=reports,new_actual_paths=len(generated),reused_W0_paths=N*2,
                  original_human_observations=11200,held_outcomes_read=False,per_repeat=per_repeat,
                  group_by_repeat=group_scores,pooled=pooled,pooled_group=pooled_group,
                  protected_omission_replay_sources=fallback_sources,
                  changed_per_repeat={str(r):int(np.count_nonzero(samples[r][0]!=samples[r][1])) for r in REPEATS},
                  qualified_paired_choice_confirmation=bool(improve and pooled["all_choice_guards"] and
                    all(x["all_choice_guards"] for x in (*per_repeat.values(),*pooled_group.values()))),
                  time_and_confidence_unscored=True,human_fit_accepted=False,final_R10=False,goal_complete=False,
                  process_seconds=process_time()-cpu,wall_seconds=perf_counter()-start,recorded_at=now())
    save_new(root/RESULT,result)
    return dict(result=ref(root/RESULT),new_paths=len(generated),qualified=result["qualified_paired_choice_confirmation"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--action",choices=("register","score"),required=True)
    args = parser.parse_args()
    print((register if args.action=="register" else score)(args.preparation.resolve(strict=True),args.sha256))

