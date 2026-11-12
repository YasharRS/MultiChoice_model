"""Prepare two private exact-slot confirmations of the qualified K4 t6 gate."""

from argparse import ArgumentParser
import ast
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from behavioral.pilot.common import fingerprint
from bridge.class_shared_coupling_capsule import CASE, ClassSharedEvidenceCapsule
from decision.config import WangConfig
from decision.synaptic_precision import SynapticCircuit
from tools import audit_goal44_k4_deadline as archived
from tools import audit_goal44_k4_t6_group_protected_gate as gate
from tools import build_goal38_k4_dominant_evidence as template
from tools import build_goal38_paired_recurrence as transport
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import now, prepare_job, state_lock, write_json
from tools.upload_private_wang_bundles import validate


ROOT, WORK = archived.ROOT, archived.WORK
TASK, SEED = "4class", archived.SEED
PREFIX = "goal44-k4-t6-paired-"
STAGE = "research_goal44_k4_t6_gate_paired_repeats"
PHASE = "goal44_K4_t6_gated_sensory_ON_images"
BACKEND = "two_gpu_goal44_K4_t6_paired_ON_v1"
SCHEMA = "goal44_K4_t6_frozen_inputs_v1"
ADAPTER = "behavioral/research/goal44_k4_t6_frozen_bank.py"
WORKER = "behavioral/research/goal44_k4_t6_paired_gpu.py"
PASS_SHA = "1288a6fa39762fedc78999dd930541f0369a1f19dbea6b7cfc149d2d66b4c90f"
CAPSULE_SHA = "8729861dc2f5be3cd03b16b8a0b10fbe81988b2b08a96a4dfa7008c2c16c5d48"
MAPPING = "607d10aa98df862c33b88baacd5dfcbcb8f73d284019b28a4a572eb5ee77c3df"
T6_SOURCE = WORK / "kaggle_parallel_vision/goal33-coupling-native-20261105t060000z/source_portable/wang-g33c-4c-t6"
ACCOUNTS = {1:"ibrainbytes",2:"barekati77"}
GAIN = 283.06957658674565
EXPECTED = 78
FLAGS = ("contains_human_data","human_outcomes_included","human_response_targets_included","contains_vision_weights")
require, read, ref, bound = archived.require, archived.read, archived.reference, archived.bound


def inputs():
    score_ref = ref(gate.OUT)
    require(score_ref["sha256"]==PASS_SHA, "Exact guarded R1 qualification required")
    score = read(bound(score_ref))
    require(score["qualified_for_new_native_confirmation"] and not score["outer_held_outcomes_read"]
            and score["new_native_paths"]==0 and score["selected_final_ownTRAIN_cutoff"]["changed_responses"]==1,
            "No native confirmation without the sealed qualified procedure")
    gate_registration = read(bound(score["registration"]))
    capacity = read(bound(gate_registration["capacity_registration"]))
    initial = read(bound(capacity["prior_registration"]))
    physical = initial["inputs"]
    protocol = read(bound(physical["protocol"]))
    fold = protocol["tasks"][TASK]["folds"]["source"][0]
    require(fold["train_signature"]==archived.TRAIN_SIGNATURE, "Exact original source scope required")
    evidence,gain,samples,idx,ticks = gate.capacity.old.sensory.frozen_inputs(
        read(bound(initial["inspection"])),protocol)
    manifest = ref(T6_SOURCE/"class_shared_evidence/manifest.json")
    require(manifest["sha256"]==CAPSULE_SHA,"Exact archived t6 manifest required")
    capsule = ClassSharedEvidenceCapsule(T6_SOURCE/"class_shared_evidence",manifest["sha256"],TASK,
                                         gate.capacity.old.sensory.CHECKPOINT_SHA256)
    weights = ref(T6_SOURCE/"class_shared_evidence/operator_weights.npz")
    require(weights["sha256"]==capsule.manifest["weights"]["sha256"] and
            capsule.manifest["mapping_sha256"]==MAPPING and
            capsule.gain_hz(CASE,8.)==gain==GAIN and ticks[:2].tolist()==[500,833],
            "t6 physical input or clock differs")
    np.testing.assert_array_equal(capsule.parent_evidence[idx],evidence[idx])
    first = np.sort(evidence[idx,0],axis=1)
    total = first.sum(axis=1)
    ambiguity = np.divide(first[:,-1]-first[:,-2],total,out=np.full(len(idx),np.inf),where=total>0.)
    cutoff = score["selected_final_ownTRAIN_cutoff"]["cutoff"]
    selected = set(np.array(idx)[ambiguity<=cutoff].tolist())
    require(len(selected)==EXPECTED and len(idx)==560, "Wrong frozen first-bin threshold support")
    t6 = archived.load_endpoints(physical["endpoints"]["t6"],set(fold["train_ids"]))
    inv = read(bound(physical["inventories"]["t6"]))
    require(inv["backup_complete"] and inv["version_number"]==1 and inv["session_status"]=="COMPLETE",
            "Exact t6 terminal archive required")
    inv["files_by_name"] = {e["name"]:e for e in inv["files"]}
    batches = {}
    for i in sorted(selected):
        row = t6[i]
        b = row["batch"]
        if b not in batches:
            data, data_ref = archived.artifact(inv,b,"activity.npz")
            meta, meta_ref = archived.artifact(inv,b,"batch.json")
            with np.load(data,allow_pickle=False) as f:
                require(float(f["gain_hz"])==GAIN,"Archived t6 gain differs")
                batch_evidence = f["input_evidence"]
            batches[b] = (read(meta),batch_evidence,data,data_ref,meta_ref)
        meta,e,_,_,_ = batches[b]
        require(meta["items"][row["slot"]]["index"]==i and row["physical_native_path"]["ref"]==inv["ref"]
                and meta["model_sha256"]==MAPPING, "Archived t6 row binding differs")
        np.testing.assert_array_equal(e[row["slot"]],capsule.arrays[CASE]["test_noisy"][i])
    anchor_b = min(batches)
    anchor = batches[anchor_b]
    archived_fields = dict(anchor[0]["circuit_parameters"])
    require(archived_fields==SynapticCircuit().to_dict() and
            all(archived_fields[k]==transport.ON[k] for k in archived_fields.keys()&transport.ON.keys())
            and transport.ON["recurrent_E_switch"]==transport.ON["recurrent_I_switch"]==1.,
            "No candidate circuit change is permitted; require unchanged archived defaults and ON anchor replay")
    baseline = {}
    with bound(physical["protected"],archived.ENDPOINTS_SHA256).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            i,r = row["index"],row["repeat"]
            if i not in selected or r not in (0,1,2):
                continue
            path = row["physical_native_path"]
            archived.case_locked_readout.require_row_policy(row,archived.PRIMARY)
            require((i,r) not in baseline and path["version"]==1 and path["seed"]==row["native_seed"]==SEED
                    and path["slot"]==row["slot"]==row["expected_slot"] and path["batch"]==row["batch"]
                    and all(row[k]==samples[i][k]==t6[i][k] for k in ("source_id","label","noise_level"))
                    and (r!=0 or row["slot"]==t6[i]["slot"]),"Original W0 physical path alignment changed")
            baseline[i,r] = row
    require(len(baseline)==EXPECTED*3 and
            all(len({baseline[i,r]["slot"] for r in (0,1,2)})==3 for i in selected),
            "Three distinct archived W0 streams are required per selected image")
    return (score_ref, score["registration"], physical, manifest, weights, selected,
            capsule.arrays[CASE]["test_noisy"], baseline, anchor_b, anchor, inv["ref"], len(batches))


def pack(selected,evidence,baseline,anchor,folder):
    setting = dict(anchor[0]["setting"],circuit=transport.ON)
    replay = dict(index=0,phase="baseline_anchor",setting=setting,
                  items=[transport.safe_item(item,s) if item is not None else None
                         for s,item in enumerate(anchor[0]["items"])])
    plans,bindings,shards = {},[],{}
    for r in ACCOUNTS:
        buckets = defaultdict(list)
        for i in sorted(selected):
            row = baseline[i,r]
            buckets[row["slot"]].append(row)
        batches,values = [replay],[anchor[1]]
        for offset in range(max(map(len,buckets.values()))):
            items = [None]*20
            values.append(np.zeros((20,30,4)))
            for s in range(20):
                if offset>=len(buckets[s]):
                    continue
                row = buckets[s][offset]
                i = row["index"]
                items[s] = transport.safe_item(row,s)
                values[-1][s] = evidence[i]
                bindings.append(dict(index=i,repeat=r,baseline=row["physical_native_path"],
                                     candidate=dict(seed=SEED,slot=s,batch=len(batches),repeat=r)))
            batches.append(dict(index=len(batches),phase=PHASE,setting=setting,items=items))
        require(len(batches)==9,"Expected eight densely packed exact-slot image batches")
        plan = dict(schema="human_pilot_native_plan_v1",stage=STAGE,task=TASK,repeat=r,seed=1729,
                    neural_seed=SEED,batch_size=20,native_execution=BACKEND,human_outcomes_included=False,
                    raw_human_records_included=False,batches=batches,
                    coverage=dict(image_indices=sorted(selected),native_data_paths=EXPECTED))
        plan["plan_sha256"] = fingerprint(plan)
        plans[r] = plan
        path = folder/f"repeat_{r}.npz"
        np.savez_compressed(path,input_evidence=np.stack(values))
        shards[str(r)] = dict(file=path.name,sha256=ref(path)["sha256"],plan_sha256=plan["plan_sha256"])
    require(len({(v["index"],v["repeat"]) for v in bindings})==2*EXPECTED,"Duplicate or missing new path")
    write_json(folder/"manifest.json",dict(schema=SCHEMA,task=TASK,
        checkpoint_sha256=gate.capacity.old.sensory.CHECKPOINT_SHA256,mapping_sha256=MAPPING,gain_hz=GAIN,shards=shards))
    return plans,bindings


def pack_source(parent,out,folder,anchor_path):
    with ZipFile(parent) as original, ZipFile(out,"x",ZIP_DEFLATED,compresslevel=5) as new:
        source = json.loads(original.read("source_manifest.json"))
        require(set(original.namelist())==set(source["files"])|{"source_manifest.json"} and
                all(source[name] is False for name in FLAGS),"Invalid original private source")
        adapter = template.replace(original.read(template.ADAPTER_OLD).decode(),(
            ('"goal38_paired_recurrence_R3"',repr(STAGE)),
            ('"goal38_paired_recurrence_OFF_images"',repr(PHASE)),
            ('"two_gpu_paired_recurrence_OFF_goal38_v1"',repr(BACKEND)),
            ('"goal38_paired_recurrence_inputs_v1"',repr(SCHEMA)),
            ('setting["evidence_case"] == "causal-kernel"',f'setting["evidence_case"] == {CASE!r}'),
            ("full_off = RecurrenceCircuit(recurrent_E_switch=0.0, recurrent_I_switch=0.0).to_dict()","full_off = full_on"),
        ))
        worker = template.replace(original.read(template.WORKER_OLD).decode(),(
            ("from behavioral.research.paired_recurrence_bank import (",
             "from behavioral.research.goal44_k4_t6_frozen_bank import ("),
        ))
        files = {}
        def add(name,data):
            require(name not in files,"Duplicate private source member")
            files[name] = sha256(data).hexdigest()
            new.writestr(name,data)
        for name,digest in sorted(source["files"].items()):
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts and "\\" not in name,"Unsafe original member")
            if path.parts[0] in ("paired_inputs","input_anchor"):
                continue
            raw = original.read(name)
            require(sha256(raw).hexdigest()==digest,"Changed original source member")
            add(name,raw)
        add(ADAPTER,adapter)
        add(WORKER,worker)
        add("input_anchor/activity.npz",anchor_path.read_bytes())
        for path in sorted(folder.iterdir()):
            add("paired_inputs/"+path.name,path.read_bytes())
        new.writestr("source_manifest.json",json.dumps(dict(schema="goal44_K4_t6_paired_private_source_v1",
            files=files,retained_parent_sha256=ref(parent)["sha256"],**{name:False for name in FLAGS}),sort_keys=True))
    with ZipFile(out) as check:
        require(check.testzip() is None,"New bundle CRC failure")
    adapter_module = {"__name__":"goal44_K4_t6_cold_adapter"}
    exec(compile(adapter,ADAPTER,"exec"),adapter_module)
    return ref(out),adapter_module,sha256(worker).hexdigest()


def prepare(run_id):
    require(re.fullmatch(PREFIX+r"\d{8}t\d{6}z",run_id) and disk_usage(WORK).free>950*2**20,
            "Use a fresh UTC run and preserve disk reserve")
    score,registration,physical,manifest,weights,selected,evidence,baseline,ab,anchor,old_ref,archive_count = inputs()
    previous = read(template.PARENT_RUN/"preparation.json")
    old_manifest = read(bound(previous["jobs_manifest"]))
    old = next(j for j in old_manifest["jobs"] if j["tasks"]==[TASK])
    parent_source = bound(previous["tasks"][TASK]["source"],template.PARENT_SOURCE_SHA)
    parent,parent_proof = transport.pinned_parent(TASK)
    out = WORK/"kaggle_parallel_vision"/run_id
    dist = ROOT/"dist/kaggle_parallel_vision"/run_id
    with state_lock(out.with_suffix(".lock")):
        require(not out.exists() and not dist.exists(),"Never overwrite a preparation")
        folder = out/"paired_inputs"
        folder.mkdir(parents=True)
        dist.mkdir(parents=True)
        plans,pairs = pack(selected,evidence,baseline,anchor,folder)
        pair_path = out/"local_pairs.json"
        write_json(pair_path,dict(task=TASK,context="source_0",scope="ownTRAIN",pairs=pairs))
        bundle,adapter,worker_digest = pack_source(parent_source,out/"source.zip",folder,anchor[2])
        jobs,checks = [],[]
        cfg = WangConfig(4,batch_size=20,seed=SEED,stim_on_ms=50,stim_off_ms=1050)
        for repeat,account in ACCOUNTS.items():
            name = f"wang-g44-k4-t6-r{repeat}"
            directory = dist/name
            directory.mkdir()
            slug = "g44-k4-t6-src-"+bundle["sha256"][:12]
            job = {k:v for k,v in old.items() if k!="notebook_sha256"}
            job.update(job=name,directory=str(directory),account=account,profile=account,run_id=run_id,
                stage=STAGE,kernel_slug=f"{account}/{name}-{run_id.removeprefix(PREFIX)}",
                family="Goal44 fixed gated t6 sensory transfer",operation="paired_gated_t6_repeat",
                native_execution=BACKEND,native_plan=plans[repeat],new_native_image_paths=EXPECTED,
                baseline_anchor=dict(relative_path="input_anchor/activity.npz",sha256=anchor[3]["sha256"],
                                     ref=old_ref,version=1,batch=ab),
                evidence_capsule=dict(relative_directory="paired_inputs",manifest_sha256=ref(folder/"manifest.json")["sha256"]),
                changed_parameters=["precomputed_frozen_t6_connector"],bundle_path=bundle["path"],bundle_sha256=bundle["sha256"],
                bundle_input=dict(ref=f"{account}/{slug}",version=1,is_private=True,
                                  file_name="goal44_K4_t6_paired.bin",sha256=bundle["sha256"]),
                expected_input_versions={slug:dict(owner=account,version=1)})
            frozen = adapter["FrozenBatches"](folder,job)
            for batch in plans[repeat]["batches"]:
                _,_,valid,physical_circuit,schedule,_ = frozen.batch_input(batch,cfg)
                require(physical_circuit.to_dict()==transport.ON and schedule.shape==(30000,20,4) and
                        not schedule[:500].any() and not schedule[10500:].any() and bool(valid),
                        "Cold packed schedule failed")
            doc,metadata = transport.pinned_notebook(parent,job)
            cell = doc["cells"][1]
            old_import = "import behavioral.research.paired_recurrence_gpu as worker"
            require(cell["source"].count(old_import)==1,"Notebook boot import changed")
            cell["source"] = cell["source"].replace(old_import,"import behavioral.research.goal44_k4_t6_paired_gpu as worker")
            ast.parse(cell["source"])
            doc["cells"][0]["source"] = "# K4 locked first-bin t6 connector paired repeat confirmation"
            notebook = directory/"native_images.ipynb"
            write_json(notebook,doc)
            job["notebook_sha256"] = ref(notebook)["sha256"]
            metadata.update(id=job["kernel_slug"],title=job["kernel_slug"].split("/")[-1],
                            code_file=notebook.name,dataset_sources=[job["bundle_input"]["ref"]])
            write_json(directory/"kernel-metadata.json",metadata)
            write_json(directory/"job-spec.json",job)
            verify_notebook_job(notebook,job)
            prepare_job(job)
            validate(job)
            jobs.append(job)
            checks.append(dict(job=name,repeat=repeat,paired_paths=EXPECTED,plan_sha256=plans[repeat]["plan_sha256"]))
        job_path,state = dist/"jobs_manifest.json",out/"deployment.json"
        write_json(job_path,dict(schema="parallel_vision_jobs_v1",run_id=run_id,stage=STAGE,round_id=old["round_id"],
                                 jobs=jobs,raw_human_upload=False))
        write_json(state,dict(schema="parallel_vision_deployment_v1",run_id=run_id,jobs_manifest=str(job_path),
                              jobs={j["job"]:dict(job=j["job"],ref=j["kernel_slug"],account=j["account"],
                                                   profile=j["profile"],status="PREPARED_NOT_SUBMITTED") for j in jobs}))
        cold = out/"cold_source_preflight.json"
        write_json(cold,dict(status="verified_offline_before_submission",jobs_manifest=ref(job_path),source=bundle,
            jobs=checks,source_worker_sha256=worker_digest,expected_new_native_paths=2*EXPECTED,
            paired_ownTRAIN_paths=2*EXPECTED,new_native_image_paths=2*EXPECTED,
            t6_archive_batch_proofs=archive_count,source_target_rows_included=False,
            exact_original_schedules=True,physical_config=cfg.to_dict(),pinned_parent_environment=ref(parent_proof),
            old_t6_anchor=anchor[3],exact_t6_candidate_replay_required=True))
        path = out/"preparation.json"
        write_json(path,dict(schema="goal44_K4_t6_paired_repeat_preparation_v1",status="prepared_offline_not_submitted",
            run_id=run_id,jobs_manifest=ref(job_path),state=str(state),cold_source_preflight=ref(cold),source=bundle,
            registration=registration,cpu_screen=score,local_pair_map=ref(pair_path),original_protocol=physical["protocol"],
            t6_manifest=manifest,t6_operator=weights,builder=ref(Path(__file__)),new_native_image_paths=2*EXPECTED,
            planned_new_paths=2*EXPECTED,held_outcomes_read=False,final_R10=False,recorded_at=now()))
    return ref(path)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-id",required=True)
    args = cli.parse_args()
    print(prepare(args.run_id))

