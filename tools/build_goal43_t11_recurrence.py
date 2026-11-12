"""Prepare exact ownTRAIN t11 recurrence attribution offline from archived physical data."""

from argparse import ArgumentParser
import ast
import base64
from collections import Counter
from hashlib import sha256
import json
import lzma
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research import goal41_k3_t11_focal_r10_gpu as original
from tools import build_goal41_k3_t11_focal_r10 as retained
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import now, prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate as verify_bundle
from tools.verify_private_gpu_submission import pinned_runtime


ROOT, WORK = retained.ROOT, retained.WORK
OUT = WORK / "pooled_human_fit_20261112_v43"
PREFIX = "goal43-k3-t11-recurrence-"
NAME = "wang-g43-k3-t11-off"
ACCOUNT = "aahm18766"
STAGE = "goal43_K3_t11_recurrence_attribution"
BACKEND = "two_gpu_goal43_t11_recurrence_v1"
SCHEMA = "goal43_t11_recurrence_preparation_v1"
PLAN_SCHEMA = "goal43_t11_recurrence_plan_v1"
INPUT_SCHEMA = "goal43_t11_recurrence_inputs_v1"
MODULE = "behavioral/research/goal43_t11_recurrence_gpu.py"
CODE = (MODULE, "decision/goal43_recurrence.py", "behavioral/research/accumulated_readout.py", retained.MODULE)
SOURCE_FILE = "goal43_t11_recurrence_source.bin"
PROPOSAL = OUT / "t11_accumulated_system_attribution_proposal_01.json"
PROPOSAL_SHA = "98a873740babc922724ef3e90159a03f110dae8ca0a5e13d1f81022306b898af"
SCORING_LOCK = OUT / "t11_native_scoring_registration_01.json"
SCORING_LOCK_SHA = "689e29961da2f6d5534a0c1d22f1246ee7c7126d437982082d0f4c9616def179"
JOB_MIRROR = WORK / "pooled_human_fit_20261112_v40/k3_early_directional_conflict_t11_jobs_mirror_02.json"
JOB_SHA = "031eb563fc43a0fc9534ee7de8720ae2a98366e07786fd4d03648cecd68750da"
INVENTORY = retained.T11 / "artifact_inventory/wang-g33ax-3c-t11.json"
INVENTORY_SHA = "dbd1f85c36d4f93882327b3f473382ecc6f3b1c3a87b0a68688eb4331e419f32"
RATE_ARCHIVE = WORK / "pooled_human_fit_20261105_v32/frozen_input_audit_01/3class/TRAIN_input_arrays.npz"
RATE_SHA = "861af5bb32f89e0777af7691947ffdb490aa8b98c05936eb84418a418ac34740"
PROTOCOL = WORK / "pooled_human_fit_20261101/protocol_01.json"
PROTOCOL_SHA = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
SIGNATURE = "c7a195f91c4bb112ed11280be60c8cbda40eaffb62c1cc2a8e6d403e74f8477d"
BATCHES = range(3,32)
BATCH = 20
N = 420
ANCHORS = (3,4,5)
NOMINAL = ("background_control","rotating_control")
IMAGE_PHASE = "image_batch"
RASTER = ("raster_indices","raster_times_ms","raster_trial_ids","raster_pool_ids",
          "raster_i_indices","raster_i_times_ms","raster_i_trial_ids","raster_i_pool_ids")
ANCHOR_FIELDS = ("time_ms","pool_counts",*RASTER)
require = retained.require
checked = retained.checked


def fixed(path,digest):
    ref = bind(path)
    checked(ref,digest)
    return ref


def array_digest(x):
    return sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def canonical_raster(data, prefix):
    fields = tuple(data[f"{prefix}_{k}"] for k in ("indices","times_ms","trial_ids","pool_ids"))
    indices,times,trials,pools = fields
    limit = 1600 if prefix == "raster" else 400
    ticks = np.rint(times/.1).astype(np.int64)
    require(indices.dtype == trials.dtype == pools.dtype == np.int32 and times.dtype == np.float64
            and all(x.ndim == 1 and x.shape == indices.shape for x in fields)
            and np.all(trials == 0) and np.all((indices >= 0)&(indices < limit))
            and np.all((ticks >= 0)&(ticks < 30000)) and np.allclose(times,ticks*.1,atol=1e-8,rtol=0.),
            "Expected exact slot-zero archived raster geometry")
    if prefix == "raster":
        require(np.array_equal(pools,np.minimum(indices//240,3)),"Raster pool indexing differs")
        selected = pools < 3
        tally = np.bincount(pools[selected]*30000+ticks[selected],minlength=3*30000).reshape(3,30000)
        require(np.array_equal(tally,data["pool_counts"][0]),
                "Archived slot-zero raster does not reconstruct the selective counts")
    else:
        require(np.all(pools == -1),"Inhibitory raster must have no selective pool identity")
    order = np.lexsort((pools,trials,indices,ticks))
    return {name:array_digest(x[order]) for name,x in zip(("indices","ticks","trial_ids","pool_ids"),
                                                        (indices,ticks,trials,pools),strict=True)}


def verified_proposal():
    proposal = fixed(PROPOSAL,PROPOSAL_SHA)
    scope = read(checked(proposal))
    cpu = read(checked(scope["nominal_review"]))
    on = read(checked(scope["archived_CUDA_ON_accumulated_control"]))
    require(scope["schema"] == "goal43_t11_accumulated_system_attribution_proposal_v1"
            and scope["status"] == "bounded_mechanism_only_supported_for_preparation"
            and scope["comparison"]["paths_target"] == N and scope["comparison"]["repeat"] == 0
            and not scope["raw_human_upload"] and not scope["held_outcomes_opened"]
            and not scope["GPU_submitted"] and cpu["status"] == "verified_paired_nominal_controls"
            and cpu["common_native_policy_eligible"] == {"ON":True,"OFF":False}
            and all(cpu["separate_label_free_accumulated_policy"][mode]["preferred"]["eligible"]
                    and cpu["separate_label_free_accumulated_policy"][mode]["blank_unique"] <= 1 for mode in ("ON","OFF"))
            and on["same_original_CUDA_ON"] and on["preferred"]["eligible"] and on["background_unique"] <= 1
            and cpu["registration"] == on["registration"]
            and not cpu["held_outcomes_opened"] and not cpu["human_rows_opened"]
            and not on["held_outcomes_opened"] and not on["human_outcomes_opened"],
            "Prior nominal feasibility and original common-policy failure must remain explicit")
    scoring = fixed(SCORING_LOCK,SCORING_LOCK_SHA)
    downstream = read(checked(scoring))
    require(downstream["proposal"] == proposal and downstream["status"] == "locked_before_native_and_target_scoring"
            and not downstream["held_outcomes_allowed"] and not downstream["raw_human_rows_allowed"],
            "Keep the prospective local-only scoring registration separate from portable input")
    nominal = read(checked(cpu["registration"]))
    return dict(proposal=proposal,cpu_nominal=scope["nominal_review"],cuda_on_nominal=scope["archived_CUDA_ON_accumulated_control"],
                nominal_registration=cpu["registration"],local_only_scoring_lock=scoring),nominal


def owned_input_rows(rates_ref,protocol_ref):
    task = read(checked(protocol_ref))["tasks"]["3class"]
    fold = task["folds"]["source"][0]
    require(fold["train_signature"] == SIGNATURE and fold["train_rows"] == 8400 and len(fold["train_ids"]) == 84
            and not set(fold["train_ids"]) & set(fold["validation_ids"]),
            "Original source_0 ownTRAIN changed")
    with np.load(checked(rates_ref),allow_pickle=False) as data:
        rows = {int(i):dict(source_id=str(s),label=int(c),noise_level=float(n),hz=hz)
                for i,s,c,n,hz in zip(data["index"],data["source_ids"],data["labels"],
                                     data["noise"],data["physical_additional_rates_Hz"],strict=True)}
    require(len(rows) == N and set(r["source_id"] for r in rows.values()) == set(fold["train_ids"])
            and Counter((r["label"],r["noise_level"]) for r in rows.values())
            == Counter({(c,n):28 for c in range(3) for n in (.68,.74,.80,.86,.92)})
            and all(r["hz"].shape == (30,3) and r["hz"].dtype == np.float64
                    and np.isfinite(r["hz"]).all() and (r["hz"] >= 0.).all() for r in rows.values()),
            "Original 420 exact physical Hz schedules required")
    return rows


def native_archive():
    references,nominal = verified_proposal()
    mirror = fixed(JOB_MIRROR,JOB_SHA)
    inv_ref = fixed(INVENTORY,INVENTORY_SHA)
    inventory = read(checked(inv_ref))
    parent, = (j for j in read(checked(mirror))["jobs"] if j["job"] == "wang-g33ax-3c-t11")
    parent_report = retained.archive_artifact(inventory,"human_outputs/report.json")
    report = read(parent_report)
    require(inventory["ref"] == parent["kernel_slug"] and inventory["version_number"] == 1
            and inventory["backup_complete"] and inventory["session_status"] == "COMPLETE"
            and parent["native_plan"]["neural_seed"] == original.OLD_SEED
            and parent["decision_readout"] == original.POLICY
            and report["config"] == original.config(original.OLD_SEED).to_dict()
            and report["gpu_validation"]["passed"] and report["status"] == "complete"
            and report["gpu_preflight"]["versions"] == {"brian2":"2.10.1","Brian2CUDA":"1.0b1"}
            and "V12.8.93" in report["gpu_preflight"]["nvcc"], "Historical t11 exact CUDA provenance differs")
    protected_rate = fixed(RATE_ARCHIVE,RATE_SHA)
    protocol = fixed(PROTOCOL,PROTOCOL_SHA)
    owned = owned_input_rows(protected_rate,protocol)
    settings = parent["native_plan"]["batches"][5]["setting"]
    require(settings["mapping_sha256"] == original.MAPPING and settings["evidence_case"] == "source_0"
            and settings["gain"] == 16. and settings["contrast"] == .25 and settings["window_ms"] == 1000.
            and settings["circuit"] == nominal["original_circuit"], "Original exact t11 circuit/settings differ")
    plan_rows, expected, local_rows, receipts = [], {}, [], []
    programs = np.zeros((len(BATCHES),BATCH,30,3),dtype=np.float64)
    for pos,batch in enumerate(BATCHES):
        stem = f"human_outputs/batches/batch_{batch:04d}/"
        meta_path = retained.archive_artifact(inventory,stem+"batch.json")
        raw_path = retained.archive_artifact(inventory,stem+"activity.npz")
        meta = read(meta_path)
        require(meta["index"] == batch and meta["native_seed"] == original.OLD_SEED
                and meta["input_window_ms"] == [50,1050.] and meta["setting"] == settings
                and meta["decision_readout_policy"] == original.POLICY and meta["valid_slots"] == list(range(BATCH))
                and meta["items"] == parent["native_plan"]["batches"][batch]["items"],
                "Original batch identity, clock, or setting changed")
        phase = NOMINAL[pos] if pos < 2 else IMAGE_PHASE
        local_ref = dict(batch=batch,metadata=bind(meta_path),activity=bind(raw_path))
        with np.load(raw_path,allow_pickle=False) as data:
            hz = data["input_evidence"]*float(data["gain_hz"])
            require(data["input_evidence"].dtype == hz.dtype == np.float64
                    and hz.shape == (BATCH,30,3) and np.isfinite(hz).all() and (hz >= 0.).all()
                    and hz.max() <= 10000. and float(data["gain_hz"]) == original.GAIN
                    and data["pool_counts"].shape == (BATCH,3,30000)
                    and np.allclose(data["time_ms"],np.arange(30000)*.1,atol=1e-8,rtol=0.),
                    "Original physical schedule, rate domain or spike counts differ")
            counts = data["pool_counts"]
            require(counts.dtype == np.uint32 and np.all(counts <= 240),"Protected archived pool count domain changed")
            if batch == 5:
                require(local_ref["activity"]["sha256"] == retained.ANCHOR_SHA,"Original full batch5 parity anchor differs")
            if batch in ANCHORS:
                expected.update({f"{k}_{batch}":data[k] for k in ANCHOR_FIELDS})
                programs[pos] = hz
                local_ref["full_ON_anchor"] = {k:array_digest(data[k]) for k in ANCHOR_FIELDS}
                local_ref["canonical_ON_raster"] = {name:canonical_raster(data,name) for name in ("raster","raster_i")}
            if pos < 2:
                control = nominal["controls"][phase]
                require(meta["phase"] == phase and control["items"] == meta["items"]
                        and local_ref["activity"] == control["files"]["activity.npz"]
                        and local_ref["metadata"] == control["files"]["batch.json"],
                        "Original nominal batch proof differs")
                items = meta["items"]
            else:
                require(meta["phase"] == "six_intrinsic_full_noisy_native_objective_R1",
                        "Only original t11 noisy image phases may enter science")
                items = [None]*BATCH
                for slot, item in enumerate(meta["items"]):
                    i = item["index"]
                    if i not in owned:
                        continue
                    row = owned[i]
                    require(item["repeat"] == 0 and item["expected_slot"] == slot and item["split"] == "test_noisy"
                            and all(item[k] == row[k] for k in ("source_id","label","noise_level"))
                            and np.array_equal(hz[slot],row["hz"]),
                            "Original ownTRAIN image, physical slot, or delivered Hz changed")
                    items[slot] = dict(index=i,repeat=0,expected_slot=slot,split="test_noisy")
                    programs[pos,slot] = hz[slot]
                    local_rows.append(dict(index=i,source_id=row["source_id"],label=row["label"],
                                           noise_level=row["noise_level"],old_batch=batch,slot=slot,
                                           native_seed=original.OLD_SEED,ON_pool_counts_sha256=array_digest(counts[slot]),
                                           delivered_Hz_sha256=array_digest(hz[slot])))
                require(any(item is not None for item in items),"A canonical original image batch was left empty")
            plan_rows.append(dict(original_batch=batch,phase=phase,items=items))
            receipts.append(local_ref)
    require(len(local_rows) == N and {r["index"] for r in local_rows} == set(owned)
            and len({(r["old_batch"],r["slot"]) for r in local_rows}) == N,
            "Complete exact ownTRAIN R0 paths and original slots required")
    plan = dict(schema=PLAN_SCHEMA,setting=settings,batches=plan_rows)
    plan["plan_sha256"] = fingerprint(plan)
    verify_portable_inputs(plan,programs,expected)
    references.update(original_jobs=mirror,original_inventory=inv_ref,original_report=bind(parent_report),
                      protocol=protocol,frozen_owned_rates=protected_rate,original_batches=receipts)
    return parent,plan,programs,expected,local_rows,references


def verify_portable_inputs(plan,programs,expected):
    require(programs.shape == (len(BATCHES),BATCH,30,3) and programs.dtype == np.float64
            and np.isfinite(programs).all() and (programs >= 0.).all() and programs.max() <= 10000.
            and plan["schema"] == PLAN_SCHEMA
            and fingerprint({k:v for k,v in plan.items() if k!="plan_sha256"}) == plan["plan_sha256"]
            and [r["original_batch"] for r in plan["batches"]] == list(BATCHES)
            and set(expected) == {f"{k}_{batch}" for batch in ANCHORS for k in ANCHOR_FIELDS},
            "Portable plan, schedule geometry or anchor members changed")
    ids = set()
    count = 0
    for pos,row in enumerate(plan["batches"]):
        if pos < 2:
            require(row["phase"] == NOMINAL[pos] and len(row["items"]) == BATCH,"Nominal control scope changed")
            continue
        require(row["phase"] == IMAGE_PHASE and len(row["items"]) == BATCH,"Unexpected image phase")
        for slot,item in enumerate(row["items"]):
            if item is None:
                require(row["original_batch"] == 5 or not programs[pos,slot].any(),
                        "Unowned non-anchor sensory program escaped into private bundle")
                continue
            require(set(item) == {"index","repeat","expected_slot","split"} and item["repeat"] == 0
                    and item["split"] == "test_noisy" and item["expected_slot"] == slot
                    and type(item["index"]) is int and 0 <= item["index"] < 540 and item["index"] not in ids,
                    "Unexpected portable identity, alias, or unowned data field")
            ids.add(item["index"])
            count += 1
    require(count == len(ids) == N, "Expected 420 unique portable ownTRAIN rows")


def pack_bundle(path,parent,additions):
    with ZipFile(parent) as prior, ZipFile(path,"x",ZIP_DEFLATED,compresslevel=5) as output:
        source = json.loads(prior.read("source_manifest.json"))
        require(len(prior.namelist()) == len(source["files"])+1
                and set(prior.namelist()) == set(source["files"])|{"source_manifest.json"}
                and all(source[k] is False for k in retained.FLAGS)
                and source["files"][retained.PARENT_WORKER] == retained.PARENT_WORKER_SHA,
                "Original source closure changed")
        members = {}
        for name,digest in sorted(source["files"].items()):
            relative = PurePosixPath(name)
            require(not relative.is_absolute() and ".." not in relative.parts and "\\" not in name,
                    "Unsafe parent capsule member")
            if not ((relative.suffix==".py" and relative.parts[0] in {"behavioral","bridge","decision","tools"})
                    or relative.parts[:2] == ("validation_evidence","protected_kinetics")):
                continue
            data = prior.read(name)
            require(sha256(data).hexdigest() == digest,"Changed original source member "+name)
            output.writestr(name,data)
            members[name] = digest
        for name,value in sorted(additions.items()):
            data = value.read_bytes()
            digest = sha256(data).hexdigest()
            if name in members:
                require(members[name] == digest,"Original graph or utility replacement forbidden: "+name)
                continue
            output.writestr(name,data)
            members[name] = digest
        text = json.dumps(dict(schema="goal43_t11_recurrence_source_v1",files=members,
                  original_bundle_sha256=retained.ARCHIVE_SHA,**{k:False for k in retained.FLAGS}),sort_keys=True).encode()
        output.writestr("source_manifest.json",text)
    with ZipFile(path) as saved:
        require(saved.testzip() is None,"Exact source CRC verification failed")
    return bind(path),sha256(text).hexdigest()


def build_notebook(parent,meta,job):
    notebook = read(Path(parent["directory"])/meta["code_file"])
    cell, = (c for c in notebook["cells"] if c["cell_type"] == "code")
    code = "".join(cell["source"])
    old, new = "import behavioral.research.goal38_k3_image_oracle_gpu as worker", \
               "import behavioral.research.goal43_t11_recurrence_gpu as worker"
    call = "worker.run_stage(JOB,'/kaggle/input',output,time.monotonic()+43200,code/'validation_evidence/protected_kinetics')"
    call_new = "worker.run_stage(JOB,code/'t11_attribution',output,time.monotonic()+JOB['wall_seconds'],code/'validation_evidence/protected_kinetics')"
    end_check = "if result['status']!='complete':"
    allowed_end = "if result['status'] not in ('complete','nominal_gate_failed'):"
    require(code.count(old) == code.count(call) == code.count(end_check) == 1 and "pinned_cuda_environment.json" in code,
            "Original pinned notebook bootstrap changed")
    assignment, = (node for node in ast.parse(code).body if isinstance(node,ast.Assign) and
                   len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=="JOB")
    token = base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(",",":")).encode())).decode()
    lines = code.splitlines(keepends=True)
    source = ("".join(lines[:assignment.lineno-1])+f"JOB=json.loads(lzma.decompress(base64.b64decode({token!r})))\n"
              +"".join(lines[assignment.end_lineno:])).replace(old,new).replace(call,call_new).replace(end_check,allowed_end)
    ast.parse(source)
    cell["source"] = source
    notebook["cells"] = [dict(cell_type="markdown",metadata={},source="# Exact t11 ownTRAIN ON/OFF attribution"),cell]
    return notebook


COLD = """
import json,sys
from pathlib import Path
import numpy as np
root, spec = (Path(v).resolve() for v in sys.argv[1:])
sys.path.insert(0,str(root))
from behavioral.research import goal43_t11_recurrence_gpu as worker
from behavioral.research import accumulated_readout
from decision import goal43_recurrence, synaptic_precision_graph
assert all(Path(x.__file__).resolve().is_relative_to(root)
           for x in (worker,accumulated_readout,goal43_recurrence,synaptic_precision_graph))
job=json.loads(spec.read_text(encoding="utf-8"))
worker.Frozen(job,root/"t11_attribution")
print("GOAL43_T11_RECURRENCE_COLD_OK")
"""


def prepare(run_id):
    require(re.fullmatch(PREFIX+r"\d{8}t\d{6}z",run_id),"A fresh exact attribution run ID is required")
    require(disk_usage(WORK).free >= 900*2**20,"Reserve space for all published files and cold source verification")
    for name in CODE:
        require((ROOT/name).is_file(),"Portable worker source is not ready: "+name)
    old,plan,rates,anchors,owned,refs = native_archive()
    source_parent = checked(dict(path=old["bundle_path"],sha256=old["bundle_sha256"]),retained.ARCHIVE_SHA)
    bootstrap,meta,prep_ref,server_ref = retained.protected_bootstrap()
    root,dist = WORK/"kaggle_parallel_vision"/run_id, ROOT/"dist/kaggle_parallel_vision"/run_id
    with state_lock(root.with_suffix(".lock")):
        require(not root.exists() and not dist.exists(),"Never overwrite a native preparation")
        root.mkdir()
        dist.mkdir()
        capsule = root/"t11_attribution"
        capsule.mkdir()
        write_json(capsule/"plan.json",plan)
        np.savez_compressed(capsule/"programs.npz",physical_hz=rates)
        np.savez_compressed(capsule/"expected_counts.npz",**anchors)
        members = {name:sha(capsule/name) for name in ("plan.json","programs.npz","expected_counts.npz")}
        manifest = capsule/"manifest.json"
        write_json(manifest,dict(schema=INPUT_SCHEMA,files=members))
        source,source_manifest = pack_bundle(root/"source.zip",source_parent,{
            **{name:ROOT/name for name in CODE},
            **{f"t11_attribution/{name}":capsule/name for name in ("manifest.json",*members)},
        })
        directory = dist/NAME
        directory.mkdir()
        slug = "g43-t11-recurrence-src-"+source["sha256"][:12]
        ref = f"{ACCOUNT}/{NAME}-{run_id.removeprefix(PREFIX)}"
        job = dict(job=NAME,account=ACCOUNT,profile=ACCOUNT,directory=str(directory),run_id=run_id,round_id=old["round_id"],
                   stage=STAGE,tasks=["3class"],n_choices=3,profiles=old["profiles"],kernel_slug=ref,
                   family="Exact t11 ownTRAIN accumulated-system recurrence attribution",operation="exact_t11_recurrence_attribution",
                   native_execution=BACKEND,native_seed=original.OLD_SEED,native_plan=plan,
                   stimulus_envelope_ms=1050.,gain_hz=original.GAIN,new_native_image_paths=N,
                   expected_version_number=1,requested_machine_shape="NvidiaTeslaT4",gpu_required=True,
                   required_GPU_workers=2,required_docker_image=bootstrap["required_docker_image"],
                   required_nvcc_version=bootstrap["required_nvcc_version"],wall_seconds=14400,save_reserve_seconds=300,
                   expected_checkpoint_sha256={"3class":original.CHECKPOINT},decision_readout=original.POLICY,
                   synaptic_CPU_reference=old["synaptic_CPU_reference"],t11_attribution_manifest_sha256=sha(manifest),
                   recurrent_fitting=False,human_data_uploaded=False,raw_human_records_included=False,human_fitting=False,
                   snn_training=False,fixed_vision_and_connector=True,changed_parameters=["recurrent_transmission_switch"],
                   no_automatic_next_stage=True,bundle_path=source["path"],bundle_sha256=source["sha256"],
                   bundle_input=dict(ref=f"{ACCOUNT}/{slug}",version=1,is_private=True,file_name=SOURCE_FILE,sha256=source["sha256"]),
                   expected_input_versions={slug:dict(owner=ACCOUNT,version=1)})
        notebook_path = directory/"native_images.ipynb"
        write_json(notebook_path,build_notebook(bootstrap,meta,job))
        job["notebook_sha256"] = sha(notebook_path)
        metadata_path = directory/"kernel-metadata.json"
        write_json(metadata_path,dict(meta,id=ref,title=ref.split("/")[-1],code_file=notebook_path.name,
                                      dataset_sources=[job["bundle_input"]["ref"]]))
        job_path = directory/"job-spec.json"
        write_json(job_path,job)
        verify_notebook_job(notebook_path,job)
        submitted_metadata,_,fingerprint_ = prepare_job(job)
        require(submitted_metadata == read(metadata_path) and pinned_runtime(job)["required_nvcc_version"]=="12.8.93",
                "Offline metadata differs from pinned exact private T4 request")
        verify_bundle(job)
        jobs_path,deployment = dist/"jobs_manifest.json",root/"deployment.json"
        write_json(jobs_path,dict(schema="parallel_vision_jobs_v1",run_id=run_id,stage=STAGE,round_id=old["round_id"],
                                 jobs=[job],raw_human_upload=False))
        write_json(deployment,dict(schema="parallel_vision_deployment_v1",run_id=run_id,jobs_manifest=str(jobs_path),
                                   jobs={NAME:dict(job=NAME,ref=ref,account=ACCOUNT,profile=ACCOUNT,
                                                   status="PREPARED_NOT_SUBMITTED",version_number=None)}))
        with TemporaryDirectory(dir=WORK,prefix="g43-t11-cold-") as temporary:
            extracted = Path(temporary)/"source"
            with ZipFile(source["path"]) as archive:
                archive.extractall(extracted)
            cold = subprocess.run([str(WORK/"vision_runtime/Scripts/python.exe"),"-I","-B","-X","utf8","-c",COLD,
                    str(extracted),str(job_path)],cwd=temporary,text=True,capture_output=True,encoding="utf-8",timeout=120)
        cold_log = root/"cold_source_preflight.log"
        cold_log.write_text(cold.stdout+cold.stderr,encoding="utf-8")
        require(cold.returncode == 0 and "GOAL43_T11_RECURRENCE_COLD_OK" in cold.stdout,
                "Immutable isolated attribution worker preflight failed")
        registration = root/"attribution_registration.json"
        write_json(registration,dict(schema="goal43_t11_recurrence_source_scope_v1",status="locked_before_any_new_native_paths",
            run_id=run_id,builder=bind(__file__),worker_source=bind(ROOT/MODULE),protected_original=refs,
            original_t11_circuit=plan["setting"]["circuit"],original_clock_ms=[50.,1050.,3000.],
            ownTRAIN_signature=SIGNATURE,ownTRAIN_paths=owned,planned_image_paths=N,image_batches=27,original_anchor_batches=list(ANCHORS),
            source_0_held_choice_rows_included=False,unowned_slots_zero_except_physical_ON_anchor_5=True,
            no_original_held_slots_to_score_or_run_in_OFF=True,raw_human_uploaded=False,targets_opened=False,
            held_outcomes_allowed=False,recorded_at=now()))
        cold_path = root/"cold_source_preflight.json"
        write_json(cold_path,dict(schema="goal43_t11_recurrence_cold_v1",status="verified_offline_before_submission",
            jobs_manifest=bind(jobs_path),registration=bind(registration),notebook=bind(notebook_path),
            metadata=bind(metadata_path),source_fingerprint=fingerprint_,code_log=bind(cold_log),fixture_rows=N,fixture=bind(manifest),
            packed_source=source,source_manifest_sha256=source_manifest,exact_original_schedules=True,
            expected_counts=bind(capsule/"expected_counts.npz"),programs=bind(capsule/"programs.npz"),plan=bind(capsule/"plan.json"),
            exact_GPU_verified=False,source_target_rows_included=False))
        result = root/"preparation.json"
        write_json(result,dict(schema=SCHEMA,status="prepared_offline_not_submitted",run_id=run_id,builder=bind(__file__),
            source_bundle=source,source_manifest_sha256=source_manifest,worker_source=bind(ROOT/MODULE),
            jobs_manifest=bind(jobs_path),deployment=str(deployment),initial_deployment=bind(deployment),
            registration=bind(registration),cold_source_preflight=bind(cold_path),pinned_parent_preparation=prep_ref,
            pinned_parent_server=server_ref,new_native_image_paths=N,new_remote_submissions=0,
            raw_human_data_uploaded=False,expected_ref=ref,expected_version=1,recorded_at=now()))
    return bind(result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    print(json.dumps(prepare(parser.parse_args().run_id),indent=2))
