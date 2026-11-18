"""Synthetic RAM-only producer/cache/raw contracts; no actual final intake."""
from copy import deepcopy
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import pytest

from tools import final_native_r10_gpu as gpu
from tools import final_native_r10_hosted_entry as entry
from tools import final_native_r10_contract as native
from tools.filtered_wang_native import gain_spec
from test_advance_intrinsic_filtered_wang import Memory
from test_final_native_r10_wang import make_stage, frozen, endpoints


@pytest.fixture
def world(monkeypatch):
    def make(task="3class"):
        memory, auth = make_stage(monkeypatch, task)
        result, lock = frozen((memory, auth))
        request = memory.read(result["final_request"])["native_request"]
        monkeypatch.setattr(gpu, "read", lambda path:memory.load(path)[1])
        monkeypatch.setattr(gpu, "checked", memory.read)
        monkeypatch.setattr(gpu, "pin", lambda path:memory.load(path)[0])
        return SimpleNamespace(memory=memory, auth=auth, result=result, lock=lock, request=request)
    return make


def test_prepare_factory_is_dedicated_final_contract_with_sealed_physics_only():
    _, source = gpu.prepare_function()
    assert 'schema=native.BINDING_SCHEMA' in source
    assert 'final_lock=ctx["final_lock"]' in source and 'history=ctx["history"]' not in source
    assert 'schema="final_native_R10_local_preparation_v1"' in source
    assert 'final_request=ctx["next_request"]' in source
    assert 'prefix_count(cache) * batches' in source
    assert 'tools.final_native_r10_hosted_entry import run' in source
    assert 'support.worker_overlay' in source and 'support.staged_overlay' in source
    assert '*SEALED' in source and 'final_native_r10_wang.py' in gpu.SEALED and 'final_native_r10_contract.py' in gpu.SEALED


def test_sealed_dependencies_are_rechecked_at_execution_not_only_import(monkeypatch):
    gpu.verify_sources()
    original=gpu.sha
    monkeypatch.setattr(gpu,"sha",lambda path:"changed" if Path(path).name=="final_native_r10_contract.py" else original(path))
    with pytest.raises(ValueError,match="dependency changed"):gpu.verify_sources()


@pytest.mark.parametrize("task,arms", [("3class", 3), ("4class", 2)])
def test_final_roles_exact_ten_and_reference_dedup_are_preserved(world, task, arms):
    w = world(task)
    assert native.validate_trials(w.request, w.lock["trial_profiles"]) == list(range(10))
    assert len(w.request["trials"]) == arms and w.request["trials"][-1]["id"] == "finalist"
    if task == "4class":
        assert w.request["role_map"]["working_reference"] == "reference-original"


@pytest.mark.parametrize("repeats", [[0,0], [True], [-1], [10], [], [1,0]])
def test_repeat_cache_labels_fail_closed(repeats):
    with pytest.raises(ValueError):
        gpu.repeat_ids(repeats)


def test_forecast_counts_actual_repeat_prefixes_and_imported_bytes_once():
    member = dict(name="native/sessions/exact", bytes=120, sha256="a"*64)
    cache = dict(physical_prefixes={"original":dict(repeat_ids=[0,1,2]),"working":dict(repeat_ids=[0,1,2]),
                                 "finalist":dict(repeat_ids=[0,1,2,3,4])}, parents=[dict(files=[member]),dict(files=[member])])
    forecast = gpu.future_output_forecast("3class",3,list(range(10)),cache)
    assert forecast["cached_physical_repeat_prefixes"] == 11 and forecast["fresh_physical_repeat_prefixes"] == 19
    assert forecast["imported_cache_output_bytes"] == 120
    assert forecast["total_output_forecast_bytes"] == int(1.5*(19*13+90)*2**20)+120
    assert forecast["no_image_DATA_execution_remains_required"] is True
    cache["parents"][1]["files"] = [dict(member,sha256="wrong")]
    with pytest.raises(ValueError):
        gpu.future_output_forecast("3class",3,list(range(10)),cache)


@pytest.mark.parametrize("task,unique,basis", [("3class",10,"independent_master_seeds"),("4class",1,"conditional_rotated_slot_stream_bank")])
def test_actual_sampling_streams_are_verified_and_labelled(world, task, unique, basis):
    w = world(task)
    rows = endpoints(w.auth["target"],10,shared=task=="4class")
    result = gpu.verify_streams(rows,w.memory.read(w.lock["paired_plan"]),list(range(10)),len(w.auth["target"]["image_ids"]))
    assert result["unique_master_seed_count"] == unique and result["uncertainty_basis"] == basis
    assert all(row["gap_hz"] == 2. for row in rows)
    rows[1]["slot"] = 19 if rows[1]["slot"] != 19 else 18
    with pytest.raises(ValueError,match="physical slot"):
        gpu.verify_streams(rows,w.memory.read(w.lock["paired_plan"]),list(range(10)),len(w.auth["target"]["image_ids"]))


def test_relabelled_repeats_cannot_create_ten_distinct_streams(world):
    w = world("4class")
    rows = endpoints(w.auth["target"],10,shared=True)
    plan = w.memory.read(w.lock["paired_plan"])
    plan["repeats"][1] = deepcopy(plan["repeats"][0])
    for row in rows:
        if row["repeat"] == 1:
            row["slot"] = row["index"]%20
    with pytest.raises(ValueError,match="ten distinct"):
        gpu.verify_streams(rows,plan,list(range(10)),720)


@pytest.fixture
def raw_world(world, monkeypatch):
    w = world()
    memory, task = w.memory, "3class"
    plan = memory.read(w.lock["paired_plan"])
    geometry, protocol = w.lock["geometry"], w.lock["native_protocol"]
    rows = endpoints(w.auth["target"],10)
    profile = w.lock["trial_profiles"]["reference-working"]
    physical, spec = profile["physical_trial_identity"], profile["class_gain_spec"]
    verified = {}
    for repeat in range(10):
        prefix = f"wang_fit/native/trials/{physical}/repeat-{repeat:02d}/"
        for leaf in [*(f"batch-{i:04d}" for i in range(27)),"control-0","control-1"]:
            proof = prefix+leaf+"/verified.json"
            memory.put(proof,dict(activity="activity.npz",class_gain_spec=spec))
            verified[proof] = proof
            verified[prefix+leaf+"/activity.npz"] = prefix+leaf+"/activity.npz"
    arrays = dict(class_log_gains=np.asarray(spec["class_log_gains"]), class_multipliers=np.asarray(spec["multipliers"]))
    import behavioral.research.final_wang_native as raw
    monkeypatch.setattr(raw,"load_archive",lambda path:arrays)
    callbacks = SimpleNamespace(batch_identity=lambda *a,**k:"batch",trial_identity=lambda *a,**k:"trial")
    controls = [dict(eligible=True) for _ in range(10)]
    calls = []
    def verify_trial(*args):
        calls.append(args)
        return physical,{25.:protocol},{25.:dict(controls=controls,outputs=[],streams={})}
    audit = SimpleNamespace(gpu=callbacks,scan_identity=lambda *a,**k:"scan",
        archived_inputs=lambda *a:({},dict(geometry=geometry,native_protocol=protocol),plan,np.zeros((540,30,3)),1.),
        sized=SimpleNamespace(audit_seed_replay=lambda *a,**k:dict(required_seeds=k["required_seeds"])),
        verified_kinetic_sources=lambda overlay:{},verify_trial=verify_trial,verify_rows=lambda *a:deepcopy(rows))
    ctx = dict(task=task,raw_deployment=dict(preflight=dict(path="preflight"),plan=w.lock["paired_plan"]),
        baseline=dict(paired_plan=w.lock["paired_plan"]),base=dict(geometry=geometry,native_protocol=protocol))
    record = dict(intrinsic_parameters=profile["parameters"],class_gain_spec=spec,physical_trial_identity=physical)
    return SimpleNamespace(**vars(w),ctx=ctx,record=record,archive=SimpleNamespace(verified=verified),audit=audit,
        arrays=arrays,controls=controls,callbacks=callbacks,calls=calls,rows=rows)


def test_raw_verifier_calls_approved_all_ten_with_data_two_controls_and_retains_gap(raw_world):
    w = raw_world
    before = w.callbacks.batch_identity,w.callbacks.trial_identity,w.audit.scan_identity
    result = gpu.raw_trial(w.ctx,w.record,w.archive,{},list(range(10)),w.audit,gpu.adaptive.load_file("filtered_wang_native.py"))
    assert len(result["proofs"]) == 290 and len(result["rows"]) == 5400
    assert w.calls[0][3] == tuple(range(10)) and w.calls[0][4:6] == ("all",[25.])
    assert result["rows"][0]["gap_hz"] == 2.
    assert before == (w.callbacks.batch_identity,w.callbacks.trial_identity,w.audit.scan_identity)


@pytest.mark.parametrize("kind", ["missing_control","extra_proof","bad_control","class_vector","wrong_slot","missing_repeat"])
def test_raw_failures_cannot_become_verified_prefixes_and_restore_callbacks(raw_world, kind):
    w = raw_world
    before = w.callbacks.batch_identity,w.callbacks.trial_identity,w.audit.scan_identity
    if kind == "missing_control":
        key = next(k for k in w.archive.verified if "/repeat-09/control-1/verified.json" in k)
        del w.archive.verified[key]
    elif kind == "extra_proof":
        key = next(k for k in w.archive.verified if "/repeat-09/" in k)
        w.archive.verified[key.split("/batch-")[0]+"/extra/verified.json"] = "foreign"
    elif kind == "bad_control":
        w.controls[9]["eligible"] = False
    elif kind == "class_vector":
        w.arrays["class_log_gains"] = np.zeros(3)
    elif kind == "wrong_slot":
        w.rows[-1]["slot"] = 19 if w.rows[-1]["slot"] != 19 else 18
    else:
        w.rows.pop()
    with pytest.raises(ValueError):
        gpu.raw_trial(w.ctx,w.record,w.archive,{},list(range(10)),w.audit,gpu.adaptive.load_file("filtered_wang_native.py"))
    assert before == (w.callbacks.batch_identity,w.callbacks.trial_identity,w.audit.scan_identity)


def test_raw_equality_handles_numeric_and_string_metadata_without_nan_dtype_errors(monkeypatch):
    memory = Memory()
    monkeypatch.setattr(gpu,"read",lambda p:memory.load(p)[1])
    names={}
    for physical in ("new","old"):
        for leaf in ("batch-0000","control-0","control-1"):
            prefix=f"wang_fit/native/trials/{physical}/repeat-00/{leaf}/"
            names[prefix+"verified.json"]=prefix+"verified.json"
            memory.put(prefix+"verified.json",dict(activity="raw"))
            names[prefix+"raw"]=prefix+"raw"
    import behavioral.research.final_wang_native as raw
    arrays=dict(activity=np.array([1.,np.nan]),tag=np.array(["actual"]))
    monkeypatch.setattr(raw,"load_archive",lambda path:arrays)
    gpu.equal_raw(SimpleNamespace(verified=names),SimpleNamespace(verified=names),"new","old",[0],1)


class RAMPath:
    files = {}
    def __init__(self, value):
        self.path = value.path if isinstance(value,RAMPath) else PurePosixPath(str(value))
    def __truediv__(self, value):return RAMPath(self.path/str(value))
    def __str__(self):return str(self.path)
    def exists(self):return str(self) in self.files
    is_file = exists
    def mkdir(self, **kwargs):pass
    def relative_to(self, other):return self.path.relative_to(RAMPath(other).path)
    def resolve(self):return self
    def with_name(self,name):return RAMPath(self.path.with_name(name))
    @property
    def parent(self):return RAMPath(self.path.parent)


@pytest.mark.parametrize("task,arms", [("3class",3),("4class",2)])
def test_hosted_producer_executes_exact_roles_all10_and_fresh_gates_without_schema_coercion(world, monkeypatch, task, arms):
    w = world(task)
    request, lock = w.request,w.lock
    plan=w.memory.read(lock["paired_plan"])
    digest=lambda v:hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
    binding=dict(schema=native.BINDING_SCHEMA,task=task,version_number=1,ref="fixture/final",native_request_sha256=digest(request),
        cache_manifest_sha256=None,cached_data_batches=0,total_data_batches=arms*10*(540 if task=="3class" else 720)//20,
        role_map=lock["role_map"],trial_profiles=native.portable_profiles(lock["trial_profiles"]),
        **{k:request[k] for k in native.FIELDS},**native.flags())
    files={"/code/base_job.json":dict(tasks=[task]),"/code/accuracy_dt_native_request.json":request,
        "/code/adaptive_execution_binding.json":binding,"/code/paired_plan.json":plan}
    RAMPath.files=files
    monkeypatch.setattr(entry,"Path",RAMPath)
    monkeypatch.setattr(entry,"read",lambda path:deepcopy(files[str(path)]))
    monkeypatch.setattr(entry,"write",lambda path,value:files.__setitem__(str(path),deepcopy(value)))
    monkeypatch.setattr(entry,"sha",lambda path:request["paired_plan_sha256"] if str(path).endswith("paired_plan.json") else digest(files[str(path)]) if str(path) in files else "a"*64)
    monkeypatch.setattr(entry,"native_geometry",lambda *a:lock["geometry"])
    monkeypatch.setattr(entry,"protocol_for_job",lambda *a:lock["native_protocol"])
    monkeypatch.setattr(entry,"emit_progress",lambda *a:None)
    seen, gates = [],[]
    class Runner:
        def __init__(self,*a):self.plan=plan;self.work=RAMPath("/out/native/sessions/"+"a"*32)
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def _pair(self,seed):gates.append(seed)
        def run_stage(self,parameters,repeats,phase,thresholds):
            seen.append((deepcopy(parameters),list(repeats),deepcopy(self.class_gain_spec),phase,thresholds))
            return dict(readouts={"25.0":dict(native_controls_eligible=True)})
    monkeypatch.setattr(entry,"StagedNativeRunner",Runner)
    stage=entry.run("/code","/out",deadline=float("inf"),package_sha256="a"*64)
    assert len(seen)==arms and all(row[1]==list(range(10)) and row[3:]==("all",[25.]) for row in seen)
    assert gates==[r["seed"] for r in plan["repeats"]] and len(set(gates))==(10 if task=="3class" else 1)
    assert stage["schema"]=="filtered_wang_final_R10_native_stage_v1" and stage["accepted"] is False
    assert stage["behavioral_no_image_control_complete"] is False
    assert stage["identity"]["geometry_sha256"]==request["geometry_sha256"]
    assert stage["identity"]["no_image_protocol_sha256"]==request["no_image_protocol_sha256"]
    assert [row[2] for row in seen]==[t["class_gain_spec"] for t in request["trials"]]


@pytest.mark.parametrize("value", [dict(native_start=-1,native_end=0),dict(native_start=1,native_end=0),dict(native_start=True,native_end=2),dict(native_start=0,native_end=float("nan"))])
def test_unknown_or_invalid_cost_is_not_authoritative_measured_work(value):
    with pytest.raises(ValueError):gpu.device_seconds(value)


@pytest.mark.parametrize("shared", [False,True])
@pytest.mark.parametrize("failure", [None,"missing_seed","mislabeled_approval","cached_approval","changed_entry"])
def test_fresh_technical_gate_receipt_is_physical_seed_bound_and_never_imported(world,monkeypatch,shared,failure):
    w=world("4class" if shared else "3class");m=w.memory
    request=w.request;request_sha=gpu.native.digest(request)
    plan=m.read(w.lock["paired_plan"])
    planpin=m.put("fresh_plan",plan)
    binding=dict(schema=native.BINDING_SCHEMA,ref="owner/final",version_number=1,native_request_sha256=request_sha,
        cache_manifest_sha256=None,role_map=w.lock["role_map"],trial_profiles=native.portable_profiles(w.lock["trial_profiles"]),
        **{k:request[k] for k in native.FIELDS},**native.flags())
    uploaded={"adaptive_execution_binding.json":gpu.encoded(binding)}
    for name in ("adaptive_filtered_wang_hosted_entry.py","final_native_r10_contract.py","final_native_r10_hosted_entry.py","intrinsic_filtered_wang_native.py"):
        uploaded["tools/"+name]=(gpu.HERE/name).read_bytes()
    for name in gpu.adaptive.PHYSICS:uploaded.setdefault(name,b"RAM numerical source")
    files,verified,sessions={},{},[]
    for repeat in range(10):
        seed=plan["repeats"][repeat]["seed"]
        relative=f"native/sessions/{'f'*32}/{seed}/replay/approved.json"
        approval=m.put(relative,dict(seed=seed))
        verified["wang_fit/"+relative]=relative;files["wang_fit/"+relative]=dict(sha256=approval["sha256"])
        sessions.append(dict(seed=seed,approval=relative,sha256=approval["sha256"]))
    if failure=="missing_seed":sessions=[]
    elif failure=="mislabeled_approval":m.put(sessions[-1]["approval"],dict(seed=-1))
    elif failure=="cached_approval":
        manifest=dict(parents=[dict(files=[dict(name=sessions[0]["approval"])])],native_request_sha256=request_sha,
            physics_source_sha256=gpu.adaptive.physics_hashes(uploaded))
        uploaded["import_native_cache.json"]=gpu.encoded(manifest)
        binding["cache_manifest_sha256"]=hashlib.sha256(uploaded["import_native_cache.json"]).hexdigest()
        uploaded["adaptive_execution_binding.json"]=gpu.encoded(binding)
    elif failure=="changed_entry":uploaded["tools/final_native_r10_hosted_entry.py"]=b"wrong final runtime"
    m.put("fresh_receipt",dict(schema="adaptive_filtered_wang_fresh_gates_v1",request_sha256=request_sha,
        ref="owner/final",version_number=1,sessions=sessions))
    verified["wang_fit/fresh_technical_gate_receipt.json"]="fresh_receipt"
    monkeypatch.setattr(gpu.adaptive,"read",lambda path:m.load(path)[1])
    monkeypatch.setattr(gpu.adaptive,"checked",m.read)
    sealed=dict(job=dict(kernel_slug="owner/final"),request_content_sha256=request_sha,request=request,plan=planpin)
    archive=SimpleNamespace(files=files,verified=verified)
    if failure:
        with pytest.raises(ValueError):gpu.check_package(sealed,uploaded,archive)
    else:
        cached,actual=gpu.check_package(sealed,uploaded,archive)
        assert not cached and actual==binding


@pytest.fixture
def collector_world(world,monkeypatch):
    w=world();m=w.memory
    request=w.request;profiles=w.lock["trial_profiles"]
    ctx=dict(task="3class",prepared=w.auth["prepared_pin"],final_lock=w.result["final_lock"],final=w.lock,
        next_request=w.result["final_request"],profiles=profiles,request=request,baseline={},base={},base_repo="RAM_BASE")
    remote=dict(ref="hmohammadi03/final",owner="hmohammadi03",job="final",version=1)
    inv=m.put("C:/RAM_final/inventory.json",dict(status="backed_up",backup_complete=True,session_status="COMPLETE",ref=remote["ref"],version_number=1))
    binding=dict(schema=native.BINDING_SCHEMA,role_map=w.lock["role_map"],trial_profiles=native.portable_profiles(profiles),
        **{k:request[k] for k in native.FIELDS},**native.flags())
    sealed=dict(request=request,package_sha256="1"*64,request_content_sha256=gpu.native.digest(request),job=dict(kernel_slug=remote["ref"]),
        status="exact_private_v1",submission=dict(version_number=1),source_fingerprint="official_source")
    deployment=m.put("C:/RAM_final/deployment.json",sealed)
    m.put("C:/RAM_final/official_start_attestation.json",dict(ref=remote["ref"],version_number=1,is_private=True,
        machine_shape="NvidiaTeslaT4",source_fingerprint="official_source"))
    m.put("C:/RAM_final/local_preparation.json",dict(prepared_run=w.auth["prepared_pin"],next_request=w.result["final_request"],
        final_lock=w.result["final_lock"],baseline_bank=w.lock["original_baseline_bank"]))
    identity=dict(schema="filtered_wang_native_identity_v1",task="3class",package_sha256="1"*64,request_sha256=sealed["request_content_sha256"],
        phase="all",full_images=540,**gpu.native.identity_extra(request,binding))
    verified,files,cached={}, {},set()
    for name,value in (("source_identity",identity),("native_stage_measurements",dict.fromkeys([t["id"] for t in request["trials"]],{}))):
        name="wang_fit/"+name+".json";receipt=m.put(name,value);verified[name]=name;files[name]=dict(sha256=receipt["sha256"])
    stage=dict(schema="filtered_wang_final_R10_native_stage_v1",status="native_stage_measured",identity=identity,recommended=None,
        trials=[t["id"] for t in request["trials"]],measurements_sha256=files["wang_fit/native_stage_measurements.json"]["sha256"],
        behavioral_no_image_control_complete=False,**native.flags())
    m.put("wang_fit/stage_result.json",stage);verified["wang_fit/stage_result.json"]="wang_fit/stage_result.json"
    parents,record_rows={},{}
    for trial in request["trials"]:
        profile=profiles[trial["id"]]
        rows=endpoints(w.auth["target"],10,correct=trial["id"]=="finalist")
        record_rows[profile["physical_trial_identity"]]=rows
        parent_inv=m.put(trial["id"]+"_inventory",{})
        parent_identity=dict(actual=True)
        validation=m.put(trial["id"]+"_validation",dict(physical_trial_identity=profile["physical_trial_identity"],source_identity=parent_identity,
            inventory=parent_inv,synthetic=False,fantasy=False,**dict.fromkeys(gpu.CONTROL_FLAGS,True)))
        parent_record=dict(id=profile["source_record_id"],intrinsic_parameters=trial["parameters"],class_gain_spec=trial["class_gain_spec"],
            physical_trial_identity=profile["physical_trial_identity"],repeat_ids=[0,1,2],geometry_sha256=request["geometry_sha256"],
            protocol_sha256=request["protocol_sha256"],filtered_target_sha256=request["filtered_target_sha256"],native_controls_eligible=True,
            native_validation=validation,native_validation_sha256=validation["sha256"],endpoints=profile["source_endpoints"])
        parent_doc=dict(job=dict(account="hmohammadi03",kernel_slug="hmohammadi03/"+trial["id"]),request=request)
        parent_doc_pin=m.put(trial["id"]+"_source_deployment",parent_doc)
        parent_body=dict(records=[parent_record],inventory=parent_inv,source_identity=parent_identity,deployment=parent_doc_pin)
        profile["source_bank"]=m.put(profile["source_bank"]["path"],parent_body)
        parents[profile["source_bank"]["sha256"]]=(parent_body,parent_doc,SimpleNamespace(),{},parent_inv)
        for repeat in range(10):
            for leaf in [*(f"batch-{i:04d}" for i in range(27)),"control-0","control-1"]:
                name=f"wang_fit/native/trials/{profile['physical_trial_identity']}/repeat-{repeat:02d}/{leaf}/verified.json"
                verified[name]=name;m.put(name,dict(native_start=0.,native_end=1.))
                if repeat<3:cached.add(name)
        source_names={n:n for n in verified if n.startswith("wang_fit/native/trials/"+profile["physical_trial_identity"]+"/")
            and int(n.split("repeat-")[1][:2])<3}
        session="wang_fit/native/sessions/"+trial["id"]+"/approval.json"
        source_names[session]=session
        source_archive=SimpleNamespace(verified=source_names,files={n:dict(currently_published=True,backup_status="verified",downloaded_bytes=12,sha256="a"*64) for n in source_names})
        parent=parents[profile["source_bank"]["sha256"]]
        parents[profile["source_bank"]["sha256"]]=(parent[0],parent[1],source_archive,parent[3],parent[4])
    archive=SimpleNamespace(verified=verified,files=files)
    ctx["baseline"]=dict(inventory=inv,requests=dict(path="C:/RAM_original/request.json"),remote=remote,
        endpoints=m.put("original_R0",record_rows[profiles["reference-original"]["physical_trial_identity"]][:540]),
        physical_trial_identity=profiles["reference-original"]["physical_trial_identity"])
    monkeypatch.setattr(gpu,"context",lambda *a:ctx)
    monkeypatch.setattr(gpu,"verify_sources",lambda:None)
    monkeypatch.setattr(gpu,"check_locked_physics",lambda *a:None)
    monkeypatch.setattr(gpu,"check_package",lambda *a:(cached,binding))
    monkeypatch.setattr(gpu,"validate_final_overlay",lambda *a:None)
    monkeypatch.setattr(gpu,"verify_bootstrap",lambda *a:None)
    monkeypatch.setattr(gpu,"Path",RAMPath)
    RAMPath.files={}
    monkeypatch.setattr(gpu,"sha",lambda p:gpu.SEALED.get(str(p),"same"))
    monkeypatch.setattr(gpu.adaptive,"physics_hashes",lambda _:dict(fixed=True))
    monkeypatch.setattr(gpu,"archive_bank",lambda ctx,p,*a:parents[p["sha256"]])
    raw_calls=[];equal_calls=[]
    def raw_trial(ctx,record,archive_arg,overlay,repeats,*args):
        physical=record["physical_trial_identity"]
        rows=[row for row in record_rows[physical] if row["repeat"] in repeats]
        proofs=[name for name in archive_arg.verified if name.startswith("wang_fit/native/trials/"+physical+"/") and name.endswith("verified.json")
            and int(name.split("repeat-")[1][:2]) in repeats]
        raw_calls.append((physical,list(repeats)))
        return dict(rows=rows,proofs=proofs,names=set(proofs),physical=physical,arm={},protocol={},job=dict(geometry={}),plan={},design=dict(actual=True))
    monkeypatch.setattr(gpu,"raw_trial",raw_trial)
    monkeypatch.setattr(gpu,"equal_raw",lambda *a,**kw:equal_calls.append((a[4],kw)))
    audit=SimpleNamespace(read_deployment=lambda doc:dict(doc["request"],remote=remote),complete_inventory=lambda *a:(archive,inv),
        verified_uploaded_overlay=lambda doc:{},verify_restored_cache=lambda *a:None,verify_producer_summary=lambda *a:None,
        gpu=SimpleNamespace(batch_identity=lambda *a:None,trial_identity=lambda *a:None),scan_identity=lambda *a:None)
    monkeypatch.setattr(gpu.adaptive,"modules",lambda base:(None,audit))
    import tools.propose_final_wang_fit as persistence
    monkeypatch.setattr(persistence,"save",m.write)
    m.put(gpu.__file__,dict(RAM_collector_source=True))
    return SimpleNamespace(**vars(w),ctx=ctx,archive=archive,parents=parents,record_rows=record_rows,raw_calls=raw_calls,equal_calls=equal_calls,
        deployment=deployment,inv=inv,cached=cached)


def test_collector_full_final_bank_contract_and_fresh_reused_cost_are_separate(collector_world):
    w=collector_world
    bank=gpu.collect("RAM_BASE",w.deployment["path"],w.inv["path"],"C:/RAM_review")
    native.validate_flags(bank)
    assert bank["schema"]==native.BANK_SCHEMA and bank["baseline_original_replay_passed"] is True
    assert len(bank["records"])==3 and bank["role_map"]==w.lock["role_map"]
    for record in bank["records"]:
        validation=w.memory.read(record["native_validation"])
        native.validate_flags(validation)
        assert validation["verified_data_control_proof_count"]==290
        assert validation["qualifying_prefix_replay_repeat_ids"]==[0,1,2] and validation["fresh_technical_replay_passed"] is True
        assert all(validation[k]==w.request[k] for k in native.FIELDS)
        rows=w.memory.read(record["endpoints"])
        assert len(rows)==5400 and all(row["gap_hz"]==2. for row in rows)
    cost=w.memory.read(bank["cost_ledger"])
    assert cost["native_device_seconds"]==609 and cost["reused_native_device_seconds"]==261
    assert cost["authoritative_job_wall_seconds"] is None
    assert [x[1] for x in w.raw_calls]==[list(range(10)),[0,1,2]]*3
    assert [x[0] for x in w.equal_calls]==[[0,1,2],[0],[0,1,2],[0,1,2]]
    assert bank["behavioral_no_image_control_complete"] is False


def test_collected_RAM_bank_is_consumable_by_the_unchanged_independent_final_reader(collector_world,monkeypatch):
    w=collector_world
    from tools import final_native_r10_wang as reader
    bank=gpu.collect("RAM_BASE",w.deployment["path"],w.inv["path"],"C:/RAM_reader_interop")
    receipt=w.memory.load("C:/RAM_reader_interop/verified_bank.json")[0]
    monkeypatch.setattr(reader,"_read_final_lock",lambda value:(w.ctx["final_lock"],w.lock,w.auth["target"],w.auth["registry"]))
    monkeypatch.setattr(reader,"_read_json",lambda path:w.memory.load(str(path).replace("\\","/"))[1])
    checked=reader.verify_final_bank(receipt,w.ctx["final_lock"])
    assert set(checked["records"])=={"reference-original","reference-working","finalist"}
    assert checked["bank"]["accepted"] is False and checked["bank"]["behavioral_no_image_control_complete"] is False


@pytest.mark.parametrize("failure", ["prefix_endpoints","source_record","proof_coverage","original_R0"])
def test_collector_refuses_to_publish_final_bank_when_any_raw_ancestry_check_fails(collector_world,monkeypatch,failure):
    w=collector_world
    if failure=="prefix_endpoints":
        profile=w.lock["trial_profiles"]["finalist"]
        value=w.memory.read(profile["source_endpoints"]);value[0]["gap_hz"]=999.
        profile["source_endpoints"]=w.memory.put("wrong_prefix",value)
    elif failure=="source_record":
        key=w.lock["trial_profiles"]["finalist"]["source_bank"]["sha256"]
        w.parents[key][0]["records"][0]["id"]="not-the-qualified-record"
    elif failure=="proof_coverage":
        w.archive.verified.pop(next(k for k in w.archive.verified if "/repeat-09/control-1/verified.json" in k))
    else:
        value=w.memory.read(w.ctx["baseline"]["endpoints"]);value[0]["choice"]=-1
        w.ctx["baseline"]["endpoints"]=w.memory.put("bad_original",value)
    with pytest.raises(ValueError):gpu.collect("RAM_BASE",w.deployment["path"],w.inv["path"],"C:/RAM_failed")
    assert "C:/RAM_failed/verified_bank.json" not in w.memory.values


def test_cache_reuses_every_locked_R3_role_prefix_with_data_and_both_controls(collector_world):
    w=collector_world
    cache,ancestry=gpu.select_cache(w.ctx,"hmohammadi03",[],{},None,None)
    assert gpu.prefix_count(cache)==9 and len(cache["parents"])==3
    assert all(row["repeat_ids"]==[0,1,2] for row in cache["physical_prefixes"].values())
    names=[row["name"] for parent in cache["parents"] for row in parent["files"]]
    assert sum("/batch-" in name for name in names)==243
    assert sum("/control-" in name for name in names)==18
    assert not any("repeat-03" in name for name in names)
    per_role=gpu.role_output_forecast(w.ctx,cache)
    assert len(per_role)==3 and all(row["fresh_repeat_ids"]==list(range(3,10)) for row in per_role.values())


def test_private_cross_owner_parents_are_not_attached_and_all_roles_run_fresh(collector_world):
    w=collector_world
    cache,ancestry=gpu.select_cache(w.ctx,"barekati77",[],{},None,None)
    assert not cache["parents"] and not cache["physical_prefixes"] and not ancestry
    assert gpu.future_output_forecast("3class",3,list(range(10)),cache)["fresh_physical_repeat_prefixes"]==30
    assert not w.raw_calls


@pytest.mark.parametrize("field", ["class_gain_spec","filtered_target_sha256","native_controls_eligible","native_validation_sha256"])
def test_changed_cache_identity_or_validation_cannot_be_reused(collector_world,field):
    w=collector_world
    profile=w.lock["trial_profiles"]["finalist"]
    parent=w.parents[profile["source_bank"]["sha256"]][0]
    record=parent["records"][0]
    if field=="class_gain_spec":record[field]=gain_spec([.05,0.],3)
    elif field=="native_controls_eligible":record[field]=False
    else:record[field]="changed"
    profile["source_bank"]=w.memory.put(profile["source_bank"]["path"],parent)
    w.parents[profile["source_bank"]["sha256"]]=(parent,*w.parents[next(k for k,v in w.parents.items() if v[0] is parent)][1:])
    with pytest.raises(ValueError):gpu.select_cache(w.ctx,"hmohammadi03",[],{},None,None)


def test_additional_final_bank_can_supply_all_actual_prefixes_0_through_9_after_authentication(collector_world,monkeypatch):
    w=collector_world;m=w.memory
    inventory=m.put("additional_final_inventory",{})
    source_identity=dict(actual=True)
    records=[]
    for trial in w.request["trials"]:
        profile=w.lock["trial_profiles"][trial["id"]]
        old=w.parents[profile["source_bank"]["sha256"]][0]["records"][0]
        record=deepcopy(old);record["repeat_ids"]=list(range(10))
        record["endpoints"]=m.put(trial["id"]+"_actual_R10_rows",w.record_rows[profile["physical_trial_identity"]])
        value=m.read(record["native_validation"]);value["inventory"]=inventory
        record["native_validation"]=m.put(trial["id"]+"_actual_R10_validation",value)
        record["native_validation_sha256"]=record["native_validation"]["sha256"]
        records.append(record)
    doc=dict(job=dict(account="hmohammadi03",kernel_slug="hmohammadi03/actual-final"))
    dp=m.put("actual_final_deployment",doc)
    bank=dict(schema=native.BANK_SCHEMA,final_lock=w.ctx["final_lock"],deployment=dp,records=records,inventory=inventory,
        source_identity=source_identity,**native.flags())
    bp=m.put("actual_final_bank",bank)
    archive=SimpleNamespace(verified={n:n for n in w.archive.verified if n.startswith("wang_fit/native/trials/")},files={})
    archive.files={n:dict(currently_published=True,backup_status="verified",downloaded_bytes=12,sha256="a"*64) for n in archive.verified}
    w.parents[bp["sha256"]]=(bank,doc,archive,{},inventory)
    authenticated=[]
    monkeypatch.setattr(gpu,"authenticate",lambda lock,banks:authenticated.append((lock,banks)))
    cache,ancestry=gpu.select_cache(w.ctx,"hmohammadi03",[bp["path"]],{},None,None)
    assert authenticated==[(w.ctx["final_lock"],[bp])]
    assert gpu.prefix_count(cache)==30 and len(cache["parents"])==1
    assert all(row["repeat_ids"]==list(range(10)) for row in cache["physical_prefixes"].values())
    assert gpu.future_output_forecast("3class",3,list(range(10)),cache)["fresh_physical_repeat_prefixes"]==0


def test_a_flagged_lock_without_recomputed_R3_admission_never_reaches_preparation(world,monkeypatch):
    w=world();before=set(w.memory.values)
    def refuse(*args):raise ValueError("No actual qualifying R3")
    monkeypatch.setattr(gpu,"authenticate",refuse)
    with pytest.raises(ValueError,match="qualifying R3"):
        gpu.context(w.auth["prepared_pin"]["path"],w.result["final_request"]["path"],w.result["final_lock"]["path"],None)
    assert set(w.memory.values)==before


def test_fresh_cross_owner_execution_still_requires_locked_actual_numerical_sources(collector_world,monkeypatch):
    w=collector_world
    # Undo only this fixture's source-check mock, retaining the RAM storage.
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location("_RAM_source_check",gpu.__file__);fresh=module_from_spec(spec);spec.loader.exec_module(fresh)
    monkeypatch.setattr(fresh,"checked",w.memory.read)
    monkeypatch.setattr(fresh.adaptive,"physics_hashes",lambda overlay:overlay)
    monkeypatch.setattr(fresh,"verify_overlay_sources",lambda *a,**k:None)
    monkeypatch.setattr(fresh,"verify_bootstrap",lambda *a:None)
    audit=SimpleNamespace(verified_uploaded_overlay=lambda doc:dict(graph="old_graph"))
    fresh.check_locked_physics(w.ctx,dict(graph="old_graph"),audit)
    with pytest.raises(ValueError,match="locked actual R3 numerical source"):
        fresh.check_locked_physics(w.ctx,dict(graph="changed_graph"),audit)


@pytest.fixture
def declared_overlay():
    base=gpu.HERE.parent.parent/"Multichoice_goal38_approved_c119e37"
    support=gpu.adaptive.load_file("filtered_wang_native.py")
    overlay={n:(base/n).read_bytes() for n in gpu.NUMERICAL_FILES}
    overlay["tools/final_wang_kaggle_gpu.py"]=gpu.adaptive.telemetry_overlay(support.worker_overlay(overlay["tools/final_wang_kaggle_gpu.py"].decode())).encode()
    overlay["tools/staged_wang_native_runner.py"]=support.staged_overlay(overlay["tools/staged_wang_native_runner.py"].decode()).encode()
    overlay["tools/accuracy_dt_wang_hosted_entry.py"]=b"from tools.final_native_r10_hosted_entry import run\n"
    for name in ("filtered_wang_native.py","adaptive_filtered_wang_hosted_entry.py","intrinsic_filtered_wang_native.py","final_native_r10_contract.py","final_native_r10_hosted_entry.py"):
        overlay["tools/"+name]=(gpu.HERE/name).read_bytes()
    overlay.update({"base_job.json":b"{}","paired_plan.json":b"{}","accuracy_dt_native_request.json":gpu.encoded(dict(schema=native.REQUEST_SCHEMA)),"adaptive_execution_binding.json":b"{}"})
    return base,overlay


def test_exact_declared_final_overlay_sources_pass_without_reading_any_fit(declared_overlay):
    base,overlay=declared_overlay
    gpu.verify_overlay_sources(overlay,base,final_stage=True)


@pytest.mark.parametrize("attack", ["extra_module","extra_target","worker","runner","entry","helper"])
def test_undeclared_capsule_replacement_or_changed_declared_source_is_rejected(declared_overlay,attack):
    base,overlay=declared_overlay
    if attack=="extra_module":overlay["decision/inputs.py"]=b"replace frozen input generator"
    elif attack=="extra_target":overlay["filtered_target.json"]=b"unregistered human means"
    else:
        key={"worker":"tools/final_wang_kaggle_gpu.py","runner":"tools/staged_wang_native_runner.py",
             "entry":"tools/accuracy_dt_wang_hosted_entry.py","helper":"tools/final_native_r10_hosted_entry.py"}[attack]
        overlay[key]+=b"\n# changed executed source\n"
    with pytest.raises(ValueError):gpu.verify_overlay_sources(overlay,base,final_stage=True)


@pytest.mark.parametrize("attack", [None,"configuration","portable_identity","extra_binding_field","invented_cached_count"])
def test_transport_JSON_is_exact_and_cannot_smuggle_changed_parameters_or_human_values(world,declared_overlay,attack):
    w=world();m=w.memory;base,overlay=declared_overlay
    config=dict(tasks=["3class"],raw_human_included=False)
    cp=m.put("config",config);pf=m.put("preflight",dict(files={"3class":dict(native_job=cp)}));rp=m.put("source_request",dict(preflight=pf))
    ctx=dict(task="3class",profiles=w.lock["trial_profiles"],request=w.request,next_request=w.result["final_request"],baseline=dict(requests=rp,paired_plan=w.lock["paired_plan"]))
    binding=dict(schema=native.BINDING_SCHEMA,task="3class",ref="fixture/final",version_number=1,native_request_sha256=native.digest(w.request),
        next_request_file_sha256=w.result["final_request"]["sha256"],cache_manifest_sha256=None,total_data_batches=810,cached_data_batches=0,
        fresh_data_batches=810,exact_matched_repeat_ids=list(range(10)),role_map=w.lock["role_map"],trial_profiles=native.portable_profiles(w.lock["trial_profiles"]),
        **{k:w.request[k] for k in native.FIELDS},**native.flags())
    if attack=="configuration":config["raw_human_included"]=True
    elif attack=="portable_identity":binding["trial_profiles"]["finalist"]["physical_trial_identity"]="wrong"
    elif attack=="extra_binding_field":binding["new_filtered_means"]=[1.,2.]
    elif attack=="invented_cached_count":binding["cached_data_batches"]=810
    overlay.update({"base_job.json":gpu.encoded(config),"paired_plan.json":gpu.encoded(m.read(w.lock["paired_plan"])),
        "accuracy_dt_native_request.json":gpu.encoded(w.request),"adaptive_execution_binding.json":gpu.encoded(binding)})
    if attack:
        with pytest.raises(ValueError):gpu.validate_final_overlay(overlay,ctx,base)
    else:gpu.validate_final_overlay(overlay,ctx,base)


@pytest.mark.parametrize("changed", [False,True])
def test_bootstrap_outside_overlay_is_exact_and_only_reconstructed_in_RAM(world,declared_overlay,monkeypatch,changed):
    import inspect
    from tools import deploy_wang_accuracy_dt as deploy
    w=world();base,overlay=declared_overlay
    # Use the approved constructor's exact source, stopping before any file write.
    text=(base/"tools/deploy_wang_accuracy_dt.py").read_text()
    import ast
    tree=ast.parse(text)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="notebook")
    function=ast.get_source_segment(text,node)
    marker='    with path.open("x", encoding="utf-8") as out:'
    function=function[:function.index(marker)]+"    return package, source\n"
    # The actual module is isolated with approved static dependencies; it is not run.
    import importlib.util
    spec=importlib.util.spec_from_file_location("_RAM_approved_bootstrap",base/"tools/deploy_wang_accuracy_dt.py")
    approved=importlib.util.module_from_spec(spec);spec.loader.exec_module(approved)
    namespace=dict(approved.__dict__)
    exec(compile(function,"RAM_bootstrap_only","exec"),namespace)
    ctx=dict(task="3class",base=dict(capsule=dict(path="unread_capsule.bin",sha256="a"*64),geometry=dict(geometry_sha256="b"*64)))
    package,source=namespace["notebook"](Path("RAM_ONLY.ipynb"),ctx["base"]["capsule"],overlay,ctx["task"],ctx["base"]["geometry"])
    if changed:source+="\nraise RuntimeError('undeclared executed body')\n"
    notebook=w.memory.put("RAM_notebook",dict(cells=[dict(cell_type="code",source=source)]))
    monkeypatch.setattr(gpu.adaptive,"modules",lambda path:(approved,None))
    # inspect needs the original source-backed constructor, not our RAM copy.
    if changed:
        with pytest.raises(ValueError,match="bootstrap changed"):gpu.verify_bootstrap(dict(notebook=notebook,package_sha256=package),overlay,ctx,base)
    else:gpu.verify_bootstrap(dict(notebook=notebook,package_sha256=package),overlay,ctx,base)
