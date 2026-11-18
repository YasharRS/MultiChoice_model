"""Future-only intrinsic transport and authorization gates; no native runs."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
APPROVED = ROOT.parent/"Multichoice_goal38_approved_c119e37"
sys.path.insert(0, str(ROOT))


def load(name):
    path = ROOT/"tools"/name
    spec = importlib.util.spec_from_file_location("intrinsic_test_"+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GPU = load("intrinsic_filtered_wang_gpu.py")
NATIVE = load("intrinsic_filtered_wang_native.py")
SUPPORT = load("filtered_wang_native.py")
from decision.synaptic_precision import SynapticCircuit


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return GPU.pin(path)


def circuit(**overrides):
    return SynapticCircuit(**overrides).to_dict()


def request(repeats=(0,), changes=None):
    params = circuit()
    changed = circuit(**(changes or {"excitatory_tau_ms": 21.}))
    spec = SUPPORT.gain_spec([0., .05], 3)
    trials = [dict(id=name, parameters=p, repeat_ids=list(repeats), threshold_hz=25., thresholds_hz=[25.], class_gain_spec=spec)
              for name, p in (("reference-selected-head", params), ("probe", changed))]
    return dict(schema=NATIVE.REQUEST_SCHEMA, task="3class", phase="all", trials=trials)


@pytest.mark.parametrize("repeats", [(0,), (0, 1, 2)])
@pytest.mark.parametrize("changes", [{"excitatory_tau_ms":24.}, {"inhibitory_tau_ms":8.}, {"w_plus":1.9}, {"inhibition_scale":.75}])
def test_primary4_canonical_runtime_points(repeats, changes):
    req = request(repeats, changes)
    assert NATIVE.validate_trials(req, circuit(), req["trials"][0]["class_gain_spec"]) == list(repeats)


@pytest.mark.parametrize("mutate", [
    lambda r: r["trials"][1]["parameters"].update(w_plus=1.9),  # stale derived weights
    lambda r: r["trials"][1].update(parameters=circuit(gaba_decay_ms=6.)),
    lambda r: r["trials"][1].update(parameters=circuit(excitatory_tau_ms=25.)),
    lambda r: r["trials"][1].update(class_gain_spec=SUPPORT.zero_gain_spec(3)),
    lambda r: r["trials"][1].update(repeat_ids=[0, 1, 2]),
    lambda r: r["trials"][1].update(thresholds_hz=[24.]),
    lambda r: r["trials"][1].update(parameters=circuit()),
])
def test_rejects_physics_derived_head_tier_and_readout_mutations(mutate):
    req = request()
    mutate(req)
    with pytest.raises(ValueError):
        NATIVE.validate_trials(req, circuit(), req["trials"][0]["class_gain_spec"])


def test_selected_head_cannot_be_neutral():
    req = request()
    for trial in req["trials"]:
        trial["class_gain_spec"] = SUPPORT.zero_gain_spec(3)
    with pytest.raises(ValueError, match="nonzero"):
        NATIVE.validate_trials(req, circuit(), SUPPORT.zero_gain_spec(3))


def test_exact_frozen_physics_and_anchors_are_reused():
    worker = (APPROVED/"tools/final_wang_kaggle_gpu.py").read_text()
    staged = (APPROVED/"tools/staged_wang_native_runner.py").read_text()
    overlaid = GPU.adaptive.telemetry_overlay(SUPPORT.worker_overlay(worker))
    assert overlaid.replace(GPU.adaptive.TELEMETRY, "") == SUPPORT.worker_overlay(worker)
    assert 'zero_gain_spec(int(self.task[0])) if mode == "anchor"' in SUPPORT.worker_overlay(worker)
    _, src = GPU.prepare_function()
    assert 'support.worker_overlay(' in src and 'support.staged_overlay(' in src
    assert '"tools/accuracy_dt_wang_hosted_entry.py"] = b"from tools.intrinsic_filtered_wang_hosted_entry import run' in src


def test_collector_selected_reference_and_original_anchors_have_distinct_roles():
    _, src = GPU.collector_function()
    assert "reference['physical_trial_identity']" in src
    assert "baseline['physical_trial_identity']" not in src
    assert 'zero_spec if mode == "anchor" else current_spec' in src
    assert 'reference_archive(preparation, sealed["request"], audit)' in src
    assert 'baseline_selected_replay_passed=zero_passed' in src
    assert 'reused_native_device_seconds' in src


def test_all_registered_isolated_routes_remain_available():
    assert set(GPU.ACCOUNTS) == {"yasharrs", "yshahir", "aahm18766", "yasharrshahir", "ibrainbytes", "barekati77", "hmohammadi03"}
    assert GPU.adaptive.account_identity("yasharrshahir")["profile"] == "personal"
    assert GPU.adaptive.account_identity("hmohammadi03")["credential_store"] == "os_keychain"


@pytest.fixture
def selected_case(tmp_path, monkeypatch):
    # These tests isolate executor gates. Production recomputation remains a
    # mandatory child call; actual qualification itself has independent tests.
    monkeypatch.setattr(GPU, "_qualified_lock", lambda *args: None)
    params, spec = circuit(), SUPPORT.gain_spec([0., .05], 3)
    rows = [dict(index=i, repeat=r) for r in range(3) for i in range(540)]
    endpoints = put(tmp_path/"endpoints.json", rows)
    r0 = put(tmp_path/"r0.json", rows[:540])
    original = put(tmp_path/"original.json", {"baseline":True})
    request_doc = dict(task="3class")
    identity = dict(package_sha256="package", request_sha256=SUPPORT.digest(request_doc))
    inv = put(tmp_path/"inventory.json", dict(status="backed_up", session_status="COMPLETE", backup_complete=True,
        ref="hmohammadi03/actual-r3", version_number=1))
    doc = put(tmp_path/"deployment.json", dict(job=dict(kernel_slug="hmohammadi03/actual-r3"), submission=dict(version_number=1),
        request=request_doc, package_sha256="package", request_content_sha256=identity["request_sha256"]))
    validation = put(tmp_path/"validation.json", dict(schema="filtered_wang_trial_native_validation_v1",
        physical_trial_identity="physical", source_identity=identity, inventory=inv, synthetic=False, fantasy=False,
        baseline_replay_passed=True, **dict.fromkeys(GPU.FLAGS, True)))
    record = dict(id="selected", task="3class", repeat_ids=[0, 1, 2], class_gain_spec=spec, native_controls_eligible=True,
        intrinsic_parameters=params, physical_trial_identity="physical", endpoints=endpoints, native_validation=validation,
        native_validation_sha256=validation["sha256"])
    bank = put(tmp_path/"bank.json", dict(schema="filtered_wang_verified_class_gain_bank_v1", status="independently_verified_native_bank",
        baseline_replay_passed=True, raw_human_outcomes_used=False, baseline_bank=original,
        source=GPU.pin(ROOT/"tools/adaptive_filtered_wang_gpu.py"), records=[record], source_identity=identity, inventory=inv, deployment=doc))
    qual = put(tmp_path/"qualification.json", dict(schema="filtered_wang_bridge_R3_independent_qualification_v1",
        bridge_stage_qualified=True, aggregate_and_paired_J_improve=True, all_five_guards_qualified=True,
        paired_uncertainty_review_passed=True, descriptive_mean_plus_one_SEM_screen_resolved=True, final_fit_accepted=False))
    lock = dict(schema="filtered_wang_intrinsic_bridge_lock_v1", task="3class", qualification=qual,
        selected_reference_bank=bank, original_baseline_bank=original, selected_native_record_id="selected", selected_class_gain_spec=spec,
        selected_head_sha256=SUPPORT.digest(dict(base_bridge_sha256="mapping", class_gain_spec=spec)), base_bridge_sha256="mapping",
        current_intrinsic_parameters=params, selected_physical_trial_identity="physical", selected_R3_endpoints=endpoints,
        selected_native_validation=validation, selected_R0_endpoints=r0)
    return tmp_path, lock, bank, record


def test_actual_selected_r3_prefix_authorizes_reference(selected_case):
    path, lock, bank, record = selected_case
    assert GPU.selected_reference(put(path/"lock.json", lock))[2] == record


@pytest.mark.parametrize("field,value", [("bridge_stage_qualified", False), ("aggregate_and_paired_J_improve", False), ("all_five_guards_qualified", False)])
def test_nonqualified_r3_cannot_authorize_executor(selected_case, field, value):
    path, lock, _, _ = selected_case
    qual = GPU.checked(lock["qualification"])
    qual[field] = value
    lock["qualification"] = put(path/"qualification.json", qual)
    with pytest.raises(ValueError, match="five guards"):
        GPU.selected_reference(put(path/"lock.json", lock))


def test_selected_reference_rejects_wrong_repeat0_even_with_valid_pin(selected_case):
    path, lock, _, _ = selected_case
    lock["selected_R0_endpoints"] = put(path/"wrong_r0.json", GPU.checked(lock["selected_R0_endpoints"])[1:])
    with pytest.raises(ValueError, match="actual selected prefix"):
        GPU.selected_reference(put(path/"lock.json", lock))


def test_old_neutral_archive_cannot_be_selected_reference(selected_case):
    path, lock, _, _ = selected_case
    lock["selected_class_gain_spec"] = SUPPORT.zero_gain_spec(3)
    lock["selected_head_sha256"] = SUPPORT.digest(dict(base_bridge_sha256="mapping", class_gain_spec=lock["selected_class_gain_spec"]))
    with pytest.raises(ValueError, match="physical head"):
        GPU.selected_reference(put(path/"lock.json", lock))


def test_unqualified_parent_cache_is_rejected_before_opening_archive(selected_case):
    path, lock, bank, _ = selected_case
    ctx = dict(selected_reference_bank=bank, bridge=lock, bridge_lock=put(path/"lock.json", lock))
    wrong = put(path/"neutral_bank.json", dict(schema="filtered_wang_verified_class_gain_bank_v1"))
    with pytest.raises(ValueError, match="cache parent"):
        GPU.select_cache(ctx, "hmohammadi03", [wrong["path"]], {}, None, SUPPORT)


def test_qualification_is_recomputed_in_clean_local_process(tmp_path, monkeypatch):
    method = ROOT/"tools/advance_intrinsic_filtered_wang.py"
    lock_pin = put(tmp_path/"lock.json", dict(source_pins=[GPU.pin(method)]))
    history = put(tmp_path/"history.json", {"actual":True})
    calls = []
    def run(args, **kwargs):
        calls.append((args, kwargs))
        return types.SimpleNamespace(returncode=0, stdout=json.dumps(dict(verified_lock_sha256=lock_pin["sha256"])), stderr="")
    monkeypatch.setattr(GPU.subprocess, "run", run)
    GPU._qualified_lock(lock_pin, history)
    args, kwargs = calls[0]
    assert args[1:3] == ["-B", "-c"] and args[-2:] == [lock_pin["path"], history["path"]]
    assert "a._read_lock" in args[3] and "a._history" in args[3]
    assert kwargs["cwd"] == ROOT and kwargs["timeout"] <= 60
    assert kwargs["env"]["OMP_NUM_THREADS"] == "1" and "shell" not in kwargs


def test_joint_forecast_counts_each_active_job_not_a_fixed_initial_total(tmp_path, monkeypatch):
    docs = []
    for i, total in enumerate((80, 150)):
        folder = tmp_path/str(i)
        docs.append(put(folder/"deployment.json", dict(job=dict(kernel_slug=f"owner/job{i}"), submission=dict(version_number=1)))["path"])
        put(folder/"local_preparation.json", dict(future_execution_output_forecast_bytes=total))
    monkeypatch.setattr(GPU.adaptive, "storage_forecast", lambda *args, **kwargs:
        dict(active_already_downloaded_bytes=10, active_inventory_receipts=[]))
    monkeypatch.setattr(GPU.adaptive.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=900*2**20))
    value = GPU.storage_forecast(tmp_path, docs)
    assert value["active_remaining_forecast_bytes"] == 210
    assert value["active_already_downloaded_bytes"] == 20 and value["future_execution_admitted"] is False
    with pytest.raises(ValueError, match="Duplicate active"):
        GPU.storage_forecast(tmp_path, docs+docs[:1])


def test_hosted_entry_reuses_one_runner_and_runs_fresh_gates_before_all_circuits(tmp_path):
    """Exercise orchestration only with a fake runtime; no neural output invented."""
    req = request((0, 1, 2), {"w_plus":1.9})
    req.update(bridge_lock_sha256="lock", selected_head_sha256="head", selected_reference_bank_sha256="bank", paired_plan_sha256="plan")
    code, output = tmp_path/"code", tmp_path/"out"
    put(code/"base_job.json", dict(tasks=["3class"]))
    put(code/"accuracy_dt_native_request.json", req)
    put(code/"paired_plan.json", {"plan":True})
    req["paired_plan_sha256"] = GPU.sha(code/"paired_plan.json")
    put(code/"accuracy_dt_native_request.json", req)
    binding = dict(schema=NATIVE.BINDING_SCHEMA, task="3class", version_number=1, ref="hmohammadi03/future",
        native_request_sha256=GPU.sha(code/"accuracy_dt_native_request.json"), bridge_lock_sha256="lock", selected_head_sha256="head",
        selected_reference_bank_sha256="bank", reference_selected_physical_trial_identity="physical", current_intrinsic_parameters=circuit(),
        selected_class_gain_spec=req["trials"][0]["class_gain_spec"], cache_manifest_sha256=None, cached_data_batches=0,
        reference_mode=NATIVE.R3_REFERENCE, selected_reference_repeat_ids=[0,1,2])
    put(code/"adaptive_execution_binding.json", binding)
    events = []
    class Runner:
        def __init__(self, _, native_output, deadline):
            events.append("one_compiled_runner")
            self.work = native_output/"sessions"/("0"*32)
            self.plan = dict(repeats=[dict(seed=10+i) for i in range(3)])
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def _pair(self, seed):
            events.append(("gate", seed))
            put(self.work/str(seed)/"replay/approved.json", dict(seed=seed))
        def run_stage(self, parameters, repeats, phase, thresholds):
            events.append(("data", parameters, list(repeats), self.class_gain_spec))
            return dict(readouts={"25.0":dict(native_controls_eligible=True)})
    source = (ROOT/"tools/intrinsic_filtered_wang_hosted_entry.py").read_text()
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "run")
    namespace = dict(Path=Path, time=types.SimpleNamespace(monotonic=lambda:0), read=GPU.read, sha=GPU.sha,
        write=lambda path, value: put(path,value), require=GPU.require, validate_gain_spec=SUPPORT.validate_gain_spec,
        BINDING_SCHEMA=NATIVE.BINDING_SCHEMA, identity_extra=NATIVE.identity_extra, validate_trials=NATIVE.validate_trials,
        native_geometry=lambda *a:dict(geometry_sha256="geometry"), protocol_for_job=lambda *a:dict(protocol_sha256="protocol", threshold_hz=25.),
        StagedNativeRunner=Runner, emit_progress=lambda *a:None)
    exec(compile(ast.Module(body=[fn],type_ignores=[]), "hosted_orchestration", "exec"), namespace)
    result = namespace["run"](code, output, deadline=1000, package_sha256="package")
    assert result["accepted"] is False and result["recommended"] is None
    assert events[:4] == ["one_compiled_runner", ("gate",10), ("gate",11), ("gate",12)]
    assert len([e for e in events if isinstance(e,tuple) and e[0] == "data"]) == 2
    identity = GPU.read(output/"source_identity.json")
    assert identity["selected_head_sha256"] == "head" and identity["executor_schema"] == NATIVE.BINDING_SCHEMA
    assert GPU.read(output/"fresh_technical_gate_receipt.json")["sessions"][2]["seed"] == 12


def test_new_planner_native_contract_matches_executor_without_preparing_packet(tmp_path):
    parent = {name:name for name in GPU.adaptive.NATIVE_FIELDS-{"schema", "trials"}}
    parent.update(task="3class", phase="all", scope="filtered_DT3_C1_full_cohort_fit")
    deployment = put(tmp_path/"source_deployment.json", dict(request=parent))
    bank = put(tmp_path/"source_bank.json", dict(deployment=deployment))
    spec = SUPPORT.gain_spec([0., .05], 3)
    lock = dict(task="3class", selected_reference_bank=bank, current_intrinsic_parameters=circuit(),
        selected_class_gain_spec=spec, selected_head_sha256="head", target_sha256="target", parameter_registry={})
    lock_file = put(tmp_path/"mock_contract_input.json", lock)
    code = ("import json,sys; from tools import advance_intrinsic_filtered_wang as a; "
            "l=json.load(open(sys.argv[1])); c={k:v for k,v in l['current_intrinsic_parameters'].items() if k not in a.DERIVED}; "
            "c.update(class_log_gain_v1=0.,class_log_gain_v2=.05); r=a.local.parameter_registry('3class','intrinsic',center=c); "
            "print(json.dumps(a._request({'path':sys.argv[1],'sha256':'lock'},l,r,[[.1,0,0,0]],[0],kind='contract_only',diagnostics={})))")
    result = subprocess.run([sys.executable,"-B","-c",code,lock_file["path"]], cwd=ROOT,
                            capture_output=True,text=True,timeout=30)
    assert result.returncode == 0, result.stderr
    envelope = json.loads(result.stdout)
    req = envelope["native_request"]
    assert set(req) == GPU.NATIVE_FIELDS and req["schema"] == NATIVE.REQUEST_SCHEMA
    assert envelope["schema"] == "filtered_wang_intrinsic_next_native_request_v1"
    assert NATIVE.validate_trials(req,circuit(),spec) == [0]
    assert req["trials"][0]["id"] == "reference-selected-head"
    assert not list(tmp_path.rglob("fit.ipynb"))


@pytest.fixture
def retained_case(selected_case):
    directory, lock, _, record = selected_case
    spec = SUPPORT.zero_gain_spec(3)
    record.update(id="reference-zero", repeat_ids=[0], class_gain_spec=spec, endpoints=lock["selected_R0_endpoints"])
    bank = GPU.checked(lock["selected_reference_bank"])
    bank["records"] = [record]
    # Both frozen independent class collectors are legitimate R1 producers.
    bank["source"] = GPU.pin(ROOT/"tools/filtered_wang_gpu.py")
    lock.update(mode=NATIVE.RETAINED_REFERENCE, selected_reference_repeat_ids=[0], selected_native_record_id="reference-zero",
        selected_reference_bank=put(directory/"retained_bank.json",bank), selected_R3_endpoints=None, selected_R3_reference_endpoints=None,
        selected_class_gain_spec=spec, selected_head_sha256=SUPPORT.digest(dict(base_bridge_sha256="mapping",class_gain_spec=spec)))
    qualification = dict(schema="filtered_wang_bridge_R3_independent_qualification_v1", mode=NATIVE.RETAINED_REFERENCE,
        qualified_for_intrinsic_search=True, retained_reference_after_bounded_no_gain=True, no_eligible_observed_class_gain=True,
        all_five_guard_review_performed=True, observed_qualified_repeatable_heads=[], closed_class_R1_round_count=2,
        actual_closed_class_R1_rounds=[dict(test_round=0),dict(test_round=1)], class_head_gain_claimed=False,
        bridge_R3_gain_claimed=False, bridge_stage_qualified=False, paired_uncertainty_review_passed=False, final_fit_accepted=False)
    lock["qualification"] = put(directory/"retained_qualification.json",qualification)
    return directory, lock, record


@pytest.mark.parametrize("repeats", [(0,), (0,1,2)])
def test_legitimate_retained_neutral_reference_allows_intrinsic_tiers(retained_case,repeats):
    directory, lock, record = retained_case
    assert GPU.selected_reference(put(directory/"retained_lock.json",lock))[2] == record
    req = request(repeats)
    for trial in req["trials"]:
        trial["class_gain_spec"] = SUPPORT.zero_gain_spec(3)
    assert NATIVE.validate_trials(req,circuit(),SUPPORT.zero_gain_spec(3),NATIVE.RETAINED_REFERENCE) == list(repeats)


def test_retained_mode_cannot_substitute_a_nonzero_head():
    req = request()
    with pytest.raises(ValueError,match="authenticated retained-reference"):
        NATIVE.validate_trials(req,circuit(),req["trials"][0]["class_gain_spec"],NATIVE.RETAINED_REFERENCE)


@pytest.mark.parametrize("field,value", [
    ("closed_class_R1_round_count",1), ("closed_class_R1_round_count",True),
    ("actual_closed_class_R1_rounds",[dict(test_round=0)]),
    ("no_eligible_observed_class_gain",False), ("observed_qualified_repeatable_heads",[dict(actual=True)]),
    ("all_five_guard_review_performed",False), ("qualified_for_intrinsic_search",False),
    ("class_head_gain_claimed",True), ("bridge_R3_gain_claimed",True),
    ("bridge_stage_qualified",True), ("paired_uncertainty_review_passed",True),
])
def test_retained_mode_requires_bounded_no_gain_without_improvement_claims(retained_case,field,value):
    directory,lock,_ = retained_case
    qualification = GPU.checked(lock["qualification"])
    qualification[field] = value
    lock["qualification"] = put(directory/"bad_retained_qualification.json",qualification)
    with pytest.raises(ValueError,match="two closed actual"):
        GPU.selected_reference(put(directory/"retained_lock.json",lock))


def test_retained_mode_cannot_invent_ancestral_r3(retained_case):
    directory,lock,_ = retained_case
    lock["selected_R3_endpoints"] = lock["selected_R0_endpoints"]
    with pytest.raises(ValueError,match="cannot claim R3"):
        GPU.selected_reference(put(directory/"retained_lock.json",lock))


def test_retained_r3_replays_r0_and_treats_other_repeats_as_fresh(retained_case):
    _,lock,_ = retained_case
    original = GPU.checked(lock["selected_R0_endpoints"])
    new_rows = original+[dict(index=i,repeat=r,fresh_marker=True) for r in (1,2) for i in range(540)]
    assert GPU.reference_endpoints_match(new_rows,lock,[0,1,2])
    new_rows[0] = dict(new_rows[0],index=999)
    assert not GPU.reference_endpoints_match(new_rows,lock,[0,1,2])
    _,source = GPU.collector_function()
    assert 'baseline_selected_replay_repeat_ids=[0] if bridge.get("mode", native.R3_REFERENCE) == native.RETAINED_REFERENCE' in source


def test_nonzero_r3_still_requires_all_selected_repeat_endpoints(selected_case):
    _,lock,_,_ = selected_case
    rows = GPU.checked(lock["selected_R3_endpoints"])
    assert GPU.reference_endpoints_match(rows,lock,[0,1,2])
    changed = list(rows)
    changed[-1] = dict(changed[-1],index=999)
    assert not GPU.reference_endpoints_match(changed,lock,[0,1,2])


@pytest.fixture
def cross_stage_cache_case(tmp_path):
    # Reuse the frozen verifier's exact-prefix fixture, adding only the stage
    # transition being tested. No cache bytes or real notebooks are produced.
    path = ROOT/"tests/test_adaptive_filtered_wang_gpu.py"
    spec = importlib.util.spec_from_file_location("frozen_cache_fixture",path)
    fixture_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture_module)
    ctx,_,bank,archive,audit,overlay,physical = fixture_module.cache_case.__wrapped__(tmp_path)
    request = ctx["request"]
    for field in GPU.adaptive.NATIVE_FIELDS-{"schema","trials"}:
        request.setdefault(field,"same_"+field)
    request.update(schema=NATIVE.REQUEST_SCHEMA,task="3class",phase="all",scope="filtered_DT3_C1_full_cohort_fit",
                   bridge_lock_sha256="lock",selected_head_sha256="head",selected_reference_bank_sha256="selected")
    parent = GPU.checked(bank["deployment"])
    parent["request"] = {k:v for k,v in request.items() if k in GPU.adaptive.NATIVE_FIELDS}
    parent["request"].update(schema="wang_accuracy_dt_native_requests_v1",scope="older_display_scope")
    bank["deployment"] = put(Path(bank["deployment"]["path"]),parent)
    bank_pin = put(tmp_path/"selected_parent_bank.json",bank)
    ctx.update(selected_reference_bank=bank_pin,bridge=dict(selected_head_sha256="head"),bridge_lock=dict(sha256="lock"))
    ctx["history_document"] = dict(rounds=[])
    return ctx,bank_pin,bank,archive,audit,overlay,physical


def test_cross_stage_cache_ignores_only_scope_and_preserves_all_physical_prefixes(cross_stage_cache_case):
    ctx,bank,_,_,audit,overlay,physical = cross_stage_cache_case
    manifest,_ = GPU.select_cache(ctx,"hmohammadi03",[bank["path"]],GPU.adaptive.physics_hashes(overlay),audit,SUPPORT)
    assert set(manifest["physical_prefixes"]) == {physical}
    names = {item["name"] for item in manifest["parents"][0]["files"]}
    assert any("control-0/verified.json" in name for name in names)
    assert any("runtime_arguments.readback.npz" in name for name in names)
    assert any(name.startswith("native/sessions/") for name in names)
    assert manifest["selected_head_sha256"] == "head"


@pytest.mark.parametrize("field", ["filtered_target_sha256","filtered_target_file_sha256","base_bridge_sha256",
                                  "base_evidence_sha256","baseline_bank_sha256","registration","paired_plan_sha256"])
def test_scope_exception_does_not_relax_input_target_or_plan_identity(cross_stage_cache_case,field):
    ctx,bank_pin,bank,_,audit,overlay,_ = cross_stage_cache_case
    parent = GPU.checked(bank["deployment"])
    parent["request"][field] = "different"
    bank["deployment"] = put(Path(bank["deployment"]["path"]),parent)
    current = put(Path(bank_pin["path"]),bank)
    ctx["selected_reference_bank"] = current
    with pytest.raises(ValueError,match="target, evidence, source plan or protocol"):
        GPU.select_cache(ctx,"hmohammadi03",[current["path"]],GPU.adaptive.physics_hashes(overlay),audit,SUPPORT)


def test_scope_exception_does_not_allow_cross_owner_cache(cross_stage_cache_case):
    ctx,bank,_,_,audit,overlay,_ = cross_stage_cache_case
    manifest,_ = GPU.select_cache(ctx,"barekati77",[bank["path"]],GPU.adaptive.physics_hashes(overlay),audit,SUPPORT)
    assert manifest["parents"] == [] and manifest["physical_prefixes"] == {}


@pytest.mark.parametrize("mode,bad_repeats", [(NATIVE.RETAINED_REFERENCE,[0,1,2]),(NATIVE.R3_REFERENCE,[0])])
def test_portable_identity_rejects_wrong_ancestral_reference_tier(mode,bad_repeats):
    req = request()
    req.update(bridge_lock_sha256="lock",selected_head_sha256="head",selected_reference_bank_sha256="bank")
    binding = dict(reference_mode=mode,selected_reference_repeat_ids=bad_repeats,reference_selected_physical_trial_identity="physical")
    with pytest.raises(ValueError,match="ancestral repeat tier"):
        NATIVE.identity_extra(req,binding)
