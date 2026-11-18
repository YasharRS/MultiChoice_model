"""Future-only guards; no GPU, remote call, backup or current-source mutation."""
import ast
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]
APPROVED = ROOT.parent / "Multichoice_goal38_approved_c119e37"


def load(name):
    path = ROOT / "tools" / name
    spec = importlib.util.spec_from_file_location("test_"+path.stem, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


ADAPTIVE = load("adaptive_filtered_wang_gpu.py")
SUPPORT = load("filtered_wang_native.py")


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return ADAPTIVE.pin(path)


@pytest.fixture
def history_case(tmp_path):
    task = "3class"
    target = put(tmp_path/"target.json", dict(task=task, target_sha256="a"*64, images=540))
    base = dict(sensory=dict(mapping_sha256="b"*64, evidence_sha256="c"*64),
                geometry=dict(geometry_sha256="e"*64), native_protocol=dict(protocol_sha256="f"*64))
    registration = put(tmp_path/"registration.json", dict(tasks={task: base}))
    baseline = put(tmp_path/"baseline.json", dict(registration=registration, paired_plan=dict(sha256="d"*64), parameters={"x": 1.}))
    lock = put(tmp_path/"lock.json", dict(schema="filtered_DT3_C1_reference_and_clock_lock_v1",
        native_bank=baseline, intrinsic_parameters={"x": 1.}, target=target, DT_slope=1.,
        DT_offset_s=.5, offset_frozen_for_all_candidates=True, fitted_DT_regression=False, fitted_probabilistic_choice_readout=False))
    scope = "filtered_DT3_C1_full_cohort_fit"
    prepared = put(tmp_path/"prepared.json", dict(schema="filtered_DT3_C1_native_fitting_run_v1", scope=scope,
        accepted=False, raw_human_upload_allowed=False, tasks={task: dict(target=target, reference_lock=lock)}))
    request = dict(schema="wang_accuracy_dt_native_requests_v1", task=task, phase="all", registration=registration,
        paired_plan_sha256="d"*64, filtered_target_sha256="a"*64, filtered_target_file_sha256=target["sha256"],
        base_bridge_sha256="b"*64, base_evidence_sha256="c"*64, baseline_bank_sha256=baseline["sha256"], scope="test")
    request["trials"] = [dict(id="reference-zero" if i == 0 else "candidate", parameters={"x": 1.},
        repeat_ids=[0, 1, 2], threshold_hz=25., thresholds_hz=[25.],
        class_gain_spec=SUPPORT.gain_spec(v, 3)) for i, v in enumerate(([0., 0.], [.05, 0.]))]
    envelope = dict(schema="filtered_wang_next_native_request_v1", task=task, actual_native_measurements_required=True,
        accepted=False, final_identity_locked=False, remote_submissions=0, target_sha256="a"*64,
        native_request=request, diagnostics={"must_remain_local": 123}, scope=scope)
    next_pin = put(tmp_path/"next_request.json", envelope)
    identity = dict(task=task, phase="all", full_images=540, geometry_sha256="e"*64, protocol_sha256="f"*64,
                    package_sha256="1"*64, request_sha256=hashlib.sha256(ADAPTIVE.encoded(request)).hexdigest())
    inventory = put(tmp_path/"inventory.json", dict(status="backed_up", session_status="COMPLETE", backup_complete=True,
        ref="owner/job", version_number=1))
    deployment = put(tmp_path/"deployment.json", dict(job=dict(kernel_slug="owner/job"), submission=dict(version_number=1),
        package_sha256="1"*64, request_content_sha256=identity["request_sha256"], request=request))
    validation = put(tmp_path/"validation.json", dict(schema="filtered_wang_trial_native_validation_v1", trial="reference-zero",
        physical_trial_identity="3"*64, source_identity=identity, inventory=inventory, synthetic=False, fantasy=False,
        **{name:True for name in ["kinetic_and_dual_gpu_replay_passed", "runtime_schedule_and_parameters_verified",
        "strict_25_hz_redecoded", "seed_slot_and_full_coverage_verified", "baseline_replay_passed", "actual_native_execution"]}))
    endpoints = put(tmp_path/"endpoints.json", [dict(index=i, repeat=0, geometry_sha256="e"*64,
        native_protocol_sha256="f"*64, total_neurons=3000) for i in range(540)])
    bankrecord = dict(id="reference-zero", task=task, repeat_ids=[0], native_controls_eligible=True,
        class_gain_spec=SUPPORT.zero_gain_spec(3), intrinsic_parameters={"x":1.}, endpoints=endpoints,
        filtered_target_sha256="a"*64, geometry_sha256="e"*64, protocol_sha256="f"*64, base_bridge_sha256="b"*64,
        native_validation=validation, native_validation_sha256=validation["sha256"], physical_trial_identity="3"*64)
    native = put(tmp_path/"verified_bank.json", dict(schema="filtered_wang_verified_class_gain_bank_v1",
        status="independently_verified_native_bank", baseline_replay_passed=True, raw_human_outcomes_used=False,
        baseline_bank=baseline, source=ADAPTIVE.pin(ROOT/"tools/filtered_wang_gpu.py"), records=[bankrecord],
        source_identity=identity, inventory=inventory, deployment=deployment))
    score = put(tmp_path/"score.json", dict(schema="filtered_wang_accuracy_DT_native_score_v1", actual_native_objective=True,
        complete_coverage=True, paired_reference_verified=True, confidence_scored=False, task=task, target_sha256="a"*64,
        repeats=[0], DT_offset_s=.5, native_paths=540, coverage=dict(expected_paths=540, observed_paths=540, images_per_repeat={"0":540})))
    metadata = dict(schema="native_targeted_wang_measurement_v1", actual_native_measurement=True, native_validated=True,
        native_controls_eligible=True, synthetic=False, fantasy=False, task=task, scope=scope, target_sha256="a"*64,
        geometry_sha256="e"*64, protocol_sha256="f"*64, bridge_sha256="b"*64, neurons=3000,
        stimulus_duration_ms=500., threshold_hz=25., repeat_ids=[0], residual_normalization="registered_margins",
        native_validation_sha256=validation["sha256"])
    history = dict(schema="filtered_wang_actual_native_history_v1", task=task, accepted=False, target_sha256="a"*64, scope=scope,
        rounds=[dict(native_bank=native)], prepared_run=prepared, next_request=next_pin,
        records=[dict(id="reference-zero", metadata=metadata, repeat_ids=[0], class_gain_spec=SUPPORT.zero_gain_spec(3),
                      native_bank=native, native_validation=validation, endpoints=endpoints, score=score)])
    history_pin = put(tmp_path/"history.json", history)
    return tmp_path, prepared, next_pin, history_pin, request, history


def check_context(case):
    _, prepared, nxt, history, _, _ = case
    return ADAPTIVE.context(prepared["path"], nxt["path"], history["path"], SUPPORT)


def rewrite_next(case, mutate):
    directory, _, nxt, history_pin, _, history = case
    doc = ADAPTIVE.read(nxt["path"])
    mutate(doc)
    history["next_request"] = put(Path(nxt["path"]), doc)
    put(Path(history_pin["path"]), history)


def test_matched_r3_request_preserved_exactly(history_case):
    ctx = check_context(history_case)
    assert ctx["request"] == history_case[4]
    assert ctx["request"]["trials"][0]["repeat_ids"] == [0, 1, 2]
    assert "diagnostics" not in ctx["request"]


@pytest.mark.parametrize("mutation", [
    lambda x: x["native_request"].update(filtered_target_sha256="e"*64),
    lambda x: x["native_request"]["trials"][1].update(repeat_ids=[0]),
    lambda x: x["native_request"]["trials"][1].update(parameters={"x": 2.}),
    lambda x: x["native_request"].update(human_target_values=[1., 2.]),
    lambda x: x["native_request"]["trials"][1].update(class_gain_spec=SUPPORT.zero_gain_spec(3)),
])
def test_request_rejects_identity_tier_physics_and_target_leaks(history_case, mutation):
    rewrite_next(history_case, mutation)
    with pytest.raises(ValueError):
        check_context(history_case)


def test_unmeasured_history_cannot_authorize_prepare(history_case):
    history_case[5]["records"][0]["metadata"]["actual_native_measurement"] = False
    put(Path(history_case[3]["path"]), history_case[5])
    with pytest.raises(ValueError, match="Predictions"):
        check_context(history_case)


@pytest.mark.parametrize("field,value", [
    ("native_controls_eligible", False), ("task", "4class"), ("target_sha256", "9"*64),
    ("scope", "old_scope"), ("neurons", 2000), ("repeat_ids", [0, 1, 2]),
])
def test_history_rejects_mismatched_native_support(history_case, field, value):
    history_case[5]["records"][0]["metadata"][field] = value
    put(Path(history_case[3]["path"]), history_case[5])
    with pytest.raises(ValueError, match="metadata"):
        check_context(history_case)


def test_history_rejects_incomplete_or_unpaired_score(history_case):
    record = history_case[5]["records"][0]
    score = ADAPTIVE.checked(record["score"])
    score["coverage"]["observed_paths"] = 539
    record["score"] = put(Path(record["score"]["path"]), score)
    put(Path(history_case[3]["path"]), history_case[5])
    with pytest.raises(ValueError, match="paired score"):
        check_context(history_case)


def test_history_rejects_hashable_arbitrary_validation(history_case):
    record = history_case[5]["records"][0]
    validation_pin = put(Path(record["native_validation"]["path"]), dict(arbitrary=True))
    bank = ADAPTIVE.checked(record["native_bank"])
    bank["records"][0].update(native_validation=validation_pin, native_validation_sha256=validation_pin["sha256"])
    bank_pin = put(Path(record["native_bank"]["path"]), bank)
    record.update(native_validation=validation_pin, native_bank=bank_pin)
    record["metadata"]["native_validation_sha256"] = validation_pin["sha256"]
    history_case[5]["rounds"][0]["native_bank"] = bank_pin
    put(Path(history_case[3]["path"]), history_case[5])
    with pytest.raises(ValueError, match="native validation"):
        check_context(history_case)


def test_current_sources_remain_pinned_and_telemetry_is_diagnostic_only():
    for name, digest in ADAPTIVE.FROZEN.items():
        assert ADAPTIVE.sha(ROOT/"tools"/name) == digest
    frozen_worker = SUPPORT.worker_overlay((APPROVED/"tools/final_wang_kaggle_gpu.py").read_text())
    instrumented = ADAPTIVE.telemetry_overlay(frozen_worker)
    assert instrumented.replace(ADAPTIVE.TELEMETRY, "") == frozen_worker
    original_ast, new_ast = ast.parse(frozen_worker), ast.parse(instrumented)
    original_functions = {n.name: ast.dump(n) for n in original_ast.body if isinstance(n, ast.FunctionDef)}
    new_functions = {n.name: ast.dump(n) for n in new_ast.body if isinstance(n, ast.FunctionDef)}
    assert original_functions == new_functions  # All worker/equation functions identical.


def test_collector_adapts_r3_and_separates_reused_cost():
    function, source = ADAPTIVE.collector_function()
    assert callable(function)
    assert 'seeds = {plan["repeats"][r]["seed"] for r in repeats}' in source
    assert 'if name in cached_members:' in source
    assert 'reused_native_device_seconds +=' in source
    assert '[r for r in rows if r["repeat"] == 0]' in source
    assert 'repeat_ids=list(repeats)' in source


def entry_namespace():
    path = ROOT/"tools/adaptive_filtered_wang_hosted_entry.py"
    tree = ast.parse(path.read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    namespace = dict(csv=__import__("csv"), datetime=datetime, timezone=timezone, io=__import__("io"),
        json=json, Path=Path, time=time, require=ADAPTIVE.require, read=ADAPTIVE.read, sha=ADAPTIVE.sha,
        validate_gain_spec=SUPPORT.validate_gain_spec, zero_gain_spec=SUPPORT.zero_gain_spec)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def test_timestamped_gpu_sample_uses_existing_freshness_validator():
    namespace = entry_namespace()
    sys.path.insert(0, str(APPROVED))
    from tools.vision_gpu_telemetry import validate_telemetry
    stamp = datetime(2026, 11, 18, tzinfo=timezone.utc)
    binding = dict(ref="owner/exact-job", version_number=1)
    sample = namespace["gpu_payload"](binding, "0, Tesla T4, 0, 120\n1, Tesla T4, 37, 700\n", measured_at=stamp.isoformat())
    job, saved = dict(kernel_slug=binding["ref"]), dict(ref=binding["ref"], version_number=1)
    assert validate_telemetry(sample, job, saved, now=stamp)["available"] is True
    assert validate_telemetry(sample, job, saved, now=stamp+timedelta(seconds=91))["status"] == "stale"
    assert validate_telemetry(sample, dict(kernel_slug="other/job"), saved, now=stamp)["identity_validated"] is False


def test_progress_does_not_relabel_cache_as_fresh_work(tmp_path):
    namespace = entry_namespace()
    native = tmp_path/"native"
    for i in range(3):
        put(native/f"trials/a/repeat-00/batch-{i:04d}/verified.json", {})
    payload = namespace["progress_payload"](dict(ref="o/j", version_number=1, task="3class",
        cached_data_batches=2, total_data_batches=9), native)
    assert payload["batches_done"] == 3
    assert payload["fresh_data_batches_done"] == 1
    assert payload["native_acceptance_verified"] is False


def test_r3_opens_every_fresh_seed_pair_before_measurement(tmp_path):
    namespace = entry_namespace()
    code, output = tmp_path/"code", tmp_path/"output"
    plan_pin = put(code/"paired_plan.json", {"fixture": True})
    parameters = {"fixed": 1.}
    trials = [dict(id="reference-zero" if i == 0 else "candidate", parameters=parameters, repeat_ids=[0, 1, 2],
        thresholds_hz=[25.], class_gain_spec=SUPPORT.gain_spec(v, 3)) for i, v in enumerate(([0., 0.], [.05, 0.]))]
    request_pin = put(code/"accuracy_dt_native_request.json", dict(schema="wang_accuracy_dt_native_requests_v1",
        task="3class", phase="all", paired_plan_sha256=plan_pin["sha256"], trials=trials))
    put(code/"base_job.json", dict(tasks=["3class"]))
    put(code/"adaptive_execution_binding.json", dict(schema="adaptive_filtered_wang_execution_binding_v1",
        task="3class", ref="o/j", version_number=1, native_request_sha256=request_pin["sha256"],
        cache_manifest_sha256=None, cached_data_batches=0, total_data_batches=162))
    events = []
    class Native:
        def __init__(self, _code, root, _deadline):
            self.plan = dict(repeats=[dict(seed=i+101) for i in range(3)])
            self.work = root/"sessions/fresh"
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def _pair(self, seed):
            events.append(("pair", seed))
            put(self.work/str(seed)/"replay/approved.json", dict(fixture=True))
        def run_stage(self, _parameters, repeats, *_):
            events.append(("measure", list(repeats)))
            return dict(readouts={"25.0": dict(native_controls_eligible=True)})
    namespace.update(StagedNativeRunner=Native, native_geometry=lambda *_: dict(geometry_sha256="g"*64),
        protocol_for_job=lambda *_: dict(threshold_hz=25., protocol_sha256="p"*64),
        write=lambda p, v: put(p, v))
    namespace["run"](code, output, deadline=time.monotonic()+600, package_sha256="x"*64)
    assert events[:3] == [("pair", 101), ("pair", 102), ("pair", 103)]
    assert events[3:] == [("measure", [0, 1, 2]), ("measure", [0, 1, 2])]
    assert len(ADAPTIVE.read(output/"fresh_technical_gate_receipt.json")["sessions"]) == 3


def test_storage_reserves_active_forecast_and_does_not_admit_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(ADAPTIVE.shutil, "disk_usage", lambda _: types.SimpleNamespace(free=800*2**20))
    result = ADAPTIVE.storage_forecast(tmp_path, [])
    assert result["active_remaining_forecast_bytes"] == 160*2**20
    assert result["future_execution_admitted"] is False
    monkeypatch.setattr(ADAPTIVE.shutil, "disk_usage", lambda _: types.SimpleNamespace(free=600*2**20))
    with pytest.raises(ValueError, match="reserve"):
        ADAPTIVE.storage_forecast(tmp_path, [])


@pytest.fixture
def cache_case(tmp_path):
    sys.path.insert(0, str(APPROVED))
    from behavioral.research.roshan_native_protocol import make_protocol
    from behavioral.research.wang_accuracy_dt_stage import activity_identity
    protocol = make_protocol(positive_control="preferred_240_hz_rivals_40_hz")
    geometry = dict(geometry_sha256="1"*64)
    plan = dict(phase_manifest_sha256="2"*64, repeats=[dict(batches=[[]])])
    plan_pin = put(tmp_path/"plan.json", plan)
    zero, candidate = SUPPORT.zero_gain_spec(3), SUPPORT.gain_spec([.05, 0.], 3)
    trials = [dict(parameters={"fixed": 1.}, class_gain_spec=x) for x in [zero, candidate]]
    request = dict(trials=trials, filtered_target_sha256="3"*64, base_bridge_sha256="4"*64, baseline_bank_sha256="5"*64)
    ctx = dict(request=request, baseline=dict(paired_plan=plan_pin), task="3class",
        base=dict(geometry=geometry, native_protocol=protocol, capsule=dict(sha256="6"*64)))
    physical = SUPPORT.gain_identity(activity_identity(trials[0]["parameters"], geometry, protocol, plan["phase_manifest_sha256"]), zero)
    prefix = f"wang_fit/native/trials/{physical}/repeat-00/"
    names = [prefix+"batch-0000/verified.json", prefix+"control-0/verified.json", prefix+"control-1/verified.json",
             prefix+"batch-0000/attempt-x/runtime_arguments.readback.npz", "wang_fit/native/sessions/s0/proof.json",
             "wang_fit/native/trials/not-requested/repeat-00/batch-0000/verified.json"]
    files = {name: dict(currently_published=True, backup_status="downloaded", downloaded_bytes=12, sha256="7"*64) for name in names}
    archive = types.SimpleNamespace(verified=dict.fromkeys(names), files=files)
    overlay = {name: b"same frozen numerical source" for name in ADAPTIVE.PHYSICS}
    deployment = put(tmp_path/"parent/deployment.json", dict(job=dict(account="hmohammadi03", kernel_slug="hmohammadi03/parent", job="parent"),
        status="exact_private_v1", submission=dict(version_number=1), original_payload=dict(sha256="6"*64),
        request=request, plan=plan_pin, source_fingerprint="8"*64))
    put(tmp_path/"parent/official_start_attestation.json", dict(ref="hmohammadi03/parent", version_number=1,
        is_private=True, machine_shape="NvidiaTeslaT4", source_fingerprint="8"*64))
    validation = put(tmp_path/"validation.json", {k: True for k in ["kinetic_and_dual_gpu_replay_passed",
        "runtime_schedule_and_parameters_verified", "strict_25_hz_redecoded", "seed_slot_and_full_coverage_verified",
        "baseline_replay_passed", "actual_native_execution"]})
    endpoints = put(tmp_path/"endpoints.json", [dict(index=i, repeat=0) for i in range(540)])
    source = tmp_path/"collector.py"
    source.write_text("# Python source is hashed, never parsed as JSON\n", encoding="utf-8")
    bank = dict(schema="filtered_wang_verified_class_gain_bank_v1", status="independently_verified_native_bank",
        baseline_replay_passed=True, baseline_bank=dict(sha256="5"*64), source=ADAPTIVE.pin(source), deployment=deployment,
        inventory=dict(path="unused-by-mock"), records=[dict(physical_trial_identity=physical, class_gain_spec=zero,
        intrinsic_parameters=trials[0]["parameters"], repeat_ids=[0], geometry_sha256="1"*64,
        protocol_sha256=protocol["protocol_sha256"], filtered_target_sha256="3"*64, base_bridge_sha256="4"*64,
        native_controls_eligible=True, native_validation=validation, endpoints=endpoints)])
    bank_pin = put(tmp_path/"bank.json", bank)
    ctx["history_document"] = dict(rounds=[dict(native_bank=bank_pin)])
    audit = types.SimpleNamespace(verified_uploaded_overlay=lambda _: overlay, complete_inventory=lambda *_: (archive, None))
    return ctx, bank_pin, bank, archive, audit, overlay, physical


def test_cache_reuses_only_full_gain_bound_r0_and_preserves_readbacks(cache_case):
    ctx, bank_pin, _, _, audit, overlay, physical = cache_case
    manifest, ancestry = ADAPTIVE.select_cache(ctx, "hmohammadi03", [bank_pin["path"]], ADAPTIVE.physics_hashes(overlay), audit, SUPPORT)
    assert set(manifest["physical_prefixes"]) == {physical}
    names = {x["name"] for x in manifest["parents"][0]["files"]}
    assert any("control-0/verified.json" in x for x in names)
    assert any("runtime_arguments.readback.npz" in x for x in names)
    assert any(x.startswith("native/sessions/") for x in names)
    assert not any("not-requested" in x for x in names)
    assert ancestry[0]["bank"] == bank_pin


def test_cache_refuses_missing_gain_bound_controls(cache_case):
    ctx, bank_pin, _, archive, audit, overlay, physical = cache_case
    del archive.verified[f"wang_fit/native/trials/{physical}/repeat-00/control-1/verified.json"]
    with pytest.raises(ValueError, match="gain-bound control"):
        ADAPTIVE.select_cache(ctx, "hmohammadi03", [bank_pin["path"]], ADAPTIVE.physics_hashes(overlay), audit, SUPPORT)


def test_cache_rejects_changed_class_spec_even_when_physical_id_claim_matches(cache_case):
    ctx, bank_pin, bank, _, audit, overlay, _ = cache_case
    bank["records"][0]["class_gain_spec"] = SUPPORT.gain_spec([.05, 0.], 3)
    replacement = put(Path(bank_pin["path"]), bank)
    ctx["history_document"]["rounds"][0]["native_bank"] = replacement
    with pytest.raises(ValueError, match="physical identity"):
        ADAPTIVE.select_cache(ctx, "hmohammadi03", [bank_pin["path"]], ADAPTIVE.physics_hashes(overlay), audit, SUPPORT)


def test_cache_does_not_attach_other_owner_outputs(cache_case):
    ctx, bank_pin, _, _, audit, overlay, _ = cache_case
    manifest, _ = ADAPTIVE.select_cache(ctx, "barekati77", [bank_pin["path"]], ADAPTIVE.physics_hashes(overlay), audit, SUPPORT)
    assert manifest["parents"] == []
    assert manifest["physical_prefixes"] == {}


@pytest.mark.parametrize("account,profile", list(ADAPTIVE.ACCOUNTS.items()))
def test_all_registered_accounts_use_isolated_profile_mapping(account, profile):
    auth = ADAPTIVE.account_identity(account)
    assert auth["account"] == account
    assert auth["profile"] == profile
    assert auth.get("credential_store") == ("os_keychain" if account == "hmohammadi03" else None)


def test_unregistered_account_rejected():
    with pytest.raises(ValueError, match="registered"):
        ADAPTIVE.account_identity("not-a-registered-owner")


@pytest.fixture
def fresh_gate_case(tmp_path):
    # Repeated W0 physical seeds are legitimate; bind each declared row to
    # the actual seed in its approved fresh session rather than row count.
    plan = put(tmp_path/"plan.json", dict(repeats=[dict(seed=101), dict(seed=101), dict(seed=202)]))
    sealed = dict(job=dict(kernel_slug="owner/future"), request_content_sha256="a"*64,
        plan=plan, request=dict(trials=[dict(repeat_ids=[0, 1, 2])]))
    binding = dict(ref="owner/future", version_number=1, native_request_sha256="a"*64, cache_manifest_sha256=None)
    uploaded = {"adaptive_execution_binding.json": ADAPTIVE.encoded(binding),
        "tools/adaptive_filtered_wang_hosted_entry.py": (ROOT/"tools/adaptive_filtered_wang_hosted_entry.py").read_bytes()}
    files, verified, rows = {}, {}, []
    for seed in [101, 101, 202]:
        relative = f"native/sessions/{'b'*32}/{seed}/replay/approved.json"
        path = tmp_path/relative
        receipt = put(path, dict(seed=seed))
        name = "wang_fit/"+relative
        files[name], verified[name] = dict(sha256=receipt["sha256"]), path
        rows.append(dict(seed=seed, approval=relative, sha256=receipt["sha256"]))
    fresh = dict(schema="adaptive_filtered_wang_fresh_gates_v1", request_sha256="a"*64,
        ref="owner/future", version_number=1, sessions=rows)
    fresh_path = tmp_path/"fresh.json"
    put(fresh_path, fresh)
    verified["wang_fit/fresh_technical_gate_receipt.json"] = fresh_path
    return sealed, uploaded, types.SimpleNamespace(verified=verified, files=files), fresh


def test_fresh_gate_allows_shared_physical_seeds(fresh_gate_case):
    sealed, uploaded, archive, _ = fresh_gate_case
    assert ADAPTIVE._check_collected_package(sealed, uploaded, archive) == set()


def test_fresh_gate_rejects_mislabeled_approval_seed(fresh_gate_case):
    sealed, uploaded, archive, fresh = fresh_gate_case
    row = fresh["sessions"][-1]
    path = archive.verified["wang_fit/"+row["approval"]]
    replacement = put(path, dict(seed=101))
    row["sha256"] = replacement["sha256"]
    archive.files["wang_fit/"+row["approval"]]["sha256"] = replacement["sha256"]
    put(archive.verified["wang_fit/fresh_technical_gate_receipt.json"], fresh)
    with pytest.raises(ValueError, match="another physical seed"):
        ADAPTIVE._check_collected_package(sealed, uploaded, archive)


def test_fresh_gate_rejects_incorrect_seed_path(fresh_gate_case):
    sealed, uploaded, archive, fresh = fresh_gate_case
    row = fresh["sessions"][-1]
    original = "wang_fit/"+row["approval"]
    row["approval"] = row["approval"].replace("/202/", "/999/")
    archive.files["wang_fit/"+row["approval"]] = archive.files[original]
    archive.verified["wang_fit/"+row["approval"]] = archive.verified[original]
    put(archive.verified["wang_fit/fresh_technical_gate_receipt.json"], fresh)
    with pytest.raises(ValueError, match="seed/session path"):
        ADAPTIVE._check_collected_package(sealed, uploaded, archive)


def test_future_storage_counts_restored_cache_backup_once_per_logical_path():
    member = dict(name="native/sessions/proof", bytes=1000, sha256="a"*64)
    cache = dict(physical_prefixes={"zero":{}, "candidate":{}}, parents=[dict(files=[member]), dict(files=[member])])
    forecast = ADAPTIVE.future_output_forecast("3class", 2, [0, 1, 2], cache)
    assert forecast["imported_cache_output_bytes"] == 1000
    assert forecast["total_output_forecast_bytes"] == forecast["fresh_output_forecast_bytes"]+1000
    assert forecast["cross_job_local_payload_deduplication_assumed"] is False
