"""Offline provenance checks for sized Wang continuation preparation."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from tools import prepare_sized_wang_hosted_resume as resume
from tools.final_wang_kaggle_gpu import batch_identity, trial_identity
from tools.propose_final_wang_fit import bind, checked


def put(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return bind(path)


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """A synthetic receipt shape and archive, with no real outputs or optimizer costs."""
    task, ref = "3class", "example/t11-sized-test"
    geometry = dict(geometry_sha256="1"*64, total_neurons=3000, center={"synthetic":0})
    plan = []
    for repeat in range(10):
        pairs = [dict(index=i, expected_slot=i % 20, source_id=str(i), label=i % 3, noise_level=.92,
                      repeat=repeat, split="test_noisy") for i in range(540)]
        plan.append(dict(seed=101+repeat, repeat=repeat, batches=[pairs[i:i+20] for i in range(0,540,20)]))
    capsule = tmp_path/"test.bin"
    with ZipFile(capsule, "x") as bundle:
        bundle.writestr("paired_plan.json", json.dumps(dict(repeats=plan)))
    frozen = bind(capsule)
    notebook = tmp_path/"test.ipynb"
    put(notebook, dict(cells=[dict(cell_type="code", source=[
        'PAYLOAD = "test.bin"\n',
        f'PAYLOAD_SHA256 = "{frozen["sha256"]}"\n',
        'RESUME_FROM = ""\n', 'if RESUME_FROM and not output.exists():\n',
        '    copytree(old, output)\n'])]))
    item = dict(notebook=bind(notebook), input_capsule=frozen, geometry=dict(geometry, task=task),
                source_overlay_sha256={"sized_fit.json":"2"*64})
    handoff = put(tmp_path/"handoff.json", {"tasks":{task:item}})
    pin = dict(task=task, ref=ref, owner="example", dataset="example/input", version=1, handoff=handoff,
               manifest={"path":"unused in synthetic fixture"}, total_neurons=3000, geometry_sha256="1"*64,
               objective="3"*64, package_sha256="4"*64)
    monkeypatch.setattr(resume.observer, "load_pin", lambda *unused: pin)
    doc = dict(schema="vision_artifact_inventory_v1", job="sized-3class", account="example", ref=ref,
               version_number=1, session_status="COMPLETE", backup_complete=True, listing_stale=False,
               listing_source="exact_version_session_outputs", files=[])
    root = tmp_path/"artifact_backups"/"sized-3class"/sha256(ref.encode()).hexdigest()[:12]/"v1"
    root.mkdir(parents=True)
    doc["local_directory"] = str(root)
    terminal = tmp_path/"terminal_receipt.json"

    def add(name, value):
        local = root/f"backup-{len(doc['files'])}.json"
        record = put(local, value)
        doc["files"].append(dict(name=name, local_path=record["path"], sha256=record["sha256"],
                                 downloaded_bytes=local.stat().st_size, currently_published=True,
                                 backup_status="verified"))
        return record

    identity = add(resume.IDENTITY, dict(task=task, package_sha256=pin["package_sha256"],
        objective=pin["objective"], total_neurons=pin["total_neurons"], geometry_sha256=pin["geometry_sha256"],
        sized_fit_sha256=item["source_overlay_sha256"]["sized_fit.json"], center=geometry["center"]))
    identity_digest = trial_identity(geometry["center"], geometry)
    stem = f"wang_fit/native/trials/{identity_digest}/repeat-00/batch-0000/"
    attempt = "attempt-"+32*"a"+"/"
    activity = add(stem+attempt+"activity.npz", {"synthetic": "opaque custody test"})
    arguments = add(stem+attempt+"runtime_arguments.json", {"synthetic": "opaque custody test"})
    proof_key = batch_identity("data", plan[0]["batches"][0], geometry["center"], 101, list(range(20)), geometry)
    add(stem+"verified.json", dict(key=proof_key, activity=attempt+"activity.npz",
        activity_sha256=activity["sha256"], argument_receipt_sha256=arguments["sha256"],
        total_neurons=3000, geometry_sha256=geometry["geometry_sha256"], native_start=1, native_end=2))
    add(resume.PAUSE, {"status":"session_checkpoint_saved"})
    add(resume.PROGRESS, {"status":"paused_checkpoint", "task":task, "total_neurons":3000})

    def seal():
        doc.update(downloaded_files=len(doc["files"]), available_files=len(doc["files"]))
        names = json.dumps(doc).encode()
        archive = tmp_path/f"terminal_inventory_{sha256(names).hexdigest()}.json"
        archive.write_bytes(names)
        return put(terminal, dict(schema=resume.observer.TERMINAL_SCHEMA, pin=pin,
            remote_terminal_status=doc["session_status"], inventory=bind(archive), artifacts_complete=True,
            file_count=len(doc["files"]), checkpoint=dict(identity=identity, optimizer=None, sized_center=None,
                                                          native_progress_present=True)))
    seal()
    return terminal, notebook, add, seal, doc


def test_partial_sized_center_resume_pins_source_and_changes_only_resume_line(tmp_path, saved):
    terminal, notebook, *_ = saved
    result = resume.prepare(terminal, tmp_path/"resume")
    record = checked(result)
    new = Path(record["notebook"]["path"]).read_bytes()
    old = notebook.read_bytes()
    before = json.dumps('RESUME_FROM = ""')[1:-1].encode()
    after = json.dumps(f'RESUME_FROM = "{record["resume_from"]}"')[1:-1].encode()
    mount_only = old.replace(before, after, 1)
    assert new != mount_only and b"_sized_verify_mount(RESUME_FROM" in new
    attestation = record["mounted_parent_attestation"]
    assert attestation["file_count"] == 6 and attestation["total_bytes"] > 0
    assert record["required_checkpoint_attachment"] == dict(
        ref="example/t11-sized-test", version=1, owner="example", is_private=True)
    assert record["optimizer_checkpoint"] is None and record["verified_center_batches"] == 1
    assert resume.validate_prepared(result["path"])[0] == result

    # Earlier mount-only preparations must remain readable.
    record.pop("mounted_parent_attestation")
    Path(record["notebook"]["path"]).write_bytes(mount_only)
    record["notebook"] = bind(record["notebook"]["path"])
    record["notebook_fingerprint"] = resume.notebook_fingerprint(mount_only.decode("utf-8"))
    legacy = put(Path(result["path"]), record)
    assert resume.validate_prepared(legacy["path"])[0] == legacy


@pytest.mark.parametrize("closed", ["wang_fit/center_refusal.json", "wang_fit/final_result.json"])
def test_closed_outcome_never_generates_continuation(tmp_path, saved, closed):
    terminal, _, add, seal, _ = saved
    add(closed, {"closed":True})
    seal()
    with pytest.raises(ValueError, match="Accepted fits and scientific refusals"):
        resume.prepare(terminal, tmp_path/"must_not_exist")
    assert not (tmp_path/"must_not_exist").exists()


def test_missing_pause_and_incomplete_custody_refused(tmp_path, saved):
    terminal, _, _, seal, doc = saved
    doc["files"] = [r for r in doc["files"] if r["name"] != resume.PAUSE]
    seal()
    with pytest.raises(ValueError, match="explicit resumable pause"):
        resume.prepare(terminal, tmp_path/"must_not_exist")
    doc["listing_stale"] = True
    seal()
    with pytest.raises(ValueError, match="inventory is incomplete"):
        resume.prepare(terminal, tmp_path/"must_not_exist")
    assert not (tmp_path/"must_not_exist").exists()



def test_optimizer_checkpoint_cannot_change_sized_center_specification(tmp_path):
    center = {"synthetic_center_only":1}
    candidate = {"synthetic_candidate_only":2}
    identity = {"center":center}
    pin = {"task":"3class", "package_sha256":"7"*64}
    baseline = {"reference_acceptance_thresholds_met":False}
    first = {"synthetic_reference_R1":True}
    guide = {"synthetic_guide":.25}
    center_path, ckpt_path = tmp_path/"c.json", tmp_path/"s.json"
    put(center_path, dict(schema="sized_wang_measured_reference_v1", identity=identity,
        same_sized_geometry=True, repeat_ids=list(range(10)), native_paths=5400,
        reference_R10=baseline, reference_R1=first, repeat_variability_guide=guide))
    spec = resume.prior.digest(dict(task=pin["task"], incarnation=pin["package_sha256"], center=center,
        initial=[dict(parameters=center, score=first)], baseline_R10=baseline, guide=guide,
        reservations=[], nominal_observations=[dict(parameters=center, passed=True)], archived_R3_resolved=[]))
    pending = dict(parameters=candidate, repeat_ids=[0])
    checkpoint = dict(schema=resume.optimization.SCHEMA, task=pin["task"], incarnation=pin["package_sha256"],
        final=None, specification=spec, pending=pending, waves=[dict(number=1, proposals=[candidate], records=[])],
        R3=[], R10_attempts=[])
    put(ckpt_path, checkpoint)
    archive = SimpleNamespace(path=tmp_path/"unused.json", verified={
        resume.CENTER:center_path, resume.OPTIMIZER:ckpt_path})
    assert resume.saved_optimizer(archive, pin, identity) == pending
    put(ckpt_path, dict(checkpoint, specification="wrong"))
    with pytest.raises(ValueError, match="Optimizer specification differs"):
        resume.saved_optimizer(archive, pin, identity)
