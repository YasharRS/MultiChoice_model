"""Exact version and source custody for resumed sized Wang notebook pins."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from tools import watch_sized_wang_hosted as watch


TASK = "3class"
OWNER = "sandbox"
REF = "sandbox/first"
DATA = {"ref":"sandbox/test-data", "version":1, "is_private":True}


def put(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return watch.bind(path)


@pytest.fixture
def chain(tmp_path):
    original = tmp_path/"original.ipynb"
    capsule = put(tmp_path/"test.bin", {"synthetic":True})
    source = put(original, {"cells":[{"cell_type":"code", "source":[
        'PAYLOAD = "test.bin"\n', f'PAYLOAD_SHA256 = "{capsule["sha256"]}"\n', 'RESUME_FROM = ""\n',
        'if RESUME_FROM and not output.exists():\n', '    copytree(old, output)\n']}]})
    geometry = dict(schema="sized_wang_native_geometry_v1", task=TASK, total_neurons=3000, center={"sample":1})
    geometry["geometry_sha256"] = sha256(json.dumps(geometry, sort_keys=True, allow_nan=False).encode()).hexdigest()
    size_file = "1"*64
    handoff = put(tmp_path/"handoff.json", dict(schema="sized_wang_full_fit_handoff_v1", objective={"sha256":"2"*64},
        tasks={TASK:dict(notebook=source, input_capsule=capsule, geometry=geometry, input_dataset=DATA,
                         incarnation="3"*64, source_overlay_sha256={"sized_fit.json":size_file})}))
    entry = dict(ref=REF, owner=OWNER, profile=OWNER, version=1, private_gpu=True, dataset=DATA,
                 source_fingerprint=watch.notebook_fingerprint(original.read_text(encoding="utf-8")))
    base = put(tmp_path/"original_pin.json", dict(schema=watch.MANIFEST_SCHEMA, handoff=handoff, pins={TASK:entry}))
    parent = watch.load_pin(base["path"], TASK)

    def prepare(pin, label, *, attested=False):
        root = tmp_path/label
        files = []
        def artifact(name, data):
            record = put(root/f"local-{len(files)}.json", data)
            files.append(dict(name=name, local_path=record["path"], currently_published=True,
                backup_status="verified", sha256=record["sha256"], downloaded_bytes=Path(record["path"]).stat().st_size))
            return record
        identity = artifact("wang_fit/source_identity.json", dict(task=TASK, package_sha256=pin["package_sha256"],
            objective=pin["objective"], total_neurons=3000, geometry_sha256=geometry["geometry_sha256"],
            sized_fit_sha256=size_file, center=geometry["center"]))
        pause = artifact("wang_fit/paused_checkpoint.json", {"status":"session_checkpoint_saved"})
        progress = artifact("wang_fit/progress.json", {"status":"paused_checkpoint", "task":TASK, "total_neurons":3000})
        # Synthetic path only. No scientific acceptance or native rehash from the watcher.
        artifact("wang_fit/native/trials/synthetic/repeat-00/batch-0011/verified.json", {"synthetic":True})
        inv = dict(schema="vision_artifact_inventory_v1", listing_source="exact_version_session_outputs",
            job=f"sized-{TASK}", account=OWNER, ref=pin["ref"], version_number=pin["version"], session_status="COMPLETE",
            available_files=len(files), downloaded_files=len(files), files=files, backup_complete=True, listing_stale=False)
        raw = json.dumps(inv).encode()
        path = root/f"terminal_inventory_{sha256(raw).hexdigest()}.json"
        path.write_bytes(raw)
        inventory = watch.bind(path)
        terminal = put(root/"terminal_receipt.json", dict(schema=watch.TERMINAL_SCHEMA, pin=pin, artifacts_complete=True,
            file_count=len(files), inventory=inventory, remote_terminal_status="COMPLETE",
            checkpoint=dict(identity=identity, optimizer=None, sized_center=None, native_progress_present=True)))
        attach = dict(ref=pin["ref"], version=pin["version"], owner=OWNER, is_private=True)
        mount = f"/kaggle/input/notebooks/{pin['ref']}/wang_fit"
        before, after = (json.dumps(line)[1:-1].encode() for line in ('RESUME_FROM = ""', f'RESUME_FROM = "{mount}"'))
        nb = root/"resume.ipynb"
        nb.write_bytes(original.read_bytes().replace(before, after, 1))
        prep = dict(schema="sized_wang_hosted_resume_preparation_v1", status="prepared_offline", task=TASK, handoff=handoff,
                    parent_pin=pin, original_notebook=source, notebook=watch.bind(nb), input_capsule=capsule,
                    notebook_fingerprint=watch.notebook_fingerprint(nb.read_text(encoding="utf-8")),
                    required_checkpoint_attachment=attach, required_input_dataset=DATA, resume_from=mount,
                    terminal_receipt=terminal, source_inventory=inventory, identity=identity, pause=pause, progress=progress,
                    optimizer_checkpoint=None, measured_center=None, verified_center_batches=1, pending=None)
        if attested:
            prep["mounted_parent_attestation"] = watch.inventory_attestation(files)
            nb.write_bytes(watch.patch_source(original.read_bytes(), mount, prep["mounted_parent_attestation"]))
            prep["notebook"] = watch.bind(nb)
            prep["notebook_fingerprint"] = watch.notebook_fingerprint(nb.read_text(encoding="utf-8"))
        return put(root/"resume.json", prep), attach

    def child(label, prepared, attachment, *, ref=REF, version=2, fingerprint=None):
        info = watch.bound(prepared)
        new = dict(entry, ref=ref, version=version, resume_preparation=prepared, parent_kernel_attachment=attachment,
                   source_fingerprint=fingerprint or info["notebook_fingerprint"])
        return put(tmp_path/f"{label}.json", dict(schema=watch.MANIFEST_SCHEMA, handoff=handoff, pins={TASK:new}))["path"]

    return parent, prepare, child


def test_accepts_exact_resumed_child_and_chains_to_fresh_next_version(chain):
    parent, prepare, child = chain
    assert "resume_preparation" not in parent
    one, attachment = prepare(parent, "p1")
    bound = watch.load_pin(child("child_v2", one, attachment), TASK)
    assert bound["version"] == 2 and bound["source_fingerprint"] == watch.bound(one)["notebook_fingerprint"]
    assert bound["resume_ancestry"] == [attachment]
    two, attachment2 = prepare(bound, "p2")
    later = watch.load_pin(child("child_v3", two, attachment2, version=3), TASK)
    assert later["resume_ancestry"] == [attachment,attachment2]
    assert later["geometry_sha256"] == parent["geometry_sha256"]


@pytest.mark.parametrize("version", [None, 2, True])
def test_parent_attachment_requires_explicit_matching_integer_version(chain, version):
    parent, prepare, child = chain
    one, attachment = prepare(parent, "p1")
    with pytest.raises(ValueError, match="approved exact version"):
        watch.load_pin(child("bad", one, dict(attachment, version=version)), TASK)


def test_rejects_same_saved_child_or_wrong_source_even_with_sealed_preparation(chain):
    parent, prepare, child = chain
    one, attachment = prepare(parent, "p1")
    with pytest.raises(ValueError, match="newer than every ancestor"):
        watch.load_pin(child("same", one, attachment, version=1), TASK)
    with pytest.raises(ValueError, match="Only RESUME_FROM"):
        watch.load_pin(child("new", one, attachment, fingerprint=parent["source_fingerprint"]), TASK)


def test_rejects_forged_parent_version_even_if_claimed_attachment_matches(chain):
    parent, prepare, child = chain
    one, verified = prepare(parent, "p1")
    record = watch.bound(one)
    wrong = dict(verified, version=9)
    record.update(parent_pin=dict(parent,version=9), required_checkpoint_attachment=wrong)
    forged = put(Path(one["path"]), record)
    with pytest.raises(ValueError, match="parent does not match its sealed exact pin"):
        watch.load_pin(child("bad", forged, wrong, ref="sandbox/other", version=1), TASK)


def test_refuses_edited_source_even_if_resealed_with_matching_fingerprint(chain):
    parent, prepare, child = chain
    one, attachment = prepare(parent, "p1")
    record = watch.bound(one)
    notebook = Path(record["notebook"]["path"])
    document = json.loads(notebook.read_text())
    document["cells"][0]["source"].append("GEOMETRY = 2000\n")
    record["notebook"] = put(notebook, document)
    record["notebook_fingerprint"] = watch.notebook_fingerprint(notebook.read_text())
    resealed = put(Path(one["path"]), record)
    with pytest.raises(ValueError, match="Only RESUME_FROM"):
        watch.load_pin(child("changed", resealed, attachment), TASK)



def test_new_ref_and_version_still_refuse_parent_pause_file_tampering(chain):
    parent, prepare, child = chain
    proof, attachment = prepare(parent, "p1")
    manifest = child("new_ref", proof, attachment, ref="sandbox/second", version=1)
    assert watch.load_pin(manifest, TASK)["ref"] == "sandbox/second"
    path = Path(watch.bound(proof)["pause"]["path"])
    path.write_text('{"status":"unverified"}')
    with pytest.raises(ValueError, match="checkpoint file differs"):
        watch.load_pin(manifest, TASK)



def test_watcher_reconstructs_exact_guard_and_rejects_forged_inventory_aggregate(chain):
    parent, prepare, child = chain
    receipt, attachment = prepare(parent, "attested", attested=True)
    pin = watch.load_pin(child("child", receipt, attachment), TASK)
    assert pin["resume_preparation"] == receipt

    prepared = watch.bound(receipt)
    input_source = Path(prepared["original_notebook"]["path"])
    notebook = Path(prepared["notebook"]["path"])
    prepared["mounted_parent_attestation"]["manifest_sha256"] = "1"*64
    forged = watch.patch_source(input_source.read_bytes(), prepared["resume_from"], prepared["mounted_parent_attestation"])
    notebook.write_bytes(forged)
    prepared["notebook"] = watch.bind(notebook)
    prepared["notebook_fingerprint"] = watch.notebook_fingerprint(forged.decode("utf-8"))
    proof = put(Path(receipt["path"]), prepared)
    with pytest.raises(ValueError, match="bind all sealed parent checkpoint bytes"):
        watch.load_pin(child("forged", proof, attachment), TASK)
