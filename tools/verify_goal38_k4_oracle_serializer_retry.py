"""Reproduce and test the K4 archive/physical circuit metadata repair offline."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import ModuleType
from zipfile import ZipFile

import numpy as np

from tools.goal38_k4_oracle_worker_source import MODULE, render
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read
from tools.score_goal38_descriptive_native import checked, require


OLD_CALL = "meta = save_batch(destination, batch, model.collect(), evidence, GAIN, valid, physical, mapping, cfg,"
NEW_CALL = OLD_CALL.replace("save_batch(", "save_oracle_batch(")
SERIALIZER = '''def save_oracle_batch(destination, batch, raw, evidence, gain, valid, physical, mapping, cfg, job):
    archived_setting = batch["setting"]
    expected = physical_parameters({"task": TASK, "batches": [batch]})
    physical_record = physical.to_dict()
    require(physical_record == expected.to_dict(), "Executed K4 physical parameters differ")
    serialized = dict(batch, setting=dict(archived_setting, circuit=physical_record))
    meta = save_batch(destination, serialized, raw, evidence, gain, valid, physical, mapping, cfg, job)
    require(meta["circuit_parameters"] == physical_record, "Native serializer physical metadata differs")
    meta["setting"] = archived_setting
    write(destination / "batch.json", meta)
    return meta


'''


def corrected_worker(original):
    source = original.decode("utf-8")
    require(source.count(OLD_CALL) == 1 and source.count("def child(payload):") == 1,
            "Expected one exact archived K4 serializer call site")
    return source.replace("def child(payload):", SERIALIZER + "def child(payload):").replace(OLD_CALL, NEW_CALL).encode("utf-8")


def failure_review(prep, job):
    run = Path(prep["state"]["path"]).parent.resolve(strict=True)
    terminal_path = run / "terminal_deployment_01.json"
    inventory_path = run / "artifact_inventory" / f"{job['job']}.json"
    controller_path = run / "image_oracle_controller.json"
    terminal, inventory, controller = (read(path) for path in (terminal_path, inventory_path, controller_path))
    exact = terminal["jobs"][job["job"]]
    require(exact["ref"] == job["kernel_slug"] == inventory["ref"] and exact["version_number"] == inventory["version_number"] == 1
            and exact["status"] == inventory["session_status"] == "ERROR"
            and inventory["backup_complete"] is True and inventory["input_weights"]["backup_complete"] is True
            and controller["status"] == "technical_failure_preserved" and controller["terminal"] == bind(terminal_path),
            "Preserve the failed exact version before creating corrective source")
    files = {}
    allowed = (run / "artifact_backups").resolve(strict=True)
    for record in inventory["files"]:
        path = Path(record["local_path"]).resolve(strict=True)
        require(path.is_relative_to(allowed) and record["backup_status"] in ("downloaded", "verified")
                and path.stat().st_size == record["downloaded_bytes"]
                and bind(path)["sha256"] == record["sha256"] and record["name"] not in files,
                "Failed-version artifact identity or bytes differ")
        files[record["name"]] = path
    cause = files["human_outputs/parallel_workers/gpu0/failure.txt"]
    require("case_parallel_gpu.py" in cause.read_text(encoding="utf-8")
            and "Locked circuit metadata or actual sensory envelope changed" in cause.read_text(encoding="utf-8"),
            "Exact recorded failure is not the K4 serializer error")
    report_path = files["human_outputs/report.json"]
    report = read(report_path)
    require(report["result"]["actual_native_image_paths"] == 0 and not report["result"]["packed_neutral_approved"],
            "Failed attempt has candidate or packed replay data requiring separate review")
    return dict(schema="goal38_K4_oracle_serializer_failure_v1", status="verified_cause_preserved",
                terminal=bind(terminal_path), inventory=bind(inventory_path), controller=bind(controller_path),
                ref=exact["ref"], version=1, device_failure=bind(cause), worker_report=bind(report_path),
                native_image_paths=0, published_files=len(files),
                published_bytes=sum(path.stat().st_size for path in files.values()),
                failed_worker_seconds=report["wall_seconds"])


def verify(preparation, preparation_sha, output):
    started = time.process_time()
    prep_ref = dict(path=str(preparation.resolve(strict=True)), sha256=preparation_sha)
    prep = read(checked(prep_ref))
    require(prep["task"] == "4class" and prep["schema"] == "goal38_K4_image_oracle_notebook_preparation_v1",
            "Expected the failed exact K4 source")
    job, = read(checked(prep["jobs_manifest"]))["jobs"]
    failure = failure_review(prep, job)
    output = output.resolve()
    require(output.parent == preparation.resolve().parent and not output.exists(),
            "Preserve the first serializer repair proof in a fresh sibling directory")
    with state_lock(output), TemporaryDirectory(prefix="serializer-", dir=output.parent) as temporary:
        root = Path(temporary)
        with ZipFile(checked(prep["source_bundle"])) as archive:
            source = archive.read(MODULE)
            require(source == render(), "Immutable failed worker source differs")
            serializer = "behavioral/research/case_parallel_gpu.py"
            require(bind(Path(__file__).resolve().parents[1] / serializer)["sha256"] == sha256(archive.read(serializer)).hexdigest(),
                    "Local serializer differs from the failed exact bundle")
            for name in ("oracle_input/plan.json", job["protected_anchor"]["raw"]["relative_path"],
                         job["protected_anchor"]["readout"]["relative_path"]):
                dest = root / name
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(archive.read(name))
        original = ModuleType("goal38_k4_oracle_serializer_offline")
        fixed_source = corrected_worker(source)
        exec(compile(fixed_source, MODULE, "exec"), original.__dict__)
        setting = read(root / "oracle_input/plan.json")["scope"]["original_parent_setting"]
        batch = dict(index=original.ANCHOR_BATCH, items=job["protected_anchor"]["items"],
                     setting=setting, phase="protected_full_anchor")
        physical = original.physical_parameters({"task": original.TASK, "batches": [batch]})
        defaults = {key: value for key, value in physical.to_dict().items() if key not in setting["circuit"]}
        require(defaults == dict(inhibitory_tau_ms=10, ampa_decay_ms=2, gaba_decay_ms=5,
                                 nmda_conductance_scale=1, sensory_event_scale=1)
                and all(physical.to_dict()[key] == value for key, value in setting["circuit"].items())
                and original.configuration().stim_off_ms == 50 + setting["window_ms"],
                "The demonstrated difference must be five exact default fields and unchanged input timing")
        fixture = original.load_archive(original.bound(root, job["protected_anchor"]["raw"]))
        raw = dict(fixture)
        evidence, gain = raw.pop("input_evidence"), float(raw.pop("gain_hz"))
        valid = [slot for slot, item in enumerate(batch["items"]) if item is not None]
        args = (batch, raw, evidence, gain, valid, physical, original.ArchivedMapping(setting),
                original.configuration(), dict(job, evidence_capsule=job["image_oracle"]))
        try:
            original.save_batch(root / "original_failure", *args)
        except ValueError as exc:
            require(str(exc) == "Locked circuit metadata or actual sensory envelope changed",
                    "Did not reproduce the exact failed guard")
        else:
            raise ValueError("The archived serializer unexpectedly accepted the original metadata")
        restored = root / "restored"
        meta = original.save_oracle_batch(restored, *args)
        require(read(restored / "batch.json") == meta and meta["setting"] == setting
                and meta["circuit_parameters"] == physical.to_dict(),
                "Preserve both the archived setting and full native parameter values")
        proof = original.verify_anchor(original.load_archive(restored / "activity.npz"),
                                       original.load_archive(restored / "selected_readout.npz"), job, root)
        require(proof["status"] == "verified" and len(proof["retained_slots"]) == 20
                and np.array_equal(fixture["pool_counts"], original.load_archive(restored / "activity.npz")["pool_counts"]),
                "Raw counts, rasters, and selected readout must serialize unchanged")
        output.mkdir(exist_ok=False)
        worker = output / Path(MODULE).name
        worker.write_bytes(fixed_source)
        failure_path = output / "failure_review.json"
        write_json(failure_path, failure)
        receipt = output / "serializer_proof.json"
        write_json(receipt, dict(schema="goal38_K4_oracle_serializer_retry_proof_v1",
                                 status="verified_offline_no_remote_actions", failed_preparation=prep_ref,
                                 failure=bind(failure_path), source=bind(__file__), worker_source=bind(worker),
                                 original_worker_sha256=sha256(source).hexdigest(), serializer_tested_actual_anchor=True,
                                 exact_native_and_archived_metadata=True, default_fields=defaults, archived_replay=proof,
                                 locked_guard_failure_reproduced=True, new_native_paths=0, new_fits=0,
                                 remote_actions=0, actual_process_seconds=time.process_time()-started, recorded_at=now()))
    return bind(receipt)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.preparation, args.sha256, args.output)))
