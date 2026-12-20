"""Replay the saved technical gates of the exact private K3 CUDA canary."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from behavioral.research import goal38_pool_common_cuda as worker
from bridge.schedule import construct_schedule
from decision.goal38_pool_common_sensory import mode_table
from decision.inputs import RateSchedule
from decision.protected_kinetic_validation import load_index
from decision.validation import compare_snapshots
from tools.build_goal38_pool_common_cuda import ROOT, WORK, allowed, check, require
from tools.kaggle_parallel_vision import now, prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_synaptic_precision_readback import verify_receipt
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


PREFIX = "human_outputs/"
PHASES = ("protected_kinetics", "anchor", "fixture")


class ReceiptWithoutMode:
    """Feed the original parameter verifier exactly its original argument set."""
    def __init__(self, inventory, mode):
        self.inventory = inventory
        self.mode = mode

    def get(self, path):
        return self.inventory.get(path)

    def json(self, path):
        value = self.inventory.json(path)
        mode, = (row for row in value["arrays"] if row["variable"] == "wang_pool_common_modes.values")
        require(mode["kind"] == "TimedArray" and mode["shape"] == list(self.mode.shape)
                and mode["dtype"] == "float64" and mode["filename"].lower() == mode["filename"]
                and mode["sha256"] == sha256(self.mode.tobytes()).hexdigest(),
                "Serialized dimensionless mode table differs")
        return dict(value, arrays=[row for row in value["arrays"] if row is not mode])


def review(preparation, digest, output):
    prep = read(check({"path": str(preparation.resolve()), "sha256": digest}, WORK))
    work = preparation.resolve().parent
    output = output.resolve()
    require(output.parent == work and not output.exists(), "Use a fresh review beside the exact run")
    manifest = check(prep["jobs_manifest"], ROOT)
    job, = read(manifest)["jobs"]
    terminal_path, server_path = work / "terminal_deployment_01.json", work / "server_submission_validation_01.json"
    terminal, server = read(terminal_path), read(server_path)
    saved = terminal["jobs"][job["job"]]
    official, = server["jobs"]
    require(terminal["run_id"] == job["run_id"] and Path(terminal["jobs_manifest"]).resolve() == manifest
            and saved["status"] == "COMPLETE" and saved["version_number"] == official["version"] == 1
            and saved["ref"] == official["ref"] == job["kernel_slug"] == prep["expected_kernel_ref"]
            and official["is_private"] is True and official["enable_gpu"] is True
            and official["requested_machine"] == "NvidiaTeslaT4" and server["status"] == "verified"
            and server["jobs_manifest_sha256"] == prep["jobs_manifest"]["sha256"]
            and saved["source_fingerprint"] == official["source_fingerprint"] == prepare_job(job)[2]
            == prep["notebook_source_fingerprint"], "Exact terminal private v1 is required")
    inv = WindowsArtifactInventory(work / "artifact_inventory" / (job["job"] + ".json"), job, saved, work)
    require(inv.value["backup_complete"] is True and inv.value["session_status"] == "COMPLETE"
            and not inv.value.get("listing_stale") and not inv.unavailable, "Preserve all published files first")
    pinned = verify_pinned_worker(job, official, inv)
    report = inv.json(PREFIX + "report.json")
    require(report["status"] == "complete" and report["worker_exit_code"] == 0
            and report["schema"] == worker.SCHEMA and report["new_native_image_paths"] == 0
            and report["human_fit_accepted"] is False and report["human_data_uploaded"] is False
            and report["result"] == inv.json(PREFIX + "result.json")
            and set(report["stages"]) == set(PHASES), "All three worker gates must complete")
    for name, spec in report["artifacts"].items():
        file = inv.get(PREFIX + name)
        require(file.stat().st_size == spec["bytes"] and sha(file) == spec["sha256"], "Worker artifact changed: " + name)
    for phase in PHASES:
        proof = report["stages"][phase]
        expected = phase + ("/report.json" if phase == "protected_kinetics" else "/verification.json")
        require(proof["relative_path"] == expected and sha(inv.get(PREFIX + expected)) == proof["sha256"],
                "Missing phase proof: " + phase)
    devices = [inv.json(PREFIX + phase + "/device.json") for phase in PHASES]
    require(all(device == devices[0] for device in devices) and devices[0]["cuda_visible_devices"] == "0"
            and devices[0]["pci"], "All phases must use the same physical device")

    def arrays(name):
        return worker.load_archive(inv.get(PREFIX + name))

    with ZipFile(check(prep["source_bundle"], WORK)) as archive, TemporaryDirectory(dir=work) as temporary:
        code = Path(temporary).resolve()
        source = archive.read("source_manifest.json")
        require(sha256(source).hexdigest() == prep["source_manifest_sha256"], "Immutable source inventory differs")
        for name, expected in json.loads(source)["files"].items():
            if not (name.startswith("oracle_anchor/") or name.startswith("validation_evidence/")):
                continue
            data = archive.read(name)
            require(allowed(name) and sha256(data).hexdigest() == expected, "Unexpected canary input")
            target = code / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        physical, original = worker.preflight(job, code)
        reference = code / "validation_evidence/protected_kinetics"
        index, task = load_index(reference, 3)
        prefix = PREFIX + "protected_kinetics/"
        gate = inv.json(prefix + "report.json")
        require(gate["passed"] and gate["portable_index_sha256"] == sha(reference / "index.json")
                and gate["CPU_reference_sha256"] == index["original_report"]["sha256"]
                and set(gate["cases"]) == set(task["cases"]), "Original CPU/CUDA gate proof differs")
        rates = worker.load_archive(reference / task["fixture"]["relative_path"])["rates"]
        for name, case in task["cases"].items():
            expected = worker.load_archive(reference / case["snapshot"]["relative_path"])
            require(compare_snapshots(expected, arrays("protected_kinetics/" + name + ".npz"))["passed"],
                    "Original independent kinetic parity failed: " + name)
            verify_receipt(inv, prefix + name + "_arguments.json", case["parameters"], rates)
        anchor = worker.verify_anchor(arrays("anchor/activity.npz"), arrays("anchor/selected_readout.npz"), job, code)
        schedule = RateSchedule(construct_schedule(original["input_evidence"], worker.ANCHOR_GAIN, offset_ms=1050.))
        arguments = [("anchor/anchor", worker.ANCHOR_CONFIG, schedule, mode_table(worker.ANCHOR_CONFIG, schedule, 0.))]
        fixture = worker.fixture_schedule()
        arguments.extend((f"fixture/{name}", worker.FIXTURE_CONFIG, fixture, modes) for name, modes in (
            ("zero_mode", mode_table(worker.FIXTURE_CONFIG, fixture, 0.)),
            ("forced_mode", worker.force_fixture_codes(fixture))))
        for name, config, schedule, modes in arguments:
            verify_receipt(ReceiptWithoutMode(inv, modes), PREFIX + name + "_arguments.json",
                           [physical.to_dict()] * config.batch_size, schedule.rates_hz)
        transport = worker.fixture_checks(arrays("fixture/zero_mode.npz"), arrays("fixture/forced_mode.npz"))
    require(transport == inv.json(PREFIX + "fixture/verification.json")
            and anchor == inv.json(PREFIX + "anchor/verification.json"), "Replayed CUDA gates differ from worker")
    result = dict(schema="goal38_K3_pool_common_cuda_independent_review_v1", status="CUDA_canary_verified",
                  measured_at=now(), preparation=bind(preparation), exact_terminal=bind(terminal_path),
                  official_submission=bind(server_path), inventory=bind(inv.path), pinned_runtime=pinned,
                  verified_published_files=len(inv.verified), physical_device=devices[0],
                  exact_anchor=anchor, fixture_transport=transport, protected_kinetic_cases=len(task["cases"]),
                  human_outcomes_read=False, new_native_image_paths=0, human_fit_accepted=False, goal_complete=False)
    with state_lock(output):
        require(not output.exists(), "Preserve previous independent results")
        write_json(output, result)
    return bind(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review(args.preparation, args.sha256, args.output)))
