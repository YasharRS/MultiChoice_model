"""Independently rebuild hosted Wang scores from downloaded native counts."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from behavioral.pilot.common import read, sha
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.case_parallel_gpu import validate_counts
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.final_wang_native import incumbent, load_archive, load_capsule, require
from behavioral.research.intrinsic_plan import control_evidence
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.readout import causal_rates
from tools.final_wang_kaggle_entry import scoring_record
from tools.final_wang_kaggle_gpu import checked_batch, coverage, digest, endpoint


def audit_transport(transport, readback, evidence, gain, k, seed):
    variables = load_archive(readback)
    checks = transport["parameter_readback"]
    specs = transport["arrays"]
    names = [spec["variable"] for spec in specs if spec["kind"] == "VariableView"]
    require(len(set(names)) == len(names) == len(variables) == len(checks)
            and set(names) == set(variables) == {check["variable"] for check in checks},
            "Applied and submitted circuit variables differ")
    require(all(check["elements"] == variables[check["variable"]].size for check in checks),
            "Applied circuit array size differs")

    cfg = WangConfig(k, batch_size=20, seed=seed, stim_on_ms=50., stim_off_ms=1050.)
    schedule = RateSchedule(construct_schedule(evidence, gain, offset_ms=1050.)).packed(cfg)
    timed = [spec for spec in specs if spec["kind"] == "TimedArray"]
    require(len(timed) == 1 and timed[0]["variable"] == "wang_stimulus_rates.values",
            "Expected exactly one frozen sensory rate argument")
    for spec in specs:
        name = spec["variable"]
        if spec["kind"] == "TimedArray":
            actual = schedule
        else:
            require(spec["kind"] == "VariableView", "Unknown native argument type")
            actual = variables[name]
        require(np.isfinite(actual).all(), "Nonfinite applied circuit or sensory argument")
        if "filename" not in spec:
            require(spec["kind"] == "VariableView" and np.all(actual == float(spec["scalar_value"])),
                    f"Applied scalar differs from command: {name}")
            continue
        payload = actual.tobytes(order="C")
        require(spec["shape"] == list(actual.shape) and spec["dtype"] == str(actual.dtype)
                and spec["bytes"] == len(payload) and spec["exact_official_serialized_bytes"] is True
                and spec["sha256"] == hashlib.sha256(payload).hexdigest(),
                f"Applied array differs from command: {name}")


def audit_batch(path, mode, items, seed, parameters, capsule, job):
    proof = checked_batch(path)
    slots = list(range(20))
    require(proof["key"] == digest(dict(mode=mode, values=items, parameters=parameters,
                                       seed=seed, slots=slots))
            and proof["native_end"] > proof["native_start"], "Native argument identity or duration differs")
    activity = path / proof["activity"]
    receipt = activity.with_name("runtime_arguments.json")
    require(sha(receipt) == proof["argument_receipt_sha256"], "Runtime argument receipt changed")
    transport = read(receipt)
    payload = transport["readback_payload"]
    readback = (receipt.parent / payload["file_name"]).resolve()
    require(transport["status"] == "device_run_completed_readback_verified"
            and transport["parameter_readback"] and all(p["passed"] for p in transport["parameter_readback"])
            and readback.parent == receipt.parent.resolve() and sha(readback) == payload["sha256"],
            "Actual applied parameter readback is incomplete")
    k = job["n_choices"]
    saved = load_archive(activity)
    validate_counts(saved, k)
    evidence = np.stack([control_evidence(item, k, capsule.gain) if mode == "control"
                         else capsule.evidence[item["index"]] for item in items])
    require(float(saved["gain_hz"]) == capsule.gain and np.array_equal(saved["input_evidence"], evidence),
            "Frozen sensory schedule changed")
    audit_transport(transport, readback, evidence, capsule.gain, k, seed)
    rates = causal_rates(saved["pool_counts"], dt_ms=.1, pool_size=240, window_ms=50.)
    chosen = apply_policy(rates, saved["time_ms"], job["decision_readout"], window_ms=1000.)
    require(all(np.array_equal(saved[key], values, equal_nan=True) for key, values in chosen.items()),
            "Saved decisions differ from the replayed locked readout")
    if mode == "data":
        row = [endpoint(item, chosen, slot, seed) for slot, item in enumerate(items)]
        require(proof["rows"] == row, "Saved trial endpoint rows differ")
        return row
    gate = (dict(background_crossings=int(np.count_nonzero(~chosen["timeout"])))
            if items[0]["control"] == "background" else
            dict(preferred=preferred_response(items, chosen["choice"], k)))
    require(proof["gate"] == gate, "Native control gate differs")
    return gate


def audit_repeat(root, plan, parameters, repeat, capsule, job):
    identity = digest(parameters)
    path = root / "native" / "trials" / identity / f"repeat-{repeat:02d}"
    proof = read(path / "complete.json")
    require(proof["identity"] == identity and proof["repeat"] == repeat, "Wrong circuit or repeat")
    pair = plan[repeat]
    seed = pair["seed"]
    gates = [audit_batch(path / f"control-{idx}", "control", batch["items"], seed, parameters, capsule, job)
             for idx, batch in enumerate(job["native_plan"]["batches"][:2])]
    eligible = gates[0]["background_crossings"] <= 1 and gates[1]["preferred"]["eligible"]
    require(proof["eligible"] == eligible and proof["controls"] == gates, "Saved nominal controls differ")
    if not eligible:
        return None
    rebuild = [audit_batch(path / f"batch-{idx:04d}", "data", batch, seed, parameters, capsule, job)
               for idx, batch in enumerate(pair["batches"])]
    rows = [row for group in (*rebuild[::2], *rebuild[1::2]) for row in group]
    require(proof["rows"] == rows and Counter(r["index"] for r in rows) == dict.fromkeys(range(len(rows)), 1),
            "Incomplete presented corpus or different neural endpoints")
    approvals = list((root / "native" / "sessions").glob(f"*/{seed}/replay/approved.json"))
    require(any(read(file)["seed"] == seed and len(set(read(file)["physical_devices"])) == 2
                for file in approvals), "Missing two-device protected native replay")
    return rows


def compare_score(produced, replayed):
    for key in ("task", "parameters", "repeat_ids", "status", "complete_coverage",
                "actual_native_objective", "native_controls_eligible", "matched_reference_choice_guards",
                "endpoints_within_pooled_human_margins", "joint_better_than", "registration_sha256",
                "repeats", "native_paths", "original_observations", "margins", "confidence_map_unchanged",
                "observer_refits", "RT_scored"):
        require(produced.get(key) == replayed.get(key), f"Independent score check failed for {key}")

    def close(a, b):
        return (a is None and b is None) or (a is not None and b is not None and np.isclose(a, b, rtol=0, atol=1e-12))

    for key in ("J", "reference_J", "no_image_J"):
        require(close(produced.get(key), replayed.get(key)), f"Independent cost check failed for {key}")
    guards, rebuilt = produced.get("guard_deltas", {}), replayed.get("guard_deltas", {})
    require(guards.keys() == rebuilt.keys() and all(close(guards[k], v) for k, v in rebuilt.items()),
            "Independent numeric choice safeguards differ")
    paired, rebuilt = produced.get("per_repeat_J_delta", []), replayed.get("per_repeat_J_delta", [])
    require(len(paired) == len(rebuilt) and all(close(a, b) for a, b in zip(paired, rebuilt, strict=True)),
            "Independent paired repeat differences differ")
    for arm, value in replayed.get("arms", {}).items():
        for key, b in value["metrics"].items():
            a = produced["arms"][arm]["metrics"][key]
            require(close(a, b), f"Independent metric check failed for {arm}/{key}")


def audit(package, expected_sha256, root):
    require(sha(package) == expected_sha256, "Unexpected frozen user notebook input package")
    identity = read(root / "source_identity.json")
    require(identity["package_sha256"] == expected_sha256, "Downloaded output belongs to another package")
    with TemporaryDirectory() as temp:
        code = Path(temp)
        with ZipFile(package) as archive:
            for member in archive.namelist():
                require((code / member).resolve().is_relative_to(code), "Invalid package path")
            archive.extractall(code)
        job = read(code / "base_job.json")
        target = read(code / "objective_summary.json")
        plan = read(code / "paired_plan.json")["repeats"]
        capsule = load_capsule(job, code)
        require(identity["objective"] == target["registration_sha256"] and identity["task"] == target["task"],
                "Objective or task checksums differ")
        coverage(plan, target["task"])
        state = read(root / "optimization" / "checkpoint.json")
        require(state["incarnation"] == expected_sha256, "Optimizer history changed package identity")

        reports = [r["score"] for wave in state["waves"] for r in wave["records"]]
        reports += [r["score"] for r in state["R3"]]
        if state.get("final"):
            reports.append(state["final"]["locked_R10_report"])
        cache = {}
        audited = []
        measured = 0
        center = incumbent(target["task"]).to_dict()
        for record in reports:
            parameters, tier = record["parameters"], tuple(record["repeat_ids"])
            reference = parameters == center
            neural = []
            if not reference:
                for repeat in tier:
                    key = digest(parameters), repeat
                    if key not in cache:
                        cache[key] = audit_repeat(root, plan, parameters, repeat, capsule, job)
                    if cache[key] is None:
                        neural = None
                        break
                    neural.extend(cache[key])
            independent = scoring_record(target, parameters, tier, neural, reference=reference)
            compare_score(record, independent)
            measured += bool(not reference and independent["actual_native_objective"])
            audited.append(independent)

    release = root / "release_sha256.json"
    artifacts = 0
    if release.is_file():
        for name, expected in read(release).items():
            path = (root / name).resolve()
            require(path.is_relative_to(root) and sha(path) == expected, "Published figure or result changed")
            artifacts += 1
    return dict(identity, verified_new_measurements=measured, measured_reports=audited,
                verified_release_files=artifacts)


def audit_inventory(package, expected_sha256, path, ref, version):
    """Create a temporary hardlink view of the verified, flattened backup."""
    from tools.vision_artifacts import _io_path
    from tools.windows_artifact_inventory import WindowsArtifactInventory

    source = read(path)
    job_name = source["job"]
    require(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", job_name) and path.parent.name == "artifact_inventory"
            and path.name == job_name + ".json" and version > 0, "Invalid exact-version inventory")
    job = dict(job=job_name, account=ref.split("/")[0], kernel_slug=ref)
    inventory = WindowsArtifactInventory(path, job, dict(version_number=version), path.parent.parent)
    with TemporaryDirectory(dir=path.parent.parent, prefix="projection_") as temp:
        root = Path(temp) / "wang_fit"
        for name, local in inventory.verified.items():
            if name.startswith("wang_fit/"):
                dest = _io_path(root / name.removeprefix("wang_fit/"))
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(local, dest)
        reviewed = audit(package, expected_sha256, root)
        return dict(reviewed, kaggle_ref=ref, kaggle_version=version, inventory_sha256=sha(path),
                    whole_version_preserved=inventory.value["backup_complete"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--expected-sha256", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--results", type=Path)
    source.add_argument("--inventory", type=Path)
    p.add_argument("--ref")
    p.add_argument("--version", type=int)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    package = args.package.resolve(strict=True)
    if args.inventory:
        require(args.ref and args.version, "Supply the audited Kaggle owner/slug and version")
        value = audit_inventory(package, args.expected_sha256, args.inventory.resolve(strict=True),
                                args.ref, args.version)
    else:
        value = audit(package, args.expected_sha256, args.results.resolve(strict=True))
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
