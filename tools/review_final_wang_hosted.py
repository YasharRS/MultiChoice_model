"""Independently rebuild hosted Wang scores from downloaded native counts."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from shutil import copyfileobj, disk_usage
from tempfile import TemporaryDirectory, gettempdir
from zipfile import ZipFile

import numpy as np

from behavioral.pilot.common import read, sha
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.case_parallel_gpu import validate_counts
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.final_wang_native import incumbent, load_archive, load_capsule, require, verify_anchor
from behavioral.research.intrinsic_plan import control_evidence
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.readout import causal_rates
from tools.final_wang_kaggle_entry import scoring_record
from tools.final_wang_kaggle_gpu import checked_batch, coverage, digest, endpoint
from tools.final_wang_kaggle_loop import GUARD_TOLERANCE, R3, R10, SCHEMA, digest as lock_digest


def audit_transport(transport, readback, evidence, gain, k, seed, *, physical_schedule=None):
    variables = load_archive(readback)
    checks = transport["parameter_readback"]
    specs = transport["arrays"]
    names = [spec["variable"] for spec in specs if spec["kind"] == "VariableView"]
    require(len(set(names)) == len(names) == len(variables) == len(checks)
            and set(names) == set(variables) == {check["variable"] for check in checks},
            "Applied and submitted circuit variables differ")
    require(all(check["elements"] == variables[check["variable"]].size for check in checks),
            "Applied circuit array size differs")

    if physical_schedule is None:
        cfg = WangConfig(k, batch_size=20, seed=seed, stim_on_ms=50., stim_off_ms=1050.)
        physical_schedule = RateSchedule(construct_schedule(evidence, gain, offset_ms=1050.)).packed(cfg)
    timed = [spec for spec in specs if spec["kind"] == "TimedArray"]
    require(len(timed) == 1 and timed[0]["variable"] == "wang_stimulus_rates.values",
            "Expected exactly one frozen sensory rate argument")
    for spec in specs:
        name = spec["variable"]
        if spec["kind"] == "TimedArray":
            actual = physical_schedule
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


def audit_batch(path, mode, items, seed, parameters, capsule, job, *, anchor=None, code=None, slots=None):
    proof = checked_batch(path)
    selected_slots = list(range(20)) if slots is None else slots
    require(proof["key"] == digest(dict(mode=mode, values=items, parameters=parameters,
                                       seed=seed, slots=selected_slots))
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
    evidence = np.zeros((20, 30, k), dtype=np.float64)
    for slot in selected_slots:
        item = items[slot]
        evidence[slot] = (control_evidence(item, k, capsule.gain) if mode == "control"
                          else capsule.evidence[item["index"]])
    require(float(saved["gain_hz"]) == capsule.gain and np.array_equal(saved["input_evidence"], evidence),
            "Frozen sensory schedule changed")
    audit_transport(transport, readback, evidence, capsule.gain, k, seed)
    rates = causal_rates(saved["pool_counts"], dt_ms=.1, pool_size=240, window_ms=50.)
    chosen = apply_policy(rates, saved["time_ms"], job["decision_readout"], window_ms=1000.)
    require(all(np.array_equal(saved[key], values, equal_nan=True) for key, values in chosen.items()),
            "Saved decisions differ from the replayed locked readout")
    if mode == "anchor":
        rasters = load_archive(activity.with_name("replay_raster.npz"))
        result = verify_anchor(dict(saved, **rasters), chosen,
                               dict(job, protected_anchor=anchor), code, slots)
        require(result == read(activity.with_name("anchor_proof.json")), "Archived replay receipt differs")
        return proof
    if mode == "data":
        row = [endpoint(item, chosen, slot, seed) for slot, item in enumerate(items)]
        require(proof["rows"] == row, "Saved trial endpoint rows differ")
        return row
    gate = (dict(background_crossings=int(np.count_nonzero(~chosen["timeout"])))
            if items[0]["control"] == "background" else
            dict(preferred=preferred_response(items, chosen["choice"], k)))
    require(proof["gate"] == gate, "Native control gate differs")
    return gate


def audit_seed_replay(root, seed, anchor, code, capsule, job):
    approvals = list((root / "native" / "sessions").glob(f"*/{seed}/replay/approved.json"))
    require(approvals, "Missing two-device protected native replay")
    center = incumbent(job["tasks"][0]).to_dict()
    k = job["n_choices"]
    config = WangConfig(k, batch_size=20, seed=seed, stim_on_ms=50., stim_off_ms=1050.).to_dict()
    for approved in approvals:
        pair = read(approved)
        physical = pair["physical_devices"]
        require(pair["seed"] == seed and len(physical) == len(set(physical)) == 2,
                "Hosted replay did not identify two distinct physical devices")
        replay = approved.parent
        full = []
        gate = []
        for device, pci in enumerate(physical):
            worker = replay.parent / f"gpu{device}"
            setup = read(worker / "setup.json")
            receipt = read(worker / "ready.json")
            generated = worker / "generated_main.cu"
            seed_calls = re.findall(rb"random_number_buffer\.set_seed\(\s*(\d+)ULL\s*\)\s*;",
                                    generated.read_bytes())
            compiled = receipt["seed_receipt"]
            require(setup["seed"] == seed and setup["anchor"] == anchor and type(setup["run_kinetic_gate"]) is bool
                    and receipt["pci"] == pci and receipt["config"] == config and compiled["seed"] == seed
                    and compiled["source_sha256"] == sha(generated)
                    and re.fullmatch(r"[0-9a-f]{64}", compiled["binary_sha256"])
                    and seed_calls == [str(seed).encode()], "Actual generated CUDA seed or device differs")
            gate.append(setup["run_kinetic_gate"])
            if gate[-1]:
                require(read(worker / "kinetic_gate.json")["passed"] is True, "Protected CPU/CUDA gate failed")
            fixture = anchor["fixture"]
            arguments = dict(anchor=fixture, code=code)
            full.append(audit_batch(replay / f"full-{device}", "anchor", anchor["items"], seed,
                                    center, capsule, job, **arguments))
            audit_batch(replay / f"masked-{device}", "anchor", anchor["items"], seed,
                        center, capsule, job, slots=fixture["retained_slots"], **arguments)
        require(max(row["native_start"] for row in full) < min(row["native_end"] for row in full),
                "Exact protected replays did not overlap on the two devices")
        require(gate[0] == gate[1], "Hosted device gate dispatch differs")
    return [approved.parent.parent for approved in approvals]


def audit_assignment(sessions, root, trial, parameters, batches):
    expected = []
    for gpu in range(2):
        records = []
        for i in range(gpu, len(batches), 2):
            local = trial / f"batch-{i:04d}"
            remote = "/kaggle/working/wang_fit/" + local.relative_to(root).as_posix()
            records.append((dict(items=batches[i], path=remote, slots=list(range(20))), read(local / "verified.json")))
        expected.append(records)
    for session in sessions:
        for first in (session / "gpu0").glob("command-*.json"):
            for gpu, records in enumerate(expected):
                worker = session / f"gpu{gpu}"
                command = worker / first.name
                if not command.is_file() or read(command) != dict(
                        mode="data", parameters=parameters, batches=[entry for entry, _ in records]):
                    break
                result = worker / first.name.replace("command-", "result-", 1)
                if not result.is_file() or read(result) != dict(ok=True, records=[value for _, value in records]):
                    break
            else:
                return
    raise ValueError("Missing matching data commands and results on both independently verified GPUs")


def audit_repeat(root, plan, parameters, repeat, capsule, job, sessions):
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
    audit_assignment(sessions, root, path, parameters, pair["batches"])
    rebuild = [audit_batch(path / f"batch-{idx:04d}", "data", batch, seed, parameters, capsule, job)
               for idx, batch in enumerate(pair["batches"])]
    rows = [row for group in (*rebuild[::2], *rebuild[1::2]) for row in group]
    require(proof["rows"] == rows and Counter(r["index"] for r in rows) == dict.fromkeys(range(len(rows)), 1),
            "Incomplete presented corpus or different neural endpoints")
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


def audit_selection(root, state, paired, locked, reference):
    """Rebuild the hosted lock and disposition from independently scored repeats."""
    require(state["schema"] == SCHEMA, "Unknown hosted optimizer checkpoint")
    confirmed = []
    for row, score in zip(state["R3"], paired, strict=True):
        require(tuple(score["repeat_ids"]) == R3 and row["parameters"] == score["parameters"],
                "R3 selection must bind the replayed candidate")
        wins = sum(delta is not None and delta < -GUARD_TOLERANCE
                   for delta in score.get("per_repeat_J_delta", ()))
        eligible = wins >= 2 and selection_eligible(score)
        require(row["improved_pairs"] == wins and row["eligible_to_lock"] is eligible,
                "Independent R3 lock eligibility differs")
        if eligible:
            confirmed.append(score)

    winner = min(confirmed, default=None, key=lambda score: (
        not all(score["endpoints_within_pooled_human_margins"].values()),
        score["J"], lock_digest(score["parameters"])))
    expected = dict(kind="paired_R3_candidate" if winner else "frozen_reference",
                    parameters=(winner or reference)["parameters"])
    final = state.get("final")
    if state["selection"] is not None or final is not None:
        require(state["selection"] == expected, "Independent R3 identity selection differs")
    if final is None:
        return dict(verified_selection=state["selection"], verified_disposition=None)

    require(final["selection"] == expected and locked["parameters"] == expected["parameters"]
            and tuple(locked["repeat_ids"]) == R10, "Final report must bind the locked R10 identity")
    compare_score(final["reference_R10_report"], reference)
    recommended = "locked_candidate" if winner and selection_eligible(locked) else "frozen_reference"
    margin_gain = all(locked.get("endpoints_within_pooled_human_margins", {}).values())
    accepted = ((recommended == "locked_candidate" if winner else locked["joint_better_than"]["no_image"])
                and margin_gain)
    status = "accepted" if accepted else "best_measured_thresholds_not_met"
    require(final["recommended"] == recommended and final["status"] == status and final["accepted"] is accepted,
            "Independent R10 recommendation or acceptance differs")
    saved = root / "final_result.json"
    if saved.is_file():
        release = read(saved)
        require(all(release.get(key) == value for key, value in final.items()),
                "Released report differs from the audited final checkpoint")
        reported = locked if recommended == "locked_candidate" else reference
        require(release["selected_wang_parameters"] == locked["parameters"]
                and release["recommended_wang_parameters"] == reported["parameters"]
                and read(root / "optimized_wang_parameters.json") == reported["parameters"],
                "Released parameter identity differs")
        compare_score(release["recommended_R10_report"], reported)
    return dict(verified_selection=expected, verified_disposition=dict(status=status, accepted=accepted,
                                                                         recommended=recommended))


def selection_eligible(score):
    return (score["complete_coverage"] and score["actual_native_objective"] and score["native_controls_eligible"]
            and all(score["matched_reference_choice_guards"].values()) and all(score["joint_better_than"].values()))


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
        paired_plan = read(code / "paired_plan.json")
        plan = paired_plan["repeats"]
        capsule = load_capsule(job, code)
        require(identity["objective"] == target["registration_sha256"] and identity["task"] == target["task"],
                "Objective or task checksums differ")
        coverage(plan, target["task"])
        state = read(root / "optimization" / "checkpoint.json")
        require(state["incarnation"] == expected_sha256, "Optimizer history changed package identity")

        screened = [r["score"] for wave in state["waves"] for r in wave["records"]]
        paired = [r["score"] for r in state["R3"]]
        reports = screened + paired
        if state.get("final"):
            reports.append(state["final"]["locked_R10_report"])
        cache = {}
        audited = []
        seeds = {}
        measured = 0
        center = incumbent(target["task"]).to_dict()
        for record in reports:
            parameters, tier = record["parameters"], tuple(record["repeat_ids"])
            reference = parameters == center
            neural = []
            if not reference:
                for repeat in tier:
                    seed = plan[repeat]["seed"]
                    if seed not in seeds:
                        seeds[seed] = audit_seed_replay(root, seed, paired_plan["anchors"][str(seed)],
                                                        code, capsule, job)
                    key = digest(parameters), repeat
                    if key not in cache:
                        cache[key] = audit_repeat(root, plan, parameters, repeat, capsule, job, seeds[seed])
                    if cache[key] is None:
                        neural = None
                        break
                    neural.extend(cache[key])
            independent = scoring_record(target, parameters, tier, neural, reference=reference)
            compare_score(record, independent)
            measured += bool(not reference and independent["actual_native_objective"])
            audited.append(independent)
        final_score = audited[-1] if state.get("final") else None
        reference_score = scoring_record(target, center, R10, None, reference=True)
        disposition = audit_selection(root, state, audited[len(screened):len(screened) + len(paired)],
                                      final_score, reference_score)

    release = root / "release_sha256.json"
    artifacts = 0
    if release.is_file():
        for name, expected in read(release).items():
            path = (root / name).resolve()
            require(path.is_relative_to(root) and sha(path) == expected, "Published figure or result changed")
            artifacts += 1
    return dict(identity, verified_new_measurements=measured, verified_dual_replay_seeds=sorted(seeds), measured_reports=audited,
                verified_release_files=artifacts, **disposition)


def audit_zip(package, expected_sha256, path):
    """Verify a downloaded editor snapshot while keeping the original ZIP intact."""
    from tools.backup_zip_transport import validate_archive

    archive_sha256 = sha(path)
    free = disk_usage(gettempdir()).free
    with ZipFile(path) as archive:
        files = validate_archive(archive, free, free)
        paths = {PurePosixPath(name) for name in files}
        directories = {parent for p in paths for parent in p.parents if parent.parts}
        distinct = paths | directories
        names = {p.as_posix().casefold() for p in distinct}
        require(len(paths) == len(files) and not paths & directories and len(names) == len(distinct),
                "Ambiguous snapshot paths")
        require(all(p.parts and p.parts[0] == "wang_fit" and p.as_posix() in files
                    and all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part)
                            and not part.endswith(".")
                            and not re.fullmatch(r"(?i)(con|prn|aux|nul|com[0-9]|lpt[0-9])", part.split(".")[0])
                            for part in p.parts) for p in paths),
                "Snapshot must contain a single safe wang_fit tree")
        require({"wang_fit/source_identity.json", "wang_fit/optimization/checkpoint.json"} <= files.keys(),
                "Snapshot is missing its source identity or optimizer checkpoint")
        with TemporaryDirectory(prefix="wang_fit_") as temp:
            stage = Path(temp).resolve()
            for p in sorted(paths):
                destination = stage.joinpath(*p.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(files[p.as_posix()]) as stream, destination.open("xb") as out:
                    copyfileobj(stream, out)
            verified = audit(package, expected_sha256, stage / "wang_fit")
    require(archive_sha256 == sha(path), "Snapshot ZIP changed during verification")
    return dict(verified, recovery_transport="interactive_editor_zip", snapshot_archive_sha256=archive_sha256,
                snapshot_files=len(files))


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
    source.add_argument("--results-zip", type=Path)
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
    elif args.results_zip:
        value = audit_zip(package, args.expected_sha256, args.results_zip.resolve(strict=True))
    else:
        value = audit(package, args.expected_sha256, args.results.resolve(strict=True))
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
