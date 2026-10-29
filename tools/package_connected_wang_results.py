"""Package verified local connected-model results; never access Kaggle or run models."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def package(run_root: Path, jobs: Path, comparison: Path, pooling_audit: Path,
            features_root: Path, output: Path):
    run_root, output = run_root.resolve(), output.resolve()
    if output.exists():
        raise ValueError("Never replace an existing recovery archive")
    result = read(comparison / "comparison.json")
    if result["status"] != "complete_with_blocked_task":
        raise ValueError("This final delivery requires a verified completed runnable task")
    manifest = read(jobs)
    if result["run_id"] != manifest["run_id"]:
        raise ValueError("Comparison and intended jobs differ")
    if digest(jobs) != result["jobs_manifest_sha256"] or digest(run_root / "deployment.json") != result["deployment_sha256"]:
        raise ValueError("Collector-bound deployment or intended manifest changed")
    if digest(pooling_audit / "pooling_audit.json") != result["pooling_audit_sha256"]:
        raise ValueError("Collector-bound pooling audit changed")
    entries: dict[str, Path] = {}
    inventory_summary = []

    def add(name: str, path: Path):
        name = str(PurePosixPath(name.replace("\\", "/")))
        if name.startswith("/") or ".." in PurePosixPath(name).parts or name in entries:
            raise ValueError("Invalid or duplicate archive identity")
        if not path.is_file():
            raise FileNotFoundError(path)
        entries[name] = path

    def tree(prefix: str, root: Path):
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix != ".lock":
                add(prefix + "/" + path.relative_to(root).as_posix(), path)

    for job in manifest["jobs"]:
        path = run_root / "artifact_inventory" / (job["job"] + ".json")
        inv = read(path)
        add("provenance/artifact_inventory/" + path.name, path)
        scientific = next(item for item in result["jobs"] if item["task"] == job["tasks"][0])
        if scientific["scientific_status"] == "blocked_empty_population":
            if inv["status"] != "not_submitted" or inv.get("version_number") is not None:
                raise ValueError("Blocked task unexpectedly has a submitted version")
        else:
            if not inv.get("backup_complete") or inv.get("version_number") != 1:
                raise ValueError("Published exact-version outputs are not fully backed up")
            if digest(path) != scientific["inventory_sha256"]:
                raise ValueError("Collector-bound artifact inventory changed")
            for item in inv["files"]:
                local = Path(item["local_path"])
                if item["backup_status"] not in ("downloaded", "verified"):
                    raise ValueError("Unverified published file")
                if digest(local) != item["sha256"]:
                    raise ValueError("Published file hash changed")
                add("published/" + job["job"] + "/v1/" + item["name"], local)
            for key in ("live_log_backup", "log_backup"):
                log = inv.get(key) or {}
                if log.get("local_path"):
                    local = Path(log["local_path"])
                    add("captured_logs/" + job["job"] + "/" + key + "/" + local.name, local)
                if log.get("manifest_path"):
                    local = Path(log["manifest_path"])
                    add("captured_logs/" + job["job"] + "/" + key + "/" + local.name, local)
        inventory_summary.append({key: inv.get(key) for key in (
            "job", "ref", "version_number", "session_status", "status", "available_files",
            "downloaded_files", "downloaded_bytes", "backup_complete")})
    add("provenance/jobs_manifest.json", jobs)
    for name in ("deployment.json", "submission_validation.json", "human_audit_reference.json",
                 "implementation_delivery.json", "current_code_delivery.json",
                 "frozen_checkpoint_verification.json", "execution_summary.json"):
        add("provenance/" + name, run_root / name)
    add("baseline_review.txt", run_root / "baseline_review.txt")
    checkpoints = read(run_root / "frozen_checkpoint_verification.json")
    for task, record in checkpoints["tasks"].items():
        path = Path(record["path"])
        if not record["unchanged"] or digest(path) != record["expected_sha256"]:
            raise ValueError("Frozen source checkpoint changed")
        add("frozen_input_checkpoints/" + task + "/" + path.name, path)
    code = read(run_root / "implementation_delivery.json")
    code_path = Path(code["archive"])
    if digest(code_path) != code["sha256"]:
        raise ValueError("Implementation snapshot hash differs")
    add("implementation/pre_run_snapshot/" + code_path.name, code_path)
    current = read(run_root / "current_code_delivery.json")
    current_path = Path(current["archive"])
    if digest(current_path) != current["sha256"]:
        raise ValueError("Current implementation archive hash differs")
    add("implementation/current/" + current_path.name, current_path)
    human = read(run_root / "human_audit_reference.json")
    human_path = Path(human["archive"])
    if digest(human_path) != "41a947b06e3ccfeded4c2006d37c83d6396a944c4c6c6222a21f3c1ba579fd1b":
        raise ValueError("Audited human-data archive hash differs")
    add("human_audit/" + human_path.name, human_path)
    tree("verified_comparison", comparison)
    tree("pooling_audit", pooling_audit)
    tree("frozen_event_features", features_root)
    figures = run_root / "figures"
    if figures.is_dir():
        tree("figures", figures)
    for name in ("package_connected_wang_results.py", "plot_connected_wang_results.py"):
        path = Path(__file__).parent / name
        if path.is_file():
            add("postprocessing/" + name, path)
    metadata = dict(schema="connected_wang_final_delivery_v1", run_id=manifest["run_id"],
        created_at=datetime.now(timezone.utc).isoformat(), scientific_status=result["status"],
        note="Three-choice connected baseline completed. Four-choice stopped before submission because both agreed poolings have no cow-selective channels. No SNN retraining or human fitting.",
        inventories=inventory_summary, files={name: dict(bytes=path.stat().st_size, sha256=digest(path))
                                             for name, path in entries.items()})
    payload_size = sum(value["bytes"] for value in metadata["files"].values())
    if shutil.disk_usage(output.parent).free < payload_size + 500_000_000:
        raise OSError("Insufficient space to create and verify the archive safely")
    partial = output.with_suffix(output.suffix + ".partial")
    with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        for name, path in entries.items():
            archive.write(path, name)
        archive.writestr("delivery_manifest.json", json.dumps(metadata, indent=2) + "\n")
    with zipfile.ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC verification failed")
    partial.replace(output)
    delivered = dict(archive=str(output), bytes=output.stat().st_size, sha256=digest(output),
                     payload_files=len(entries), published_files=sum(i.get("downloaded_files") or 0 for i in inventory_summary),
                     scientific_status=result["status"])
    (run_root / "final_delivery.json").write_text(json.dumps(delivered, indent=2) + "\n", encoding="utf-8")
    return delivered


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "jobs", "comparison", "pooling-audit", "features-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.run_root, args.jobs, args.comparison, args.pooling_audit,
                             args.features_root, args.output), indent=2))
