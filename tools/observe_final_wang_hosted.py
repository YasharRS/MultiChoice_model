"""Observe a user-started Wang notebook and preserve one exact saved version."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from tools.backup_vision_outputs import one
from tools.kaggle_parallel_vision import account_client, get_existing, notebook_fingerprint, safe_message
from tools.kaggle_parallel_vision import state_lock, write_json


def summarize(source, task):
    notebook = json.loads(source)
    outputs = [item for cell in notebook["cells"] for item in cell.get("outputs", ())]
    text = "\n".join("".join(item.get("text") or "") for item in outputs if item.get("output_type") == "stream")
    evidence = dict(probe=[], repeat_announcement=[], gpu_samples=[], provisional_scores=[], errors=[])
    for line in text.splitlines():
        if line.startswith("CUDA_TOOLCHAIN_PROBE_OK "):
            evidence["probe"] = json.loads(line.removeprefix("CUDA_TOOLCHAIN_PROBE_OK "))
        if line.startswith(f"Native {task} "):
            evidence["repeat_announcement"].append(line)
        if line.startswith("GPU progress:"):
            devices = [(int(i), int(u), int(m)) for i, u, m in
                       re.findall(r"(\d+),\s*Tesla T4,\s*(\d+),\s*(\d+)", line)]
            if devices:
                evidence["gpu_samples"].append(devices)
        if line.startswith("{"):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if {"parameters", "repeat_ids", "J", "status"} <= row.keys():
                evidence["provisional_scores"].append(row)
    for item in outputs:
        if item.get("output_type") == "error":
            evidence["errors"].append(dict(type=item.get("ename"), message=safe_message(item.get("evalue", ""))))
    return evidence


def observe(ref, profile, task, notebook, root, version=None):
    owner, slug = ref.split("/")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in (owner, slug, profile)):
        raise ValueError("Expected exact Kaggle owner/slug and configured isolated profile")
    wanted = notebook_fingerprint(notebook.read_text(encoding="utf-8"))
    job = dict(job=f"hosted-{task}", account=owner, profile=profile, kernel_slug=ref)
    with account_client(job, timeout=(5, 12)) as client:
        local = get_existing(client, job)
        if (local is None or local.metadata.is_private is not True
                or notebook_fingerprint(local.blob.source) != wanted):
            raise ValueError("The uploaded notebook is not the exact private source")
        meta = local.metadata
        current = meta.current_version_number
        if version is not None and (version < 1 or version != current):
            raise ValueError(f"Exact saved v{version} is required for backup. Current metadata reports v{current}.")

        checked = datetime.now(timezone.utc)
        snapshot = dict(ref=ref, task=task, checked_at=checked.isoformat(), source_fingerprint=wanted,
                        version=current, dataset_sources=list(meta.dataset_data_sources or ()),
                        evidence=summarize(local.blob.source, task))
    root.mkdir(parents=True, exist_ok=True)
    with state_lock(root / "observations"):
        write_json(root / "observations" / (checked.strftime("%Y%m%dT%H%M%S%fZ") + ".json"), snapshot)

    if version is not None:
        inventory = one(job, dict(ref=ref, version_number=version), root)
        if inventory.get("version_number") != version or inventory.get("ref") != ref:
            raise RuntimeError("Published artifact inventory changed exact notebook identity")
        snapshot["artifact_inventory"] = {key: inventory[key] for key in (
            "inventory_path", "session_status", "backup_complete", "downloaded_files") if key in inventory}
    return snapshot


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--task", choices=("3class", "4class"), required=True)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backup-version", type=int, help="Download existing exact-version artifacts only")
    args = parser.parse_args()
    value = observe(args.ref, args.profile, args.task, args.notebook, args.output, args.backup_version)
    evidence = value["evidence"]
    print(json.dumps(dict(ref=value["ref"], version=value["version"], checked_at=value["checked_at"],
                          cuda_probe=evidence["probe"], gpu_samples=len(evidence["gpu_samples"]),
                          last_samples=evidence["gpu_samples"][-3:], scores=evidence["provisional_scores"],
                          errors=evidence["errors"], backup=value.get("artifact_inventory")), indent=2))
