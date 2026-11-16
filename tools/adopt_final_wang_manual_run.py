"""Verify and attach to an operator-started exact private Wang notebook."""

import argparse
import json
from pathlib import Path
import re
from threading import Lock
from urllib.parse import urlsplit

from tools.kaggle_parallel_vision import (
    account_client, adopt_existing, get_existing, notebook_fingerprint,
    normalize_kernel_ref, now, prepare_job, safe_message, state_lock, write_json,
)
from tools.private_artifact_archive import download, remote_inventory, sdk_types
from tools.run_final_wang_candidates import (
    ACTIVE, FINISHED, RUNS, CandidateController, load_shard,
)
from tools.run_t11_confidence_r10 import bind, checked, read, require
from tools.verify_private_gpu_submission import pinned_runtime


SCHEMA = "final_wang_manual_adoption_v1"
PRESERVED = {"native_artifacts_preserved", "technical_failure_preserved"}


def operator_ref(value, expected):
    if "://" not in value:
        return normalize_kernel_ref(value, expected)
    parsed = urlsplit(value)
    require(parsed.scheme == "https" and parsed.netloc.lower() in {"kaggle.com", "www.kaggle.com"},
            "Use the official HTTPS Kaggle notebook URL")
    path = re.fullmatch(r"/code/([\w-]+/[\w-]+)(?:/edit(?:/run/\d+)?|/output)?/?", parsed.path)
    require(path is not None, "Use the assigned Kaggle notebook or run URL")
    return normalize_kernel_ref(path.group(1), expected)


def remote_metadata(shard, existing, local):
    require(existing is not None, "The assigned notebook has no visible saved run")
    job = shard.job
    meta = existing.metadata
    ref = normalize_kernel_ref(meta.ref, job["kernel_slug"])
    runtime = pinned_runtime(job)
    require(type(meta.current_version_number) is int and meta.current_version_number == 1
            and meta.is_private is True and meta.enable_gpu is True and meta.enable_tpu is not True
            and meta.machine_shape == local["machine_shape"] == "NvidiaTeslaT4"
            and meta.enable_internet == local["enable_internet"]
            and notebook_fingerprint(existing.blob.source) == shard.fingerprint,
            "The saved v1 source, privacy or GPU settings differ from the sealed notebook")
    require(meta.docker_image == runtime["requested_docker_image"],
            "The saved v1 Docker image differs from the registered pin")
    source = job["bundle_input"]
    dataset = source["ref"]
    official_sources = list(meta.dataset_data_sources or ())
    require(len(official_sources) == 1
            and official_sources[0] in (dataset, f"{dataset}/1", f"{dataset}/versions/1")
            and not meta.kernel_data_sources and not meta.competition_data_sources and not meta.model_data_sources,
            "The saved v1 must attach only the assigned private dataset")
    return ref


def private_source(client, job):
    """Read the complete exact v1 source inventory and stream-hash its only file."""
    from requests import get

    source = job["bundle_input"]
    archive = Path(job["bundle_path"])
    dataset = {"dataset": source["ref"]}
    file = dict(remote_name=source["file_name"], bytes=archive.stat().st_size, sha256=source["sha256"])
    api = client.datasets.dataset_api_client
    types = sdk_types()
    inventory = remote_inventory(api, dataset, [file], types)
    payload = download(api, dataset, file, types, get)
    require(remote_inventory(api, dataset, [file], types) == inventory,
            "The private dataset changed during readback")
    return dict(inventory, payload=payload)


def inspect_exact(shard):
    job = shard.job
    local, _, fingerprint = prepare_job(job)
    require(fingerprint == shard.fingerprint, "The sealed notebook changed")
    with account_client(job) as client:
        existing = get_existing(client, job)
        remote_metadata(shard, existing, local)
        saved = adopt_existing(client, job, existing, fingerprint)
        require(saved is not None and saved["status"] in ACTIVE | FINISHED,
                "No saved batch run is visible for this exact v1")
        inputs = private_source(client, job)
        remote_metadata(shard, get_existing(client, job), local)
    owner, slug = job["bundle_input"]["ref"].split("/")
    require(owner == job["account"] and inputs["dataset"] == job["bundle_input"]["ref"]
            and inputs["version"] == 1 and inputs["is_private"] is True
            and inputs["payload"]["sha256"] == job["bundle_sha256"],
            "Independent source readback differs from the assigned input")
    preflight = dict(ok=True, job=job["job"], account=owner, checked_at=now(),
                     datasets={slug: dict(version=1, is_private=True, access="ok")})
    return dict(schema=SCHEMA, checked_at=now(), ref=job["kernel_slug"], preparation=shard.preparation,
                jobs_manifest=shard.jobs_binding, official_saved=saved, preflight=preflight,
                input_readback=inputs, operator_started=True, scientific_review_complete=False)


def store_adoption(shard, controller):
    proof = shard.work / "manual_adoption_01.json"
    if proof.exists():
        inspected = read(proof)
    else:
        require(not controller.record["submission_intent"] and shard.saved()["version_number"] is None,
                "An existing submission requires exact reconciliation")
        inspected = inspect_exact(shard)
        write_json(proof, inspected)
    proof_ref = bind(proof)
    require(inspected["schema"] == SCHEMA and inspected["operator_started"] is True
            and inspected["preparation"] == shard.preparation and inspected["jobs_manifest"] == shard.jobs_binding
            and inspected["ref"] == shard.job["kernel_slug"], "Manual adoption proof is for a different preparation")
    old_proof = controller.record.get("manual_adoption")
    require(not controller.record["submission_intent"] or old_proof == proof_ref,
            "This version belongs to another controller")
    observed = inspected["official_saved"]
    require(observed["ref"] == inspected["ref"] and observed["version_number"] == 1
            and observed["source_fingerprint"] == shard.fingerprint, "Manual proof differs from the sealed v1")
    with state_lock(shard.state):
        previous = shard.saved()
        if previous["version_number"] is None:
            require(bind(shard.state) == shard.initial_state, "Unrecognized prior deployment state")
            # Persist the proof and intention before the first deployment write.
            controller.stamp("verified_manual_v1_recording", submission_intent=True, manual_adoption=proof_ref, version=1)
            state = read(shard.state)
            state["jobs"][shard.job["job"]].update(observed, preflight=inspected["preflight"],
                                                  operator_started=True, manual_adoption=proof_ref)
            state["updated_at"] = now()
            write_json(shard.state, state)
        else:
            require(previous.get("manual_adoption") == proof_ref and previous["kernel_id"] == observed["kernel_id"],
                    "Existing deployment is not the same manual adoption")
    controller.exact_saved()


def adopt(shard, link, *, check_only=False, adopt_only=False):
    operator_ref(link, shard.job["kernel_slug"])
    if check_only:
        inspected = inspect_exact(shard)
        print(json.dumps(dict(status="verified_manual_v1", ref=inspected["ref"], version=1,
                              exact_status=inspected["official_saved"]["status"])), flush=True)
        return True
    with state_lock(RUNS / f"final_wang_account_{shard.job['account']}"):
        controller = CandidateController(shard)
        store_adoption(shard, controller)
        phase = controller.record.get("status")
        if phase in PRESERVED:
            checked(controller.record["terminal"])
            checked(controller.record["inventory"])
            return phase == "native_artifacts_preserved"
        controller.audit()
        if adopt_only:
            return True
        return controller.monitor(Lock())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--ref", required=True, help="Assigned Kaggle owner/slug or notebook URL")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify the manual submission without saving state")
    mode.add_argument("--adopt-only", action="store_true", help="Record the verified run for later monitoring")
    args = parser.parse_args()
    try:
        ok = adopt(load_shard(args.preparation), args.ref, check_only=args.check, adopt_only=args.adopt_only)
    except Exception as error:
        # Do not print stack traces that could contain a signed download URL.
        parser.exit(2, safe_message(str(error)) + "\n")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
