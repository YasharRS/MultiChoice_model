"""Build one private, fresh, full-corpus native W0 CowRest connector comparison locally."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import adaptive_filtered_wang_gpu as adaptive
from tools import intrinsic_filtered_wang_gpu as intrinsic
from tools import shared_W0_CowRest_wang_native as worker
from tools import shared_W0_CowRest_input as input_contract
from tools import w0_sensory_variance_fixture as fixture
from tools.W0_CowRest_bootstrap_v2 import notebook

OUTPUT_FORECAST = 78_643_200


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def exact_bytes(receipt):
    result = Path(receipt["path"]).read_bytes()
    adaptive.require(sha(result) == receipt["sha256"] and receipt.get("bytes", len(result)) == len(result),
                     "Local source or prior receipt changed")
    return result


def exact_json(receipt):
    return json.loads(exact_bytes(receipt).decode("utf-8-sig"))


def prepare(args):
    deploy, _ = adaptive.modules(args.base_repo)
    know = adaptive.require
    pin = adaptive.pin
    registered = adaptive.read(args.study)
    export = input_contract.load_export(args.input_manifest)["manifest"]
    route = adaptive.read(args.private_input)
    prepared = adaptive.read(args.prepared)
    owner = registered["first_native_comparison"]["expected_owner"]
    account = deploy.kaggle.registered_profiles().get(owner, {})
    know(account.get("name") == owner and account.get("role") == "compute"
         and account.get("credential_store") == "os_keychain" and account.get("config_dir") == owner,
         "Exact isolated owner must be registered and verified")
    identity = export["identity"]
    know(registered["schema"] == "shared_W0_CowRest_connector_native_study_v1" and registered["accepted"] is False
         and identity["task"] == "4class" and registered["local_diagnostic"]["direction_sha256"] == identity["direction"]
         and export["accepted"] is False and export["raw_human_rows_or_targets_exported"] is False
         and export["original_technical_tensor_byte_exact"] is True,
         "One registered local direction and distinct pre-scaling input identity required")
    routespec = route["plan"]
    capsule = routespec["source"]
    dataset = routespec["dataset"]
    expected_file = dict(remote_name=Path(capsule["path"]).name, bytes=len(exact_bytes(capsule)), sha256=capsule["sha256"])
    know(routespec["account"] == routespec["profile"] == owner
         and routespec["credential_store"] == "os_keychain" and routespec["task"] == "4class"
         and routespec["private"] is True and routespec["expected_version"] == 1
         and dataset == f"{owner}/w0-wang-v50-{capsule['sha256'][:12]}"
         and route["status"] == "verified_private_v1" and route["readback"] == routespec["file"] == expected_file
         and route["remote"] == dict(dataset=dataset, version=1, is_private=True, pages=1, files=1),
         "Exact same-owner private original capsule must have complete readback")
    lock = exact_json(prepared["tasks"]["4class"]["reference_lock"])
    baseline = exact_json(lock["native_bank"])
    original = exact_json(baseline["requests"])
    plan_bytes = exact_bytes(baseline["paired_plan"])
    original_preflight = exact_json(original["preflight"])
    config_bytes = exact_bytes(original_preflight["files"]["4class"]["native_job"])
    know(sha(plan_bytes) == identity["paired_plan"] and json.loads(plan_bytes)["repeats"][0]["repeat"] == 0
         and len(json.loads(plan_bytes)["repeats"][0]["batches"]) == 36
         and lock["geometry"] == identity["geometry"] and lock["native_protocol"] == identity["native_protocol"]
         and lock["intrinsic_parameters"] == identity["intrinsic_parameters"]
         and lock["DT_slope"] == identity["DT_slope"] == 1.0 and lock["DT_offset_s"] == identity["DT_offset_s"],
         "Native geometry, physical plan or fixed additive clock changed")
    candidate = exact_bytes(export["payloads"]["candidate_DATA_evidence"])
    know(sha(candidate) == identity["candidate_evidence"],
         "Candidate array did not match the registered evidence identity")
    local = ROOT / "tools"
    overlays = {name: (args.base_repo / name).read_bytes() for name in deploy.NATIVE_FILES}
    overlays["tools/final_wang_kaggle_gpu.py"] = adaptive.telemetry_overlay(
        worker.worker_overlay(overlays["tools/final_wang_kaggle_gpu.py"].decode("utf-8"))).encode()
    overlays["tools/staged_wang_native_runner.py"] = worker.staged_overlay(
        overlays["tools/staged_wang_native_runner.py"].decode("utf-8")).encode()
    for name in ("filtered_wang_native.py", "adaptive_filtered_wang_hosted_entry.py",
                 "shared_W0_CowRest_wang_native.py", "shared_W0_CowRest_wang_hosted_entry.py"):
        overlays[f"tools/{name}"] = (local / name).read_bytes()
    overlays["tools/accuracy_dt_wang_hosted_entry.py"] = b"from tools.shared_W0_CowRest_wang_hosted_entry import run\n"
    overlays.update({"base_job.json": config_bytes, "paired_plan.json": plan_bytes,
                     "candidate_evidence.npy": candidate,
                     "candidate_head.npy":exact_bytes(export["payloads"]["candidate_shared_head"])})
    overlays["decision/sized_kinetic_validation.py"]=fixture.overlay(overlays["decision/sized_kinetic_validation.py"].decode()).encode()
    for name in ("w0_sensory_variance_fixture.py","fixed_half_head_timing_fixture.py"):
        overlays["tools/"+name]=(local/name).read_bytes()
    seed = dict(owner=owner, input_identity=export["input_identity_sha256"], study=pin(args.study)["sha256"],
                builder=pin(__file__)["sha256"], base_capsule=capsule["sha256"],
                overlays={name: sha(raw) for name, raw in overlays.items()})
    slug = "w0-cowrest-" + sha(deploy.encoded(seed))[:12]
    ref = f"{owner}/{slug}"
    request = dict(schema="shared_W0_CowRest_connector_native_request_v1", task="4class",
        mode="bounded_shared_rank_one_W0_CowRest_R1", accepted=False, repeat_ids=[0], roles=["reference", "candidate"],
        input_identity=identity, input_identity_sha256=export["input_identity_sha256"],
        paired_plan_sha256=sha(plan_bytes), geometry_sha256=lock["geometry"]["geometry_sha256"],
        protocol_sha256=lock["native_protocol"]["protocol_sha256"], registration_sha256=pin(args.study)["sha256"],
        ref=ref, version_number=1)
    worker.validate_request(request)
    request_bytes = deploy.encoded(request)
    request_sha = sha(request_bytes)
    overlays["shared_W0_CowRest_connector_request.json"] = request_bytes
    binding = dict(schema="shared_W0_CowRest_connector_progress_binding_v1", task="4class",
        ref=ref, version_number=1, cached_data_batches=0, total_data_batches=72, native_request_sha256=request_sha)
    overlays["adaptive_execution_binding.json"] = deploy.encoded(binding)
    for name, raw in overlays.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    destination = args.output.resolve()
    budget = intrinsic.storage_forecast(destination if destination.exists() else destination.parent,
                                        args.active_deployment)
    needed = (budget["active_remaining_forecast_bytes"] + budget["reserve_bytes"]
              + budget["preparation_artifact_budget_bytes"] + OUTPUT_FORECAST + 10 * 2**20)
    know(budget["free_bytes"] >= needed, "Joint outputs and preparation/log reserve need more storage")
    run_dir = destination / owner / slug
    run_dir.mkdir(parents=True, exist_ok=False)
    package, book = notebook(deploy,run_dir / "fit.ipynb", capsule, overlays, "4class", lock["geometry"])
    (run_dir / "paired_plan.json").write_bytes(plan_bytes)
    deploy.kaggle.write_json(run_dir / "kernel-metadata.json", dict(id=ref, title=slug,
        code_file="fit.ipynb", language="python", kernel_type="notebook", is_private=True,
        enable_gpu=True, enable_tpu=False, enable_internet=True, machine_shape="NvidiaTeslaT4",
        dataset_sources=[dataset], kernel_sources=[], competition_sources=[]))
    job = dict(job=slug, task="4class", account=owner, profile=owner, credential_store="os_keychain",
        kernel_slug=ref, directory=str(run_dir), notebook_sha256=book["sha256"], expected_version_number=1,
        expected_input_versions={dataset.split("/")[1]: dict(owner=owner, version=1)})
    _, source, fingerprint = deploy.kaggle.prepare_job(job)
    know(len(source.encode()) < 1_000_000, "Notebook exceeds the source-size limit")
    doc = dict(schema="wang_accuracy_dt_private_deployment_v1", task="4class", phase="all",
        preflight=original["preflight"], status="prepared_local", job=job, notebook=book,
        dataset=dict(ref=dataset, version=1, is_private=True), original_payload=expected_file,
        plan=pin(run_dir / "paired_plan.json"), package_sha256=package, source_fingerprint=fingerprint,
        parents=[], request=request, request_content_sha256=request_sha, submission_admitted=False)
    deploy.kaggle.write_json(run_dir / "deployment.json", doc)
    preparation = dict(schema="shared_W0_CowRest_connector_local_preparation_v1",
        deployment=pin(run_dir / "deployment.json"), prepared_run=pin(args.prepared), study=pin(args.study),
        candidate_input=pin(args.input_manifest), private_input_readback=pin(args.private_input),
        overlay_hashes={name: sha(raw) for name, raw in overlays.items()},
        builder=pin(__file__), worker=pin(local / "shared_W0_CowRest_wang_native.py"),
        hosted_entry=pin(local / "shared_W0_CowRest_wang_hosted_entry.py"),
        storage=budget, required_total_storage_bytes=needed, fresh_data_batches=72,
        future_execution_output_forecast_bytes=OUTPUT_FORECAST, notebook_bytes=len(source.encode()),
        raw_human_uploaded=False, new_filtered_targets_in_overlays=False, remote_submissions=0, accepted=False)
    deploy.kaggle.write_json(run_dir / "local_preparation.json", preparation)
    return preparation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "study", "input-manifest", "private-input", "base-repo", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--active-deployment", action="append", type=Path, default=[])
    result = prepare(parser.parse_args())
    print(json.dumps({name: result[name] for name in ("deployment", "notebook_bytes",
                     "fresh_data_batches", "required_total_storage_bytes")}))


if __name__ == "__main__":
    main()
